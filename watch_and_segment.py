#!/usr/bin/env python3
import argparse
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

PREFERRED_KEYS = ("rgb.npy", "rgb", "rgb_image", "color", "image")

def to_hwc_uint8(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    # CHW -> HWC
    if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[-1] not in (3, 4):
        a = np.transpose(a, (1, 2, 0))
    # grayscale -> 3ch
    if a.ndim == 2:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    # ensure 3 channels
    if a.ndim == 3 and a.shape[-1] == 4:
        a = a[:, :, :3]
    # dtype
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return a

def pick_rgb(data: np.lib.npyio.NpzFile, forced_key: str | None):
    if forced_key:
        if forced_key in data.files:
            return data[forced_key], forced_key
        raise KeyError(f"forced key '{forced_key}' not in {list(data.files)}")

    # 1) preferred exact keys
    for k in PREFERRED_KEYS:
        if k in data.files:
            return data[k], k

    # 2) any key containing 'rgb' (case-insensitive)
    for k in data.files:
        if 'rgb' in k.lower():
            return data[k], k

    # 3) shape-based guess: any HxWx(3|4) or (3|4)xHxW
    for k in data.files:
        a = np.asarray(data[k])
        if a.ndim == 3 and (a.shape[-1] in (3, 4) or a.shape[0] in (3, 4)):
            return a, k

    # 4) single-array fallback
    arr_keys = [k for k in data.files if np.asarray(data[k]).ndim >= 2]
    if len(arr_keys) == 1:
        k = arr_keys[0]
        return data[k], k

    raise KeyError(f"No RGB-like key found. Available: {list(data.files)}")

def run_gsa(temp_png: Path, outdir: Path, prompt: str,
            dino_cfg: str, dino_ckpt: str, sam_ckpt: str,
            device: str, box_thr: float, text_thr: float):
    cmd = [
        "python", "grounded_sam_demo.py",
        "--config", dino_cfg,
        "--grounded_checkpoint", dino_ckpt,
        "--sam_checkpoint", sam_ckpt,
        "--input_image", str(temp_png),
        "--output_dir", str(outdir),
        "--box_threshold", str(box_thr),
        "--text_threshold", str(text_thr),
        "--text_prompt", prompt,
        "--device", device,
    ]
    print("[run]", " ".join(cmd))
    subprocess.run(cmd, check=True)

def union_mask_from_pngs(folder: Path) -> np.ndarray | None:
    folder = Path(folder)
    mask = None
    candidates = sorted({
        *folder.glob("**/*mask*.png"),
        *folder.glob("**/*masks*.png"),
        *folder.glob("*_mask.png"),
    })
    for p in candidates:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        m = (img > 127).astype(np.uint8)
        mask = m if mask is None else np.maximum(mask, m)
    return mask

def main():
    ap = argparse.ArgumentParser(description="Watch 'inputs/' for .npz, segment RGB image with GSA, save outputs.")
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--dino_config", required=True)
    ap.add_argument("--dino_ckpt", required=True)
    ap.add_argument("--sam_ckpt", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--box_threshold", type=float, default=0.55)
    ap.add_argument("--text_threshold", type=float, default=0.55)
    ap.add_argument("--poll_ms", type=int, default=1000)
    ap.add_argument("--rgb_key", default=None, help="If set, force this key for RGB (e.g., 'rgb.npy' or 'rgb').")
    args = ap.parse_args()

    inputs = Path(args.inputs)
    outdir = Path(args.outdir)
    inputs.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)

    seen_mtime: dict[Path, float] = {}
    print(f"[watch] {inputs.resolve()} → {outdir.resolve()} | prompt='{args.prompt}' | forced_key={args.rgb_key!r}")

    while True:
        for npz_path in sorted(inputs.glob("*.npz")):
            mt = npz_path.stat().st_mtime
            if seen_mtime.get(npz_path) == mt:
                continue
            seen_mtime[npz_path] = mt

            print(f"[found] {npz_path.name}")
            try:
                with np.load(npz_path, allow_pickle=True) as data:
                    rgb_arr, used_key = pick_rgb(data, args.rgb_key)
                    print(f"[key] using '{used_key}'")
                    rgb = to_hwc_uint8(rgb_arr)
                    merged = {k: data[k] for k in data.files}  # save later with mask
            except Exception as e:
                print(f"[skip] {npz_path.name}: {e}")
                continue

            # per-file output dir
            file_out = outdir / npz_path.stem
            file_out.mkdir(parents=True, exist_ok=True)

            # temp PNG for the demo (OpenCV uses BGR)
            with tempfile.TemporaryDirectory() as td:
                temp_png = Path(td) / f"{npz_path.stem}.png"
                cv2.imwrite(str(temp_png), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

                try:
                    run_gsa(temp_png, file_out, args.prompt,
                            args.dino_config, args.dino_ckpt, args.sam_ckpt,
                            args.device, args.box_threshold, args.text_threshold)
                except subprocess.CalledProcessError as e:
                    print(f"[error] GSA failed for {npz_path.name}: {e}")
                    continue

            # union any mask pngs -> mask
            mask = union_mask_from_pngs(file_out)

            # copy original npz for reference
            try:
                shutil.copy2(npz_path, file_out / npz_path.name)
            except Exception as e:
                print(f"[warn] could not copy original npz: {e}")

            # save original contents + mask
            if mask is not None:
                merged["mask"] = mask.astype(np.uint8)
                out_npz = file_out / f"{npz_path.stem}_with_mask.npz"
                try:
                    np.savez_compressed(out_npz, **merged)
                    print(f"[done] wrote {out_npz} (mask {mask.shape})")
                except Exception as e:
                    print(f"[warn] could not write mask npz: {e}")
            else:
                print(f"[warn] no mask PNGs found in {file_out}")

        time.sleep(max(0.05, args.poll_ms / 1000.0))

if __name__ == "__main__":
    main()

...

#!/bin/bash

# Configuration
INPUT_FOLDER="/transfer/input"
OUTPUT_FOLDER="/transfer/output_gsa"
PROCESSED_LIST="${INPUT_FOLDER}/.processed_files"

# Script directory (where this script is located)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Ensure folders exist
mkdir -p "$OUTPUT_FOLDER"
mkdir -p "$INPUT_FOLDER"

# Initialize processed files list if it doesn't exist
touch "$PROCESSED_LIST"

echo "Watching for any .jpg files in ${INPUT_FOLDER}..."
echo "Press Ctrl+C to stop"

# Function to check if file was already processed
is_processed() {
    local file="$1"
    [ -f "$PROCESSED_LIST" ] && grep -Fxq "$file" "$PROCESSED_LIST" 2>/dev/null
    return $?
}

# Function to mark file as processed
mark_processed() {
    local file="$1"
    echo "$file" >> "$PROCESSED_LIST"
}

# Function to process the image
process_image() {
    local input_path="$1"
    local filename=$(basename "$input_path")
    local basename="${filename%.*}"
    local timestamp=$(date +%Y%m%d_%H%M%S)
    local temp_output_dir="${OUTPUT_FOLDER}/temp_${basename}_${timestamp}"
    local npy_file="${INPUT_FOLDER}/${basename}.npy"
    
    echo "[$(date)] Detected ${filename}, starting processing..."
    
    # Mark as being processed
    mark_processed "$input_path"
    
    # Create temporary output directory with verbose output
    echo "[$(date)] Creating output directory: ${temp_output_dir}"
    mkdir -p "$temp_output_dir" 2>&1
    local mkdir_status=$?
    
    if [ $mkdir_status -ne 0 ] || [ ! -d "$temp_output_dir" ]; then
        echo "[$(date)] Error: Failed to create output directory (exit code: ${mkdir_status})"
        echo "[$(date)] Attempting to check parent directory permissions..."
        ls -ld "$OUTPUT_FOLDER" 2>&1
        return 1
    fi
    
    echo "[$(date)] Output directory created successfully"
    ls -ld "$temp_output_dir"
    
    # Verify write permissions
    if [ ! -w "$temp_output_dir" ]; then
        echo "[$(date)] Error: No write permission for output directory"
        return 1
    fi
    
    # Change to script directory to run the Python script
    cd "$SCRIPT_DIR"
    
    # Double-check output directory exists before running Python
    if [ ! -d "$temp_output_dir" ]; then
        echo "[$(date)] Error: Output directory disappeared before Python execution"
        mkdir -p "$temp_output_dir"
    fi
    
    # Use the filename (without extension) as the text prompt
    local text_prompt="$basename"
    
    # Run grounded_sam_demo.py
    echo "[$(date)] Running Grounded-SAM on: ${input_path}"
    echo "[$(date)] Text prompt: ${text_prompt}"
    echo "[$(date)] Output directory: ${temp_output_dir}"
    echo "[$(date)] Verifying output directory exists..."
    ls -ld "$temp_output_dir"
    
    python grounded_sam_demo.py \
        --config GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
        --grounded_checkpoint groundingdino_swint_ogc.pth \
        --sam_checkpoint sam_vit_h_4b8939.pth \
        --input_image "$input_path" \
        --output_dir "$temp_output_dir" \
        --box_threshold 0.55 \
        --text_threshold 0.55 \
        --text_prompt "$text_prompt" \
        --device "cuda" 2>&1
    
    local exit_code=$?
    echo "[$(date)] Python script exit code: ${exit_code}"
    
    if [ $exit_code -eq 0 ]; then
        echo "[$(date)] Processing completed successfully"
        
        # List generated files for debugging
        echo "[$(date)] Files in output directory:"
        ls -la "$temp_output_dir"
        
        # Check if mask.jpg was generated and convert/save as segmap.npy
        if [ -f "$temp_output_dir/mask.jpg" ]; then
            echo "[$(date)] Converting mask to segmap.npy..."
            python -c "
import cv2
import numpy as np
mask_img = cv2.imread('$temp_output_dir/mask.jpg', cv2.IMREAD_GRAYSCALE)
np.save('$temp_output_dir/segmap.npy', mask_img)
print('Saved segmap.npy')
"
            if [ $? -eq 0 ]; then
                echo "[$(date)] Successfully created segmap.npy"
                # Add segmap.npy to .npz if it exists
                npz_file="${INPUT_FOLDER}/${basename}.npz"
                if [ -f "$npz_file" ]; then
                    echo "[$(date)] Copying $npz_file to output directory..."
                    cp "$npz_file" "$temp_output_dir/${basename}.npz"
                    echo "[$(date)] Adding segmap.npy to copied npz and saving to output..."
                    NPZ_PATH="$temp_output_dir/${basename}.npz" SEGMAP_PATH="$temp_output_dir/segmap.npy" OUT_PATH="$temp_output_dir/${basename}.npz" \
                    python -c "import numpy as np; import os; npz_path = os.environ['NPZ_PATH']; segmap_path = os.environ['SEGMAP_PATH']; out_path = os.environ['OUT_PATH']; existing = dict(np.load(npz_path)); segmap = np.load(segmap_path); existing['segmap'] = segmap; np.savez(out_path, **existing); print('Saved new npz with segmap')"
                    if [ $? -eq 0 ]; then
                        echo "[$(date)] Successfully updated npz with segmap.npy"
                    else
                        echo "[$(date)] Error: Failed to update npz with segmap.npy"
                    fi
                fi
            else
                echo "[$(date)] Error: Failed to create segmap.npy"
            fi
        else
            echo "[$(date)] Warning: mask.jpg not found in ${temp_output_dir}"
        fi
        
        # Copy corresponding .npy file from input folder if it exists
        if [ -f "$npy_file" ]; then
            echo "[$(date)] Copying ${basename}.npy to output folder..."
            cp "$npy_file" "$temp_output_dir/${basename}.npy"
        else
            echo "[$(date)] Warning: ${basename}.npy not found in input folder"
        fi
        
        # Move temp directory to final location
        local final_output_dir="${OUTPUT_FOLDER}/${basename}_${timestamp}"
        mv "$temp_output_dir" "$final_output_dir"
        echo "[$(date)] Results saved to: ${final_output_dir}"
        
        # Remove processed image from input folder
        rm "$input_path"
        echo "[$(date)] Removed ${filename} from input folder"
        
        # If .npy file exists, remove it too
        if [ -f "$npy_file" ]; then
            rm "$npy_file"
            echo "[$(date)] Removed ${basename}.npy from input folder"
        fi
        
    else
        echo "[$(date)] Error: Processing failed"
        rm -rf "$temp_output_dir"
    fi
    
    echo "[$(date)] Ready for next image..."
}

# Main watch loop
while true; do
    # Find all .jpg files in input folder
    for jpg_file in "${INPUT_FOLDER}"/*.jpg; do
        # Check if the glob matched any files
        [ -e "$jpg_file" ] || continue
        
        # Skip if already processed
        if is_processed "$jpg_file"; then
            continue
        fi
        
        # Wait a moment to ensure file is fully written
        sleep 2
        
        # Check again to ensure file still exists
        if [ -f "$jpg_file" ]; then
            process_image "$jpg_file"
        fi
    done
    
    # Sleep before next check
    sleep 1
done
