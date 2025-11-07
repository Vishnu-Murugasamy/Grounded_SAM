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
    local npz_file="${INPUT_FOLDER}/${basename}.npz"
    
    echo "[$(date)] Detected ${filename}, starting processing..."
    
    # Mark as being processed
    mark_processed "$input_path"
    
    # Use output folder directly - no subdirectories
    echo "[$(date)] Using output directory: ${OUTPUT_FOLDER}"
    
    # Change to script directory to run the Python script
    cd "$SCRIPT_DIR"
    
    # Use the filename (without extension) as the text prompt
    local text_prompt="$basename"
    
    # Run grounded_sam_demo.py
    echo "[$(date)] Running Grounded-SAM on: ${input_path}"
    echo "[$(date)] Text prompt: ${text_prompt}"
    echo "[$(date)] Output directory: ${OUTPUT_FOLDER}"
    
    python grounded_sam_demo.py \
        --config GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
        --grounded_checkpoint groundingdino_swint_ogc.pth \
        --sam_checkpoint sam_vit_h_4b8939.pth \
        --input_image "$input_path" \
        --output_dir "$OUTPUT_FOLDER" \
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
        ls -la "$OUTPUT_FOLDER"
        
        # Check if mask.jpg was generated and convert/save as segmap.npy
        if [ -f "$OUTPUT_FOLDER/mask.jpg" ]; then
            echo "[$(date)] Converting mask to segmap.npy with resolution 480x640 and removing background..."
            python -c "
import cv2
import numpy as np
mask_img = cv2.imread('$OUTPUT_FOLDER/mask.jpg', cv2.IMREAD_GRAYSCALE)
mask_resized = cv2.resize(mask_img, (640, 480), interpolation=cv2.INTER_NEAREST)
# Find the most common value (background)
values, counts = np.unique(mask_resized, return_counts=True)
background = values[np.argmax(counts)]
segmap = np.where(mask_resized != background, mask_resized, 0)
np.save('$OUTPUT_FOLDER/segmap.npy', segmap)
print('Saved segmap.npy with shape:', segmap.shape)
"
            if [ $? -eq 0 ]; then
                echo "[$(date)] Successfully created segmap.npy (background removed)"
                # Add segmap.npy to .npz if it exists
                if [ -f "$npz_file" ]; then
                    echo "[$(date)] Adding segmap.npy to npz and saving as rgbd_image_new.npz..."
                    NPZ_PATH="$npz_file" SEGMAP_PATH="$OUTPUT_FOLDER/segmap.npy" OUT_PATH="$OUTPUT_FOLDER/rgbd_image_new.npz" \
                    python -c "import numpy as np; import os; npz_path = os.environ['NPZ_PATH']; segmap_path = os.environ['SEGMAP_PATH']; out_path = os.environ['OUT_PATH']; existing = dict(np.load(npz_path)); segmap = np.load(segmap_path); existing['segmap'] = segmap; np.savez(out_path, **existing); print('Saved rgbd_image_new.npz with segmap')"
                    if [ $? -eq 0 ]; then
                        echo "[$(date)] Successfully created rgbd_image_new.npz"
                    else
                        echo "[$(date)] Error: Failed to create rgbd_image_new.npz"
                    fi
                else
                    echo "[$(date)] Warning: ${basename}.npz not found in input folder"
                fi
            else
                echo "[$(date)] Error: Failed to create segmap.npy"
            fi
        else
            echo "[$(date)] Warning: mask.jpg not found in ${OUTPUT_FOLDER}"
        fi
        
        echo "[$(date)] Results saved to: ${OUTPUT_FOLDER}"
        
        # Remove processed image from input folder
        rm "$input_path"
        echo "[$(date)] Removed ${filename} from input folder"
        
        # Remove .npz file from input folder if it exists
        if [ -f "$npz_file" ]; then
            rm "$npz_file"
            echo "[$(date)] Removed ${basename}.npz from input folder"
        fi
        
    else
        echo "[$(date)] Error: Processing failed"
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
