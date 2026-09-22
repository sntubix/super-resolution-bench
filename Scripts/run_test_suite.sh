#!/usr/bin/env bash

# Exit immediately if any sub-script or command fails
set -e

# Require a target video filename as the first positional argument
if [ -z "$1" ]; then
    echo "ERROR: Please provide a video filename."
    echo "Example: sudo ./run_all_and_plot.sh road4.mp4"
    exit 1
fi

# Capture positional inputs for bitrate scaling, output directory tag, and video path
INPUT_VIDEO="$1"
SCALING="$2"
DIR_LABEL="$3"

# Extract the base video filename and split into stem (VNAME) and extension (FORMAT)
VIDEO_NAME="$(basename "$INPUT_VIDEO")"
IFS='.' read -r VNAME FORMAT <<< "$VIDEO_NAME"

# Resolve reference media path and root output directory for this video
REF_PATH="$(pwd)/../Ressources/${INPUT_VIDEO}"
BASE_DIR="$(pwd)/${VNAME}_Out"

echo "=================================================="
echo " Starting Full Test Suite for: ${INPUT_VIDEO}"
echo "=================================================="

# Execute each network condition benchmark sequentially with shared arguments
echo "[1/3] Running Bandwidth test suite..."
bash bandwidth.sh "$INPUT_VIDEO" "$SCALING" "$DIR_LABEL"

echo "[2/4] Running Jitter test suite..."
bash jitter.sh "$INPUT_VIDEO" "$SCALING" "$DIR_LABEL"

echo "[3/4] Running Packet Loss test suite..."
bash packet_loss.sh "$INPUT_VIDEO" "$SCALING" "$DIR_LABEL"

echo "[4/4] Running Packet Loss test suite..."
bash unrestricted.sh "$INPUT_VIDEO" "$SCALING" "$DIR_LABEL"

echo "=================================================="
echo " All tasks successfully completed!"
echo " Results and plots saved under: ${BASE_DIR}"
echo "=================================================="