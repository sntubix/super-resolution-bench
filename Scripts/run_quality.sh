#!/usr/bin/env bash

# Abort immediately if an unhandled command fails
set -e

# Require a source video filename as the first positional argument
if [ -z "${1:-}" ]; then
    echo "ERROR: Please provide a video filename."
    echo "Example: ./run_quality.sh road1.mp4"
    exit 1
fi

# Capture target video filename and consume it before forwarding extra flags
INPUT_VIDEO="$1"
shift

# Split base filename into stem (VNAME) and extension (FORMAT)
VIDEO_NAME="$(basename "$INPUT_VIDEO")"
IFS='.' read -r VNAME FORMAT <<< "$VIDEO_NAME"

# Resolve reference video path and root directory of benchmark output MP4s
REF_PATH="$(pwd)/../Ressources/${INPUT_VIDEO}"
BASE_DIR="$(pwd)/${VNAME}_Out"

# Fail early if the reference video is missing
if [ ! -f "$REF_PATH" ]; then
    echo "ERROR: reference video not found: $REF_PATH"
    exit 1
fi

echo "Processing videos in ${BASE_DIR}..."

COUNT=0
FAILED=0

# Read candidate MP4 paths from FD 3 and redirect child stdin from /dev/null
# so interactive or stdin-reading subprocesses (such as ffmpeg) never consume
# remaining filenames from the stream.
while IFS= read -r DISTORTED_VID <&3; do
    SUBDIR="$(dirname "$DISTORTED_VID")"
    FILE_NAME="$(basename "$DISTORTED_VID")"
    STEM="${FILE_NAME%.mp4}"

    OUT_CSV="${SUBDIR}/${STEM}_quality.csv"
    METRICS_CSV="${SUBDIR}/${STEM}_metrics.csv"

    echo "Evaluating: ${FILE_NAME} ..."

    # Build compare_quality.py arguments and attach per-frame metrics when present
    ARGS=(--reference "$REF_PATH" --distorted "$DISTORTED_VID" --output-csv "$OUT_CSV")
    if [ -f "$METRICS_CSV" ]; then
        ARGS+=(--metrics-csv "$METRICS_CSV")
    else
        echo "  -> No metrics CSV found. Falling back to 1:1 frame index alignment."
    fi

    COUNT=$((COUNT + 1))
    # Forward any extra CLI flags ("$@") and record failures without aborting the loop
    python3 compare_quality.py "${ARGS[@]}" "$@" < /dev/null \
        || { echo "  WARNING: quality comparison failed for ${FILE_NAME}"; FAILED=$((FAILED + 1)); }
done 3< <(find "$BASE_DIR" -type f -name "*.mp4" | sort)

echo "=================================================="
echo " Quality computed for ${COUNT} video(s), ${FAILED} failure(s)."
echo " Results saved under: ${BASE_DIR}"
echo "=================================================="