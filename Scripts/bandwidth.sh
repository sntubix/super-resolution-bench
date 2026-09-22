#!/usr/bin/env bash

# Exit immediately if any command returns a non-zero status
set -e

# --- Privilege & Input Validation ---

# Traffic control (tc) / network shaping typically requires root privileges
if [ "$EUID" -ne 0 ]; then
    echo "ERROR: This benchmark script must be run with sudo."
    echo "Example: sudo ./bandwidth.sh road4.mp4"
    exit 1
fi

# Ensure at least the input video argument is provided
if [ -z "${1:-}" ]; then
    echo "ERROR: Please provide a video filename."
    echo "Example: sudo ./bandwidth.sh road4.mp4"
    exit 1
fi

# Positional parameters: video file, scaling mode/value, and output directory label
INPUT_VIDEO="$1"
SCALING="$2"
DIR_LABEL=$3
shift 3

# --- CLI Option Parsing ---

QUALITY=1          # Run quality evaluation by default (1 = enabled, 0 = disabled)
QUALITY_ARGS=()    # Extra flags forwarded to compare_quality.py

while [ $# -gt 0 ]; do
    case "$1" in
        --no-quality) QUALITY=0; shift ;;
        --no-vmaf)    QUALITY_ARGS+=(--no-vmaf); shift ;;
        --ffmpeg)     QUALITY_ARGS+=(--ffmpeg "${2:-}"); shift 2 ;;
        *) echo "ERROR: Unknown option: $1"; exit 1 ;;
    esac
done

# Verify the quality script exists if quality checks are enabled
if [ "$QUALITY" -eq 1 ] && [ ! -f compare_quality.py ]; then
    echo "ERROR: compare_quality.py not found in $(pwd) (add --no-quality to skip it)."
    exit 1
fi

# --- Benchmark Configuration ---

# Target bandwidths (in Mbps) to test sequentially
BANDWIDTHs=(100 50 20 10 5 3 2.5 2 1.5 1 0.5)

# Upscaling models formatted as "source:model_name" ("None" runs an un-upscaled baseline)
MODELS=(
    'None' \
    'bicubic:bicubic_gpu' \
    'qualcom:quicksrnetsmall' \
)

# Upscaling factors to evaluate for non-baseline models
SCALES=(2 3 4)

# Enable --no-live-psnr only if main.py supports that flag
MAIN_EXTRA_ARGS=""
grep -q -- "--no-live-psnr" main.py 2>/dev/null && MAIN_EXTRA_ARGS="--no-live-psnr"

# --- Cleanup & Signal Traps ---

# Always reset network shaping rules when the script exits (normally or via error)
trap './network.sh --stop > /dev/null 2>&1 || true' EXIT

# Print a clean message and exit with standard SIGINT/SIGTERM status (130) on interrupt
trap 'echo; echo "Interrupted."; exit 130' INT TERM

# --- Helper Functions ---

# Runs a command in the background while animating a "Running..." indicator on stdout
run_with_progress() {
    local completion_msg="$1"
    shift

    "$@" &
    local PID=$!

    local dots=("   " ".  " ".. " "...")
    local i=0

    # Poll process status until the background command finishes
    while kill -0 "$PID" 2>/dev/null; do
        printf "\rRunning%s" "${dots[$i]}"
        i=$(( (i + 1) % 4 ))
        sleep 0.4
    done

    # Capture exit code without triggering `set -e` prematurely
    local STATUS=0
    wait "$PID" || STATUS=$?

    # Overwrite the progress line (\r\033[K clears to end of line) with final status
    if [ "$STATUS" -eq 0 ]; then
        printf "\r\033[K%s\n" "$completion_msg"
    else
        printf "\r\033[K  FAILED (exit code %s)\n" "$STATUS"
    fi

    return "$STATUS"
}

# Runs quality comparison for a finished output video if quality mode is active
run_quality() {
    local msg="$1" out_mp4="$2" summary_csv="$3"
    [ "$QUALITY" -eq 1 ] || return 0

    # Derive companion metrics CSV and quality log paths from the output video filename
    local metrics_csv="${out_mp4%.*}_metrics.csv"
    local log="${out_mp4%.*}_quality.log"

    if [ ! -s "$out_mp4" ]; then
        echo "  WARNING: no output video ($(basename "$out_mp4")), quality skipped"
        return 0
    fi
    if [ ! -f "$metrics_csv" ]; then
        echo "  WARNING: no metrics CSV ($(basename "$metrics_csv")), quality skipped"
        return 0
    fi

    run_with_progress "$msg" compare_quality "$out_mp4" "$metrics_csv" "$summary_csv" "$log" \
        || echo "  WARNING: quality comparison failed, see $log"
}

# Invokes compare_quality.py with reference and distorted videos, writing logs to file $4
# Args: output mp4, metrics csv, summary csv, log (output to the log only)
compare_quality() {
    python3 compare_quality.py \
        --reference "../Ressources/${INPUT_VIDEO}" \
        --distorted "$1" \
        --metrics-csv "$2" \
        --summary-csv "$3" \
        "${QUALITY_ARGS[@]}" \
        > "$4" 2>&1
}

# --- Main Execution ---

echo "Starting Bandwidth benchmark sequence..."
echo "Quality: $([ "$QUALITY" -eq 1 ] && echo "on (after each test)" || echo off)"

# Split filename into stem (VNAME) and extension (FORMAT)
VIDEO_NAME="$(basename "$INPUT_VIDEO")"
IFS='.' read -r VNAME FORMAT <<< "$VIDEO_NAME"

start_time=$(date +%s%N)
FAILED_TESTS=0

# Clear any lingering tc rules before starting
./network.sh --stop > /dev/null

# Outer loop: apply each target bandwidth limit
for VALUE in "${BANDWIDTHs[@]}"; do
    LABEL="${VALUE}mbit"
    echo "=================================================="
    echo "Setting Bandwidth: ${LABEL}"
    echo "=================================================="
    ./network.sh --bandwidth "${LABEL}" > /dev/null

    # Create per-bandwidth output directory
    OUTPUT_DIR="${VNAME}_Out_${DIR_LABEL}/Bandwidth/${LABEL}"
    mkdir -p "$OUTPUT_DIR"

    # Middle loop: test baseline and each upscaling model
    for MODEL in "${MODELS[@]}"; do

        if [ "$MODEL" == "None" ]; then
            # Baseline branch: run main.py without a super-resolution model
            RES_DIR="${OUTPUT_DIR}/Baseline"
            mkdir -p "$RES_DIR"
            echo "--------------------------------------------------"
            echo " Test (${LABEL}) baseline without upscaling starts"

            OUT_MP4="${RES_DIR}/Test_Baseline_BD_${LABEL}_Scale_1_input_${VIDEO_NAME}"
            # Pipe 'y\n' to auto-confirm any interactive prompt in main.py
            if run_with_progress " Baseline test completed" bash -c "printf 'y\n' | python3 main.py ${MAIN_EXTRA_ARGS} \
                --video '../Ressources/${INPUT_VIDEO}' \
                --no-stream \
                --output '${OUT_MP4}' \
                --bitrate $VALUE  \
                --scaling $SCALING  \
                >> '${RES_DIR}/${LABEL}.log' 2>&1"
            then
                run_quality " Baseline quality computed" "$OUT_MP4" "${OUTPUT_DIR}/quality_runs_summary.csv"
            else
                FAILED_TESTS=$((FAILED_TESTS + 1))
            fi
        else
            # Model branch: split "source:model_name" and test across configured scales
            IFS=':' read -r SOURCE NAME <<< "$MODEL"
            echo "--------------------------------------------------"
            echo " Test (${LABEL}) with model: ${NAME} starts"
            RES_DIR="${OUTPUT_DIR}/${NAME}"
            mkdir -p "$RES_DIR"

            for SCALE in "${SCALES[@]}"; do
                OUT_MP4="${RES_DIR}/Test_${NAME}_BD_${LABEL}_Scale_${SCALE}_input_${VIDEO_NAME}"
                if run_with_progress "  Scale x${SCALE} completed" bash -c "printf 'y\n' | python3 main.py ${MAIN_EXTRA_ARGS} \
                    --video '../Ressources/${INPUT_VIDEO}' \
                    --model '${MODEL}' \
                    --no-stream \
                    --scale '${SCALE}' \
                    --fp16 \
                    --output '${OUT_MP4}' \
                    --bitrate $VALUE  \
                    --scaling $SCALING  \
                    >> '${RES_DIR}/${LABEL}_Scale_x${SCALE}.log' 2>&1"
                then
                    run_quality "  Scale x${SCALE} quality computed" "$OUT_MP4" "${OUTPUT_DIR}/quality_runs_summary.csv"
                else
                    FAILED_TESTS=$((FAILED_TESTS + 1))
                fi

                # Brief pause between scale runs to let resources/sockets settle
                sleep 0.5
            done
        fi

        # Short pause between test runs for sockets to settle
        sleep 0.5
    done
done

# --- Summary & Elapsed Time ---

echo "Sequence complete."
if [ "$FAILED_TESTS" -gt 0 ]; then
    echo "WARNING: ${FAILED_TESTS} test(s) failed, see the FAILED lines above and their logs."
fi
if [ "$QUALITY" -eq 1 ]; then
    # Note: actual CSVs are written under "${VNAME}_Out_${DIR_LABEL}/Bandwidth/*/quality_runs_summary.csv"
    echo "Quality tables: ${VNAME}_Out/Bandwidth/*/quality_runs_summary.csv"
fi

# Capture end time and compute total elapsed duration in milliseconds
end_time=$(date +%s%N)
total_ms=$(( (end_time - start_time) / 1000000 ))

# Break total milliseconds down into HH:MM:SS.mmm
hours=$(( total_ms / 3600000 ))
mins=$(( (total_ms % 3600000) / 60000 ))
secs=$(( (total_ms % 60000) / 1000 ))
ms=$(( total_ms % 1000 ))

# Print formatted result (using %02d to ensure leading zeros)
printf "Elapsed time: %02dh:%02dm:%02ds.%03dms\n" $hours $mins $secs $ms