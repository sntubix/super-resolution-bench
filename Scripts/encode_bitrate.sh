#!/usr/bin/env bash

# Exit immediately if any command exits with a non-zero status
set -e

# --- Privilege & Input Validation ---

# Root privileges are required for network shaping via ./network.sh
if [ "$EUID" -ne 0 ]; then
    echo "ERROR: This benchmark script must be run with sudo."
    echo "Example: sudo ./bandwidth.sh road4.mp4"
    exit 1
fi

# Require at least the input video filename
if [ -z "${1:-}" ]; then
    echo "ERROR: Please provide a video filename."
    echo "Example: sudo ./bandwidth.sh road4.mp4"
    exit 1
fi

# Positional arguments: input video file and bitrate-scaling flag ("True"/"False")
INPUT_VIDEO="$1"
SCALING="$2"
shift 2

# --- CLI Option Parsing ---

QUALITY=1          # Run post-test quality comparison by default (1 = enabled, 0 = disabled)
QUALITY_ARGS=()    # Extra options passed through to compare_quality.py

while [ $# -gt 0 ]; do
    case "$1" in
        --no-quality) QUALITY=0; shift ;;
        --no-vmaf)    QUALITY_ARGS+=(--no-vmaf); shift ;;
        --ffmpeg)     QUALITY_ARGS+=(--ffmpeg "${2:-}"); shift 2 ;;
        *) echo "ERROR: Unknown option: $1"; exit 1 ;;
    esac
done

# Verify compare_quality.py is present before starting when quality evaluation is active
if [ "$QUALITY" -eq 1 ] && [ ! -f compare_quality.py ]; then
    echo "ERROR: compare_quality.py not found in $(pwd) (add --no-quality to skip it)."
    exit 1
fi

# --- Benchmark Configuration ---

# Bitrate sweep values (Mbps); scaled by 0.75 for the base label below
BANDWIDTHs=(300 200 150 100 50 20 10 5 3 2.5 2 1.5 1 0.5)

# Models to evaluate ("None" = baseline without upscaling)
MODELS=(
    'None' \
    'bicubic:bicubic_gpu' \
    'qualcom:quicksrnetsmall' \
)

# Upscaling factors tested for non-baseline models
SCALES=(2 3 4)

# Pass --no-live-psnr only when supported by main.py
MAIN_EXTRA_ARGS=""
grep -q -- "--no-live-psnr" main.py 2>/dev/null && MAIN_EXTRA_ARGS="--no-live-psnr"

# --- Cleanup & Signal Traps ---

# Always clear network shaping rules on script exit
trap './network.sh --stop > /dev/null 2>&1 || true' EXIT

# Handle Ctrl+C / termination cleanly with exit status 130
trap 'echo; echo "Interrupted."; exit 130' INT TERM

# --- Helper Functions ---

# Evaluate a numeric expression with awk and format compactly with %g
calc() { awk "BEGIN { printf \"%g\", $1 }"; }

# Run a command in the background while showing a spinning/dotted progress line
run_with_progress() {
    local completion_msg="$1"
    shift

    "$@" &
    local PID=$!

    local dots=("   " ".  " ".. " "...")
    local i=0

    while kill -0 "$PID" 2>/dev/null; do
        printf "\rRunning%s" "${dots[$i]}"
        i=$(( (i + 1) % 4 ))
        sleep 0.4
    done

    # Capture exit code without exiting early on failure
    local STATUS=0
    wait "$PID" || STATUS=$?

    if [ "$STATUS" -eq 0 ]; then
        printf "\r\033[K%s\n" "$completion_msg"
    else
        printf "\r\033[K  FAILED (exit code %s)\n" "$STATUS"
    fi

    return "$STATUS"
}

# Run quality comparison if enabled and both the output video and metrics CSV exist
run_quality() {
    local msg="$1" out_mp4="$2" summary_csv="$3"
    [ "$QUALITY" -eq 1 ] || return 0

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

# Invoke compare_quality.py against the reference video and redirect output to log file $4
compare_quality() {
    python3 compare_quality.py \
        --reference "../Ressources/${INPUT_VIDEO}" \
        --distorted "$1" \
        --metrics-csv "$2" \
        --summary-csv "$3" \
        "${QUALITY_ARGS[@]}" \
        > "$4" 2>&1
}

# --- Main Benchmark Loop ---

echo "Starting Bandwidth benchmark sequence..."
echo "Quality: $([ "$QUALITY" -eq 1 ] && echo "on (after each test)" || echo off)"

# Split input filename into base name (VNAME) and extension (FORMAT)
VIDEO_NAME="$(basename "$INPUT_VIDEO")"
IFS='.' read -r VNAME FORMAT <<< "$VIDEO_NAME"

start_time=$(date +%s%N)
FAILED_TESTS=0

# Reset any active traffic-control rules before starting
./network.sh --stop > /dev/null

# Outer loop: iterate over configured bitrate tiers
for VALUE in "${BANDWIDTHs[@]}"; do
    LABEL="$(calc "0.75 * $VALUE")mbit"
    echo "=================================================="
    echo "Setting Bandwidth: ${LABEL}"
    echo "=================================================="
    # Keep network shaping at a fixed 300mbit ceiling during encode-bitrate sweeps
    ./network.sh --bandwidth "300mbit" > /dev/null

    OUTPUT_DIR="${VNAME}_Out/encode_br/${LABEL}"
    mkdir -p "$OUTPUT_DIR"

    # Middle loop: test baseline and each configured upscaling model
    for MODEL in "${MODELS[@]}"; do

        if [ "$MODEL" == "None" ]; then
            # Baseline branch: run main.py without upscaling
            RES_DIR="${OUTPUT_DIR}/Baseline"
            mkdir -p "$RES_DIR"
            echo "--------------------------------------------------"
            echo " Test (${LABEL}) baseline without upscaling starts"

            OUT_MP4="${RES_DIR}/Test_Baseline_BD_${LABEL}_Scale_1_input_${VIDEO_NAME}"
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
            # Model branch: split "backend:model_name" and sweep across scale factors
            IFS=':' read -r SOURCE NAME <<< "$MODEL"
            echo "--------------------------------------------------"
            echo " Test (${LABEL}) with model: ${NAME} starts"
            RES_DIR="${OUTPUT_DIR}/${NAME}"
            mkdir -p "$RES_DIR"

            for SCALE in "${SCALES[@]}"; do
                # Adjust bitrate label by 1/SCALE^2 (min 0.05 Mbps) when bitrate scaling is enabled
                RUN_LABEL="$LABEL"
                if [ "$SCALING" == "True" ]; then
                    RUN_LABEL="$(awk -v v="$VALUE" -v s="$SCALE" \
                        'BEGIN { b = 0.75 * v / (s * s); if (b < 0.05) b = 0.05; printf "%g", b }')mbit"
                fi

                OUT_MP4="${RES_DIR}/Test_${NAME}_BD_${RUN_LABEL}_Scale_${SCALE}_input_${VIDEO_NAME}"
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

                # Short pause between scale runs to let sockets/resources settle
                sleep 0.5
            done
        fi

        # Short pause between model runs
        sleep 0.5
    done
done

# --- Summary & Elapsed Time ---

echo "Sequence complete."
if [ "$FAILED_TESTS" -gt 0 ]; then
    echo "WARNING: ${FAILED_TESTS} test(s) failed, see the FAILED lines above and their logs."
fi
if [ "$QUALITY" -eq 1 ]; then
    # Note: actual CSVs are under ${VNAME}_Out/encode_br/*/quality_runs_summary.csv
    echo "Quality tables: ${VNAME}_Out/Bandwidth/*/quality_runs_summary.csv"
fi

# Capture end time
end_time=$(date +%s%N)

# Calculate duration in milliseconds
total_ms=$(( (end_time - start_time) / 1000000 ))

# Calculate hours, minutes, seconds, and remaining milliseconds
hours=$(( total_ms / 3600000 ))
mins=$(( (total_ms % 3600000) / 60000 ))
secs=$(( (total_ms % 60000) / 1000 ))
ms=$(( total_ms % 1000 ))

# Print formatted result (using %02d to ensure leading zeros)
printf "Elapsed time: %02dh:%02dm:%02ds.%03dms\n" $hours $mins $secs $ms