#!/usr/bin/env bash

# Abort on any unhandled command failure
set -e

# Verify root privileges needed to manipulate network emulation rules
if [ "$EUID" -ne 0 ]; then
    echo "ERROR: This benchmark script must be run with sudo."
    echo "Example: sudo ./jitter.sh road4.mp4"
    exit 1
fi

# Require a target video file as the first argument
if [ -z "${1:-}" ]; then
    echo "ERROR: Please provide a video filename."
    echo "Example: sudo ./jitter.sh road4.mp4"
    exit 1
fi

# Read positional inputs and strip them from "$@" before parsing flags
INPUT_VIDEO="$1"
SCALING="$2"
DIR_LABEL=$3
shift 3

# Default to running quality checks unless --no-quality is supplied
QUALITY=1
QUALITY_ARGS=()

# Parse trailing CLI options and forward quality flags to compare_quality.py
while [ $# -gt 0 ]; do
    case "$1" in
        --no-quality) QUALITY=0; shift ;;
        --no-vmaf)    QUALITY_ARGS+=(--no-vmaf); shift ;;
        --ffmpeg)     QUALITY_ARGS+=(--ffmpeg "${2:-}"); shift 2 ;;
        *) echo "ERROR: Unknown option: $1"; exit 1 ;;
    esac
done

# Confirm the quality evaluation script is available in the working directory
if [ "$QUALITY" -eq 1 ] && [ ! -f compare_quality.py ]; then
    echo "ERROR: compare_quality.py not found in $(pwd) (add --no-quality to skip it)."
    exit 1
fi

# Jitter sweep values (ms) paired with a constant baseline link delay
JITTERS=(5 10 20 30 40 50 100)
LATENCY=100ms

# Candidate upscaling models ("None" represents the unscaled baseline)
MODELS=(
    'None' \
    'bicubic:bicubic_gpu' \
    'qualcom:quicksrnetsmall' \
)

# Upscaling factors evaluated for each model
SCALES=(2 3 4)

# Pass --no-live-psnr only if supported by main.py
MAIN_EXTRA_ARGS=""
grep -q -- "--no-live-psnr" main.py 2>/dev/null && MAIN_EXTRA_ARGS="--no-live-psnr"

# Ensure network emulation is torn down on exit and report interrupts cleanly
trap './network.sh --stop > /dev/null 2>&1 || true' EXIT
trap 'echo; echo "Interrupted."; exit 130' INT TERM

# Execute a command in the background while rendering a dot spinner
run_with_progress() {
    local completion_msg="$1"
    shift

    "$@" &
    local PID=$!

    local dots=("   " ".  " ".. " "...")
    local i=0

    # Animate progress while the child process stays alive
    while kill -0 "$PID" 2>/dev/null; do
        printf "\rRunning%s" "${dots[$i]}"
        i=$(( (i + 1) % 4 ))
        sleep 0.4
    done

    # Collect child exit status without tripping set -e
    local STATUS=0
    wait "$PID" || STATUS=$?

    if [ "$STATUS" -eq 0 ]; then
        printf "\r\033[K%s\n" "$completion_msg"
    else
        printf "\r\033[K  FAILED (exit code %s)\n" "$STATUS"
    fi

    return "$STATUS"
}

# Run post-test quality scoring when artifacts exist; log warnings instead of aborting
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

# Invoke compare_quality.py and direct all stdout/stderr to the specified log file
compare_quality() {
    python3 compare_quality.py \
        --reference "../Ressources/${INPUT_VIDEO}" \
        --distorted "$1" \
        --metrics-csv "$2" \
        --summary-csv "$3" \
        "${QUALITY_ARGS[@]}" \
        > "$4" 2>&1
}

echo "Starting Jitter benchmark sequence..."
echo "Quality: $([ "$QUALITY" -eq 1 ] && echo "on (after each test)" || echo off)"

# Split the input filename into stem (VNAME) and extension (FORMAT)
VIDEO_NAME="$(basename "$INPUT_VIDEO")"
IFS='.' read -r VNAME FORMAT <<< "$VIDEO_NAME"

start_time=$(date +%s%N)
FAILED_TESTS=0

# Reset any active traffic shaping rules before starting the sweep
./network.sh --stop > /dev/null

# Iterate over each jitter setting
for VALUE in "${JITTERS[@]}"; do
    LABEL="${VALUE}ms"
    echo "=================================================="
    echo "Setting Jitter: ${LABEL} (latency ${LATENCY})"
    echo "=================================================="
    ./network.sh --latency "$LATENCY" --jitter "${LABEL}" > /dev/null

    # Prepare directory for outputs under the current jitter level
    OUTPUT_DIR="${VNAME}_Out_${DIR_LABEL}/Jitter/${LABEL}"
    mkdir -p "$OUTPUT_DIR"

    # Run baseline first, then each upscaling model
    for MODEL in "${MODELS[@]}"; do

        if [ "$MODEL" == "None" ]; then
            # Baseline path: run pipeline without upscaling
            RES_DIR="${OUTPUT_DIR}/Baseline"
            mkdir -p "$RES_DIR"
            echo "--------------------------------------------------"
            echo " Test (${LABEL}) baseline without upscaling starts"

            OUT_MP4="${RES_DIR}/Test_Baseline_JIT_${LABEL}_Scale_1_input_${VIDEO_NAME}"
            if run_with_progress " Baseline test completed" bash -c "printf 'y\n' | python3 main.py ${MAIN_EXTRA_ARGS} \
                --video '../Ressources/${INPUT_VIDEO}' \
                --no-stream \
                --output '${OUT_MP4}' \
                --bitrate 300 \
                --scaling $SCALING  \
                >> '${RES_DIR}/${LABEL}.log' 2>&1"
            then
                run_quality " Baseline quality computed" "$OUT_MP4" "${OUTPUT_DIR}/quality_runs_summary.csv"
            else
                FAILED_TESTS=$((FAILED_TESTS + 1))
            fi
        else
            # Model path: split "provider:model" and test across configured scale factors
            IFS=':' read -r SOURCE NAME <<< "$MODEL"
            echo "--------------------------------------------------"
            echo " Test (${LABEL}) with model: ${NAME} starts"
            RES_DIR="${OUTPUT_DIR}/${NAME}"
            mkdir -p "$RES_DIR"

            for SCALE in "${SCALES[@]}"; do
                OUT_MP4="${RES_DIR}/Test_${NAME}_JIT_${LABEL}_Scale_${SCALE}_input_${VIDEO_NAME}"
                if run_with_progress "  Scale x${SCALE} completed" bash -c "printf 'y\n' | python3 main.py ${MAIN_EXTRA_ARGS} \
                    --video '../Ressources/${INPUT_VIDEO}' \
                    --model '${MODEL}' \
                    --no-stream \
                    --scale '${SCALE}' \
                    --fp16 \
                    --output '${OUT_MP4}' \
                    --bitrate 300  \
                    --scaling $SCALING  \
                    >> '${RES_DIR}/${LABEL}_Scale_x${SCALE}.log' 2>&1"
                then
                    run_quality "  Scale x${SCALE} quality computed" "$OUT_MP4" "${OUTPUT_DIR}/quality_runs_summary.csv"
                else
                    FAILED_TESTS=$((FAILED_TESTS + 1))
                fi

                # Allow sockets and resources to settle between scale runs
                sleep 0.5
            done
        fi

        # Brief pause between model runs
        sleep 0.5
    done
done

echo "Sequence complete."
if [ "$FAILED_TESTS" -gt 0 ]; then
    echo "WARNING: ${FAILED_TESTS} test(s) failed, see the FAILED lines above and their logs."
fi
if [ "$QUALITY" -eq 1 ]; then
    echo "Quality tables: ${VNAME}_Out/Jitter/*/quality_runs_summary.csv"
fi

# Record completion timestamp and compute elapsed duration in milliseconds
end_time=$(date +%s%N)
total_ms=$(( (end_time - start_time) / 1000000 ))

# Convert elapsed milliseconds into hours, minutes, seconds, and milliseconds
hours=$(( total_ms / 3600000 ))
mins=$(( (total_ms % 3600000) / 60000 ))
secs=$(( (total_ms % 60000) / 1000 ))
ms=$(( total_ms % 1000 ))

# Display total runtime zero-padded to two digits per unit
printf "Elapsed time: %02dh:%02dm:%02ds.%03dms\n" $hours $mins $secs $ms