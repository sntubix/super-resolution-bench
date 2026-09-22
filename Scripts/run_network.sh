#!/usr/bin/env bash

# Exit immediately if any pipeline or command fails
set -e

# Require root privileges because network.sh configures kernel tc/netem rules
if [ "$EUID" -ne 0 ]; then
    echo "ERROR: This benchmark script must be run with sudo."
    echo "Example: sudo ./combined.sh road4.mp4"
    exit 1
fi

# Verify an input video filename was supplied as the first argument
if [ -z "${1:-}" ]; then
    echo "ERROR: Please provide a video filename."
    echo "Example: sudo ./combined.sh road4.mp4"
    exit 1
fi

# Index-aligned network profiles: index i pairs BANDWIDTHS[i], JITTERS[i], and PLOSSES[i]
# with a shared baseline LATENCY; explicit units prevent tc from defaulting to bps/us
BANDWIDTHS=(100 50 25 10 5 1)
LATENCY=1ms
JITTERS=(1ms 5ms 10ms 25ms 50ms 100ms)
PLOSSES=(0.01% 0.1% 0.3% 0.5% 1% 3%)

# Super-resolution models ("None" = un-upscaled baseline)
MODELS=(
    'None' \
    'bicubic:bicubic_gpu' \
    'qualcom:quicksrnetsmall' \
)

# Scale factors evaluated per model
SCALES=(2 3 4)

# Consume positional arguments before parsing optional flags
INPUT_VIDEO="$1"
SCALING="$2"
shift 2

# Enable post-run quality evaluation by default unless --no-quality is passed
QUALITY=1
QUALITY_ARGS=()

# Parse trailing flags and forward quality options to compare_quality.py
while [ $# -gt 0 ]; do
    case "$1" in
        --no-quality) QUALITY=0; shift ;;
        --no-vmaf)    QUALITY_ARGS+=(--no-vmaf); shift ;;
        --ffmpeg)     QUALITY_ARGS+=(--ffmpeg "${2:-}"); shift 2 ;;
        *) echo "ERROR: Unknown option: $1"; exit 1 ;;
    esac
done

# Ensure compare_quality.py exists when quality scoring is active
if [ "$QUALITY" -eq 1 ] && [ ! -f compare_quality.py ]; then
    echo "ERROR: compare_quality.py not found in $(pwd) (add --no-quality to skip it)."
    exit 1
fi

# Pass --no-live-psnr only if main.py supports it to avoid live-PSNR latency overhead
MAIN_EXTRA_ARGS=""
grep -q -- "--no-live-psnr" main.py 2>/dev/null && MAIN_EXTRA_ARGS="--no-live-psnr"

# Tear down tc emulation on any exit and report signal interrupts cleanly
trap './network.sh --stop > /dev/null 2>&1 || true' EXIT
trap 'echo; echo "Interrupted."; exit 130' INT TERM

# Run a command in the background while displaying an animated "Running..." status line
run_with_progress() {
    local completion_msg="$1"
    shift

    "$@" &
    local PID=$!

    local dots=("   " ".  " ".. " "...")
    local i=0

    # Cycle status dots while the background process is still running
    while kill -0 "$PID" 2>/dev/null; do
        printf "\rRunning%s" "${dots[$i]}"
        i=$(( (i + 1) % 4 ))
        sleep 0.4
    done

    # Capture exit status without tripping set -e before printing the result
    local STATUS=0
    wait "$PID" || STATUS=$?

    if [ "$STATUS" -eq 0 ]; then
        printf "\r\033[K%s\n" "$completion_msg"
    else
        printf "\r\033[K  FAILED (exit code %s)\n" "$STATUS"
    fi

    return "$STATUS"
}

# Compute offline quality metrics using the per-frame CSV for frame alignment; warn on failure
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

# Invoke compare_quality.py for a single test output and redirect logs to file $4
compare_quality() {
    python3 compare_quality.py \
        --reference "../Ressources/${INPUT_VIDEO}" \
        --distorted "$1" \
        --metrics-csv "$2" \
        --summary-csv "$3" \
        "${QUALITY_ARGS[@]}" \
        > "$4" 2>&1
}

echo "Starting COMBINED network benchmark sequence..."
echo "Quality: $([ "$QUALITY" -eq 1 ] && echo "on (after each test)" || echo off)"

# Extract base video stem (VNAME) and extension (FORMAT) for output paths
VIDEO_NAME="$(basename "$INPUT_VIDEO")"
IFS='.' read -r VNAME FORMAT <<< "$VIDEO_NAME"

start_time=$(date +%s%N)
FAILED_TESTS=0

# Iterate through each combined network profile index
for id in "${!BANDWIDTHS[@]}"; do
    SETUP="Setup_${id}"
    echo "=================================================="
    echo "${SETUP}: bandwidth ${BANDWIDTHS[$id]}mbit, latency ${LATENCY}, jitter ${JITTERS[$id]}, loss ${PLOSSES[$id]}"
    echo "=================================================="
    ./network.sh --bandwidth "${BANDWIDTHS[$id]}mbit" --latency "$LATENCY" \
                 --jitter "${JITTERS[$id]}" --packet-loss "${PLOSSES[$id]}" > /dev/null

    OUTPUT_DIR="${VNAME}_Out/Combined/${SETUP}"
    mkdir -p "$OUTPUT_DIR"

    # Persist the active network parameters alongside this setup's benchmark outputs
    printf "bandwidth,latency,jitter,loss\n%s,%s,%s,%s\n" \
        "${BANDWIDTHS[$id]}" "$LATENCY" "${JITTERS[$id]}" "${PLOSSES[$id]}" > "${OUTPUT_DIR}/conditions.csv"

    # Run unscaled baseline first, then each super-resolution model
    for MODEL in "${MODELS[@]}"; do

        if [ "$MODEL" == "None" ]; then
            # Baseline path: stream and record without super-resolution
            RES_DIR="${OUTPUT_DIR}/Baseline"
            mkdir -p "$RES_DIR"
            echo "--------------------------------------------------"
            echo " Test (${SETUP}) baseline without upscaling starts"

            OUT_MP4="${RES_DIR}/Test_Baseline_${SETUP}_Scale_1_input_${VIDEO_NAME}"
            # Pipe 'y\n' to answer any interactive confirmation prompt in main.py
            if run_with_progress " Baseline test completed" bash -c "printf 'y\n' | python3 main.py ${MAIN_EXTRA_ARGS} \
                --video '../Ressources/${INPUT_VIDEO}' \
                --no-stream \
                --output '${OUT_MP4}' \
                --bitrate ${BANDWIDTHS[$id]}  \
                --scaling $SCALING  \
                >> '${RES_DIR}/${SETUP}.log' 2>&1"
            then
                run_quality " Baseline quality computed" "$OUT_MP4" "${OUTPUT_DIR}/quality_runs_summary.csv"
            else
                FAILED_TESTS=$((FAILED_TESTS + 1))
            fi
        else
            # Model path: parse "provider:model" and test across configured scale factors
            IFS=':' read -r SOURCE NAME <<< "$MODEL"
            echo "--------------------------------------------------"
            echo " Test (${SETUP}) with model: ${NAME} starts"
            RES_DIR="${OUTPUT_DIR}/${NAME}"
            mkdir -p "$RES_DIR"

            for SCALE in "${SCALES[@]}"; do
                OUT_MP4="${RES_DIR}/Test_${NAME}_${SETUP}_Scale_${SCALE}_input_${VIDEO_NAME}"
                if run_with_progress "  Scale x${SCALE} completed" bash -c "printf 'y\n' | python3 main.py ${MAIN_EXTRA_ARGS} \
                    --video '../Ressources/${INPUT_VIDEO}' \
                    --model '${MODEL}' \
                    --no-stream \
                    --scale '${SCALE}' \
                    --fp16 \
                    --output '${OUT_MP4}' \
                    --bitrate ${BANDWIDTHS[$id]}  \
                    --scaling $SCALING  \
                    >> '${RES_DIR}/${SETUP}_Scale_x${SCALE}.log' 2>&1"
                then
                    run_quality "  Scale x${SCALE} quality computed" "$OUT_MP4" "${OUTPUT_DIR}/quality_runs_summary.csv"
                else
                    FAILED_TESTS=$((FAILED_TESTS + 1))
                fi

                # Allow sockets and resources to settle between scale runs
                sleep 0.5
            done
        fi

        # Short pause between model runs
        sleep 0.5
    done
done

echo "Sequence complete."
if [ "$FAILED_TESTS" -gt 0 ]; then
    echo "WARNING: ${FAILED_TESTS} test(s) failed, see the FAILED lines above and their logs."
fi
if [ "$QUALITY" -eq 1 ]; then
    echo "Quality tables: ${VNAME}_Out/Combined/Setup_*/quality_runs_summary.csv"
fi

# Capture end timestamp and compute total elapsed duration in milliseconds
end_time=$(date +%s%N)
total_ms=$(( (end_time - start_time) / 1000000 ))

# Break total elapsed milliseconds into hours, minutes, seconds, and milliseconds
hours=$(( total_ms / 3600000 ))
mins=$(( (total_ms % 3600000) / 60000 ))
secs=$(( (total_ms % 60000) / 1000 ))
ms=$(( total_ms % 1000 ))

# Print formatted duration with leading zeros
printf "Elapsed time: %02dh:%02dm:%02ds.%03dms\n" $hours $mins $secs $ms