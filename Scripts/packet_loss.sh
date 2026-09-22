#!/usr/bin/env bash

# Exit immediately on any command error
set -e

# Require root privileges because network.sh modifies kernel traffic-control rules
if [ "$EUID" -ne 0 ]; then
    echo "ERROR: This benchmark script must be run with sudo."
    echo "Example: sudo ./packet_loss.sh road4.mp4"
    exit 1
fi

# Verify that a source video argument was provided
if [ -z "${1:-}" ]; then
    echo "ERROR: Please provide a video filename."
    echo "Example: sudo ./packet_loss.sh road4.mp4"
    exit 1
fi

# Capture positional arguments and remove them from "$@" before parsing flags
INPUT_VIDEO="$1"
SCALING="$2"
DIR_LABEL=$3
shift 3

# Enable post-test quality scoring by default unless --no-quality is passed
QUALITY=1
QUALITY_ARGS=()

# Parse optional CLI flags and collect arguments for compare_quality.py
while [ $# -gt 0 ]; do
    case "$1" in
        --no-quality) QUALITY=0; shift ;;
        --no-vmaf)    QUALITY_ARGS+=(--no-vmaf); shift ;;
        --ffmpeg)     QUALITY_ARGS+=(--ffmpeg "${2:-}"); shift 2 ;;
        *) echo "ERROR: Unknown option: $1"; exit 1 ;;
    esac
done

# Ensure compare_quality.py is present when quality evaluation is enabled
if [ "$QUALITY" -eq 1 ] && [ ! -f compare_quality.py ]; then
    echo "ERROR: compare_quality.py not found in $(pwd) (add --no-quality to skip it)."
    exit 1
fi

# Packet-loss percentages (%) to sweep across the benchmark
PLOSSs=(0.1 0.3 0.5 0.7 1 2 3)

# Super-resolution models formatted as "provider:model_name" ("None" = un-upscaled baseline)
MODELS=(
    'None' \
    'bicubic:bicubic_gpu' \
    'qualcom:quicksrnetsmall' \
)

# Upscaling factors tested for non-baseline models
SCALES=(2 3 4)

# Pass --no-live-psnr only when supported by main.py to avoid live-PSNR overhead
MAIN_EXTRA_ARGS=""
grep -q -- "--no-live-psnr" main.py 2>/dev/null && MAIN_EXTRA_ARGS="--no-live-psnr"

# Guarantee traffic-control cleanup on exit and report signal interrupts cleanly
trap './network.sh --stop > /dev/null 2>&1 || true' EXIT
trap 'echo; echo "Interrupted."; exit 130' INT TERM

# Run a command in the background while animating a "Running..." indicator
run_with_progress() {
    local completion_msg="$1"
    shift

    "$@" &
    local PID=$!

    local dots=("   " ".  " ".. " "...")
    local i=0

    # Poll until the child process exits
    while kill -0 "$PID" 2>/dev/null; do
        printf "\rRunning%s" "${dots[$i]}"
        i=$(( (i + 1) % 4 ))
        sleep 0.4
    done

    # Retrieve exit status without letting set -e abort before reporting failure
    local STATUS=0
    wait "$PID" || STATUS=$?

    if [ "$STATUS" -eq 0 ]; then
        printf "\r\033[K%s\n" "$completion_msg"
    else
        printf "\r\033[K  FAILED (exit code %s)\n" "$STATUS"
    fi

    return "$STATUS"
}

# Run offline quality scoring after a test if output MP4 and metrics CSV exist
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

# Execute compare_quality.py against the reference video and write logs to file $4
compare_quality() {
    python3 compare_quality.py \
        --reference "../Ressources/${INPUT_VIDEO}" \
        --distorted "$1" \
        --metrics-csv "$2" \
        --summary-csv "$3" \
        "${QUALITY_ARGS[@]}" \
        > "$4" 2>&1
}

echo "Starting Packet loss benchmark sequence..."
echo "Quality: $([ "$QUALITY" -eq 1 ] && echo "on (after each test)" || echo off)"

# Split the input filename into base stem (VNAME) and extension (FORMAT)
VIDEO_NAME="$(basename "$INPUT_VIDEO")"
IFS='.' read -r VNAME FORMAT <<< "$VIDEO_NAME"

start_time=$(date +%s%N)
FAILED_TESTS=0

# Clear any pre-existing network emulation rules before starting
./network.sh --stop > /dev/null

# Outer loop: apply each packet-loss rate
for VALUE in "${PLOSSs[@]}"; do
    LABEL="${VALUE}%"
    echo "=================================================="
    echo "Setting Packet Loss: ${LABEL}"
    echo "=================================================="
    ./network.sh --packet-loss "${LABEL}" > /dev/null

    # Create output directory for the current packet-loss setting
    OUTPUT_DIR="${VNAME}_Out_${DIR_LABEL}/Packet_loss/${LABEL}"
    mkdir -p "$OUTPUT_DIR"

    # Middle loop: evaluate baseline first, then each upscaling model
    for MODEL in "${MODELS[@]}"; do

        if [ "$MODEL" == "None" ]; then
            # Baseline branch: run pipeline without upscaling
            RES_DIR="${OUTPUT_DIR}/Baseline"
            mkdir -p "$RES_DIR"
            echo "--------------------------------------------------"
            echo " Test (${LABEL}) baseline without upscaling starts"

            OUT_MP4="${RES_DIR}/Test_Baseline_PLOSS_${LABEL}_Scale_1_input_${VIDEO_NAME}"
            # Feed 'y\n' to answer any interactive confirmation prompt in main.py
            if run_with_progress " Baseline test completed" bash -c "printf 'y\n' | python3 main.py ${MAIN_EXTRA_ARGS} \
                --video '../Ressources/${INPUT_VIDEO}' \
                --no-stream \
                --output '${OUT_MP4}' \
                --bitrate 300   \
                --scaling $SCALING  \
                >> '${RES_DIR}/${LABEL}.log' 2>&1"
            then
                run_quality " Baseline quality computed" "$OUT_MP4" "${OUTPUT_DIR}/quality_runs_summary.csv"
            else
                FAILED_TESTS=$((FAILED_TESTS + 1))
            fi
        else
            # Model branch: split "provider:model" and test across scale factors
            IFS=':' read -r SOURCE NAME <<< "$MODEL"
            echo "--------------------------------------------------"
            echo " Test (${LABEL}) with model: ${NAME} starts"
            RES_DIR="${OUTPUT_DIR}/${NAME}"
            mkdir -p "$RES_DIR"

            for SCALE in "${SCALES[@]}"; do
                OUT_MP4="${RES_DIR}/Test_${NAME}_PLOSS_${LABEL}_Scale_${SCALE}_input_${VIDEO_NAME}"
                if run_with_progress "  Scale x${SCALE} completed" bash -c "printf 'y\n' | python3 main.py ${MAIN_EXTRA_ARGS} \
                    --video '../Ressources/${INPUT_VIDEO}' \
                    --model '${MODEL}' \
                    --no-stream \
                    --scale '${SCALE}' \
                    --fp16 \
                    --output '${OUT_MP4}' \
                    --bitrate 300   \
                    --scaling $SCALING  \
                    >> '${RES_DIR}/${LABEL}_Scale_x${SCALE}.log' 2>&1"
                then
                    run_quality "  Scale x${SCALE} quality computed" "$OUT_MP4" "${OUTPUT_DIR}/quality_runs_summary.csv"
                else
                    FAILED_TESTS=$((FAILED_TESTS + 1))
                fi

                # Brief pause between scale runs so sockets and resources settle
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
    echo "Quality tables: ${VNAME}_Out/Packet_loss/*/quality_runs_summary.csv"
fi

# Capture end timestamp and calculate total elapsed time in milliseconds
end_time=$(date +%s%N)
total_ms=$(( (end_time - start_time) / 1000000 ))

# Convert elapsed milliseconds into hours, minutes, seconds, and milliseconds
hours=$(( total_ms / 3600000 ))
mins=$(( (total_ms % 3600000) / 60000 ))
secs=$(( (total_ms % 60000) / 1000 ))
ms=$(( total_ms % 1000 ))

# Print zero-padded elapsed duration
printf "Elapsed time: %02dh:%02dm:%02ds.%03dms\n" $hours $mins $secs $ms