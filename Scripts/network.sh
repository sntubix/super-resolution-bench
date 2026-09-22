#!/usr/bin/env bash

# Exit immediately if any command returns a non-zero status
set -e

# Target network interface for traffic control (loopback for local testing)
IFACE="lo"

# Static network emulation parameters
BANDWIDTH=""
LATENCY=""
JITTER=""
PACKET_LOSS=""

# Dynamic mobile simulation settings
SIM_PROFILE=""
INTERVAL=5
SEED=""
CSV_FILE=""

usage() {
    # Print CLI usage, supported flags, and example invocations
    echo "Usage:"
    echo
    echo " sudo ./network.sh [options]"
    echo
    echo "Options:"
    echo " --bandwidth RATE     Bandwidth limit, e.g. 2mbit, 10mbit"
    echo " --latency TIME       Latency, e.g. 10ms, 50ms"
    echo " --jitter TIME        Jitter, e.g. 1ms, 5ms"
    echo " --packet-loss RATE   Packet loss, e.g. 1%, 5%"
    echo " --loss RATE          Alias for --packet-loss"
    echo " --sim PROFILE        Simulate a mobile network: 4G or 5G"
    echo "                      (values change randomly within typical ranges)"
    echo " --interval SECONDS   Seconds between changes in --sim mode (default: 5)"
    echo " --seed N             Same seed = same sequence of values in --sim mode"
    echo " --csv FILE           In --sim mode, log each change to FILE (epoch timestamps)"
    echo " --stop               Remove network emulation"
    echo " -h, --help           Show this help"
    echo
    echo "Examples:"
    echo
    echo " sudo ./network.sh --bandwidth 2mbit --jitter 1ms --latency 1ms --packet-loss 1%"
    echo
    echo " sudo ./network.sh --bandwidth 10mbit --latency 50ms"
    echo
    echo " sudo ./network.sh --sim 4G"
    echo
    echo " sudo ./network.sh --sim 5G --interval 2"
    echo
    echo " sudo ./network.sh --stop"
}

check_root() {
    # tc root qdisc manipulation requires root privileges
    if [ "$EUID" -ne 0 ]; then
        echo "ERROR: This script must be run with sudo."
        echo
        echo "Example:"
        echo " sudo ./network.sh --bandwidth 2mbit"
        exit 1
    fi
}

stop_previous() {
    echo "Removing previous tc configuration..."

    # Ignore errors if no root qdisc is currently attached
    tc qdisc del dev "$IFACE" root 2>/dev/null || true

    echo "Previous configuration removed."
}

apply_network() {
    echo "Applying network emulation:"
    echo "  Interface : $IFACE"
    [ -n "$BANDWIDTH" ] && echo "  Bandwidth : $BANDWIDTH"
    [ -n "$LATENCY" ] && echo "  Latency   : $LATENCY"
    [ -n "$JITTER" ] && echo "  Jitter    : $JITTER"
    [ -n "$PACKET_LOSS" ] && echo "  Loss      : $PACKET_LOSS"

    # Build netem arguments incrementally from provided flags
    NETEM_ARGS=""

    if [ -n "$BANDWIDTH" ]; then
        NETEM_ARGS="rate $BANDWIDTH"
    fi

    # netem requires a base delay whenever jitter is specified
    if [ -n "$LATENCY" ]; then
        NETEM_ARGS="$NETEM_ARGS delay $LATENCY"
        if [ -n "$JITTER" ]; then
            NETEM_ARGS="$NETEM_ARGS $JITTER"
        fi
    elif [ -n "$JITTER" ]; then
        echo "ERROR: --jitter requires --latency"
        exit 1
    fi

    if [ -n "$PACKET_LOSS" ]; then
        NETEM_ARGS="$NETEM_ARGS loss $PACKET_LOSS"
    fi

    if [ -z "$NETEM_ARGS" ]; then
        echo "ERROR: no options given -- nothing to apply"
        exit 1
    fi

    # Cap queued packets in netem to bound buffering delay
    NETEM_ARGS="$NETEM_ARGS limit 100"

    tc qdisc add dev "$IFACE" root netem $NETEM_ARGS
}

load_profile() {
    # Populate min/max parameter ranges for the requested cellular profile
    case "${1^^}" in
        4G)
            BW_MIN=5;    BW_MAX=30       # mbit
            LAT_MIN=30;  LAT_MAX=70      # ms
            JIT_MIN=5;   JIT_MAX=20      # ms
            LOSS_MIN=0;  LOSS_MAX=100    # 0.00% - 1.00%
            ;;
        5G)
            BW_MIN=50;   BW_MAX=300      # mbit
            LAT_MIN=10;  LAT_MAX=30      # ms
            JIT_MIN=1;   JIT_MAX=5       # ms
            LOSS_MIN=0;  LOSS_MAX=50     # 0.00% - 0.50%
            ;;
        *)
            echo "ERROR: unknown --sim profile '$1' (use 4G or 5G)"
            exit 1
            ;;
    esac
}

rand_range() {
    # Set RAND to an inclusive integer in [$1, $2] using bash's RANDOM generator
    RAND=$(( $1 + RANDOM % ($2 - $1 + 1) ))
}

run_sim() {
    load_profile "$SIM_PROFILE"

    # Seed bash RANDOM for reproducible simulation runs when requested
    if [ -n "$SEED" ]; then
        RANDOM=$SEED
    fi

    echo "Simulating ${SIM_PROFILE^^} on $IFACE (new values every ${INTERVAL}s)"
    echo "  Bandwidth : ${BW_MIN}-${BW_MAX} mbit"
    echo "  Latency   : ${LAT_MIN}-${LAT_MAX} ms"
    echo "  Jitter    : ${JIT_MIN}-${JIT_MAX} ms"
    printf "  Loss      : %d.%02d-%d.%02d %%\n" \
        $((LOSS_MIN / 100)) $((LOSS_MIN % 100)) $((LOSS_MAX / 100)) $((LOSS_MAX % 100))
    echo "Press Ctrl+C to stop and remove the emulation."
    echo

    # Clean up tc emulation when interrupted or terminated
    trap 'echo; stop_previous; exit 0' INT TERM

    # Write CSV header before entering the sampling loop
    if [ -n "$CSV_FILE" ]; then
        echo "timestamp,profile,bandwidth_mbit,latency_ms,jitter_ms,loss_pct" > "$CSV_FILE"
    fi

    local first=1
    while true; do
        local bw lat jit loss_c loss
        rand_range "$BW_MIN" "$BW_MAX";     bw=$RAND
        rand_range "$LAT_MIN" "$LAT_MAX";   lat=$RAND
        rand_range "$JIT_MIN" "$JIT_MAX";   jit=$RAND
        # Loss is sampled in hundredths of a percent (basis points) and formatted as X.XX%
        rand_range "$LOSS_MIN" "$LOSS_MAX"; loss_c=$RAND
        loss=$(printf "%d.%02d" $((loss_c / 100)) $((loss_c % 100)))

        local args="rate ${bw}mbit delay ${lat}ms ${jit}ms loss ${loss}%"

        # Add qdisc on the first iteration, then update parameters in-place
        if [ "$first" -eq 1 ]; then
            tc qdisc add dev "$IFACE" root netem $args
            first=0
        else
            tc qdisc change dev "$IFACE" root netem $args
        fi

        if [ -n "$CSV_FILE" ]; then
            echo "$(date +%s.%N),${SIM_PROFILE^^},$bw,$lat,$jit,$loss" >> "$CSV_FILE"
        fi

        printf "[%s] %s  bw=%4s mbit  latency=%3s ms  jitter=%2s ms  loss=%s%%\n" \
            "$(date +%H:%M:%S)" "${SIM_PROFILE^^}" "$bw" "$lat" "$jit" "$loss"

        sleep "$INTERVAL"
    done
}

# Parse CLI flags and validate required arguments
while [ $# -gt 0 ]; do

case "$1" in

    --bandwidth|--bandwith)
        if [ -z "${2:-}" ]; then
            echo "ERROR: --bandwidth requires a value"
            exit 1
        fi
        BANDWIDTH="$2"
        shift 2
        ;;

    --latency)
        if [ -z "${2:-}" ]; then
            echo "ERROR: --latency requires a value"
            exit 1
        fi
        LATENCY="$2"
        shift 2
        ;;

    --jitter)
        if [ -z "${2:-}" ]; then
            echo "ERROR: --jitter requires a value"
            exit 1
        fi
        JITTER="$2"
        shift 2
        ;;

    --packet-loss|--loss)
        if [ -z "${2:-}" ]; then
            echo "ERROR: --packet-loss requires a value"
            exit 1
        fi
        PACKET_LOSS="$2"
        shift 2
        ;;

    --sim)
        if [ -z "${2:-}" ]; then
            echo "ERROR: --sim requires a profile (4G or 5G)"
            exit 1
        fi
        SIM_PROFILE="$2"
        shift 2
        ;;

    --interval)
        if ! [[ "${2:-}" =~ ^[0-9]+$ ]] || [ "$2" -lt 1 ]; then
            echo "ERROR: --interval requires a whole number of seconds (>= 1)"
            exit 1
        fi
        INTERVAL="$2"
        shift 2
        ;;

    --seed)
        if ! [[ "${2:-}" =~ ^[0-9]+$ ]]; then
            echo "ERROR: --seed requires a whole number"
            exit 1
        fi
        SEED="$2"
        shift 2
        ;;

    --csv)
        if [ -z "${2:-}" ]; then
            echo "ERROR: --csv requires a file path"
            exit 1
        fi
        CSV_FILE="$2"
        shift 2
        ;;

    --burst)
        # Accepted for backward compatibility only; netem does not use a TBF burst parameter
        echo "NOTE: --burst is ignored -- netem's rate option has no burst"
        echo "      concept (that's tbf-specific); this script no longer uses tbf."
        shift 2
        ;;

    --stop)
        check_root
        stop_previous
        exit 0
        ;;

    -h|--help)
        usage
        exit 0
        ;;

    *)
        echo "ERROR: Unknown option: $1"
        echo
        usage
        exit 1
        ;;

esac

done

#============================================================
# Main
#============================================================

check_root

# Start from a clean qdisc state
stop_previous

# Run dynamic simulation loop if --sim was set, otherwise apply static netem rules
if [ -n "$SIM_PROFILE" ]; then
    if [ -n "$BANDWIDTH$LATENCY$JITTER$PACKET_LOSS" ]; then
        echo "NOTE: --bandwidth/--latency/--jitter/--loss are ignored in --sim mode."
    fi
    run_sim     # runs until Ctrl+C
fi

apply_network

echo
echo "--------------------------------------------------"
echo "Current network configuration:"
echo "--------------------------------------------------"

tc qdisc show dev "$IFACE"

echo
echo "Network emulation applied successfully."
echo