#!/usr/bin/env bash


BENCH_DIR="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"

# GPU options only if an NVIDIA GPU is available
GPU_ARGS=()
if command -v nvidia-smi > /dev/null && nvidia-smi > /dev/null 2>&1; then
    GPU_ARGS=(--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -e NVIDIA_VISIBLE_DEVICES=all)
    echo "NVIDIA GPU detected: starting the container with GPU access."
else
    echo "No NVIDIA GPU detected: starting the container on CPU only."
fi

docker run -it --rm \
  "${GPU_ARGS[@]}" \
  --cap-add=NET_ADMIN \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "${BENCH_DIR}:/app/super-resolution-bench" \
  -w /app/super-resolution-bench/Scripts \
  ubuntu-dev