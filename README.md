# H.264 UDP Video Streaming with Super-Resolution: Latency and Quality Benchmark System

The system includes:

- An H.264 video streaming pipeline over UDP, with an optional live Qt interface
- Receiver-side super-resolution (SR) upscaling with several model backends
- Network emulation with `tc netem` (bandwidth, latency, jitter, packet loss, 4G/5G simulation)
- Automated benchmark sweeps for each network condition
- Per-frame latency breakdown and offline quality evaluation (PSNR, VMAF)

The pipeline sends a **downscaled** stream (1/2, 1/3 or 1/4 of 1280×720) to save bandwidth, and the receiver rebuilds a 1280×720 picture with an upscaler. Each configuration is compared against a full-resolution baseline with no upscaling.

This README covers installing, configuring and running the whole system.

### Abbreviations
- SR : Super-Resolution
- PSNR : Peak Signal-to-Noise Ratio
- VMAF : Video Multi-Method Assessment Fusion
- GOP : Group Of Pictures
- KF : Keyframe
- netem : Linux network emulator (`tc` queueing discipline)

---

# 1. Repository Structure

---

```
.
├── docker/
│   └── Dockerfile
├── Models/
│   └── <name>_x<scale>.pt          # Exported TorchScript SR models
├── Ressources/
│   └── <video>.mp4                 # Source / reference videos
└── script/
    ├── main.py                     # Entry point (GUI or headless)
    ├── video_server.py             # Capture, resize, H.264 encode, UDP send
    ├── video_client.py             # UDP receive, jitter buffer, decode, upscale
    ├── upscaler.py                 # SR model loaders and timing wrapper
    ├── utils.py                    # Model loading helper
    ├── metrics.py                  # Lossless MP4 writer and metrics CSV/summaries
    ├── latency_ui.py               # Qt live view with statistics
    ├── quality.py                  # PSNR and frame reader
    ├── compare_quality.py          # Offline PSNR/VMAF evaluation
    ├── network.sh                  # tc/netem network emulation
    ├── bandwidth.sh                # Bandwidth sweep
    ├── jitter.sh                   # Jitter sweep
    ├── packet_loss.sh              # Packet-loss sweep
    ├── unrestricted.sh             # No network emulation
    ├── run_network.sh              # Combined network conditions
    ├── encode_bitrate.sh           # Encoder bitrate sweep
    ├── run_test_suite.sh           # Full test suite
    └── run_quality.sh              # Batch quality recomputation
```

- **Note: the scripts use relative paths (`../Ressources/`, `../Models/`), so always run them from inside the `script/` folder.**

---

# 2. Environment Setup

---

### Build the Docker image
- [In repository root](#1-repository-structure)
  ```bash
  docker build -f docker/Dockerfile -t sr-streaming .
  ```

### Container requirements
- GPU access for CUDA inference and NVENC encoding
- The `NET_ADMIN` capability so that `tc` can apply netem rules
- Check `docker/Dockerfile` for the exact run options it expects

### Native installation (without Docker)
- Linux with the `sch_netem` kernel module available
- `sudo` rights for every script that changes network emulation
- Optional: an NVIDIA GPU with CUDA

---

# 3. Required Packages

---

- Install the system packages:
  ```bash
  sudo apt install iproute2 ffmpeg python3 python3-pip
  ```

- Install the Python packages:
  ```bash
  pip install numpy opencv-python av torch torchvision
  ```

- Optional packages, depending on the models and mode you use:
  ```bash
  pip install PySide6            # GUI mode (PyQt6 or PyQt5 also work)
  pip install qai_hub_models     # Qualcomm QuickSRNet
  pip install torchsr            # NinaSR, CARN-M
  pip install super-image        # PAN
  ```

  ### Package Overview
  | Package | Purpose |
  |--------|----------|
  | **iproute2** | `tc` command for netem network emulation |
  | **ffmpeg** | Video tooling. VMAF needs a build with `libvmaf` (`ffmpeg-vmaf` is used if it is installed) |
  | **av** (PyAV) | H.264 encoding/decoding and writing the lossless output |
  | **opencv-python**, **numpy** | Frame capture, resizing, PSNR |
  | **torch**, **torchvision** | SR model inference |
  | **PySide6 / PyQt6 / PyQt5** | Live GUI (not needed in headless mode) |
  | **qai_hub_models**, **torchsr**, **super-image** | Pretrained SR model sources |

---

# 4. Network Emulation

---

- [In script folder](#1-repository-structure)
- Emulation is applied to the loopback interface (`lo`), because the server and client run on the same machine.

### Apply static conditions
  ```bash
  sudo ./network.sh --bandwidth 2mbit --latency 10ms --jitter 5ms --packet-loss 1%
  ```

### Simulate a mobile network
- Picks new random values within typical 4G or 5G ranges every `--interval` seconds
  ```bash
  sudo ./network.sh --sim 4G --interval 5 --seed 42 --csv sim.csv
  ```

  #### Simulation ranges
  | Profile | Bandwidth | Latency | Jitter | Loss |
  |:---:|:---:|:---:|:---:|:---:|
  | **4G** | 5–30 mbit | 30–70 ms | 5–20 ms | 0–1.00 % |
  | **5G** | 50–300 mbit | 10–30 ms | 1–5 ms | 0–0.50 % |

### Check the current configuration
  ```bash
  tc qdisc show dev lo
  ```

### Remove emulation
  ```bash
  sudo ./network.sh --stop
  ```

### Notes
- **`--jitter` requires `--latency`**
- The netem queue is limited to 100 packets
- Every benchmark script removes the emulation automatically when it exits

---

# 5. Run the Pipeline

---

- [In script folder](#1-repository-structure)

## 5.1. Live GUI mode
  ```bash
  # No upscaling
  python3 main.py --video ../Ressources/road4.mp4

  # Stream at 1/2 resolution, upscale with QuickSRNet-Small in FP16
  python3 main.py --video ../Ressources/road4.mp4 --model qualcom:quicksrnetsmall --scale 2 --fp16
  ```

## 5.2. Headless mode
- Writes a lossless MP4 and a per-frame metrics CSV instead of opening a window
  ```bash
  python3 main.py --video ../Ressources/road4.mp4 --model bicubic:bicubic_gpu --scale 3 \
      --no-stream --output out.mp4
  ```

## 5.3. Options
  | Option | Default | Description |
  |---|---|---|
  | `--video PATH` | *(required)* | Input video |
  | `--model SOURCE:NAME` | none | SR model. The scale is appended automatically |
  | `--scale N` | 1 | Resolution divider (1 = 1280×720, 2 = 640×360, …) |
  | `--fp16` | off | Run the model in FP16 |
  | `--warmup N` | 200 | Warm-up iterations before streaming |
  | `--no-stream` | off | Headless mode |
  | `--output PATH` | auto | Output MP4 path |
  | `--metrics-csv PATH` | `<output>_metrics.csv` | Per-frame metrics. `""` disables it |
  | `--summary-csv PATH` | `runs_summary.csv` | Cross-run latency summary table |
  | `--bitrate X` | 300 | Encoder bitrate argument (see [Notes](#65-notes)) |
  | `--scaling P` | 0 | Bitrate is divided by `scale ** P` |
  | `--reorder-timeout-ms T` | 100 | Time the receiver waits for missing fragments |

## 5.4. Super-resolution models
  | Source | Example | Loaded from |
  |---|---|---|
  | `bicubic` | `bicubic:bicubic_gpu` | Bicubic interpolation (PyTorch on GPU, OpenCV on CPU) |
  | `qualcom` | `qualcom:quicksrnetsmall` | `qai_hub_models` pretrained weights |
  | `exported` | `exported:fsrcnn` | `../Models/<name>_x<scale>.pt` (TorchScript) |
  | `torchsr` | `torchsr:ninasr_b0` | `torchsr` pretrained models |
  | `super-image` | `super-image:pan` | `eugenesiow/pan` |

- FSRCNN and ESPCN only upscale the luminance (Y) channel. The chroma channels are upscaled with bicubic interpolation.

### Benchmark model inference alone
  ```bash
  python3 upscaler.py
  ```
- Warms up each model at ×2, ×3 and ×4 and prints the steady-state pre-processing, inference and post-processing times.

---

# 6. Run Benchmarks

---

- [In script folder](#1-repository-structure)

Each sweep script runs the **baseline** first (no upscaling, scale 1). It then runs every model in `MODELS` at every scale in `SCALES` for each network condition, and computes quality after each test.

  ```bash
  MODELS=(
      'None' \
      'bicubic:bicubic_gpu' \
      'qualcom:quicksrnetsmall' \
  )
  SCALES=(2 3 4)
  ```

## 6.1. Arguments
  ```bash
  sudo ./<script>.sh <video> <scaling> <dir_label> [--no-quality] [--no-vmaf] [--ffmpeg /path/to/ffmpeg]
  ```
  | Argument | Description |
  |---|---|
  | `<video>` | File name inside `Ressources/` (e.g. `road4.mp4`) |
  | `<scaling>` | Bitrate scaling exponent passed to `--scaling` |
  | `<dir_label>` | Suffix of the output folder `<video_stem>_Out_<dir_label>/` |
  | `--no-quality` | Skip PSNR/VMAF after each test |
  | `--no-vmaf` | Compute PSNR only |
  | `--ffmpeg PATH` | FFmpeg binary built with `libvmaf` |

## 6.2. Sweep scripts
  | Script | Conditions | Output folder |
  |---|---|---|
  | `bandwidth.sh` | 100, 50, 20, 10, 5, 3, 2.5, 2, 1.5, 1, 0.5 mbit | `<stem>_Out_<label>/Bandwidth/` |
  | `jitter.sh` | 5, 10, 20, 30, 40, 50, 100 ms jitter on 100 ms latency | `<stem>_Out_<label>/Jitter/` |
  | `packet_loss.sh` | 0.1, 0.3, 0.5, 0.7, 1, 2, 3 % | `<stem>_Out_<label>/Packet_loss/` |
  | `unrestricted.sh` | No emulation | `<stem>_Out_<label>/Unrestricted/` |

### Run the full suite
- Runs bandwidth, jitter, packet loss and unrestricted in sequence
  ```bash
  sudo ./run_test_suite.sh road4.mp4 2 exp1
  ```

## 6.3. Additional scripts
- These scripts take only `<video> <scaling>`
  | Script | Conditions | Output folder |
  |---|---|---|
  | `run_network.sh` | 6 combined setups (bandwidth + 1 ms latency + jitter + loss) | `<stem>_Out/Combined/Setup_<i>/` |
  | `encode_bitrate.sh` | Encoder bitrate sweep on a fixed 300 mbit link | `<stem>_Out/encode_br/` |

  #### Combined setups (`run_network.sh`)
  | Setup | Bandwidth | Jitter | Loss |
  |:---:|:---:|:---:|:---:|
  | 0 | 100 mbit | 1 ms | 0.01 % |
  | 1 | 50 mbit | 5 ms | 0.1 % |
  | 2 | 25 mbit | 10 ms | 0.3 % |
  | 3 | 10 mbit | 25 ms | 0.5 % |
  | 4 | 5 mbit | 50 ms | 1 % |
  | 5 | 1 mbit | 100 ms | 3 % |

## 6.4. Output data
Each condition folder contains one subfolder per model (`Baseline/`, `bicubic_gpu/`, `quicksrnetsmall/`). Each test inside it produces:

  | File | Content |
  |---|---|
  | `Test_<model>_..._Scale_<s>_input_<video>.mp4` | Lossless output video (libx264rgb, CRF 0) |
  | `..._metrics.csv` | Per-frame latency breakdown, fragment counts, loss counters |
  | `..._metrics_summary.json` | Statistics for each latency metric (mean, std, min, median, p90, p95, p99, max) |
  | `runs_summary.csv` | One summary row per run |
  | `..._quality.csv` | Per-frame PSNR and VMAF |
  | `..._quality_summary.json` | PSNR and VMAF statistics |
  | `*.log` | Pipeline and quality logs |

- Each condition folder also gets a `quality_runs_summary.csv` that compares every model and scale.

## 6.5. Notes
- **Encoder bitrate:** `VideoServer` currently ignores the `bitrate` argument. It always starts from `BITRATE_THRESH = 2.5` Mbps and divides that by `scale ** scaling`.
- **`--scaling` default:** the help text says the default is 2, but the actual default is 0.
- **`run_quality.sh`** only scans `<stem>_Out/`. It does not look in the `<stem>_Out_<label>/` folders.
- **`run_test_suite.sh`** stops at the first failing script (`set -e`).
- **Synchronisation:** if `BENCH_READY_FILE` and `BENCH_GO_FILE` are set, headless `main.py` creates the ready file after the model has loaded and waits for the go file before it starts streaming.

---

# 7. Quality Evaluation

---

- [In script folder](#1-repository-structure)

### Evaluate a single output
  ```bash
  python3 compare_quality.py \
      --reference ../Ressources/road4.mp4 \
      --distorted out.mp4 \
      --metrics-csv out_metrics.csv
  ```

### Recompute quality for all outputs of a video
  ```bash
  ./run_quality.sh road4.mp4 [--no-vmaf]
  ```

### Frame alignment
- Frames lost in the network are missing from the output video, so output frame *i* does not always match reference frame *i*.
- `compare_quality.py` uses the `src_frame_idx` column of the metrics CSV to match each output frame with its source frame.
- **Without `--metrics-csv` it falls back to 1:1 alignment, which is only correct when no frame was lost.**

### Options
  | Option | Default | Description |
  |---|---|---|
  | `--vmaf-height` | 1080 | Both videos are upscaled to this height before VMAF (`0` = native resolution) |
  | `--vmaf-threads` | all cores | libvmaf threads |
  | `--no-vmaf` | off | PSNR only |
  | `--output-csv` | `<distorted>_quality.csv` | Per-frame output |
  | `--summary-csv` | `quality_runs_summary.csv` | Cross-run table |

---

# 8. Latency Breakdown

---

The pipeline has the following structure:

| Capture | → | Encoding | → | Transfer | → | Reassembly | → | Decoding | → | Upscaling | → | Output |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Video file | | Resize + H.264 | | UDP (≤1200 B datagrams) | | Jitter buffer | | H.264 + concealment | | SR model | | Display / MP4 |

### Per-frame metrics (`*_metrics.csv`)

* **Encode preparation / encode:** resizing and colour conversion, then the H.264 encode call.
* **Server wait:** time from capture to the first fragment being sent, minus the encode time. This is the time the frame spends held in the encoder or waiting in the send queue.
* **Network:** time from the first fragment sent to the last fragment received.
* **Jitter buffer:** time from the last fragment received to the frame being passed to the decoder (reassembly and reordering).
* **Decoder hold:** time the decoder keeps a picture before outputting it, minus the decode call itself.
* **Decode:** the decode call plus conversion to BGR.
* **SR pre-processing / inference / post-processing:** the three stages of the upscaler, each timed with CUDA synchronisation.
* **Total:** time from capture to the output frame.
* **Unaccounted:** the total minus the sum of every measured stage.

### Loss handling

* Frames are split into UDP fragments. Each fragment has a header with the sequence number, fragment index and count, keyframe flag, source index, timestamps and encode times.
* The receiver waits up to `--reorder-timeout-ms` for missing fragments once later frames have arrived. After that it decodes whatever it has, skipping to the next Annex-B start code after each gap.
* The decoder runs with error concealment (`guess_mvs+deblock+favor_inter`) and outputs damaged frames instead of dropping them.
* Each frame is counted as **complete**, **incomplete**, **lost**, **undecodable** or **flagged corrupt**.

### Encoder settings

* NVENC (CBR, ultra-low-latency) when it is available, otherwise libx264 (`veryfast`, `zerolatency`)
* GOP 30, no B-frames, SPS/PPS repeated on every keyframe

> **Note:** All raw data and results are written to the `<video_stem>_Out*/` folders inside `script/`.

---

# 9. Summary

---

This repository provides:

- An H.264 UDP streaming pipeline with receiver-side super-resolution
- Several SR backends (bicubic, QuickSRNet, FSRCNN, ESPCN, IMDN, NinaSR, CARN-M, PAN)
- Reproducible network emulation with `tc netem`, including 4G/5G simulation
- Automated benchmark sweeps for bandwidth, jitter, packet loss and combined conditions
- A per-frame latency breakdown and PSNR/VMAF quality evaluation

Useful for:

- Low-bandwidth video streaming research
- Teleoperation and remote-driving video links
- Real-time super-resolution evaluation
- Studies of latency versus quality trade-offs

---

# Contributions

---

Issues and pull requests are welcome!
