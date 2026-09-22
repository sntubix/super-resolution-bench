#!/usr/bin/env python3

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

from quality import psnr_db, SequentialFrameReader

# --- Summary & Metric Constants ---

SUMMARY_STATS = ["mean", "std", "min", "median", "p90", "p95", "p99", "max"]
METRICS = ["psnr_db", "vmaf"]


# --- Alignment & Statistical Helpers ---

def stats_for(values):
    """Compute distribution statistics and percentiles over finite numeric values."""
    values = sorted(v for v in values if v is not None and math.isfinite(v))
    if not values:
        return None
    n = len(values)
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / n
    std = variance ** 0.5

    def pct(p):
        idx = min(n - 1, int(round(p / 100.0 * (n - 1))))
        return values[idx]

    return {
        "mean": mean, "std": std, "min": values[0], "median": pct(50),
        "p90": pct(90), "p95": pct(95), "p99": pct(99), "max": values[-1], "n": n,
    }


def load_reference_frame_indices(metrics_csv_path, reference_fps):
    """Map each output frame row to a reference frame index via src_frame_idx or capture time."""
    with open(metrics_csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []

    # Prefer explicit source frame indices recorded during streaming
    if rows[0].get("src_frame_idx") not in (None, ""):
        print("  using exact src_frame_idx alignment")
        return [int(float(r["src_frame_idx"])) for r in rows]

    # Fall back to relative capture timestamps quantized against reference FPS
    print("  metrics CSV has no src_frame_idx column: using timestamp alignment")
    t0 = float(rows[0]["t_capture_ms"])
    indices = []
    for row in rows:
        elapsed_s = (float(row["t_capture_ms"]) - t0) / 1000.0
        indices.append(max(0, round(elapsed_s * reference_fps)))
    return indices


# --- FFmpeg / VMAF Integration ---

def ffmpeg_has_libvmaf(ffmpeg):
    """Return True if the specified FFmpeg binary advertises the libvmaf filter."""
    try:
        out = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-filters"], stdin=subprocess.DEVNULL,
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return any(line.split()[1:2] == ["libvmaf"] for line in out.splitlines() if line.strip())


class LosslessPipeWriter:
    """Streams raw BGR24 frames over stdin into a lossless FFV1 MKV via FFmpeg."""

    def __init__(self, ffmpeg, path, width, height, fps):
        self.proc = subprocess.Popen(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
             "-r", f"{fps}", "-i", "pipe:0",
             "-c:v", "ffv1", "-pix_fmt", "yuv444p", path],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame):
        """Write a single contiguous BGR frame to the FFmpeg pipe."""
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        """Close stdin and wait for lossless encoding to complete."""
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg encoding failed: {err.strip()}")


class VmafCollector:
    """Buffers aligned reference/distorted frames losslessly and runs libvmaf in batch."""

    def __init__(self, ffmpeg, fps, threads, display_height=0):
        self.ffmpeg = ffmpeg
        self.fps = fps
        self.threads = threads
        self.display_height = display_height   # 0 = native resolution
        self.size = None
        self.tmpdir = tempfile.mkdtemp(prefix="vmaf_")
        self.ref_writer = None
        self.dist_writer = None
        self.count = 0

    def add(self, ref, dist):
        """Lazily initialize lossless MKV writers on first frame and append ref/dist pair."""
        if self.ref_writer is None:
            h, w = dist.shape[:2]
            self.size = (w, h)
            self.ref_writer = LosslessPipeWriter(self.ffmpeg, os.path.join(self.tmpdir, "ref.mkv"), w, h, self.fps)
            self.dist_writer = LosslessPipeWriter(self.ffmpeg, os.path.join(self.tmpdir, "dist.mkv"), w, h, self.fps)
        self.ref_writer.write(ref)
        self.dist_writer.write(dist)
        self.count += 1

    def run(self):
        """Finalize lossless streams, execute libvmaf JSON logging, and return per-frame scores."""
        if self.count == 0:
            return []
        self.ref_writer.close()
        self.dist_writer.close()
        log_path = os.path.join(self.tmpdir, "vmaf.json")
        vmaf = f"libvmaf=log_fmt=json:log_path={log_path}:n_threads={self.threads}"
        w, h = self.size

        # Optionally scale both streams to display_height (even width) before VMAF scoring
        if self.display_height and self.display_height != h:
            tw = int(round(self.display_height * w / h / 2)) * 2
            th = self.display_height
            scale = f"scale={tw}:{th}:flags=bicubic"
            graph = f"[0:v]{scale}[dist];[1:v]{scale}[ref];[dist][ref]{vmaf}"
        else:
            graph = f"[0:v][1:v]{vmaf}"
        cmd = [self.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
               "-i", os.path.join(self.tmpdir, "dist.mkv"),
               "-i", os.path.join(self.tmpdir, "ref.mkv"),
               "-lavfi", graph,
               "-f", "null", "-"]

        result = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if result.returncode != 0:
            raise RuntimeError(f"libvmaf failed: {result.stderr.strip()}")
        with open(log_path) as f:
            frames = json.load(f)["frames"]
        frames.sort(key=lambda fr: fr["frameNum"])
        return [fr["metrics"]["vmaf"] for fr in frames]

    def cleanup(self):
        """Terminate any still-running FFmpeg writers and remove temporary VMAF artifacts."""
        for writer in (self.ref_writer, self.dist_writer):
            if writer is not None and writer.proc.poll() is None:
                writer.proc.kill()
        shutil.rmtree(self.tmpdir, ignore_errors=True)


# --- CSV Output Helpers ---

def append_master_row(summary_csv, fieldnames, row):
    """Append a run summary row to the master CSV, rotating incompatible schemas."""
    file_is_new = not os.path.exists(summary_csv) or os.path.getsize(summary_csv) == 0
    if not file_is_new:
        with open(summary_csv, newline="") as f:
            existing_header = next(csv.reader(f), [])
        # Archive pre-existing CSV if its column list differs from current fieldnames
        if existing_header != fieldnames:
            old = summary_csv + ".old_format"
            os.replace(summary_csv, old)
            print(f"Master table had an older column layout, moved it to {old}")
            file_is_new = True
    with open(summary_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if file_is_new:
            writer.writeheader()
        writer.writerow(row)


# --- CLI Entrypoint & Evaluation Loop ---

def main():
    """Parse CLI arguments, align frames, compute PSNR/VMAF, and write reports."""
    parser = argparse.ArgumentParser(
        description="Compare pipeline output video quality (PSNR, VMAF) against the original input")
    parser.add_argument("--reference", type=str, required=True, help="Original input video")
    parser.add_argument("--distorted", type=str, required=True, help="Pipeline --no-stream output MP4")
    parser.add_argument("--metrics-csv", type=str, default=None,
                        help="Per-frame metrics CSV from the same run, for frame alignment "
                             "(strongly recommended under any packet loss; without it, falls "
                             "back to naive 1:1 index alignment)")
    parser.add_argument("--output-csv", type=str, default=None,
                        help="Per-frame quality CSV path (default: <distorted>_quality.csv)")
    parser.add_argument("--summary-csv", type=str, default=None,
                        help="Master cross-run quality comparison table, appended to across runs "
                             "(default: quality_runs_summary.csv next to --output-csv)")
    parser.add_argument("--no-vmaf", action="store_true",
                        help="Skip VMAF (the slowest metric)")
    parser.add_argument("--ffmpeg", type=str, default=None,
                        help="FFmpeg binary to use for VMAF; must be built with libvmaf "
                             "(default: ffmpeg-vmaf if installed, else ffmpeg)")
    parser.add_argument("--vmaf-height", type=int, default=1080,
                        help="Upscale reference and output to this height (bicubic) before VMAF, "
                             "emulating full-screen display (default: 1080, the resolution the "
                             "default VMAF model is defined for; 0 = native resolution)")
    parser.add_argument("--vmaf-threads", type=int, default=os.cpu_count() or 1,
                        help="Threads for libvmaf (default: all CPU cores)")
    args = parser.parse_args()

    # Resolve default per-run and cross-run CSV output paths
    output_csv = args.output_csv or (os.path.splitext(args.distorted)[0] + "_quality.csv")
    summary_csv = args.summary_csv or os.path.join(
        os.path.dirname(os.path.abspath(output_csv)) or ".", "quality_runs_summary.csv"
    )

    # Probe reference FPS and distorted frame count up front
    ref_probe = cv2.VideoCapture(args.reference)
    if not ref_probe.isOpened():
        print(f"ERROR: could not open reference video: {args.reference}")
        sys.exit(1)
    reference_fps = ref_probe.get(cv2.CAP_PROP_FPS) or 24.0
    ref_probe.release()

    dist_probe = cv2.VideoCapture(args.distorted)
    if not dist_probe.isOpened():
        print(f"ERROR: could not open distorted video: {args.distorted}")
        sys.exit(1)
    n_distorted_frames = int(dist_probe.get(cv2.CAP_PROP_FRAME_COUNT))
    dist_probe.release()

    # Determine reference frame indices for each output frame
    if args.metrics_csv:
        print(f"Aligning frames via metrics CSV: {args.metrics_csv}")
        ref_indices = load_reference_frame_indices(args.metrics_csv, reference_fps)
        if len(ref_indices) != n_distorted_frames:
            print(
                f"WARNING: metrics CSV has {len(ref_indices)} rows but distorted video has "
                f"{n_distorted_frames} frames — using min(both) and hoping alignment still holds."
            )
        n_frames = min(len(ref_indices), n_distorted_frames)
        ref_indices = ref_indices[:n_frames]
    else:
        print("No --metrics-csv given: falling back to naive 1:1 index alignment "
              "(only correct if no frames were ever dropped, e.g. --packet-loss 0%).")
        n_frames = n_distorted_frames
        ref_indices = list(range(n_frames))

    # Select FFmpeg binary and initialize VMAF collector if requested and available
    if args.ffmpeg is None:
        args.ffmpeg = "ffmpeg-vmaf" if shutil.which("ffmpeg-vmaf") else "ffmpeg"

    vmaf = None
    vmaf_status = "skipped (--no-vmaf)"
    if not args.no_vmaf:
        if ffmpeg_has_libvmaf(args.ffmpeg):
            vmaf = VmafCollector(args.ffmpeg, reference_fps, args.vmaf_threads, args.vmaf_height)
            vmaf_status = "on"
        else:
            vmaf_status = f"skipped ({args.ffmpeg} has no libvmaf)"
            print(f"WARNING: '{args.ffmpeg}' has no libvmaf filter — VMAF skipped. "
                  f"Use --ffmpeg /path/to/ffmpeg built with libvmaf, or --no-vmaf.")
    print(f"Metrics: PSNR, VMAF {vmaf_status}"
          + (f" (at {args.vmaf_height}p display)" if vmaf is not None and args.vmaf_height else ""))

    reference_reader = SequentialFrameReader(args.reference)
    distorted_cap = cv2.VideoCapture(args.distorted)

    rows = []
    print(f"Comparing {n_frames} frames...")
    t_start = time.time()
    last_ref_idx = -1
    skipped_frames = 0
    resize_noted = False

    # Compare aligned frames sequentially and clean up readers/temp files on exit
    try:
        for i in range(n_frames):
            ret, dist_frame = distorted_cap.read()
            if not ret:
                print(f"WARNING: distorted video ended early at output frame {i} "
                      f"(expected {n_frames} frames from the metrics CSV/frame count).")
                break

            ref_idx = ref_indices[i]
            # Clamp non-monotonic reference indices because SequentialFrameReader is forward-only
            if ref_idx < last_ref_idx:
                print(f"WARNING: reference index went backward at output frame {i} "
                      f"({ref_idx} < {last_ref_idx}) — reusing last reference frame.")
                ref_idx = last_ref_idx
            last_ref_idx = ref_idx
            ref_frame = reference_reader.get(ref_idx)
            if ref_frame is None:
                print(f"WARNING: no reference frame available for output frame {i} (ref idx {ref_idx}), skipping.")
                skipped_frames += 1
                continue

            if dist_frame is None or dist_frame.size == 0 or ref_frame.size == 0:
                print(f"WARNING: empty/degenerate frame at output frame {i} "
                      f"(dist shape={getattr(dist_frame, 'shape', None)}, "
                      f"ref shape={getattr(ref_frame, 'shape', None)}) — skipping.")
                skipped_frames += 1
                continue

            # Match reference resolution to distorted output resolution before metric computation
            dh, dw = dist_frame.shape[:2]
            if ref_frame.shape[:2] != (dh, dw):
                if not resize_noted:
                    print(f"  reference {ref_frame.shape[1]}x{ref_frame.shape[0]} resized to "
                          f"{dw}x{dh} (Lanczos) to match the output")
                    resize_noted = True
                ref_frame = cv2.resize(ref_frame, (dw, dh), interpolation=cv2.INTER_LANCZOS4)

            try:
                psnr = psnr_db(ref_frame, dist_frame)
            except Exception as e:
                print(f"WARNING: PSNR failed at output frame {i} "
                      f"(ref shape={ref_frame.shape}, dist shape={dist_frame.shape}, "
                      f"ref_idx={ref_idx}): {e} — skipping this frame.")
                skipped_frames += 1
                continue

            if vmaf is not None:
                vmaf.add(ref_frame, dist_frame)

            rows.append({
                "output_frame_idx": i,
                "reference_frame_idx": ref_idx,
                "psnr_db": psnr,
                "vmaf": None,
            })

            if (i + 1) % 100 == 0:
                elapsed = time.time() - t_start
                print(f"  {i+1}/{n_frames} frames compared ({(i+1)/elapsed:.1f} frames/sec)")

        if skipped_frames:
            print(f"\nSkipped {skipped_frames} frame(s) due to alignment/decode issues (see WARNINGs above).")

        # Run batch libvmaf across all collected frames and merge per-frame scores
        if vmaf is not None and rows:
            print("Computing VMAF (libvmaf)...")
            t_vmaf = time.time()
            try:
                scores = vmaf.run()
                if len(scores) != len(rows):
                    raise RuntimeError(f"libvmaf returned {len(scores)} scores for {len(rows)} frames")
                for row, score in zip(rows, scores):
                    row["vmaf"] = score
                print(f"  VMAF done in {time.time() - t_vmaf:.1f}s")
                vmaf_status = "on"
            except Exception as e:
                print(f"WARNING: VMAF failed, continuing without it: {e}")
                vmaf_status = f"failed ({e})"
    finally:
        reference_reader.close()
        distorted_cap.release()
        if vmaf is not None:
            vmaf.cleanup()

    # Persist per-frame metrics CSV
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["output_frame_idx", "reference_frame_idx"] + METRICS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote per-frame quality CSV -> {output_csv}")

    if not rows:
        print("No frames compared — nothing to summarize.")
        return

    # Aggregate summary statistics and write JSON + master CSV records
    metric_stats = {m: stats_for([r[m] for r in rows]) for m in METRICS}

    summary = {
        "reference": args.reference,
        "distorted": args.distorted,
        "n_frames_compared": len(rows),
        "vmaf_status": vmaf_status,
        "vmaf_display_height": (args.vmaf_height or "native") if vmaf is not None else None,
        **metric_stats,
    }
    print("\n=== Quality summary ===")
    print(json.dumps(summary, indent=2))

    summary_json_path = os.path.splitext(output_csv)[0] + "_summary.json"
    with open(summary_json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary -> {summary_json_path}")

    fieldnames = (
        ["reference", "distorted", "n_frames_compared", "run_timestamp"]
        + [f"{m}_{s}" for m in METRICS for s in SUMMARY_STATS]
    )
    master_row = {
        "reference": args.reference,
        "distorted": args.distorted,
        "n_frames_compared": len(rows),
        "run_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    for m in METRICS:
        for s in SUMMARY_STATS:
            master_row[f"{m}_{s}"] = metric_stats[m][s] if metric_stats[m] else ""

    append_master_row(summary_csv, fieldnames, master_row)
    print(f"Appended run to master quality comparison table -> {summary_csv}")


if __name__ == "__main__":
    main()