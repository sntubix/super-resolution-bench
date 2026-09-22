#!/usr/bin/env python3

import csv
import json
import os
import queue
import threading
import traceback

import av


class VideoFileWriter:
    """Saves the output frames to an MP4 file, encoding in a background thread.

    Frames are stored losslessly (libx264rgb, CRF 0, BGR), so the quality
    measured by compare_quality.py is that of the pipeline output, without any
    additional compression from the recording itself.

    write_frame() is called from the client's receive thread for every frame:
    it only queues the frame and returns immediately, so encoding the output
    file never delays the reception, decoding or upscaling of the next frames
    (which would otherwise show up as extra network latency). Frames are never
    dropped: the saved video must contain every output frame, in order, for the
    frame alignment of compare_quality.py. close() waits until all queued frames
    are written.
    """

    def __init__(self, output_path, fps):
        # Store output destination and target frame rate for lazy encoder setup
        self.output_path = output_path
        self.fps = fps
        self._container = None
        self._stream = None
        self._frame_count = 0
        self._closed = False
        self._max_backlog = 0
        self._queue = queue.Queue()      # unbounded: never drop a frame
        self._thread = threading.Thread(target=self._run, daemon=True, name="video_file_writer")
        self._thread.start()

    def write_frame(self, frame_bgr):
        """Queue one frame for encoding (called from the receive thread, never blocks)."""
        if self._closed or frame_bgr is None:
            return
        self._queue.put(frame_bgr)

    def _run(self):
        """Encoding thread: writes the queued frames to the file, in order."""
        while True:
            frame_bgr = self._queue.get()
            # None acts as a sentinel telling the background worker to exit
            if frame_bgr is None:
                break
            # Track peak queued frames behind the encoder to spot encoding bottlenecks
            self._max_backlog = max(self._max_backlog, self._queue.qsize())
            self._encode(frame_bgr)

    def _encode(self, frame_bgr):
        """Lazily open the output container on the first frame and encode frame_bgr."""
        if self._container is None:
            h, w = frame_bgr.shape[:2]
            try:
                # Configure lossless RGB/BGR encoding so recording does not alter visual quality
                self._container = av.open(self.output_path, mode="w")
                self._stream = self._container.add_stream("libx264rgb", rate=round(self.fps))
                self._stream.width = w
                self._stream.height = h
                self._stream.pix_fmt = "bgr24"
                self._stream.options = {"crf": "0", "preset": "ultrafast"}
                print(f"VideoFileWriter: writing lossless {w}x{h} @ {self.fps:.2f}fps -> {self.output_path}")
            except Exception as e:
                print(f"VideoFileWriter: could not open {self.output_path}: {e}")
                traceback.print_exc()
                self._container = None
                return

        try:
            # Convert NumPy BGR array to PyAV frame, mux encoded packets, and increment count
            av_frame = av.VideoFrame.from_ndarray(frame_bgr, format="bgr24")
            for packet in self._stream.encode(av_frame):
                self._container.mux(packet)
            self._frame_count += 1
        except Exception as e:
            print(f"VideoFileWriter: error encoding frame: {e}")
            traceback.print_exc()

    def close(self):
        """Drain queued frames, flush buffered encoder packets, and close the output file."""
        if self._closed:
            return
        self._closed = True

        # Let the encoding thread finish the frames still queued
        pending = self._queue.qsize()
        if pending:
            print(f"VideoFileWriter: finishing {pending} queued frame(s)...")
        self._queue.put(None)
        self._thread.join()

        if self._container is not None:
            # Flush any remaining delayed frames held inside the codec encoder
            try:
                for packet in self._stream.encode():
                    self._container.mux(packet)
            except Exception as e:
                print(f"VideoFileWriter: error flushing encoder: {e}")
                traceback.print_exc()
            # Finalize container headers/trailer before reporting summary statistics
            try:
                self._container.close()
            except Exception as e:
                print(f"VideoFileWriter: error closing container: {e}")
                traceback.print_exc()
            print(f"VideoFileWriter: saved {self._frame_count} frames to {self.output_path} "
                  f"(max encoding backlog: {self._max_backlog} frames)")
        else:
            print("VideoFileWriter: no frames were ever received, nothing written.")


class MetricsCSVWriter:
    """Records per-frame pipeline telemetry and writes JSON and master CSV summaries."""

    # Ordered column schema for the per-frame metrics CSV
    FIELDNAMES = [
        "frame_seq", "src_frame_idx", "is_keyframe", "t_capture_ms",
        "encode_preproc_latency_ms", "encode_latency_ms", "network_latency_ms",
        "decode_latency_ms", "total_latency_ms",
        "cumulative_dropped_frames", "cumulative_incomplete_frames",
        "fragments_received", "fragments_expected", "frame_complete", "decoder_flagged_corrupt",
        "preproc_latency_ms", "model_infer_latency_ms", "postproc_latency_ms",
        "server_wait_ms", "jitter_buffer_ms", "decoder_hold_ms", "unaccounted_ms",
        "psnr_db",
        "video", "model", "scale", "fp16", "run_timestamp",
    ]

    # Numeric latency/quality columns aggregated into distribution statistics
    SUMMARY_METRICS = [
        "encode_preproc_latency_ms", "encode_latency_ms", "network_latency_ms",
        "decode_latency_ms", "preproc_latency_ms", "model_infer_latency_ms",
        "postproc_latency_ms", "server_wait_ms", "jitter_buffer_ms", "decoder_hold_ms",
        "unaccounted_ms", "total_latency_ms", "psnr_db",
    ]
    # Summary statistics computed for each metric in SUMMARY_METRICS
    SUMMARY_STATS = ["mean", "std", "min", "median", "p90", "p95", "p99", "max"]

    def __init__(self, csv_path, run_metadata, summary_csv_path=None):
        # Default the master summary CSV next to the per-frame CSV when not specified
        self.csv_path = csv_path
        self.run_metadata = run_metadata
        self.summary_csv_path = summary_csv_path or os.path.join(
            os.path.dirname(os.path.abspath(csv_path)) or ".", "runs_summary.csv"
        )
        self._file = None
        self._writer = None
        self._row_count = 0
        self._closed = False
        self._rows_for_summary = []

    def write_row(self, metrics):
        """Append one per-frame metrics dictionary enriched with run metadata."""
        if self._closed:
            return

        # Lazily open the CSV file and write the header on the first frame
        if self._writer is None:
            self._file = open(self.csv_path, "w", newline="")
            self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDNAMES, extrasaction="ignore")
            self._writer.writeheader()
            print(f"MetricsCSVWriter: writing per-frame metrics -> {self.csv_path}")

        # Merge run-level metadata without mutating the caller's metrics dictionary
        row = dict(metrics)
        row.update(self.run_metadata)
        try:
            self._writer.writerow(row)
            self._file.flush()  # crash-safety over raw throughput -- fine at video frame rates
            self._row_count += 1
            self._rows_for_summary.append(metrics)
        except Exception as e:
            print(f"MetricsCSVWriter: error writing row: {e}")
            traceback.print_exc()

    def close(self):
        """Close the per-frame CSV and emit run-level JSON and master CSV summaries."""
        if self._closed:
            return
        self._closed = True

        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
            print(f"MetricsCSVWriter: wrote {self._row_count} rows to {self.csv_path}")
        else:
            print("MetricsCSVWriter: no frames were ever received, nothing written.")

        self._write_summary()

    @staticmethod
    def _stats_for(values_dicts, key):
        """Compute summary statistics for a single metric key across collected rows."""
        values = sorted(r[key] for r in values_dicts if r.get(key) is not None)
        if not values:
            return None
        n = len(values)
        mean = sum(values) / n
        variance = sum((v - mean) ** 2 for v in values) / n  # population std, consistent within a single run
        std = variance ** 0.5

        def pct(p):
            # Nearest-rank index clamped to valid list bounds
            idx = min(n - 1, int(round(p / 100.0 * (n - 1))))
            return values[idx]

        return {
            "mean": mean, "std": std, "min": values[0], "median": pct(50),
            "p90": pct(90), "p95": pct(95), "p99": pct(99), "max": values[-1], "n": n,
        }

    def _write_summary(self):
        """Aggregate frame counts and metric stats, print to console, and save outputs."""
        if not self._rows_for_summary:
            return

        summary_path = os.path.splitext(self.csv_path)[0] + "_summary.json"

        # Compute aggregate frame counters across the run
        total_frames = len(self._rows_for_summary)
        total_dropped = self._rows_for_summary[-1].get("cumulative_dropped_frames", 0)
        total_incomplete = sum(1 for r in self._rows_for_summary if r.get("frame_complete") is False)
        total_flagged_corrupt = sum(1 for r in self._rows_for_summary if r.get("decoder_flagged_corrupt"))

        # Compute summary distributions for every configured metric
        per_metric_stats = {
            metric: self._stats_for(self._rows_for_summary, metric)
            for metric in self.SUMMARY_METRICS
        }

        summary = {
            "run_metadata": self.run_metadata,
            "total_frames_decoded": total_frames,
            "total_frames_dropped": total_dropped,
            "total_frames_incomplete": total_incomplete,
            "total_frames_flagged_corrupt": total_flagged_corrupt,
            **per_metric_stats,
        }

        print("\n=== Metrics summary ===")
        print(json.dumps(summary, indent=2))

        # Write standalone JSON summary alongside the per-frame CSV
        try:
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"MetricsCSVWriter: saved summary -> {summary_path}")
        except Exception as e:
            print(f"MetricsCSVWriter: error saving summary: {e}")
            traceback.print_exc()

        # Also append a single flattened row to the cross-run master table
        self._append_master_summary_row(total_frames, total_dropped, total_incomplete,
                                        total_flagged_corrupt, per_metric_stats)

    def _append_master_summary_row(self, total_frames, total_dropped, total_incomplete,
                                   total_flagged_corrupt, per_metric_stats):
        """Append this run's summary row to the master CSV, rotating if headers differ."""
        fieldnames = (
            ["video", "model", "scale", "fp16", "run_timestamp", "total_frames", "total_dropped",
             "total_incomplete", "total_flagged_corrupt"]
            + [f"{metric}_{stat}" for metric in self.SUMMARY_METRICS for stat in self.SUMMARY_STATS]
        )

        # Populate run metadata, frame totals, and flattened per-metric statistics
        row = {
            "video": self.run_metadata.get("video", ""),
            "model": self.run_metadata.get("model", ""),
            "scale": self.run_metadata.get("scale", ""),
            "fp16": self.run_metadata.get("fp16", ""),
            "run_timestamp": self.run_metadata.get("run_timestamp", ""),
            "total_frames": total_frames,
            "total_dropped": total_dropped,
            "total_incomplete": total_incomplete,
            "total_flagged_corrupt": total_flagged_corrupt,
        }
        for metric in self.SUMMARY_METRICS:
            stats = per_metric_stats.get(metric)
            for stat in self.SUMMARY_STATS:
                row[f"{metric}_{stat}"] = stats[stat] if stats else ""

        try:
            file_is_new = not os.path.exists(self.summary_csv_path) or os.path.getsize(self.summary_csv_path) == 0
            if not file_is_new:
                with open(self.summary_csv_path, newline="") as f:
                    existing_header = next(csv.reader(f), [])
                if existing_header != fieldnames:
                    # Different column layout: start a new table instead of appending.
                    old = self.summary_csv_path + ".old_format"
                    os.replace(self.summary_csv_path, old)
                    print(f"MetricsCSVWriter: master table had an older column layout, moved it to {old}")
                    file_is_new = True

            # Write header for new/rotated files, then append the current run row
            with open(self.summary_csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if file_is_new:
                    writer.writeheader()
                writer.writerow(row)
            print(f"MetricsCSVWriter: appended run to master comparison table -> {self.summary_csv_path}")
        except Exception as e:
            print(f"MetricsCSVWriter: error appending to master summary CSV: {e}")
            traceback.print_exc()