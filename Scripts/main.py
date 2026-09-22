import argparse
import cv2
import os
import signal
import threading
import time
from video_server import VideoServer
from video_client import VideoClient, PORT, DEFAULT_REORDER_TIMEOUT_MS
from metrics import MetricsCSVWriter, VideoFileWriter
from utils import load_model_for


def wait_for_benchmark_start(timeout_s=60.0):
    """Handshake with run_network.sh through two files given in the environment."""
    # Read optional synchronization paths provided by the external benchmark harness
    ready_file = os.environ.get("BENCH_READY_FILE")
    go_file = os.environ.get("BENCH_GO_FILE")
    if not ready_file or not go_file:
        return

    # Touch the ready sentinel file to indicate model initialization is complete
    open(ready_file, "w").close()
    print("Model ready, waiting for the network simulation to start...")
    t_start = time.time()

    # Poll for the start signal file until timeout so tests begin cleanly
    while not os.path.exists(go_file):
        if time.time() - t_start > timeout_s:
            print(f"WARNING: no start signal after {timeout_s:.0f}s, starting anyway.")
            return
        time.sleep(0.01)
    print("Network simulation started, streaming.")


def run_headless(
    video_path,
    output_path,
    model_path=None,
    use_fp16=False,
    warmup=1000,
    scale=1,
    bitrate=300,
    scaling=True,
    metrics_csv_path=None,
    summary_csv_path=None,
    reorder_timeout_ms=DEFAULT_REORDER_TIMEOUT_MS,
):
    """Run the streaming + SR pipeline without a GUI, writing video and metrics to disk."""
    print("Initializing H.264 streaming pipeline (UDP transport, headless/--no-stream)...")
    print(f"Using video: {video_path}")

    model = load_model_for(model_path, use_fp16, warmup)

    # Benchmark synchronisation (run_network.sh): the model is loaded, so signal
    # "ready" and wait for "go" before streaming. This way the network scenario
    # starts at the first frame for every run, whatever the model's load time.
    # Without these environment variables, streaming starts immediately.
    wait_for_benchmark_start()

    # Launch UDP video sender in a background thread
    server = VideoServer(
        video_path,
        PORT,
        scale=scale,
        scaling=scaling,
        bitrate=bitrate,
        status_callback=lambda msg: print(f"Status: {msg}"),
    )
    server.start()

    # Probe input video frame rate for output MP4 encoding (fallback to 24.0 FPS)
    fps = 24.0
    try:
        probe = cv2.VideoCapture(video_path)
        if probe.isOpened():
            probe_fps = probe.get(cv2.CAP_PROP_FPS)
            if probe_fps and probe_fps > 0:
                fps = probe_fps
        probe.release()
    except Exception:
        pass

    writer = VideoFileWriter(output_path, fps)

    # Optionally record per-frame metrics and append to a cross-run summary table
    metrics_writer = None
    if metrics_csv_path:
        metrics_writer = MetricsCSVWriter(
            metrics_csv_path,
            run_metadata={
                "video": video_path,
                "model": model_path or "",
                "scale": scale,
                "fp16": use_fp16,
                "run_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
            summary_csv_path=summary_csv_path,
        )

    done_event = threading.Event()

    def on_stream_end():
        """Signal the main loop once all source frames have been sent and drained."""
        print("Headless: stream ended naturally (source exhausted + drained).")
        done_event.set()

    # Start receiver/decoder/SR client and route decoded frames to the MP4 writer
    client = VideoClient(
        PORT,
        ui_callback=writer.write_frame,
        status_callback=lambda msg: print(f"Status: {msg}"),
        stats_callback=None,
        model=model,
        source_exhausted_event=server.source_exhausted,
        on_stream_end=on_stream_end,
        metrics_callback=metrics_writer.write_row if metrics_writer else None,
        reorder_timeout_ms=reorder_timeout_ms,
    )
    client.start()

    stopped = threading.Event()

    def shutdown():
        """Idempotently stop server, client, and file writers."""
        if stopped.is_set():
            return
        stopped.set()
        print("Stopping pipeline...")
        server.stop()
        client.stop()
        writer.close()
        if metrics_writer:
            metrics_writer.close()

    def handle_sigint(signum, frame):
        """Trigger graceful shutdown when interrupted via Ctrl+C."""
        print("\nInterrupted, shutting down...")
        shutdown()

    signal.signal(signal.SIGINT, handle_sigint)

    # Wait until natural stream completion or manual/signal stop, then always clean up
    try:
        while not done_event.is_set() and not stopped.is_set():
            done_event.wait(timeout=0.5)
    finally:
        shutdown()

    print("Done.")


def main():
    """Parse CLI arguments and run either headless mode or the Qt GUI."""
    parser = argparse.ArgumentParser(
        description="Video Streaming Pipeline with H.264 Encoding and Super-Resolution (UDP transport)"
    )
    parser.add_argument("--video", type=str, required=True, help="Path to input video file")
    parser.add_argument("--model", type=str, default=None, help="Model path (e.g., realesrgan:weights/model.pth)")
    parser.add_argument("--fp16", action="store_true", default=False, help="Use FP16 precision")
    parser.add_argument("--warmup", type=int, default=200, help="Number of model warmup iterations")
    parser.add_argument("--scale", type=int, default=1, help="Resolution scale factor (1=1280x720, 2=640x360, etc)")
    parser.add_argument(
        "--no-stream",
        action="store_true",
        default=False,
        help="Don't open a GUI window; instead save output to an MP4 file.",
    )
    parser.add_argument("--output", type=str, default=None, help="Output MP4 path for --no-stream")
    parser.add_argument("--bitrate", type=float, default=300, help="encoder bitrate")
    parser.add_argument("--scaling", type=float, default=0,
                    help="Bitrate divided by scale**scaling: 0 = same bitrate for every scale, "
                         "1 = / scale, 2 = / scale^2 (same bits per pixel, default)")
    parser.add_argument("--metrics-csv", type=str, default=None, help="Write per-frame metrics CSV")
    parser.add_argument("--summary-csv", type=str, default=None, help="Master cross-run comparison table")
    parser.add_argument("--reorder-timeout-ms", type=float, default=DEFAULT_REORDER_TIMEOUT_MS,
                        help="How long the receiver waits for missing fragments of a frame once "
                             "later frames have arrived, before decoding what it has "
                             f"(default {DEFAULT_REORDER_TIMEOUT_MS:.0f} ms)")

    args = parser.parse_args()

    # Append scale factor to model spec so load_model_for knows the target magnification
    scale_factor = args.scale
    model = f"{args.model}:{scale_factor}" if args.model else None
    print(f"Using model: {model}, scale factor: {scale_factor}")

    if args.no_stream:
        output_path = args.output

        # Synthesize default output MP4 path when --output is omitted
        if not output_path:
            stem, _ = os.path.splitext(args.video)
            # Cleanly format the model tag without invalid folder path separators
            model_name = os.path.splitext(os.path.basename(args.model))[0] if args.model else ""
            model_tag = f"_{model_name}" if model_name else ""
            output_path = f"{stem}_scale{scale_factor}{model_tag}_output.mp4"

        # Resolve default metrics CSV path beside output_path unless explicitly disabled ("")
        metrics_csv_path = args.metrics_csv
        if metrics_csv_path is None:
            metrics_csv_path = os.path.splitext(output_path)[0] + "_metrics.csv"
        elif metrics_csv_path == "":
            metrics_csv_path = None

        print(f"output_path defined to: {output_path}")
        print(f"metrics_csv_path defined to: {metrics_csv_path}")

        run_headless(
            args.video,
            output_path,
            model_path=model,
            use_fp16=args.fp16,
            warmup=args.warmup,
            scale=scale_factor,
            bitrate=args.bitrate,
            scaling=args.scaling,
            metrics_csv_path=metrics_csv_path,
            summary_csv_path=args.summary_csv,
            reorder_timeout_ms=args.reorder_timeout_ms,
        )
        return

    # Non-headless mode (Qt GUI)
    from latency_ui import LatencyUI, QApplication, QTimer

    app = QApplication.instance() or QApplication([])

    ui = LatencyUI(
        args.video,
        model_path=model,
        use_fp16=args.fp16,
        warmup=args.warmup,
        scale=scale_factor,
        reorder_timeout_ms=args.reorder_timeout_ms,
    )
    ui.show()

    def handle_sigint(signum, frame):
        """Stop the pipeline cleanly when SIGINT arrives while the Qt event loop runs."""
        if not ui._stopped:
            print("\nInterrupted, shutting down...")
        ui.stop_pipeline()

    signal.signal(signal.SIGINT, handle_sigint)
    # Periodically return to Python so the SIGINT handler can run.
    sigint_pump = QTimer()
    sigint_pump.timeout.connect(lambda: None)
    sigint_pump.start(200)

    try:
        (app.exec() if hasattr(app, "exec") else app.exec_())
    except KeyboardInterrupt:
        pass
    finally:
        ui.stop_pipeline()


if __name__ == "__main__":
    main()