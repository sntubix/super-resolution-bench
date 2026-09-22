#!/usr/bin/env python3

import threading
import cv2
import numpy as np

# Probe Qt bindings in preference order and normalize Signal/pyqtSignal naming
try:
    from PySide6.QtCore import Qt, QTimer, QObject, Signal
    from PySide6.QtGui import QImage, QPixmap, QPainter, QFontDatabase
    from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QPushButton,
                                   QHBoxLayout, QVBoxLayout, QFormLayout, QGroupBox, QSizePolicy)
    QT_API = "PySide6"
except ImportError:
    try:
        from PyQt6.QtCore import Qt, QTimer, QObject, pyqtSignal as Signal
        from PyQt6.QtGui import QImage, QPixmap, QPainter, QFontDatabase
        from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QPushButton,
                                     QHBoxLayout, QVBoxLayout, QFormLayout, QGroupBox, QSizePolicy)
        QT_API = "PyQt6"
    except ImportError:
        from PyQt5.QtCore import Qt, QTimer, QObject, pyqtSignal as Signal
        from PyQt5.QtGui import QImage, QPixmap, QPainter, QFontDatabase
        from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QPushButton,
                                     QHBoxLayout, QVBoxLayout, QFormLayout, QGroupBox, QSizePolicy)
        QT_API = "PyQt5"

from utils import load_model_for
from video_server import VideoServer, MAX_DATAGRAM_PAYLOAD
from video_client import VideoClient, PORT

TARGET_FPS = 30


def _qenum(owner, scope, name):
    """Scoped enum access that also works on PyQt5's unscoped enums."""
    try:
        return getattr(getattr(owner, scope), name)
    except AttributeError:
        return getattr(owner, name)


# Normalize Qt enums across PySide6/PyQt6 (scoped) and PyQt5 (flat attributes)
KEEP_ASPECT = _qenum(Qt, "AspectRatioMode", "KeepAspectRatio")
SMOOTH = _qenum(Qt, "TransformationMode", "SmoothTransformation")
ALIGN_CENTER = _qenum(Qt, "AlignmentFlag", "AlignCenter")
ALIGN_RIGHT = _qenum(Qt, "AlignmentFlag", "AlignRight") | _qenum(Qt, "AlignmentFlag", "AlignVCenter")
ANTIALIAS = _qenum(QPainter, "RenderHint", "Antialiasing")
POLICY_IGNORED = _qenum(QSizePolicy, "Policy", "Ignored")
POLICY_FIXED = _qenum(QSizePolicy, "Policy", "Fixed")
POLICY_EXPANDING = _qenum(QSizePolicy, "Policy", "Expanding")

# Format_BGR888 is unavailable on older Qt builds; fall back to RGB888 conversion
try:
    FMT_BGR888 = _qenum(QImage, "Format", "Format_BGR888")
except AttributeError:
    FMT_BGR888 = None
FMT_RGB888 = _qenum(QImage, "Format", "Format_RGB888")

# Dark theme palette tokens
C_BG = "#101317"
C_PANEL = "#171b21"
C_BORDER = "#2a313b"
C_TEXT = "#d5dbe3"
C_MUTED = "#7d8794"
C_VALUE = "#8fd3ff"

STYLESHEET = f"""
QMainWindow, QWidget#central {{ background: {C_BG}; }}
QWidget#side {{ background: {C_PANEL}; border-left: 1px solid {C_BORDER}; }}
QLabel {{ color: {C_TEXT}; }}
QLabel#status {{ color: {C_VALUE}; font-style: italic; }}
QLabel#config {{ color: {C_MUTED}; }}
QGroupBox {{
    color: {C_MUTED}; border: 1px solid {C_BORDER}; border-radius: 4px;
    margin-top: 14px; padding: 8px 6px 6px 6px; font-weight: bold;
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; }}
QPushButton {{
    background: #2b323c; color: {C_TEXT}; border: 1px solid {C_BORDER};
    border-radius: 4px; padding: 7px;
}}
QPushButton:hover {{ background: #36404c; }}
QPushButton:disabled {{ color: {C_MUTED}; }}
"""


def _fmt(value, spec, unit="", none="—"):
    """Format a number with a unit, or a dash when there is no value."""
    if value is None:
        return none
    return f"{value:{spec}}{unit}"


class _Bridge(QObject):
    """Cross-thread signals (emitted from worker threads, handled in the GUI thread)."""
    frame_ready = Signal()
    status_changed = Signal(str)
    stream_ended = Signal()


class VideoView(QLabel):
    """Shows the latest frame, scaled to the widget with the aspect ratio kept."""

    def __init__(self):
        super().__init__()
        self.setAlignment(ALIGN_CENTER)
        self.setSizePolicy(POLICY_IGNORED, POLICY_IGNORED)
        self.setMinimumSize(320, 180)
        self.setStyleSheet("background: black;")
        self._image = None
        self.setText("Waiting for stream…")

    def show_frame(self, frame_bgr):
        """Display a BGR frame."""
        # Copy buffer so QImage owns its data even if the numpy array is reused
        frame = np.ascontiguousarray(frame_bgr)
        h, w = frame.shape[:2]
        if FMT_BGR888 is not None:
            image = QImage(frame.data, w, h, 3 * w, FMT_BGR888).copy()
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = QImage(rgb.data, w, h, 3 * w, FMT_RGB888).copy()
        self._image = image
        self._refresh()

    def _refresh(self):
        """Redraw the current frame at the widget size."""
        if self._image is None:
            return
        # Display-only scaling; the frame used for metrics is not modified.
        self.setPixmap(QPixmap.fromImage(self._image).scaled(self.size(), KEEP_ASPECT, SMOOTH))

    def resizeEvent(self, event):
        """Rescale the cached image whenever the viewport size changes."""
        super().resizeEvent(event)
        self._refresh()


class LatencyUI(QMainWindow):
    """Main window: video view, latency/quality statistics and controls."""

    def __init__(self, video_path, model_path=None, use_fp16=False, warmup=0, scale=1,
                 reorder_timeout_ms=None):
        super().__init__()
        self.setWindowTitle(f"H.264 Streaming Pipeline with SR (UDP) — {QT_API}")
        self.resize(1280 + 400, 780)
        self.setStyleSheet(STYLESHEET)

        # Store pipeline and model settings
        self.video_path = video_path
        self.model_path = model_path
        self.use_fp16 = use_fp16
        self.warmup = warmup
        self.scale = scale
        self.reorder_timeout_ms = reorder_timeout_ms

        self.server = None
        self.client = None
        self._stopped = False

        # Coalescing state for incoming frames arriving from the client worker thread
        self._frame_lock = threading.Lock()
        self._latest_frame = None
        self._frame_signal_pending = False

        # Wire worker-emitted signals to GUI-thread slots
        self._bridge = _Bridge()
        self._bridge.frame_ready.connect(self._render_latest_frame)
        self._bridge.status_changed.connect(self._set_status)
        self._bridge.stream_ended.connect(self._on_video_ended)

        self._setup_ui()
        self._start_pipeline()

    def _setup_ui(self):
        """Build the video pane and the statistics side panel."""
        central = QWidget(objectName="central")
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.setCentralWidget(central)

        # Left pane: live video canvas
        self.video_view = VideoView()
        root.addWidget(self.video_view, 1)

        # Right pane: fixed-width telemetry and controls sidebar
        side = QWidget(objectName="side")
        side.setFixedWidth(390)
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(12, 12, 12, 12)
        root.addWidget(side)

        title = QLabel("Statistics")
        f = title.font()
        f.setPointSizeF(f.pointSizeF() + 4)
        f.setBold(True)
        title.setFont(f)
        side_layout.addWidget(title)

        self.status_label = QLabel("Status: Initializing…", objectName="status")
        self.status_label.setWordWrap(True)
        side_layout.addWidget(self.status_label)

        mono = QFontDatabase.systemFont(_qenum(QFontDatabase, "SystemFont", "FixedFont"))
        self.metric_labels = {}

        # Helper to build labeled right-aligned monospace readouts inside a QGroupBox
        def add_group(title_text, names):
            box = QGroupBox(title_text)
            form = QFormLayout(box)
            form.setVerticalSpacing(3)
            for name in names:
                val = QLabel("—")
                val.setFont(mono)
                val.setStyleSheet(f"color: {C_VALUE};")
                val.setAlignment(ALIGN_RIGHT)
                form.addRow(QLabel(f"{name}:"), val)
                self.metric_labels[name] = val
            side_layout.addWidget(box)
            return box

        add_group("Latency", [
            "Encode Preparation", "Encode Latency", "Network Latency", "Decode Latency",
            "Preproc Latency", "Model Inference (Solo)", "Postproc Latency", "Total Latency",
            "FPS", "Actual Bitrate", "Avg Packet Size", "P / KF Packet Size",
        ])
        add_group("Frames", [
            "Frames shown", "Incomplete (shown)", "Flagged corrupt (shown)",
            "Lost in network", "Undecodable", "Late fragments",
        ])

        self.config_label = QLabel("", objectName="config")
        self.config_label.setFont(mono)
        self.config_label.setWordWrap(True)
        side_layout.addWidget(self.config_label)

        side_layout.addStretch(1)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_pipeline)
        side_layout.addWidget(self.stop_button)

    def _start_pipeline(self):
        """Load the model, then start the server and the client."""
        print(f"Initializing H.264 streaming pipeline (UDP transport, Qt UI via {QT_API})...")
        print(f"Using video: {self.video_path}")

        model = load_model_for(self.model_path, self.use_fp16, self.warmup)

        # Start UDP sender first so receiver/events are ready to pair
        self.server = VideoServer(self.video_path, PORT, scale=self.scale,
                                  status_callback=self._bridge.status_changed.emit)
        self.server.start()

        client_kwargs = {}
        if self.reorder_timeout_ms is not None:
            client_kwargs["reorder_timeout_ms"] = self.reorder_timeout_ms
        self.client = VideoClient(
            PORT,
            ui_callback=self._on_client_frame,
            status_callback=self._bridge.status_changed.emit,
            stats_callback=None,  # stats are polled by _poll_stats
            model=model,
            source_exhausted_event=self.server.source_exhausted,
            on_stream_end=self._bridge.stream_ended.emit,
            **client_kwargs,
        )
        self.client.start()

        # Poll timing, packet, and frame counters at 5 Hz (every 200 ms)
        self._stats_timer = QTimer(self)
        self._stats_timer.timeout.connect(self._poll_stats)
        self._stats_timer.start(200)
        self._update_config_text()

    def _on_client_frame(self, frame):
        """Receive a frame from the client thread and schedule its display."""
        # Keep only the newest frame; emit one signal until the GUI has rendered it.
        if frame is None:
            return
        with self._frame_lock:
            self._latest_frame = frame
            if self._frame_signal_pending:
                return
            self._frame_signal_pending = True
        self._bridge.frame_ready.emit()

    def _render_latest_frame(self):
        """Show the most recent frame (GUI thread)."""
        # Swap out the pending frame and clear the gate before painting
        with self._frame_lock:
            frame = self._latest_frame
            self._frame_signal_pending = False
        if frame is not None:
            try:
                self.video_view.show_frame(frame)
            except Exception as e:
                print(f"Display error: {e}")

    def _set_status(self, message):
        """Show a status message."""
        self.status_label.setText(f"Status: {message}")

    def _on_video_ended(self):
        """Handle the end of the source video."""
        self._set_status("Video ended — stream stopped")
        if self.server:
            self.server.stop()
        self._poll_stats()

    def _poll_stats(self):
        """Refresh all statistics labels."""
        L = self.metric_labels

        # Pull receiver, pipeline timing, and model breakdown metrics from VideoClient
        if self.client is not None:
            s = self.client.get_stats()
            L["Encode Preparation"].setText(_fmt(s.get("encode_preproc"), ".2f", " ms"))
            L["Encode Latency"].setText(_fmt(s.get("encode"), ".2f", " ms"))
            L["Network Latency"].setText(_fmt(s.get("network"), ".2f", " ms"))
            L["Decode Latency"].setText(_fmt(s.get("decode"), ".2f", " ms"))
            L["Total Latency"].setText(_fmt(s.get("total"), ".2f", " ms"))
            L["FPS"].setText(_fmt(s.get("fps"), ".1f", " fps"))

            L["Frames shown"].setText(str(s.get("frames_output", 0)))
            L["Incomplete (shown)"].setText(str(s.get("frames_incomplete", 0)))
            L["Flagged corrupt (shown)"].setText(str(s.get("frames_flagged_corrupt", 0)))
            L["Lost in network"].setText(str(s.get("frames_lost", 0)))
            L["Undecodable"].setText(str(s.get("frames_undecodable", 0)))
            L["Late fragments"].setText(str(s.get("late_fragments", 0)))

            model = self.client.model
            if model is not None and hasattr(model, "get_avg_time"):
                preproc, postproc, infer_solo = model.get_avg_time()
                L["Preproc Latency"].setText(f"{preproc:.2f} ms")
                L["Model Inference (Solo)"].setText(f"{infer_solo:.2f} ms")
                L["Postproc Latency"].setText(f"{postproc:.2f} ms")

        # Pull encoder bitrate and packet size stats from VideoServer
        if self.server is not None:
            size_stats = self.server.last_size_stats
            L["Actual Bitrate"].setText(f"{size_stats['effective_bps'] / 1000:,.1f} kbps")
            L["Avg Packet Size"].setText(f"{size_stats['avg_packet_bytes']:,.0f} B")
            L["P / KF Packet Size"].setText(
                f"{size_stats['avg_p_bytes']:,.0f} / {size_stats['avg_kf_bytes']:,.0f} B"
            )

    def _update_config_text(self):
        """Show the run configuration."""
        timeout = self.client.reorder_timeout_ms if self.client else None
        self.config_label.setText(
            f"Resolution: {self.server.target_w}x{self.server.target_h}\n"
            f"Bitrate:    {self.server.bitrate / 1e6:.2f} Mbps\n"
            f"Scale:      {self.scale}x   FPS target: {TARGET_FPS}\n"
            f"Model:      {self.model_path or 'None'}\n"
            f"FP16:       {self.use_fp16}\n"
            f"Transport:  UDP, {MAX_DATAGRAM_PAYLOAD} B datagrams\n"
            f"Reorder:    {timeout:.0f} ms playout deadline"
        )

    def stop_pipeline(self):
        """Stop server and client, then quit the application."""
        # Guard against re-entrant calls from Stop button and closeEvent
        if self._stopped:
            return
        self._stopped = True
        print("Stopping pipeline...")
        self.stop_button.setEnabled(False)
        if hasattr(self, "_stats_timer"):
            self._stats_timer.stop()
        if self.server:
            self.server.stop()
        if self.client:
            self.client.stop()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def closeEvent(self, event):
        """Shut down background threads cleanly when the window closes."""
        self.stop_pipeline()
        super().closeEvent(event)