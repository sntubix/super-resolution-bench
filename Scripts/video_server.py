#!/usr/bin/env python3

import cv2
import socket
import struct
import threading
import queue
import time
import traceback
import av
from fractions import Fraction

# --- UDP Framing, Timing, and Bitrate Constants ---

HOST = "127.0.0.1"
PORT = 5000
TARGET_FPS = 30
MAX_DATAGRAM_PAYLOAD = 1200
HEADER_FMT = "!IHHBIddff"  # Network-order packet header: seq, frag_idx, frag_count, kf, src_idx, timestamps, latencies
HEADER_SIZE = struct.calcsize(HEADER_FMT)
MAX_FRAGMENT_BYTES = MAX_DATAGRAM_PAYLOAD - HEADER_SIZE
CLIENT_TIMEOUT = 3.0
REQUESTED_SOCKET_BUFFER_BYTES = 16 * 1024 * 1024
HELLO_MAGIC = b"HELLO"
BITRATE_THRESH = 2.5


# --- Socket and Bitrate Helpers ---

def _set_generous_udp_buffers(sock, label):
    """Request large UDP receive/send buffers and report the OS-granted sizes."""
    for opt, name in ((socket.SO_RCVBUF, "SO_RCVBUF"), (socket.SO_SNDBUF, "SO_SNDBUF")):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, REQUESTED_SOCKET_BUFFER_BYTES)
            actual = sock.getsockopt(socket.SOL_SOCKET, opt)
            print(f"{label}: requested {REQUESTED_SOCKET_BUFFER_BYTES:,} {name}, got {actual:,}")
        except OSError as e:
            print(f"{label}: could not set {name}: {e}")


def _compute_divider(scaling, scale):
    """Compute bitrate scaling factor scale**scaling."""
    return scale ** scaling


# --- UDP Video Server ---

class VideoServer:
    """Captures video frames, encodes H.264 packets, and fragments them over UDP."""

    def __init__(self, video_path, port, scale=1, scaling=0, bitrate=300, status_callback=None):
        self.video_path = video_path
        self.port = port
        self.scale = scale
        self.status_callback = status_callback

        self.scaling = scaling
        # Derive target encoder bitrate from base threshold and upscaling divider
        self.bitrate = int(BITRATE_THRESH * 1000000)
        self.bitrate = int(self.bitrate / _compute_divider(scaling, self.scale))
        print(f"Encoder bitrate set to: {self.bitrate}")

        self.running = False
        self.frame_queue = queue.Queue(maxsize=30)
        self.sock = None
        self.server_thread = None
        self.server_ready = threading.Event()
        self._capture_thread = None
        self._sender_thread = None
        self._listener_thread = None

        # Client registration and stream control state
        self._client_addr = None
        self._client_last_seen = 0.0
        self._send_errors = 0
        self._client_lock = threading.Lock()
        self._force_keyframe = threading.Event()
        # Capture starts once a client has registered, so the whole video is streamed.
        self._client_registered = threading.Event()

        self.source_exhausted = threading.Event()

        self.target_w = 1280 // scale
        self.target_h = 720 // scale

        self.last_size_stats = {
            "avg_packet_bytes": 0.0,
            "avg_p_bytes": 0.0,
            "avg_kf_bytes": 0.0,
            "effective_bps": 0.0,
        }

        print(f"Target resolution: {self.target_w}x{self.target_h}, Bitrate: {self.bitrate} bps")

    def start(self):
        """Start the server coordinator thread and wait until socket binding completes."""
        if self.running:
            return

        self.running = True
        self.server_thread = threading.Thread(target=self._serve, daemon=True)
        self.server_thread.start()

        if not self.server_ready.wait(timeout=5.0):
            print("WARNING: Server did not start in time")

    def stop(self):
        """Stop all worker threads, close the socket, and drain queued frames."""
        self.running = False

        # Closing the socket unblocks recvfrom() in the listener thread
        if self.sock:
            try:
                self.sock.close()
            except:
                pass

        # Flush any buffered payloads so blocked producers/consumers do not linger
        try:
            while True:
                self.frame_queue.get_nowait()
        except queue.Empty:
            pass

        for t in (self._capture_thread, self._listener_thread, self._sender_thread):
            if t is not None and t.is_alive():
                t.join(timeout=5.0)
                if t.is_alive():
                    print(
                        f"WARNING: {t.name} did not exit within 5s of "
                        f"stop() — it may still be mid-call."
                    )

    def _serve(self):
        """Bind the UDP socket, launch capture/listener/sender threads, and supervise."""
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            _set_generous_udp_buffers(self.sock, "Server")
            self.sock.bind((HOST, self.port))

            self.sock.settimeout(1.0)
            print(f"Server listening (UDP) on {HOST}:{self.port}")

            self.server_ready.set()

            self._capture_thread = threading.Thread(
                target=self._capture_and_encode, daemon=True, name="capture_encode"
            )
            self._capture_thread.start()

            self._listener_thread = threading.Thread(
                target=self._listen_for_clients, daemon=True, name="udp_listener"
            )
            self._listener_thread.start()

            self._sender_thread = threading.Thread(
                target=self._send_loop, daemon=True, name="udp_sender"
            )
            self._sender_thread.start()

            while self.running:
                time.sleep(0.2)

        except Exception as e:
            print(f"Server error: {e}")
            traceback.print_exc()
        finally:
            if self.sock:
                try:
                    self.sock.close()
                except:
                    pass
            print("Server stopped")

    def _listen_for_clients(self):
        """Receive HELLO keepalives/registrations and request a keyframe on client switch."""
        while self.running:
            try:
                data, addr = self.sock.recvfrom(64)
            except socket.timeout:
                continue
            except OSError:
                break
            except Exception as e:
                if self.running:
                    print(f"Listener error: {e}")
                continue

            if data != HELLO_MAGIC:
                continue  # not a HELLO; ignore

            with self._client_lock:
                is_new_or_returning = addr != self._client_addr
                self._client_addr = addr
                self._client_last_seen = time.time()

            # Reset stale queue and force an IDR keyframe when a new or reconnected client appears
            if is_new_or_returning:
                print(f"Client registered: {addr}")
                self._client_registered.set()
                self._force_keyframe.set()
                try:
                    while True:
                        self.frame_queue.get_nowait()
                except queue.Empty:
                    pass

    def _capture_and_encode(self):
        """Capture frames from video and encode to H.264"""
        try:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                print(f"Error opening video: {self.video_path}")
                self.source_exhausted.set()
                return

            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_delay = 1.0 / fps if fps > 0 else 0.033

            print(f"Video FPS: {fps}")

            encode_w, encode_h = self.target_w, self.target_h

            encoder, codec_name = self._open_encoder(encode_w, encode_h)
            print(f"Using codec: {codec_name}, resolution: {encode_w}x{encode_h}, bitrate: {self.bitrate}")

            # Ensure Annex-B parameter sets (SPS/PPS) accompany keyframes
            extra_bsf = av.BitStreamFilterContext('dump_extra=freq=keyframe')

            frame_count = 0
            last_time = time.time()
            bytes_since_report = 0
            packets_since_report = 0
            keyframe_bytes_since_report = 0
            keyframe_count_since_report = 0
            report_start_time = time.time()

            # Timestamps per source frame, looked up by packet pts when the
            # encoder emits the packet (it may buffer several frames).
            frame_meta = {}
            src_idx = 0

            # Hold capture until a client registers so frames aren't dropped upfront
            print("Waiting for a client to register before starting capture...")
            while self.running and not self._client_registered.wait(timeout=0.2):
                pass
            if not self.running:
                cap.release()
                return

            print("Starting frame capture and encoding...")

            while self.running:
                ret, frame = cap.read()
                if not ret:
                    print("End of video reached")
                    break
                t_capture = time.time() * 1000.0

                start_encode = time.time()

                # Resize to target resolution and convert BGR (OpenCV) -> RGB (PyAV)
                frame = cv2.resize(frame, (self.target_w, self.target_h), interpolation=cv2.INTER_LANCZOS4)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Create PyAV frame and tag pts with source frame index for metadata lookup
                av_frame = av.VideoFrame.from_ndarray(frame_rgb, format='rgb24')
                av_frame.pts = src_idx

                if self._force_keyframe.is_set():
                    self._force_keyframe.clear()
                    av_frame.pict_type = av.video.frame.PictureType.I

                encode_preproc_latency = (time.time() - start_encode) * 1000.0

                # Encode frame and enqueue resulting bitstream packets
                try:
                    packets = encoder.encode(av_frame)

                    encode_latency = (time.time() - start_encode) * 1000.0
                    frame_meta[src_idx] = (t_capture, encode_preproc_latency, encode_latency)

                    for packet in packets:
                        pkt_idx, pkt_meta = self._pop_meta(frame_meta, packet)
                        for filtered in extra_bsf.filter(packet):
                            packet_bytes = bytes(filtered)

                            bytes_since_report += len(packet_bytes)
                            packets_since_report += 1
                            if filtered.is_keyframe:
                                keyframe_bytes_since_report += len(packet_bytes)
                                keyframe_count_since_report += 1

                            if not self.running:
                                break

                            payload = {
                                "src_idx": pkt_idx,
                                "t_capture": pkt_meta[0],
                                "encode_preproc_latency": pkt_meta[1],
                                "encode_latency": pkt_meta[2],
                                "packet": packet_bytes,
                                "is_keyframe": filtered.is_keyframe,
                            }
                            # Block until queued: dropping an encoded frame would
                            # corrupt all following P-frames.
                            while self.running:
                                try:
                                    self.frame_queue.put(payload, timeout=0.2)
                                    break
                                except queue.Full:
                                    continue

                except Exception as e:
                    print(f"Encode error: {e}")
                    traceback.print_exc()

                frame_count += 1
                src_idx += 1

                # Pace capture to the source video's frame rate
                elapsed = time.time() - last_time
                sleep_time = frame_delay - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                last_time = time.time()

                # Emit periodic bitstream size and throughput statistics every 100 frames
                if frame_count % 100 == 0:
                    elapsed_report = time.time() - report_start_time
                    avg_packet_bytes = bytes_since_report / packets_since_report if packets_since_report else 0
                    non_kf_packets = packets_since_report - keyframe_count_since_report
                    non_kf_bytes = bytes_since_report - keyframe_bytes_since_report
                    avg_non_kf_bytes = non_kf_bytes / non_kf_packets if non_kf_packets else 0
                    avg_kf_bytes = (
                        keyframe_bytes_since_report / keyframe_count_since_report
                        if keyframe_count_since_report else 0
                    )
                    effective_bps = (bytes_since_report * 8) / elapsed_report if elapsed_report > 0 else 0
                    approx_fragments = max(1, -(-int(avg_kf_bytes) // MAX_FRAGMENT_BYTES)) if avg_kf_bytes else 0
                    print(
                        f"Encoded {frame_count} frames, queue: {self.frame_queue.qsize()} | "
                        f"resolution: {self.target_w}x{self.target_h}, target bitrate: {self.bitrate} bps | "
                        f"actual: {effective_bps:,.0f} bps over last {packets_since_report} packets "
                        f"(avg {avg_packet_bytes:,.0f} B/pkt, "
                        f"P-frame avg {avg_non_kf_bytes:,.0f} B, "
                        f"keyframe avg {avg_kf_bytes:,.0f} B over {keyframe_count_since_report} keyframes "
                        f"~{approx_fragments} UDP fragments/keyframe)"
                    )
                    self.last_size_stats = {
                        "avg_packet_bytes": avg_packet_bytes,
                        "avg_p_bytes": avg_non_kf_bytes,
                        "avg_kf_bytes": avg_kf_bytes,
                        "effective_bps": effective_bps,
                    }
                    bytes_since_report = 0
                    packets_since_report = 0
                    keyframe_bytes_since_report = 0
                    keyframe_count_since_report = 0
                    report_start_time = time.time()

            # Flush trailing delayed packets from the encoder before signaling EOF
            try:
                packets = encoder.encode(None)
                for packet in packets:
                    pkt_idx, pkt_meta = self._pop_meta(frame_meta, packet)
                    for filtered in extra_bsf.filter(packet):
                        payload = {
                            "src_idx": pkt_idx,
                            "t_capture": pkt_meta[0],
                            "encode_preproc_latency": pkt_meta[1],
                            "encode_latency": pkt_meta[2],
                            "packet": bytes(filtered),
                            "is_keyframe": filtered.is_keyframe,
                        }
                        try:
                            self.frame_queue.put(payload, timeout=0.5)
                        except queue.Full:
                            pass
            except Exception as e:
                print(f"Encoder flush error: {e}")
                traceback.print_exc()

            cap.release()
            self.source_exhausted.set()
            print("Capture/encode thread ended")

        except Exception as e:
            print(f"Capture error: {e}")
            traceback.print_exc()
            self.source_exhausted.set()

    def _open_encoder(self, width, height):
        """Open NVENC if it works on this machine, otherwise fall back to libx264."""
        candidates = []
        if 'h264_nvenc' in av.codecs_available:
            candidates.append('h264_nvenc')
        candidates.append('h264')
        last_error = None
        for codec_name in candidates:
            try:
                encoder = av.CodecContext.create(codec_name, 'w')
                encoder.width = width
                encoder.height = height
                encoder.pix_fmt = 'yuv420p'
                encoder.time_base = Fraction(1, TARGET_FPS)
                encoder.bit_rate = self.bitrate
                encoder.gop_size = 30
                encoder.max_b_frames = 0
                if codec_name == 'h264_nvenc':
                    encoder.options = {"rc": "cbr", "preset": "p1", "tune": "ull",
                                       "zerolatency": "1", "delay": "0", "rc-lookahead": "0"}
                    print("Requested NVENC rate control: CBR, ultra-low-latency")
                else:
                    encoder.options = {"preset": "veryfast", "tune": "zerolatency"}
                encoder.open()
                return encoder, codec_name
            except Exception as e:
                last_error = e
                print(f"Encoder {codec_name} unavailable ({e}), trying next option")
        raise RuntimeError(f"No usable H.264 encoder: {last_error}")

    @staticmethod
    def _pop_meta(frame_meta, packet):
        """Return (src_idx, (t_capture, preproc_ms, encode_ms)) for an encoded packet."""
        pts = packet.pts
        if pts is not None and pts in frame_meta:
            idx = int(pts)
            meta = frame_meta.pop(idx)
            # Discard metadata of frames the encoder can no longer emit.
            for stale in [k for k in frame_meta if k < idx - 300]:
                del frame_meta[stale]
            return idx, meta
        print(f"WARNING: encoded packet has unknown pts {pts}; timestamps for it are approximate")
        idx = int(pts) if pts is not None else 0
        return idx, (time.time() * 1000.0, 0.0, 0.0)

    def _send_loop(self):
        """Dequeue encoded packets, fragment them to MTU size, and send over UDP."""
        frame_seq = 0
        frame_count = 0
        fps_timer = time.time()

        print("Sender ready, waiting for a client to register...")

        while self.running:
            try:
                payload = self.frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if payload is None:
                continue

            # Check client liveness before transmitting
            with self._client_lock:
                addr = self._client_addr
                if addr is not None and time.time() - self._client_last_seen > CLIENT_TIMEOUT:
                    print(f"Client {addr} timed out (no HELLO for {CLIENT_TIMEOUT}s), no longer sending")
                    self._client_addr = None
                    addr = None

            if addr is None:
                continue

            packet_bytes = payload["packet"]
            t_capture = payload["t_capture"]
            encode_latency = payload["encode_latency"]
            encode_preproc_latency = payload["encode_preproc_latency"]
            is_keyframe = payload.get("is_keyframe", False)
            src_idx = payload.get("src_idx", 0) % (2 ** 32)

            # Split frame bitstream into UDP datagrams up to MAX_DATAGRAM_PAYLOAD bytes
            frag_count = max(1, -(-len(packet_bytes) // MAX_FRAGMENT_BYTES))
            for frag_idx in range(frag_count):
                start = frag_idx * MAX_FRAGMENT_BYTES
                chunk = packet_bytes[start:start + MAX_FRAGMENT_BYTES]
                t_sent = time.time() * 1000.0
                header = struct.pack(
                    HEADER_FMT,
                    frame_seq,
                    frag_idx,
                    frag_count,
                    1 if is_keyframe else 0,
                    src_idx,
                    t_capture,
                    t_sent,
                    encode_preproc_latency,
                    encode_latency,
                )
                try:
                    self.sock.sendto(header + chunk, addr)
                except OSError as e:
                    if not self.running:
                        break
                    # Transient send failure (e.g. ENOBUFS when the qdisc queue
                    # is full): count the fragment as lost and send the rest.
                    self._send_errors += 1
                    if self._send_errors <= 5 or self._send_errors % 1000 == 0:
                        print(f"Server: sendto failed ({e}); fragment counted as lost "
                              f"[{self._send_errors} total]")

            if not self.running:
                break

            frame_seq = (frame_seq + 1) % (2 ** 32)
            frame_count += 1

            # Log outgoing frame rate once per second
            if time.time() - fps_timer >= 1.0:
                print(f"Sending to {addr}: {frame_count} FPS")
                frame_count = 0
                fps_timer = time.time()