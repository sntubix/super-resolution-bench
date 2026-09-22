#!/usr/bin/env python3

import socket
import struct
import threading
import time
import traceback

import av

# --- Network, Framing, and Decoder Constants ---

HOST = "127.0.0.1"
PORT = 5000
EMA_ALPHA = 0.9  # Smoothing factor toward prior EMA value for latency metrics
HEADER_FMT = "!IHHBIddff"  # Network-order packet header: seq, frag_idx, frag_count, kf, src_idx, timestamps, latencies
HEADER_SIZE = struct.calcsize(HEADER_FMT)
CLIENT_HELLO_INTERVAL = 1.0
REQUESTED_SOCKET_BUFFER_BYTES = 16 * 1024 * 1024
HELLO_MAGIC = b"HELLO"
SOCKET_POLL_TIMEOUT = 0.02

DEFAULT_REORDER_TIMEOUT_MS = 100.0
REASSEMBLY_WINDOW = 256  # Max sequence gap before forcing head-of-line frame drain

# Allow PyAV/FFmpeg to emit partially concealed frames rather than dropping damaged slices
DECODER_OPTIONS = {
    "flags": "+output_corrupt",
    "flags2": "+showall",
    "ec": "guess_mvs+deblock+favor_inter",
}

ANNEXB_START_CODE = b"\x00\x00\x01"


# --- Packet Assembly Helpers ---

def _set_generous_udp_buffers(sock, label):
    """Request large UDP send/receive buffers and report what the OS granted."""
    for opt, name in ((socket.SO_RCVBUF, "SO_RCVBUF"), (socket.SO_SNDBUF, "SO_SNDBUF")):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, REQUESTED_SOCKET_BUFFER_BYTES)
            actual = sock.getsockopt(socket.SOL_SOCKET, opt)
            print(f"{label}: requested {REQUESTED_SOCKET_BUFFER_BYTES:,} {name}, got {actual:,}")
        except OSError as e:
            print(f"{label}: could not set {name}: {e}")


def assemble_fragments(frags, frag_count):
    """Concatenate the fragments that arrived, keeping the bitstream parseable.

    Fragments are raw Annex-B bytes cut at arbitrary offsets. After a missing
    fragment, data is skipped up to the next NAL start code so the decoder sees
    a truncated slice (which it conceals) followed by intact NAL units.
    """
    out = bytearray()
    in_gap = False
    for idx in range(frag_count):
        chunk = frags.get(idx)
        if chunk is None:
            in_gap = True
            continue
        if in_gap:
            # Resynchronize on the next Annex-B start code after a packet gap
            pos = chunk.find(ANNEXB_START_CODE)
            if pos < 0:
                continue  # still inside the damaged NAL unit
            chunk = chunk[pos:]
            in_gap = False
        out += chunk
    return bytes(out)


class _PendingFrame:
    """Fragments and metadata of one frame waiting in the jitter buffer."""

    __slots__ = ("seq", "frags", "frag_count", "is_kf", "src_idx", "t_capture",
                 "encode_preproc", "encode", "t_sent_min", "t_first_rx", "t_last_rx")

    def __init__(self, seq, frag_count, is_kf, src_idx, t_capture, encode_preproc, encode, t_sent, t_rx):
        self.seq = seq
        self.frags = {}
        self.frag_count = frag_count
        self.is_kf = is_kf
        self.src_idx = src_idx
        self.t_capture = t_capture
        self.encode_preproc = encode_preproc
        self.encode = encode
        self.t_sent_min = t_sent
        self.t_first_rx = t_rx
        self.t_last_rx = t_rx

    @property
    def complete(self):
        """True when every fragment of the frame has arrived."""
        return len(self.frags) >= self.frag_count


# --- UDP Stream Receiver & Upscaling Client ---

class VideoClient:
    """Receives the UDP stream, decodes, upscales and reports per-frame metrics."""

    STREAM_END_GRACE_PERIOD = 2.0

    def __init__(self, port, ui_callback=None, status_callback=None, stats_callback=None,
                 model=None, source_exhausted_event=None, on_stream_end=None, metrics_callback=None,
                 reorder_timeout_ms=DEFAULT_REORDER_TIMEOUT_MS):
        self.port = port
        self.ui_callback = ui_callback
        self.status_callback = status_callback
        self.stats_callback = stats_callback
        self.running = False
        self.sock = None
        self.client_thread = None
        self.model = model
        self.source_exhausted_event = source_exhausted_event
        self.on_stream_end = on_stream_end
        self.metrics_callback = metrics_callback
        self.reorder_timeout_ms = float(reorder_timeout_ms)

        # Protects latency EMAs and frame counters read by external callers/UIs
        self._stats_lock = threading.Lock()
        self._avg_stats = {
            "encode_preproc": 0.0, "encode": 0.0, "network": 0.0,
            "decode": 0.0, "total": 0.0, "fps": 0.0,
        }
        self._frames_output = 0
        self._frames_complete = 0          # decoded from all fragments
        self._frames_incomplete = 0        # decoded from a subset of fragments
        self._frames_lost = 0              # no fragment of the frame ever arrived
        self._frames_undecodable = 0       # data arrived but the decoder rejected / nothing usable
        self._frames_flagged_corrupt = 0   # output frames FFmpeg marked as corrupt
        self._late_fragments = 0           # arrived after their frame was already decoded

        # Jitter buffer and decoder state owned exclusively by the receiver thread
        self._pending = {}
        self._next_seq = None
        self._highest_seq = None
        self._meta_by_src = {}
        self._decoder = None

    @property
    def _cumulative_dropped_frames(self):
        """Frames missing from the output (lost in the network or undecodable)."""
        return self._frames_lost + self._frames_undecodable

    def start(self):
        """Start the receiver thread."""
        if self.running:
            return
        self.running = True
        self.client_thread = threading.Thread(target=self._run, daemon=True, name="video_client")
        self.client_thread.start()

    def stop(self):
        """Stop receiving and wait for the receiver thread to finish."""
        self.running = False
        # Closing the UDP socket unblocks recvfrom() promptly during shutdown
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
        if self.client_thread is not None and self.client_thread.is_alive():
            self.client_thread.join(timeout=10.0)

    def get_stats(self):
        """Thread-safe snapshot for UIs (latencies, counters)."""
        with self._stats_lock:
            stats = dict(self._avg_stats)
            stats.update({
                "frames_output": self._frames_output,
                "frames_complete": self._frames_complete,
                "frames_incomplete": self._frames_incomplete,
                "frames_lost": self._frames_lost,
                "frames_undecodable": self._frames_undecodable,
                "frames_flagged_corrupt": self._frames_flagged_corrupt,
                "late_fragments": self._late_fragments,
            })
        return stats

    def _make_decoder(self):
        """Create an H.264 decoder that outputs damaged frames with error concealment."""
        decoder = av.CodecContext.create("h264", "r")
        try:
            decoder.options = dict(DECODER_OPTIONS)
        except Exception as e:
            print(f"Client: could not set decoder options {DECODER_OPTIONS}: {e}")
        return decoder

    def _emit_metrics(self, row):
        """Forward one metrics row to metrics_callback."""
        if self.metrics_callback is None:
            return
        try:
            self.metrics_callback(row)
        except Exception as e:
            print(f"metrics_callback error: {e}")
            traceback.print_exc()

    def _run(self):
        """Receiver loop: send HELLOs, collect fragments, feed the jitter buffer."""
        stream_ended_naturally = False
        self._fps_timer = time.time()
        self._fps_frames = 0
        self._net_lat = []
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            _set_generous_udp_buffers(self.sock, "Client")
            self.sock.settimeout(SOCKET_POLL_TIMEOUT)

            print(f"Client: sending HELLO to {HOST}:{self.port} "
                  f"(reorder timeout {self.reorder_timeout_ms:.0f} ms)")
            if self.status_callback:
                self.status_callback("Connecting")

            self._decoder = self._make_decoder()
            last_hello = 0.0
            last_packet_time = time.time()
            connected_announced = False

            while self.running:
                now = time.time()
                # Periodically re-send HELLO so the server keeps streaming to this port
                if now - last_hello >= CLIENT_HELLO_INTERVAL:
                    try:
                        self.sock.sendto(HELLO_MAGIC, (HOST, self.port))
                    except OSError:
                        break
                    last_hello = now

                try:
                    data, _addr = self.sock.recvfrom(2048)
                except socket.timeout:
                    self._drain(force=False)
                    # Finish cleanly once upstream is exhausted and no packets arrive within grace window
                    if (
                        self.source_exhausted_event is not None
                        and self.source_exhausted_event.is_set()
                        and time.time() - last_packet_time >= self.STREAM_END_GRACE_PERIOD
                    ):
                        print(f"Client: no new data for {self.STREAM_END_GRACE_PERIOD:.0f}s "
                              f"after source exhausted — flushing and finishing.")
                        self._drain(force=True)
                        self._flush_decoder()
                        stream_ended_naturally = True
                        break
                    continue
                except OSError as e:
                    if not self.running:
                        print(f"Client stopped: {e}")
                    else:
                        print(f"Client error: {e}")
                        traceback.print_exc()
                    break

                t_received = time.time() * 1000.0
                last_packet_time = time.time()

                # Ignore malformed or truncated UDP datagrams shorter than the header
                if len(data) < HEADER_SIZE:
                    continue

                if not connected_announced:
                    connected_announced = True
                    print("Client: receiving stream")
                    if self.status_callback:
                        self.status_callback("Connected")

                (frame_seq, frag_idx, frag_count, is_kf, src_idx, t_capture, t_sent,
                 encode_preproc_latency, encode_latency) = struct.unpack(HEADER_FMT, data[:HEADER_SIZE])
                chunk = data[HEADER_SIZE:]

                if self._next_seq is None:
                    self._next_seq = frame_seq
                # Discard fragments belonging to frames already drained/decoded
                if frame_seq < self._next_seq:
                    with self._stats_lock:
                        self._late_fragments += 1
                    continue

                if self._highest_seq is None or frame_seq > self._highest_seq:
                    self._highest_seq = frame_seq

                # Insert fragment into existing frame entry or initialize a new _PendingFrame
                entry = self._pending.get(frame_seq)
                if entry is None:
                    entry = _PendingFrame(frame_seq, frag_count, bool(is_kf), src_idx, t_capture,
                                          encode_preproc_latency, encode_latency, t_sent, t_received)
                    self._pending[frame_seq] = entry
                else:
                    entry.t_sent_min = min(entry.t_sent_min, t_sent)
                    entry.t_last_rx = t_received
                entry.frags[frag_idx] = chunk

                self._drain(force=False)

        except Exception as e:
            print(f"Client error: {e}")
            traceback.print_exc()
        finally:
            if self.sock:
                try:
                    self.sock.close()
                except OSError:
                    pass
            print(
                f"Client disconnected — output {self._frames_output} frames "
                f"(complete {self._frames_complete}, incomplete {self._frames_incomplete}, "
                f"flagged corrupt {self._frames_flagged_corrupt}); "
                f"missing: lost {self._frames_lost}, undecodable {self._frames_undecodable}; "
                f"late fragments {self._late_fragments}"
            )
            if self.status_callback:
                self.status_callback("Disconnected")
            if stream_ended_naturally:
                self.running = False
                if self.on_stream_end:
                    try:
                        self.on_stream_end()
                    except Exception as e:
                        print(f"on_stream_end callback error: {e}")
                        traceback.print_exc()

    def _drain(self, force):
        """Decode frames from the head of the jitter buffer, in send order."""
        now_ms = time.time() * 1000.0
        while self._next_seq is not None:
            if self._highest_seq is None or self._next_seq > self._highest_seq:
                break

            entry = self._pending.get(self._next_seq)
            if entry is not None and entry.complete:
                del self._pending[self._next_seq]
                self._decode_entry(entry, complete=True)
                self._next_seq += 1
                continue

            # Hold head-of-line frame briefly for late fragments unless reorder timeout or window overflow hits
            if not force:
                later = [e.t_first_rx for s, e in self._pending.items() if s > self._next_seq]
                if not later:
                    break  # nothing after the head yet: its fragments may still arrive
                waited_ms = now_ms - min(later)
                too_far = self._highest_seq - self._next_seq > REASSEMBLY_WINDOW
                if waited_ms < self.reorder_timeout_ms and not too_far:
                    break

            # Give up waiting for the head frame.
            if entry is not None:
                del self._pending[self._next_seq]
                self._decode_entry(entry, complete=False)
            else:
                with self._stats_lock:
                    self._frames_lost += 1
            self._next_seq += 1

    def _decode_entry(self, entry, complete):
        """Decode one frame (complete or partial) and output the resulting pictures."""
        if complete:
            data = b"".join(entry.frags[i] for i in range(entry.frag_count))
        else:
            data = assemble_fragments(entry.frags, entry.frag_count)

        if not data:
            with self._stats_lock:
                self._frames_undecodable += 1
            return

        network_latency = entry.t_last_rx - entry.t_sent_min
        # Key per-frame telemetry by src_idx (pts) so B-frame/reordered outputs match metadata
        self._meta_by_src[entry.src_idx] = {
            "frame_seq": entry.seq,
            "src_idx": entry.src_idx,
            "is_kf": entry.is_kf,
            "t_capture": entry.t_capture,
            "encode_preproc": entry.encode_preproc,
            "encode": entry.encode,
            "network": network_latency,
            "frags_rx": len(entry.frags),
            "frags_total": entry.frag_count,
            "complete": complete,
            # Timestamps for the latency breakdown (ms, time.time() clock)
            "t_sent_first": entry.t_sent_min,
            "t_last_rx": entry.t_last_rx,
            "t_fed": time.time() * 1000.0,
        }
        # Forget metadata for pictures the decoder will never output.
        if len(self._meta_by_src) > 600:
            cutoff = entry.src_idx - 300
            for k in [k for k in self._meta_by_src if k < cutoff]:
                del self._meta_by_src[k]

        with self._stats_lock:
            if complete:
                self._frames_complete += 1
            else:
                self._frames_incomplete += 1

        packet = av.Packet(data)
        packet.pts = entry.src_idx
        t0 = time.time()
        try:
            frames = self._decoder.decode(packet)
        except Exception as e:
            # Revert optimistic complete/incomplete increment when decode throws
            with self._stats_lock:
                self._frames_undecodable += 1
                if complete:
                    self._frames_complete -= 1
                else:
                    self._frames_incomplete -= 1
            print(f"Client: decoder rejected frame seq={entry.seq} src={entry.src_idx} "
                  f"({'complete' if complete else f'{len(entry.frags)}/{entry.frag_count} frags'}): {e}")
            return
        decode_ms = (time.time() - t0) * 1000.0
        for av_frame in frames:
            self._output_frame(av_frame, decode_ms, fallback_meta=self._meta_by_src.get(entry.src_idx))

    def _flush_decoder(self):
        """Output the pictures still buffered in the decoder at end of stream."""
        try:
            t0 = time.time()
            frames = self._decoder.decode(None)
            decode_ms = (time.time() - t0) * 1000.0
        except Exception as e:
            print(f"Client: decoder flush error: {e}")
            return
        for av_frame in frames:
            self._output_frame(av_frame, decode_ms, fallback_meta=None)

    def _output_frame(self, av_frame, decode_ms, fallback_meta):
        """Convert, upscale, display and record one decoded picture."""
        t_out_of_decoder = time.time() * 1000.0
        pts = av_frame.pts
        meta = self._meta_by_src.pop(pts, None) if pts is not None else None
        if meta is None:
            meta = fallback_meta
        if meta is None:
            print(f"Client: decoded picture with unknown pts {pts}, output without metadata")
            meta = {"frame_seq": -1, "src_idx": pts if pts is not None else -1, "is_kf": False,
                    "t_capture": time.time() * 1000.0, "encode_preproc": 0.0, "encode": 0.0,
                    "network": 0.0, "frags_rx": 0, "frags_total": 0, "complete": False}

        corrupt = getattr(av_frame, "is_corrupt", None)

        t_conv = time.time()
        frame = av_frame.to_ndarray(format="bgr24")
        frame_decode_latency = decode_ms + (time.time() - t_conv) * 1000.0

        # Apply super-resolution if configured; keep decoded frame on error
        upscale_succeeded = self.model is None or not self.model._sr_on
        if self.model is not None and self.model._sr_on:
            try:
                frame = self.model.upscale_image(frame)
                upscale_succeeded = True
            except Exception as e:
                print(f"Upscale error: {e}")
                traceback.print_exc()

        t_end = time.time() * 1000.0
        total_latency = t_end - meta["t_capture"]

        if self.ui_callback:
            self.ui_callback(frame)

        preproc = infer_solo = postproc = None
        if upscale_succeeded and self.model is not None and hasattr(self.model, "get_last_frame_time"):
            try:
                preproc, postproc, infer_solo = self.model.get_last_frame_time()
            except Exception:
                pass

        with self._stats_lock:
            self._frames_output += 1
            if corrupt:
                self._frames_flagged_corrupt += 1
            s = self._avg_stats
            s["encode"] = EMA_ALPHA * s["encode"] + (1 - EMA_ALPHA) * meta["encode"]
            s["encode_preproc"] = EMA_ALPHA * s["encode_preproc"] + (1 - EMA_ALPHA) * meta["encode_preproc"]
            s["network"] = meta["network"]
            s["decode"] = EMA_ALPHA * s["decode"] + (1 - EMA_ALPHA) * frame_decode_latency
            s["total"] = EMA_ALPHA * s["total"] + (1 - EMA_ALPHA) * total_latency
            dropped_total = self._cumulative_dropped_frames
            incomplete_total = self._frames_incomplete

        # Latency breakdown: waiting times that no stage timer measures.
        def _gap(value):
            return max(0.0, value) if value is not None else None
        t_sent = meta.get("t_sent_first")
        t_last_rx = meta.get("t_last_rx")
        t_fed = meta.get("t_fed")
        # capture -> first fragment sent, minus the encode call itself:
        # frame held inside the encoder and/or waiting in the send queue
        server_wait = _gap(t_sent - meta["t_capture"] - meta["encode"]) if t_sent is not None else None
        # last fragment received -> packet given to the decoder: reassembly/jitter buffer
        jitter_wait = _gap(t_fed - t_last_rx) if t_fed is not None and t_last_rx is not None else None
        # packet given to the decoder -> picture out, minus the decode call itself:
        # picture held inside the decoder (frame reordering / frame threads)
        decoder_hold = _gap(t_out_of_decoder - t_fed - decode_ms) if t_fed is not None else None
        explained = sum(v for v in (meta["encode"], server_wait, meta["network"], jitter_wait,
                                    decoder_hold, frame_decode_latency, preproc, infer_solo, postproc)
                        if v is not None)

        row = {
            "frame_seq": meta["frame_seq"],
            "src_frame_idx": meta["src_idx"],
            "is_keyframe": bool(meta["is_kf"]),
            "t_capture_ms": meta["t_capture"],
            "encode_preproc_latency_ms": meta["encode_preproc"],
            "encode_latency_ms": meta["encode"],
            "network_latency_ms": meta["network"],
            "decode_latency_ms": frame_decode_latency,
            "total_latency_ms": total_latency,
            "cumulative_dropped_frames": dropped_total,
            "cumulative_incomplete_frames": incomplete_total,
            "fragments_received": meta["frags_rx"],
            "fragments_expected": meta["frags_total"],
            "frame_complete": bool(meta["complete"]),
            "decoder_flagged_corrupt": corrupt,
            "preproc_latency_ms": preproc,
            "model_infer_latency_ms": infer_solo,
            "postproc_latency_ms": postproc,
            "server_wait_ms": server_wait,
            "jitter_buffer_ms": jitter_wait,
            "decoder_hold_ms": decoder_hold,
            "unaccounted_ms": total_latency - explained,
        }
        self._emit_metrics(row)

        # Log periodic 1-second receive throughput and network latency summary
        self._net_lat.append(meta["network"])
        self._fps_frames += 1
        if time.time() - self._fps_timer >= 1.0:
            elapsed = time.time() - self._fps_timer
            with self._stats_lock:
                self._avg_stats["fps"] = self._fps_frames / elapsed
            nl = self._net_lat
            print(
                f"Client decode: {self._fps_frames} FPS | output {self._frames_output}, "
                f"incomplete {self._frames_incomplete}, lost {self._frames_lost}, "
                f"undecodable {self._frames_undecodable} | network latency: "
                f"avg {sum(nl) / len(nl):.2f} ms, min {min(nl):.2f} ms, max {max(nl):.2f} ms"
            )
            self._fps_frames = 0
            self._net_lat = []
            self._fps_timer = time.time()

        if self.stats_callback:
            self.stats_callback(self.get_stats())