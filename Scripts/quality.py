#!/usr/bin/env python3

import math
import cv2

# Cap infinite/near-zero-MSE PSNR at 100 dB for clean numeric reporting
PSNR_MAX_DB = 100.0


def psnr_db(reference, distorted):
    """PSNR in dB between a reference and a distorted BGR frame."""
    rh, rw = reference.shape[:2]
    dh, dw = distorted.shape[:2]

    # Align resolutions via bicubic interpolation toward whichever frame is larger
    if (rh, rw) != (dh, dw):
        if dh * dw < rh * rw:
            distorted = cv2.resize(distorted, (rw, rh), interpolation=cv2.INTER_CUBIC)
        else:
            reference = cv2.resize(reference, (dw, dh), interpolation=cv2.INTER_CUBIC)

    # Compute mean squared error across all channels and pixels
    mse = cv2.norm(reference, distorted, cv2.NORM_L2SQR) / reference.size
    if mse <= 0:
        return PSNR_MAX_DB

    # Convert 8-bit peak signal (255) and MSE into decibels, clamped to PSNR_MAX_DB
    return min(PSNR_MAX_DB, 10.0 * math.log10((255.0 ** 2) / mse))


class SequentialFrameReader:
    """Forward-only reader: get(i) returns frame i of the video.

    Skipped frames are grab()'ed (demux + decode, no colour conversion), so
    jumping over frames lost in the network is cheap. Asking for an index lower
    than the current position returns None (only index == current position can
    be served again).
    """

    def __init__(self, path):
        # Open video capture and initialize forward cursor state
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video: {path}")
        self._pos = -1
        self._last_frame = None
        self.exhausted = False

    def get(self, index):
        """Return frame `index`, or None if it is behind the reader or past the end."""
        if index < 0:
            return None

        # Serve cached frame without re-reading if requesting the current index
        if index == self._pos:
            return self._last_frame

        # Enforce strictly forward-only access once frames are passed or stream ends
        if index < self._pos or self.exhausted:
            return None

        # Fast-forward past skipped frame indices without full retrieve/color conversion
        while self._pos < index - 1:
            if not self.cap.grab():
                self.exhausted = True
                return None
            self._pos += 1

        # Decode and return the requested target frame
        ret, frame = self.cap.read()
        if not ret:
            self.exhausted = True
            return None

        self._pos = index
        self._last_frame = frame
        return frame

    def close(self):
        """Release the video file."""
        self.cap.release()