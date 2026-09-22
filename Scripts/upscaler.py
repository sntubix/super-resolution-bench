#!/usr/bin/python3

import os
import sys
import argparse
import time
import numpy as np
import torch
import cv2
from collections import deque
import torch.nn.functional as F

# Handle torchvision API movement across versions for rgb_to_grayscale
try:
    from torchvision.transforms.functional_tensor import rgb_to_grayscale
except ImportError:
    from torchvision.transforms.functional import rgb_to_grayscale


# --- Model Loaders ---

def load_from_torchsr(name, scale, device):
    """Instantiate a pretrained 3-channel model from torchsr."""
    import torchsr.models as tsr
    model_fn = getattr(tsr, name)
    model = model_fn(scale=scale, pretrained=True)
    return model, 3


def load_exported(name, scale, device):
    """Load a TorchScript (.pt) model; use 1 channel (Y) for FSRCNN/ESPCN and 3 otherwise."""
    model_path = f"../Models/{name}_x{scale}.pt"
    channel = 1 if any(n in name.lower() for n in ("fsrcnn", "espcn")) else 3
    model = torch.jit.load(model_path, map_location=device)
    return model, channel


def load_bicubic(name, scale, device):
    """Select GPU-accelerated or CPU OpenCV bicubic sentinel."""
    if device.type == "cuda":
        return "bicubic_gpu", 3
    return "bicubic", 3


def load_super_image(name, scale, device):
    """Load a pretrained PAN super-resolution model from super_image."""
    from super_image import PanModel
    name = 'eugenesiow/pan'
    model = PanModel.from_pretrained(name, scale=scale)
    model = model.to(device).eval()
    return model, 3


def load_qualcomm(name, scale, device):
    """Load a pretrained Qualcomm QuickSRNet (Small or Large) model."""
    if name.lower() == "quicksrnetlarge":
        from qai_hub_models.models.quicksrnetlarge import Model as QuickSRNet
    elif name.lower() == "quicksrnetsmall":
        from qai_hub_models.models.quicksrnetsmall import Model as QuickSRNet
    else:
        raise ValueError(f"Unsupported Qualcomm model name: {name}")

    model = QuickSRNet.from_pretrained(scale_factor=scale)
    model = model.to(device).eval()

    return model, 3


# --- Upscaler Pipeline & Timing ---

class UPSCALER():
    """Super-resolution wrapper supporting multiple backends, FP16, warmup, and stage timing."""

    def __init__(self, model_path=None, use_fp16=False, warmup=200):
        self._sr_on = False
        self._frame_count = 0
        self._fps = 30

        # Rolling window buffers of per-window average stage latencies (ms)
        self._infer_time = deque(maxlen=1000)
        self._preproc_time = deque(maxlen=1000)
        self._postproc_time = deque(maxlen=1000)
        self._model_infertime = deque(maxlen=1000)

        self._use_fp16 = use_fp16
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Running accumulators for the current window and most recent single-frame timings
        self._preproc_sum_avg = 0.0
        self._postproc_sum_avg = 0.0
        self._infer_solo_avg = 0.0
        self._infer_sum_avg = 0.0
        self._last_preproc_ms = 0.0
        self._last_infer_ms = 0.0
        self._last_postproc_ms = 0.0
        self._scale = 1
        self._channel = 3
        self._model = None
        self._loaded = False

        # Parse "<source>:<name>:<scale>" and instantiate the requested model backend
        if model_path is not None:
            source, name, scale = model_path.split(":")
            if name == "none":
                name = source
            self._sr_on = True
            self._scale = int(scale)

            try:
                loaders = {
                    "torchsr": load_from_torchsr,
                    "exported": load_exported,
                    "bicubic": load_bicubic,
                    "super-image": load_super_image,
                    "qualcom": load_qualcomm,
                }

                self._model, self._channel = loaders[source](name, self._scale, self._device)

                # Move neural network weights to target device/precision (sentinels bypass this)
                if self._model not in ("bicubic", "bicubic_gpu"):
                    self._model.eval()
                    self._model = self._model.to(self._device)

                    if self._use_fp16:
                        try:
                            self._model = self._model.to(dtype=torch.float16)
                            print(f"Model converted to FP16")
                        except Exception as e:
                            print(f"Warning: Could not convert model to FP16: {e}")
                            self._use_fp16 = False

                self._loaded = True
                print(f"channel: {self._channel}")

            except Exception as e:
                print(f"Error loading from {source}: {e}")
                import traceback
                traceback.print_exc()
                self._loaded = False
                self._model = None
                return

        # Warmup through the full pipeline (pre-processing, inference, post-processing)
        if self._loaded and warmup > 0:
            print("Warming up model...")
            dummy_frame = np.random.randint(
                0, 256, (720 // self._scale, 1280 // self._scale, 3), dtype=np.uint8)
            times = []
            for _ in range(warmup):
                self.upscale_image(dummy_frame)
                times.append(self.get_last_frame_time())   # (preproc, postproc, infer)

            # Keep only the second half: the first iterations include initialization costs
            steady = np.array(times[len(times) // 2:])
            if len(steady):
                pre, post, inf = steady.mean(axis=0)
                tot = pre + post + inf
                print(f"Warm up complete. Steady-state averages over {len(steady)} frames: "
                      f"preproc {pre:.3f} ms, inference {inf:.3f} ms, postproc {post:.3f} ms, tot {tot:.3f}")
            self.warmup_times = {"preproc": pre, "inference": inf, "postproc": post} if len(steady) else None

            # Reset the running averages so the warm-up doesn't count in the stream statistics
            self._frame_count = 0
            self._preproc_sum_avg = self._postproc_sum_avg = 0.0
            self._infer_solo_avg = self._infer_sum_avg = 0.0
            self._preproc_time.clear(); self._postproc_time.clear()
            self._model_infertime.clear(); self._infer_time.clear()

        if self._loaded:
            print(
                f'model {model_path} loaded {self._loaded} on {self._device} '
                f'sr_on={self._sr_on}, '
                f'scale={self._scale if self._model not in ("bicubic", "bicubic_gpu") else None}, '
                f'channel={self._channel if self._model not in ("bicubic", "bicubic_gpu") else None}, '
                f'fp16={self._use_fp16}'
            )
        else:
            print(f"Model loading failed: {model_path}")

    def _pre_process(self, frame):
        """Convert a BGR uint8 frame into normalized [0, 1] tensor(s) on the target device."""
        # Single-channel models operate on Y (luminance) while preserving Cr/Cb chroma
        if self._channel == 1:
            ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            y, cr, cb = cv2.split(ycrcb)

            y_tensor = torch.from_numpy(y).float().unsqueeze(0).unsqueeze(0) / 255.0
            return y_tensor.to(self._device), (cr, cb, frame.shape[:2])

        # Three-channel models consume NCHW RGB tensors
        elif self._channel == 3:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0

            return rgb_tensor.to(self._device), None

        raise ValueError(f"Unsupported channel count: {self._channel}. Expected 1 or 3.")

    def _post_process(self, output, aux_data):
        """Convert model output tensor back to a 1280x720 BGR uint8 NumPy array."""
        if output.dim() == 4:
            output = output.squeeze(0)

        # Recombine upscaled Y with bicubic-upscaled Cr/Cb chroma planes and convert to BGR
        if self._channel == 1:
            cr_np, cb_np, (orig_h, orig_w) = aux_data
            target_h, target_w = int(orig_h * self._scale), int(orig_w * self._scale)

            y = output[0] * 255.0

            cr_gpu = torch.from_numpy(cr_np).to(device=self._device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            cb_gpu = torch.from_numpy(cb_np).to(device=self._device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

            cr_out = F.interpolate(cr_gpu, size=(target_h, target_w), mode="bicubic", align_corners=False).squeeze()
            cb_out = F.interpolate(cb_gpu, size=(target_h, target_w), mode="bicubic", align_corners=False).squeeze()

            # ITU-R BT.601 YCrCb-to-RGB conversion around 128 neutral chroma offset
            cr_diff = cr_out - 128.0
            cb_diff = cb_out - 128.0

            r = y + 1.402 * cr_diff
            g = y - 0.344136 * cb_diff - 0.714136 * cr_diff
            b = y + 1.772 * cb_diff

            bgr = torch.stack([b, g, r], dim=0)

        # Reorder RGB channels back to OpenCV BGR order
        elif self._channel == 3:
            bgr = output[[2, 1, 0], :, :] * 255.0

        else:
            raise ValueError(f"Unsupported channel count: {self._channel}. Expected 1 or 3.")

        # Normalize output dimensions to 1280x720 if model output differs
        _, h, w = bgr.shape
        if (h, w) != (720, 1280):
            bgr = F.interpolate(
                bgr.unsqueeze(0),
                size=(720, 1280),
                mode="bicubic",
                align_corners=False
            ).squeeze(0)

        return bgr.clamp(0.0, 255.0).to(torch.uint8).permute(1, 2, 0).cpu().numpy()

    def upscale_image(self, frame):
        """Upscale a single BGR frame and record stage timings in milliseconds."""
        if not self._loaded:
            return frame

        start_infer = time.time_ns()
        self._frame_count += 1

        # CPU OpenCV bicubic path
        if self._model == "bicubic":
            start_upscale = time.time_ns()
            frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_CUBIC)
            upscale_time = (time.time_ns() - start_upscale) / 1000000

            self._infer_solo_avg = (self._infer_solo_avg * (self._frame_count - 1) + upscale_time) / self._frame_count
            self._last_infer_ms = upscale_time
            self._last_preproc_ms = 0.0
            self._last_postproc_ms = 0.0

        # Neural model / bicubic_gpu path: pre-process -> infer -> post-process
        else:
            start_preproc = time.time_ns()
            input_tensor, aux_data = self._pre_process(frame)
            if self._device.type == "cuda":
                torch.cuda.synchronize()
            preproc_time = (time.time_ns() - start_preproc) / 1000000
            self._preproc_sum_avg = (self._preproc_sum_avg * (self._frame_count - 1) + preproc_time) / self._frame_count
            self._last_preproc_ms = preproc_time

            start_upscale = time.time_ns()
            # bicubic_gpu defers resizing to _post_process interpolation to 1280x720
            if self._model == "bicubic_gpu":
                output_tensor = input_tensor
                upscale_time = 0.0
            else:
                with torch.inference_mode():
                    with torch.autocast(device_type=self._device.type, dtype=torch.float16, enabled=self._use_fp16):
                        if self._use_fp16 and input_tensor.dtype != torch.float16:
                            input_tensor = input_tensor.half()
                        output_tensor = self._model(input_tensor)

                if self._device.type == "cuda":
                    torch.cuda.synchronize()
                upscale_time = (time.time_ns() - start_upscale) / 1000000

            self._infer_solo_avg = (self._infer_solo_avg * (self._frame_count - 1) + upscale_time) / self._frame_count
            self._last_infer_ms = upscale_time

            start_postproc = time.time_ns()
            frame = self._post_process(output_tensor, aux_data)

            if self._device.type == "cuda":
                torch.cuda.synchronize()

            postproc_time = (time.time_ns() - start_postproc) / 1000000
            self._postproc_sum_avg = (self._postproc_sum_avg * (self._frame_count - 1) + postproc_time) / self._frame_count
            self._last_postproc_ms = postproc_time

        end_infer = time.time_ns()
        elapsed_infer = (end_infer - start_infer) / 1000000
        self._infer_sum_avg = (self._infer_sum_avg * (self._frame_count - 1) + elapsed_infer) / self._frame_count

        # Snapshot window averages every _fps frames and reset running accumulators
        if self._frame_count % self._fps == 0:
            self._preproc_time.append(self._preproc_sum_avg)
            self._model_infertime.append(self._infer_solo_avg)
            self._postproc_time.append(self._postproc_sum_avg)
            self._infer_time.append(self._infer_sum_avg)

            self._frame_count = 0
            self._preproc_sum_avg = 0.0
            self._infer_solo_avg = 0.0
            self._postproc_sum_avg = 0.0
            self._infer_sum_avg = 0.0

        return frame

    def get_last_frame_time(self):
        """Return (preproc_ms, postproc_ms, infer_ms) from the most recent frame."""
        return self._last_preproc_ms, self._last_postproc_ms, self._last_infer_ms

    def get_avg_time(self):
        """Return the latest window average (preproc_ms, postproc_ms, infer_solo_ms)."""
        if not self._preproc_time:
            return 0.0, 0.0, 0.0
        return self._preproc_time[-1], self._postproc_time[-1], self._model_infertime[-1]


# --- Benchmark Entrypoint ---

def main():
    """Run warmup and initialization benchmarks across configured models and scales."""
    for scale in (2, 3, 4):
        print(f'Tesing FSRCNN scale {scale}')
        UPSCALER(model_path=f"exported:fsrcnn:{scale}", use_fp16=True, warmup=200)

    for scale in (2, 3, 4):
        print(f'Tesing ESPCN scale {scale}')
        UPSCALER(model_path=f"exported:espcn:{scale}", use_fp16=True, warmup=200)

    for scale in (2, 3, 4):
        print(f'Tesing IMDN scale {scale}')
        UPSCALER(model_path=f"exported:imdn:{scale}", use_fp16=True, warmup=200)

    for scale in (2, 3, 4):
        print(f'Tesing QuickSRnetSmall scale {scale}')
        UPSCALER(model_path=f"exported:quicksrnetsmall:{scale}", use_fp16=True, warmup=200)

    for scale in (2, 3, 4):
        print(f'Tesing Bicubic GPU scale {scale}')
        UPSCALER(model_path=f"bicubic:bicubic_gpu:{scale}", use_fp16=True, warmup=200)

    for scale in (2, 3, 4):
        print(f'Tesing NINASR_B0 scale {scale}')
        UPSCALER(model_path=f"torchsr:ninasr_b0:{scale}", use_fp16=True, warmup=200)

    for scale in (2, 3, 4):
        print(f'Tesing CARN-M scale {scale}')
        UPSCALER(model_path=f"torchsr:carn_m:{scale}", use_fp16=True, warmup=200)

    for scale in (2, 3, 4):
        print(f'Tesing PAN scale {scale}')
        UPSCALER(model_path=f"super-image:pan:{scale}", use_fp16=True, warmup=200)


if __name__ == "__main__":
    main()