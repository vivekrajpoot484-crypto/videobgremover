"""Core Robust Video Matting (RVM) video processing engine with 4GB VRAM optimization."""

from __future__ import annotations

import gc
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .config import (
    DEFAULT_MODEL_PATH,
    RVM_REPO_DIR,
    BackgroundMode,
    ProcessingConfig,
    resolve_dimensions,
    resolve_ffmpeg_binaries,
)
from .ffmpeg_utils import (
    FFmpegFrameReader,
    FFmpegFrameWriter,
    VideoInfo,
    check_alpha_encoder_support,
    probe_video,
    verify_transparent_output,
)

# Force completely offline Torch behavior and import the official RVM repository.
os.environ.setdefault("TORCH_HUB_OFFLINE", "1")
if str(RVM_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(RVM_REPO_DIR))

from model import MattingNetwork  # noqa: E402

LOGGER = logging.getLogger("rvm_app.engine")


@dataclass
class DeviceStatus:
    """Runtime hardware capabilities reported to the GUI."""

    cuda_available: bool
    device_name: str
    vram_total_mb: int
    fp16_supported: bool
    compute_capability: Optional[Tuple[int, int]]


@dataclass
class ProgressUpdate:
    """Live progress payload emitted during video processing."""

    frame_index: int
    total_frames: int
    percent: float
    fps: float
    eta_seconds: float
    device_label: str
    status_text: str


@dataclass
class JobResult:
    """Summary returned when a single video finishes or stops."""

    input_path: str
    output_path: str
    frames_processed: int
    total_frames: int
    elapsed_seconds: float
    average_fps: float
    stopped_early: bool
    device_used: str
    precision_used: str
    output_resolution: Tuple[int, int]
    alpha_verified: bool
    audio_preserved: bool


def get_device_status() -> DeviceStatus:
    """Detect NVIDIA CUDA GPU, VRAM capacity, and FP16 tensor core support."""
    if not torch.cuda.is_available():
        return DeviceStatus(
            cuda_available=False,
            device_name="CPU (No CUDA GPU detected)",
            vram_total_mb=0,
            fp16_supported=False,
            compute_capability=None,
        )

    props = torch.cuda.get_device_properties(0)
    cc = (props.major, props.minor)
    vram_mb = int(round(props.total_memory / (1024 * 1024)))
    return DeviceStatus(
        cuda_available=True,
        device_name=props.name,
        vram_total_mb=vram_mb,
        fp16_supported=props.major >= 7,
        compute_capability=cc,
    )


def compute_auto_downsample_ratio(height: int, width: int) -> float:
    """Official RVM auto downsample heuristic targeting max 512px internal backbone size."""
    ratio = min(512.0 / float(max(height, width)), 1.0)
    return round(max(0.1, ratio), 4)


def _resize_cover_or_contain(
    image_rgb: np.ndarray,
    target_w: int,
    target_h: int,
    fit_mode: str = "cover",
) -> np.ndarray:
    """Resize RGB image cleanly to target dimensions using cover (crop) or contain (letterbox)."""
    src_h, src_w = image_rgb.shape[:2]
    if src_w == target_w and src_h == target_h:
        return image_rgb

    if fit_mode == "contain":
        scale = min(target_w / float(src_w), target_h / float(src_h))
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        x0 = (target_w - new_w) // 2
        y0 = (target_h - new_h) // 2
        canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
        return canvas

    # Default: cover (aspect-fill center crop)
    scale = max(target_w / float(src_w), target_h / float(src_h))
    new_w = max(target_w, int(round(src_w * scale)))
    new_h = max(target_h, int(round(src_h * scale)))
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x0 = (new_w - target_w) // 2
    y0 = (new_h - target_h) // 2
    return resized[y0 : y0 + target_h, x0 : x0 + target_w].copy()


def _rgb_uint8_to_tensor(frame_rgb: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Convert contiguous HWC uint8 RGB numpy array to NCHW float tensor [0, 1] on target device."""
    arr = np.array(frame_rgb, copy=True) if not frame_rgb.flags.writeable else np.ascontiguousarray(frame_rgb)
    tensor = torch.from_numpy(arr).to(device=device)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(dtype=dtype).div_(255.0)
    return tensor


def _render_checkerboard_preview(rgba_uint8: np.ndarray, cell_size: int = 16) -> np.ndarray:
    """Composite RGBA frame over a dark neutral checkerboard for live GUI preview."""
    h, w = rgba_uint8.shape[:2]
    y_idx = np.arange(h)[:, None] // cell_size
    x_idx = np.arange(w)[None, :] // cell_size
    mask = ((x_idx + y_idx) % 2) == 0
    bg = np.empty((h, w, 3), dtype=np.float32)
    bg[mask] = (46.0, 48.0, 54.0)
    bg[~mask] = (32.0, 34.0, 38.0)

    alpha = rgba_uint8[:, :, 3:4].astype(np.float32) / 255.0
    fg = rgba_uint8[:, :, :3].astype(np.float32)
    comp = fg * alpha + bg * (1.0 - alpha)
    return np.clip(comp, 0, 255).astype(np.uint8)


def _downscale_for_preview(img_rgb: np.ndarray, max_dim: int = 860) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    if max(h, w) <= max_dim:
        return img_rgb
    scale = max_dim / float(max(h, w))
    return cv2.resize(
        img_rgb,
        (max(2, int(round(w * scale))), max(2, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _prepare_blur_background(
    frame_rgb: np.ndarray,
    out_w: int,
    out_h: int,
    blur_strength: int,
) -> np.ndarray:
    """Create a smooth blurred RGB background matching target output dimensions."""
    src_for_blur = (
        frame_rgb
        if (frame_rgb.shape[1], frame_rgb.shape[0]) == (out_w, out_h)
        else cv2.resize(frame_rgb, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    )
    blur_ksize = max(3, int(blur_strength) | 1)
    half_w = max(2, out_w // 2)
    half_h = max(2, out_h // 2)
    small = cv2.resize(src_for_blur, (half_w, half_h), interpolation=cv2.INTER_AREA)
    small_k = max(3, (blur_ksize // 2) | 1)
    blurred_small = cv2.GaussianBlur(small, (small_k, small_k), 0)
    return cv2.resize(blurred_small, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


def build_output_path(input_path: str, cfg: ProcessingConfig) -> Path:
    """Generate a collision-safe output file or PNG sequence directory path."""
    out_root = Path(cfg.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    stem = Path(input_path).stem

    mode_suffix_ext = {
        BackgroundMode.TRANSPARENT_WEBM: ("transparent", ".webm"),
        BackgroundMode.TRANSPARENT_MOV: ("prores_alpha", ".mov"),
        BackgroundMode.PNG_SEQUENCE: ("png_rgba", ""),
        BackgroundMode.SOLID_COLOR: ("solid_bg", ".mp4"),
        BackgroundMode.CUSTOM_IMAGE: ("image_bg", ".mp4"),
        BackgroundMode.CUSTOM_VIDEO: ("video_bg", ".mp4"),
        BackgroundMode.BLUR: ("blur_bg", ".mp4"),
    }
    tag, ext = mode_suffix_ext[cfg.background_mode]

    if cfg.background_mode == BackgroundMode.PNG_SEQUENCE:
        candidate = out_root / f"{stem}_{tag}"
        idx = 1
        while candidate.exists() and any(candidate.iterdir()):
            candidate = out_root / f"{stem}_{tag}_{idx}"
            idx += 1
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate

    candidate = out_root / f"{stem}_{tag}{ext}"
    idx = 1
    while candidate.exists():
        candidate = out_root / f"{stem}_{tag}_{idx}{ext}"
        idx += 1
    return candidate


class RVMEngine:
    """Official RVM MobileNetV3 segmentation engine optimized for 4GB VRAM."""

    def __init__(self) -> None:
        self._model: Optional[MattingNetwork] = None
        self._loaded_key: Optional[Tuple[str, str, str]] = None

    def unload(self) -> None:
        """Release cached model from GPU/RAM."""
        self._model = None
        self._loaded_key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def ensure_model_loaded(
        self,
        model_path: str,
        use_gpu: bool,
        use_fp16: bool,
    ) -> Tuple[MattingNetwork, torch.device, torch.dtype, str]:
        """Load official MobileNetV3 weights locally and select compatible device/dtype."""
        resolved_model = Path(model_path or DEFAULT_MODEL_PATH)
        if not resolved_model.is_file():
            raise FileNotFoundError(
                f"Official RVM MobileNetV3 checkpoint not found at '{resolved_model}'. "
                "Please place rvm_mobilenetv3.pth inside E:\\AI-Background-Remover\\models\\."
            )

        status = get_device_status()
        if use_gpu and status.cuda_available:
            device = torch.device("cuda")
            dtype = torch.float16 if (use_fp16 and status.fp16_supported) else torch.float32
            device_label = f"GPU: {status.device_name} ({'FP16' if dtype == torch.float16 else 'FP32'})"
        else:
            device = torch.device("cpu")
            dtype = torch.float32
            device_label = "CPU (FP32)"

        key = (str(resolved_model), str(device), str(dtype))
        if self._model is not None and self._loaded_key == key:
            return self._model, device, dtype, device_label

        LOGGER.info("Loading RVM MobileNetV3 from %s on %s (%s)", resolved_model, device, dtype)
        self.unload()

        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        model = MattingNetwork(variant="mobilenetv3", refiner="deep_guided_filter", pretrained_backbone=False)
        state_dict = torch.load(str(resolved_model), map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model = model.to(device=device, dtype=dtype).eval()

        self._model = model
        self._loaded_key = key
        return model, device, dtype, device_label

    def preview_single_frame(self, frame_rgb: np.ndarray, cfg: ProcessingConfig) -> np.ndarray:
        """Run a single-frame RVM matting preview for interactive GUI settings inspection."""
        src_h, src_w = frame_rgb.shape[:2]
        proc_w, proc_h = resolve_dimensions(
            src_w,
            src_h,
            cfg.processing_res_preset,
            cfg.processing_width,
            cfg.processing_height,
            cfg.maintain_aspect_ratio,
        )
        out_w, out_h = resolve_dimensions(
            src_w,
            src_h,
            cfg.output_res_preset,
            cfg.output_width,
            cfg.output_height,
            cfg.maintain_aspect_ratio,
            processing_dims=(proc_w, proc_h),
        )
        downsample_ratio = (
            compute_auto_downsample_ratio(proc_h, proc_w)
            if cfg.downsample_mode == "auto"
            else float(min(1.0, max(0.1, cfg.downsample_ratio)))
        )

        model, device, dtype, _ = self.ensure_model_loaded(
            cfg.model_path,
            cfg.use_gpu,
            cfg.use_fp16,
        )
        resized = (
            frame_rgb
            if (proc_w, proc_h) == (src_w, src_h)
            else cv2.resize(frame_rgb, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        )
        src_tensor = _rgb_uint8_to_tensor(resized, device, dtype)
        rec = [None, None, None, None]
        with torch.inference_mode():
            fgr, pha, *rec = model(src_tensor, *rec, downsample_ratio)
            if (out_w, out_h) != (proc_w, proc_h):
                fgr = F.interpolate(fgr, size=(out_h, out_w), mode="bilinear", align_corners=False)
                pha = F.interpolate(pha, size=(out_h, out_w), mode="bilinear", align_corners=False)

            if cfg.background_mode in BackgroundMode.TRANSPARENT_MODES:
                fgr_clean = fgr * pha.gt(0)
                rgba_u8 = (
                    torch.cat([fgr_clean, pha], dim=1)[0]
                    .clamp_(0.0, 1.0)
                    .mul_(255.0)
                    .byte()
                    .permute(1, 2, 0)
                    .contiguous()
                    .cpu()
                    .numpy()
                )
                return _render_checkerboard_preview(_downscale_for_preview(rgba_u8))

            bg_rgb: Optional[np.ndarray] = None
            if cfg.background_mode == BackgroundMode.SOLID_COLOR:
                r, g, b = cfg.solid_color
                bg_tensor = (
                    torch.tensor([r, g, b], device=device, dtype=dtype)
                    .div_(255.0)
                    .view(1, 3, 1, 1)
                    .expand(1, 3, out_h, out_w)
                    .contiguous()
                )
            elif cfg.background_mode == BackgroundMode.CUSTOM_IMAGE and os.path.isfile(cfg.bg_image_path):
                bg_bgr = cv2.imread(cfg.bg_image_path, cv2.IMREAD_COLOR)
                if bg_bgr is not None:
                    bg_rgb = _resize_cover_or_contain(
                        cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB), out_w, out_h, cfg.bg_fit_mode
                    )
                else:
                    bg_rgb = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                bg_tensor = _rgb_uint8_to_tensor(bg_rgb, device, dtype)
            elif cfg.background_mode == BackgroundMode.CUSTOM_VIDEO and os.path.isfile(cfg.bg_video_path):
                cap = cv2.VideoCapture(cfg.bg_video_path)
                ret, bg_bgr = cap.read()
                cap.release()
                if ret and bg_bgr is not None:
                    bg_rgb = _resize_cover_or_contain(
                        cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB), out_w, out_h, cfg.bg_fit_mode
                    )
                else:
                    bg_rgb = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                bg_tensor = _rgb_uint8_to_tensor(bg_rgb, device, dtype)
            else:
                bg_rgb = _prepare_blur_background(frame_rgb, out_w, out_h, cfg.blur_strength)
                bg_tensor = _rgb_uint8_to_tensor(bg_rgb, device, dtype)

            com = fgr * pha + bg_tensor * (1.0 - pha)
            rgb_u8 = (
                com[0]
                .clamp_(0.0, 1.0)
                .mul_(255.0)
                .byte()
                .permute(1, 2, 0)
                .contiguous()
                .cpu()
                .numpy()
            )
            return _downscale_for_preview(rgb_u8)

    def process_video(
        self,
        input_path: str,
        cfg: ProcessingConfig,
        output_path: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[ProgressUpdate], None]] = None,
        preview_cb: Optional[Callable[[np.ndarray], None]] = None,
    ) -> JobResult:
        """Process a video frame-by-frame with recurrent state management and export result."""
        if not os.path.isfile(input_path):
            raise FileNotFoundError(f"Input video not found: {input_path}")

        ffmpeg_path, ffprobe_path = resolve_ffmpeg_binaries()
        src_info: VideoInfo = probe_video(ffprobe_path, input_path)

        # Verify transparent video codec capability up front before processing frames.
        if cfg.background_mode in (BackgroundMode.TRANSPARENT_WEBM, BackgroundMode.TRANSPARENT_MOV):
            ok, msg = check_alpha_encoder_support(ffmpeg_path, cfg.background_mode)
            if not ok:
                raise RuntimeError(msg)

        proc_w, proc_h = resolve_dimensions(
            src_info.width,
            src_info.height,
            cfg.processing_res_preset,
            cfg.processing_width,
            cfg.processing_height,
            cfg.maintain_aspect_ratio,
        )
        out_w, out_h = resolve_dimensions(
            src_info.width,
            src_info.height,
            cfg.output_res_preset,
            cfg.output_width,
            cfg.output_height,
            cfg.maintain_aspect_ratio,
            processing_dims=(proc_w, proc_h),
        )

        target_fps = (
            max(1.0, float(cfg.target_fps))
            if cfg.fps_mode == "custom"
            else src_info.fps
        )
        est_total_frames = (
            max(1, int(round(src_info.duration_sec * target_fps)))
            if (cfg.fps_mode == "custom" and src_info.duration_sec > 0)
            else max(1, src_info.frame_count)
        )

        if cfg.downsample_mode == "auto":
            downsample_ratio = compute_auto_downsample_ratio(proc_h, proc_w)
        else:
            downsample_ratio = float(min(1.0, max(0.1, cfg.downsample_ratio)))

        model, device, dtype, device_label = self.ensure_model_loaded(
            cfg.model_path,
            cfg.use_gpu,
            cfg.use_fp16,
        )

        final_output = Path(output_path) if output_path else build_output_path(input_path, cfg)
        if cfg.background_mode == BackgroundMode.PNG_SEQUENCE:
            final_output.mkdir(parents=True, exist_ok=True)
        else:
            final_output.parent.mkdir(parents=True, exist_ok=True)

        # Prepare background assets if needed.
        bg_tensor_static: Optional[torch.Tensor] = None
        bg_video_cap: Optional[cv2.VideoCapture] = None

        if cfg.background_mode == BackgroundMode.SOLID_COLOR:
            r, g, b = cfg.solid_color
            bg_tensor_static = (
                torch.tensor([r, g, b], device=device, dtype=dtype)
                .div_(255.0)
                .view(1, 3, 1, 1)
                .expand(1, 3, out_h, out_w)
                .contiguous()
            )
        elif cfg.background_mode == BackgroundMode.CUSTOM_IMAGE:
            if not cfg.bg_image_path or not os.path.isfile(cfg.bg_image_path):
                raise FileNotFoundError("Please select a valid custom background image.")
            bg_bgr = cv2.imread(cfg.bg_image_path, cv2.IMREAD_COLOR)
            if bg_bgr is None:
                raise RuntimeError(f"Could not decode background image: {cfg.bg_image_path}")
            bg_rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)
            bg_fitted = _resize_cover_or_contain(bg_rgb, out_w, out_h, cfg.bg_fit_mode)
            bg_tensor_static = _rgb_uint8_to_tensor(bg_fitted, device, dtype)
        elif cfg.background_mode == BackgroundMode.CUSTOM_VIDEO:
            if not cfg.bg_video_path or not os.path.isfile(cfg.bg_video_path):
                raise FileNotFoundError("Please select a valid custom background video.")
            bg_video_cap = cv2.VideoCapture(cfg.bg_video_path)
            if not bg_video_cap.isOpened():
                raise RuntimeError(f"Could not open background video: {cfg.bg_video_path}")

        reader = FFmpegFrameReader(
            ffmpeg_path=ffmpeg_path,
            input_path=input_path,
            target_w=proc_w,
            target_h=proc_h,
            target_fps=target_fps if cfg.fps_mode == "custom" else None,
        )

        # If Output Resolution differs from Processing Resolution and blur mode is active,
        # keep a crisp full-res reader OR resize the processed RGB frame cleanly before blur.
        writer: Optional[FFmpegFrameWriter] = None
        if cfg.background_mode != BackgroundMode.PNG_SEQUENCE:
            writer = FFmpegFrameWriter(
                ffmpeg_path=ffmpeg_path,
                output_path=str(final_output),
                width=out_w,
                height=out_h,
                fps=target_fps,
                mode=cfg.background_mode,
                bitrate_mbps=cfg.video_bitrate_mbps,
                audio_source_path=input_path,
                preserve_audio=cfg.preserve_audio,
                source_has_audio=src_info.has_audio,
            )

        # Always reset RVM recurrent temporal memory before each video!
        rec = [None, None, None, None]
        frames_processed = 0
        stopped_early = False
        start_time = time.perf_counter()
        last_preview_time = 0.0
        ema_fps = 0.0

        LOGGER.info(
            "Starting RVM job: input=%s (%dx%d @ %.2ffps) -> proc=%dx%d, out=%dx%d, ratio=%.4f, mode=%s, device=%s",
            input_path,
            src_info.width,
            src_info.height,
            src_info.fps,
            proc_w,
            proc_h,
            out_w,
            out_h,
            downsample_ratio,
            cfg.background_mode,
            device_label,
        )

        try:
            with torch.inference_mode():
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        stopped_early = True
                        break

                    raw_frame = reader.read_frame()
                    if raw_frame is None:
                        break

                    frame_start = time.perf_counter()
                    frame_rgb = np.frombuffer(raw_frame, dtype=np.uint8).reshape((proc_h, proc_w, 3))
                    src_tensor = _rgb_uint8_to_tensor(frame_rgb, device, dtype)

                    # Recurrent frame-by-frame RVM forward pass.
                    fgr, pha, *rec = model(src_tensor, *rec, downsample_ratio)

                    if (out_w, out_h) != (proc_w, proc_h):
                        fgr_out = F.interpolate(fgr, size=(out_h, out_w), mode="bilinear", align_corners=False)
                        pha_out = F.interpolate(pha, size=(out_h, out_w), mode="bilinear", align_corners=False)
                    else:
                        fgr_out = fgr
                        pha_out = pha

                    is_transparent = cfg.background_mode in BackgroundMode.TRANSPARENT_MODES

                    if is_transparent:
                        # Clean color values on fully transparent pixels to avoid edge halos.
                        fgr_clean = fgr_out * pha_out.gt(0)
                        rgba_tensor = torch.cat([fgr_clean, pha_out], dim=1)
                        rgba_u8 = (
                            rgba_tensor[0]
                            .clamp_(0.0, 1.0)
                            .mul_(255.0)
                            .byte()
                            .permute(1, 2, 0)
                            .contiguous()
                            .cpu()
                            .numpy()
                        )
                        if cfg.background_mode == BackgroundMode.PNG_SEQUENCE:
                            png_path = final_output / f"{frames_processed:06d}.png"
                            bgra_u8 = cv2.cvtColor(rgba_u8, cv2.COLOR_RGBA2BGRA)
                            ok = cv2.imwrite(str(png_path), bgra_u8, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                            if not ok:
                                raise RuntimeError(f"Failed to write PNG frame: {png_path}")
                        else:
                            assert writer is not None
                            writer.write_frame(rgba_u8.tobytes())

                        preview_src = rgba_u8
                    else:
                        if cfg.background_mode in (BackgroundMode.SOLID_COLOR, BackgroundMode.CUSTOM_IMAGE):
                            bg_tensor = bg_tensor_static
                        elif cfg.background_mode == BackgroundMode.CUSTOM_VIDEO:
                            assert bg_video_cap is not None
                            ret, bg_bgr = bg_video_cap.read()
                            if not ret:
                                bg_video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                ret, bg_bgr = bg_video_cap.read()
                            if not ret or bg_bgr is None:
                                bg_rgb = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                            else:
                                bg_rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)
                                bg_rgb = _resize_cover_or_contain(bg_rgb, out_w, out_h, cfg.bg_fit_mode)
                            bg_tensor = _rgb_uint8_to_tensor(bg_rgb, device, dtype)
                        else:
                            blurred_rgb = _prepare_blur_background(frame_rgb, out_w, out_h, cfg.blur_strength)
                            bg_tensor = _rgb_uint8_to_tensor(blurred_rgb, device, dtype)

                        assert bg_tensor is not None
                        com = fgr_out * pha_out + bg_tensor * (1.0 - pha_out)
                        rgb_u8 = (
                            com[0]
                            .clamp_(0.0, 1.0)
                            .mul_(255.0)
                            .byte()
                            .permute(1, 2, 0)
                            .contiguous()
                            .cpu()
                            .numpy()
                        )
                        assert writer is not None
                        writer.write_frame(rgb_u8.tobytes())
                        preview_src = rgb_u8

                    frames_processed += 1
                    frame_elapsed = max(1e-5, time.perf_counter() - frame_start)
                    inst_fps = 1.0 / frame_elapsed
                    ema_fps = inst_fps if ema_fps == 0.0 else (0.85 * ema_fps + 0.15 * inst_fps)

                    total_ref = max(est_total_frames, frames_processed)
                    percent = min(99.5 if not stopped_early else 100.0, (frames_processed / float(total_ref)) * 100.0)
                    eta = max(0.0, (total_ref - frames_processed) / max(ema_fps, 0.1))

                    if progress_cb is not None:
                        progress_cb(
                            ProgressUpdate(
                                frame_index=frames_processed,
                                total_frames=total_ref,
                                percent=percent,
                                fps=ema_fps,
                                eta_seconds=eta,
                                device_label=device_label,
                                status_text=f"Processing frame {frames_processed}/{total_ref}",
                            )
                        )

                    now = time.perf_counter()
                    if preview_cb is not None and (now - last_preview_time >= 0.12 or frames_processed == 1):
                        last_preview_time = now
                        if is_transparent:
                            preview_rgb = _render_checkerboard_preview(_downscale_for_preview(preview_src))
                        else:
                            preview_rgb = _downscale_for_preview(preview_src)
                        preview_cb(preview_rgb)

        finally:
            # Critical: reset recurrent memory and free CUDA tensors cleanly between videos.
            rec = [None, None, None, None]
            reader_err = reader.error_text()
            reader.close()
            if bg_video_cap is not None:
                bg_video_cap.release()
            if writer is not None:
                writer.close()
            del bg_tensor_static
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if frames_processed == 0 and not stopped_early:
            raise RuntimeError(
                f"No video frames could be decoded from '{input_path}'. "
                f"{reader_err or 'Check file integrity and codec support.'}"
            )

        elapsed = max(1e-4, time.perf_counter() - start_time)
        avg_fps = frames_processed / elapsed

        alpha_verified = False
        if frames_processed > 0:
            if cfg.background_mode in (BackgroundMode.TRANSPARENT_WEBM, BackgroundMode.TRANSPARENT_MOV):
                verify_transparent_output(ffprobe_path, str(final_output), cfg.background_mode)
                alpha_verified = True
            elif cfg.background_mode == BackgroundMode.PNG_SEQUENCE:
                first_png = final_output / "000000.png"
                sample = cv2.imread(str(first_png), cv2.IMREAD_UNCHANGED)
                if sample is None or sample.ndim != 3 or sample.shape[2] != 4:
                    raise RuntimeError("PNG sequence verification failed: exported PNGs do not contain 4 RGBA channels.")
                alpha_verified = True

        if progress_cb is not None and not stopped_early:
            progress_cb(
                ProgressUpdate(
                    frame_index=frames_processed,
                    total_frames=frames_processed,
                    percent=100.0,
                    fps=avg_fps,
                    eta_seconds=0.0,
                    device_label=device_label,
                    status_text="Completed",
                )
            )

        audio_preserved = bool(
            cfg.preserve_audio
            and src_info.has_audio
            and cfg.background_mode != BackgroundMode.PNG_SEQUENCE
            and frames_processed > 0
        )

        LOGGER.info(
            "Finished RVM job: output=%s frames=%d elapsed=%.2fs avg_fps=%.2f alpha_verified=%s audio_preserved=%s",
            final_output,
            frames_processed,
            elapsed,
            avg_fps,
            alpha_verified,
            audio_preserved,
        )

        return JobResult(
            input_path=input_path,
            output_path=str(final_output),
            frames_processed=frames_processed,
            total_frames=est_total_frames,
            elapsed_seconds=elapsed,
            average_fps=avg_fps,
            stopped_early=stopped_early,
            device_used=device_label,
            precision_used="FP16" if dtype == torch.float16 else "FP32",
            output_resolution=(out_w, out_h),
            alpha_verified=alpha_verified,
            audio_preserved=audio_preserved,
        )
