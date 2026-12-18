"""Application paths, configuration dataclasses, and resolution utilities."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RVM_REPO_DIR = PROJECT_ROOT / "RobustVideoMatting"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "rvm_mobilenetv3.pth"
INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_DIR = PROJECT_ROOT / "output"
LOGS_DIR = PROJECT_ROOT / "logs"
FFMPEG_DIR = PROJECT_ROOT / "ffmpeg"
DOCS_DIR = PROJECT_ROOT / "docs"
FFMPEG_CONFIG_PATH = FFMPEG_DIR / "ffmpeg_config.json"
SETTINGS_PATH = PROJECT_ROOT / "app_settings.json"


class BackgroundMode:
    """Supported background removal and replacement modes."""

    TRANSPARENT_WEBM = "transparent_webm"
    TRANSPARENT_MOV = "transparent_mov"
    PNG_SEQUENCE = "png_sequence"
    SOLID_COLOR = "solid_color"
    CUSTOM_IMAGE = "custom_image"
    CUSTOM_VIDEO = "custom_video"
    BLUR = "blur"

    ALL_MODES = (
        TRANSPARENT_WEBM,
        TRANSPARENT_MOV,
        PNG_SEQUENCE,
        SOLID_COLOR,
        CUSTOM_IMAGE,
        CUSTOM_VIDEO,
        BLUR,
    )

    TRANSPARENT_MODES = (
        TRANSPARENT_WEBM,
        TRANSPARENT_MOV,
        PNG_SEQUENCE,
    )

    LABELS: Dict[str, str] = {
        TRANSPARENT_WEBM: "Transparent Video (WebM VP9 Alpha)",
        TRANSPARENT_MOV: "Transparent Video (MOV ProRes 4444)",
        PNG_SEQUENCE: "Transparent PNG Sequence (RGBA)",
        SOLID_COLOR: "Solid Color Background (MP4)",
        CUSTOM_IMAGE: "Custom Image Background (MP4)",
        CUSTOM_VIDEO: "Custom Video Background (MP4)",
        BLUR: "Background Blur (MP4)",
    }


RESOLUTION_PRESETS: Dict[str, Optional[int]] = {
    "original": None,
    "match_processing": None,
    "1080p": 1920,
    "720p": 1280,
    "540p": 960,
    "480p": 854,
    "custom": None,
}

PRESET_LABELS: Dict[str, str] = {
    "original": "Original",
    "match_processing": "Match Processing",
    "1080p": "1080p (FHD)",
    "720p": "720p (HD)",
    "540p": "540p (qHD)",
    "480p": "480p (SD)",
    "custom": "Custom",
}


@dataclass
class ProcessingConfig:
    """User-configurable settings for RVM background removal and export."""

    model_variant: str = "mobilenetv3"
    model_path: str = str(DEFAULT_MODEL_PATH)
    background_mode: str = BackgroundMode.TRANSPARENT_WEBM
    solid_color: Tuple[int, int, int] = (0, 177, 64)
    bg_image_path: str = ""
    bg_video_path: str = ""
    bg_fit_mode: str = "cover"
    blur_strength: int = 35
    processing_res_preset: str = "720p"
    processing_width: int = 1280
    processing_height: int = 720
    output_res_preset: str = "match_processing"
    output_width: int = 1280
    output_height: int = 720
    maintain_aspect_ratio: bool = True
    downsample_mode: str = "auto"
    downsample_ratio: float = 0.375
    fps_mode: str = "original"
    target_fps: float = 30.0
    use_gpu: bool = True
    use_fp16: bool = True
    preserve_audio: bool = True
    output_dir: str = str(OUTPUT_DIR)
    video_bitrate_mbps: float = 8.0


def ensure_project_dirs() -> None:
    """Ensure standard project folders exist."""
    for folder in (MODELS_DIR, INPUT_DIR, OUTPUT_DIR, LOGS_DIR, FFMPEG_DIR, DOCS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def make_even(value: int) -> int:
    """Round an integer dimension to the nearest positive even integer (>= 2)."""
    rounded = max(2, int(round(value)))
    if rounded % 2 != 0:
        rounded -= 1 if rounded > 2 else -1
    return max(2, rounded)


def resolve_dimensions(
    src_w: int,
    src_h: int,
    preset: str,
    custom_w: int,
    custom_h: int,
    maintain_aspect: bool,
    processing_dims: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int]:
    """Compute target (width, height) clamped to valid even pixel dimensions."""
    if preset == "match_processing" and processing_dims is not None:
        return make_even(processing_dims[0]), make_even(processing_dims[1])

    if preset == "original":
        return make_even(src_w), make_even(src_h)

    if preset in ("1080p", "720p", "540p", "480p"):
        max_long = RESOLUTION_PRESETS[preset] or max(src_w, src_h)
        long_side = max(src_w, src_h)
        if long_side <= max_long:
            return make_even(src_w), make_even(src_h)
        scale = max_long / float(long_side)
        return make_even(src_w * scale), make_even(src_h * scale)

    # Custom resolution
    target_w = max(16, int(custom_w))
    target_h = max(16, int(custom_h))
    if not maintain_aspect:
        return make_even(target_w), make_even(target_h)

    scale = min(target_w / float(src_w), target_h / float(src_h))
    return make_even(src_w * scale), make_even(src_h * scale)


def resolve_ffmpeg_binaries() -> Tuple[str, str]:
    """Resolve local FFmpeg and FFprobe executable paths without touching system config."""
    ffmpeg_candidates = []
    ffprobe_candidates = []

    if FFMPEG_CONFIG_PATH.is_file():
        try:
            with FFMPEG_CONFIG_PATH.open("r", encoding="utf-8") as fh:
                cfg = json.load(fh)
            if cfg.get("ffmpeg_path"):
                ffmpeg_candidates.append(Path(cfg["ffmpeg_path"]))
            if cfg.get("ffprobe_path"):
                ffprobe_candidates.append(Path(cfg["ffprobe_path"]))
        except Exception:
            pass

    ffmpeg_candidates.extend(
        [
            FFMPEG_DIR / "ffmpeg.exe",
            FFMPEG_DIR / "bin" / "ffmpeg.exe",
            Path(r"E:\ffmpeg\bin\ffmpeg.exe"),
        ]
    )
    ffprobe_candidates.extend(
        [
            FFMPEG_DIR / "ffprobe.exe",
            FFMPEG_DIR / "bin" / "ffprobe.exe",
            Path(r"E:\ffmpeg\bin\ffprobe.exe"),
        ]
    )

    ffmpeg_bin = next((str(p) for p in ffmpeg_candidates if p.is_file()), None)
    if not ffmpeg_bin:
        ffmpeg_bin = shutil.which("ffmpeg") or ""

    ffprobe_bin = next((str(p) for p in ffprobe_candidates if p.is_file()), None)
    if not ffprobe_bin:
        ffprobe_bin = shutil.which("ffprobe") or ""

    if not ffmpeg_bin or not os.path.isfile(ffmpeg_bin):
        raise FileNotFoundError(
            "FFmpeg executable not found. Configure E:\\AI-Background-Remover\\ffmpeg\\ffmpeg_config.json."
        )
    if not ffprobe_bin or not os.path.isfile(ffprobe_bin):
        raise FileNotFoundError(
            "FFprobe executable not found. Configure E:\\AI-Background-Remover\\ffmpeg\\ffmpeg_config.json."
        )
    return ffmpeg_bin, ffprobe_bin


def load_settings() -> ProcessingConfig:
    """Load persisted GUI/processing settings or return defaults."""
    cfg = ProcessingConfig()
    if SETTINGS_PATH.is_file():
        try:
            with SETTINGS_PATH.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            for key, value in data.items():
                if hasattr(cfg, key):
                    if key == "solid_color" and isinstance(value, list) and len(value) == 3:
                        setattr(cfg, key, (int(value[0]), int(value[1]), int(value[2])))
                    else:
                        setattr(cfg, key, value)
        except Exception:
            pass
    if not cfg.model_path or not os.path.isfile(cfg.model_path):
        cfg.model_path = str(DEFAULT_MODEL_PATH)
    if not cfg.output_dir:
        cfg.output_dir = str(OUTPUT_DIR)
    return cfg


def save_settings(cfg: ProcessingConfig) -> None:
    """Persist settings locally in JSON."""
    payload = asdict(cfg)
    payload["solid_color"] = list(cfg.solid_color)
    with SETTINGS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
