"""FFmpeg and FFprobe helpers for metadata probing, raw frame pipes, and alpha verification."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .config import BackgroundMode

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


@dataclass
class VideoInfo:
    """Metadata for an input or output video file."""

    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    has_audio: bool
    audio_codec: Optional[str]
    video_codec: str
    pix_fmt: str
    has_alpha: bool


def _parse_fraction(value: str, fallback: float = 30.0) -> float:
    if not value or value == "0/0":
        return fallback
    if "/" in value:
        num, den = value.split("/", 1)
        try:
            den_f = float(den)
            return float(num) / den_f if den_f > 0 else fallback
        except ValueError:
            return fallback
    try:
        parsed = float(value)
        return parsed if parsed > 0 else fallback
    except ValueError:
        return fallback


def _extract_rotation(stream: Dict) -> int:
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(float(tags["rotate"])) % 360
        except (ValueError, TypeError):
            pass
    for sd in stream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                return int(round(float(sd["rotation"]))) % 360
            except (ValueError, TypeError):
                pass
    return 0


def probe_video(ffprobe_path: str, video_path: str) -> VideoInfo:
    """Inspect video metadata cleanly via ffprobe."""
    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        video_path,
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_SUBPROCESS_FLAGS,
    )
    if res.returncode != 0:
        raise RuntimeError(f"FFprobe failed for '{video_path}': {res.stderr.strip()}")

    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise RuntimeError(f"No video stream found in '{video_path}'.")

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))
    rotation = abs(_extract_rotation(video_stream))
    if rotation in (90, 270):
        width, height = height, width

    fps = _parse_fraction(
        video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "30/1",
        fallback=30.0,
    )

    duration_sec = 0.0
    for candidate in (video_stream.get("duration"), fmt.get("duration")):
        if candidate:
            try:
                duration_sec = float(candidate)
                if duration_sec > 0:
                    break
            except (ValueError, TypeError):
                pass

    frame_count = 0
    nb_frames = video_stream.get("nb_frames")
    if nb_frames and str(nb_frames).isdigit():
        frame_count = int(nb_frames)
    elif duration_sec > 0:
        frame_count = max(1, int(round(duration_sec * fps)))

    pix_fmt = str(video_stream.get("pix_fmt") or "")
    tags = video_stream.get("tags") or {}
    alpha_mode = str(tags.get("alpha_mode") or "")
    has_alpha = (
        alpha_mode == "1"
        or "yuva" in pix_fmt
        or "rgba" in pix_fmt
        or "bgra" in pix_fmt
        or "argb" in pix_fmt
        or "abgr" in pix_fmt
    )

    return VideoInfo(
        path=video_path,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_sec=duration_sec,
        has_audio=audio_stream is not None,
        audio_codec=str(audio_stream.get("codec_name")) if audio_stream else None,
        video_codec=str(video_stream.get("codec_name") or ""),
        pix_fmt=pix_fmt,
        has_alpha=has_alpha,
    )


def check_alpha_encoder_support(ffmpeg_path: str, mode: str) -> Tuple[bool, str]:
    """Verify FFmpeg encoder supports requested transparent pixel format."""
    if mode == BackgroundMode.TRANSPARENT_WEBM:
        encoder, expected_fmt = "libvpx-vp9", "yuva420p"
    elif mode == BackgroundMode.TRANSPARENT_MOV:
        encoder, expected_fmt = "prores_ks", "yuva444p10le"
    else:
        return True, "ok"

    res = subprocess.run(
        [ffmpeg_path, "-hide_banner", "-h", f"encoder={encoder}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_SUBPROCESS_FLAGS,
    )
    if res.returncode != 0:
        return False, f"FFmpeg encoder '{encoder}' is unavailable."
    if expected_fmt not in (res.stdout or ""):
        return False, f"FFmpeg encoder '{encoder}' does not list alpha pixel format '{expected_fmt}'."
    return True, "ok"


def verify_transparent_output(ffprobe_path: str, output_path: str, mode: str) -> VideoInfo:
    """Confirm exported video actually contains an alpha stream; never fail silently."""
    info = probe_video(ffprobe_path, output_path)
    if mode in (BackgroundMode.TRANSPARENT_WEBM, BackgroundMode.TRANSPARENT_MOV):
        if not info.has_alpha:
            raise RuntimeError(
                f"Transparent export verification failed for '{output_path}': "
                f"expected alpha channel stream, got pix_fmt='{info.pix_fmt}'."
            )
    return info


class FFmpegFrameReader:
    """Streams RGB24 frames sequentially from FFmpeg without loading the video into memory."""

    def __init__(
        self,
        ffmpeg_path: str,
        input_path: str,
        target_w: int,
        target_h: int,
        target_fps: Optional[float] = None,
    ) -> None:
        self.width = target_w
        self.height = target_h
        self.frame_bytes = target_w * target_h * 3
        self._stderr_lines: List[str] = []

        filters = []
        if target_fps is not None and target_fps > 0:
            filters.append(f"fps={target_fps:.6f}")
        filters.append(f"scale={target_w}:{target_h}:flags=lanczos")

        cmd = [
            ffmpeg_path,
            "-v",
            "error",
            "-i",
            input_path,
            "-an",
            "-sn",
            "-dn",
            "-vf",
            ",".join(filters),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=self.frame_bytes * 2,
            creationflags=_SUBPROCESS_FLAGS,
        )
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self._stderr_lines.append(line.decode("utf-8", errors="replace").rstrip())

    def read_frame(self) -> Optional[bytes]:
        """Read exactly one raw RGB24 frame, or return None at EOF."""
        assert self.proc.stdout is not None
        chunks = []
        remaining = self.frame_bytes
        while remaining > 0:
            chunk = self.proc.stdout.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        if remaining != 0:
            return None
        return b"".join(chunks)

    def error_text(self) -> str:
        """Return any captured FFmpeg stderr lines."""
        return "\n".join(self._stderr_lines).strip()

    def close(self) -> None:
        """Terminate reader cleanly and validate exit code if completed normally."""
        if self.proc.stdout:
            try:
                self.proc.stdout.close()
            except Exception:
                pass
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._stderr_thread.join(timeout=1)


class FFmpegFrameWriter:
    """Streams raw RGB24 or RGBA frames directly to FFmpeg with optional audio preservation."""

    def __init__(
        self,
        ffmpeg_path: str,
        output_path: str,
        width: int,
        height: int,
        fps: float,
        mode: str,
        bitrate_mbps: float = 8.0,
        audio_source_path: Optional[str] = None,
        preserve_audio: bool = True,
        source_has_audio: bool = False,
    ) -> None:
        self.output_path = output_path
        self.mode = mode
        self._stderr_lines: List[str] = []

        is_alpha_video = mode in (
            BackgroundMode.TRANSPARENT_WEBM,
            BackgroundMode.TRANSPARENT_MOV,
        )
        in_pix_fmt = "rgba" if is_alpha_video else "rgb24"
        frame_size = width * height * (4 if is_alpha_video else 3)

        cmd: List[str] = [
            ffmpeg_path,
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            in_pix_fmt,
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "pipe:0",
        ]

        attach_audio = bool(preserve_audio and source_has_audio and audio_source_path)
        if attach_audio:
            cmd.extend(["-i", audio_source_path])

        cmd.extend(["-map", "0:v:0"])
        if attach_audio:
            cmd.extend(["-map", "1:a:0?"])

        if mode == BackgroundMode.TRANSPARENT_WEBM:
            bitrate_k = max(1000, int(round(bitrate_mbps * 1000)))
            cmd.extend(
                [
                    "-c:v",
                    "libvpx-vp9",
                    "-pix_fmt",
                    "yuva420p",
                    "-auto-alt-ref",
                    "0",
                    "-deadline",
                    "good",
                    "-cpu-used",
                    "4",
                    "-row-mt",
                    "1",
                    "-b:v",
                    f"{bitrate_k}k",
                ]
            )
            if attach_audio:
                cmd.extend(["-c:a", "libopus", "-b:a", "192k"])
        elif mode == BackgroundMode.TRANSPARENT_MOV:
            cmd.extend(
                [
                    "-c:v",
                    "prores_ks",
                    "-profile:v",
                    "4444",
                    "-pix_fmt",
                    "yuva444p10le",
                    "-vendor",
                    "apl0",
                ]
            )
            if attach_audio:
                cmd.extend(["-c:a", "aac", "-b:a", "192k"])
        else:
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                ]
            )
            if attach_audio:
                cmd.extend(["-c:a", "aac", "-b:a", "192k"])

        if attach_audio:
            cmd.append("-shortest")

        cmd.append(output_path)

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=frame_size * 2,
            creationflags=_SUBPROCESS_FLAGS,
        )
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self._stderr_lines.append(line.decode("utf-8", errors="replace").rstrip())

    def write_frame(self, raw_bytes: bytes) -> None:
        """Write one raw frame buffer to FFmpeg stdin."""
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write(raw_bytes)
        except BrokenPipeError as exc:
            err = "\n".join(self._stderr_lines)
            raise RuntimeError(f"FFmpeg encoder pipe closed unexpectedly: {err}") from exc

    def close(self) -> None:
        """Flush and finalize output container cleanly."""
        if self.proc.stdin:
            try:
                self.proc.stdin.flush()
                self.proc.stdin.close()
            except Exception:
                pass
        rc = self.proc.wait()
        self._stderr_thread.join(timeout=2)
        if rc != 0:
            err = "\n".join(self._stderr_lines)
            raise RuntimeError(f"FFmpeg encoding failed (exit {rc}): {err}")
