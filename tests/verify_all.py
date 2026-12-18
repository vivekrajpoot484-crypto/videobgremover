"""Comprehensive verification suite for RVM Studio (RTX 3050 GPU, RVM MobileNetV3, exports, offline)."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

# Enforce offline flags before importing torch/app
os.environ["TORCH_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import av
import cv2
import numpy as np
import torch

from app.config import BackgroundMode, ProcessingConfig, resolve_ffmpeg_binaries
from app.ffmpeg_utils import probe_video, verify_transparent_output
from app.rvm_engine import RVMEngine, get_device_status


def run_cmd(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{res.stderr}")


def decode_rgba_frame(ffmpeg_path: str, video_path: str, is_vp9: bool = False) -> np.ndarray:
    info = probe_video(resolve_ffmpeg_binaries()[1], video_path)
    cmd = [ffmpeg_path, "-v", "error"]
    if is_vp9:
        cmd.extend(["-c:v", "libvpx-vp9"])
    cmd.extend(["-i", video_path, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"])
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"RGBA decode failed for {video_path}: {res.stderr.decode()}")
    expected = info.width * info.height * 4
    if len(res.stdout) != expected:
        raise RuntimeError(f"Decoded byte mismatch: got {len(res.stdout)}, expected {expected}")
    return np.frombuffer(res.stdout, dtype=np.uint8).reshape((info.height, info.width, 4))


def main() -> int:
    ffmpeg_path, ffprobe_path = resolve_ffmpeg_binaries()
    sample_src = PROJECT_ROOT / "input" / "sample_human.mp4"
    if not sample_src.is_file():
        raise FileNotFoundError(f"Missing sample video: {sample_src}")

    test_dir = Path(r"E:\Temp\rvm_tests")
    if test_dir.exists():
        shutil.rmtree(test_dir, ignore_errors=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    # Prepare short clip (5s = 60 frames @ 12fps with original AAC audio)
    clip_5s = test_dir / "sample_clip_5s.mp4"
    run_cmd([ffmpeg_path, "-y", "-v", "error", "-i", str(sample_src), "-t", "5", "-c", "copy", str(clip_5s)])

    # Prepare synthetic custom background image and 2s looping background video
    bg_img = test_dir / "custom_bg.png"
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[:, :] = (220, 90, 30)  # BGR orange-blue gradient base
    cv2.circle(img, (640, 360), 180, (40, 200, 240), -1)
    cv2.imwrite(str(bg_img), img)

    bg_vid = test_dir / "custom_bg_2s.mp4"
    run_cmd(
        [
            ffmpeg_path,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=12:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(bg_vid),
        ]
    )

    # Prepare longer 1080p clip (600 frames = 25s at 24fps) to stress-test 4GB VRAM stability
    long_1080p = test_dir / "sample_1080p_600f.mp4"
    run_cmd(
        [
            ffmpeg_path,
            "-y",
            "-v",
            "error",
            "-stream_loop",
            "4",
            "-i",
            str(clip_5s),
            "-vf",
            "fps=24,scale=1920:1080:flags=lanczos",
            "-frames:v",
            "600",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-c:a",
            "aac",
            str(long_1080p),
        ]
    )

    # 1. Verify RTX 3050 GPU detection
    status = get_device_status()
    print(f"[TEST 1] GPU Status: {status}")
    assert status.cuda_available, "CUDA GPU not detected!"
    assert "3050" in status.device_name, f"Unexpected GPU: {status.device_name}"

    # Block network sockets from here onward to prove 100% offline processing!
    real_socket = socket.socket

    def offline_socket(*args, **kwargs):
        raise RuntimeError("Offline enforcement: network socket access blocked during test!")

    socket.socket = offline_socket  # type: ignore[assignment]
    try:
        engine = RVMEngine()
        # 2. Verify MobileNetV3 loads offline
        model, device, dtype, label = engine.ensure_model_loaded(
            str(PROJECT_ROOT / "models" / "rvm_mobilenetv3.pth"),
            use_gpu=True,
            use_fp16=True,
        )
        print(f"[TEST 2] Loaded MobileNetV3 offline: device={device}, dtype={dtype}, label={label}")

        # 3 & 4 & 5 & 6. Transparent WebM VP9 Alpha + Audio Preservation + Matte check
        cfg_webm = ProcessingConfig(
            background_mode=BackgroundMode.TRANSPARENT_WEBM,
            processing_res_preset="original",
            output_res_preset="match_processing",
            use_gpu=True,
            use_fp16=True,
            preserve_audio=True,
            output_dir=str(test_dir / "out_webm"),
        )
        res_webm = engine.process_video(str(clip_5s), cfg_webm)
        print(f"[TEST 3] WebM Alpha result: {res_webm}")
        assert res_webm.alpha_verified, "WebM alpha verification flag false"
        assert res_webm.audio_preserved, "WebM audio preservation failed"
        webm_info = probe_video(ffprobe_path, res_webm.output_path)
        assert webm_info.has_alpha and webm_info.has_audio, f"Unexpected WebM metadata: {webm_info}"
        rgba_webm = decode_rgba_frame(ffmpeg_path, res_webm.output_path, is_vp9=True)
        alpha_webm = rgba_webm[:, :, 3]
        print(
            f"[TEST 4] WebM Decoded Alpha stats: min={alpha_webm.min()}, max={alpha_webm.max()}, "
            f"fg_ratio={(alpha_webm > 200).mean():.3f}, bg_ratio={(alpha_webm < 30).mean():.3f}"
        )
        assert alpha_webm.min() < 30 and alpha_webm.max() > 220, "WebM alpha matte looks degenerate!"

        # Check PyAV (used by video tools/Python editors) can also open WebM and ProRes alpha
        with av.open(res_webm.output_path) as container:
            assert len(container.streams.video) == 1
            assert len(container.streams.audio) == 1

        # Transparent MOV ProRes 4444 Alpha
        cfg_mov = ProcessingConfig(
            background_mode=BackgroundMode.TRANSPARENT_MOV,
            processing_res_preset="original",
            output_res_preset="match_processing",
            use_gpu=True,
            use_fp16=True,
            preserve_audio=True,
            output_dir=str(test_dir / "out_mov"),
        )
        res_mov = engine.process_video(str(clip_5s), cfg_mov)
        print(f"[TEST 5] ProRes 4444 MOV result: {res_mov}")
        assert res_mov.alpha_verified and res_mov.audio_preserved
        rgba_mov = decode_rgba_frame(ffmpeg_path, res_mov.output_path, is_vp9=False)
        assert rgba_mov[:, :, 3].min() < 30 and rgba_mov[:, :, 3].max() > 220

        # Transparent PNG Sequence
        cfg_png = ProcessingConfig(
            background_mode=BackgroundMode.PNG_SEQUENCE,
            processing_res_preset="original",
            output_res_preset="match_processing",
            use_gpu=True,
            use_fp16=True,
            output_dir=str(test_dir / "out_png"),
        )
        res_png = engine.process_video(str(clip_5s), cfg_png)
        png_files = sorted(Path(res_png.output_path).glob("*.png"))
        print(f"[TEST 5b] PNG Sequence count: {len(png_files)}")
        assert len(png_files) == res_png.frames_processed == 60
        sample_png = cv2.imread(str(png_files[10]), cv2.IMREAD_UNCHANGED)
        assert sample_png.shape[2] == 4
        assert sample_png[:, :, 3].min() < 30 and sample_png[:, :, 3].max() > 220

        # Negative test: verify_transparent_output refuses opaque video
        opaque_caught = False
        try:
            verify_transparent_output(ffprobe_path, str(clip_5s), BackgroundMode.TRANSPARENT_WEBM)
        except RuntimeError:
            opaque_caught = True
        assert opaque_caught, "verify_transparent_output failed to reject an opaque video!"
        print("[TEST 5c] Negative check passed: opaque output rejected when transparency requested.")

        # 7. Test all 4 background replacement modes + audio preservation
        for mode, extra in (
            (BackgroundMode.SOLID_COLOR, {"solid_color": (0, 177, 64)}),
            (BackgroundMode.CUSTOM_IMAGE, {"bg_image_path": str(bg_img)}),
            (BackgroundMode.CUSTOM_VIDEO, {"bg_video_path": str(bg_vid)}),
            (BackgroundMode.BLUR, {"blur_strength": 45}),
        ):
            cfg_bg = ProcessingConfig(
                background_mode=mode,
                processing_res_preset="original",
                output_res_preset="720p",
                use_gpu=True,
                use_fp16=True,
                preserve_audio=True,
                output_dir=str(test_dir / f"out_{mode}"),
                **extra,
            )
            res_bg = engine.process_video(str(clip_5s), cfg_bg)
            info_bg = probe_video(ffprobe_path, res_bg.output_path)
            assert info_bg.has_audio, f"Audio missing for mode {mode}"
            assert res_bg.frames_processed == 60
            print(f"[TEST 7] Mode {mode} OK: {info_bg.width}x{info_bg.height}, audio={info_bg.audio_codec}, fps={res_bg.average_fps:.1f}")

        # Test custom FPS, aspect ratio, CPU mode, and recurrent state reset
        cfg_cpu = ProcessingConfig(
            background_mode=BackgroundMode.SOLID_COLOR,
            processing_res_preset="480p",
            output_res_preset="match_processing",
            fps_mode="custom",
            target_fps=24.0,
            use_gpu=False,
            use_fp16=True,  # Must safely fall back to FP32 on CPU
            output_dir=str(test_dir / "out_cpu"),
        )
        res_cpu = engine.process_video(str(clip_5s), cfg_cpu)
        info_cpu = probe_video(ffprobe_path, res_cpu.output_path)
        assert abs(info_cpu.fps - 24.0) < 0.5, f"Expected 24fps, got {info_cpu.fps}"
        print(f"[TEST 7b] CPU fallback + custom FPS OK: {res_cpu.precision_used}, fps={info_cpu.fps:.2f}, avg_fps={res_cpu.average_fps:.1f}")

        # Verify aspect ratio preservation on custom output size (1000x1000 -> 1000x562 for 16:9)
        cfg_aspect = ProcessingConfig(
            background_mode=BackgroundMode.SOLID_COLOR,
            processing_res_preset="original",
            output_res_preset="custom",
            output_width=1000,
            output_height=1000,
            maintain_aspect_ratio=True,
            use_gpu=True,
            use_fp16=True,
            output_dir=str(test_dir / "out_aspect"),
        )
        res_aspect = engine.process_video(str(clip_5s), cfg_aspect)
        assert res_aspect.output_resolution == (1000, 562), f"Unexpected aspect output: {res_aspect.output_resolution}"
        print(f"[TEST 7c] Aspect ratio preservation OK: {res_aspect.output_resolution}")

        # Verify recurrent state resets cleanly between consecutive different videos
        cfg_reset = ProcessingConfig(
            background_mode=BackgroundMode.PNG_SEQUENCE,
            processing_res_preset="original",
            output_res_preset="match_processing",
            use_gpu=True,
            use_fp16=True,
            output_dir=str(test_dir / "out_reset_standalone"),
        )
        res_standalone = engine.process_video(str(bg_vid), cfg_reset)
        standalone_f0 = cv2.imread(str(Path(res_standalone.output_path) / "000000.png"), cv2.IMREAD_UNCHANGED)[:, :, 3]

        _ = engine.process_video(str(clip_5s), cfg_webm)
        cfg_reset2 = ProcessingConfig(
            background_mode=BackgroundMode.PNG_SEQUENCE,
            processing_res_preset="original",
            output_res_preset="match_processing",
            use_gpu=True,
            use_fp16=True,
            output_dir=str(test_dir / "out_reset_after"),
        )
        res_after = engine.process_video(str(bg_vid), cfg_reset2)
        after_f0 = cv2.imread(str(Path(res_after.output_path) / "000000.png"), cv2.IMREAD_UNCHANGED)[:, :, 3]
        assert np.array_equal(standalone_f0, after_f0), "Recurrent state leaked across consecutive videos!"
        print("[TEST 7d] Recurrent state reset between videos verified (bit-exact match).")

        # 8. Long 1080p video VRAM stability check (600 frames @ 1920x1080)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cfg_long = ProcessingConfig(
            background_mode=BackgroundMode.SOLID_COLOR,
            processing_res_preset="original",
            output_res_preset="match_processing",
            downsample_mode="auto",
            use_gpu=True,
            use_fp16=True,
            preserve_audio=True,
            output_dir=str(test_dir / "out_long"),
        )
        res_long = engine.process_video(str(long_1080p), cfg_long)
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        print(
            f"[TEST 8] Long 1080p (600 frames) OK: elapsed={res_long.elapsed_seconds:.1f}s, "
            f"avg_fps={res_long.average_fps:.1f}, peak_vram={peak_vram_mb:.1f} MB / 4096 MB"
        )
        assert res_long.frames_processed == 600
        assert peak_vram_mb < 3500.0, f"VRAM usage too high for 4GB card: {peak_vram_mb:.1f} MB"

    finally:
        socket.socket = real_socket

    print("[TEST 9] Offline socket block verified for entire inference & export suite!")

    # 10. GUI headless launch, batch worker & preview smoke test
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from app.main_window import RVMStudioWindow
    from app.worker import VideoProcessingWorker

    qt_app = QApplication.instance() or QApplication([])
    win = RVMStudioWindow()
    win._initialize_ai_engine()
    assert win.engine is not None
    win.on_files_added([str(clip_5s)])
    assert len(win.queue_widget.all_paths()) == 1
    assert win._current_frame_rgb is not None
    preview_out = win.engine.preview_single_frame(win._current_frame_rgb, win.cfg)
    assert preview_out.shape[2] == 3

    # Verify VideoProcessingWorker runs end-to-end with Qt signals
    worker_cfg = ProcessingConfig(
        background_mode=BackgroundMode.TRANSPARENT_WEBM,
        processing_res_preset="480p",
        output_res_preset="match_processing",
        output_dir=str(test_dir / "out_worker"),
    )
    worker = VideoProcessingWorker(win.engine, [str(clip_5s)], worker_cfg)
    summaries = []
    worker.batch_finished.connect(summaries.append)
    worker.start()
    while worker.isRunning():
        qt_app.processEvents()
        worker.wait(50)
    qt_app.processEvents()
    assert len(summaries) == 1 and len(summaries[0].completed) == 1 and summaries[0].failed_count == 0

    win.close()
    qt_app.processEvents()
    print("[TEST 10] GUI initialization, preview, and QThread worker batch smoke test OK!")

    # Clean up heavy temp test outputs on E:\Temp\rvm_tests
    shutil.rmtree(test_dir, ignore_errors=True)
    print("ALL VERIFICATION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
