# RVM Studio — Local AI Video Background Remover

A completely offline, local Windows 11 desktop application built around the official [PeterL1n/RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting) (`MattingNetwork`) PyTorch implementation, tuned for the **NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM)**.

## Quick Start

1. Double-click **`E:\AI-Background-Remover\run.bat`**.
2. Drag and drop one or more video files onto the preview window (or click **Select Video**).
3. Choose a **Background & Export** mode on the right sidebar (for example, *Transparent Video (WebM VP9 Alpha)*, *Transparent Video (MOV ProRes 4444)*, *Transparent PNG Sequence (RGBA)*, *Solid Color*, *Custom Image*, *Custom Video*, or *Background Blur*).
4. Optionally click **Preview AI Frame** to inspect a single frame before exporting.
5. Click **Start Processing** and wait for completion, then click **Open Output Folder**.

No terminal, subscription, internet connection, or Python coding is required after installation.

## Folder Structure

```text
E:\AI-Background-Remover\
├── app\                      # Desktop GUI & RVM inference wrapper source code
├── docs\                     # Setup, usage, and architecture documentation
├── ffmpeg\                   # FFmpeg path configuration (ffmpeg_config.json)
├── input\                    # Default input folder (includes sample_human.mp4)
├── logs\                     # Rotating application logs (app.log)
├── models\                   # Local pretrained RVM weights (rvm_mobilenetv3.pth)
├── output\                   # Default destination for exported videos/sequences
├── RobustVideoMatting\       # Cloned official PeterL1n/RobustVideoMatting repository
├── tests\                    # End-to-end automated verification suite (verify_all.py)
├── venv\                     # Isolated Python 3.12 virtual environment
├── requirements.lock.txt     # Exact pinned dependency versions
└── run.bat                   # Double-click GUI launcher
```

## Model Storage & Offline Operation

- **Official Model:** MobileNetV3 (`MattingNetwork(variant="mobilenetv3", refiner="deep_guided_filter")`)
- **Official Weight File:** `E:\AI-Background-Remover\models\rvm_mobilenetv3.pth` (`15,217,721` bytes)
- **Download Source:** `https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3.pth`
- **Offline Enforcement:** `run.bat` and `app/main.py` set `TORCH_HUB_OFFLINE=1` and `HF_HUB_OFFLINE=1`. Model weights are loaded strictly from local disk (`torch.load(..., weights_only=True)`). No network calls are made during startup or processing.

## GPU & Environment Configuration

- **Python:** `3.12.10` inside isolated `E:\AI-Background-Remover\venv` (system Python untouched)
- **PyTorch / CUDA:** `torch==2.5.1+cu124` and `torchvision==0.20.1+cu124`
- **Detected GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU` (`4096 MB` VRAM, Compute Capability `8.6`, FP16 supported)
- **Supporting Packages:** `numpy==1.26.4`, `opencv-python==4.10.0.84`, `pillow==11.0.0`, `PySide6==6.8.1`, `av==13.1.0`, `pims==0.7`, `tqdm==4.67.1`
- **FFmpeg:** Configured via `E:\AI-Background-Remover\ffmpeg\ffmpeg_config.json` pointing to `E:\ffmpeg\bin\ffmpeg.exe` and `E:\ffmpeg\bin\ffprobe.exe` (`ffmpeg 8.1.2`)
- **Temp & Cache Avoidance on `C:`:** `run.bat` directs `TEMP` and `TMP` to `E:\Temp` and `TORCH_HOME` to `E:\AI-Background-Remover\models`.

### 4GB VRAM Optimization

- **Frame-by-frame streaming:** Videos are decoded and encoded one frame at a time through FFmpeg pipes; entire videos are never loaded into RAM or VRAM.
- **Recurrent temporal state management:** RVM's 4 ConvGRU states (`rec = [None, None, None, None]`) are passed sequentially across consecutive frames of the same video and explicitly reset + cleared (`torch.cuda.empty_cache()`) between videos.
- **FP16 half precision:** Enabled by default on the RTX 3050 to reduce VRAM footprint and maximize throughput (measured peak VRAM at `1920×1080` is `167.0 MB` out of `4096 MB`).
- **Auto downsample ratio:** Defaults to `min(512 / max(H, W), 1.0)` (e.g., `0.2667` at `1080p`, `0.4` at `720p`) and can be tuned manually from `0.10` to `1.00`.

## Supported Input & Output Formats

### Input Formats
- Video files: `.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.m4v`, `.wmv`, `.flv`, `.mpg`, `.mpeg`, `.ts`
- Custom Background Image: `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`
- Custom Background Video: `.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.m4v` (loops automatically if shorter than the foreground video)

### Output & Export Modes
| Mode | Container / Output | Video Codec & Pixel Format | Audio | Transparency |
| :--- | :--- | :--- | :--- | :--- |
| **Transparent Video (WebM VP9 Alpha)** | `.webm` | `libvpx-vp9` (`yuva420p`, `alpha_mode=1`) | `libopus` (`192k`) | True Alpha (verified via FFprobe) |
| **Transparent Video (MOV ProRes 4444)** | `.mov` | `prores_ks` (`4444`, `yuva444p10le`) | `aac` (`192k`) | True Alpha (verified via FFprobe) |
| **Transparent PNG Sequence (RGBA)** | Folder of `.png` (`000000.png`...) | 8-bit RGBA PNG | N/A | True 4-channel RGBA |
| **Solid Color Background** | `.mp4` | `libx264` (`yuv420p`, CRF 18) | `aac` (`192k`) | Opaque composite |
| **Custom Image Background** | `.mp4` | `libx264` (`yuv420p`, CRF 18) | `aac` (`192k`) | Opaque composite |
| **Custom Video Background** | `.mp4` | `libx264` (`yuv420p`, CRF 18) | `aac` (`192k`) | Opaque composite |
| **Background Blur** | `.mp4` | `libx264` (`yuv420p`, CRF 18) | `aac` (`192k`) | Opaque composite |

> **Transparency Guarantee:** Before encoding WebM VP9 or ProRes 4444 alpha outputs, the app verifies FFmpeg encoder alpha support. After encoding finishes, `ffprobe` verifies that the output stream actually carries an alpha channel (`alpha_mode=1` or `yuva*`). The app will raise an error rather than silently exporting an opaque video.

## Re-Running the Automated Verification Suite

```powershell
E:\AI-Background-Remover\venv\Scripts\python.exe E:\AI-Background-Remover\tests\verify_all.py
```

## Known Limitations

- **Subject Domain:** Official RVM is trained specifically for human matting; non-human objects (pets, products, vehicles) may have partial or inconsistent edges.
- **Transparent Video Player Support:** Standard Windows Media Player / legacy MP4 players do not support alpha transparency. Open exported `.webm` alpha files in modern Chromium browsers (Chrome/Edge), OBS Studio, or video editors supporting VP9 alpha, or use **MOV ProRes 4444** / **PNG Sequence** for Premiere Pro, After Effects, DaVinci Resolve, and CapCut.
- **Audio & FPS Resampling:** Changing Video FPS resamples frames in time (`fps` filter) while preserving duration so audio remains synchronized. PNG image sequences do not embed audio.
- **CPU Fallback Speed:** Disabling GPU acceleration falls back cleanly to CPU `FP32`, which is significantly slower than RTX 3050 CUDA inference.
