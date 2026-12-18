<div align="center">

# VideoBGRemover

**Remove video backgrounds for free — directly inside your browser.**  
Zero video uploads. Zero watermarks. Created by **Silen**.

![100% Client-Side](https://img.shields.io/badge/Processing-100%25_In_Browser-2563eb?style=flat-square)
![No Uploads](https://img.shields.io/badge/Privacy-Zero_Video_Uploads-16a34a?style=flat-square)
![Cloudflare Pages Ready](https://img.shields.io/badge/Deploy-Cloudflare_Pages-f38020?style=flat-square)
![Made by Silen](https://img.shields.io/badge/Created_by-Silen-111827?style=flat-square)

[Website](https://videobgremover-silen.pages.dev) · [Open Editor](https://videobgremover-silen.pages.dev/app/) · [Tutorials](https://videobgremover-silen.pages.dev/blog/) · [Follow on X](https://x.com/VivekKu20424382) · [Support on Ko-fi](https://ko-fi.com/mister_viki)

</div>

---

## Visual Preview (Real Output)

> Real `768×432` frame extracted from `sample_human.mp4` and processed inside VideoBGRemover with zero manual retouching:

| Before (Original Video Frame) | After (Extracted Transparent Subject) |
| :---: | :---: |
| ![Original unedited video frame](web/assets/demo-before.jpg) | ![Transparent RGBA foreground cutout](web/assets/demo-after.png) |

---

## How It Works (100% On Your Device)

Your video **never leaves your computer or phone**. All frame decoding, AI segmentation, background compositing, and video export happen locally inside your browser:

```mermaid
flowchart LR
    A["1. Drop Video\nMP4, WebM, or MOV"] --> B["2. Local AI Matting\nWebGL / WebGPU / WASM"]
    B --> C["3. Live Preview\nSplit Before & After + Backdrop"]
    C --> D["4. Single-File Download\nMP4, Transparent WebM, or PNG ZIP"]
```

1. **First-time AI setup:** On your first visit to `/app/`, the browser caches the `~4.16 MB` INT8 matting model inside local **IndexedDB** storage so subsequent sessions launch fast and work offline.
2. **Smooth video edges:** Video frames are processed sequentially with temporal state memory (`r1`–`r4`), keeping edges and hair steady from frame to frame.
3. **One clean download:** Processed frames encode straight inside your browser into one finished video file (or one `.zip` archive for PNG frames).

---

## Backgrounds & Export Formats

### Background Modes
| Mode | What It Does |
| :--- | :--- |
| **Transparent** | Removes the background completely (alpha channel ready for overlays) |
| **Solid Color** | Replaces the background with any color picker shade (including green screen) |
| **Custom Image** | Places your subject in front of a photo, slide, or graphic |
| **Custom Video** | Loops a background video behind your subject automatically |
| **Soft Blur** | Blurs the real background around your subject (depth-of-field look) |
| **Original** | Restores the original frame for side-by-side comparison |

### Export Formats
| Format | Audio | Best For |
| :--- | :--- | :--- |
| **MP4 (`H.264`)** | Keeps original audio (`AAC`) | YouTube, TikTok, Reels, presentations, sharing anywhere |
| **Transparent WebM (`VP9 Alpha`)** | Keeps original audio (`Opus`) | OBS Studio, Twitch/YouTube streams, web page overlays |
| **PNG Sequence (`.zip`)** | Images only (lossless `RGBA`) | After Effects, DaVinci Resolve, Final Cut Pro, Blender |

---

## Deploy to Cloudflare Pages (Free, No Build Step)

The entire website and browser editor live inside [`web/`](web/) as static HTML, CSS, and JavaScript:

1. Open **Cloudflare Dashboard** → **Workers & Pages** → **Create** → **Pages** → **Connect to Git**.
2. Choose this repository and enter:

| Setting | Value |
| :--- | :--- |
| **Production branch** | `main` |
| **Framework preset** | `None` |
| **Build command** | *(leave empty)* |
| **Build output directory** | `web` |

3. Click **Save and Deploy**. *(Or run `npx wrangler pages deploy web --project-name videobgremover-silen` from CLI.)*

> **Runtime Note:** Pretrained INT8 model weights (`~4.16 MB`) are fetched directly into the visitor's browser cache (`web/js/config.js`) on first run rather than stored inside `web/`. See [web/DEPLOYMENT.md](web/DEPLOYMENT.md) for custom domains and caching headers.

---

## Run Locally

Start any static HTTP server inside `web/`:

```sh
cd web
python -m http.server 8080
```

Then open `http://localhost:8080` in Chrome or Edge.

---

## Folder Map

```text
├── web/                  # Static website & browser editor (Cloudflare Pages root)
│   ├── index.html        # Product landing page (/)
│   ├── app/              # Local AI video editor (/app/)
│   ├── blog/             # 6 step-by-step tutorials (/blog/)
│   ├── assets/           # Real before & after sample frames
│   ├── css/ & js/        # Stylesheets, AI engine, compositor, WebCodecs exporter
│   └── sw.js & _headers  # Offline service worker & Cloudflare cache/security rules
├── app/                  # Optional Windows PySide6 + CUDA desktop runner
├── docs/                 # Desktop setup & hardware guide
└── tests/                # Automated desktop verification suite
```

<details>
<summary><strong>Optional: Windows Desktop Version (PyTorch / NVIDIA CUDA)</strong></summary>

For local GPU batch exports (`WebM VP9 Alpha`, `MOV ProRes 4444`, `MP4`, `PNG`):

1. Place the desktop matting model backend under `./RobustVideoMatting` and weights in `./models/`.
2. Install dependencies from `requirements.lock.txt` inside `venv/` and run `run.bat`.

Full instructions: [docs/SETUP_AND_USAGE.md](docs/SETUP_AND_USAGE.md).

</details>

---

## Author

Created and maintained by **Silen**.  
[Follow on X (@VivekKu20424382)](https://x.com/VivekKu20424382) · [Support on Ko-fi](https://ko-fi.com/mister_viki)
