# VideoBGRemover

Free, privacy-first AI video background removal built around ByteDance's official **Robust Video Matting (RVM)** (`MobileNetV3`) architecture — available both as a **zero-upload browser web app** (`web/`, ready for Cloudflare Pages) and a **Windows local desktop GUI** (`app/`).

- **Website & Browser Editor (`web/`):** [https://videobgremover-silen.pages.dev](https://videobgremover-silen.pages.dev) (`/` homepage, `/app/` video editor, `/blog/` tutorials)
- **Author:** Made by **Silen** · [Follow on X](https://x.com/VivekKu20424382) · [Support on Ko-fi](https://ko-fi.com/mister_viki)
- **License:** GNU General Public License v3.0 ([LICENSE](LICENSE), [web/ATTRIBUTION.md](web/ATTRIBUTION.md))

---

## Cloudflare Pages Deployment (`web/`)

`web/` is a pure static HTML, CSS, and ES-module JavaScript site with **no build step** and zero video uploads:

1. Connect this repository in **Cloudflare Dashboard** → **Workers & Pages** → **Create** → **Pages** → **Connect to Git**.
2. Set build configuration:
   - **Production branch:** `main`
   - **Framework preset:** `None`
   - **Build command:** *(leave empty)*
   - **Build output directory:** `web`
3. Deploy — or deploy directly via Wrangler CLI:
   ```sh
   npx wrangler pages deploy web --project-name videobgremover-silen
   ```

See [web/DEPLOYMENT.md](web/DEPLOYMENT.md) for custom domain setup, headers (`_headers`), service worker caching (`sw.js`), and licensing notices.

> **Runtime Model Note:** Pretrained RVM TF.js INT8 model weights (`~4.16 MB`) are not committed inside the Git repository; visitors download the official model files directly into browser IndexedDB on first use in `/app/` (see [web/js/config.js](web/js/config.js)).

---

## Browser Capabilities (`web/`)

- **100% Client-Side Processing:** Videos never leave the user's device; sequential frame matting runs locally via WebGL, WebGPU, or WebAssembly (`@tensorflow/tfjs@4.22.0`).
- **Temporal Memory:** Preserves all 4 RVM ConvGRU recurrent states across frames for smooth edges and clean hair detail.
- **Background Modes:** Transparent RGBA, Solid Color, Custom Image, Looping Custom Video, Background Blur, and Original Restore.
- **Export Formats:**
  - **MP4 (`H.264` + `AAC`)** via WebCodecs + `mp4-muxer`
  - **Transparent WebM (`VP9` Alpha `yuva420p` + `Opus`)** via dual-stream WebCodecs
  - **Transparent PNG Sequence (`.zip`)** via `JSZip`

### Local Web Development

```sh
cd web
python -m http.server 8080
```

Open `http://localhost:8080`.

---

## Desktop Application (`app/`, Windows / CUDA)

Local PySide6 + PyTorch/CUDA desktop runner tuned for NVIDIA RTX GPUs (including 4 GB VRAM).

1. Clone [PeterL1n/RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting.git) into `./RobustVideoMatting` (kept ignored from Git tracking).
2. Place `rvm_mobilenetv3.pth` inside `./models/` and configure Python dependencies (`requirements.lock.txt`).
3. Launch via `run.bat` or `python -m app.main`.

See [docs/SETUP_AND_USAGE.md](docs/SETUP_AND_USAGE.md) for full desktop setup details.

---

## Repository Structure

```text
web/                    # Static website + browser video editor (Cloudflare Pages output root)
  index.html            # Product homepage (/)
  app/index.html        # RVM video editor (/app/)
  blog/                 # Tutorials & workflow guides (/blog/ + 6 articles)
  assets/               # Before/after demo frames from sample output
  css/                  # Homepage (site.css) & editor (style.css) styles
  js/                   # RVM engine, compositor, WebCodecs export manager, SEO config
  _headers              # Cloudflare Pages security & cache headers
  sw.js                 # Offline app-shell service worker
  robots.txt            # Crawler directives
  sitemap.xml           # XML sitemap
app/                    # PySide6 local desktop GUI wrapper
docs/                   # Desktop setup and architecture guide
tests/                  # Automated Python/CUDA desktop verification suite
LICENSE                 # GNU General Public License v3.0
```

---

## Attribution & License

Powered by [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) by Shanchuan Lin, Linjie Yang, Imran Saleemi, and Soumyadip Sengupta (WACV 2022, ByteDance Inc.), licensed under **GPL-3.0**. See [LICENSE](LICENSE) and [web/ATTRIBUTION.md](web/ATTRIBUTION.md).
