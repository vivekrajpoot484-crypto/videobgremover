# VideoBGRemover

Browser-based AI video background remover powered by the official **Robust Video Matting (RVM)** MobileNetV3 TensorFlow.js INT8 model.

## Features

- **100% client-side AI inference**: runs locally in the visitor's browser with zero video uploads and no GPU server.
- **Sequential recurrent state engine**: preserves all four RVM ConvGRU states (`r1..r4`) frame-by-frame, resets on new video or resolution change, and streams frames without loading full decoded videos into RAM.
- **Multi-backend support + hardware fallback**: WebGL, WebGPU, WebAssembly (`wasm` with SIMD), and CPU fallback via TensorFlow.js 4.22.0.
- **Background editing**: Transparent (checkerboard preview), Solid Color, Custom Image, Custom Video, Background Blur, and Original Background restoration.
- **Interactive Before / After comparison**: live split-screen divider.
- **Local export**: MP4 (H.264 + AAC via WebCodecs), Transparent WebM (VP9 alpha `yuva420p` + Opus via WebCodecs), and Transparent PNG Sequence (`.zip`), preserving original frame rate, aspect ratio, and audio where supported.
- **Offline ready**: one-time model download (~4.2 MB) cached in IndexedDB + Service Worker app shell caching.

## Project Structure

```text
RobustVideoMatting/     # Official RVM repository (preserved, unmodified)
web/                    # Static website & local web application (Cloudflare Pages ready)
  index.html            # Product homepage (/)
  app/
    index.html          # Browser-based RVM video editor (/app/)
  blog/
    index.html          # Tutorials & guides index (/blog/)
    <article-slug>/     # 6 individual tutorial pages (/blog/<article-slug>/)
  assets/               # Real sample before/after frames from RVM
  robots.txt            # Crawler directives
  sitemap.xml           # XML sitemap (configured for https://videobgremover-silen.pages.dev)
  sw.js                 # Offline app shell service worker
  _headers              # Cloudflare Pages security & cache headers
  css/
    site.css            # Homepage & blog stylesheet
    style.css           # Editor dark sharp-cornered Satoshi stylesheet
  js/
    site-config.js      # Configurable siteUrl, creator & social metadata
    site.js             # Navigation, before/after comparison, blog filter logic
    config.js           # App, model source, and default settings
    model-manager.js    # Official model download + IndexedDB cache + IOHandler
    rvm-engine.js       # RVM TF.js wrapper + hardware detection + fallback
    video-processor.js  # Container FPS probe + sequential seek/inference loop
    compositor.js       # Foreground/alpha compositing & live background modes
    export-manager.js   # WebCodecs MP4, VP9-Alpha WebM, PNG sequence, MediaRecorder fallback
    ui-controller.js    # Dark sharp-cornered Satoshi UI controller
  LICENSE               # GPL-3.0 license
  ATTRIBUTION.md        # RVM attribution & GPL-3.0 notices
  DEPLOYMENT.md         # Cloudflare Pages & custom-domain setup
```

## License

GPL-3.0 — see [LICENSE](LICENSE) and [ATTRIBUTION.md](ATTRIBUTION.md).
