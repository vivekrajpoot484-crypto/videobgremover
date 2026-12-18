# Attribution & Licensing — VideoBGRemover

## AI Model

VideoBGRemover uses the official **Robust Video Matting (RVM)** model, specifically the **MobileNetV3 TensorFlow.js INT8** variant, from the official repository:

- Repository: https://github.com/PeterL1n/RobustVideoMatting
- TF.js branch & weights: https://github.com/PeterL1n/RobustVideoMatting/tree/tfjs
- Paper: *Robust High-Resolution Video Matting with Temporal Guidance* (WACV 2022)
- Developed at: ByteDance Inc.
- Authors: Shanchuan Lin, Linjie Yang, Imran Saleemi, Soumyadip Sengupta

VideoBGRemover preserves the original RVM repository unmodified in `RobustVideoMatting/` and preserves the exact TensorFlow.js inference contract (`{src, r1i, r2i, r3i, r4i, downsample_ratio}` -> `{fgr, pha, r1o, r2o, r3o, r4o}`). It does **not** replace RVM with MediaPipe, MODNet, RMBG, or any other model.

## Software License (GPL-3.0)

The Robust Video Matting repository is licensed under the **GNU General Public License v3.0 (GPL-3.0)**. A verbatim copy of the license is preserved in `LICENSE` and `RobustVideoMatting/LICENSE`.

Because VideoBGRemover incorporates RVM integration and is conveyed to visitors, the combined work is licensed under **GPL-3.0**. In accordance with GPL-3.0 Sections 4–6:
- Copyright notices and the verbatim `LICENSE` file are preserved.
- Custom UI and browser runtime integration files carry notices identifying them as VideoBGRemover modifications (updated 2026-12-16).
- Corresponding Source for the distributed application must remain available to recipients alongside public deployment.

## Model Weights Distribution

Model-weight licensing and distribution terms are distinct from source-code distribution. Pretrained RVM TensorFlow.js INT8 weights are **not** bundled in `web/`; they are fetched directly from the official `PeterL1n/RobustVideoMatting` repository at runtime by the visitor's browser and cached locally in IndexedDB.

## Privacy & Processing Architecture

All inference, compositing, and video encoding execute locally on the visitor's computer via TensorFlow.js, Canvas 2D, and WebCodecs / MediaRecorder. Visitor videos are never uploaded to any server.

## Third-Party Runtime Dependencies

- **TensorFlow.js** (`@tensorflow/tfjs`, `tfjs-backend-wasm`, `tfjs-backend-webgpu` @ 4.22.0) — Apache-2.0 License
- **JSZip** (`3.10.1`) — MIT / GPLv3 dual-licensed
- **mp4-muxer** (`5.1.3`) — MIT License
- **Satoshi** font — ITF Free Font License (Fontshare)
