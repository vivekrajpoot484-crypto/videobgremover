// video-processor.js
// Sequential frame-by-frame video processing backed by the RVM engine.
// Frames are decoded one at a time via seeking so the entire video is never
// loaded into memory, while maintaining temporal continuity across all four
// recurrent states.

import { autoDownsampleRatio } from './config.js';

function getTf() {
  if (!window.tf) {
    throw new Error('TensorFlow.js runtime did not load.');
  }
  return window.tf;
}

export const STATE = {
  IDLE: 'idle',
  READY: 'ready',
  PROCESSING: 'processing',
  PAUSED: 'paused',
  CANCELED: 'canceled'
};

// Inspect MP4/MOV or WebM container headers (via small Blob slices) to detect
// true frame rate and whether an audio track exists, without reading mdat into RAM.
export async function probeContainerMeta(file) {
  const result = { fps: null, hasAudio: null };
  if (!file || typeof file.slice !== 'function') return result;

  try {
    const head = new Uint8Array(await file.slice(0, Math.min(file.size, 64)).arrayBuffer());
    if (head.length >= 8 && head[4] === 0x66 && head[5] === 0x74 && head[6] === 0x79 && head[7] === 0x70) {
      // ISO-BMFF / MP4 / MOV: locate 'moov' top-level atom by skipping 'mdat'
      const moovBuf = await findMp4MoovBox(file);
      if (moovBuf) {
        return parseMp4Moov(new DataView(moovBuf));
      }
    } else if (head.length >= 4 && head[0] === 0x1a && head[1] === 0x45 && head[2] === 0xdf && head[3] === 0xa3) {
      // WebM / Matroska EBML: inspect first 512 KB for Tracks / DefaultDuration
      const slice = new Uint8Array(await file.slice(0, Math.min(file.size, 524288)).arrayBuffer());
      return parseWebmMeta(slice);
    }
  } catch (_) {}
  return result;
}

async function findMp4MoovBox(file) {
  let offset = 0;
  let steps = 0;
  while (offset + 8 <= file.size && steps < 64) {
    steps++;
    const hdr = new DataView(await file.slice(offset, offset + 16).arrayBuffer());
    let size = hdr.getUint32(0, false);
    const type = String.fromCharCode(
      hdr.getUint8(4), hdr.getUint8(5), hdr.getUint8(6), hdr.getUint8(7)
    );
    let hdrLen = 8;
    if (size === 1 && offset + 16 <= file.size) {
      size = Number(hdr.getBigUint64(8, false));
      hdrLen = 16;
    } else if (size === 0) {
      size = file.size - offset;
    }
    if (size < hdrLen) break;
    if (type === 'moov') {
      // Cap moov read at 16 MB for safety.
      if (size > 16 * 1024 * 1024) return null;
      return file.slice(offset + hdrLen, offset + size).arrayBuffer();
    }
    offset += size;
  }
  return null;
}

function readFourCC(dv, pos) {
  return String.fromCharCode(dv.getUint8(pos), dv.getUint8(pos + 1), dv.getUint8(pos + 2), dv.getUint8(pos + 3));
}

function iterMp4Boxes(dv, start, end, fn) {
  let pos = start;
  while (pos + 8 <= end) {
    let size = dv.getUint32(pos, false);
    const type = readFourCC(dv, pos + 4);
    let hdr = 8;
    if (size === 1 && pos + 16 <= end) {
      size = Number(dv.getBigUint64(pos + 8, false));
      hdr = 16;
    } else if (size === 0) {
      size = end - pos;
    }
    if (size < hdr || pos + size > end) break;
    fn(type, pos + hdr, pos + size);
    pos += size;
  }
}

function parseMp4Moov(dv) {
  let fps = null;
  let hasAudio = false;

  iterMp4Boxes(dv, 0, dv.byteLength, (type, s, e) => {
    if (type !== 'trak') return;
    let handler = '';
    let timescale = 0;
    let totalSamples = 0;
    let totalDuration = 0;

    const walkTrak = (boxStart, boxEnd) => {
      iterMp4Boxes(dv, boxStart, boxEnd, (t, cs, ce) => {
        if (t === 'mdia' || t === 'minf' || t === 'stbl') {
          walkTrak(cs, ce);
        } else if (t === 'hdlr' && cs + 12 <= ce) {
          handler = readFourCC(dv, cs + 8);
        } else if (t === 'mdhd' && cs + 20 <= ce) {
          const version = dv.getUint8(cs);
          timescale = version === 1 && cs + 24 <= ce
            ? dv.getUint32(cs + 20, false)
            : dv.getUint32(cs + 12, false);
        } else if (t === 'stts' && cs + 8 <= ce) {
          const entries = dv.getUint32(cs + 4, false);
          for (let i = 0; i < entries && cs + 8 + (i + 1) * 8 <= ce; i++) {
            const count = dv.getUint32(cs + 8 + i * 8, false);
            const delta = dv.getUint32(cs + 12 + i * 8, false);
            totalSamples += count;
            totalDuration += count * delta;
          }
        }
      });
    };
    walkTrak(s, e);

    if (handler === 'soun') hasAudio = true;
    if (handler === 'vide' && timescale > 0 && totalDuration > 0 && totalSamples > 0 && !fps) {
      const rawFps = (totalSamples * timescale) / totalDuration;
      if (rawFps > 1 && rawFps <= 240) {
        fps = Math.round(rawFps * 1000) / 1000;
      }
    }
  });

  return { fps, hasAudio };
}

function parseWebmMeta(bytes) {
  // Scan for TrackType=2 (0x83 0x81 0x02) and DefaultDuration (0x23 0xe3 0x83)
  let fps = null;
  let hasAudio = false;
  for (let i = 0; i + 12 < bytes.length; i++) {
    if (bytes[i] === 0x83 && bytes[i + 1] === 0x81 && bytes[i + 2] === 0x02) {
      hasAudio = true;
    }
    if (!fps && bytes[i] === 0x23 && bytes[i + 1] === 0xe3 && bytes[i + 2] === 0x83) {
      const lenByte = bytes[i + 3];
      const size = lenByte & 0x0f;
      if ((lenByte & 0x80) && size >= 1 && size <= 8 && i + 4 + size <= bytes.length) {
        let ns = 0;
        for (let k = 0; k < size; k++) ns = ns * 256 + bytes[i + 4 + k];
        if (ns > 1000000) {
          const rawFps = 1e9 / ns;
          if (rawFps > 1 && rawFps <= 240) fps = Math.round(rawFps * 1000) / 1000;
        }
      }
    }
  }
  return { fps, hasAudio };
}

export class VideoProcessor {
  constructor({ engine, compositor, onFrame, onProgress, onStatus } = {}) {
    this.engine = engine;
    this.compositor = compositor;
    this.onFrame = onFrame || (() => {});
    this.onProgress = onProgress || (() => {});
    this.onStatus = onStatus || (() => {});

    this.video = null;
    this.file = null;
    this.srcCanvas = null;
    this.dstCanvas = null;
    this.srcCtx = null;
    this.dstCtx = null;

    this.state = STATE.IDLE;
    this.canceled = false;
    this.paused = false;
    this._pauseWaiters = [];

    this.frameIndex = 0;
    this.totalFrames = 0;
    this.fps = 30;
    this.duration = 0;
    this.hasAudio = null;

    this.settings = {
      bgType: 'transparent',
      bgColor: '#00ff88',
      bgBlur: 20,
      bgImage: null,
      bgVideo: null,
      outRes: 'original',
      dsRatio: 'auto'
    };
  }

  init() {
    this.srcCanvas = document.createElement('canvas');
    this.dstCanvas = document.createElement('canvas');
    // Keep 2D canvases GPU-backed so drawImage(video) and WebGL/VideoFrame blits avoid CPU readback.
    this.srcCtx = this.srcCanvas.getContext('2d');
    this.dstCtx = this.dstCanvas.getContext('2d');
  }

  setSource(videoElement, { file = null, fps = 30, duration = 0, hasAudio = null } = {}) {
    this.video = videoElement;
    this.file = file;
    this.fps = fps > 0 ? fps : 30;
    this.duration = duration > 0 ? duration : (videoElement.duration || 0);
    this.totalFrames = this.duration > 0 ? Math.max(1, Math.round(this.duration * this.fps)) : 0;
    this.hasAudio = hasAudio;
    this.state = STATE.READY;
    this.frameIndex = 0;
    this.canceled = false;
    this.paused = false;
    this.compositor.lastAlpha = null;
    this.compositor.lastWidth = 0;
    this.compositor.lastHeight = 0;
    this.engine.reset();
    this.onStatus('Video loaded. Ready to process.');
  }

  processingSize({ evenForVideo = false } = {}) {
    if (!this.video || !this.video.videoWidth || !this.video.videoHeight) {
      return { width: 640, height: 480 };
    }
    const { videoWidth: vw, videoHeight: vh } = this.video;
    let maxW = vw;
    let maxH = vh;
    const cap = {
      '1920x1080': { width: 1920, height: 1080 },
      '1280x720': { width: 1280, height: 720 },
      '854x480': { width: 854, height: 480 },
      '640x360': { width: 640, height: 360 }
    }[this.settings.outRes];
    if (cap) {
      maxW = cap.width;
      maxH = cap.height;
    }
    // Preserve aspect ratio without upscaling past source resolution.
    const scale = Math.min(1, maxW / vw, maxH / vh);
    let width = Math.max(2, Math.round(vw * scale));
    let height = Math.max(2, Math.round(vh * scale));
    if (evenForVideo) {
      width = Math.max(2, width & ~1);
      height = Math.max(2, height & ~1);
    }
    return { width, height };
  }

  setSettings(settings) {
    this.settings = { ...this.settings, ...settings };
  }

  setBgImage(img) { this.settings.bgImage = img; }
  setBgVideo(videoEl) { this.settings.bgVideo = videoEl; }

  downsampleRatio() {
    if (this.settings.dsRatio === 'auto') {
      const { width, height } = this.processingSize();
      return autoDownsampleRatio(width, height);
    }
    return Number(this.settings.dsRatio);
  }

  captureSourceFrame(size) {
    const { width, height } = size || this.processingSize();
    if (this.srcCanvas.width !== width || this.srcCanvas.height !== height) {
      this.srcCanvas.width = width;
      this.srcCanvas.height = height;
    }
    this.srcCtx.drawImage(this.video, 0, 0, width, height);
    return this.srcCanvas;
  }

  async seekVideoElement(videoEl, time, signal) {
    if (!videoEl) return;
    const maxT = Number.isFinite(videoEl.duration) && videoEl.duration > 0
      ? Math.max(0, videoEl.duration - 0.001)
      : time;
    const target = Math.max(0, Math.min(time, maxT));
    if (Math.abs(videoEl.currentTime - target) < 0.0005 && videoEl.readyState >= 2) {
      return;
    }
    await new Promise((resolve, reject) => {
      if (signal?.aborted) return reject(new DOMException('Canceled', 'AbortError'));
      let settled = false;
      const timer = setTimeout(() => {
        cleanup();
        resolve();
      }, 2000);
      const cleanup = () => {
        clearTimeout(timer);
        videoEl.removeEventListener('seeked', onSeeked);
        videoEl.removeEventListener('error', onError);
        signal?.removeEventListener('abort', onAbort);
      };
      const onSeeked = () => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve();
      };
      const onError = () => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(new Error('Failed to seek video frame.'));
      };
      const onAbort = () => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(new DOMException('Canceled', 'AbortError'));
      };
      videoEl.addEventListener('seeked', onSeeked, { once: true });
      videoEl.addEventListener('error', onError, { once: true });
      signal?.addEventListener('abort', onAbort, { once: true });
      videoEl.currentTime = target;
    });
  }

  async prepareFrameInputs({ evenForVideo = false, bgTime = null } = {}) {
    const tf = getTf();
    const size = this.processingSize({ evenForVideo });
    const { width, height } = size;

    if (this.engine.shapeChanged(height, width)) {
      this.engine.reset();
    }
    this.engine.recordShape(height, width);

    this.captureSourceFrame(size);
    if (this.dstCanvas.width !== width || this.dstCanvas.height !== height) {
      this.dstCanvas.width = width;
      this.dstCanvas.height = height;
    }

    // Sync custom background video frame deterministically when provided.
    if (this.settings.bgType === 'video' && this.settings.bgVideo && bgTime != null) {
      const bv = this.settings.bgVideo;
      if (bv.duration > 0) {
        await this.seekVideoElement(bv, bgTime % bv.duration);
      }
    }

    const src = tf.tidy(() => tf.browser.fromPixels(this.srcCanvas).toFloat().div(255).expandDims(0));
    return { src, width, height };
  }

  async processPreparedFrame({ src, width, height }, { cacheMatte = true, opaqueBlack = false } = {}) {
    const { fgr, pha } = await this.engine.predict(src, this.downsampleRatio());

    try {
      await this.compositor.composite({
        fgr,
        pha,
        bgType: this.settings.bgType,
        bgColor: this.settings.bgColor,
        bgBlur: this.settings.bgBlur,
        bgImage: this.settings.bgImage,
        bgVideo: this.settings.bgVideo,
        sourceFrame: this.srcCanvas,
        dstCtx: this.dstCtx,
        width,
        height,
        cacheMatte,
        opaqueBlack
      });
    } finally {
      fgr.dispose();
      pha.dispose();
    }

    return this.dstCanvas;
  }

  async processCurrentFrame({ evenForVideo = false, bgTime = null, cacheMatte = true, opaqueBlack = false } = {}) {
    const prepared = await this.prepareFrameInputs({ evenForVideo, bgTime });
    return this.processPreparedFrame(prepared, { cacheMatte, opaqueBlack });
  }

  recompositeLast() {
    if (!this.dstCanvas || !this.compositor.lastAlpha) return false;
    return this.compositor.renderFromCache({
      bgType: this.settings.bgType,
      bgColor: this.settings.bgColor,
      bgBlur: this.settings.bgBlur,
      bgImage: this.settings.bgImage,
      bgVideo: this.settings.bgVideo,
      sourceFrame: this.srcCanvas,
      dstCtx: this.dstCtx,
      width: this.compositor.lastWidth,
      height: this.compositor.lastHeight
    });
  }

  async waitIfPaused(signal) {
    while (this.paused && !this.canceled && !signal?.aborted) {
      await new Promise((resolve) => {
        this._pauseWaiters.push(resolve);
      });
    }
  }

  pause() {
    if (this.state !== STATE.PROCESSING) return;
    this.paused = true;
    this.state = STATE.PAUSED;
    if (this.settings.bgVideo) {
      try { this.settings.bgVideo.pause(); } catch (_) {}
    }
    this.onStatus('Paused.');
  }

  resume() {
    if (!this.paused) return;
    this.paused = false;
    this.state = STATE.PROCESSING;
    if (this.settings.bgVideo && this.settings.bgType === 'video') {
      this.settings.bgVideo.play().catch(() => {});
    }
    const waiters = this._pauseWaiters.splice(0);
    for (const w of waiters) w();
    this.onStatus('Processing...');
  }

  cancel() {
    this.canceled = true;
    this.paused = false;
    this.state = STATE.CANCELED;
    const waiters = this._pauseWaiters.splice(0);
    for (const w of waiters) w();
    this.engine.reset();
  }

  // Sequential frame-by-frame preview processing (never skips frames, preserves all 4 recurrent states).
  async runPreview({ signal } = {}) {
    if (!this.video || this.totalFrames === 0) return 0;

    this.state = STATE.PROCESSING;
    this.canceled = false;
    this.paused = false;
    this.frameIndex = 0;
    this.video.pause();
    this.engine.reset();

    if (this.settings.bgType === 'video' && this.settings.bgVideo) {
      this.settings.bgVideo.play().catch(() => {});
    }

    let pendingSeek = null;
    try {
      for (let i = 0; i < this.totalFrames; i++) {
        if (signal?.aborted || this.canceled) {
          throw new DOMException('Canceled', 'AbortError');
        }
        await this.waitIfPaused(signal);
        if (signal?.aborted || this.canceled) {
          throw new DOMException('Canceled', 'AbortError');
        }

        const t = i / this.fps;
        if (pendingSeek) {
          await pendingSeek;
          pendingSeek = null;
        }
        await this.seekVideoElement(this.video, t, signal);

        if (i === 0) {
          this.onStatus('Compiling shaders for first frame (a few seconds)...');
        }
        const t0 = performance.now();
        const prepared = await this.prepareFrameInputs({ evenForVideo: false });
        if (i + 1 < this.totalFrames && !this.paused && !this.canceled && !signal?.aborted) {
          pendingSeek = this.seekVideoElement(this.video, (i + 1) / this.fps, signal);
          pendingSeek.catch(() => {});
        }
        const canvas = await this.processPreparedFrame(prepared, { cacheMatte: true, opaqueBlack: false });
        const dt = performance.now() - t0;

        this.frameIndex = i + 1;
        const pct = Math.round((this.frameIndex / this.totalFrames) * 100);
        this.onProgress(pct, `${pct}% (${this.frameIndex}/${this.totalFrames})`);
        this.onFrame({
          canvas,
          sourceCanvas: this.srcCanvas,
          index: i,
          totalFrames: this.totalFrames,
          time: t,
          inferenceMs: dt
        });
        if (i === 0) {
          this.onStatus(`Processing (${this.engine.backend.toUpperCase()})...`);
        }

        // Yield to UI event loop so Pause/Cancel/Background controls stay responsive.
        await new Promise((r) => setTimeout(r, 0));
      }
      this.state = STATE.READY;
      this.onStatus('Background removal complete. Ready to export.');
      return this.frameIndex;
    } catch (err) {
      if (err.name === 'AbortError' || this.canceled) {
        this.state = STATE.CANCELED;
        throw new DOMException('Canceled', 'AbortError');
      }
      this.state = STATE.IDLE;
      throw err;
    } finally {
      if (pendingSeek) {
        await pendingSeek.catch(() => {});
      }
      this.paused = false;
      const waiters = this._pauseWaiters.splice(0);
      for (const w of waiters) w();
    }
  }

  // Sequential frame-by-frame export loop (awaits onFrame per frame, never buffers video in RAM).
  async exportFrames({ evenForVideo = false, onFrame, onProgress, signal }) {
    if (!this.video || this.totalFrames === 0) {
      throw new Error('No video loaded for export.');
    }

    this.state = STATE.PROCESSING;
    this.canceled = false;
    this.paused = false;
    this.frameIndex = 0;
    this.video.pause();
    this.engine.reset();

    let pendingSeek = null;
    try {
      for (let i = 0; i < this.totalFrames; i++) {
        if (signal?.aborted || this.canceled) {
          throw new DOMException('Export canceled.', 'AbortError');
        }
        await this.waitIfPaused(signal);
        if (signal?.aborted || this.canceled) {
          throw new DOMException('Export canceled.', 'AbortError');
        }

        const t = i / this.fps;
        if (pendingSeek) {
          await pendingSeek;
          pendingSeek = null;
        }
        await this.seekVideoElement(this.video, t, signal);

        const t0 = performance.now();
        const prepared = await this.prepareFrameInputs({ evenForVideo, bgTime: t });
        if (i + 1 < this.totalFrames && !this.paused && !this.canceled && !signal?.aborted) {
          pendingSeek = this.seekVideoElement(this.video, (i + 1) / this.fps, signal);
          pendingSeek.catch(() => {});
        }
        const canvas = await this.processPreparedFrame(prepared, { cacheMatte: false, opaqueBlack: false });
        const dt = performance.now() - t0;

        if (signal?.aborted || this.canceled) {
          throw new DOMException('Export canceled.', 'AbortError');
        }

        this.frameIndex = i + 1;
        const pct = Math.round((this.frameIndex / this.totalFrames) * 100);
        if (onProgress) onProgress(pct, this.frameIndex, this.totalFrames, dt);
        if (onFrame) {
          await onFrame({
            canvas,
            sourceCanvas: this.srcCanvas,
            alphaBytes: this.compositor.lastAlpha,
            index: i,
            time: t,
            width: canvas.width,
            height: canvas.height,
            inferenceMs: dt
          });
        }
        await new Promise((r) => setTimeout(r, 0));
      }
      this.state = STATE.READY;
      return this.frameIndex;
    } finally {
      if (pendingSeek) {
        await pendingSeek.catch(() => {});
      }
      this.paused = false;
      const waiters = this._pauseWaiters.splice(0);
      for (const w of waiters) w();
      this.engine.reset();
      if (this.state === STATE.PROCESSING) {
        this.state = this.canceled ? STATE.CANCELED : STATE.READY;
      }
    }
  }
}
