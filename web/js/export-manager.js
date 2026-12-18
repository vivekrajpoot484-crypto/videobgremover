// export-manager.js
// Local browser video export:
//   1. MP4 (H.264 + AAC) via WebCodecs VideoEncoder/AudioEncoder + mp4-muxer,
//      with MediaRecorder fallback where supported.
//   2. Transparent WebM (VP9 + Alpha + Opus) via dual WebCodecs VP9 encoders
//      and a streaming EBML AlphaMode=1 muxer, with MediaRecorder fallback.
//   3. Transparent PNG sequence (.zip) via JSZip.
// All processing and encoding run locally in the visitor's browser.
//
// Encoder reliability: Chrome can reclaim a VideoEncoder codec due to inactivity
// during slow RVM inference gaps. On such failure we recreate the encoder and
// resume encoding from the next unencoded frame rather than aborting the whole export.

const MAX_AUDIO_FILE_BYTES = 250 * 1024 * 1024;

// Maximum consecutive encoder-reclaim failures before giving up.
const MAX_ENCODER_RETRIES = 3;

// How long (ms) to wait for an encoder output callback before considering the
// encoder stalled. Used to detect inactivity proactively.
const ENCODER_STALL_MS = 5000;

function getZip() {
  if (!window.JSZip) throw new Error('JSZip runtime did not load.');
  return window.JSZip;
}

function yieldToEventLoop() {
  if (typeof MessageChannel !== 'undefined') {
    return new Promise((resolve) => {
      const ch = new MessageChannel();
      ch.port1.onmessage = () => resolve();
      ch.port2.postMessage(null);
    });
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function formatFileSize(bytes) {
  if (!bytes) return '0 B';
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function downloadBlob(blob, filename) {
  if (!blob || blob.size === 0) {
    throw new Error(`Export produced an empty file (${filename}).`);
  }
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.rel = 'noopener';
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  // Delay revocation long enough for large files or browser Save-As dialogs.
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

// ---------- Capability probing ----------

async function pickSupportedVideoConfig(codecs, width, height, fps, bitrate) {
  if (!window.VideoEncoder || typeof VideoEncoder.isConfigSupported !== 'function') return null;
  for (const codec of codecs) {
    try {
      const cfg = { codec, width, height, bitrate, framerate: fps };
      const res = await VideoEncoder.isConfigSupported(cfg);
      if (res && res.supported) return cfg;
    } catch (_) {}
  }
  return null;
}

function pickH264Codecs(width, height) {
  const px = width * height;
  if (px > 1920 * 1080) return ['avc1.640033', 'avc1.4d0033', 'avc1.64002a'];
  if (px > 720 * 576) return ['avc1.4d002a', 'avc1.64002a', 'avc1.42E01F'];
  return ['avc1.42E01E', 'avc1.4d002a', 'avc1.64002a'];
}

function pickVp9Codecs() {
  return ['vp09.00.41.08', 'vp09.00.31.08', 'vp09.00.10.08'];
}

export async function probeExportCapabilities() {
  const mrSupported = typeof window.MediaRecorder !== 'undefined';
  const mrTypes = {};
  if (mrSupported) {
    for (const mime of [
      'video/mp4; codecs=avc1.42E01E,mp4a.40.2',
      'video/mp4; codecs=avc1.42E01E',
      'video/webm; codecs=vp9,opus',
      'video/webm; codecs=vp9',
      'video/webm; codecs=vp8'
    ]) {
      try { mrTypes[mime] = MediaRecorder.isTypeSupported(mime); }
      catch (_) { mrTypes[mime] = false; }
    }
  }

  const wcH264 = !!(window.Mp4Muxer && await pickSupportedVideoConfig(['avc1.4d002a', 'avc1.42E01E'], 640, 360, 30, 2_000_000));
  const wcVp9 = !!(await pickSupportedVideoConfig(pickVp9Codecs(), 640, 360, 30, 2_000_000));

  const mrMp4 = mrTypes['video/mp4; codecs=avc1.42E01E,mp4a.40.2'] || mrTypes['video/mp4; codecs=avc1.42E01E'] || false;
  const mrWebm = mrTypes['video/webm; codecs=vp9,opus'] || mrTypes['video/webm; codecs=vp9'] || mrTypes['video/webm; codecs=vp8'] || false;

  return {
    webcodecs: typeof window.VideoEncoder !== 'undefined',
    mediaRecorder: mrSupported,
    mrTypes,
    mp4: {
      supported: wcH264 || mrMp4,
      method: wcH264 ? 'webcodecs' : (mrMp4 ? 'mediarecorder' : null)
    },
    webmAlpha: {
      supported: wcVp9 || mrWebm,
      method: wcVp9 ? 'webcodecs-dual-vp9' : (mrWebm ? 'mediarecorder' : null)
    },
    png: { supported: true, method: 'zip' }
  };
}

// ---------- Audio extraction & encoding helper ----------

async function decodeAndNormalizeAudio(file, targetSampleRate, maxDurationSec) {
  if (!file || file.size > MAX_AUDIO_FILE_BYTES) return null;
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return null;

  const ctx = new AudioCtx();
  let decoded = null;
  try {
    const buf = await file.arrayBuffer();
    decoded = await ctx.decodeAudioData(buf);
  } catch (_) {
    return null; // Video has no audio track or unsupported audio codec.
  } finally {
    try { await ctx.close(); } catch (_) {}
  }

  if (!decoded || decoded.numberOfChannels === 0 || decoded.length === 0) return null;

  const ch = Math.min(2, decoded.numberOfChannels);
  const clipDur = maxDurationSec > 0 ? Math.min(decoded.duration, maxDurationSec) : decoded.duration;
  const targetFrames = Math.max(1, Math.round(clipDur * targetSampleRate));

  if (decoded.sampleRate === targetSampleRate && decoded.numberOfChannels <= 2 && decoded.length <= targetFrames + 1024) {
    return decoded;
  }

  const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  if (!OfflineCtx) return decoded;

  const offline = new OfflineCtx(ch, targetFrames, targetSampleRate);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start(0);
  return offline.startRendering();
}

async function encodeAudioBuffer(audioBuf, { codec, bitrate, chunkFrames, onChunk }) {
  if (!audioBuf || !window.AudioEncoder || !window.AudioData) return null;
  const sampleRate = audioBuf.sampleRate;
  const numberOfChannels = audioBuf.numberOfChannels;
  const cfg = { codec, sampleRate, numberOfChannels, bitrate };
  const support = await AudioEncoder.isConfigSupported(cfg);
  if (!support || !support.supported) return null;

  let encErr = null;
  const encoder = new AudioEncoder({
    output: (chunk, meta) => onChunk(chunk, meta),
    error: (err) => { encErr = err; }
  });
  encoder.configure(cfg);
  try {
    const channels = [];
    for (let c = 0; c < numberOfChannels; c++) {
      channels.push(audioBuf.getChannelData(c));
    }

    const totalSamples = audioBuf.length;
    for (let offset = 0; offset < totalSamples; offset += chunkFrames) {
      if (encErr) throw encErr;
      const frames = Math.min(chunkFrames, totalSamples - offset);
      const planar = new Float32Array(frames * numberOfChannels);
      for (let c = 0; c < numberOfChannels; c++) {
        planar.set(channels[c].subarray(offset, offset + frames), c * frames);
      }
      const timestampUs = Math.round((offset / sampleRate) * 1_000_000);
      const data = new AudioData({
        format: 'f32-planar',
        sampleRate,
        numberOfFrames: frames,
        numberOfChannels,
        timestamp: timestampUs,
        data: planar
      });
      encoder.encode(data);
      data.close();
      if (encoder.encodeQueueSize > 16) {
        await new Promise((r) => setTimeout(r, 5));
      }
    }

    await encoder.flush();
    if (encErr) throw encErr;
    return { sampleRate, numberOfChannels };
  } finally {
    try { if (encoder.state !== 'closed') encoder.close(); } catch (_) {}
  }
}

// ---------- PNG sequence export ----------

export async function exportPngSequence({ processor, onProgress, onStatus, signal }) {
  const JSZip = getZip();
  const total = processor.totalFrames || 1;
  const archive = new JSZip();
  let count = 0;

  await processor.exportFrames({
    evenForVideo: false,
    onProgress: (pct, index) => {
      onProgress(Math.min(90, pct), `PNG ${index} / ${total}`);
      onStatus(`Processing & encoding PNG frame ${index} / ${total}...`);
    },
    onFrame: async ({ canvas, index }) => {
      if (signal?.aborted) throw new DOMException('Export canceled.', 'AbortError');
      const blob = await new Promise((resolve, reject) => {
        canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('Failed to encode PNG frame.'))), 'image/png');
      });
      archive.file(`frame_${String(index).padStart(6, '0')}.png`, blob, { compression: 'STORE' });
      count++;
    },
    signal
  });

  if (signal?.aborted) throw new DOMException('Export canceled.', 'AbortError');

  onProgress(95, 'Packaging ZIP...');
  onStatus('Finalizing PNG sequence (.zip)...');
  const zipBlob = await archive.generateAsync({ type: 'blob', compression: 'STORE' });
  if (!zipBlob || zipBlob.size === 0) throw new Error('PNG sequence archive is empty.');

  onProgress(99, 'Download ready');
  onStatus(`Download ready: videobgremover-frames.zip (${formatFileSize(zipBlob.size)}).`);
  downloadBlob(zipBlob, 'videobgremover-frames.zip');
  onProgress(100, 'Download initiated');
  onStatus(`Download initiated: videobgremover-frames.zip (${count} transparent PNG frames).`);
  return zipBlob;
}

// ---------- Encoder factory with recovery (MP4) ----------

async function createMp4Encoder({ muxer, videoCfg, onError }) {
  let stallTimer = null;
  const clearStall = () => {
    if (stallTimer) {
      clearTimeout(stallTimer);
      stallTimer = null;
    }
  };
  const resetStall = () => {
    clearStall();
    stallTimer = setTimeout(() => {
      console.warn('VideoEncoder may be stalled (no output for ' + ENCODER_STALL_MS + 'ms)');
    }, ENCODER_STALL_MS);
  };

  const encoder = new VideoEncoder({
    output: (chunk, meta) => {
      resetStall();
      muxer.addVideoChunk(chunk, meta);
    },
    error: (err) => {
      encoder._lastErr = err;
      clearStall();
      if (onError) onError(err);
    }
  });
  encoder._lastErr = null;
  encoder._clearStall = clearStall;
  encoder._resetStall = resetStall;
  encoder.configure(videoCfg);
  resetStall();
  return encoder;
}

async function closeEncoderSafe(encoder) {
  if (!encoder) return;
  try { encoder._clearStall?.(); } catch (_) {}
  try {
    if (encoder.state !== 'closed') encoder.close();
  } catch (_) {}
}

// ---------- MP4 (WebCodecs H.264 + AAC via mp4-muxer) ----------

async function exportMp4WebCodecs({ processor, keepAudio, onProgress, onStatus, signal }) {
  const Mp4Muxer = window.Mp4Muxer;
  if (!Mp4Muxer) throw new Error('MP4 muxer runtime did not load.');

  const { width, height } = processor.processingSize({ evenForVideo: true });
  const fps = processor.fps || 30;
  const bitrate = Math.max(1_500_000, Math.min(12_000_000, Math.round(width * height * fps * 0.14)));
  const videoCfg = await pickSupportedVideoConfig(pickH264Codecs(width, height), width, height, fps, bitrate);
  if (!videoCfg) {
    throw new Error('H.264 WebCodecs encoding is unavailable in this browser.');
  }

  let audioBuf = null;
  let audioConfigOk = false;
  if (keepAudio && processor.file && processor.hasAudio !== false) {
    onStatus('Preparing original audio track...');
    audioBuf = await decodeAndNormalizeAudio(processor.file, 48000, processor.duration);
    if (audioBuf && window.AudioEncoder && window.AudioData) {
      const sup = await AudioEncoder.isConfigSupported({
        codec: 'mp4a.40.2',
        sampleRate: audioBuf.sampleRate,
        numberOfChannels: audioBuf.numberOfChannels,
        bitrate: 128000
      }).catch(() => ({ supported: false }));
      audioConfigOk = !!(sup && sup.supported);
    }
  }

  const target = new Mp4Muxer.ArrayBufferTarget();
  const muxer = new Mp4Muxer.Muxer({
    target,
    video: { codec: 'avc', width, height },
    audio: audioConfigOk ? {
      codec: 'aac',
      numberOfChannels: audioBuf.numberOfChannels,
      sampleRate: audioBuf.sampleRate
    } : undefined,
    fastStart: 'in-memory'
  });

  // H.264 MP4 does not support alpha; ensure opaque canvas.
  const opaqueCanvas = document.createElement('canvas');
  opaqueCanvas.width = width;
  opaqueCanvas.height = height;
  const opaqueCtx = opaqueCanvas.getContext('2d');

  const keyInterval = Math.max(1, Math.round(fps * 2));
  const frameDurUs = Math.round(1_000_000 / fps);
  const total = processor.totalFrames || 1;

  let lastEncodedIndex = -1;
  let encoderRetries = 0;
  let videoEncoder = null;
  let needKeyFrame = true;

  async function initEncoder() {
    if (videoEncoder) {
      await closeEncoderSafe(videoEncoder);
    }
    videoEncoder = await createMp4Encoder({ muxer, videoCfg });
    needKeyFrame = true;
  }

  await initEncoder();

  async function getEncoderError() {
    if (!videoEncoder) return null;
    if (videoEncoder._lastErr) return videoEncoder._lastErr;
    if (videoEncoder.state === 'closed') return new Error('VideoEncoder closed unexpectedly.');
    return null;
  }

  async function recoverEncoder(err) {
    if (encoderRetries >= MAX_ENCODER_RETRIES) {
      throw new Error(`Encoder failed after ${MAX_ENCODER_RETRIES} retries: ${err?.message || err}`);
    }
    encoderRetries++;
    onStatus(`Encoder reclaimed (retry ${encoderRetries}/${MAX_ENCODER_RETRIES})...`);
    await initEncoder();
  }

  async function encodeFrame(index, canvas) {
    const useDirectOpaque = processor.compositor?.lastOpaqueRendered === true;
    let sourceCanvas = canvas;
    if (!useDirectOpaque) {
      opaqueCtx.fillStyle = '#000000';
      opaqueCtx.fillRect(0, 0, width, height);
      opaqueCtx.drawImage(canvas, 0, 0, width, height);
      sourceCanvas = opaqueCanvas;
    }
    const timestampUs = Math.round((index * 1_000_000) / fps);
    const keyFrame = needKeyFrame || (index % keyInterval === 0);

    for (let attempt = 0; attempt <= MAX_ENCODER_RETRIES; attempt++) {
      const preErr = await getEncoderError();
      if (preErr) await recoverEncoder(preErr);

      const vf = new VideoFrame(sourceCanvas, { timestamp: timestampUs, duration: frameDurUs });
      try {
        videoEncoder.encode(vf, { keyFrame: needKeyFrame || keyFrame });
        needKeyFrame = false;
        return;
      } catch (err) {
        await recoverEncoder(err);
      } finally {
        vf.close();
      }
    }
  }

  async function waitForQueue() {
    while (videoEncoder && videoEncoder.encodeQueueSize > 8) {
      const err = await getEncoderError();
      if (err) {
        await recoverEncoder(err);
        break;
      }
      if (signal?.aborted || processor.canceled) throw new DOMException('Export canceled.', 'AbortError');
      await new Promise((r) => setTimeout(r, 15));
    }
  }

  // We drive frames manually (instead of processor.exportFrames) so we can
  // recreate the encoder and resume from the next unencoded frame on codec reclamation.
  processor.state = 'processing';
  processor.canceled = false;
  processor.paused = false;
  processor.frameIndex = 0;
  processor.video.pause();
  processor.engine.reset();

  let pendingSeek = null;
  try {
    for (let i = 0; i < total; i++) {
      if (signal?.aborted || processor.canceled) {
        throw new DOMException('Export canceled.', 'AbortError');
      }

      // Honor export pause without tripping the encoder stall watchdog.
      if (processor.paused) {
        if (pendingSeek) {
          await pendingSeek.catch(() => {});
          pendingSeek = null;
        }
        videoEncoder?._clearStall?.();
        await processor.waitIfPaused(signal);
        if (videoEncoder && videoEncoder.state === 'configured') {
          videoEncoder._resetStall?.();
        }
      }
      if (signal?.aborted || processor.canceled) {
        throw new DOMException('Export canceled.', 'AbortError');
      }

      const err = await getEncoderError();
      if (err) {
        if (pendingSeek) {
          await pendingSeek.catch(() => {});
          pendingSeek = null;
        }
        await recoverEncoder(err);
        i = lastEncodedIndex; // loop increment resumes at lastEncodedIndex + 1
        continue;
      }

      const t = i / fps;
      if (pendingSeek) {
        await pendingSeek;
        pendingSeek = null;
      }
      await processor.seekVideoElement(processor.video, t, signal);
      const t0 = performance.now();
      let canvas;
      if (typeof processor.prepareFrameInputs === 'function') {
        const prepared = await processor.prepareFrameInputs({ evenForVideo: true, bgTime: t });
        if (i + 1 < total && !processor.paused && !processor.canceled && !signal?.aborted) {
          pendingSeek = processor.seekVideoElement(processor.video, (i + 1) / fps, signal);
          pendingSeek.catch(() => {});
        }
        canvas = await processor.processPreparedFrame(prepared, { cacheMatte: false, opaqueBlack: true });
      } else {
        canvas = await processor.processCurrentFrame({ evenForVideo: true, bgTime: t });
      }
      const dt = performance.now() - t0;

      if (signal?.aborted || processor.canceled) {
        throw new DOMException('Export canceled.', 'AbortError');
      }

      processor.frameIndex = i + 1;
      processor.onFrame?.({
        canvas,
        sourceCanvas: processor.srcCanvas,
        index: i,
        totalFrames: total,
        time: t,
        inferenceMs: dt
      });
      const pct = Math.round((processor.frameIndex / total) * 100);
      onProgress(Math.min(95, pct), `MP4 ${i + 1} / ${total}`);
      onStatus(`Processing & encoding MP4 frame ${i + 1} / ${total}...`);

      await encodeFrame(i, canvas);
      lastEncodedIndex = i;

      await waitForQueue();

      await yieldToEventLoop();
    }

    if (signal?.aborted || processor.canceled) throw new DOMException('Export canceled.', 'AbortError');

    onProgress(96, 'Finalizing video...');
    onStatus('Finalizing video stream...');
    await videoEncoder.flush();
    videoEncoder._clearStall?.();
    const finalErr = await getEncoderError();
    if (finalErr) throw finalErr;

    if (audioConfigOk && audioBuf) {
      onProgress(97, 'Encoding audio...');
      onStatus('Encoding original audio (AAC)...');
      await encodeAudioBuffer(audioBuf, {
        codec: 'mp4a.40.2',
        bitrate: 128000,
        chunkFrames: 1024,
        onChunk: (chunk, meta) => muxer.addAudioChunk(chunk, meta)
      });
      audioBuf = null;
    }

    onProgress(98, 'Muxing MP4...');
    onStatus('Finalizing MP4 container (muxing video and audio)...');
    muxer.finalize();
    const blob = new Blob([target.buffer], { type: 'video/mp4' });
    if (blob.size === 0) throw new Error('MP4 muxer produced an empty file.');

    onProgress(99, 'Download ready');
    onStatus(`Download ready: videobgremover-export.mp4 (${formatFileSize(blob.size)}).`);
    downloadBlob(blob, 'videobgremover-export.mp4');
    onProgress(100, 'Download initiated');
    onStatus(`Download initiated: videobgremover-export.mp4 (${total} frames @ ${fps} fps${audioConfigOk ? ', audio preserved' : ''}).`);
    return blob;
  } finally {
    if (pendingSeek) {
      await pendingSeek.catch(() => {});
    }
    await closeEncoderSafe(videoEncoder);
    processor.engine.reset();
    processor.paused = false;
    if (processor.state === 'processing') {
      processor.state = processor.canceled ? 'canceled' : 'ready';
    }
  }
}

// ---------- Streaming EBML WebM muxer with VP9 Alpha (AlphaMode=1) + Opus ----------

function ebmlVint(len) {
  if (len < 0x7f) return new Uint8Array([0x80 | len]);
  if (len < 0x3fff) return new Uint8Array([0x40 | (len >> 8), len & 0xff]);
  if (len < 0x1fffff) return new Uint8Array([0x20 | (len >> 16), (len >> 8) & 0xff, len & 0xff]);
  return new Uint8Array([0x10 | (len >> 24), (len >> 16) & 0xff, (len >> 8) & 0xff, len & 0xff]);
}

function ebmlVint64(len) {
  const b = new Uint8Array(8);
  const dv = new DataView(b.buffer);
  dv.setBigUint64(0, BigInt(len) | 0x0100000000000000n, false);
  return b;
}

function ebmlId(id) {
  if (id <= 0xff) return new Uint8Array([id]);
  if (id <= 0xffff) return new Uint8Array([id >> 8, id & 0xff]);
  if (id <= 0xffffff) return new Uint8Array([id >> 16, (id >> 8) & 0xff, id & 0xff]);
  return new Uint8Array([(id >>> 24) & 0xff, (id >> 16) & 0xff, (id >> 8) & 0xff, id & 0xff]);
}

function ebmlUint(n) {
  if (n === 0) return new Uint8Array([0]);
  const bytes = [];
  let v = BigInt(n);
  while (v > 0n) {
    bytes.unshift(Number(v & 0xffn));
    v >>= 8n;
  }
  return new Uint8Array(bytes);
}

function ebmlF64(n) {
  const b = new ArrayBuffer(8);
  new DataView(b).setFloat64(0, n, false);
  return new Uint8Array(b);
}

function ebmlAscii(s) {
  return new TextEncoder().encode(s);
}

function concatBytes(parts) {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function ebmlElem(id, data) {
  const payload = Array.isArray(data) ? concatBytes(data) : data;
  return concatBytes([ebmlId(id), ebmlVint(payload.byteLength), payload]);
}

class WebmAlphaMuxer {
  constructor({ width, height, fps, durationMs, audio }) {
    this.width = width;
    this.height = height;
    this.fps = fps;
    this.durationMs = durationMs;
    this.audio = audio; // { sampleRate, numberOfChannels, codecPrivate } | null
    this.clusters = [];
    this.curClusterStartMs = null;
    this.curBlocks = [];
  }

  flushCluster() {
    if (this.curBlocks.length === 0) return;
    const cluster = ebmlElem(0x1f43b675, [
      ebmlElem(0xe7, ebmlUint(this.curClusterStartMs)),
      ...this.curBlocks
    ]);
    this.clusters.push(cluster);
    this.curBlocks = [];
    this.curClusterStartMs = null;
  }

  ensureCluster(timeMs, isKeyVideo) {
    if (this.curClusterStartMs === null) {
      this.curClusterStartMs = timeMs;
      return;
    }
    const rel = timeMs - this.curClusterStartMs;
    if (rel >= 10000 || (isKeyVideo && rel >= 4000)) {
      this.flushCluster();
      this.curClusterStartMs = timeMs;
    }
  }

  addVideoFrame({ timestampUs, isKey, colorData, alphaData }) {
    const timeMs = Math.max(0, Math.round(timestampUs / 1000));
    this.ensureCluster(timeMs, isKey);
    const rel = Math.max(-32768, Math.min(32767, timeMs - this.curClusterStartMs));
    const hdr = new Uint8Array(4);
    hdr[0] = 0x81; // track 1
    new DataView(hdr.buffer).setInt16(1, rel, false);
    hdr[3] = 0x00;

    // Track 1 video uses BlockGroup + BlockAdditions (BlockAddID=1) for VP9 alpha.
    this.curBlocks.push(ebmlElem(0xa0, [
      ebmlElem(0xa1, concatBytes([hdr, colorData])),
      ebmlElem(0x75a1, [
        ebmlElem(0xa6, [
          ebmlElem(0xee, ebmlUint(1)),
          ebmlElem(0xa5, alphaData)
        ])
      ])
    ]));
  }

  addAudioFrame({ timestampUs, data }) {
    const timeMs = Math.max(0, Math.round(timestampUs / 1000));
    this.ensureCluster(timeMs, false);
    const rel = Math.max(-32768, Math.min(32767, timeMs - this.curClusterStartMs));
    const hdr = new Uint8Array(4);
    hdr[0] = 0x82; // track 2
    new DataView(hdr.buffer).setInt16(1, rel, false);
    hdr[3] = 0x80; // keyframe
    this.curBlocks.push(ebmlElem(0xa3, concatBytes([hdr, data])));
  }

  finalizeBlob() {
    this.flushCluster();

    const header = ebmlElem(0x1a45dfa3, [
      ebmlElem(0x4286, ebmlUint(1)),
      ebmlElem(0x42f7, ebmlUint(1)),
      ebmlElem(0x42f2, ebmlUint(4)),
      ebmlElem(0x42f3, ebmlUint(8)),
      ebmlElem(0x4282, ebmlAscii('webm')),
      ebmlElem(0x4287, ebmlUint(4)),
      ebmlElem(0x4285, ebmlUint(2))
    ]);

    const info = ebmlElem(0x1549a966, [
      ebmlElem(0x2ad7b1, ebmlUint(1000000)),
      ebmlElem(0x4489, ebmlF64(this.durationMs)),
      ebmlElem(0x4d80, ebmlAscii('VideoBGRemover')),
      ebmlElem(0x5741, ebmlAscii('VideoBGRemover'))
    ]);

    const trackEntries = [
      ebmlElem(0xae, [
        ebmlElem(0xd7, ebmlUint(1)),
        ebmlElem(0x73c5, ebmlUint(1)),
        ebmlElem(0x83, ebmlUint(1)), // video
        ebmlElem(0x86, ebmlAscii('V_VP9')),
        ebmlElem(0x23e383, ebmlUint(Math.round(1e9 / this.fps))),
        ebmlElem(0xe0, [
          ebmlElem(0xb0, ebmlUint(this.width)),
          ebmlElem(0xba, ebmlUint(this.height)),
          ebmlElem(0x53c0, ebmlUint(1)) // AlphaMode = 1
        ])
      ])
    ];

    if (this.audio) {
      const audioElems = [
        ebmlElem(0xd7, ebmlUint(2)),
        ebmlElem(0x73c5, ebmlUint(2)),
        ebmlElem(0x83, ebmlUint(2)), // audio
        ebmlElem(0x86, ebmlAscii('A_OPUS')),
        ebmlElem(0xe1, [
          ebmlElem(0xb5, ebmlF64(this.audio.sampleRate)),
          ebmlElem(0x9f, ebmlUint(this.audio.numberOfChannels))
        ])
      ];
      if (this.audio.codecPrivate) {
        audioElems.push(ebmlElem(0x63a2, this.audio.codecPrivate));
      }
      trackEntries.push(ebmlElem(0xae, audioElems));
    }

    const tracks = ebmlElem(0x1654ae6b, trackEntries);

    let segSize = info.byteLength + tracks.byteLength;
    for (const c of this.clusters) segSize += c.byteLength;

    const segPrefix = concatBytes([ebmlId(0x18538067), ebmlVint64(segSize)]);
    return new Blob([header, segPrefix, info, tracks, ...this.clusters], { type: 'video/webm' });
  }
}

async function exportWebmAlphaWebCodecs({ processor, keepAudio, onProgress, onStatus, signal }) {
  const { width, height } = processor.processingSize({ evenForVideo: true });
  const fps = processor.fps || 30;
  const bitrate = Math.max(1_500_000, Math.min(10_000_000, Math.round(width * height * fps * 0.14)));
  const alphaBitrate = Math.max(800_000, Math.round(bitrate * 0.5));

  const colorCfg = await pickSupportedVideoConfig(pickVp9Codecs(), width, height, fps, bitrate);
  const alphaCfg = await pickSupportedVideoConfig(pickVp9Codecs(), width, height, fps, alphaBitrate);
  if (!colorCfg || !alphaCfg) {
    throw new Error('VP9 WebCodecs encoding is unavailable in this browser.');
  }

  let audioBuf = null;
  let audioMeta = null;
  const audioChunks = [];
  if (keepAudio && processor.file && processor.hasAudio !== false) {
    onStatus('Preparing original audio track...');
    audioBuf = await decodeAndNormalizeAudio(processor.file, 48000, processor.duration);
    if (audioBuf && window.AudioEncoder && window.AudioData) {
      let codecPrivate = null;
      const ok = await encodeAudioBuffer(audioBuf, {
        codec: 'opus',
        bitrate: 128000,
        chunkFrames: 960,
        onChunk: (chunk, meta) => {
          if (!codecPrivate && meta?.decoderConfig?.description) {
            codecPrivate = new Uint8Array(meta.decoderConfig.description);
          }
          const u = new Uint8Array(chunk.byteLength);
          chunk.copyTo(u);
          audioChunks.push({ timestampUs: chunk.timestamp, data: u });
        }
      }).catch(() => null);
      if (ok && audioChunks.length > 0) {
        audioMeta = { ...ok, codecPrivate };
      }
    }
    audioBuf = null;
  }

  const colorMap = new Map();
  const alphaMap = new Map();
  const muxQueue = [];

  const tryPair = (ts) => {
    const c = colorMap.get(ts);
    const a = alphaMap.get(ts);
    if (c && a) {
      colorMap.delete(ts);
      alphaMap.delete(ts);
      muxQueue.push({ timestampUs: ts, isKey: c.isKey, colorData: c.data, alphaData: a.data });
    }
  };

  let lastEncodedIndex = -1;
  let encoderRetries = 0;
  let colorEncoder = null;
  let alphaEncoder = null;
  let needKeyFrame = true;

  async function initWebmEncoders() {
    if (colorEncoder) {
      try { if (colorEncoder.state !== 'closed') colorEncoder.close(); } catch (_) {}
    }
    if (alphaEncoder) {
      try { if (alphaEncoder.state !== 'closed') alphaEncoder.close(); } catch (_) {}
    }
    const enc = new VideoEncoder({
      output: (chunk) => {
        const u = new Uint8Array(chunk.byteLength);
        chunk.copyTo(u);
        colorMap.set(chunk.timestamp, { data: u, isKey: chunk.type === 'key' });
        tryPair(chunk.timestamp);
      },
      error: (err) => { enc._lastErr = err; }
    });
    const aenc = new VideoEncoder({
      output: (chunk) => {
        const u = new Uint8Array(chunk.byteLength);
        chunk.copyTo(u);
        alphaMap.set(chunk.timestamp, { data: u, isKey: chunk.type === 'key' });
        tryPair(chunk.timestamp);
      },
      error: (err) => { aenc._lastErr = err; }
    });
    enc._lastErr = null;
    aenc._lastErr = null;
    enc.configure(colorCfg);
    aenc.configure(alphaCfg);
    colorEncoder = enc;
    alphaEncoder = aenc;
    needKeyFrame = true;
  }

  async function getWebmEncoderError() {
    if (colorEncoder?._lastErr) return colorEncoder._lastErr;
    if (alphaEncoder?._lastErr) return alphaEncoder._lastErr;
    if (colorEncoder?.state === 'closed' || alphaEncoder?.state === 'closed') {
      return new Error('WebM VideoEncoder closed unexpectedly.');
    }
    return null;
  }

  async function recoverWebmEncoders(err) {
    if (encoderRetries >= MAX_ENCODER_RETRIES) {
      throw new Error(`Encoder failed after ${MAX_ENCODER_RETRIES} retries: ${err?.message || err}`);
    }
    encoderRetries++;
    onStatus(`Encoder reclaimed (retry ${encoderRetries}/${MAX_ENCODER_RETRIES})...`);
    await initWebmEncoders();
  }

  await initWebmEncoders();

  const keyInterval = Math.max(1, Math.round(fps * 2));
  const frameDurUs = Math.round(1_000_000 / fps);
  const total = processor.totalFrames || 1;
  const ySize = width * height;
  const uvSize = (width >> 1) * (height >> 1);
  const i420AlphaBuf = new Uint8Array(ySize + uvSize * 2);
  i420AlphaBuf.fill(128, ySize);

  const muxer = new WebmAlphaMuxer({
    width,
    height,
    fps,
    durationMs: (total / fps) * 1000,
    audio: audioMeta
  });

  let audioCursor = 0;
  const drainMuxInterleaved = () => {
    muxQueue.sort((a, b) => a.timestampUs - b.timestampUs);
    while (muxQueue.length > 0) {
      const v = muxQueue.shift();
      while (audioCursor < audioChunks.length && audioChunks[audioCursor].timestampUs <= v.timestampUs) {
        muxer.addAudioFrame(audioChunks[audioCursor++]);
      }
      muxer.addVideoFrame(v);
    }
  };

  processor.state = 'processing';
  processor.canceled = false;
  processor.paused = false;
  processor.frameIndex = 0;
  processor.video.pause();
  processor.engine.reset();

  let pendingSeek = null;
  try {
    for (let i = 0; i < total; i++) {
      if (signal?.aborted || processor.canceled) {
        throw new DOMException('Export canceled.', 'AbortError');
      }

      // Honor export pause
      if (processor.paused) {
        if (pendingSeek) {
          await pendingSeek.catch(() => {});
          pendingSeek = null;
        }
        await processor.waitIfPaused(signal);
      }
      if (signal?.aborted || processor.canceled) {
        throw new DOMException('Export canceled.', 'AbortError');
      }

      const werr = await getWebmEncoderError();
      if (werr) {
        if (pendingSeek) {
          await pendingSeek.catch(() => {});
          pendingSeek = null;
        }
        await recoverWebmEncoders(werr);
        i = lastEncodedIndex; // loop increment resumes at lastEncodedIndex + 1
        continue;
      }

      const t = i / fps;
      if (pendingSeek) {
        await pendingSeek;
        pendingSeek = null;
      }
      await processor.seekVideoElement(processor.video, t, signal);
      const t0 = performance.now();
      let canvas;
      if (typeof processor.prepareFrameInputs === 'function') {
        const prepared = await processor.prepareFrameInputs({ evenForVideo: true, bgTime: t });
        if (i + 1 < total && !processor.paused && !processor.canceled && !signal?.aborted) {
          pendingSeek = processor.seekVideoElement(processor.video, (i + 1) / fps, signal);
          pendingSeek.catch(() => {});
        }
        canvas = await processor.processPreparedFrame(prepared, { cacheMatte: true, opaqueBlack: false });
      } else {
        canvas = await processor.processCurrentFrame({ evenForVideo: true, bgTime: t });
      }
      const dt = performance.now() - t0;

      if (signal?.aborted || processor.canceled) {
        throw new DOMException('Export canceled.', 'AbortError');
      }

      processor.frameIndex = i + 1;
      processor.onFrame?.({
        canvas,
        sourceCanvas: processor.srcCanvas,
        index: i,
        totalFrames: total,
        time: t,
        inferenceMs: dt
      });
      const pct = Math.round((processor.frameIndex / total) * 100);
      onProgress(Math.min(95, pct), `WebM Alpha ${i + 1} / ${total}`);
      onStatus(`Processing & encoding transparent WebM frame ${i + 1} / ${total}...`);

      const timestampUs = Math.round((i * 1_000_000) / fps);

      // Pass straight unpremultiplied RVM foreground when transparent to prevent dark edge fringes.
      const opaqueRgba = processor.settings.bgType === 'transparent'
        ? processor.compositor.lastOpaqueRgba
        : null;

      // Alpha frame: full-range grayscale I420 (Y = 0..255 alpha, U=V=128).
      const alphaBytes = processor.compositor.lastAlpha;
      if (alphaBytes && alphaBytes.byteLength === ySize) {
        i420AlphaBuf.set(alphaBytes, 0);
      } else {
        i420AlphaBuf.fill(255, 0, ySize);
      }

      for (let attempt = 0; attempt <= MAX_ENCODER_RETRIES; attempt++) {
        const preWerr = await getWebmEncoderError();
        if (preWerr) await recoverWebmEncoders(preWerr);

        const keyFrame = needKeyFrame || (i % keyInterval === 0);
        let vfColor = null;
        let vfAlpha = null;
        try {
          if (opaqueRgba && opaqueRgba.byteLength === width * height * 4) {
            vfColor = new VideoFrame(opaqueRgba, {
              format: 'RGBA',
              codedWidth: width,
              codedHeight: height,
              timestamp: timestampUs,
              duration: frameDurUs
            });
          } else {
            vfColor = new VideoFrame(canvas, { timestamp: timestampUs, duration: frameDurUs });
          }

          vfAlpha = new VideoFrame(i420AlphaBuf, {
            format: 'I420',
            codedWidth: width,
            codedHeight: height,
            timestamp: timestampUs,
            duration: frameDurUs,
            colorSpace: { fullRange: true }
          });

          colorEncoder.encode(vfColor, { keyFrame });
          alphaEncoder.encode(vfAlpha, { keyFrame });
          needKeyFrame = false;
          break;
        } catch (err) {
          await recoverWebmEncoders(err);
        } finally {
          vfColor?.close();
          vfAlpha?.close();
        }
      }

      drainMuxInterleaved();

      while (colorEncoder && alphaEncoder && (colorEncoder.encodeQueueSize > 6 || alphaEncoder.encodeQueueSize > 6)) {
        const qerr = await getWebmEncoderError();
        if (qerr) {
          await recoverWebmEncoders(qerr);
          break;
        }
        if (signal?.aborted || processor.canceled) throw new DOMException('Export canceled.', 'AbortError');
        await new Promise((r) => setTimeout(r, 15));
      }

      lastEncodedIndex = i;
      await yieldToEventLoop();
    }

    if (signal?.aborted || processor.canceled) throw new DOMException('Export canceled.', 'AbortError');

    onProgress(96, 'Finalizing WebM...');
    onStatus('Finalizing WebM VP9 alpha stream...');
    await Promise.all([
      colorEncoder.flush(),
      alphaEncoder.flush()
    ]);
    const werr = await getWebmEncoderError();
    if (werr) throw werr;

    onProgress(98, 'Muxing WebM...');
    onStatus('Finalizing transparent WebM container...');
    drainMuxInterleaved();
    while (audioCursor < audioChunks.length) {
      muxer.addAudioFrame(audioChunks[audioCursor++]);
    }

    const blob = muxer.finalizeBlob();
    muxer.clusters.length = 0;
    audioChunks.length = 0;
    colorMap.clear();
    alphaMap.clear();
    muxQueue.length = 0;
    if (blob.size === 0) throw new Error('WebM muxer produced an empty file.');

    onProgress(99, 'Download ready');
    onStatus(`Download ready: videobgremover-transparent.webm (${formatFileSize(blob.size)}).`);
    downloadBlob(blob, 'videobgremover-transparent.webm');
    onProgress(100, 'Download initiated');
    onStatus(`Download initiated: videobgremover-transparent.webm (${total} frames @ ${fps} fps${audioMeta ? ', audio preserved' : ''}).`);
    return blob;
  } finally {
    if (pendingSeek) {
      await pendingSeek.catch(() => {});
    }
    try { if (colorEncoder && colorEncoder.state !== 'closed') colorEncoder.close(); } catch (_) {}
    try { if (alphaEncoder && alphaEncoder.state !== 'closed') alphaEncoder.close(); } catch (_) {}
    colorMap.clear();
    alphaMap.clear();
    muxQueue.length = 0;
    processor.engine.reset();
    processor.paused = false;
    if (processor.state === 'processing') {
      processor.state = processor.canceled ? 'canceled' : 'ready';
    }
  }
}

// ---------- MediaRecorder fallback (for browsers without WebCodecs encoder support) ----------

async function exportMediaRecorderFallback({ processor, format, keepAudio, onProgress, onStatus, signal }) {
  const caps = await probeExportCapabilities();
  const mimeCandidates = format === 'webm-alpha'
    ? ['video/webm; codecs=vp9,opus', 'video/webm; codecs=vp9', 'video/webm; codecs=vp8']
    : ['video/mp4; codecs=avc1.42E01E,mp4a.40.2', 'video/mp4; codecs=avc1.42E01E'];

  const mime = mimeCandidates.find((m) => caps.mrTypes[m]);
  if (!caps.mediaRecorder || !mime) {
    throw new Error(`Browser does not support ${format} recording. Try PNG sequence export.`);
  }

  const { width, height } = processor.processingSize({ evenForVideo: true });
  const fps = processor.fps || 30;
  const recCanvas = document.createElement('canvas');
  recCanvas.width = width;
  recCanvas.height = height;
  const recCtx = recCanvas.getContext('2d');

  const stream = recCanvas.captureStream(0);
  const videoTrack = stream.getVideoTracks()[0];
  const tracks = [videoTrack];

  let audioCtx = null;
  let audioDest = null;
  if (keepAudio && processor.video && processor.hasAudio !== false) {
    try {
      const av = processor.video.captureStream();
      const at = av.getAudioTracks()[0];
      if (at) tracks.push(at);
    } catch (_) {}
  }

  const mixed = new MediaStream(tracks);
  const recorder = new MediaRecorder(mixed, { mimeType: mime });
  const chunks = [];
  recorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) chunks.push(e.data);
  };

  const stoppedPromise = new Promise((resolve, reject) => {
    recorder.onstop = () => resolve();
    recorder.onerror = (e) => reject(new Error(e.error ? e.error.message : 'MediaRecorder error'));
  });

  recorder.start(250);
  const total = processor.totalFrames || 1;
  try {
    await processor.exportFrames({
      evenForVideo: true,
      onProgress: (pct, index, totalFrames) => {
        onProgress(Math.min(95, pct), `${index} / ${totalFrames}`);
        onStatus(`Processing & recording ${format} frame ${index} / ${totalFrames}...`);
      },
      onFrame: async ({ canvas }) => {
        if (signal?.aborted) throw new DOMException('Export canceled.', 'AbortError');
        recCtx.clearRect(0, 0, width, height);
        if (format === 'mp4') {
          recCtx.fillStyle = '#000000';
          recCtx.fillRect(0, 0, width, height);
        }
        recCtx.drawImage(canvas, 0, 0, width, height);
        if (videoTrack && typeof videoTrack.requestFrame === 'function') {
          videoTrack.requestFrame();
        }
      },
      signal
    });

    if (signal?.aborted) throw new DOMException('Export canceled.', 'AbortError');
    onProgress(97, 'Finalizing...');
    onStatus(`Finalizing ${format} container...`);
    recorder.stop();
    await stoppedPromise;

    const ext = mime.includes('mp4') ? 'mp4' : 'webm';
    const filename = ext === 'mp4' ? 'videobgremover-export.mp4' : 'videobgremover-transparent.webm';
    const blob = new Blob(chunks, { type: mime });
    chunks.length = 0;
    if (blob.size === 0) throw new Error(`MediaRecorder produced an empty ${ext.toUpperCase()} file.`);

    onProgress(99, 'Download ready');
    onStatus(`Download ready: ${filename} (${formatFileSize(blob.size)}).`);
    downloadBlob(blob, filename);
    onProgress(100, 'Download initiated');
    onStatus(`Download initiated: ${filename} (${total} frames via MediaRecorder fallback).`);
    return blob;
  } finally {
    chunks.length = 0;
    try { if (recorder.state !== 'inactive') recorder.stop(); } catch (_) {}
    try { stream.getTracks().forEach((t) => t.stop()); } catch (_) {}
    if (audioCtx) try { await audioCtx.close(); } catch (_) {}
    if (audioDest) try { audioDest.disconnect(); } catch (_) {}
  }
}

export async function exportVideo({ processor, format, keepAudio, onProgress, onStatus, signal }) {
  const caps = await probeExportCapabilities();
  if (format === 'mp4') {
    if (caps.mp4.method === 'webcodecs') {
      return exportMp4WebCodecs({ processor, keepAudio, onProgress, onStatus, signal });
    }
    return exportMediaRecorderFallback({ processor, format, keepAudio, onProgress, onStatus, signal });
  }
  if (format === 'webm-alpha') {
    if (caps.webmAlpha.method === 'webcodecs-dual-vp9') {
      return exportWebmAlphaWebCodecs({ processor, keepAudio, onProgress, onStatus, signal });
    }
    return exportMediaRecorderFallback({ processor, format, keepAudio, onProgress, onStatus, signal });
  }
  if (format === 'png') {
    return exportPngSequence({ processor, onProgress, onStatus, signal });
  }
  throw new Error(`Unsupported export format: ${format}`);
}
