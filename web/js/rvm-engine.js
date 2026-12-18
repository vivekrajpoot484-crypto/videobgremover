// rvm-engine.js
// Wrapper around the official Robust Video Matting (RVM) TensorFlow.js graph model.
// Preserves the exact official inference contract:
//   inputs:  { src, r1i, r2i, r3i, r4i, downsample_ratio }
//   outputs: ['fgr', 'pha', 'r1o', 'r2o', 'r3o', 'r4o']
// All four recurrent states are preserved sequentially across frames and reset
// on new video load, restart, or resolution change. No original RVM code is modified.

import { RECURRENT_STATES, RUNTIME } from './config.js';

const loadedScripts = new Map();

function getTf() {
  if (!window.tf) {
    throw new Error('TensorFlow.js runtime did not load.');
  }
  return window.tf;
}

function loadScriptOnce(url) {
  if (loadedScripts.has(url)) return loadedScripts.get(url);
  const p = new Promise((resolve, reject) => {
    const el = document.createElement('script');
    el.src = url;
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve();
    el.onerror = () => {
      loadedScripts.delete(url);
      reject(new Error(`Failed to load runtime script: ${url}`));
    };
    document.head.appendChild(el);
  });
  loadedScripts.set(url, p);
  return p;
}

export async function detectHardwareCapabilities() {
  const caps = {
    webgl: { supported: false, version: 0, floatTex: false, renderer: '', vendor: '', maxTextureSize: 0 },
    webgpu: { supported: false, adapter: '' },
    wasm: { supported: typeof WebAssembly === 'object', simd: false },
    recommended: 'cpu'
  };

  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    if (gl) {
      const isWebGL2 = typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext;
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      const floatTex = isWebGL2
        ? !!(gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'))
        : !!(gl.getExtension('OES_texture_float') || gl.getExtension('OES_texture_half_float'));
      caps.webgl = {
        supported: true,
        version: isWebGL2 ? 2 : 1,
        floatTex,
        renderer: dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '') : String(gl.getParameter(gl.RENDERER) || ''),
        vendor: dbg ? String(gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) || '') : '',
        maxTextureSize: gl.getParameter(gl.MAX_TEXTURE_SIZE) || 0
      };
    }
  } catch (_) {}

  try {
    if (navigator.gpu && typeof navigator.gpu.requestAdapter === 'function') {
      const adapter = await Promise.race([
        navigator.gpu.requestAdapter(),
        new Promise((resolve) => setTimeout(() => resolve(null), 1500))
      ]);
      if (adapter) {
        const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo().catch(() => ({})) : {});
        caps.webgpu = {
          supported: true,
          adapter: [info.vendor, info.architecture, info.description].filter(Boolean).join(' ').trim() || 'WebGPU Adapter'
        };
      }
    }
  } catch (_) {}

  try {
    if (caps.wasm.supported && typeof WebAssembly.validate === 'function') {
      // Minimal valid v128.const SIMD module probe
      const simdProbe = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]);
      caps.wasm.simd = WebAssembly.validate(simdProbe);
    }
  } catch (_) {}

  if (caps.webgl.supported && (caps.webgl.version === 2 || caps.webgl.floatTex)) {
    caps.recommended = 'webgl';
  } else if (caps.webgpu.supported) {
    caps.recommended = 'webgpu';
  } else if (caps.wasm.supported) {
    caps.recommended = 'wasm';
  } else {
    caps.recommended = 'cpu';
  }

  return caps;
}

export class RvmEngine {
  constructor(modelManager) {
    this.modelManager = modelManager;
    this.model = null;
    this.requestedBackend = 'auto';
    this.backend = 'webgl';
    this.capabilities = null;
    this.rec = Array(RECURRENT_STATES).fill(null);
    this.lastShape = null; // [height, width]
    this.ready = false;
    this.error = null;
  }

  async ensureBackendScript(backend) {
    const tf = getTf();
    if (backend === 'wasm') {
      if (!tf.findBackend('wasm')) {
        await loadScriptOnce(RUNTIME.wasmScript);
      }
      if (tf.wasm && typeof tf.wasm.setWasmPaths === 'function') {
        tf.wasm.setWasmPaths(RUNTIME.wasmPaths);
      }
    } else if (backend === 'webgpu') {
      if (!navigator.gpu) {
        throw new Error('WebGPU is not available in this browser.');
      }
      if (!tf.findBackend('webgpu')) {
        await loadScriptOnce(RUNTIME.webgpuScript);
      }
    }
  }

  async activateBackend(preferred) {
    const tf = getTf();
    if (!this.capabilities) {
      this.capabilities = await detectHardwareCapabilities();
    }

    const order = [];
    if (preferred && preferred !== 'auto') {
      order.push(preferred);
    } else {
      order.push(this.capabilities.recommended);
    }
    for (const fallback of ['webgl', 'webgpu', 'wasm', 'cpu']) {
      if (!order.includes(fallback)) order.push(fallback);
    }

    let lastErr = null;
    for (const candidate of order) {
      if (candidate === 'webgpu' && !this.capabilities.webgpu.supported) continue;
      if (candidate === 'webgl' && !this.capabilities.webgl.supported) continue;
      if (candidate === 'wasm' && !this.capabilities.wasm.supported) continue;
      try {
        await this.ensureBackendScript(candidate);
        const ok = await tf.setBackend(candidate);
        await tf.ready();
        if (ok && tf.getBackend() === candidate) {
          this.backend = candidate;
          return { backend: candidate, fellBack: preferred && preferred !== 'auto' && preferred !== candidate };
        }
      } catch (err) {
        lastErr = err;
      }
    }
    throw lastErr || new Error('No compatible TensorFlow.js execution backend available.');
  }

  async initialize(preferredBackend = 'auto') {
    this.error = null;
    this.ready = false;
    this.requestedBackend = preferredBackend;
    this.reset();

    const backendResult = await this.activateBackend(preferredBackend);

    // Reload model onto the active backend cleanly if switching backends.
    if (this.modelManager.model) {
      this.modelManager.dispose();
    }
    await this.modelManager.ensureLoaded();
    this.model = this.modelManager.model;
    this.ready = true;
    return {
      backend: this.backend,
      fellBack: backendResult.fellBack,
      capabilities: this.capabilities
    };
  }

  // Predict one frame sequentially.
  // src must be a float32 tensor [1, H, W, 3] normalized to 0..1, channel-last.
  // Ownership of src is taken by predict() and disposed even on error.
  async predict(src, downsampleRatio) {
    const tf = getTf();
    if (!this.ready || !this.model) {
      try { src.dispose(); } catch (_) {}
      throw new Error('RVM model is not ready.');
    }

    const prevRec = this.rec.slice();
    const zeroTensors = [];
    const rInputs = prevRec.map((state) => {
      if (state != null) return state;
      const z = tf.tensor(0.);
      zeroTensors.push(z);
      return z;
    });
    const dsTensor = tf.tensor(downsampleRatio);

    try {
      const outputs = await this.model.executeAsync(
        {
          src,
          r1i: rInputs[0],
          r2i: rInputs[1],
          r3i: rInputs[2],
          r4i: rInputs[3],
          downsample_ratio: dsTensor
        },
        ['fgr', 'pha', 'r1o', 'r2o', 'r3o', 'r4o']
      );
      const [fgr, pha, r1o, r2o, r3o, r4o] = outputs;
      this.rec = [r1o, r2o, r3o, r4o];
      return { fgr, pha };
    } finally {
      const disposeList = [src, dsTensor, ...zeroTensors];
      for (const s of prevRec) {
        if (s != null) disposeList.push(s);
      }
      tf.dispose(disposeList);
    }
  }

  // Reset all four recurrent states (must be called on new video, restart, or resolution change).
  reset() {
    for (const s of this.rec) {
      if (s != null) {
        try { s.dispose(); } catch (_) {}
      }
    }
    this.rec = Array(RECURRENT_STATES).fill(null);
    this.lastShape = null;
  }

  shapeChanged(height, width) {
    if (!this.lastShape) return true;
    return this.lastShape[0] !== height || this.lastShape[1] !== width;
  }

  recordShape(height, width) {
    this.lastShape = [height, width];
  }

  dispose() {
    this.reset();
    this.ready = false;
    this.model = null;
  }
}
