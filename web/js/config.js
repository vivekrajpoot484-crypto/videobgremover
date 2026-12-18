// VideoBGRemover — configuration
// Official RVM repository: https://github.com/PeterL1n/RobustVideoMatting (tfjs branch)

export const APP_NAME = 'VideoBGRemover';

export const MODEL = {
  // Official RVM MobileNetV3 TensorFlow.js INT8 model from PeterL1n/RobustVideoMatting.
  // Note: GitHub release zips lack CORS headers for browser fetch, so the browser
  // downloads the identical official TF.js INT8 files from the repo's tfjs branch
  // via CORS-enabled mirrors (byte-for-byte identical to rvm_mobilenetv3_tfjs_int8.zip).
  sources: [
    'https://cdn.jsdelivr.net/gh/PeterL1n/RobustVideoMatting@tfjs/model',
    'https://raw.githubusercontent.com/PeterL1n/RobustVideoMatting/tfjs/model'
  ],
  releaseUrl: 'https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_tfjs_int8.zip',
  files: ['model.json', 'group1-shard1of1.bin'],
  expectedBytes: 4365930, // 626,575 (model.json) + 3,739,355 (group1-shard1of1.bin)
  variant: 'mobilenetv3',
  framework: 'tensorflow.js',
  precision: 'INT8'
};

export const RUNTIME = {
  tfjsVersion: '4.22.0',
  wasmScript: 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.22.0/dist/tf-backend-wasm.min.js',
  wasmPaths: 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.22.0/dist/',
  webgpuScript: 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-webgpu@4.22.0/dist/tf-backend-webgpu.min.js'
};

export const DB = {
  name: 'VideoBGRemover',
  version: 2,
  store: 'models',
  modelKey: 'rvm_mobilenetv3_tfjs_int8'
};

// Recurrent state count of the RVM ConvGRU decoder (4 states).
export const RECURRENT_STATES = 4;

// Downsample ratio presets (see RobustVideoMatting/documentation/inference.md).
export const DS_PRESETS = {
  auto: null,
  '1': 1,
  '0.5': 0.5,
  '0.375': 0.375,
  '0.25': 0.25,
  '0.2': 0.2,
  '0.125': 0.125
};

// Suggested downsample ratio by output resolution (targets 256-512px internal stage 1).
export function autoDownsampleRatio(width, height) {
  const maxSide = Math.max(width, height);
  if (maxSide <= 512) return 1;
  if (maxSide <= 1280) return 0.375;
  if (maxSide <= 1920) return 0.25;
  if (maxSide <= 3840) return 0.125;
  return 0.1;
}

export const BG_TYPES = ['transparent', 'solid', 'image', 'video', 'blur', 'original'];

export const EXPORT_FORMATS = ['mp4', 'webm-alpha', 'png'];

export const STORAGE_KEYS = {
  bgType: 'vbr_bgType',
  bgColor: 'vbr_bgColor',
  bgBlur: 'vbr_bgBlur',
  outRes: 'vbr_outRes',
  dsRatio: 'vbr_dsRatio',
  exportFormat: 'vbr_exportFormat',
  exportAudio: 'vbr_exportAudio',
  backend: 'vbr_backend'
};

export const DEFAULTS = {
  bgType: 'transparent',
  bgColor: '#00ff88',
  bgBlur: 20,
  outRes: 'original',
  dsRatio: 'auto',
  exportFormat: 'mp4',
  exportAudio: 'keep',
  backend: 'auto' // auto | webgl | webgpu | wasm | cpu
};
