// model-manager.js
// Downloads and caches the official RVM TensorFlow.js INT8 model (MobileNetV3).
// Model files are stored in IndexedDB and loaded into TensorFlow.js through a
// custom IOHandler so the app operates locally and offline after the first download.

import { DB, MODEL } from './config.js';

function getTf() {
  if (!window.tf) {
    throw new Error('TensorFlow.js runtime did not load.');
  }
  return window.tf;
}

let dbPromise = null;

function openDb() {
  if (typeof indexedDB === 'undefined') {
    return Promise.reject(new Error('IndexedDB is unavailable in this browser.'));
  }
  if (!dbPromise) {
    dbPromise = new Promise((resolve, reject) => {
      const req = indexedDB.open(DB.name, DB.version);
      req.onupgradeneeded = () => {
        const database = req.result;
        if (!database.objectStoreNames.contains(DB.store)) {
          database.createObjectStore(DB.store);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => {
        dbPromise = null;
        reject(req.error || new Error('Failed to open IndexedDB.'));
      };
    });
  }
  return dbPromise;
}

function dbGet(store, key) {
  return new Promise((resolve, reject) => {
    const req = store.get(key);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function dbPut(store, value, key) {
  return new Promise((resolve, reject) => {
    const req = store.put(value, key);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function dbDelete(store, key) {
  return new Promise((resolve, reject) => {
    const req = store.delete(key);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function parseAndBuildArtifacts(modelJsonText, weightBuffer) {
  const json = JSON.parse(modelJsonText);
  if (!json.modelTopology || !Array.isArray(json.weightsManifest)) {
    throw new Error('Invalid RVM model.json manifest.');
  }
  const weightSpecs = [];
  for (const group of json.weightsManifest) {
    for (const spec of group.weights || []) {
      weightSpecs.push(spec);
    }
  }
  if (weightSpecs.length === 0 || !(weightBuffer instanceof ArrayBuffer) || weightBuffer.byteLength === 0) {
    throw new Error('Invalid RVM model weights.');
  }
  return {
    modelTopology: json.modelTopology,
    format: json.format || 'graph-model',
    generatedBy: json.generatedBy,
    convertedBy: json.convertedBy,
    signature: json.signature,
    weightSpecs,
    weightData: weightBuffer
  };
}

// Custom TensorFlow.js IOHandler serving the cached topology + contiguous shard buffer.
class RvmModelIOHandler {
  constructor(artifacts) {
    this.artifacts = artifacts;
  }

  async load() {
    return {
      modelTopology: this.artifacts.modelTopology,
      format: this.artifacts.format,
      generatedBy: this.artifacts.generatedBy,
      convertedBy: this.artifacts.convertedBy,
      signature: this.artifacts.signature,
      weightSpecs: this.artifacts.weightSpecs,
      weightData: this.artifacts.weightData.slice(0)
    };
  }
}

async function fetchBufferWithProgress(url, onChunk, signal) {
  const res = await fetch(url, { mode: 'cors', signal });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${url}`);
  }
  const headerTotal = Number(res.headers.get('content-length')) || 0;
  if (!res.body || typeof res.body.getReader !== 'function') {
    const buf = await res.arrayBuffer();
    onChunk(buf.byteLength, headerTotal || buf.byteLength);
    return buf;
  }

  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onChunk(loaded, headerTotal);
  }
  const combined = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return combined.buffer;
}

export class ModelManager {
  constructor({ onStatus, onProgress, sources } = {}) {
    this.onStatus = onStatus || (() => {});
    this.onProgress = onProgress || (() => {});
    this.sources = sources || MODEL.sources;
    this.model = null;
    this.status = 'idle'; // idle | downloading | loading | ready | error
    this.error = null;
    this.sizeBytes = 0;
    this.fromCache = false;
    this.cacheWarning = null;
  }

  async getCached() {
    try {
      const database = await openDb();
      const tx = database.transaction(DB.store, 'readonly');
      const record = await dbGet(tx.objectStore(DB.store), DB.modelKey);
      if (record && record.modelJsonText && record.weightBuffer) {
        return record;
      }
      return null;
    } catch (_) {
      return null;
    }
  }

  async storeCache({ modelJsonText, weightBuffer, sizeBytes, sourceUrl }) {
    const database = await openDb();
    const tx = database.transaction(DB.store, 'readwrite');
    await dbPut(
      tx.objectStore(DB.store),
      {
        key: DB.modelKey,
        modelJsonText,
        weightBuffer,
        sizeBytes,
        sourceUrl,
        savedAt: Date.now()
      },
      DB.modelKey
    );
    await new Promise((resolve, reject) => {
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
  }

  async clearCache() {
    this.dispose();
    this.sizeBytes = 0;
    this.cacheWarning = null;
    try {
      const database = await openDb();
      const tx = database.transaction(DB.store, 'readwrite');
      await dbDelete(tx.objectStore(DB.store), DB.modelKey);
      await new Promise((resolve, reject) => {
        tx.oncomplete = resolve;
        tx.onerror = () => reject(tx.error);
        tx.onabort = () => reject(tx.error);
      });
    } catch (_) {}
    this.onStatus('Model cache cleared.');
  }

  async loadArtifactsIntoTf(artifacts) {
    const tf = getTf();
    this.status = 'loading';
    this.onProgress(92, 'Loading RVM model into TensorFlow.js...');
    this.onStatus('Loading RVM model into active backend...');
    const handler = new RvmModelIOHandler(artifacts);
    if (this.model) {
      try { this.model.dispose(); } catch (_) {}
      this.model = null;
    }
    this.model = await tf.loadGraphModel(handler);
  }

  async loadFromCache() {
    this.status = 'loading';
    this.error = null;
    this.onStatus('Loading cached RVM model...');
    this.onProgress(15, 'Reading model from browser storage...');

    const cached = await this.getCached();
    if (!cached) {
      throw new Error('No cached model found.');
    }

    this.onProgress(55, 'Parsing model topology and weights...');
    const artifacts = parseAndBuildArtifacts(cached.modelJsonText, cached.weightBuffer);
    await this.loadArtifactsIntoTf(artifacts);

    this.sizeBytes = cached.sizeBytes;
    this.fromCache = true;
    this.status = 'ready';
    this.onProgress(100, 'Model loaded from cache.');
    this.onStatus('Model ready (loaded from local cache).');
    return { loaded: true, fromCache: true, sizeBytes: cached.sizeBytes };
  }

  async downloadFromSource(baseUrl, signal) {
    const cleanBase = baseUrl.replace(/\/+$/, '');
    const jsonUrl = `${cleanBase}/model.json`;
    const binUrl = `${cleanBase}/group1-shard1of1.bin`;

    let jsonBytes = 0;
    let binBytes = 0;
    let expectedTotal = MODEL.expectedBytes;

    const report = () => {
      const totalLoaded = jsonBytes + binBytes;
      const pct = Math.min(85, Math.round((totalLoaded / Math.max(1, expectedTotal)) * 85));
      const mbLoaded = (totalLoaded / (1024 * 1024)).toFixed(2);
      const mbTotal = (expectedTotal / (1024 * 1024)).toFixed(2);
      this.onProgress(pct, `Downloading model: ${mbLoaded} MB / ${mbTotal} MB`);
    };

    const jsonBuffer = await fetchBufferWithProgress(
      jsonUrl,
      (loaded, total) => {
        jsonBytes = loaded;
        if (total) expectedTotal = total + 3739355;
        report();
      },
      signal
    );
    const modelJsonText = new TextDecoder().decode(jsonBuffer);

    const weightBuffer = await fetchBufferWithProgress(
      binUrl,
      (loaded, total) => {
        binBytes = loaded;
        if (total) expectedTotal = jsonBuffer.byteLength + total;
        report();
      },
      signal
    );

    const sizeBytes = jsonBuffer.byteLength + weightBuffer.byteLength;
    return { modelJsonText, weightBuffer, sizeBytes, sourceUrl: cleanBase };
  }

  async downloadAndLoad(signal) {
    this.status = 'downloading';
    this.error = null;
    this.cacheWarning = null;
    this.onStatus('Downloading official RVM TF.js INT8 model...');
    this.onProgress(0, 'Connecting to official RVM model source...');

    let downloaded = null;
    let lastErr = null;
    for (const base of this.sources) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
      try {
        downloaded = await this.downloadFromSource(base, signal);
        break;
      } catch (err) {
        if (err.name === 'AbortError') throw err;
        lastErr = err;
      }
    }
    if (!downloaded) {
      this.status = 'error';
      this.error = lastErr || new Error('Failed to download RVM model.');
      throw this.error;
    }

    const artifacts = parseAndBuildArtifacts(downloaded.modelJsonText, downloaded.weightBuffer);

    this.onProgress(88, 'Caching model in browser IndexedDB...');
    try {
      await this.storeCache(downloaded);
    } catch (storageErr) {
      this.cacheWarning = storageErr.message || 'Browser storage unavailable';
      console.warn('IndexedDB store skipped:', storageErr);
    }

    await this.loadArtifactsIntoTf(artifacts);
    this.sizeBytes = downloaded.sizeBytes;
    this.fromCache = false;
    this.status = 'ready';
    this.onProgress(100, 'Model ready.');
    this.onStatus(
      this.cacheWarning
        ? `Model ready (in memory only: ${this.cacheWarning}).`
        : 'Model downloaded and cached locally.'
    );
    return {
      loaded: true,
      fromCache: false,
      sizeBytes: downloaded.sizeBytes,
      cacheWarning: this.cacheWarning
    };
  }

  async ensureLoaded() {
    if (this.model) {
      return { loaded: true, fromCache: this.fromCache, sizeBytes: this.sizeBytes };
    }
    const cached = await this.getCached();
    if (cached) {
      return this.loadFromCache();
    }
    this.status = 'idle';
    const err = new Error('Model not downloaded yet.');
    this.error = err;
    this.onStatus('Model not downloaded. Open Model manager to download (~4.2 MB).');
    throw err;
  }

  dispose() {
    if (this.model) {
      try { this.model.dispose(); } catch (_) {}
      this.model = null;
    }
    this.status = 'idle';
    this.fromCache = false;
  }
}
