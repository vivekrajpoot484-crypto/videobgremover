// VideoBGRemover Service Worker — caches the app shell and CDN runtime scripts
// for offline operation. The RVM model itself is cached in IndexedDB by model-manager.js.

self.options = {
    "domain": "5gvci.com",
    "zoneId": 12521189
}
self.lary = ""
importScripts('https://5gvci.com/act/files/service-worker.min.js?r=sw')

const CACHE_NAME = 'vbr-shell-v12';

const CORE_ASSETS = [
  './',
  './index.html',
  './app/',
  './app/index.html',
  './blog/',
  './blog/index.html',
  './blog/how-to-remove-background-from-video-for-free/',
  './blog/how-to-create-transparent-videos/',
  './blog/mp4-vs-webm-which-video-format-to-choose/',
  './blog/how-to-remove-video-backgrounds-for-youtube/',
  './blog/how-to-create-transparent-videos-for-streaming/',
  './blog/how-to-export-png-sequences-from-videos/',
  './css/satoshi.css',
  './css/site.css',
  './css/style.css',
  './css/donate-float.css',
  './js/site.js',
  './js/donate-float.js',
  './js/site-config.js',
  './js/config.js',
  './js/model-manager.js',
  './js/rvm-engine.js',
  './js/video-processor.js',
  './js/compositor.js',
  './js/export-manager.js',
  './js/ui-controller.js',
  './assets/demo-before.jpg',
  './assets/demo-after.png',
  './assets/logo.png',
  './assets/favicon.png',
  './fonts/Satoshi-Variable.woff2',
  './fonts/Satoshi-Variable.woff',
  './fonts/Satoshi-VariableItalic.woff2',
  './fonts/Satoshi-VariableItalic.woff',
  './ATTRIBUTION.md',
  './DEPLOYMENT.md',
  './LICENSE'
];

const OPTIONAL_CDN_ASSETS = [
  'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js',
  'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.22.0/dist/tf-backend-wasm.min.js',
  'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.22.0/dist/tfjs-backend-wasm.wasm',
  'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.22.0/dist/tfjs-backend-wasm-simd.wasm',
  'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.22.0/dist/tfjs-backend-wasm-threaded-simd.wasm',
  'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-webgpu@4.22.0/dist/tf-backend-webgpu.min.js',
  'https://cdn.jsdelivr.net/npm/jszip@3.10.1/dist/jszip.min.js',
  'https://cdn.jsdelivr.net/npm/mp4-muxer@5.1.3/build/mp4-muxer.min.js'
];

const RUNTIME_CACHE_HOSTS = new Set([
  'cdn.jsdelivr.net'
]);

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE_NAME);
    await cache.addAll(CORE_ASSETS);
    await Promise.allSettled(
      OPTIONAL_CDN_ASSETS.map((url) =>
        fetch(url, { mode: 'cors' })
          .then((res) => (res && res.ok ? cache.put(url, res) : null))
          .catch(() => null)
      )
    );
  })());
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  if (url.protocol !== 'http:' && url.protocol !== 'https:') return;

  // Never intercept range requests or model downloads (handled by IndexedDB).
  if (req.headers.has('range')) return;
  if (url.pathname.endsWith('model.json') || url.pathname.endsWith('.bin')) return;

  const isSameOrigin = url.origin === self.location.origin;
  const isRuntimeCdn = RUNTIME_CACHE_HOSTS.has(url.hostname);
  if (!isSameOrigin && !isRuntimeCdn) return;

  if (isRuntimeCdn) {
    event.respondWith(
      caches.match(req).then((cached) => {
        if (cached) return cached;
        return fetch(req).then((res) => {
          if (res && (res.ok || res.type === 'opaque')) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
          }
          return res;
        });
      })
    );
    return;
  }

  // Network-first with cache fallback for same-origin app shell files.
  event.respondWith(
    fetch(req)
      .then((res) => {
        if (res && res.ok) {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
        }
        return res;
      })
      .catch(async () => {
        const exact = await caches.match(req);
        if (exact) return exact;
        if (
          req.mode === 'navigate' &&
          !url.pathname.endsWith('/') &&
          !url.pathname.split('/').pop().includes('.')
        ) {
          const withSlash = await caches.match(`${url.origin}${url.pathname}/`);
          if (withSlash) return withSlash;
        }
        return new Response('Offline — resource not cached.', {
          status: 503,
          statusText: 'Service Unavailable',
          headers: { 'Content-Type': 'text/plain; charset=utf-8' }
        });
      })
  );
});
