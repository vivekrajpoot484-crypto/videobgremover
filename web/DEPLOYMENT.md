# Cloudflare Pages Deployment — VideoBGRemover

## Architecture Summary

`web/` is a 100% static HTML, CSS, and ES-module JavaScript website:

- **No build step** required (`output directory: web`).
- **No Python inference server** or central GPU backend.
- **Zero video uploads**: all video decoding, AI matting, compositing, and export run locally in the visitor's browser.
- **Official RVM model**: the visitor downloads the official RVM MobileNetV3 TensorFlow.js INT8 model (`model.json` + `group1-shard1of1.bin`, ~4.16 MB) directly into IndexedDB on first use.

## Deploy to Cloudflare Pages

1. Push this repository to GitHub or GitLab.
2. Open the **Cloudflare Dashboard** -> **Workers & Pages** -> **Create** -> **Pages** -> **Connect to Git**.
3. Configure the build settings:
   - **Production branch**: `main` (or your default branch)
   - **Framework preset**: `None`
   - **Build command**: *(leave empty)*
   - **Build output directory**: `web`
4. Click **Save and Deploy**.

Alternatively, deploy directly from the CLI with Wrangler:

```sh
npx wrangler pages deploy web --project-name videobgremover
```

## Included Cloudflare Pages Configuration

- `web/_headers`: security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`) and cache policies for `/sw.js`, `/index.html`, `/app/index.html`, `/blog/*`, `/assets/*`, `/css/*`, and `/js/*`.
- `web/sw.js`: service worker caching the homepage, `/app/` editor, `/blog/` articles, and CDN dependencies for offline use after the first visit.
- `web/robots.txt` & `web/sitemap.xml`: crawler directives and sitemap for `/`, `/app/`, `/blog/`, and all tutorial pages.

## Route Structure

- `/` — Product homepage (`web/index.html`)
- `/app/` — Local AI Video Background Remover editor (`web/app/index.html`)
- `/blog/` — Tutorials & guides index (`web/blog/index.html`)
- `/blog/<article-slug>/` — Individual tutorial pages (`web/blog/<article-slug>/index.html`)

## Domain & Canonical URL Configuration

All canonical URLs, Open Graph URLs, JSON-LD metadata, `robots.txt`, and `sitemap.xml` are configured for the Cloudflare Pages production origin `https://videobgremover-silen.pages.dev`.

If you later attach a different custom domain (for example `https://your-domain.com`), update `https://videobgremover-silen.pages.dev` across:

1. `web/js/site-config.js` (`SITE_CONFIG.siteUrl`)
2. `web/robots.txt` (`Sitemap:`)
3. `web/sitemap.xml` (`<loc>` entries)
4. HTML `<link rel="canonical">`, `og:url`, `og:image`, `twitter:image`, and JSON-LD `@id`/`url`/`mainEntityOfPage` tags in:
   - `web/index.html`
   - `web/app/index.html`
   - `web/blog/index.html`
   - `web/blog/*/index.html`

Example one-line replacement in PowerShell from `web/`:

```powershell
Get-ChildItem -Recurse -Include *.html,*.xml,*.txt,site-config.js | ForEach-Object { (Get-Content $_.FullName -Raw).Replace('https://videobgremover-silen.pages.dev', 'https://your-domain.com') | Set-Content $_.FullName -NoNewline }
```

## Model Download Configuration

`web/js/config.js` configures the official RVM MobileNetV3 TensorFlow.js INT8 model sources (`PeterL1n/RobustVideoMatting`, `tfjs` branch) via CORS-enabled endpoints (`cdn.jsdelivr.net` with `raw.githubusercontent.com` fallback). Model weights are not bundled inside `web/` and are cached per visitor in IndexedDB (`VideoBGRemover` database).

## Custom Domain Setup

1. Open your project in **Cloudflare Dashboard** -> **Workers & Pages** -> **videobgremover** -> **Custom domains**.
2. Click **Set up a custom domain** and enter your domain (e.g., `videobgremover.your-domain.com`).
3. If your domain DNS is already managed by Cloudflare, Cloudflare creates the `CNAME` record automatically. Otherwise, create a `CNAME` record pointing to `<project>.pages.dev` at your DNS provider.
4. Wait for TLS certificate issuance (HTTPS is automatic and enables the offline service worker and WebCodecs APIs).

## Local Testing

Serve `web/` over HTTP on `localhost` (required for ES modules and Service Worker registration):

```sh
cd web
python -m http.server 8080
```

Then open `http://localhost:8080`.

## Licensing Requirements Before Public Deployment

Robust Video Matting is licensed under **GPL-3.0**. Because VideoBGRemover incorporates RVM integration code and is distributed/conveyed to users, keep `web/LICENSE`, `web/ATTRIBUTION.md`, and public access to the Corresponding Source repository available before public launch. See [ATTRIBUTION.md](ATTRIBUTION.md).
