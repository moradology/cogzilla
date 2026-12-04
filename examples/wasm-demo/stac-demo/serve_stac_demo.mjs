#!/usr/bin/env node
/**
 * Zero-Docker local STAC API + HTTP Range COG server for the Cogzilla WASM demo.
 *
 * Serves:
 *   - `examples/wasm-demo/` static files
 *   - `/cogs/*` with HTTP 206 Range, ETag, and browser CORS headers
 *   - `POST /stac/search` implementing STAC API `/search` over `items.json`
 *
 * Usage:
 *   python3 examples/wasm-demo/stac-demo/seed_stac_demo.py
 *   node examples/wasm-demo/stac-demo/serve_stac_demo.mjs --port 8090
 *   # Open http://127.0.0.1:8090/?demo=stac&preset=local-seeded
 */

import { createServer } from 'node:http';
import { createReadStream, existsSync, readFileSync, statSync } from 'node:fs';
import { extname, isAbsolute, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = fileURLToPath(new URL('.', import.meta.url));
const DEMO_DIR = resolve(__dirname, '..');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
  '.tif': 'image/tiff',
  '.css': 'text/css; charset=utf-8',
};

function parseArgs(argv) {
  const out = {
    port: 8090,
    cogsDir: join(__dirname, 'cogs'),
    itemsPath: join(__dirname, 'items.json'),
    pkgDir: null,
  };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === '--port' && argv[i + 1]) out.port = Number(argv[++i]);
    else if (argv[i] === '--cogs-dir' && argv[i + 1]) out.cogsDir = resolve(argv[++i]);
    else if (argv[i] === '--items' && argv[i + 1]) out.itemsPath = resolve(argv[++i]);
    else if (argv[i] === '--pkg' && argv[i + 1]) out.pkgDir = resolve(argv[++i]);
  }
  return out;
}

function bboxIntersects(a, b) {
  return a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];
}

function parseDatetimeFilter(dtStr) {
  if (!dtStr) return [null, null];
  const parts = String(dtStr).split('/');
  if (parts.length === 1) {
    const t = Date.parse(parts[0]);
    return [Number.isFinite(t) ? t : null, Number.isFinite(t) ? t : null];
  }
  const s = parts[0] && parts[0] !== '..' ? Date.parse(parts[0]) : null;
  const e = parts[1] && parts[1] !== '..' ? Date.parse(parts[1]) : null;
  return [Number.isFinite(s) ? s : null, Number.isFinite(e) ? e : null];
}

function resolveContainedFile(rootDir, rawSuffix) {
  let decoded;
  try {
    decoded = decodeURIComponent(rawSuffix);
  } catch {
    return null;
  }
  if (!decoded || decoded.startsWith('/') || decoded.startsWith('\\') || decoded.includes('\0')) {
    return null;
  }
  const full = resolve(rootDir, decoded);
  const rel = relative(rootDir, full);
  if (!rel || rel.startsWith('..') || isAbsolute(rel)) {
    return null;
  }
  if (!existsSync(full) || !statSync(full).isFile()) {
    return null;
  }
  return full;
}

function sendRange(req, res, filePath) {
  const st = statSync(filePath);
  const etag = `"${st.size}-${Math.floor(st.mtimeMs)}"`;
  const headers = {
    'Content-Type': MIME[extname(filePath)] || 'application/octet-stream',
    'Accept-Ranges': 'bytes',
    ETag: etag,
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, HEAD, OPTIONS',
    'Access-Control-Allow-Headers': 'Range, If-Match, If-None-Match',
    'Access-Control-Expose-Headers': 'Content-Range, Content-Length, Accept-Ranges, ETag',
  };
  if (req.method === 'OPTIONS') {
    res.writeHead(204, headers);
    res.end();
    return;
  }
  if (req.method === 'HEAD') {
    res.writeHead(200, { ...headers, 'Content-Length': String(st.size) });
    res.end();
    return;
  }
  const range = req.headers.range;
  if (range) {
    const m = /^bytes=(\d+)-(\d*)$/.exec(range);
    if (m) {
      const start = Number(m[1]);
      const end = m[2] ? Math.min(Number(m[2]), st.size - 1) : st.size - 1;
      if (start >= st.size || start > end) {
        res.writeHead(416, { ...headers, 'Content-Range': `bytes */${st.size}` });
        res.end();
        return;
      }
      res.writeHead(206, {
        ...headers,
        'Content-Range': `bytes ${start}-${end}/${st.size}`,
        'Content-Length': String(end - start + 1),
      });
      createReadStream(filePath, { start, end }).pipe(res);
      return;
    }
  }
  res.writeHead(200, { ...headers, 'Content-Length': String(st.size) });
  createReadStream(filePath).pipe(res);
}

export function searchStacCatalog(catalog, spec = {}) {
  const cols = Array.isArray(spec.collections) ? spec.collections : null;
  const bbox = Array.isArray(spec.bbox) && spec.bbox.length === 4 ? spec.bbox.map(Number) : null;
  const [dtStart, dtEnd] = parseDatetimeFilter(spec.datetime);
  const cloudLte = spec?.query?.['eo:cloud_cover']?.lte;
  const limit = Math.max(1, Math.min(100, Number(spec.limit) || 10));

  const filtered = catalog.features
    .filter((item) => {
      if (cols && !cols.includes(item.collection)) return false;
      if (bbox && item.bbox && !bboxIntersects(item.bbox, bbox)) return false;
      const t = Date.parse(item.properties?.datetime || '');
      if (dtStart !== null && t < dtStart) return false;
      if (dtEnd !== null && t > dtEnd) return false;
      if (cloudLte !== undefined && Number(item.properties?.['eo:cloud_cover']) > Number(cloudLte)) {
        return false;
      }
      return true;
    })
    .sort((a, b) => Date.parse(b.properties?.datetime || 0) - Date.parse(a.properties?.datetime || 0));
  const matched = filtered.slice(0, limit);

  return {
    type: 'FeatureCollection',
    numberMatched: filtered.length,
    numberReturned: matched.length,
    features: matched,
  };
}

function startCliServer() {
  const args = parseArgs(process.argv);
  if (!existsSync(args.itemsPath)) {
    console.error(`Missing ${args.itemsPath}. Run: uv run --no-project --python 3.12 --with rasterio --with numpy python examples/wasm-demo/stac-demo/seed_stac_demo.py`);
    process.exit(1);
  }
  const catalog = JSON.parse(readFileSync(args.itemsPath, 'utf-8'));

  const server = createServer((req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1');
    const p = url.pathname;

    // CORS preflight for /stac/search
    if (p === '/stac/search' && req.method === 'OPTIONS') {
      res.writeHead(204, {
        'Access-Control-Allow-Origin': '*',
        'Access-Control-Allow-Methods': 'POST, OPTIONS',
        'Access-Control-Allow-Headers': 'Content-Type, Accept',
      });
      res.end();
      return;
    }

    // Standard STAC API POST /stac/search
    if (p === '/stac/search' && req.method === 'POST') {
      let body = '';
      req.on('data', (c) => (body += c));
      req.on('end', () => {
        try {
          const spec = JSON.parse(body || '{}');
          const result = searchStacCatalog(catalog, spec);

          res.writeHead(200, {
            'Content-Type': 'application/geo+json; charset=utf-8',
            'Access-Control-Allow-Origin': '*',
          });
          res.end(JSON.stringify(result));
        } catch (err) {
          res.writeHead(400, { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*' });
          res.end(JSON.stringify({ error: String(err.message || err) }));
        }
      });
      return;
    }

    if (p.startsWith('/cogs/')) {
      const full = resolveContainedFile(args.cogsDir, p.slice('/cogs/'.length));
      if (full) {
        sendRange(req, res, full);
        return;
      }
      res.writeHead(404, { 'Access-Control-Allow-Origin': '*' });
      res.end('not found');
      return;
    }

    if (args.pkgDir && (p.startsWith('/pkg/') || p.startsWith('/pkg-scalar/'))) {
      const rel = p.replace(/^\/pkg(?:-scalar)?\//, '');
      const full = resolveContainedFile(args.pkgDir, rel);
      if (full) {
        sendRange(req, res, full);
        return;
      }
    }

    const relPath = p === '/' ? 'index.html' : p.replace(/^\/+/, '');
    const full = resolveContainedFile(DEMO_DIR, relPath);
    if (full) {
      sendRange(req, res, full);
      return;
    }

    res.writeHead(404);
    res.end('not found');
  });

  server.listen(args.port, '127.0.0.1', () => {
    console.log(`Cogzilla STAC WASM demo listening at http://127.0.0.1:${args.port}`);
    console.log(`  Public Earth Search: http://127.0.0.1:${args.port}/?demo=stac`);
    console.log(`  Local Seeded Demo:   http://127.0.0.1:${args.port}/?demo=stac&preset=local-seeded`);
  });
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  startCliServer();
}
