#!/usr/bin/env node
/**
 * Real Headless Chrome E2E oracle gate for `cogzilla-wasm` vs GDAL / PROJ / rio-tiler.
 *
 * First generate ground-truth oracles:
 *   benches/.venv/bin/python benches/wasm/gen_wasm_chrome_oracles.py \
 *     --fixtures-dir benches/fixtures --out-dir /tmp/cogzilla-wasm-chrome-oracles
 *
 * Then run against a built `cogzilla-wasm` web package:
 *   node benches/wasm/e2e_wasm_chrome_oracle.mjs \
 *     --pkg /path/to/pkg \
 *     --oracle-dir /tmp/cogzilla-wasm-chrome-oracles \
 *     --fixtures-dir benches/fixtures
 */

import { createServer } from 'node:http';
import { existsSync, mkdirSync, readFileSync, rmSync } from 'node:fs';
import { dirname, extname, join, resolve, sep } from 'node:path';
import { spawn } from 'node:child_process';
import { tmpdir } from 'node:os';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.tif': 'image/tiff',
  '.json': 'application/json',
  '.rgba': 'application/octet-stream',
};

function parseArgs(argv) {
  const out = {
    pkg: resolve('examples/wasm-demo/pkg'),
    oracleDir: resolve('/tmp/cogzilla-wasm-chrome-oracles'),
    fixturesDir: null,
    chrome: null,
    timeoutMs: 120_000,
  };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === '--pkg' && argv[i + 1]) out.pkg = resolve(argv[++i]);
    else if (argv[i] === '--oracle-dir' && argv[i + 1]) out.oracleDir = resolve(argv[++i]);
    else if (argv[i] === '--fixtures-dir' && argv[i + 1]) out.fixturesDir = resolve(argv[++i]);
    else if (argv[i] === '--chrome' && argv[i + 1]) out.chrome = argv[++i];
    else if (argv[i] === '--timeout-ms' && argv[i + 1]) out.timeoutMs = Number(argv[++i]);
  }
  if (!Number.isFinite(out.timeoutMs) || out.timeoutMs <= 0) {
    throw new Error(`Invalid --timeout-ms: ${out.timeoutMs}`);
  }
  return out;
}

function findChrome(override) {
  const candidates = [
    override,
    process.env.CHROME_BIN,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ].filter(Boolean);
  for (const c of candidates) if (existsSync(c)) return c;
  throw new Error('Could not find Chrome/Chromium binary. Pass --chrome /path/to/chrome.');
}

function isWithinRoot(candidatePath, rootDir) {
  const r = resolve(rootDir);
  const p = resolve(candidatePath);
  return p === r || p.startsWith(r.endsWith(sep) ? r : r + sep);
}

function safeResolveUnder(rootDir, relPath) {
  let decoded;
  try {
    decoded = decodeURIComponent(relPath);
  } catch {
    return null;
  }
  if (decoded.includes('\0')) return null;
  const target = resolve(rootDir, decoded);
  return isWithinRoot(target, rootDir) ? target : null;
}

function commonParentDir(paths) {
  if (!paths.length) return null;
  const split = paths.map((p) => resolve(p).split(sep));
  const minLen = Math.min(...split.map((a) => a.length));
  const common = [];
  for (let i = 0; i < minLen; i++) {
    const seg = split[0][i];
    if (split.every((a) => a[i] === seg)) common.push(seg);
    else break;
  }
  if (!common.length) return sep;
  const joined = common.join(sep) || sep;
  return joined === resolve(paths[0]) ? dirname(joined) : joined;
}

function parseByteRange(rangeHeader, total) {
  const suf = /^bytes=-(\d+)$/.exec(rangeHeader);
  if (suf) {
    const n = Number(suf[1]);
    if (!Number.isSafeInteger(n) || n <= 0 || total === 0) return null;
    const start = Math.max(0, total - n);
    return { start, end: total - 1 };
  }
  const m = /^bytes=(\d+)-(\d*)$/.exec(rangeHeader);
  if (!m) return null;
  const start = Number(m[1]);
  const end = m[2] ? Math.min(Number(m[2]), total - 1) : total - 1;
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end)) return null;
  if (start >= total || start > end) return null;
  return { start, end };
}

const args = parseArgs(process.argv);
const chromeBin = findChrome(args.chrome);
const manifestPath = join(args.oracleDir, 'manifest.json');
if (!existsSync(manifestPath)) {
  console.error(`ERROR: manifest not found at ${manifestPath}`);
  process.exit(1);
}
const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'));
if (!Array.isArray(manifest) || manifest.length === 0) {
  console.error('ERROR: COG oracle manifest is empty');
  process.exit(1);
}
const expectedTiles = manifest.reduce((acc, m) => acc + (Array.isArray(m.tiles) ? m.tiles.length : 0), 0);
if (expectedTiles === 0) {
  console.error('ERROR: COG oracle manifest contains 0 tiles');
  process.exit(1);
}

const allowedFixtureRoot = args.fixturesDir
  ? resolve(args.fixturesDir)
  : commonParentDir(manifest.map((m) => m.path));
const fileBySlug = new Map();
for (const entry of manifest) {
  const resolvedPath = resolve(entry.path);
  if (!allowedFixtureRoot || !isWithinRoot(resolvedPath, allowedFixtureRoot)) {
    console.error(`ERROR: manifest fixture path escapes allowed root (${allowedFixtureRoot}): ${entry.path}`);
    process.exit(1);
  }
  fileBySlug.set(entry.slug, resolvedPath);
}

function readFileOrReplyError(res, filePath) {
  try {
    return readFileSync(filePath);
  } catch (err) {
    const status = err && err.code === 'ENOENT' ? 404 : 500;
    res.writeHead(status, { 'content-type': 'text/plain; charset=utf-8' });
    res.end(status === 404 ? 'Not Found' : 'Internal Server Error');
    return null;
  }
}

function serveRange(req, res, filePath) {
  const buf = readFileOrReplyError(res, filePath);
  if (!buf) return;
  const total = buf.byteLength;
  const h = { 'content-type': 'image/tiff', 'accept-ranges': 'bytes', etag: `"${total}"` };
  if (req.method === 'HEAD') {
    res.writeHead(200, { ...h, 'content-length': String(total) });
    res.end();
    return;
  }
  const range = req.headers.range;
  if (!range) {
    res.writeHead(200, { ...h, 'content-length': String(total) });
    res.end(buf);
    return;
  }
  const parsed = parseByteRange(range, total);
  if (!parsed) {
    res.writeHead(416, { ...h, 'content-range': `bytes */${total}` });
    res.end();
    return;
  }
  const slice = buf.subarray(parsed.start, parsed.end + 1);
  res.writeHead(206, {
    ...h,
    'content-range': `bytes ${parsed.start}-${parsed.end}/${total}`,
    'content-length': String(slice.byteLength),
  });
  res.end(slice);
}

const HTML = `<!doctype html><html><body><script type="module">
import initWasm, * as wasm from '/pkg/cogzilla_wasm.js';

const EXPECTED_BYTES = 256 * 256 * 4;

function compareRgba(w, o) {
  if (!w || !o || w.length !== EXPECTED_BYTES || o.length !== EXPECTED_BYTES) {
    return {
      lengthMismatch: true,
      wLen: w ? w.length : -1,
      oLen: o ? o.length : -1,
    };
  }
  const n = 256 * 256;
  let oracleOpaque = 0, wasmOpaque = 0, bothOpaque = 0;
  let alphaDiffCount = 0, alphaSumAbs = 0, alphaMaxDiff = 0;
  let rgbSumAbs = 0, rgbMaxDiff = 0;
  for (let i = 0; i < n; i++) {
    const k = i * 4;
    const waVal = w[k + 3], oaVal = o[k + 3];
    const wa = waVal > 0, oa = oaVal > 0;
    if (oa) oracleOpaque++;
    if (wa) wasmOpaque++;
    const da = Math.abs(waVal - oaVal);
    if (da > 0) {
      alphaDiffCount++;
      alphaSumAbs += da;
      if (da > alphaMaxDiff) alphaMaxDiff = da;
    }
    if (wa && oa) {
      bothOpaque++;
      const dr = Math.abs(w[k] - o[k]);
      const dg = Math.abs(w[k + 1] - o[k + 1]);
      const db = Math.abs(w[k + 2] - o[k + 2]);
      rgbSumAbs += dr + dg + db;
      const md = Math.max(dr, dg, db);
      if (md > rgbMaxDiff) rgbMaxDiff = md;
    }
  }
  const coverageLossPct = oracleOpaque > 0
    ? +(((oracleOpaque - bothOpaque) / oracleOpaque) * 100).toFixed(3)
    : (wasmOpaque > 0 ? 100 : 0);
  return {
    lengthMismatch: false,
    oracleOpaque,
    wasmOpaque,
    bothOpaque,
    coverageLossPct,
    alphaDiffCount,
    alphaMismatchPct: +((alphaDiffCount / n) * 100).toFixed(3),
    alphaMae: +(alphaSumAbs / n).toFixed(3),
    alphaMaxDiff,
    rgbMae: bothOpaque ? +(rgbSumAbs / (bothOpaque * 3)).toFixed(3) : 0,
    rgbMaxDiff,
  };
}

async function fetchChecked(url) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error('HTTP ' + resp.status + ' fetching ' + url);
  }
  return resp;
}

async function run() {
  await initWasm();
  const origin = location.origin;
  const manifest = await (await fetchChecked('/oracles/manifest.json')).json();
  if (!Array.isArray(manifest) || manifest.length === 0) {
    throw new Error('Empty manifest received by browser');
  }
  const failures = [];
  let cogsChecked = 0, tilesChecked = 0;
  const expectedTiles = manifest.reduce((acc, m) => acc + (Array.isArray(m.tiles) ? m.tiles.length : 0), 0);

  for (const entry of manifest) {
    cogsChecked++;
    const cogUrl = origin + '/cog/' + entry.slug + '.tif';
    try {
      const info = await wasm.open_cog(cogUrl);
      const validBounds = Array.isArray(info.bounds)
        && info.bounds.length === 4
        && info.bounds.every((v) => typeof v === 'number' && Number.isFinite(v));
      const bDiff = validBounds
        ? Math.max(...[0, 1, 2, 3].map((i) => Math.abs(info.bounds[i] - entry.meta.bounds[i])))
        : NaN;
      if (
        !validBounds
        || !Number.isFinite(bDiff)
        || bDiff > 0.01
        || info.bands !== entry.meta.band_count
        || info.width !== entry.meta.width
        || info.height !== entry.meta.height
      ) {
        failures.push({ kind: 'meta', key: entry.key, bDiff, wasm: info, oracle: entry.meta });
      }
      for (const t of entry.tiles) {
        tilesChecked++;
        const w = await wasm.render_tile_rgba(cogUrl, t.z, t.x, t.y, JSON.stringify(t.wasm_opts));
        const o = new Uint8Array(await (await fetchChecked('/oracles/' + t.rgba_file)).arrayBuffer());
        const cmp = compareRgba(w, o);
        if (cmp.lengthMismatch) {
          failures.push({ kind: 'length', key: entry.key, role: t.role, resamp: t.resamp, cmp });
          continue;
        }
        if (cmp.oracleOpaque > 0 && cmp.bothOpaque === 0) {
          failures.push({ kind: 'empty_overlap', key: entry.key, role: t.role, resamp: t.resamp, cmp });
          continue;
        }

        if (t.exact) {
          if (cmp.rgbMaxDiff > 0 || cmp.alphaMaxDiff > 0 || cmp.alphaDiffCount > 0 || cmp.coverageLossPct > 0) {
            failures.push({ kind: 'pixel_exact', key: entry.key, role: t.role, resamp: t.resamp, cmp });
          }
        } else {
          const isEdge = t.role === 'edge';
          const maeLimit = isEdge ? 2.5 : 1.5;
          const maxDiffLimit = 64;
          const covLossLimit = isEdge ? 25.0 : 1.5;
          const alphaPctLimit = isEdge ? 1.0 : 0.6;
          const alphaMaeLimit = isEdge ? 2.0 : 1.5;
          if (
            cmp.coverageLossPct > covLossLimit
            || cmp.alphaMismatchPct > alphaPctLimit
            || cmp.alphaMae > alphaMaeLimit
            || cmp.rgbMae > maeLimit
            || cmp.rgbMaxDiff > maxDiffLimit
          ) {
            failures.push({ kind: 'pixel', key: entry.key, role: t.role, resamp: t.resamp, cmp });
          }
        }
      }
    } catch (e) {
      failures.push({ kind: 'error', key: entry.key, err: String(e?.message || e) });
    }
    wasm.clear_caches();
  }

  if (cogsChecked !== manifest.length || tilesChecked === 0 || tilesChecked !== expectedTiles) {
    failures.push({
      kind: 'count_mismatch',
      cogsChecked,
      expectedCogs: manifest.length,
      tilesChecked,
      expectedTiles,
    });
  }

  await fetch('/done', { method: 'POST', body: JSON.stringify({ cogsChecked, tilesChecked, expectedTiles, failures }) });
}
run().catch((e) => fetch('/done', { method: 'POST', body: JSON.stringify({ fatal: String(e?.stack || e) }) }));
</script></body></html>`;

let settled = false;
let resolveDone;
const donePromise = new Promise((r) => { resolveDone = r; });
function settle(payload) {
  if (!settled) {
    settled = true;
    resolveDone(payload);
  }
}

const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://127.0.0.1');
  if (url.pathname === '/') {
    res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
    res.end(HTML);
    return;
  }
  if (url.pathname === '/done') {
    let body = '';
    req.on('data', (c) => { body += c; });
    req.on('end', () => {
      res.writeHead(200);
      res.end('ok');
      try {
        settle(JSON.parse(body));
      } catch (e) {
        settle({ fatal: `Malformed /done JSON: ${e?.message || e}` });
      }
    });
    return;
  }
  if (url.pathname.startsWith('/pkg/')) {
    const p = safeResolveUnder(args.pkg, url.pathname.slice(5));
    if (!p) { res.writeHead(403); res.end('Forbidden'); return; }
    const buf = readFileOrReplyError(res, p);
    if (!buf) return;
    res.writeHead(200, { 'content-type': MIME[extname(p)] || 'application/octet-stream' });
    res.end(buf);
    return;
  }
  if (url.pathname.startsWith('/oracles/')) {
    const p = safeResolveUnder(args.oracleDir, url.pathname.slice(9));
    if (!p) { res.writeHead(403); res.end('Forbidden'); return; }
    const buf = readFileOrReplyError(res, p);
    if (!buf) return;
    res.writeHead(200, { 'content-type': MIME[extname(p)] || 'application/octet-stream' });
    res.end(buf);
    return;
  }
  if (url.pathname.startsWith('/cog/')) {
    const slug = url.pathname.slice(5).replace(/\.tif$/, '');
    const p = fileBySlug.get(slug);
    if (!p || !isWithinRoot(p, allowedFixtureRoot) || !existsSync(p)) {
      res.writeHead(404);
      res.end('Not Found');
      return;
    }
    return serveRange(req, res, p);
  }
  res.writeHead(404);
  res.end('Not Found');
});

await new Promise((r) => server.listen(0, '127.0.0.1', r));
const { port } = server.address();
const userDataDir = join(tmpdir(), `cogzilla-e2e-oracle-${process.pid}-${Date.now()}`);
mkdirSync(userDataDir, { recursive: true });

let chrome = null;
let timeout = null;
let cleanedUp = false;
function cleanup() {
  if (cleanedUp) return;
  cleanedUp = true;
  if (timeout) clearTimeout(timeout);
  if (chrome && chrome.exitCode === null && !chrome.killed) {
    try { chrome.kill('SIGKILL'); } catch {}
  }
  try { server.close(); } catch {}
  try { rmSync(userDataDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }); } catch {}
}

process.on('SIGINT', () => { cleanup(); process.exit(130); });
process.on('SIGTERM', () => { cleanup(); process.exit(143); });

chrome = spawn(chromeBin, [
  '--headless=new', '--disable-gpu', '--no-sandbox', '--disable-dev-shm-usage',
  `--user-data-dir=${userDataDir}`, `http://127.0.0.1:${port}/`,
], { stdio: 'ignore' });

chrome.on('error', (err) => {
  settle({ fatal: `Chrome spawn error: ${err?.message || err}` });
});
chrome.on('exit', (code, signal) => {
  if (!settled) {
    settle({ fatal: `Chrome exited early before /done (code=${code}, signal=${signal})` });
  }
});

timeout = setTimeout(() => {
  settle({ fatal: `TIMEOUT after ${args.timeoutMs}ms` });
}, args.timeoutMs);

const result = await donePromise;
cleanup();

console.log(JSON.stringify(result, null, 2));
if (
  result.fatal
  || (result.failures && result.failures.length > 0)
  || result.cogsChecked !== manifest.length
  || !result.tilesChecked
  || result.tilesChecked !== expectedTiles
) {
  process.exit(1);
}
