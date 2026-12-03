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
 *     --oracle-dir /tmp/cogzilla-wasm-chrome-oracles
 */

import { createServer } from 'node:http';
import { existsSync, mkdirSync, readFileSync, rmSync } from 'node:fs';
import { extname, join, resolve } from 'node:path';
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
    oracleDir: '/tmp/cogzilla-wasm-chrome-oracles',
    chrome: null,
    timeoutMs: 120_000,
  };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === '--pkg' && argv[i + 1]) out.pkg = resolve(argv[++i]);
    else if (argv[i] === '--oracle-dir' && argv[i + 1]) out.oracleDir = resolve(argv[++i]);
    else if (argv[i] === '--chrome' && argv[i + 1]) out.chrome = argv[++i];
    else if (argv[i] === '--timeout-ms' && argv[i + 1]) out.timeoutMs = Number(argv[++i]);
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

const args = parseArgs(process.argv);
const chromeBin = findChrome(args.chrome);
const manifest = JSON.parse(readFileSync(join(args.oracleDir, 'manifest.json'), 'utf8'));
const fileBySlug = new Map(manifest.map((m) => [m.slug, m.path]));

function serveRange(req, res, filePath) {
  const buf = readFileSync(filePath);
  const total = buf.byteLength;
  const h = { 'content-type': 'image/tiff', 'accept-ranges': 'bytes', etag: `"${total}"` };
  if (req.method === 'HEAD') { res.writeHead(200, { ...h, 'content-length': String(total) }); res.end(); return; }
  const range = req.headers.range;
  if (!range) { res.writeHead(200, { ...h, 'content-length': String(total) }); res.end(buf); return; }
  const m = /^bytes=(\d+)-(\d*)$/.exec(range);
  const start = Number(m[1]), end = m[2] ? Math.min(Number(m[2]), total - 1) : total - 1;
  if (start >= total) { res.writeHead(416, { ...h, 'content-range': `bytes */${total}` }); res.end(); return; }
  const slice = buf.subarray(start, end + 1);
  res.writeHead(206, { ...h, 'content-range': `bytes ${start}-${end}/${total}`, 'content-length': String(slice.byteLength) });
  res.end(slice);
}

const HTML = `<!doctype html><html><body><script type="module">
import initWasm, * as wasm from '/pkg/cogzilla_wasm.js';

function compareRgba(w, o) {
  const n = 256 * 256;
  let alphaMismatch = 0, bothOpaque = 0, sumAbs = 0, maxDiff = 0;
  for (let i = 0; i < n; i++) {
    const k = i * 4;
    const wa = w[k + 3] > 0, oa = o[k + 3] > 0;
    if (wa !== oa) { alphaMismatch++; continue; }
    if (wa && oa) {
      bothOpaque++;
      const dr = Math.abs(w[k] - o[k]), dg = Math.abs(w[k + 1] - o[k + 1]), db = Math.abs(w[k + 2] - o[k + 2]);
      sumAbs += dr + dg + db;
      const md = Math.max(dr, dg, db);
      if (md > maxDiff) maxDiff = md;
    }
  }
  return {
    bothOpaque,
    alphaMismatchPct: +((alphaMismatch / n) * 100).toFixed(3),
    rgbMae: bothOpaque ? +(sumAbs / (bothOpaque * 3)).toFixed(3) : 0,
    rgbMaxDiff: maxDiff,
  };
}

async function run() {
  await initWasm();
  const origin = location.origin;
  const manifest = await (await fetch('/oracles/manifest.json')).json();
  const failures = [];
  let cogsChecked = 0, tilesChecked = 0;

  for (const entry of manifest) {
    cogsChecked++;
    const cogUrl = origin + '/cog/' + entry.slug + '.tif';
    try {
      const info = await wasm.open_cog(cogUrl);
      const bDiff = Math.max(...[0, 1, 2, 3].map((i) => Math.abs((info.bounds?.[i] ?? NaN) - entry.meta.bounds[i])));
      if (bDiff > 0.01 || info.bands !== entry.meta.band_count || info.width !== entry.meta.width || info.height !== entry.meta.height) {
        failures.push({ kind: 'meta', key: entry.key, bDiff, wasm: info, oracle: entry.meta });
      }
      for (const t of entry.tiles) {
        tilesChecked++;
        const w = await wasm.render_tile_rgba(cogUrl, t.z, t.x, t.y, JSON.stringify(t.wasm_opts));
        const o = new Uint8Array(await (await fetch('/oracles/' + t.rgba_file)).arrayBuffer());
        const cmp = compareRgba(w, o);
        // Interior tiles must match within MAE <= 3.0; tiny edge wedges (narrow p2..p98 stretch) allow MAE <= 6.0
        const maeLimit = t.role === 'interior' ? 3.0 : 6.0;
        if (cmp.alphaMismatchPct > 1.0 || cmp.rgbMae > maeLimit) {
          failures.push({ kind: 'pixel', key: entry.key, role: t.role, resamp: t.resamp, cmp });
        }
      }
    } catch (e) {
      failures.push({ kind: 'error', key: entry.key, err: String(e?.message || e) });
    }
    wasm.clear_caches();
  }

  await fetch('/done', { method: 'POST', body: JSON.stringify({ cogsChecked, tilesChecked, failures }) });
}
run().catch((e) => fetch('/done', { method: 'POST', body: JSON.stringify({ fatal: String(e?.stack || e) }) }));
</script></body></html>`;

let resolveDone;
const donePromise = new Promise((r) => { resolveDone = r; });
const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://127.0.0.1');
  if (url.pathname === '/') { res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' }); res.end(HTML); return; }
  if (url.pathname === '/done') {
    let body = ''; req.on('data', (c) => { body += c; });
    req.on('end', () => { res.writeHead(200); res.end('ok'); resolveDone(JSON.parse(body)); });
    return;
  }
  if (url.pathname.startsWith('/pkg/')) {
    const p = join(args.pkg, url.pathname.slice(5));
    res.writeHead(200, { 'content-type': MIME[extname(p)] || 'application/octet-stream' });
    res.end(readFileSync(p));
    return;
  }
  if (url.pathname.startsWith('/oracles/')) {
    const p = join(args.oracleDir, url.pathname.slice(9));
    res.writeHead(200, { 'content-type': MIME[extname(p)] || 'application/octet-stream' });
    res.end(readFileSync(p));
    return;
  }
  if (url.pathname.startsWith('/cog/')) {
    const p = fileBySlug.get(url.pathname.slice(5).replace(/\.tif$/, ''));
    if (!p || !existsSync(p)) { res.writeHead(404); res.end(); return; }
    return serveRange(req, res, p);
  }
  res.writeHead(404); res.end();
});

await new Promise((r) => server.listen(0, '127.0.0.1', r));
const { port } = server.address();
const userDataDir = join(tmpdir(), `cogzilla-e2e-oracle-${Date.now()}`);
mkdirSync(userDataDir, { recursive: true });
const chrome = spawn(chromeBin, [
  '--headless=new', '--disable-gpu', '--no-sandbox', '--disable-dev-shm-usage',
  `--user-data-dir=${userDataDir}`, `http://127.0.0.1:${port}/`,
], { stdio: 'ignore' });
const timeout = setTimeout(() => { chrome.kill('SIGKILL'); server.close(); console.error('TIMEOUT'); process.exit(1); }, args.timeoutMs);
const result = await donePromise;
clearTimeout(timeout);
chrome.kill('SIGKILL');
server.close();
try { rmSync(userDataDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }); } catch {}

console.log(JSON.stringify(result, null, 2));
if (result.fatal || (result.failures && result.failures.length > 0)) {
  process.exit(1);
}
