#!/usr/bin/env node
/**
 * Real Headless Chrome E2E smoke test for the STAC-backed WASM mosaic demo (#1871).
 *
 * Verifies all acceptance criteria in a real browser against `examples/wasm-demo/index.html`:
 *  1. Observes live STAC API `POST /stac/search` metadata requests AND live browser COG
 *     `Range:` requests (`bytes=...`).
 *  2. Compares `first` vs `p25` on the seeded 4-scene June overlap, proving `p25` receives all
 *     4 overlapping scenes (including the 3 fully covered by `scene-2026-06-22`) and produces a
 *     clearly distinguishable rendered tile in WASM.
 *  3. Changing date range updates returned scene IDs and rendered mosaic output.
 *  4. Surfaces empty search results cleanly, ignores stale/canceled lookups on rapid filter
 *     changes, and reports unreachable COG assets clearly.
 *
 * Usage:
 *   node benches/wasm/e2e_wasm_stac_chrome.mjs --pkg /tmp/cogzilla-wasm-e2e-pkg
 */

import { createServer } from 'node:http';
import { existsSync, mkdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { extname, join, resolve } from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';

const __dirname = fileURLToPath(new URL('.', import.meta.url));
const REPO_ROOT = resolve(__dirname, '../..');
const DEMO_DIR = resolve(REPO_ROOT, 'examples/wasm-demo');
const SEED_SCRIPT = resolve(DEMO_DIR, 'stac-demo/seed_stac_demo.py');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
  '.tif': 'image/tiff',
};

function parseArgs(argv) {
  const out = {
    pkg: resolve('/tmp/cogzilla-wasm-e2e-pkg'),
    workDir: join(tmpdir(), `cogzilla-stac-e2e-${Date.now()}`),
    python: existsSync(resolve(REPO_ROOT, 'benches/.venv/bin/python'))
      ? resolve(REPO_ROOT, 'benches/.venv/bin/python')
      : existsSync('/Users/nathan/code/cogzilla/benches/.venv/bin/python')
        ? '/Users/nathan/code/cogzilla/benches/.venv/bin/python'
        : 'python3',
    chrome: process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    timeoutMs: 60_000,
    keepWorkDir: false,
  };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === '--pkg' && argv[i + 1]) out.pkg = resolve(argv[++i]);
    else if (argv[i] === '--work-dir' && argv[i + 1]) {
      out.workDir = resolve(argv[++i]);
      out.keepWorkDir = true;
    } else if (argv[i] === '--python' && argv[i + 1]) out.python = argv[++i];
    else if (argv[i] === '--chrome' && argv[i + 1]) out.chrome = argv[++i];
    else if (argv[i] === '--timeout-ms' && argv[i + 1]) out.timeoutMs = Number(argv[++i]);
  }
  return out;
}

const args = parseArgs(process.argv);
const cogsDir = join(args.workDir, 'cogs');
const itemsPath = join(args.workDir, 'items.json');
mkdirSync(cogsDir, { recursive: true });

// 1. Seed the 5 overlapping GDAL COG scenes + items.json via seed_stac_demo.py
const seedProc = spawnSync(
  args.python,
  [SEED_SCRIPT, '--cogs-dir', cogsDir, '--items-out', itemsPath],
  { encoding: 'utf-8' },
);
if (seedProc.status !== 0) {
  console.error('Failed to generate seeded STAC demo:', seedProc.stderr || seedProc.stdout);
  process.exit(1);
}
const catalog = JSON.parse(readFileSync(itemsPath, 'utf-8'));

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

const observed = {
  searchCalls: 0,
  searchQueries: [],
  cogRangeRequests: new Map(),
};
let injectCatalogDelayMs = 0;

function sendRange(req, res, filePath) {
  const buf = readFileSync(filePath);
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
  const range = req.headers.range;
  if (range) {
    const m = /^bytes=(\d+)-(\d*)$/.exec(range);
    if (m) {
      const start = Number(m[1]);
      const end = m[2] ? Math.min(Number(m[2]), buf.length - 1) : buf.length - 1;
      if (start >= buf.length || start > end) {
        res.writeHead(416, { ...headers, 'Content-Range': `bytes */${buf.length}` });
        res.end();
        return;
      }
      const slice = buf.subarray(start, end + 1);
      res.writeHead(206, {
        ...headers,
        'Content-Range': `bytes ${start}-${end}/${buf.length}`,
        'Content-Length': String(slice.length),
      });
      res.end(slice);
      return;
    }
  }
  res.writeHead(200, { ...headers, 'Content-Length': String(buf.length) });
  res.end(buf);
}

// Injected E2E driver script appended to index.html ONLY during this smoke test.
const E2E_DRIVER_SCRIPT = `
<script type="module">
const pageErrors = [];
window.addEventListener('error', (e) => pageErrors.push('error: ' + (e.message || e.error)));
window.addEventListener('unhandledrejection', (e) => pageErrors.push('rejection: ' + (e.reason?.stack || e.reason)));
function assert(cond, msg) {
  if (!cond) throw new Error('E2E ASSERT FAILED: ' + msg);
}
function lonLatToTile(z, lon, lat) {
  const n = 1 << z;
  const x = Math.floor(((lon + 180) / 360) * n);
  const rad = (lat * Math.PI) / 180;
  const y = Math.floor(((1 - Math.log(Math.tan(rad) + 1 / Math.cos(rad)) / Math.PI) / 2) * n);
  return [z, x, y];
}
async function waitForDemoReady(timeoutMs = 20000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    if (pageErrors.length > 0) {
      throw new Error('Page error during init: ' + pageErrors.join(' | '));
    }
    if (window.__cogzillaDemo && window.__cogzillaDemo.getLastCatalogState().status !== 'idle') {
      return window.__cogzillaDemo;
    }
    await new Promise(r => setTimeout(r, 40));
  }
  throw new Error('Timed out waiting for initial STAC demo load (hasApi=' + Boolean(window.__cogzillaDemo) + ')');
}
async function runSmoke() {
  const api = await waitForDemoReady();
  const report = {};
  // Center of [-122.6, 47.4, -122.0, 47.8] -> (-122.3, 47.6)
  const [tz, tx, ty] = lonLatToTile(10, -122.3, 47.6);
  const c = (128 * 256 + 128) * 4;

  // 1. Initial load: June 2026, compositing='first' -> newest scene-2026-06-22 (bright white 240,240,240)
  const stFirst = api.getLastCatalogState();
  assert(stFirst.status === 'ready', 'initial first status ready, got ' + JSON.stringify(stFirst));
  assert(stFirst.scenes[0].id === 'scene-2026-06-22', 'first scene must be newest 06-22, got ' + stFirst.scenes.map(s => s.id));
  const tileFirst = await api.renderCurrentTileRgba(tz, tx, ty);
  const rgbaFirst = new Uint8Array(tileFirst.buffer);
  const rgbFirst = [rgbaFirst[c], rgbaFirst[c + 1], rgbaFirst[c + 2], rgbaFirst[c + 3]];
  assert(rgbFirst[3] === 255, 'first tile center opaque, got ' + rgbFirst.join(','));
  assert(
    Math.abs(rgbFirst[0] - 240) <= 2 && Math.abs(rgbFirst[1] - 240) <= 2 && Math.abs(rgbFirst[2] - 240) <= 2,
    'first expected ~(240,240,240), got ' + rgbFirst.join(',')
  );
  report.first = { tile: [tz, tx, ty], scenes: stFirst.scenes.map(s => s.id), centerRgba: rgbFirst };

  // 2. Switch compositing to p25 -> must receive ALL 4 June scenes and produce a clearly distinguishable RGB output
  document.getElementById('stac-comp').value = 'p25';
  const stP25 = await api.runStacSearch({ fitView: false });
  assert(stP25.status === 'ready', 'p25 status ready');
  assert(
    stP25.scenes.length === 4,
    'p25 must receive all 4 overlapping June scenes, got ' + stP25.scenes.length + ': ' + stP25.scenes.map(s => s.id)
  );
  const tileP25 = await api.renderCurrentTileRgba(tz, tx, ty);
  const rgbaP25 = new Uint8Array(tileP25.buffer);
  const rgbP25 = [rgbaP25[c], rgbaP25[c + 1], rgbaP25[c + 2], rgbaP25[c + 3]];
  assert(rgbP25[3] === 255, 'p25 tile center opaque');
  const maxChannelDiff = Math.max(
    Math.abs(rgbFirst[0] - rgbP25[0]),
    Math.abs(rgbFirst[1] - rgbP25[1]),
    Math.abs(rgbFirst[2] - rgbP25[2]),
  );
  assert(maxChannelDiff >= 80, 'p25 must be clearly distinguishable from first: first=' + rgbFirst + ' p25=' + rgbP25);
  // Exact 4-scene type-7 25th percentile over (20,40,200), (40,180,60), (220,180,30), (240,240,240):
  // R: 20 + 0.75*(40-20) = 35, G: 40 + 0.75*(180-40) = 145, B: 30 + 0.75*(60-30) = 52.5 -> ~52..53.
  assert(
    Math.abs(rgbP25[0] - 35) <= 2 && Math.abs(rgbP25[1] - 145) <= 2 && Math.abs(rgbP25[2] - 52) <= 2,
    'p25 must match exact 4-scene percentile ~(35,145,52), got ' + rgbP25.join(',')
  );
  report.p25 = { scenes: stP25.scenes.map(s => s.id), centerRgba: rgbP25, maxChannelDiff };

  // 3. Narrow date range (2026-06-01..2026-06-10) with first -> newest is scene-2026-06-08 (green 40,180,60)
  document.getElementById('stac-comp').value = 'first';
  document.getElementById('stac-end').value = '2026-06-10';
  const stJuneEarly = await api.runStacSearch({ fitView: false });
  assert(stJuneEarly.status === 'ready', 'early june ready');
  assert(stJuneEarly.scenes[0].id === 'scene-2026-06-08', 'expected 06-08, got ' + stJuneEarly.scenes.map(s => s.id));
  const tileEarly = await api.renderCurrentTileRgba(tz, tx, ty);
  const rgbaEarly = new Uint8Array(tileEarly.buffer);
  const rgbEarly = [rgbaEarly[c], rgbaEarly[c + 1], rgbaEarly[c + 2], rgbaEarly[c + 3]];
  assert(
    Math.abs(rgbEarly[0] - 40) <= 2 && Math.abs(rgbEarly[1] - 180) <= 2 && Math.abs(rgbEarly[2] - 60) <= 2,
    'early june expected green ~(40,180,60), got ' + rgbEarly.join(',')
  );
  report.dateFiltered = { scenes: stJuneEarly.scenes.map(s => s.id), centerRgba: rgbEarly };

  // 4. Empty area -> surfaces clear empty feedback and clears layer
  document.getElementById('stac-bbox').value = '-120.5,45.0,-120.0,45.5';
  const stEmpty = await api.runStacSearch({ fitView: false });
  assert(stEmpty.status === 'empty' && stEmpty.scenes.length === 0, 'empty area must return status=empty');
  assert(/0 scenes/i.test(document.getElementById('stac-summary').textContent), 'UI must show 0 scenes summary');
  report.empty = { status: stEmpty.status, summary: document.getElementById('stac-summary').textContent };

  // 5. Rapid filter change: slow lookup A (full June) immediately superseded by fast lookup B (early June)
  document.getElementById('stac-bbox').value = '-122.6,47.4,-122.0,47.8';
  document.getElementById('stac-end').value = '2026-06-30';
  await fetch('/control/delay/300');
  const slowPromise = api.runStacSearch({ fitView: false });
  await new Promise(r => setTimeout(r, 25));
  await fetch('/control/delay/0');
  document.getElementById('stac-end').value = '2026-06-10';
  const fastPromise = api.runStacSearch({ fitView: false });
  await Promise.all([slowPromise, fastPromise]);
  await new Promise(r => setTimeout(r, 350));
  const stFinal = api.getLastCatalogState();
  assert(
    stFinal.status === 'ready' && stFinal.scenes[0].id === 'scene-2026-06-08',
    'stale slow lookup must NOT overwrite newer fast lookup; got ' + JSON.stringify(stFinal)
  );
  report.staleGuard = { finalFirstScene: stFinal.scenes[0].id };

  // 6. Unreachable asset -> surfaces clear asset_error feedback without crashing
  document.getElementById('stac-asset').value = 'broken';
  const stBroken = await api.runStacSearch({ fitView: false });
  assert(stBroken.status === 'asset_error', 'broken asset must report asset_error, got ' + JSON.stringify(stBroken));
  assert(/Asset unreadable/i.test(stBroken.error || ''), 'error must explain unreadable asset');
  report.unreachableAsset = { status: stBroken.status, error: stBroken.error };

  await fetch('/e2e-done', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ok: true, report }),
  });
}

runSmoke().catch(async (err) => {
  await fetch('/e2e-done', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ok: false, error: String(err?.stack || err) }),
  });
});
</script>`;

let doneResolve;
const donePromise = new Promise((r) => { doneResolve = r; });

const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://127.0.0.1');
  const p = url.pathname;

  if (p === '/e2e-done' && req.method === 'POST') {
    let body = '';
    req.on('data', (c) => (body += c));
    req.on('end', () => {
      res.writeHead(200);
      res.end('ok');
      doneResolve(JSON.parse(body));
    });
    return;
  }

  if (p.startsWith('/control/delay/')) {
    injectCatalogDelayMs = Number(p.split('/').pop()) || 0;
    res.writeHead(200);
    res.end('ok');
    return;
  }

  if (p === '/stac/search' && req.method === 'POST') {
    let body = '';
    req.on('data', (c) => (body += c));
    req.on('end', () => {
      observed.searchCalls += 1;
      const spec = JSON.parse(body || '{}');
      const cols = Array.isArray(spec.collections) ? spec.collections : null;
      const bbox = Array.isArray(spec.bbox) && spec.bbox.length === 4 ? spec.bbox.map(Number) : null;
      const [dtStart, dtEnd] = parseDatetimeFilter(spec.datetime);
      const limit = Math.max(1, Math.min(100, Number(spec.limit) || 10));

      const matched = catalog.features
        .filter((item) => {
          if (cols && !cols.includes(item.collection)) return false;
          if (bbox && item.bbox && !bboxIntersects(item.bbox, bbox)) return false;
          const t = Date.parse(item.properties?.datetime || '');
          if (dtStart !== null && t < dtStart) return false;
          if (dtEnd !== null && t > dtEnd) return false;
          return true;
        })
        .sort((a, b) => Date.parse(b.properties?.datetime || 0) - Date.parse(a.properties?.datetime || 0))
        .slice(0, limit);

      observed.searchQueries.push({
        datetime: spec.datetime || null,
        bbox,
        returnedIds: matched.map((m) => m.id),
      });

      const delay = injectCatalogDelayMs;
      setTimeout(() => {
        if (res.writableEnded) return;
        res.writeHead(200, { 'Content-Type': 'application/geo+json; charset=utf-8' });
        res.end(
          JSON.stringify({
            type: 'FeatureCollection',
            numberMatched: matched.length,
            numberReturned: matched.length,
            features: matched,
          }),
        );
      }, delay);
    });
    return;
  }

  if (p.startsWith('/cogs/')) {
    const name = p.slice('/cogs/'.length);
    const full = join(cogsDir, name);
    if (existsSync(full)) {
      if (req.headers.range) {
        observed.cogRangeRequests.set(name, (observed.cogRangeRequests.get(name) || 0) + 1);
      }
      sendRange(req, res, full);
      return;
    }
    res.writeHead(404);
    res.end('not found');
    return;
  }

  if (p.startsWith('/pkg/') || p.startsWith('/pkg-scalar/')) {
    const rel = p.replace(/^\/pkg(?:-scalar)?\//, '');
    const full = join(args.pkg, rel);
    if (existsSync(full)) {
      sendRange(req, res, full);
      return;
    }
  }

  if (p === '/' || p === '/index.html') {
    const html = readFileSync(join(DEMO_DIR, 'index.html'), 'utf-8')
      .replace('</body>', E2E_DRIVER_SCRIPT + '\n</body>');
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(html);
    return;
  }

  const demoFile = resolve(DEMO_DIR, p.replace(/^\/+/, ''));
  if (demoFile.startsWith(DEMO_DIR) && existsSync(demoFile) && statSync(demoFile).isFile()) {
    sendRange(req, res, demoFile);
    return;
  }

  res.writeHead(404);
  res.end('not found');
});

await new Promise((r) => server.listen(0, '127.0.0.1', r));
const { port } = server.address();
const profileDir = join(tmpdir(), `cogzilla-stac-chrome-${Date.now()}`);
mkdirSync(profileDir, { recursive: true });

const chromeArgs = [
  '--headless=new',
  '--use-gl=angle',
  '--use-angle=swiftshader',
  '--enable-unsafe-swiftshader',
  ...(process.env.CI === 'true' ? ['--no-sandbox'] : []),
  `--user-data-dir=${profileDir}`,
  `http://127.0.0.1:${port}/?demo=stac&preset=local-seeded`,
];
const chrome = spawn(args.chrome, chromeArgs, { stdio: ['ignore', 'pipe', 'pipe'] });

let stderr = '';
chrome.stderr.on('data', (d) => { stderr += d.toString(); });

const timer = setTimeout(() => {
  doneResolve({ ok: false, error: `TIMEOUT after ${args.timeoutMs}ms\n${stderr.slice(-1000)}` });
}, args.timeoutMs);

const result = await donePromise;
clearTimeout(timer);
chrome.kill('SIGTERM');
server.close();
try { rmSync(profileDir, { recursive: true, force: true }); } catch {}
if (!args.keepWorkDir) {
  try { rmSync(args.workDir, { recursive: true, force: true }); } catch {}
}

// Verify server-side network telemetry (STAC /search + COG Range requests for all 4 June scenes)
const rangeSummary = Object.fromEntries(observed.cogRangeRequests.entries());
const telemetryErrors = [];
if (observed.searchCalls < 5) {
  telemetryErrors.push(`expected >= 5 /stac/search calls, saw ${observed.searchCalls}`);
}
for (const scene of ['scene-2026-06-01.tif', 'scene-2026-06-08.tif', 'scene-2026-06-15.tif', 'scene-2026-06-22.tif']) {
  if (!observed.cogRangeRequests.get(scene)) {
    telemetryErrors.push(`missing browser HTTP Range request for ${scene}`);
  }
}

console.log(JSON.stringify({
  ...result,
  networkObserved: {
    searchCalls: observed.searchCalls,
    searchQueries: observed.searchQueries,
    cogRangeRequests: rangeSummary,
  },
  telemetryErrors,
}, null, 2));

if (!result.ok || telemetryErrors.length > 0) {
  process.exit(1);
}
