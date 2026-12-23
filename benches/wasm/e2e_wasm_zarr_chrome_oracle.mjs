#!/usr/bin/env node
/**
 * Real Headless Chrome E2E oracle gate for `cogzilla-wasm` Zarr v2/v3/sharded/CF-scaled
 * vs `zarr` / `xarray` / GDAL ground truth.
 *
 * Usage:
 *   benches/.venv/bin/python benches/wasm/gen_wasm_zarr_oracles.py --out-dir /tmp/cogzilla-wasm-zarr-oracles
 *   node benches/wasm/e2e_wasm_zarr_chrome_oracle.mjs \
 *     --pkg /path/to/pkg \
 *     --oracle-dir /tmp/cogzilla-wasm-zarr-oracles \
 *     --timeout-ms 60000
 */

import { createServer } from 'node:http';
import { existsSync, mkdirSync, readFileSync, rmSync } from 'node:fs';
import { extname, join, resolve } from 'node:path';
import { spawn } from 'node:child_process';
import { tmpdir } from 'node:os';
import {
  COMPARE_RGBA_SOURCE,
  findChrome,
  parseByteRange,
  readFileOrReplyError,
  safeResolveUnder,
} from './chrome_e2e_lib.mjs';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json',
  '.rgba': 'application/octet-stream',
};

function parseArgs(argv) {
  const out = {
    pkg: resolve('examples/wasm-demo/pkg'),
    oracleDir: resolve('/tmp/cogzilla-wasm-zarr-oracles'),
    chrome: null,
    timeoutMs: 60_000,
  };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === '--pkg' && argv[i + 1]) out.pkg = resolve(argv[++i]);
    else if (argv[i] === '--oracle-dir' && argv[i + 1]) out.oracleDir = resolve(argv[++i]);
    else if (argv[i] === '--chrome' && argv[i + 1]) out.chrome = argv[++i];
    else if (argv[i] === '--timeout-ms' && argv[i + 1]) out.timeoutMs = Number(argv[++i]);
  }
  if (!Number.isFinite(out.timeoutMs) || out.timeoutMs <= 0) {
    throw new Error(`Invalid --timeout-ms: ${out.timeoutMs}`);
  }
  return out;
}

const args = parseArgs(process.argv);
const chromeBin = findChrome(args.chrome);
const manifestPath = join(args.oracleDir, 'manifest.json');
if (!existsSync(manifestPath)) {
  console.error(`ERROR: Zarr manifest not found at ${manifestPath}`);
  process.exit(1);
}
const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'));
if (!Array.isArray(manifest) || manifest.length === 0) {
  console.error('ERROR: Zarr oracle manifest is empty');
  process.exit(1);
}

let inject503Path = null;
let injected503Hits = 0;

const HTML = `<!doctype html><html><body><script type="module">
import initWasm, * as wasm from '/pkg/cogzilla_wasm.js';

${COMPARE_RGBA_SOURCE}
function checkMetrics(res, exact) {
  if (res.lengthMismatch) return 'length_mismatch';
  if (res.oracleOpaque > 0 && res.bothOpaque === 0) return 'empty_overlap';
  if (exact) {
    if (res.rgbMaxDiff > 0 || res.alphaMaxDiff > 0 || res.alphaDiffCount > 0 || res.coverageLossPct > 0) {
      return 'exact_mismatch';
    }
    return null;
  }
  if (
    res.coverageLossPct > 0.5
    || res.alphaMismatchPct > 0.5
    || res.alphaMae > 1.5
    || res.rgbMae > 1.5
    || res.rgbMaxDiff > 24
  ) {
    return 'threshold_exceeded';
  }
  return null;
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
  const cases = await (await fetchChecked('/zarr/manifest.json')).json();
  if (!Array.isArray(cases) || cases.length === 0) {
    throw new Error('Empty Zarr manifest received by browser');
  }
  const failures = [];
  const results = {};
  let casesChecked = 0;

  for (const c of cases) {
    casesChecked++;
    const url = origin + '/zarr/' + c.store;
    try {
      await wasm.open_zarr(url, c.variable, JSON.stringify(c.opts.sel || []));
      const w = await wasm.render_zarr_tile_rgba(url, c.z, c.x, c.y, JSON.stringify(c.opts));
      const o = new Uint8Array(await (await fetchChecked('/zarr/' + c.oracle)).arrayBuffer());
      const res = compareRgba(w, o);
      results[c.name] = res;
      const errReason = checkMetrics(res, Boolean(c.exact));
      if (errReason) failures.push({ name: c.name, reason: errReason, res });

      if (c.chunk503) {
        wasm.clear_caches();
        await fetchChecked('/control/503?path=' + encodeURIComponent(c.chunk503));
        let rejected = false;
        let err503Msg = '';
        try {
          await wasm.render_zarr_tile_rgba(url, c.z, c.x, c.y, JSON.stringify(c.opts));
        } catch (err) {
          rejected = true;
          err503Msg = String(err?.message || err);
        }
        const ctrl = await (await fetchChecked('/control/503')).json();
        const hits = ctrl.hits ?? 0;
        const mentions503 = /503/.test(err503Msg);
        const w2 = await wasm.render_zarr_tile_rgba(url, c.z, c.x, c.y, JSON.stringify(c.opts));
        const res2 = compareRgba(w2, o);
        results[c.name + '_503_recovery'] = { rejected, injected503Hits: hits, mentions503, err503Msg, ...res2 };
        const recReason = checkMetrics(res2, Boolean(c.exact));
        if (!rejected || hits <= 0 || !mentions503 || recReason) {
          failures.push({
            name: c.name + '_503',
            rejected,
            injected503Hits: hits,
            mentions503,
            err503Msg,
            recReason,
            res2,
          });
        }
      }
    } catch (e) {
      failures.push({ name: c.name, err: String(e?.message || e) });
    }
    wasm.clear_caches();
  }

  if (casesChecked === 0 || casesChecked !== cases.length) {
    failures.push({ name: 'count_mismatch', casesChecked, expectedCases: cases.length });
  }

  await fetch('/done', {
    method: 'POST',
    body: JSON.stringify({ casesChecked, expectedCases: cases.length, results, failures }),
  });
}
run().catch((e) => fetch('/done', { method: 'POST', body: JSON.stringify({ fatal: String(e?.stack || e) }) }));
</script></body></html>`;

let settled = false;
let resolveDone;
const doneP = new Promise((r) => { resolveDone = r; });
function settle(payload) {
  if (!settled) {
    settled = true;
    resolveDone(payload);
  }
}

const srv = createServer((req, res) => {
  const u = new URL(req.url, 'http://127.0.0.1');
  if (u.pathname === '/') {
    res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
    res.end(HTML);
    return;
  }
  if (u.pathname === '/done') {
    let b = '';
    req.on('data', (c) => { b += c; });
    req.on('end', () => {
      res.writeHead(200);
      res.end('ok');
      try {
        settle(JSON.parse(b));
      } catch (e) {
        settle({ fatal: `Malformed /done JSON: ${e?.message || e}` });
      }
    });
    return;
  }
  if (u.pathname === '/control/503') {
    const nextPath = u.searchParams.get('path') || null;
    const prevHits = injected503Hits;
    inject503Path = nextPath;
    if (nextPath !== null) {
      injected503Hits = 0;
    }
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ ok: true, hits: prevHits }));
    return;
  }
  if (u.pathname.startsWith('/pkg/')) {
    const p = safeResolveUnder(args.pkg, u.pathname.slice(5));
    if (!p) { res.writeHead(403); res.end('Forbidden'); return; }
    const buf = readFileOrReplyError(res, p);
    if (!buf) return;
    res.writeHead(200, { 'content-type': MIME[extname(p)] || 'application/octet-stream' });
    res.end(buf);
    return;
  }
  if (u.pathname.startsWith('/zarr/')) {
    const rel = u.pathname.slice(6);
    if (inject503Path && rel === inject503Path) {
      injected503Hits++;
      res.writeHead(503, { 'content-type': 'text/plain; charset=utf-8' });
      res.end('Service Unavailable');
      return;
    }
    const p = safeResolveUnder(args.oracleDir, rel);
    if (!p) { res.writeHead(403); res.end('Forbidden'); return; }
    if (!existsSync(p)) { res.writeHead(404); res.end('Not Found'); return; }
    const buf = readFileOrReplyError(res, p);
    if (!buf) return;
    const total = buf.byteLength;
    const range = req.headers.range;
    if (!range) {
      res.writeHead(200, {
        'content-type': MIME[extname(p)] || 'application/octet-stream',
        'content-length': String(total),
        'accept-ranges': 'bytes',
      });
      res.end(buf);
      return;
    }
    const parsed = parseByteRange(range, total);
    if (!parsed) {
      res.writeHead(416, { 'content-range': `bytes */${total}` });
      res.end();
      return;
    }
    const sl = buf.subarray(parsed.start, parsed.end + 1);
    res.writeHead(206, {
      'content-type': 'application/octet-stream',
      'content-range': `bytes ${parsed.start}-${parsed.end}/${total}`,
      'content-length': String(sl.byteLength),
    });
    res.end(sl);
    return;
  }
  res.writeHead(404);
  res.end('Not Found');
});

await new Promise((r) => srv.listen(0, '127.0.0.1', r));
const ud = join(tmpdir(), `cogzilla-zarr-e2e-${process.pid}-${Date.now()}`);
mkdirSync(ud, { recursive: true });

let ch = null;
let timeout = null;
let cleanedUp = false;
function cleanup() {
  if (cleanedUp) return;
  cleanedUp = true;
  if (timeout) clearTimeout(timeout);
  if (ch && ch.exitCode === null && !ch.killed) {
    try { ch.kill('SIGKILL'); } catch {}
  }
  try { srv.close(); } catch {}
  try { rmSync(ud, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }); } catch {}
}

process.on('SIGINT', () => { cleanup(); process.exit(130); });
process.on('SIGTERM', () => { cleanup(); process.exit(143); });

ch = spawn(chromeBin, [
  '--headless=new', '--disable-gpu', '--no-sandbox', '--disable-dev-shm-usage',
  `--user-data-dir=${ud}`, `http://127.0.0.1:${srv.address().port}/`,
], { stdio: 'ignore' });

ch.on('error', (err) => {
  settle({ fatal: `Chrome spawn error: ${err?.message || err}` });
});
ch.on('exit', (code, signal) => {
  if (!settled) {
    settle({ fatal: `Chrome exited early before /done (code=${code}, signal=${signal})` });
  }
});

timeout = setTimeout(() => {
  settle({ fatal: `TIMEOUT after ${args.timeoutMs}ms` });
}, args.timeoutMs);

const r = await doneP;
cleanup();

console.log(JSON.stringify(r, null, 2));
if (
  r.fatal
  || (r.failures && r.failures.length > 0)
  || !r.casesChecked
  || r.casesChecked !== manifest.length
) {
  process.exit(1);
}
