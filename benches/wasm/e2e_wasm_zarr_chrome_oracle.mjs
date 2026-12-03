#!/usr/bin/env node
/**
 * Real Headless Chrome E2E oracle gate for `cogzilla-wasm` Zarr v2/v3/sharded/CF-scaled
 * vs `zarr` / `xarray` / GDAL ground truth.
 *
 * Usage:
 *   benches/.venv/bin/python benches/wasm/gen_wasm_zarr_oracles.py --out-dir /tmp/cogzilla-wasm-zarr-oracles
 *   node benches/wasm/e2e_wasm_zarr_chrome_oracle.mjs --pkg /path/to/pkg --oracle-dir /tmp/cogzilla-wasm-zarr-oracles
 */

import { createServer } from 'node:http';
import { existsSync, mkdirSync, readFileSync, rmSync } from 'node:fs';
import { extname, join, resolve } from 'node:path';
import { spawn } from 'node:child_process';
import { tmpdir } from 'node:os';

const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'application/javascript; charset=utf-8', '.wasm': 'application/wasm', '.json': 'application/json' };

function parseArgs(argv) {
  const out = { pkg: resolve('examples/wasm-demo/pkg'), oracleDir: '/tmp/cogzilla-wasm-zarr-oracles', chrome: null };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === '--pkg' && argv[i + 1]) out.pkg = resolve(argv[++i]);
    else if (argv[i] === '--oracle-dir' && argv[i + 1]) out.oracleDir = resolve(argv[++i]);
    else if (argv[i] === '--chrome' && argv[i + 1]) out.chrome = argv[++i];
  }
  return out;
}

function findChrome(override) {
  for (const c of [override, process.env.CHROME_BIN, '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/usr/bin/google-chrome', '/usr/bin/chromium'].filter(Boolean)) {
    if (existsSync(c)) return c;
  }
  throw new Error('Could not find Chrome/Chromium binary.');
}

const args = parseArgs(process.argv);
const chromeBin = findChrome(args.chrome);
let inject503Path = null;

const HTML = `<!doctype html><html><body><script type="module">
import initWasm, * as wasm from '/pkg/cogzilla_wasm.js';

function cmp(w, o) {
  let am = 0, bo = 0, s = 0, md = 0;
  for (let i = 0; i < 65536; i++) {
    const k = i * 4, wa = w[k + 3] > 0, oa = o[k + 3] > 0;
    if (wa !== oa) { am++; continue; }
    if (wa && oa) {
      bo++;
      const d = Math.max(Math.abs(w[k]-o[k]), Math.abs(w[k+1]-o[k+1]), Math.abs(w[k+2]-o[k+2]));
      s += Math.abs(w[k]-o[k]) + Math.abs(w[k+1]-o[k+1]) + Math.abs(w[k+2]-o[k+2]);
      if (d > md) md = d;
    }
  }
  return { bo, alphaMismatchPct: +((am / 65536) * 100).toFixed(3), rgbMae: bo ? +(s / (bo * 3)).toFixed(3) : 0, rgbMaxDiff: md };
}

async function run() {
  await initWasm();
  const origin = location.origin;
  const cases = await (await fetch('/zarr/manifest.json')).json();
  const failures = [];
  const results = {};

  for (const c of cases) {
    const url = origin + '/zarr/' + c.store;
    try {
      await wasm.open_zarr(url, c.variable, JSON.stringify(c.opts.sel || []));
      const w = await wasm.render_zarr_tile_rgba(url, c.z, c.x, c.y, JSON.stringify(c.opts));
      const o = new Uint8Array(await (await fetch('/zarr/' + c.oracle)).arrayBuffer());
      const res = cmp(w, o);
      results[c.name] = res;
      if (res.alphaMismatchPct > 0.5 || res.rgbMae > 2.0) failures.push({ name: c.name, res });

      if (c.chunk503) {
        wasm.clear_caches();
        await fetch('/control/503?path=' + encodeURIComponent(c.chunk503));
        let rejected = false;
        try { await wasm.render_zarr_tile_rgba(url, c.z, c.x, c.y, JSON.stringify(c.opts)); } catch { rejected = true; }
        await fetch('/control/503');
        const w2 = await wasm.render_zarr_tile_rgba(url, c.z, c.x, c.y, JSON.stringify(c.opts));
        const res2 = cmp(w2, o);
        results[c.name + '_503_recovery'] = { rejected, ...res2 };
        if (!rejected || res2.alphaMismatchPct > 0.5 || res2.rgbMae > 2.0) failures.push({ name: c.name + '_503', rejected, res2 });
      }
    } catch (e) {
      failures.push({ name: c.name, err: String(e?.message || e) });
    }
    wasm.clear_caches();
  }

  await fetch('/done', { method: 'POST', body: JSON.stringify({ casesChecked: cases.length, results, failures }) });
}
run().catch((e) => fetch('/done', { method: 'POST', body: JSON.stringify({ fatal: String(e?.stack || e) }) }));
</script></body></html>`;

let done; const doneP = new Promise((r) => { done = r; });
const srv = createServer((req, res) => {
  const u = new URL(req.url, 'http://127.0.0.1');
  if (u.pathname === '/') { res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' }); res.end(HTML); return; }
  if (u.pathname === '/done') { let b = ''; req.on('data', (c) => b += c); req.on('end', () => { res.writeHead(200); res.end('ok'); done(JSON.parse(b)); }); return; }
  if (u.pathname === '/control/503') { inject503Path = u.searchParams.get('path') || null; res.writeHead(200); res.end('ok'); return; }
  if (u.pathname.startsWith('/pkg/')) {
    const p = join(args.pkg, u.pathname.slice(5));
    res.writeHead(200, { 'content-type': MIME[extname(p)] || 'application/octet-stream' });
    res.end(readFileSync(p)); return;
  }
  if (u.pathname.startsWith('/zarr/')) {
    const rel = u.pathname.slice(6);
    if (inject503Path && rel === inject503Path) { res.writeHead(503); res.end('Service Unavailable'); return; }
    const p = join(args.oracleDir, rel);
    if (!existsSync(p)) { res.writeHead(404); res.end('Not Found'); return; }
    const buf = readFileSync(p), total = buf.byteLength, range = req.headers.range;
    if (!range) { res.writeHead(200, { 'content-type': MIME[extname(p)] || 'application/octet-stream', 'content-length': String(total), 'accept-ranges': 'bytes' }); res.end(buf); return; }
    const suf = /^bytes=-(\d+)$/.exec(range);
    let s, e;
    if (suf) { s = Math.max(0, total - Number(suf[1])); e = total - 1; }
    else { const m = /^bytes=(\d+)-(\d*)$/.exec(range); s = Number(m[1]); e = m[2] ? Math.min(Number(m[2]), total - 1) : total - 1; }
    const sl = buf.subarray(s, e + 1);
    res.writeHead(206, { 'content-type': 'application/octet-stream', 'content-range': `bytes ${s}-${e}/${total}`, 'content-length': String(sl.byteLength) });
    res.end(sl); return;
  }
  res.writeHead(404); res.end();
});
await new Promise((r) => srv.listen(0, '127.0.0.1', r));
const ud = join(tmpdir(), `cogzilla-zarr-e2e-${Date.now()}`); mkdirSync(ud, { recursive: true });
const ch = spawn(chromeBin, ['--headless=new', '--disable-gpu', '--no-sandbox', '--disable-dev-shm-usage', `--user-data-dir=${ud}`, `http://127.0.0.1:${srv.address().port}/`], { stdio: 'ignore' });
const timeout = setTimeout(() => { ch.kill('SIGKILL'); srv.close(); console.error('TIMEOUT'); process.exit(1); }, 60_000);
const r = await doneP;
clearTimeout(timeout); ch.kill('SIGKILL'); srv.close();
try { rmSync(ud, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 }); } catch {}
console.log(JSON.stringify(r, null, 2));
if (r.fatal || (r.failures && r.failures.length > 0)) process.exit(1);
