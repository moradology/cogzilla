#!/usr/bin/env node
/**
 * High-utilization real Headless Chrome stress & soak suite for cogzilla-wasm.
 *
 * Exercises 4 real Chrome Web Workers (`CogzillaWorkerPool`) under realistic heavy load:
 *   1. `pan_zoom_storm`                 — 10 rapid 4x4 viewports (160 tiles) with 20 ms aborts
 *                                         over a throttled HTTP 206 server using `renderTileBitmap`.
 *   2. `multi_cog_thrash_live_recycle`  — 6 distinct multi-projection COGs (up to 195 MiB) under
 *                                         a tight 16 MiB aggregate block-cache budget, firing
 *                                         `recycleIdleHighWaterWorkers` concurrently with renders.
 *   3. `concurrent_heavy_compute_burst` — 48 simultaneous heavy tiles (OKLab shaded relief +
 *                                         RGB ImageBitmap + log10 expr VM) + 2-pass stability check.
 *   4. `local_blob_and_idb_soak`        — 30 MiB local Blob COG + real `window.indexedDB`
 *                                         persistence cold -> warm pool reload (`0` origin GETs).
 *
 * Usage:
 *   node benches/wasm/bench_wasm_chrome_stress.mjs \
 *     --pkg /path/to/pkg \
 *     --fixtures-dir /path/to/benches/fixtures \
 *     [--chrome /path/to/chrome] \
 *     [--json /tmp/chrome_stress.json]
 */

import { createServer } from 'node:http';
import { existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { extname, join, resolve } from 'node:path';
import { spawn } from 'node:child_process';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';

const __dirname = resolve(fileURLToPath(new URL('.', import.meta.url)));
const REPO_ROOT = resolve(__dirname, '../..');
const DEMO_DIR = join(REPO_ROOT, 'examples/wasm-demo');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.tif': 'image/tiff',
};

function parseArgs(argv) {
  const out = {
    pkg: join(DEMO_DIR, 'pkg'),
    fixturesDir: join(REPO_ROOT, 'benches/fixtures'),
    chrome: null,
    json: null,
    workers: 4,
    timeoutMs: 90_000,
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--pkg' && argv[i + 1]) out.pkg = resolve(argv[++i]);
    else if (a === '--fixtures-dir' && argv[i + 1]) out.fixturesDir = resolve(argv[++i]);
    else if (a === '--chrome' && argv[i + 1]) out.chrome = argv[++i];
    else if (a === '--json' && argv[i + 1]) out.json = resolve(argv[++i]);
    else if (a === '--workers' && argv[i + 1]) out.workers = Math.max(1, Number(argv[++i]) | 0);
    else if (a === '--timeout-ms' && argv[i + 1]) out.timeoutMs = Math.max(10_000, Number(argv[++i]) | 0);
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
    '/usr/bin/google-chrome-stable',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ].filter(Boolean);
  for (const c of candidates) {
    if (existsSync(c)) return c;
  }
  throw new Error('Could not find Chrome/Chromium binary. Pass --chrome /path/to/chrome.');
}

function loadFixtures(dir) {
  const specs = [
    { key: 'sat', file: 'satellite_utm10n_rgb_zstd_p3.tif', kind: 'rgb' },
    { key: 'dem', file: 'mercator_4k_zstd_p3.tif', kind: 'dem' },
    { key: 'geo4326', file: 'geo4326_4k_deflate_p3.tif', kind: 'dem' },
    { key: 'coastal', file: 'coastal_sparse_4k_zstd_p3.tif', kind: 'dem' },
    { key: 'albers', file: 'albers5070_2k_zstd_p3.tif', kind: 'dem' },
    { key: 'utmlzw', file: 'utm10n_2k_lzw_p3.tif', kind: 'dem' },
  ];
  const loaded = [];
  for (const s of specs) {
    const p = join(dir, s.file);
    if (existsSync(p)) {
      const buf = readFileSync(p);
      loaded.push({ ...s, path: p, buf, sizeMiB: +(buf.byteLength / (1024 * 1024)).toFixed(2) });
    }
  }
  if (loaded.length === 0) {
    throw new Error(`No .tif fixtures found in ${dir}`);
  }
  return loaded;
}

const args = parseArgs(process.argv);
const chromeBin = findChrome(args.chrome);
if (!existsSync(join(args.pkg, 'cogzilla_wasm_bg.wasm'))) {
  throw new Error(`Missing cogzilla_wasm_bg.wasm in ${args.pkg}`);
}
const fixtures = loadFixtures(args.fixturesDir);
const fixtureMap = new Map(fixtures.map((f) => [f.key, f]));

const stats = {
  rangeGets: 0,
  rangeBytes: 0,
  abortedStreams: 0,
  throttleMs: 0,
};

const harnessHtml = `<!doctype html>
<html><head><meta charset="utf-8"><title>cogzilla-wasm Chrome High-Util Stress</title></head>
<body><pre id="status">running...</pre>
<script type="module">
import { CogzillaWorkerPool } from '/worker-pool.js';

const origin = location.origin;
const WORKER_COUNT = ${args.workers};
const FIXTURES = ${JSON.stringify(fixtures.map((f) => ({ key: f.key, file: f.file, kind: f.kind, sizeMiB: f.sizeMiB })))};
const miB = (b) => +(b / (1024 * 1024)).toFixed(2);
const pct = (arr, q) => {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  return +s[Math.min(s.length - 1, Math.floor((s.length - 1) * q))].toFixed(2);
};

function viewportTiles(meta, zOff, dxShift, dyShift, side = 4) {
  const z = Math.max(0, Math.min(meta.maxzoom || 14, (meta.minzoom || 0) + zOff));
  const cx = (meta.bounds[0] + meta.bounds[2]) / 2;
  const cy = (meta.bounds[1] + meta.bounds[3]) / 2;
  const n = 2 ** z;
  const baseX = Math.floor(((cx + 180) / 360) * n) - Math.floor(side / 2) + dxShift;
  const latRad = (cy * Math.PI) / 180;
  const baseY =
    Math.floor(((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) * n) -
    Math.floor(side / 2) +
    dyShift;
  const tx0 = Math.max(0, Math.min(Math.max(0, n - side), baseX));
  const ty0 = Math.max(0, Math.min(Math.max(0, n - side), baseY));
  const out = [];
  for (let dy = 0; dy < side; dy++) {
    for (let dx = 0; dx < side; dx++) out.push([z, tx0 + dx, ty0 + dy]);
  }
  return out;
}

async function serverControl(path, body = {}) {
  const r = await fetch(origin + path, { method: 'POST', body: JSON.stringify(body) });
  return r.json();
}

const report = {
  userAgent: navigator.userAgent,
  workers: WORKER_COUNT,
  fixturesLoaded: FIXTURES.length,
  scenarios: {},
  failures: [],
};

function check(cond, msg) {
  if (!cond) report.failures.push(msg);
}

function requireFixture(key) {
  const f = FIXTURES.find((x) => x.key === key);
  if (!f) {
    throw new Error('Missing required fixture "' + key + '" (loaded: ' + FIXTURES.map((x) => x.key).join(', ') + ')');
  }
  return f;
}

try {
  // =========================================================================
  // SCENARIO 1: Sustained Rapid Pan/Zoom Storm (10 viewports x 16 tiles = 160)
  // =========================================================================
  {
    const f = requireFixture('sat');
    const url = origin + '/fixtures/' + f.key;
    const pool = await CogzillaWorkerPool.create({
      size: WORKER_COUNT,
      wasmUrl: origin + '/pkg/cogzilla_wasm_bg.wasm',
      jsUrl: origin + '/pkg/cogzilla_wasm.js',
      aggregateCacheBytes: 32 * 1024 * 1024,
      startOnFirstReady: false,
    });
    const meta = await pool.openCog(url);
    const handle = await pool.compileOptions('cog', JSON.stringify({ reproject: 'bilinear' }));

    await serverControl('/reset', { throttleMs: 18 });

    let unexpectedErrors = 0;
    let abortedCount = 0;
    const pendingAll = [];
    const ROUNDS = 10;

    for (let r = 0; r < ROUNDS - 1; r++) {
      const ac = new AbortController();
      const tiles = viewportTiles(meta, 3, (r % 5) - 2, Math.floor(r / 2) - 2, 4);
      const wave = tiles.map(([z, x, y]) =>
        pool
          .renderTileBitmap(url, z, x, y, handle, ac.signal)
          .then((b) => {
            if (b && typeof b.close === 'function') b.close();
          })
          .catch((e) => {
            if (e?.name === 'AbortError') abortedCount++;
            else unexpectedErrors++;
          }),
      );
      pendingAll.push(...wave);
      await new Promise((res) => setTimeout(res, 20));
      ac.abort();
    }

    const finalTiles = viewportTiles(meta, 3, 2, 2, 4);
    const tFinal = performance.now();
    let finalFirstMs = null;
    const finalBmps = await Promise.all(
      finalTiles.map(([z, x, y]) =>
        pool.renderTileBitmap(url, z, x, y, handle).then((b) => {
          if (finalFirstMs === null) finalFirstMs = performance.now() - tFinal;
          return b;
        }),
      ),
    );
    const finalTotalMs = performance.now() - tFinal;
    const validBitmaps = finalBmps.filter((b) => b && b.width === 256 && b.height === 256).length;
    for (const b of finalBmps) if (b && typeof b.close === 'function') b.close();

    await Promise.all(pendingAll);
    await new Promise((res) => setTimeout(res, 60));
    const st = await pool.cacheStats();
    const srv = await serverControl('/stats');
    pool.terminate();

    check(unexpectedErrors === 0, 'pan_zoom_storm had unexpectedErrors=' + unexpectedErrors);
    check(validBitmaps === 16, 'pan_zoom_storm expected 16 valid ImageBitmaps, got ' + validBitmaps);
    check(srv.abortedStreams > 0, 'pan_zoom_storm expected origin abortedStreams > 0');

    report.scenarios.pan_zoom_storm = {
      totalDispatched: ROUNDS * 16,
      abortedClientPromises: abortedCount,
      unexpectedErrors,
      finalValidBitmaps: validBitmaps,
      finalTtftMs: +finalFirstMs.toFixed(1),
      finalTotalMs: +finalTotalMs.toFixed(1),
      wasmTilesRendered: st.tiles_rendered,
      originRangeGets: srv.rangeGets,
      originRangeMiB: miB(srv.rangeBytes),
      originAbortedStreams: srv.abortedStreams,
      peakWasmMemMiB: miB(st.memory_bytes),
    };
  }

  // =========================================================================
  // SCENARIO 2: Multi-COG Thrash + Concurrent Live Worker Recycling
  // =========================================================================
  {
    await serverControl('/reset', { throttleMs: 0 });
    const pool = await CogzillaWorkerPool.create({
      size: WORKER_COUNT,
      wasmUrl: origin + '/pkg/cogzilla_wasm_bg.wasm',
      jsUrl: origin + '/pkg/cogzilla_wasm.js',
      aggregateCacheBytes: 16 * 1024 * 1024,
      startOnFirstReady: false,
    });
    const hRgb = await pool.compileOptions('cog', JSON.stringify({ reproject: 'bilinear' }));
    const hDem = await pool.compileOptions(
      'cog',
      JSON.stringify({ algorithm: 'hillshade', reproject: 'bilinear' }),
    );

    const tileTimes = [];
    let failedTiles = 0;
    const tileErrors = [];
    let peakMemMiB = 0;
    let totalRecycled = 0;

    for (let i = 0; i < FIXTURES.length; i++) {
      const f = FIXTURES[i];
      const url = origin + '/fixtures/' + f.key;
      const meta = await pool.openCog(url);
      const tiles = viewportTiles(meta, 1, 0, 0, 4);
      const h = f.kind === 'rgb' ? hRgb : hDem;

      // Fire recycler concurrently while this viewport is rendering to stress-test draining race safety
      const recyclePromise =
        i > 0 ? pool.recycleIdleHighWaterWorkers(12 * 1024 * 1024) : Promise.resolve(0);

      const renderPromises = tiles.map(async ([z, x, y]) => {
        const t0 = performance.now();
        try {
          const buf = await pool.renderTile(url, z, x, y, h);
          if (!(buf instanceof ArrayBuffer) || buf.byteLength < 8) {
            failedTiles++;
            if (tileErrors.length < 5) {
              tileErrors.push(f.key + ' ' + z + '/' + x + '/' + y + ': empty/short buffer');
            }
          }
          tileTimes.push(performance.now() - t0);
        } catch (err) {
          failedTiles++;
          if (tileErrors.length < 5) {
            tileErrors.push(f.key + ' ' + z + '/' + x + '/' + y + ': ' + (err?.message || String(err)));
          }
        }
      });

      const [recycled] = await Promise.all([recyclePromise, Promise.all(renderPromises)]);
      totalRecycled += recycled;
      const st = await pool.cacheStats();
      peakMemMiB = Math.max(peakMemMiB, miB(st.memory_bytes));
    }

    // Post-burst idle recycle pass
    const idleRecycled = await pool.recycleIdleHighWaterWorkers(8 * 1024 * 1024);
    totalRecycled += idleRecycled;
    const postSt = await pool.cacheStats();
    const postRecycleMemMiB = miB(postSt.memory_bytes);
    pool.terminate();

    check(
      failedTiles === 0,
      'multi_cog_thrash_live_recycle failedTiles=' + failedTiles + (tileErrors.length ? ' (' + tileErrors.join('; ') + ')' : ''),
    );

    report.scenarios.multi_cog_thrash_live_recycle = {
      cogsRendered: FIXTURES.length,
      totalTiles: FIXTURES.length * 16,
      failedTiles,
      sampleErrors: tileErrors,
      p50TileMs: pct(tileTimes, 0.5),
      p95TileMs: pct(tileTimes, 0.95),
      peakWasmMemMiB: peakMemMiB,
      postRecycleWasmMemMiB: postRecycleMemMiB,
      workersRecycled: totalRecycled,
    };
  }

  // =========================================================================
  // SCENARIO 3: Concurrent Multi-Modal Heavy Compute Burst + 2-Pass Stability
  // =========================================================================
  {
    await serverControl('/reset', { throttleMs: 0 });
    const fRgb = requireFixture('sat');
    const fDem = requireFixture('dem');
    const urlRgb = origin + '/fixtures/' + fRgb.key;
    const urlDem = origin + '/fixtures/' + fDem.key;

    const pool = await CogzillaWorkerPool.create({
      size: WORKER_COUNT,
      wasmUrl: origin + '/pkg/cogzilla_wasm_bg.wasm',
      jsUrl: origin + '/pkg/cogzilla_wasm.js',
      aggregateCacheBytes: 64 * 1024 * 1024,
      startOnFirstReady: false,
    });
    const metaRgb = await pool.openCog(urlRgb);
    const metaDem = await pool.openCog(urlDem);
    const tRgb = viewportTiles(metaRgb, 1, 0, 0, 4);
    const tDem = viewportTiles(metaDem, 1, 0, 0, 4);

    const hOklab = await pool.compileOptions(
      'cog',
      JSON.stringify({
        algorithm: 'shaded_relief',
        blend_intensity: 0.6,
        cast_shadows: false,
        rescale: [0, 4000],
        reproject: 'cubic',
      }),
    );
    const hRgb = await pool.compileOptions('cog', JSON.stringify({ reproject: 'bilinear' }));
    const hExpr = await pool.compileOptions(
      'cog',
      JSON.stringify({
        expression: '10*log10(b1)',
        rescale: [20, 40],
        colormap_name: 'viridis',
        reproject: 'bilinear',
      }),
    );

    const runWave = async () => {
      const t0 = performance.now();
      const [oklabRes, rgbRes, exprRes] = await Promise.all([
        Promise.all(tDem.map(([z, x, y]) => pool.renderTile(urlDem, z, x, y, hOklab))),
        Promise.all(tRgb.map(([z, x, y]) => pool.renderTileBitmap(urlRgb, z, x, y, hRgb))),
        Promise.all(tDem.map(([z, x, y]) => pool.renderTile(urlDem, z, x, y, hExpr))),
      ]);
      const ms = performance.now() - t0;
      for (const b of rgbRes) if (b && typeof b.close === 'function') b.close();
      return {
        ms: +ms.toFixed(1),
        okCount: oklabRes.length + rgbRes.length + exprRes.length,
      };
    };

    const coldWave = await runWave();
    const stPass1 = await pool.cacheStats();
    const memPass1 = miB(stPass1.memory_bytes);

    // 5 consecutive warm waves (240 heavy tiles) to measure sustained throughput & memory stability
    const warmTimes = [];
    for (let w = 0; w < 5; w++) {
      const r = await runWave();
      warmTimes.push(r.ms);
    }
    const stPass2 = await pool.cacheStats();
    const memPass2 = miB(stPass2.memory_bytes);
    pool.terminate();

    const medianWarmMs = pct(warmTimes, 0.5);
    const memDriftMiB = +(memPass2 - memPass1).toFixed(2);
    const warmCacheMisses = stPass2.cache_misses - stPass1.cache_misses;
    check(
      memDriftMiB <= 1.0,
      'concurrent_heavy_compute_burst memory drifted +' +
        memDriftMiB +
        ' MiB across 5 warm waves (warmCacheMisses=' +
        warmCacheMisses +
        ')',
    );

    report.scenarios.concurrent_heavy_compute_burst = {
      tilesPerWave: 48,
      coldWaveMs: coldWave.ms,
      warmWaveMedianMs: medianWarmMs,
      warmThroughputTilesPerSec: +((48 / medianWarmMs) * 1000).toFixed(0),
      memAfterPass1MiB: memPass1,
      memAfter5WarmWavesMiB: memPass2,
      memDriftMiB,
      warmCacheMisses,
    };
  }

  // =========================================================================
  // SCENARIO 4: Local 30 MiB Blob COG + Real IndexedDB Persistence Reload
  // =========================================================================
  {
    const f = requireFixture('sat');
    const url = origin + '/fixtures/' + f.key;
    const dbName = 'cogzilla_stress_idb_' + Date.now();

    // 4A: Local Blob COG (zero linear memory copy)
    const poolBlob = await CogzillaWorkerPool.create({
      size: WORKER_COUNT,
      wasmUrl: origin + '/pkg/cogzilla_wasm_bg.wasm',
      jsUrl: origin + '/pkg/cogzilla_wasm.js',
      startOnFirstReady: false,
    });
    const initMem = miB((await poolBlob.cacheStats()).memory_bytes);
    const fileBlob = await (await fetch(url)).blob();
    await poolBlob.registerLocalFile('local://blob.tif', fileBlob);
    const afterBlobRegMem = miB((await poolBlob.cacheStats()).memory_bytes);
    const metaLocal = await poolBlob.openCog('local://blob.tif');
    const hLocal = await poolBlob.compileOptions('cog', JSON.stringify({ reproject: 'bilinear' }));
    const localTiles = viewportTiles(metaLocal, 1, 0, 0, 4);
    const localPngs = await Promise.all(
      localTiles.map(([z, x, y]) => poolBlob.renderTile('local://blob.tif', z, x, y, hLocal)),
    );
    poolBlob.terminate();

    // 4B: Remote IndexedDB cold -> warm across two separate pool instances
    await serverControl('/reset', { throttleMs: 0 });
    const poolCold = await CogzillaWorkerPool.create({
      size: WORKER_COUNT,
      wasmUrl: origin + '/pkg/cogzilla_wasm_bg.wasm',
      jsUrl: origin + '/pkg/cogzilla_wasm.js',
      persistentCache: true,
      persistentCacheDbName: dbName,
      startOnFirstReady: false,
    });
    const metaIdb = await poolCold.openCog(url);
    const hIdb = await poolCold.compileOptions('cog', JSON.stringify({ reproject: 'bilinear' }));
    const idbTiles = viewportTiles(metaIdb, 1, 0, 0, 4);
    const tCold = performance.now();
    await Promise.all(idbTiles.map(([z, x, y]) => poolCold.renderTile(url, z, x, y, hIdb)));
    const coldIdbMs = +(performance.now() - tCold).toFixed(1);
    const coldSrv = await serverControl('/stats');
    await new Promise((res) => setTimeout(res, 150));
    poolCold.terminate();

    await serverControl('/reset', { throttleMs: 0 });
    const poolWarm = await CogzillaWorkerPool.create({
      size: WORKER_COUNT,
      wasmUrl: origin + '/pkg/cogzilla_wasm_bg.wasm',
      jsUrl: origin + '/pkg/cogzilla_wasm.js',
      persistentCache: true,
      persistentCacheDbName: dbName,
      startOnFirstReady: false,
    });
    const hIdb2 = await poolWarm.compileOptions('cog', JSON.stringify({ reproject: 'bilinear' }));
    const tWarm = performance.now();
    await poolWarm.openCog(url);
    await Promise.all(idbTiles.map(([z, x, y]) => poolWarm.renderTile(url, z, x, y, hIdb2)));
    const warmIdbMs = +(performance.now() - tWarm).toFixed(1);
    const warmSrv = await serverControl('/stats');
    poolWarm.terminate();

    check(afterBlobRegMem - initMem <= 0.25, 'local Blob registration grew linear memory by ' + (afterBlobRegMem - initMem) + ' MiB');
    check(localPngs.every((b) => b.byteLength > 100), 'local Blob render produced empty tile');
    check(warmSrv.rangeGets === 0, 'IndexedDB warm reload issued ' + warmSrv.rangeGets + ' origin GETs (expected 0)');

    report.scenarios.local_blob_and_idb_soak = {
      blobFileMiB: f.sizeMiB,
      blobRegDeltaMemMiB: +(afterBlobRegMem - initMem).toFixed(2),
      blobTilesOk: localPngs.length,
      idbColdMs: coldIdbMs,
      idbColdOriginGets: coldSrv.rangeGets,
      idbWarmReloadMs: warmIdbMs,
      idbWarmOriginGets: warmSrv.rangeGets,
    };
  }

  document.getElementById('status').textContent = JSON.stringify(report, null, 2);
  await fetch(origin + '/done', { method: 'POST', body: JSON.stringify(report) });
} catch (err) {
  report.failures.push(String(err?.stack || err));
  document.getElementById('status').textContent = JSON.stringify(report, null, 2);
  await fetch(origin + '/done', { method: 'POST', body: JSON.stringify(report) });
}
</script></body></html>`;

let resolveDone;
const donePromise = new Promise((r) => (resolveDone = r));

function serveFixture(req, res, buf) {
  const range = req.headers.range;
  const etag = `"cogzilla-${buf.byteLength}"`;
  if (!range) {
    res.writeHead(200, {
      'Content-Type': 'image/tiff',
      'Accept-Ranges': 'bytes',
      'Content-Length': buf.byteLength,
      ETag: etag,
    });
    res.end(buf);
    return;
  }
  const m = /bytes=(\d*)-(\d*)/.exec(range);
  if (!m || (!m[1] && !m[2])) {
    res.writeHead(416, { 'Content-Range': `bytes */${buf.byteLength}` });
    res.end('Range Not Satisfiable');
    return;
  }
  let start;
  let end;
  if (!m[1]) {
    // Suffix range: bytes=-N
    const suffix = Number(m[2]);
    start = Math.max(0, buf.byteLength - suffix);
    end = buf.byteLength - 1;
  } else {
    start = Number(m[1]);
    end = m[2] ? Math.min(buf.byteLength - 1, Number(m[2])) : buf.byteLength - 1;
  }
  if (start > end || start >= buf.byteLength) {
    res.writeHead(416, { 'Content-Range': `bytes */${buf.byteLength}` });
    res.end('Range Not Satisfiable');
    return;
  }
  const slice = buf.subarray(start, end + 1);
  stats.rangeGets++;

  res.writeHead(206, {
    'Content-Type': 'image/tiff',
    'Accept-Ranges': 'bytes',
    'Content-Range': `bytes ${start}-${end}/${buf.byteLength}`,
    'Content-Length': slice.byteLength,
    ETag: etag,
  });

  if (stats.throttleMs <= 0) {
    stats.rangeBytes += slice.byteLength;
    res.end(slice);
    return;
  }

  let off = 0;
  const chunkSz = Math.max(16_384, Math.ceil(slice.byteLength / 6));
  let closed = false;
  res.on('close', () => {
    if (!res.writableEnded) {
      closed = true;
      stats.abortedStreams++;
    }
  });
  const drip = () => {
    if (closed) return;
    const next = Math.min(slice.byteLength, off + chunkSz);
    const chunk = slice.subarray(off, next);
    stats.rangeBytes += chunk.byteLength;
    off = next;
    if (off >= slice.byteLength) res.end(chunk);
    else {
      res.write(chunk);
      setTimeout(drip, stats.throttleMs);
    }
  };
  setTimeout(drip, stats.throttleMs);
}

const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://127.0.0.1');
  if (url.pathname === '/reset' && req.method === 'POST') {
    let b = '';
    req.on('data', (c) => (b += c));
    req.on('end', () => {
      const cfg = b ? JSON.parse(b) : {};
      stats.rangeGets = 0;
      stats.rangeBytes = 0;
      stats.abortedStreams = 0;
      if (typeof cfg.throttleMs === 'number') stats.throttleMs = cfg.throttleMs;
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true }));
    });
    return;
  }
  if (url.pathname === '/stats') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify(stats));
    return;
  }
  if (url.pathname === '/done' && req.method === 'POST') {
    let b = '';
    req.on('data', (c) => (b += c));
    req.on('end', () => {
      res.writeHead(200);
      res.end('ok');
      resolveDone(JSON.parse(b));
    });
    return;
  }
  if (url.pathname === '/' || url.pathname === '/stress.html') {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(harnessHtml);
    return;
  }
  if (url.pathname.startsWith('/fixtures/')) {
    const key = url.pathname.slice('/fixtures/'.length);
    const f = fixtureMap.get(key);
    if (!f) {
      res.writeHead(404);
      res.end('missing fixture');
      return;
    }
    serveFixture(req, res, f.buf);
    return;
  }
  const fp = url.pathname.startsWith('/pkg/')
    ? join(args.pkg, url.pathname.slice('/pkg/'.length))
    : join(DEMO_DIR, url.pathname.slice(1));
  try {
    if (!statSync(fp).isFile()) throw new Error('404');
    res.writeHead(200, { 'Content-Type': MIME[extname(fp)] || 'application/octet-stream' });
    res.end(readFileSync(fp));
  } catch {
    res.writeHead(404);
    res.end('404');
  }
});

const userDataDir = join(tmpdir(), `cogzilla-chrome-stress-${Date.now()}`);
mkdirSync(userDataDir, { recursive: true });

await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;

const chrome = spawn(
  chromeBin,
  [
    '--headless=new',
    '--disable-gpu',
    '--no-sandbox',
    '--disable-dev-shm-usage',
    `--user-data-dir=${userDataDir}`,
    `http://127.0.0.1:${port}/stress.html`,
  ],
  { stdio: ['ignore', 'ignore', 'pipe'] },
);

const chromeStderr = [];
chrome.stderr?.on('data', (chunk) => {
  chromeStderr.push(chunk.toString('utf8'));
  if (chromeStderr.length > 64) chromeStderr.shift();
});

const chromeExitPromise = new Promise((_, rej) => {
  chrome.once('error', (err) => {
    rej(new Error(`Failed to launch Chrome (${chromeBin}): ${err.message}`));
  });
  chrome.once('exit', (code, signal) => {
    const tail = chromeStderr.join('').trim().slice(-2000);
    rej(
      new Error(
        `Chrome exited prematurely (code=${code}, signal=${signal})` +
          (tail ? `\nChrome stderr:\n${tail}` : ''),
      ),
    );
  });
});

let report;
try {
  report = await Promise.race([
    donePromise,
    chromeExitPromise,
    new Promise((_, rej) =>
      setTimeout(() => {
        const tail = chromeStderr.join('').trim().slice(-2000);
        rej(
          new Error(
            `Stress suite timed out after ${args.timeoutMs} ms` +
              (tail ? `\nChrome stderr:\n${tail}` : ''),
          ),
        );
      }, args.timeoutMs),
    ),
  ]);
} finally {
  chrome.kill('SIGKILL');
  server.close();
  try {
    rmSync(userDataDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  } catch {
    // Best-effort cleanup of Chrome temp profile directory
  }
}

if (args.json) {
  writeFileSync(args.json, JSON.stringify(report, null, 2));
}

console.log(JSON.stringify(report, null, 2));
if (report.failures && report.failures.length > 0) {
  console.error('\nSTRESS ASSERTIONS FAILED:\n - ' + report.failures.join('\n - '));
  process.exit(1);
}
process.exit(0);
