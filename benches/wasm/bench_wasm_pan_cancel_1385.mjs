#!/usr/bin/env node
/**
 * Empirical benchmark for `#1385` (pan/zoom compressed-byte reuse, ref-counted shared-fetch
 * cancellation, and 4-worker spatial affinity vs shared fetch/cache topology).
 *
 * Usage:
 *   node benches/wasm/bench_wasm_pan_cancel_1385.mjs \
 *     --pkg /tmp/cogzilla-wasm-coalescer-pkg \
 *     --cog benches/fixtures/mercator_4k_zstd_p3.tif \
 *     --rtt-ms 25
 */

import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { performance } from 'node:perf_hooks';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { SharedFetchPool } from '../../examples/wasm-demo/shared-fetch-pool.js';

async function createRangeOrigin(cogBytes, rttMs = 25) {
  let gets = 0;
  let bytesSent = 0;
  let abortedOnWire = 0;

  const server = createServer(async (req, res) => {
    let closed = false;
    req.on('close', () => {
      if (!res.writableEnded) {
        closed = true;
        abortedOnWire += 1;
      }
    });
    gets += 1;
    if (rttMs > 0) await new Promise((r) => setTimeout(r, rttMs));
    if (closed) return;

    const range = req.headers.range;
    const baseHeaders = {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Expose-Headers': 'Content-Range, Content-Length, Accept-Ranges, ETag',
      'Accept-Ranges': 'bytes',
      ETag: '"pan-v1"',
    };
    if (range) {
      const m = /^bytes=(\d+)-(\d*)$/i.exec(range.trim());
      if (m) {
        const start = Number(m[1]);
        const end = m[2] ? Math.min(Number(m[2]), cogBytes.length - 1) : cogBytes.length - 1;
        const slice = cogBytes.subarray(start, end + 1);
        bytesSent += slice.length;
        res.writeHead(206, {
          ...baseHeaders,
          'Content-Range': `bytes ${start}-${end}/${cogBytes.length}`,
          'Content-Length': String(slice.length),
        });
        res.end(slice);
        return;
      }
    }
    bytesSent += cogBytes.length;
    res.writeHead(200, { ...baseHeaders, 'Content-Length': String(cogBytes.length) });
    res.end(cogBytes);
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  return {
    url: `http://127.0.0.1:${port}/scene.tif`,
    reset: () => {
      gets = 0;
      bytesSent = 0;
      abortedOnWire = 0;
    },
    stats: () => ({ gets, bytesSent, abortedOnWire }),
    close: () => new Promise((r) => server.close(r)),
  };
}

function lonLatToTile(lon, lat, z) {
  const n = 2 ** z;
  const x = Math.floor(((lon + 180) / 360) * n);
  const rad = (lat * Math.PI) / 180;
  const y = Math.floor(((1 - Math.log(Math.tan(rad) + 1 / Math.cos(rad)) / Math.PI) / 2) * n);
  return { x, y };
}

function grid4x4(cx, cy, z) {
  const out = [];
  for (let dy = -1; dy <= 2; dy++) {
    for (let dx = -1; dx <= 2; dx++) {
      out.push({ z, x: cx + dx, y: cy + dy });
    }
  }
  return out;
}

const args = process.argv.slice(2);
const getArg = (flag, fallback) => {
  const i = args.indexOf(flag);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
};
const pkgDir = resolve(getArg('--pkg', '/tmp/cogzilla-wasm-coalescer-pkg'));
const cogPath = resolve(getArg('--cog', 'benches/fixtures/mercator_4k_zstd_p3.tif'));
const rttMs = Number(getArg('--rtt-ms', '25'));

const wasmBytes = readFileSync(`${pkgDir}/cogzilla_wasm_bg.wasm`);
const cogBytes = readFileSync(cogPath);
const compiledModule = await WebAssembly.compile(wasmBytes);
const origin = await createRangeOrigin(cogBytes, rttMs);
const rawFetch = globalThis.fetch.bind(globalThis);

async function spawnInstance(tag) {
  const mod = await import(`${pathToFileURL(`${pkgDir}/cogzilla_wasm.js`).href}?tag=${tag}_${Date.now()}`);
  const exports = await mod.default({ module_or_path: compiledModule });
  return { mod, memBytes: () => exports.memory.buffer.byteLength };
}

// Discover tile grid
const probe = await spawnInstance('probe');
const meta = await probe.mod.open_cog(origin.url);
const z = Math.min(Math.max(meta.minzoom + 2, 10), meta.maxzoom);
const center = lonLatToTile((meta.bounds[0] + meta.bounds[2]) / 2, (meta.bounds[1] + meta.bounds[3]) / 2, z);
const vp1 = grid4x4(center.x, center.y, z);
const vp2 = grid4x4(center.x + 1, center.y, z);
await probe.mod.render_tile(origin.url, vp1[0].z, vp1[0].x, vp1[0].y, '{}');

// --- Experiment A: Compressed-range reuse on pan & return after decoded-cache eviction ---
async function runExpA() {
  const inst = await spawnInstance('expA');

  // Without compressed-range cache: cold -> pan -> clear decoded cache -> pan_back
  globalThis.fetch = rawFetch;
  inst.mod.clear_caches();
  await inst.mod.open_cog(origin.url);
  await Promise.all(vp1.map((t) => inst.mod.render_tile(origin.url, t.z, t.x, t.y, '{}')));
  await Promise.all(vp2.map((t) => inst.mod.render_tile(origin.url, t.z, t.x, t.y, '{}')));
  // Simulate decoded-block cache eviction before returning to vp1
  inst.mod.clear_caches();
  origin.reset();
  const tNo0 = performance.now();
  await inst.mod.open_cog(origin.url);
  await Promise.all(vp1.map((t) => inst.mod.render_tile(origin.url, t.z, t.x, t.y, '{}')));
  const noCacheReturnMs = performance.now() - tNo0;
  const noCacheOrigin = origin.stats();

  // With SharedFetchPool compressed-range cache (32 MiB): cold -> pan -> clear decoded cache -> pan_back
  const pool = new SharedFetchPool({ baseFetch: rawFetch, maxCacheBytes: 32 * 1024 * 1024 });
  globalThis.fetch = pool.fetch.bind(pool);
  inst.mod.clear_caches();
  await inst.mod.open_cog(origin.url);
  await Promise.all(vp1.map((t) => inst.mod.render_tile(origin.url, t.z, t.x, t.y, '{}')));
  await Promise.all(vp2.map((t) => inst.mod.render_tile(origin.url, t.z, t.x, t.y, '{}')));
  // Evict decoded-block RAM cache, keeping compressed-range cache
  inst.mod.clear_caches();
  origin.reset();
  const tYes0 = performance.now();
  await inst.mod.open_cog(origin.url);
  await Promise.all(vp1.map((t) => inst.mod.render_tile(origin.url, t.z, t.x, t.y, '{}')));
  const withCacheReturnMs = performance.now() - tYes0;
  const withCacheOrigin = origin.stats();
  const poolStats = pool.stats();

  globalThis.fetch = rawFetch;
  return {
    withoutCompressedCache: {
      originGets: noCacheOrigin.gets,
      originMiB: Number((noCacheOrigin.bytesSent / (1024 * 1024)).toFixed(2)),
      panBackMs: Number(noCacheReturnMs.toFixed(1)),
    },
    withCompressedCache: {
      originGets: withCacheOrigin.gets,
      originMiB: Number((withCacheOrigin.bytesSent / (1024 * 1024)).toFixed(2)),
      panBackMs: Number(withCacheReturnMs.toFixed(1)),
      cacheUsedMiB: Number((poolStats.usedBytes / (1024 * 1024)).toFixed(2)),
      cacheHitsExact: poolStats.cacheHitsExact,
      cacheHitsSubrange: poolStats.cacheHitsSubrange,
    },
  };
}

// --- Experiment B: Rapid pan/zoom cancellation (no-cancel vs naive-abort vs refcounted SharedFetchPool) ---
async function runExpB() {
  // Simulate 16 distinct 256 KiB ranges for VP1; 4 of them are ALSO needed by VP2 (overlapping),
  // 12 are obsolete when the user pans at t=10ms (mid-flight inside rtt=25ms).
  const rangesVp1 = Array.from({ length: 16 }, (_, i) => `bytes=${i * 262144}-${(i + 1) * 262144 - 1}`);
  const sharedRanges = rangesVp1.slice(0, 4);
  const rangesVp2 = [
    ...sharedRanges,
    ...Array.from({ length: 12 }, (_, i) => `bytes=${(16 + i) * 262144}-${(17 + i) * 262144 - 1}`),
  ];

  // 1. No cancellation: VP1 runs to completion while VP2 starts at t=10ms
  origin.reset();
  const t1 = performance.now();
  const vp1NoCancel = rangesVp1.map((r) => rawFetch(origin.url, { headers: { Range: r } }).then((x) => x.arrayBuffer()));
  await new Promise((r) => setTimeout(r, 10));
  const tVp2Start1 = performance.now();
  const vp2NoCancel = await Promise.all(
    rangesVp2.map((r) => rawFetch(origin.url, { headers: { Range: r } }).then((x) => x.arrayBuffer())),
  );
  const vp2MsNoCancel = performance.now() - tVp2Start1;
  await Promise.all(vp1NoCancel);
  const noCancelStats = origin.stats();

  // 2. Naive per-tile abort: aborts ALL 16 VP1 fetches at t=10ms (killing the 4 shared ones too!)
  origin.reset();
  const naiveControllers = rangesVp1.map(() => new AbortController());
  const vp1Naive = rangesVp1.map((r, i) =>
    rawFetch(origin.url, { headers: { Range: r }, signal: naiveControllers[i].signal })
      .then((x) => x.arrayBuffer())
      .catch(() => null),
  );
  await new Promise((r) => setTimeout(r, 10));
  for (const c of naiveControllers) c.abort();
  const tVp2Start2 = performance.now();
  await Promise.all(
    rangesVp2.map((r) => rawFetch(origin.url, { headers: { Range: r } }).then((x) => x.arrayBuffer())),
  );
  const vp2MsNaive = performance.now() - tVp2Start2;
  await Promise.all(vp1Naive);
  const naiveStats = origin.stats();

  // 3. SharedFetchPool ref-counted cancel: VP2 joins the 4 shared flights BEFORE VP1 cancels,
  //    preserving those 4 in-flight transfers and aborting only the 12 obsolete ones!
  origin.reset();
  const pool = new SharedFetchPool({ baseFetch: rawFetch, maxCacheBytes: 32 * 1024 * 1024 });
  const sharedControllers = rangesVp1.map(() => new AbortController());
  const vp1Shared = rangesVp1.map((r, i) =>
    pool
      .fetch(origin.url, { headers: { Range: r }, signal: sharedControllers[i].signal })
      .then((x) => x.arrayBuffer())
      .catch(() => null),
  );
  await new Promise((r) => setTimeout(r, 10));
  const tVp2Start3 = performance.now();
  // Start VP2 (joins the 4 shared in-flight ranges) then cancel obsolete VP1 consumers
  const vp2SharedP = Promise.all(
    rangesVp2.map((r) => pool.fetch(origin.url, { headers: { Range: r } }).then((x) => x.arrayBuffer())),
  );
  for (const c of sharedControllers) c.abort();
  await vp2SharedP;
  const vp2MsShared = performance.now() - tVp2Start3;
  await Promise.all(vp1Shared);
  const sharedOrigin = origin.stats();
  const sharedPoolStats = pool.stats();

  return {
    noCancel: {
      originGets: noCancelStats.gets,
      originMiB: Number((noCancelStats.bytesSent / (1024 * 1024)).toFixed(2)),
      vp2TotalMs: Number(vp2MsNoCancel.toFixed(1)),
      vp2Tiles: vp2NoCancel.length,
    },
    naiveAbort: {
      originGets: naiveStats.gets,
      abortedOnWire: naiveStats.abortedOnWire,
      originMiB: Number((naiveStats.bytesSent / (1024 * 1024)).toFixed(2)),
      vp2TotalMs: Number(vp2MsNaive.toFixed(1)),
    },
    refCountedSharedPool: {
      originGets: sharedOrigin.gets,
      abortedOriginFetches: sharedPoolStats.abortedOriginFetches,
      sharedFetchesPreserved: sharedPoolStats.sharedFetchesPreserved,
      originMiB: Number((sharedOrigin.bytesSent / (1024 * 1024)).toFixed(2)),
      vp2TotalMs: Number(vp2MsShared.toFixed(1)),
    },
  };
}

// --- Experiment C: 4-Worker Pool Routing Topology (Round-Robin vs Spatial Affinity vs SharedFetchPool) ---
async function runExpC() {
  async function runTopology(name, picker, useSharedPool) {
    const pool = useSharedPool
      ? new SharedFetchPool({ baseFetch: rawFetch, maxCacheBytes: 32 * 1024 * 1024 })
      : null;
    globalThis.fetch = pool ? pool.fetch.bind(pool) : rawFetch;

    const workers = await Promise.all([0, 1, 2, 3].map((i) => spawnInstance(`${name}_${i}`)));
    origin.reset();
    const t0 = performance.now();
    let ttft = Infinity;
    await Promise.all(
      vp1.map(async (t, idx) => {
        const w = workers[picker(t, idx, workers.length)];
        await w.mod.render_tile(origin.url, t.z, t.x, t.y, '{}');
        const dt = performance.now() - t0;
        if (dt < ttft) ttft = dt;
      }),
    );
    const coldTotalMs = performance.now() - t0;
    const coldOrigin = origin.stats();

    // Pan +1x
    origin.reset();
    const tPan0 = performance.now();
    await Promise.all(
      vp2.map(async (t, idx) => {
        const w = workers[picker(t, idx, workers.length)];
        await w.mod.render_tile(origin.url, t.z, t.x, t.y, '{}');
      }),
    );
    const panTotalMs = performance.now() - tPan0;
    const panOrigin = origin.stats();

    const wasmMemMiB = Number(
      (workers.reduce((a, w) => a + w.memBytes(), 0) / (1024 * 1024)).toFixed(2),
    );
    const cacheMemMiB = pool ? Number((pool.stats().usedBytes / (1024 * 1024)).toFixed(2)) : 0;
    globalThis.fetch = rawFetch;

    return {
      name,
      cold4x4: {
        originGets: coldOrigin.gets,
        originMiB: Number((coldOrigin.bytesSent / (1024 * 1024)).toFixed(2)),
        ttftMs: Number(ttft.toFixed(1)),
        totalMs: Number(coldTotalMs.toFixed(1)),
      },
      panPlus1x: {
        originGets: panOrigin.gets,
        originMiB: Number((panOrigin.bytesSent / (1024 * 1024)).toFixed(2)),
        totalMs: Number(panTotalMs.toFixed(1)),
      },
      wasmPoolMemMiB: wasmMemMiB,
      sharedCacheMemMiB: cacheMemMiB,
      totalMemMiB: Number((wasmMemMiB + cacheMemMiB).toFixed(2)),
    };
  }

  const roundRobin = (_t, idx, n) => idx % n;
  // Same 2x2 super-block spatial affinity as examples/wasm-demo/worker-pool.js (#1322)
  const spatial2x2 = (t, _idx, n) => (((t.x >> 1) + (t.y >> 1) * 2) % n + n) % n;

  return [
    await runTopology('round_robin_isolated', roundRobin, false),
    await runTopology('spatial_2x2_isolated', spatial2x2, false),
    await runTopology('spatial_2x2_shared_pool', spatial2x2, true),
  ];
}

const expA = await runExpA();
const expB = await runExpB();
const expC = await runExpC();

console.log(JSON.stringify({ rttMs, expA, expB, expC }, null, 2));
await origin.close();
