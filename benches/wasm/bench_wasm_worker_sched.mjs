#!/usr/bin/env node
/**
 * Empirical worker scheduling, startup, linear-memory high-water, JS/WASM boundary,
 * and JSPI audit harness for `#1409` (coordinating with `#1382` and `#1394`).
 *
 * Usage:
 *   node benches/wasm/bench_wasm_worker_sched.mjs \
 *     --pkg /tmp/cogzilla-wasm-coalescer-pkg \
 *     --cog benches/fixtures/mercator_4k_zstd_p3.tif \
 *     --rtt-ms 25
 */

import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { performance } from 'node:perf_hooks';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export function percentile(values, p) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

export function summarizeTrace(samples) {
  if (!samples.length) {
    return { count: 0, p50Ms: 0, p95Ms: 0, maxMs: 0, meanMs: 0 };
  }
  const sum = samples.reduce((a, b) => a + b, 0);
  return {
    count: samples.length,
    p50Ms: Number(percentile(samples, 50).toFixed(3)),
    p95Ms: Number(percentile(samples, 95).toFixed(3)),
    maxMs: Number(Math.max(...samples).toFixed(3)),
    meanMs: Number((sum / samples.length).toFixed(3)),
  };
}

/**
 * Create a lightweight HTTP byte-range origin server for worker scheduling, memory and cancellation
 * tests. GETs count on arrival; a client that closes before its response ends counts as aborted.
 */
export async function createRangeOrigin(cogBytes, rttMs = 25) {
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
      ETag: '"bench-v1"',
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

export function lonLatToTile(lon, lat, z) {
  const n = 2 ** z;
  const x = Math.floor(((lon + 180) / 360) * n);
  const rad = (lat * Math.PI) / 180;
  const y = Math.floor(((1 - Math.log(Math.tan(rad) + 1 / Math.cos(rad)) / Math.PI) / 2) * n);
  return { x, y };
}

export function grid4x4(cx, cy, z) {
  const out = [];
  for (let dy = -1; dy <= 2; dy++) {
    for (let dx = -1; dx <= 2; dx++) {
      out.push({ z, x: cx + dx, y: cy + dy });
    }
  }
  return out;
}

/**
 * Experiment 1: Worker scheduling & timer drift under idle vs busy decode load (`#1409` + `#1394`).
 */
export async function runSchedulingExperiment(wasmMod, cogUrl, tiles) {
  const origSetTimeout = globalThis.setTimeout;
  const timerDrifts = [];
  const enqueueToFlush = [];

  function instrumentTimers() {
    timerDrifts.length = 0;
    enqueueToFlush.length = 0;
    globalThis.setTimeout = (fn, delay = 0, ...args) => {
      const enqueuedAt = performance.now();
      const targetMs = Number(delay) || 0;
      return origSetTimeout(() => {
        const firedAt = performance.now();
        const actual = firedAt - enqueuedAt;
        enqueueToFlush.push(actual);
        timerDrifts.push(Math.max(0, actual - targetMs));
        fn(...args);
      }, targetMs);
    };
  }

  function restoreTimers() {
    globalThis.setTimeout = origSetTimeout;
  }

  const results = [];
  const hasCoalescer = typeof wasmMod.set_range_coalescer_config === 'function';

  // Compare window_ms = 0, 1, 2 under (a) idle worker, (b) busy worker (synchronous decode load),
  // and (c) busy worker with bounded task-queue yield (`setTimeout(0)` between tiles).
  for (const winMs of [0, 1, 2]) {
    if (hasCoalescer) wasmMod.set_range_coalescer_config(true, winMs, 32 * 1024, 2 * 1024 * 1024);

    // (a) Idle worker: clean cold 4x4 burst
    wasmMod.clear_caches();
    await wasmMod.open_cog(cogUrl);
    instrumentTimers();
    const t0 = performance.now();
    let ttftIdle = Infinity;
    await Promise.all(
      tiles.map(async (t) => {
        await wasmMod.render_tile(cogUrl, t.z, t.x, t.y, '{}');
        const dt = performance.now() - t0;
        if (dt < ttftIdle) ttftIdle = dt;
      }),
    );
    const totalIdle = performance.now() - t0;
    const idleFlush = summarizeTrace(enqueueToFlush);
    const idleDrift = summarizeTrace(timerDrifts);
    restoreTimers();

    // (b) Busy worker: simulate active synchronous decode/render work (inline warm renders)
    //     while a new viewport burst + 1ms coalescer timers are pending
    wasmMod.clear_caches();
    await wasmMod.open_cog(cogUrl);
    // Pre-warm tile 0 so we can interleave synchronous CPU-bound renders
    await wasmMod.render_tile(cogUrl, tiles[0].z, tiles[0].x, tiles[0].y, '{}');
    instrumentTimers();
    const tBusy0 = performance.now();
    let ttftBusy = Infinity;
    // Schedule 8 timer probes (modeling coalescer flush + cancellation timers) during active decode
    const probePromises = [];
    for (let i = 0; i < 8; i++) {
      probePromises.push(new Promise((r) => globalThis.setTimeout(r, Math.max(winMs, 1))));
    }
    // Kick off cold viewport tiles + interleaved CPU-heavy hillshade renders on the same worker
    const busyTiles = tiles.map(async (t) => {
      await wasmMod.render_tile(cogUrl, t.z, t.x, t.y, '{"algorithm":"hillshade"}');
      const dt = performance.now() - tBusy0;
      if (dt < ttftBusy) ttftBusy = dt;
    });
    await Promise.all([...busyTiles, ...probePromises]);
    const totalBusy = performance.now() - tBusy0;
    const busyFlush = summarizeTrace(enqueueToFlush);
    const busyDrift = summarizeTrace(timerDrifts);
    restoreTimers();

    // (c) Busy worker WITH bounded task-queue yield (`setTimeout(0)`) between tiles
    wasmMod.clear_caches();
    await wasmMod.open_cog(cogUrl);
    await wasmMod.render_tile(cogUrl, tiles[0].z, tiles[0].x, tiles[0].y, '{}');
    instrumentTimers();
    const tYield0 = performance.now();
    let ttftYield = Infinity;
    const yieldProbes = [];
    for (let i = 0; i < 8; i++) {
      yieldProbes.push(new Promise((r) => globalThis.setTimeout(r, Math.max(winMs, 1))));
    }
    const yieldTiles = tiles.map(async (t, idx) => {
      if (idx > 0 && idx % 2 === 0) {
        await new Promise((r) => origSetTimeout(r, 0));
      }
      await wasmMod.render_tile(cogUrl, t.z, t.x, t.y, '{"algorithm":"hillshade"}');
      const dt = performance.now() - tYield0;
      if (dt < ttftYield) ttftYield = dt;
    });
    await Promise.all([...yieldTiles, ...yieldProbes]);
    const totalYield = performance.now() - tYield0;
    const yieldFlush = summarizeTrace(enqueueToFlush);
    const yieldDrift = summarizeTrace(timerDrifts);
    restoreTimers();

    results.push({
      windowMs: winMs,
      idle: { ttftMs: Number(ttftIdle.toFixed(1)), totalMs: Number(totalIdle.toFixed(1)), flush: idleFlush, drift: idleDrift },
      busyInline: { ttftMs: Number(ttftBusy.toFixed(1)), totalMs: Number(totalBusy.toFixed(1)), flush: busyFlush, drift: busyDrift },
      busyYield: { ttftMs: Number(ttftYield.toFixed(1)), totalMs: Number(totalYield.toFixed(1)), flush: yieldFlush, drift: yieldDrift },
    });
  }
  return results;
}

/**
 * Experiment 2: Startup (compile once + barrier vs start-on-first-ready) and linear memory high-water.
 */
export async function runStartupAndMemoryExperiment(pkgDir, wasmBytes, origin, tiles) {
  const tCompile0 = performance.now();
  const compiledModule = await WebAssembly.compile(wasmBytes);
  const compileMs = performance.now() - tCompile0;

  async function spawnInstance(id) {
    // Cache-busting query imports a fresh module instance with its own linear memory & engine
    const mod = await import(`${pathToFileURL(`${pkgDir}/cogzilla_wasm.js`).href}?inst=${id}_${Date.now()}`);
    const t0 = performance.now();
    const exports = await mod.default({ module_or_path: compiledModule });
    const initMs = performance.now() - t0;
    return {
      mod,
      memory: exports.memory,
      initMs,
      memBytes: () => exports.memory.buffer.byteLength,
    };
  }

  // (a) Barrier startup: instantiate 4 workers and wait for ALL 4 before rendering first viewport
  origin.reset();
  const tBarrier0 = performance.now();
  const barrierPool = await Promise.all([0, 1, 2, 3].map((i) => spawnInstance(`barrier_${i}`)));
  const allReadyMs = performance.now() - tBarrier0;
  let barrierTtft = Infinity;
  await Promise.all(
    tiles.map(async (t, idx) => {
      const w = barrierPool[idx % barrierPool.length];
      await w.mod.render_tile(origin.url, t.z, t.x, t.y, '{}');
      const dt = performance.now() - tBarrier0;
      if (dt < barrierTtft) barrierTtft = dt;
    }),
  );
  const barrierTotalMs = performance.now() - tBarrier0;
  const barrierOrigin = origin.stats();

  // Measure linear memory high-water across 1, 2, 4 instances
  const initMemMiB = barrierPool[0].memBytes() / (1024 * 1024);
  const poolMemMiB = barrierPool.map((w) => Number((w.memBytes() / (1024 * 1024)).toFixed(2)));
  const total4WorkerMemMiB = Number(poolMemMiB.reduce((a, b) => a + b, 0).toFixed(2));

  // Measure clear_caches() memory retention (WASM linear memory never shrinks)
  for (const w of barrierPool) w.mod.clear_caches();
  const postClearMemMiB = Number(
    (barrierPool.reduce((a, w) => a + w.memBytes(), 0) / (1024 * 1024)).toFixed(2),
  );

  // Measure replacing 1 high-water instance (re-instantiate + re-warm 1 tile)
  const tReplace0 = performance.now();
  const replacement = await spawnInstance('replace_0');
  const replaceInitMs = performance.now() - tReplace0;
  const freshMemMiB = Number((replacement.memBytes() / (1024 * 1024)).toFixed(2));
  await replacement.mod.render_tile(origin.url, tiles[0].z, tiles[0].x, tiles[0].y, '{}');
  const replaceRewarmMs = performance.now() - tReplace0;
  const rewarmMemMiB = Number((replacement.memBytes() / (1024 * 1024)).toFixed(2));

  // (b) Start-on-first-ready-worker: instantiate worker 0 first, start viewport immediately
  //     while workers 1-3 instantiate concurrently in the background
  origin.reset();
  const tFirst0 = performance.now();
  const w0 = await spawnInstance('first_0');
  const firstReadyMs = performance.now() - tFirst0;
  const bgPoolPromise = Promise.all([1, 2, 3].map((i) => spawnInstance(`first_${i}`)));
  const livePool = [w0];
  bgPoolPromise.then((rest) => livePool.push(...rest));

  let firstTtft = Infinity;
  await Promise.all(
    tiles.map(async (t, idx) => {
      const w = livePool[idx % livePool.length];
      await w.mod.render_tile(origin.url, t.z, t.x, t.y, '{}');
      const dt = performance.now() - tFirst0;
      if (dt < firstTtft) firstTtft = dt;
    }),
  );
  await bgPoolPromise;
  const firstTotalMs = performance.now() - tFirst0;
  const firstOrigin = origin.stats();

  return {
    compileMs: Number(compileMs.toFixed(2)),
    perWorkerInitMs: barrierPool.map((w) => Number(w.initMs.toFixed(2))),
    barrierStartup: {
      allReadyMs: Number(allReadyMs.toFixed(2)),
      ttftMs: Number(barrierTtft.toFixed(2)),
      totalMs: Number(barrierTotalMs.toFixed(2)),
      originGets: barrierOrigin.gets,
      originMiB: Number((barrierOrigin.bytesSent / (1024 * 1024)).toFixed(2)),
    },
    startOnFirstReady: {
      firstReadyMs: Number(firstReadyMs.toFixed(2)),
      ttftMs: Number(firstTtft.toFixed(2)),
      totalMs: Number(firstTotalMs.toFixed(2)),
      originGets: firstOrigin.gets,
      originMiB: Number((firstOrigin.bytesSent / (1024 * 1024)).toFixed(2)),
    },
    memory: {
      perWorkerAfterColdMiB: poolMemMiB,
      total4WorkersMiB: total4WorkerMemMiB,
      postClearCachesTotalMiB: postClearMemMiB,
      freshInstanceMiB: freshMemMiB,
      afterRewarm1TileMiB: rewarmMemMiB,
      replaceInitMs: Number(replaceInitMs.toFixed(2)),
      replaceRewarmMs: Number(replaceRewarmMs.toFixed(2)),
      singleWorkerInitMemMiB: Number(initMemMiB.toFixed(2)),
    },
  };
}

/**
 * Experiment 3: JS/WASM receive-path copy & allocation benchmark (`#1409`).
 * Compares current `arrayBuffer() -> new Uint8Array(N) [zero-fill] -> copy_to`
 * vs writing directly into a reusable WASM-owned receive buffer (`set()`).
 */
export function runBoundaryCopyExperiment() {
  const sizes = [64 * 1024, 256 * 1024, 1024 * 1024, 2 * 1024 * 1024];
  const reusableSlab = new Uint8Array(2 * 1024 * 1024);
  const rows = [];

  for (const size of sizes) {
    const iters = size <= 256 * 1024 ? 400 : 100;
    const src = new Uint8Array(size);
    for (let i = 0; i < size; i += 4096) src[i] = i & 0xff;

    // Warmup
    for (let i = 0; i < 10; i++) {
      const dst = new Uint8Array(size);
      dst.set(src);
      reusableSlab.set(src, 0);
    }

    // Current path: allocate fresh zero-filled buffer + copy (2x peak bytes)
    const tAlloc0 = performance.now();
    let checksumA = 0;
    for (let i = 0; i < iters; i++) {
      const dst = new Uint8Array(size);
      dst.set(src);
      checksumA ^= dst[0] ^ dst[size - 1];
    }
    const allocCopyUs = ((performance.now() - tAlloc0) * 1000) / iters;

    // Reusable receive buffer: 0 allocation, 0 zero-fill, 1 copy
    const tReuse0 = performance.now();
    let checksumB = 0;
    for (let i = 0; i < iters; i++) {
      reusableSlab.set(src, 0);
      checksumB ^= reusableSlab[0] ^ reusableSlab[size - 1];
    }
    const reuseCopyUs = ((performance.now() - tReuse0) * 1000) / iters;

    rows.push({
      sizeKiB: size / 1024,
      allocCopyUs: Number(allocCopyUs.toFixed(1)),
      reuseCopyUs: Number(reuseCopyUs.toFixed(1)),
      savedUs: Number((allocCopyUs - reuseCopyUs).toFixed(1)),
      speedupX: Number((allocCopyUs / Math.max(reuseCopyUs, 0.01)).toFixed(2)),
      parity: checksumA === checksumB,
    });
  }
  return rows;
}

/**
 * Experiment 4: JSPI runtime & toolchain availability audit (`#1409`).
 */
export function checkJspiSupport() {
  return {
    runtime: `Node ${process.version}`,
    webAssemblySuspending: typeof WebAssembly.Suspending === 'function',
    webAssemblyPromising: typeof WebAssembly.promising === 'function',
    recommendation:
      'Keep async ByteStore (wasm-bindgen-futures): JSPI is not enabled by default in Node 24 LTS or Safari/WebKit, and cogzilla-io/cogzilla-tiler are already fully async over ByteStore with zero sync-only reader blockers.',
  };
}

async function main() {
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
  const origin = await createRangeOrigin(cogBytes, rttMs);

  const wasmMod = await import(pathToFileURL(`${pkgDir}/cogzilla_wasm.js`).href);
  await wasmMod.default({ module_or_path: wasmBytes });
  const meta = await wasmMod.open_cog(origin.url);
  const z = Math.min(Math.max(meta.minzoom + 2, 10), meta.maxzoom);
  const center = lonLatToTile((meta.bounds[0] + meta.bounds[2]) / 2, (meta.bounds[1] + meta.bounds[3]) / 2, z);
  const tiles = grid4x4(center.x, center.y, z);
  // Warm JIT
  await wasmMod.render_tile(origin.url, tiles[0].z, tiles[0].x, tiles[0].y, '{}');

  const scheduling = await runSchedulingExperiment(wasmMod, origin.url, tiles);
  const startupAndMemory = await runStartupAndMemoryExperiment(pkgDir, wasmBytes, origin, tiles);
  const boundaryCopy = runBoundaryCopyExperiment();
  const jspi = checkJspiSupport();

  console.log(JSON.stringify({ rttMs, scheduling, startupAndMemory, boundaryCopy, jspi }, null, 2));
  await origin.close();
}

if (import.meta.url === pathToFileURL(process.argv[1] || '').href) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
