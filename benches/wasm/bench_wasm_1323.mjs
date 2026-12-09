#!/usr/bin/env node
/**
 * Reproducible Node/V8 benchmark suite for GitHub Issue #1323:
 *   - Zero-copy `WasmTileView` (`render_tile_*_view_with_handle*`)
 *   - Batched `WasmTileBatch` (`render_tiles_batch_with_handle*`)
 *   - Baseline owned per-tile exports (`render_tile_*_with_handle*` & inline JSON)
 *
 * Benchmarks 16-tile (4×4), 32-tile (8×4), and 64-tile (8×8) viewports against 2048×2048 tiled
 * EPSG:3857 GeoTIFFs (64 distinct 256×256 internal compressed tiles), plus `Cache-Control: no-store`
 * HTTP range revalidation via `createCountingOrigin`.
 */

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { deflateSync } from 'node:zlib';

import { createCountingOrigin } from './bench_wasm_io.mjs';

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(THIS_DIR, '../..');

/** Pack an array of `{ z, x, y }` or `[z, x, y]` coordinates into a flat `Uint32Array`. */
export function packTileCoords(tiles) {
  const out = new Uint32Array(tiles.length * 3);
  for (let i = 0; i < tiles.length; i++) {
    const t = tiles[i];
    if (Array.isArray(t)) {
      out[i * 3] = t[0];
      out[i * 3 + 1] = t[1];
      out[i * 3 + 2] = t[2];
    } else {
      out[i * 3] = t.z;
      out[i * 3 + 1] = t.x;
      out[i * 3 + 2] = t.y;
    }
  }
  return out;
}

/** Generate a deterministic 1:1 native-resolution viewport grid (`16`, `32`, or `64` tiles at `z = 3`). */
export function buildViewportCoords(count) {
  const cols = count <= 16 ? 4 : 8;
  const rows = Math.ceil(count / cols);
  const out = [];
  for (let y = 0; y < rows && out.length < count; y++) {
    for (let x = 0; x < cols && out.length < count; x++) {
      out.push({ z: 3, x, y });
    }
  }
  return out;
}

/** Build a spec-compliant tiled EPSG:3857 GeoTIFF covering the full WebMercator world extent. */
export function buildSyntheticMercatorCog({
  width = 2048,
  height = 2048,
  tileSize = 256,
  sampleType = 'u8',
  bands = 3,
  compression = 8,
  predictor = 2,
  seed = 1,
  constantValue = null,
} = {}) {
  const isF32 = sampleType === 'f32';
  const bps = isF32 ? 32 : 8;
  const sampleFormat = isF32 ? 3 : 1;
  const photo = bands === 3 ? 2 : 1;
  const bytesPerSample = bps / 8;
  const tilesX = Math.ceil(width / tileSize);
  const tilesY = Math.ceil(height / tileSize);
  const numTiles = tilesX * tilesY;

  const encodedTiles = [];
  for (let ty = 0; ty < tilesY; ty++) {
    for (let tx = 0; tx < tilesX; tx++) {
      const tileBytes = new Uint8Array(tileSize * tileSize * bands * bytesPerSample);
      if (isF32) {
        const dv = new DataView(tileBytes.buffer);
        for (let r = 0; r < tileSize; r++) {
          const gy = ty * tileSize + r;
          for (let c = 0; c < tileSize; c++) {
            const gx = tx * tileSize + c;
            const elev =
              1800.0 +
              900.0 * Math.sin(gx * 0.015 + seed) * Math.cos(gy * 0.013 - seed) +
              350.0 * Math.sin((gx + gy) * 0.04 + seed * 0.5) +
              95.0 * Math.cos((gx - gy) * 0.11);
            for (let b = 0; b < bands; b++) {
              const idx = ((r * tileSize + c) * bands + b) * 4;
              dv.setFloat32(idx, constantValue !== null ? constantValue : Math.max(1.0, elev + b * 40.0), true);
            }
          }
        }
        if (predictor === 3) {
          const rowSamples = tileSize * bands;
          const rowBytes = rowSamples * 4;
          const out = new Uint8Array(tileBytes.length);
          const shuffled = new Uint8Array(rowBytes);
          for (let r = 0; r < tileSize; r++) {
            const rowOff = r * rowBytes;
            for (let s = 0; s < rowSamples; s++) {
              const base = rowOff + s * 4;
              shuffled[s] = tileBytes[base + 3];
              shuffled[rowSamples + s] = tileBytes[base + 2];
              shuffled[2 * rowSamples + s] = tileBytes[base + 1];
              shuffled[3 * rowSamples + s] = tileBytes[base];
            }
            out[rowOff] = shuffled[0];
            for (let i = 1; i < rowBytes; i++) out[rowOff + i] = (shuffled[i] - shuffled[i - 1]) & 0xff;
          }
          tileBytes.set(out);
        }
      } else {
        for (let r = 0; r < tileSize; r++) {
          const gy = ty * tileSize + r;
          for (let c = 0; c < tileSize; c++) {
            const gx = tx * tileSize + c;
            const baseOff = (r * tileSize + c) * bands;
            for (let b = 0; b < bands; b++) {
              tileBytes[baseOff + b] = (gx * (3 + b) + gy * (5 - b) + (tx * 17 + ty * 31 + seed * 37)) & 0xff;
            }
          }
        }
        if (predictor === 2) {
          const rowBytes = tileSize * bands;
          for (let r = 0; r < tileSize; r++) {
            const rowOff = r * rowBytes;
            for (let i = rowBytes - 1; i >= bands; i--) {
              tileBytes[rowOff + i] = (tileBytes[rowOff + i] - tileBytes[rowOff + i - bands]) & 0xff;
            }
          }
        }
      }
      encodedTiles.push(compression === 8 ? new Uint8Array(deflateSync(tileBytes)) : tileBytes);
    }
  }

  const HALF = 20037508.342789244;
  const pixelScale = new Float64Array([(2 * HALF) / width, (2 * HALF) / height, 0.0]);
  const tiepoint = new Float64Array([0, 0, 0, -HALF, HALF, 0]);
  const geoKeys = new Uint16Array([1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857]);
  const extraBuffers = [];
  const addExtra = (u8) => (extraBuffers.push(u8), extraBuffers.length - 1);
  const entries = [];
  const pushTag = (tag, type, count, val, isExtra = false) => entries.push({ tag, type, count, val, isExtra });

  pushTag(256, 4, 1, width);
  pushTag(257, 4, 1, height);
  pushTag(258, 3, bands, bands === 1 ? bps : addExtra(new Uint8Array(new Uint16Array(bands).fill(bps).buffer)), bands > 1);
  pushTag(259, 3, 1, compression);
  pushTag(262, 3, 1, photo);
  pushTag(277, 3, 1, bands);
  pushTag(284, 3, 1, 1);
  pushTag(317, 3, 1, predictor);
  pushTag(322, 4, 1, tileSize);
  pushTag(323, 4, 1, tileSize);
  const tileOffsetsIdx = addExtra(new Uint8Array(numTiles * 4));
  const tileCountsArr = new Uint32Array(encodedTiles.map((t) => t.byteLength));
  pushTag(324, 4, numTiles, tileOffsetsIdx, true);
  pushTag(325, 4, numTiles, addExtra(new Uint8Array(tileCountsArr.buffer)), true);
  pushTag(339, 3, bands, bands === 1 ? sampleFormat : addExtra(new Uint8Array(new Uint16Array(bands).fill(sampleFormat).buffer)), bands > 1);
  pushTag(33550, 12, 3, addExtra(new Uint8Array(pixelScale.buffer)), true);
  pushTag(33922, 12, 6, addExtra(new Uint8Array(tiepoint.buffer)), true);
  pushTag(34735, 3, geoKeys.length, addExtra(new Uint8Array(geoKeys.buffer)), true);
  entries.sort((a, b) => a.tag - b.tag);

  const ifdOffset = 8;
  let cursor = ifdOffset + 2 + entries.length * 12 + 4;
  const extraOffsets = extraBuffers.map((b) => {
    cursor = (cursor + 3) & ~3;
    const off = cursor;
    cursor += b.byteLength;
    return off;
  });
  const tileOffsetsArr = new Uint32Array(numTiles);
  for (let i = 0; i < numTiles; i++) {
    cursor = (cursor + 3) & ~3;
    tileOffsetsArr[i] = cursor;
    cursor += encodedTiles[i].byteLength;
  }
  extraBuffers[tileOffsetsIdx] = new Uint8Array(tileOffsetsArr.buffer);

  const totalBytes = new Uint8Array(cursor);
  const dv = new DataView(totalBytes.buffer);
  totalBytes[0] = 0x49;
  totalBytes[1] = 0x49;
  dv.setUint16(2, 42, true);
  dv.setUint32(4, ifdOffset, true);
  let p = ifdOffset;
  dv.setUint16(p, entries.length, true);
  p += 2;
  for (const e of entries) {
    dv.setUint16(p, e.tag, true);
    dv.setUint16(p + 2, e.type, true);
    dv.setUint32(p + 4, e.count, true);
    if (e.isExtra) dv.setUint32(p + 8, extraOffsets[e.val], true);
    else if (e.type === 3 && e.count === 1) {
      dv.setUint16(p + 8, e.val, true);
      dv.setUint16(p + 10, 0, true);
    } else dv.setUint32(p + 8, e.val, true);
    p += 12;
  }
  dv.setUint32(p, 0, true);
  for (let i = 0; i < extraBuffers.length; i++) totalBytes.set(extraBuffers[i], extraOffsets[i]);
  for (let i = 0; i < numTiles; i++) totalBytes.set(encodedTiles[i], tileOffsetsArr[i]);
  return totalBytes;
}

function consumePixels(u8) {
  let acc = 0;
  for (let i = 0; i < u8.byteLength; i += 64) acc = (acc + u8[i]) | 0;
  if (u8.byteLength > 0) acc = (acc + u8[u8.byteLength - 1]) | 0;
  return acc;
}

function summarize(samples, tileCount) {
  const sorted = [...samples].sort((a, b) => a - b);
  const n = sorted.length;
  const median = n % 2 === 1 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
  const p95 = sorted[Math.min(n - 1, Math.floor(0.95 * (n - 1)))];
  const mean = sorted.reduce((a, b) => a + b, 0) / n;
  return {
    iters: n,
    tiles: tileCount,
    min_ms: Number(sorted[0].toFixed(3)),
    median_ms: Number(median.toFixed(3)),
    mean_ms: Number(mean.toFixed(3)),
    p95_ms: Number(p95.toFixed(3)),
    tiles_per_sec: Number(((tileCount * 1000) / median).toFixed(1)),
  };
}

function parseArgs(argv) {
  const args = { pkg: null, wasm: null, iters: 15, warmup: 5, coldIters: 7, httpRttMs: 5, json: null, quiet: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--pkg') args.pkg = argv[++i];
    else if (a === '--wasm') args.wasm = argv[++i];
    else if (a === '--iters') args.iters = Number(argv[++i]);
    else if (a === '--warmup') args.warmup = Number(argv[++i]);
    else if (a === '--cold-iters') args.coldIters = Number(argv[++i]);
    else if (a === '--rtt-ms') args.httpRttMs = Number(argv[++i]);
    else if (a === '--json') args.json = argv[++i];
    else if (a === '--quiet') args.quiet = true;
    else if (a === '--help' || a === '-h') {
      console.log('Usage: node benches/wasm/bench_wasm_1323.mjs [--pkg <dir>] [--iters N] [--cold-iters N] [--rtt-ms ms] [--json <path>]');
      process.exit(0);
    } else throw new Error(`Unknown flag: ${a}`);
  }
  return args;
}

export async function runViewportBenchmarks(rawArgs = []) {
  const args = Array.isArray(rawArgs) ? parseArgs(rawArgs) : rawArgs;
  let pkgDir = args.pkg;
  if (!pkgDir && args.wasm) {
    pkgDir = join(tmpdir(), `cogzilla-wasm-bench-1323-pkg-${process.pid}`);
    mkdirSync(pkgDir, { recursive: true });
    execFileSync('wasm-bindgen', ['--target', 'web', '--out-dir', pkgDir, resolve(args.wasm)], { stdio: 'pipe' });
  }
  if (!pkgDir) {
    const defaultWasm = join(REPO_ROOT, 'target/wasm32-unknown-unknown/release/cogzilla_wasm.wasm');
    execFileSync('cargo', ['build', '--target', 'wasm32-unknown-unknown', '--release', '--locked', '-p', 'cogzilla-wasm'], {
      cwd: REPO_ROOT,
      env: { ...process.env, CARGO_INCREMENTAL: '0', RUSTFLAGS: `${process.env.RUSTFLAGS || ''} -C target-feature=+simd128`.trim() },
      stdio: 'pipe',
    });
    pkgDir = join(tmpdir(), `cogzilla-wasm-bench-1323-pkg-${process.pid}`);
    mkdirSync(pkgDir, { recursive: true });
    execFileSync('wasm-bindgen', ['--target', 'web', '--out-dir', pkgDir, defaultWasm], { cwd: REPO_ROOT, stdio: 'pipe' });
  }
  pkgDir = resolve(pkgDir);
  const jsPath = join(pkgDir, 'cogzilla_wasm.js');
  const wasmPath = join(pkgDir, 'cogzilla_wasm_bg.wasm');
  if (!existsSync(jsPath) || !existsSync(wasmPath)) {
    throw new Error(`Missing wasm-bindgen package in ${pkgDir} (pass --pkg or --wasm)`);
  }

  const mod = await import(`${pathToFileURL(jsPath).href}?t=${Date.now()}`);
  const wasmBytes = readFileSync(wasmPath);
  const exports = await mod.default({ module_or_path: wasmBytes });
  const memory = exports.memory;

  const initialMemBytes = memory.buffer.byteLength;
  let peakMemBytes = initialMemBytes;
  let lastMemBytes = initialMemBytes;
  let growEvents = 0;
  const sampleMem = () => {
    const cur = memory.buffer.byteLength;
    if (cur > lastMemBytes) {
      growEvents += 1;
      lastMemBytes = cur;
    }
    if (cur > peakMemBytes) peakMemBytes = cur;
    return cur;
  };

  const rgb2k = buildSyntheticMercatorCog({ width: 2048, height: 2048, sampleType: 'u8', bands: 3, compression: 8, predictor: 2, seed: 7 });
  const dem2k = buildSyntheticMercatorCog({ width: 2048, height: 2048, sampleType: 'f32', bands: 1, compression: 8, predictor: 3, seed: 11 });
  mod.register_local_cog('local://rgb2k.tif', rgb2k);
  mod.register_local_cog('local://dem2k.tif', dem2k);
  sampleMem();

  const hNearest = mod.compile_render_options(JSON.stringify({ reproject: 'nearest' }));
  const hBilinear = mod.compile_render_options(JSON.stringify({ reproject: 'bilinear' }));
  const hDemHill = mod.compile_render_options(JSON.stringify({ algorithm: 'hillshade', reproject: 'bilinear' }));
  const exprVmJson = JSON.stringify({
    expression: '(b1 - 1000.0) / (b1 + 1000.0)',
    rescale: [-0.5, 0.8],
    colormap_name: 'viridis',
    color_formula: 'Gamma R 1.15',
    reproject: 'bilinear',
  });
  const hExprVm = mod.compile_render_options(exprVmJson);

  // 1. Pure host-copy vs zero-copy view microbenchmark on a live 256 KiB pinned tile (64 × 256 KiB = 16 MiB)
  const pinnedSingle = await mod.render_tile_rgba_view_with_handle('local://rgb2k.tif', 3, 0, 0, hBilinear);
  let sink = 0;
  for (let i = 0; i < 64; i++) sink ^= consumePixels(pinnedSingle.copy_to_owned()) ^ consumePixels(pinnedSingle.as_view());
  const copy64Samples = [];
  const view64Samples = [];
  for (let it = 0; it < 80; it++) {
    let t0 = performance.now();
    for (let k = 0; k < 64; k++) {
      const owned = pinnedSingle.copy_to_owned();
      sink ^= owned[0] ^ owned[owned.byteLength - 1];
    }
    copy64Samples.push(performance.now() - t0);
    t0 = performance.now();
    for (let k = 0; k < 64; k++) {
      const view = pinnedSingle.as_view();
      sink ^= view[0] ^ view[view.byteLength - 1];
    }
    view64Samples.push(performance.now() - t0);
  }
  pinnedSingle.free();

  const rows = [];
  async function measureMode({ viewport, workload, cacheMode, apiMode, boundaryCalls, jsCopiedBytes, warmup, iters, beforeIter, fn }) {
    for (let i = 0; i < warmup; i++) {
      if (beforeIter) beforeIter();
      sink ^= await fn();
      sampleMem();
    }
    const memBefore = sampleMem();
    const samples = [];
    for (let i = 0; i < iters; i++) {
      if (beforeIter) beforeIter();
      const t0 = performance.now();
      sink ^= await fn();
      samples.push(performance.now() - t0);
      sampleMem();
    }
    const memAfter = sampleMem();
    rows.push({
      viewport,
      workload,
      cache_mode: cacheMode,
      api_mode: apiMode,
      ...summarize(samples, viewport),
      boundary_calls: boundaryCalls,
      js_copied_mib: Number((jsCopiedBytes / 1048576).toFixed(2)),
      wasm_mem_mib: Number((memAfter / 1048576).toFixed(2)),
      wasm_mem_delta_kib: Number(((memAfter - memBefore) / 1024).toFixed(1)),
    });
  }

  // Declarative runners eliminating per-workload boilerplate
  const runOwnedU8 = (fnRender, url, tiles, handle) => async () => {
    let reqId = 10_000;
    const sums = await Promise.all(tiles.map(async (t) => consumePixels(await fnRender(reqId++, url, t.z, t.x, t.y, handle))));
    let acc = 0;
    for (const s of sums) acc ^= s;
    return acc;
  };
  const runViewU8 = (fnRender, url, tiles, handle) => async () => {
    let reqId = 20_000;
    const sums = await Promise.all(
      tiles.map(async (t) => {
        const v = await fnRender(reqId++, url, t.z, t.x, t.y, handle);
        const c = consumePixels(v.as_view());
        v.free();
        return c;
      }),
    );
    let acc = 0;
    for (const s of sums) acc ^= s;
    return acc;
  };
  const runBatchSlotsU8 = (url, packed, count, handle, fmt) => async () => {
    const batch = await mod.render_tiles_batch_with_handle_cancelable(30_000, url, packed, handle, fmt);
    let acc = 0;
    for (let i = 0; i < count; i++) acc ^= consumePixels(batch.tile_view(i));
    batch.free();
    return acc;
  };

  // 2. Viewport Matrix: 16, 32, and 64 tiles
  for (const count of [16, 32, 64]) {
    const tiles = buildViewportCoords(count);
    const packed = packTileCoords(tiles);
    const rgbaTotalBytes = count * 256 * 256 * 4;

    // Pre-warm viewport and verify exact byte-for-byte per-slot parity outside timed loops
    const bWarm = await mod.render_tiles_batch_with_handle('local://rgb2k.tif', packed, hBilinear, 'rgba');
    assert.equal(bWarm.ok_count(), count);
    for (let i = 0; i < count; i++) {
      const t = tiles[i];
      const ownedTile = await mod.render_tile_rgba_with_handle('local://rgb2k.tif', t.z, t.x, t.y, hBilinear);
      const v = await mod.render_tile_rgba_view_with_handle('local://rgb2k.tif', t.z, t.x, t.y, hBilinear);
      assert.equal(Buffer.compare(v.as_view(), ownedTile), 0, `WasmTileView mismatch at slot ${i}`);
      assert.equal(Buffer.compare(bWarm.tile_view(i), ownedTile), 0, `WasmTileBatch mismatch at slot ${i}`);
      v.free();
    }
    bWarm.free();
    (await mod.render_tiles_batch_with_handle('local://dem2k.tif', packed, hDemHill, 'rgba')).free();

    const bPng = await mod.render_tiles_batch_with_handle('local://rgb2k.tif', packed, hBilinear, 'png');
    const pngTotalBytes = bPng.payload_len();
    bPng.free();

    const flushCold = (alias, bytes) => () => {
      mod.set_block_cache_bytes(1024 * 1024);
      mod.set_block_cache_bytes(64 * 1024 * 1024);
      mod.register_local_cog(alias, bytes);
    };

    // Warm Float32 Data Tiles (`dem_nearest_f32` — WebGL2 `R32F` shader upload fast path)
    await measureMode({
      viewport: count,
      workload: 'dem_nearest_f32',
      cacheMode: 'warm',
      apiMode: 'owned_per_tile',
      boundaryCalls: count,
      jsCopiedBytes: rgbaTotalBytes,
      warmup: args.warmup,
      iters: args.iters,
      fn: async () => {
        let reqId = 9_000;
        const arrs = await Promise.all(tiles.map((t) => mod.render_tile_f32_with_handle_cancelable(reqId++, 'local://dem2k.tif', t.z, t.x, t.y, hNearest)));
        let acc = 0;
        for (const u8 of arrs) {
          const f32 = new Float32Array(u8.buffer, u8.byteOffset, u8.byteLength >> 2);
          acc ^= (f32[0] | 0) ^ (f32[f32.length - 1] | 0);
        }
        return acc;
      },
    });
    await measureMode({
      viewport: count,
      workload: 'dem_nearest_f32',
      cacheMode: 'warm',
      apiMode: 'zero_copy_view',
      boundaryCalls: count * 3,
      jsCopiedBytes: 0,
      warmup: args.warmup,
      iters: args.iters,
      fn: async () => {
        let reqId = 19_000;
        const views = await Promise.all(tiles.map((t) => mod.render_tile_f32_view_with_handle_cancelable(reqId++, 'local://dem2k.tif', t.z, t.x, t.y, hNearest)));
        let acc = 0;
        for (const v of views) {
          const f32 = v.as_f32_view();
          acc ^= (f32[0] | 0) ^ (f32[f32.length - 1] | 0);
          v.free();
        }
        return acc;
      },
    });
    await measureMode({
      viewport: count,
      workload: 'dem_nearest_f32',
      cacheMode: 'warm',
      apiMode: 'batch_zero_copy',
      boundaryCalls: count + 2,
      jsCopiedBytes: 0,
      warmup: args.warmup,
      iters: args.iters,
      fn: async () => {
        const batch = await mod.render_tiles_batch_with_handle_cancelable(29_000, 'local://dem2k.tif', packed, hNearest, 'f32');
        let acc = 0;
        for (let i = 0; i < count; i++) {
          const f32 = batch.tile_f32_view(i);
          acc ^= (f32[0] | 0) ^ (f32[f32.length - 1] | 0);
        }
        batch.free();
        return acc;
      },
    });

    // Standard U8 RGBA / PNG warm & cold-decode suite
    const suite = [
      { wl: 'rgb_nearest_rgba', cache: 'warm', url: 'local://rgb2k.tif', h: hNearest, fmt: 'rgba', bytes: rgbaTotalBytes, arena: false },
      { wl: 'rgb_bilinear_rgba', cache: 'warm', url: 'local://rgb2k.tif', h: hBilinear, fmt: 'rgba', bytes: rgbaTotalBytes, arena: true },
      { wl: 'rgb_bilinear_png', cache: 'warm', url: 'local://rgb2k.tif', h: hBilinear, fmt: 'png', bytes: pngTotalBytes, arena: false },
      { wl: 'rgb_deflate_p2_rgba', cache: 'cold_decode', url: 'local://cold_rgb2k.tif', h: hBilinear, fmt: 'rgba', bytes: rgbaTotalBytes, before: flushCold('local://cold_rgb2k.tif', rgb2k) },
      { wl: 'dem_hillshade_p3_rgba', cache: 'cold_decode', url: 'local://cold_dem2k.tif', h: hDemHill, fmt: 'rgba', bytes: rgbaTotalBytes, before: flushCold('local://cold_dem2k.tif', dem2k) },
    ];

    for (const s of suite) {
      const isPng = s.fmt === 'png';
      const warmup = s.cache === 'warm' ? args.warmup : 2;
      const iters = s.cache === 'warm' ? args.iters : args.coldIters;
      const fnOwned = isPng ? mod.render_tile_with_handle_cancelable : mod.render_tile_rgba_with_handle_cancelable;
      const fnView = isPng ? mod.render_tile_view_with_handle_cancelable : mod.render_tile_rgba_view_with_handle_cancelable;

      await measureMode({ viewport: count, workload: s.wl, cacheMode: s.cache, apiMode: 'owned_per_tile', boundaryCalls: count, jsCopiedBytes: s.bytes, warmup, iters, beforeIter: s.before, fn: runOwnedU8(fnOwned, s.url, tiles, s.h) });
      await measureMode({ viewport: count, workload: s.wl, cacheMode: s.cache, apiMode: 'zero_copy_view', boundaryCalls: count * 3, jsCopiedBytes: 0, warmup, iters, beforeIter: s.before, fn: runViewU8(fnView, s.url, tiles, s.h) });
      await measureMode({ viewport: count, workload: s.wl, cacheMode: s.cache, apiMode: 'batch_zero_copy', boundaryCalls: count + 2, jsCopiedBytes: 0, warmup, iters, beforeIter: s.before, fn: runBatchSlotsU8(s.url, packed, count, s.h, s.fmt) });
      if (s.arena) {
        await measureMode({
          viewport: count,
          workload: s.wl,
          cacheMode: s.cache,
          apiMode: 'batch_arena_view',
          boundaryCalls: 3,
          jsCopiedBytes: 0,
          warmup,
          iters,
          fn: async () => {
            const batch = await mod.render_tiles_batch_with_handle_cancelable(31_500, s.url, packed, s.h, 'rgba');
            const acc = consumePixels(batch.payload_view());
            batch.free();
            return acc;
          },
        });
      }
    }

    // Warm Expression VM + ColorFormula (inline JSON vs compiled handle vs batch)
    await measureMode({
      viewport: count,
      workload: 'expr_vm_formula_rgba',
      cacheMode: 'warm',
      apiMode: 'owned_inline_json',
      boundaryCalls: count,
      jsCopiedBytes: rgbaTotalBytes,
      warmup: args.warmup,
      iters: args.iters,
      fn: async () => {
        const sums = await Promise.all(tiles.map(async (t) => consumePixels(await mod.render_tile_rgba('local://dem2k.tif', t.z, t.x, t.y, exprVmJson))));
        let acc = 0;
        for (const s of sums) acc ^= s;
        return acc;
      },
    });
    await measureMode({ viewport: count, workload: 'expr_vm_formula_rgba', cacheMode: 'warm', apiMode: 'owned_per_tile', boundaryCalls: count, jsCopiedBytes: rgbaTotalBytes, warmup: args.warmup, iters: args.iters, fn: runOwnedU8(mod.render_tile_rgba_with_handle_cancelable, 'local://dem2k.tif', tiles, hExprVm) });
    await measureMode({ viewport: count, workload: 'expr_vm_formula_rgba', cacheMode: 'warm', apiMode: 'batch_zero_copy', boundaryCalls: count + 2, jsCopiedBytes: 0, warmup: args.warmup, iters: args.iters, fn: runBatchSlotsU8('local://dem2k.tif', packed, count, hExprVm, 'rgba') });
  }

  // 3. Remote HTTP Range Origin (`Cache-Control: no-store`) 32-tile viewport via shared `createCountingOrigin`
  const origin = await createCountingOrigin({
    files: new Map([['/dem_2k.tif', Buffer.from(dem2k)]]),
    rttMs: args.httpRttMs,
    cacheControl: 'no-store',
    exposeContentRange: true,
  });
  let httpComparison = null;
  try {
    const url = `${origin.baseUrl}/dem_2k.tif`;
    const tiles32 = buildViewportCoords(32);
    const packed32 = packTileCoords(tiles32);
    const hHttp = mod.compile_render_options(JSON.stringify({ algorithm: 'hillshade', reproject: 'bilinear' }));

    await mod.open_cog(url);
    origin.resetStats();
    const tCold0 = performance.now();
    const coldBatch = await mod.render_tiles_batch_with_handle(url, packed32, hHttp, 'rgba');
    const coldBatchMs = performance.now() - tCold0;
    const coldHttp = origin.snapshotStats();
    assert.equal(coldBatch.ok_count(), 32);
    for (let i = 0; i < 32; i++) sink ^= consumePixels(coldBatch.tile_view(i));
    coldBatch.free();

    const httpIters = 5;
    const runHttp = async (fn) => {
      const samples = [];
      let snap = null;
      for (let it = 0; it < httpIters; it++) {
        origin.resetStats();
        const t0 = performance.now();
        await fn();
        samples.push(performance.now() - t0);
        snap = origin.snapshotStats();
      }
      return { ms: summarize(samples, 32).median_ms, gets: snap.get, bytes: snap.total_bytes_served };
    };

    const seq = await runHttp(async () => {
      for (const t of tiles32) sink ^= consumePixels(await mod.render_tile_rgba_with_handle(url, t.z, t.x, t.y, hHttp));
    });
    const conc = await runHttp(async () => {
      const sums = await Promise.all(tiles32.map(async (t) => consumePixels(await mod.render_tile_rgba_with_handle(url, t.z, t.x, t.y, hHttp))));
      for (const s of sums) sink ^= s;
    });
    const bat = await runHttp(async () => {
      const b = await mod.render_tiles_batch_with_handle(url, packed32, hHttp, 'rgba');
      for (let i = 0; i < 32; i++) sink ^= consumePixels(b.tile_view(i));
      b.free();
    });
    mod.drop_render_options(hHttp);

    httpComparison = {
      rtt_ms: args.httpRttMs,
      iters: httpIters,
      cold_32_batch: { ms: Number(coldBatchMs.toFixed(2)), range_gets: coldHttp.get, bytes_fetched: coldHttp.total_bytes_served },
      warm_no_store_32_sequential_owned: { ms: Number(seq.ms.toFixed(2)), revalidation_gets: seq.gets, bytes_fetched: seq.bytes },
      warm_no_store_32_concurrent_owned: { ms: Number(conc.ms.toFixed(2)), revalidation_gets: conc.gets, bytes_fetched: conc.bytes },
      warm_no_store_32_batch: {
        ms: Number(bat.ms.toFixed(2)),
        revalidation_gets: bat.gets,
        bytes_fetched: bat.bytes,
        speedup_vs_sequential_x: Number((seq.ms / Math.max(bat.ms, 0.001)).toFixed(2)),
        speedup_vs_concurrent_x: Number((conc.ms / Math.max(bat.ms, 0.001)).toFixed(2)),
      },
    };
  } finally {
    await origin.close();
  }

  mod.drop_render_options(hNearest);
  mod.drop_render_options(hBilinear);
  mod.drop_render_options(hDemHill);
  mod.drop_render_options(hExprVm);

  const copy64Stat = summarize(copy64Samples, 64);
  const view64Stat = summarize(view64Samples, 64);
  const report = {
    runtime: { node: process.versions.node, v8: process.versions.v8 },
    wasm_raw_bytes: wasmBytes.byteLength,
    memory: {
      initial_mib: Number((initialMemBytes / 1048576).toFixed(2)),
      peak_mib: Number((peakMemBytes / 1048576).toFixed(2)),
      grow_events: growEvents,
    },
    boundary_microbench_64x256kib: {
      copy_to_owned_median_ms: copy64Stat.median_ms,
      as_view_median_ms: view64Stat.median_ms,
      speedup_x: Number((copy64Stat.median_ms / Math.max(view64Stat.median_ms, 0.0001)).toFixed(1)),
      avoided_copy_mib: 16.0,
    },
    http_no_store_32_tiles: httpComparison,
    viewports: rows,
    checksum_sink: sink,
  };

  if (args.json) writeFileSync(resolve(args.json), JSON.stringify(report, null, 2) + '\n');
  if (!args.quiet) {
    console.log(`#1323 WASM Zero-Copy & Batch Viewport Benchmark (Node ${report.runtime.node} / V8 ${report.runtime.v8})`);
    console.log(`  WASM binary: ${(report.wasm_raw_bytes / 1048576).toFixed(2)} MiB | Linear memory: ${report.memory.initial_mib} MiB -> peak ${report.memory.peak_mib} MiB (grows=${report.memory.grow_events})`);
    console.log(`  Pure 64×256 KiB (16 MiB) boundary: copy_to_owned=${report.boundary_microbench_64x256kib.copy_to_owned_median_ms} ms vs as_view=${report.boundary_microbench_64x256kib.as_view_median_ms} ms (${report.boundary_microbench_64x256kib.speedup_x}x faster, 16.0 MiB copy eliminated)`);
    if (httpComparison) {
      console.log(
        `  HTTP no-store 32-tile warm revalidation (RTT=${httpComparison.rtt_ms}ms, median of ${httpComparison.iters}): ` +
          `seq_owned=${httpComparison.warm_no_store_32_sequential_owned.ms} ms (${httpComparison.warm_no_store_32_sequential_owned.revalidation_gets} GETs), ` +
          `conc_owned=${httpComparison.warm_no_store_32_concurrent_owned.ms} ms (${httpComparison.warm_no_store_32_concurrent_owned.revalidation_gets} GET) -> ` +
          `batch=${httpComparison.warm_no_store_32_batch.ms} ms (${httpComparison.warm_no_store_32_batch.revalidation_gets} GET, ` +
          `${httpComparison.warm_no_store_32_batch.speedup_vs_sequential_x}x vs seq, ${httpComparison.warm_no_store_32_batch.speedup_vs_concurrent_x}x vs conc)`,
      );
    }
    console.log('\n  Tiles | Cache       | Workload               | Mode             | Median ms |  p95 ms | Tiles/s | Speedup | Calls | JS Copy | WASM Mem');
    console.log('  -----:|-------------|------------------------|------------------:|----------:|--------:|--------:|--------:|------:|--------:|---------:');
    const baselines = new Map();
    for (const r of rows) {
      const key = `${r.viewport}:${r.cache_mode}:${r.workload}`;
      if (r.api_mode === 'owned_per_tile') baselines.set(key, r.median_ms);
      const baseMs = baselines.get(key) || r.median_ms;
      const speedup = `${(baseMs / r.median_ms).toFixed(2)}x`;
      console.log(
        `  ${String(r.viewport).padStart(5)} | ${r.cache_mode.padEnd(11)} | ${r.workload.padEnd(22)} | ${r.api_mode.padEnd(16)} | ` +
          `${r.median_ms.toFixed(3).padStart(9)} | ${r.p95_ms.toFixed(3).padStart(7)} | ${r.tiles_per_sec.toFixed(1).padStart(7)} | ` +
          `${speedup.padStart(7)} | ${String(r.boundary_calls).padStart(5)} | ${`${r.js_copied_mib.toFixed(2)}M`.padStart(7)} | ${`${r.wasm_mem_mib.toFixed(1)}M`.padStart(8)}`,
      );
    }
  }
  return report;
}

if (import.meta.url === pathToFileURL(process.argv[1] || '').href) {
  runViewportBenchmarks(process.argv.slice(2)).catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
