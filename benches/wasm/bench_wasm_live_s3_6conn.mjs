#!/usr/bin/env node
/**
 * Multi-Iteration Live S3 6-Connection HTTP/1.1 Benchmark Harness (#1961).
 *
 * Drives real `cogzilla-wasm` (simd128) + `SharedFetchPool` against real public S3 COGs
 * over the live internet, enforcing Chrome's exact 6-connection-per-origin HTTP/1.1 limit
 * via a per-origin 6-slot semaphore and `cache: 'no-store'` + unique cache-busters.
 *
 * Runs N interleaved rounds so S3 latency/throughput drift affects all strategies equally,
 * and reports median + [min..max] distributions for GETs, waves, egress, TTFT, p50, and total.
 *
 * Usage:
 *   node benches/wasm/bench_wasm_live_s3_6conn.mjs [--rounds 5] [--out /path/to/results.json]
 */

import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { SharedFetchPool } from '../../examples/wasm-demo/shared-fetch-pool.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../..');
const realFetch = globalThis.fetch.bind(globalThis);

function sleep(ms) {
  return ms > 0 ? new Promise((r) => setTimeout(r, ms)) : Promise.resolve();
}

function makeAbortError() {
  const err = new Error('The operation was aborted.');
  err.name = 'AbortError';
  return err;
}

/**
 * Per-origin 6-connection HTTP/1.1 semaphore wrapping real `fetch()` to live S3,
 * with streaming byte accounting (non-buffering) so `SharedFetchPool`'s 206 streaming
 * receives real chunks directly off the wire.
 */
function createLive6ConnTransport({ maxConnsPerOrigin = 6, cacheBust = '' } = {}) {
  const origins = new Map();
  const stats = {
    gets: 0,
    bytesServed: 0,
    maxConcurrent: 0,
    queuedWaits: 0,
    errors: 0,
  };

  function getOriginPool(origin) {
    let p = origins.get(origin);
    if (!p) {
      p = { active: 0, queue: [] };
      origins.set(origin, p);
    }
    return p;
  }

  function acquire(origin, signal) {
    if (signal?.aborted) return Promise.reject(makeAbortError());
    const p = getOriginPool(origin);
    if (p.active < maxConnsPerOrigin) {
      p.active += 1;
      if (p.active > stats.maxConcurrent) stats.maxConcurrent = p.active;
      return Promise.resolve();
    }
    stats.queuedWaits += 1;
    return new Promise((resolve, reject) => {
      const entry = { resolve, reject, aborted: false };
      const onAbort = () => {
        entry.aborted = true;
        const idx = p.queue.indexOf(entry);
        if (idx >= 0) p.queue.splice(idx, 1);
        reject(makeAbortError());
      };
      if (signal) signal.addEventListener('abort', onAbort, { once: true });
      entry.cleanup = () => signal?.removeEventListener('abort', onAbort);
      p.queue.push(entry);
    });
  }

  function release(origin) {
    const p = getOriginPool(origin);
    while (p.queue.length > 0) {
      const next = p.queue.shift();
      next.cleanup?.();
      if (!next.aborted) {
        next.resolve();
        return;
      }
    }
    p.active = Math.max(0, p.active - 1);
  }

  async function fetchImpl(input, init = {}) {
    const rawUrl = typeof input === 'string' ? input : input.url;
    const u = new URL(rawUrl);
    if (cacheBust) u.searchParams.set('_cb', cacheBust);
    const signal = init.signal;

    await acquire(u.origin, signal);
    let released = false;
    const releaseOnce = () => {
      if (!released) {
        released = true;
        release(u.origin);
      }
    };

    stats.gets += 1;
    try {
      const resp = await realFetch(u.toString(), { ...init, cache: 'no-store' });
      if (!resp.body || typeof resp.body.getReader !== 'function') {
        const cl = Number(resp.headers.get('content-length') || 0);
        if (Number.isFinite(cl)) stats.bytesServed += cl;
        releaseOnce();
        return resp;
      }
      const reader = resp.body.getReader();
      const stream = new ReadableStream({
        async pull(controller) {
          try {
            const { done, value } = await reader.read();
            if (done) {
              releaseOnce();
              controller.close();
              return;
            }
            if (value && value.byteLength > 0) {
              stats.bytesServed += value.byteLength;
              controller.enqueue(value);
            }
          } catch (err) {
            releaseOnce();
            controller.error(err);
          }
        },
        cancel(reason) {
          releaseOnce();
          return reader.cancel(reason).catch(() => {});
        },
      });
      return new Response(stream, {
        status: resp.status,
        statusText: resp.statusText,
        headers: resp.headers,
      });
    } catch (err) {
      stats.errors += 1;
      releaseOnce();
      throw err;
    }
  }

  return { fetchImpl, stats };
}

function centerTile(lon, lat, z) {
  const n = Math.pow(2, z);
  const x = Math.floor(((lon + 180) / 360) * n);
  const r = (lat * Math.PI) / 180;
  const y = Math.floor(((1 - Math.log(Math.tan(r) + 1 / Math.cos(r)) / Math.PI) / 2) * n);
  return [x, y];
}

function buildTiles(cx, cy, z, gw, gh, order) {
  const x0 = cx - Math.floor(gw / 2);
  const y0 = cy - Math.floor(gh / 2);
  const x1 = x0 + gw - 1;
  const y1 = y0 + gh - 1;
  const tiles = [];
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      tiles.push({ z, x, y });
    }
  }
  if (order === 'spiral') {
    const mx = (x0 + x1) / 2;
    const my = (y0 + y1) / 2;
    tiles.sort((a, b) => Math.hypot(a.x - mx, a.y - my) - Math.hypot(b.x - mx, b.y - my));
  }
  return { x0, x1, y0, y1, tiles };
}

function planBalancedRowStrips(x0, x1, maxW = 4) {
  const width = x1 - x0 + 1;
  const chunks = Math.ceil(width / maxW);
  const out = [];
  let x = x0;
  for (let c = 0; c < chunks; c++) {
    const rem = x1 - x + 1;
    const w = Math.ceil(rem / (chunks - c));
    out.push([x, x + w - 1]);
    x += w;
  }
  return out;
}

function mean(arr) {
  return arr.reduce((a, b) => a + b, 0) / Math.max(1, arr.length);
}

function stddev(arr) {
  if (arr.length < 2) return 0;
  const m = mean(arr);
  return Math.sqrt(arr.reduce((s, x) => s + (x - m) ** 2, 0) / (arr.length - 1));
}

function percentile(arr, p) {
  const s = arr.slice().sort((a, b) => a - b);
  const idx = Math.min(s.length - 1, Math.floor((s.length - 1) * p));
  return s[idx];
}

function median(arr) {
  const s = arr.slice().sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function fmtRange(arr, digits = 0) {
  const med = median(arr);
  const mn = Math.min(...arr);
  const mx = Math.max(...arr);
  return `${med.toFixed(digits)} [${mn.toFixed(digits)}–${mx.toFixed(digits)}]`;
}

async function main() {
  const argv = process.argv.slice(2);
  const argVal = (flag, fallback) => {
    const idx = argv.indexOf(flag);
    return idx >= 0 && idx + 1 < argv.length ? argv[idx + 1] : fallback;
  };
  const rounds = Number(argVal('--rounds', '5'));
  const suite = argVal('--suite', 'default');
  const outPath = argVal('--out', '');

  const pkgDir = path.join(REPO_ROOT, 'examples/wasm-demo/pkg');
  const mod = await import(pathToFileURL(path.join(pkgDir, 'cogzilla_wasm.js')).href);
  await mod.default({ module_or_path: fs.readFileSync(path.join(pkgDir, 'cogzilla_wasm_bg.wasm')) });

  const S2_BASE = 'https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/10/T/ET/2024/9/S2B_10TET_20240921_0_L2A';

  const workloads =
    suite === 'stage9'
      ? [
          {
            name: 'u8_1b_scl_z11',
            url: `${S2_BASE}/SCL.tif`,
            opts: { rescale: [0, 11], colormap_name: 'viridis', reproject: 'nearest' },
            lon: -122.35,
            lat: 47.62,
            z: 11,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
          {
            name: 'f32_1b_3dep_z12',
            url: 'https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/n47w122/USGS_13_n47w122.tif',
            opts: { algorithm: 'hillshade', reproject: 'cubic' },
            lon: -121.50,
            lat: 46.55,
            z: 12,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
          {
            name: 's2_ndvi_4x4',
            url: `${S2_BASE}/B08.tif`,
            opts: {
              extra_urls: [`${S2_BASE}/B04.tif`],
              expression: '(b1 - b2) / (b1 + b2)',
              rescale: [-0.2, 0.8],
              colormap_name: 'rdylgn',
              reproject: 'bilinear',
            },
            lon: -122.35,
            lat: 47.62,
            z: 12,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
        ]
      : suite === 'stage8'
      ? [
          {
            name: 'u8_1b_scl_z11',
            url: `${S2_BASE}/SCL.tif`,
            opts: { rescale: [0, 11], colormap_name: 'viridis', reproject: 'nearest' },
            lon: -122.35,
            lat: 47.62,
            z: 11,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
          {
            name: 'u8_3b_tci_z12',
            url: `${S2_BASE}/TCI.tif`,
            opts: { reproject: 'bilinear' },
            lon: -122.35,
            lat: 47.62,
            z: 12,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
          {
            name: 'f32_1b_3dep_z12',
            url: 'https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/n47w122/USGS_13_n47w122.tif',
            opts: { algorithm: 'hillshade', reproject: 'cubic' },
            lon: -121.50,
            lat: 46.55,
            z: 12,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
          {
            name: 's2_ndvi_4x4',
            url: `${S2_BASE}/B08.tif`,
            opts: {
              extra_urls: [`${S2_BASE}/B04.tif`],
              expression: '(b1 - b2) / (b1 + b2)',
              rescale: [-0.2, 0.8],
              colormap_name: 'rdylgn',
              reproject: 'bilinear',
            },
            lon: -122.35,
            lat: 47.62,
            z: 12,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
        ]
      : suite === 'dtypes'
      ? [
          {
            name: 'u8_1b_scl_z11',
            dtype: 'Uint8×1 (1B/px)',
            url: `${S2_BASE}/SCL.tif`,
            opts: { rescale: [0, 11], colormap_name: 'viridis', reproject: 'nearest' },
            lon: -122.35,
            lat: 47.62,
            z: 11,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
          {
            name: 'u16_1b_b08_z12',
            dtype: 'Uint16×1 (2B/px)',
            url: `${S2_BASE}/B08.tif`,
            opts: { rescale: [0, 4000], colormap_name: 'inferno', reproject: 'bilinear' },
            lon: -122.35,
            lat: 47.62,
            z: 12,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
          {
            name: 'u8_3b_tci_z12',
            dtype: 'Uint8×3 (3B/px)',
            url: `${S2_BASE}/TCI.tif`,
            opts: { reproject: 'bilinear' },
            lon: -122.35,
            lat: 47.62,
            z: 12,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
          {
            name: 'u8_3b_tci_z13',
            dtype: 'Uint8×3 (3B/px full-res)',
            url: `${S2_BASE}/TCI.tif`,
            opts: { reproject: 'bilinear' },
            lon: -122.35,
            lat: 47.62,
            z: 13,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
          {
            name: 'f32_1b_copdem_z11',
            dtype: 'Float32×1 (4B/px GLO30)',
            url: 'https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N46_00_W122_00_DEM/Copernicus_DSM_COG_10_N46_00_W122_00_DEM.tif',
            opts: { algorithm: 'hillshade', reproject: 'cubic' },
            lon: -121.50,
            lat: 46.50,
            z: 11,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
          {
            name: 'f32_1b_3dep_z12',
            dtype: 'Float32×1 (4B/px 10m)',
            url: 'https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/n47w122/USGS_13_n47w122.tif',
            opts: { algorithm: 'hillshade', reproject: 'cubic' },
            lon: -121.50,
            lat: 46.55,
            z: 12,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
          {
            name: 'u16_3file_rgb_z12',
            dtype: '3×Uint16 (6B/px 3-file)',
            url: `${S2_BASE}/B04.tif`,
            opts: {
              extra_urls: [`${S2_BASE}/B03.tif`, `${S2_BASE}/B02.tif`],
              expression: '(b1 + b2 + b3) / 3',
              rescale: [0, 3500],
              colormap_name: 'viridis',
              reproject: 'bilinear',
            },
            lon: -122.35,
            lat: 47.62,
            z: 12,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
        ]
      : [
          {
            name: 'rainier_dem_4x4',
            url: 'https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/n47w122/USGS_13_n47w122.tif',
            opts: { algorithm: 'hillshade', reproject: 'cubic' },
            lon: -121.50,
            lat: 46.55,
            z: 11,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
          {
            name: 'rainier_dem_6x4',
            url: 'https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/n47w122/USGS_13_n47w122.tif',
            opts: { algorithm: 'hillshade', reproject: 'cubic' },
            lon: -121.50,
            lat: 46.55,
            z: 11,
            gw: 6,
            gh: 4,
            order: 'spiral',
          },
          {
            name: 's2_rgb_4x4',
            url: `${S2_BASE}/TCI.tif`,
            opts: { reproject: 'bilinear' },
            lon: -122.35,
            lat: 47.62,
            z: 12,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
          {
            name: 's2_ndvi_4x4',
            url: `${S2_BASE}/B08.tif`,
            opts: {
              extra_urls: [`${S2_BASE}/B04.tif`],
              expression: '(b1 - b2) / (b1 + b2)',
              rescale: [-0.2, 0.8],
              colormap_name: 'rdylgn',
              reproject: 'bilinear',
            },
            lon: -122.35,
            lat: 47.62,
            z: 12,
            gw: 4,
            gh: 4,
            order: 'spiral',
          },
        ];

  const strategies =
    suite === 'stage9'
      ? [
          {
            name: 'S0_base_off',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: null,
            strips: false,
          },
          {
            name: 'S7_budget4',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, targetParallelSpans: 4, minParallelSpanBytes: 256 * 1024, streaming: true, bodyStallMs: 0 },
            strips: false,
          },
          {
            name: 'S9_resume_hedge',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, targetParallelSpans: 4, minParallelSpanBytes: 256 * 1024, streaming: true, bodyStallMs: 1200, bodyMinBytesPerSec: 700 * 1024 },
            strips: false,
          },
        ]
      : suite === 'stage8'
      ? [
          {
            name: 'P0_base_off',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: null,
            strips: false,
          },
          {
            name: 'P1_budget4_3_2_12',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, targetParallelSpans: 4, minParallelSpanBytes: 256 * 1024, streaming: true, hedgeMs: 0 },
            strips: false,
          },
          {
            name: 'P2_budget4_hedge1000',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, targetParallelSpans: 4, minParallelSpanBytes: 256 * 1024, streaming: true, hedgeMs: 1000 },
            strips: false,
          },
          {
            name: 'P3_budget5_hedge1000',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, targetParallelSpans: 5, minParallelSpanBytes: 256 * 1024, streaming: true, hedgeMs: 1000 },
            strips: false,
          },
          {
            name: 'P4_fast_1_1_4_h1000',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: { initialMs: 1, extendMs: 1, maxDeadlineMs: 4, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, targetParallelSpans: 4, minParallelSpanBytes: 256 * 1024, streaming: true, hedgeMs: 1000 },
            strips: false,
          },
          {
            name: 'P5_proactive_0ms_h1k',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: { initialMs: 1, extendMs: 0, maxDeadlineMs: 1, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, targetParallelSpans: 4, minParallelSpanBytes: 256 * 1024, streaming: true, hedgeMs: 1000 },
            strips: false,
            noStagger: true,
          },
        ]
      : suite === 'dtypes'
      ? [
          {
            name: 'S0_base_off',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: null,
            strips: false,
          },
          {
            name: 'S2_stream_1M',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 1 * 1024 * 1024, streaming: true },
            strips: false,
          },
          {
            name: 'S2_stream_2M',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 2 * 1024 * 1024, streaming: true },
            strips: false,
          },
          {
            name: 'S2_stream_4M',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, streaming: true },
            strips: false,
          },
        ]
      : suite === 'w1'
      ? [
          {
            name: 'S0_base_off',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: null,
            strips: false,
          },
          {
            name: 'S2_stream_4M',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, targetParallelSpans: 4, balanceSpans: false, headerFastPath: false, streaming: true },
            strips: false,
          },
          {
            name: 'W1_wave_pack',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, targetParallelSpans: 4, balanceSpans: true, minSplitSpanBytes: 3500 * 1024, headerFastPath: true, streaming: true, hedgeMs: 1000, bodyStallMs: 700, bodyMinBytesPerSec: 600 * 1024, bodyRelativeRatio: 0.35 },
            strips: false,
          },
        ]
      : [
          {
            name: 'S0_base_off',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: null,
            strips: false,
          },
          {
            name: 'S1_wasm_1ms',
            wasmCoalesce: [true, 1, 32768, 2 * 1024 * 1024],
            poolAdaptive: null,
            strips: false,
          },
          {
            name: 'S2_buf_4M',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, targetParallelSpans: 4, balanceSpans: false, headerFastPath: false, streaming: false },
            strips: false,
          },
          {
            name: 'S2_stream_4M',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, targetParallelSpans: 4, balanceSpans: false, headerFastPath: false, streaming: true },
            strips: false,
          },
          {
            name: 'W1_wave_pack',
            wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
            poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, targetParallelSpans: 4, balanceSpans: true, minSplitSpanBytes: 3500 * 1024, headerFastPath: true, streaming: true, hedgeMs: 1000, bodyStallMs: 700, bodyMinBytesPerSec: 600 * 1024, bodyRelativeRatio: 0.35 },
            strips: false,
          },
          {
            name: 'S5_strips_stream_4M',
            wasmCoalesce: [false, 0, 32768, 4 * 1024 * 1024],
            poolAdaptive: { initialMs: 2, extendMs: 2, maxDeadlineMs: 8, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, targetParallelSpans: 4, balanceSpans: false, headerFastPath: false, streaming: true },
            strips: true,
          },
        ];

  const rawTrials = [];
  console.log(`# Live S3 6-Connection Benchmark: ${rounds} interleaved rounds × ${workloads.length} workloads × ${strategies.length} strategies`);

  for (let r = 1; r <= rounds; r++) {
    // Rotate strategy order each round to cancel ordering/warm-DNS bias
    const rot = strategies.slice((r - 1) % strategies.length).concat(strategies.slice(0, (r - 1) % strategies.length));
    for (const wl of workloads) {
      const [cx, cy] = centerTile(wl.lon, wl.lat, wl.z);
      const { x0, x1, y0, y1, tiles } = buildTiles(cx, cy, wl.z, wl.gw, wl.gh, wl.order);

      for (const strat of rot) {
        mod.clear_caches();
        const tx = createLive6ConnTransport({
          maxConnsPerOrigin: 6,
          cacheBust: `${Date.now()}-r${r}-${wl.name}-${strat.name}`,
        });
        const pool = new SharedFetchPool({
          baseFetch: tx.fetchImpl,
          maxCacheBytes: 64 * 1024 * 1024,
          preflightGate: false, // Node fetch has no CORS preflight; real browser S3 uses preflightGate: true
        });
        pool.setAdaptiveCoalesce(strat.poolAdaptive);
        globalThis.fetch = (input, init) => pool.fetch(input, init);

        mod.set_range_coalescer_config(...strat.wasmCoalesce);
        mod.set_range_coalescer_streaming(true);

        const handle = mod.compile_render_options(JSON.stringify(wl.opts));
        const t0 = performance.now();
        const tileTimes = [];

        if (strat.strips) {
          const xRanges = planBalancedRowStrips(x0, x1, 4);
          const jobs = [];
          let reqId = 1;
          for (let y = y0; y <= y1; y++) {
            for (const [minX, maxX] of xRanges) {
              const id = reqId++;
              const count = maxX - minX + 1;
              jobs.push(
                mod
                  .render_tile_strip_rgba_with_handle_cancelable(id, wl.url, wl.z, minX, maxX, y, handle)
                  .then(() => {
                    const dt = performance.now() - t0;
                    for (let k = 0; k < count; k++) tileTimes.push(dt);
                  })
                  .catch(() => {}),
              );
            }
          }
          await Promise.all(jobs);
        } else {
          let reqId = 1;
          await Promise.all(
            tiles.map(async (t, i) => {
              if (!strat.noStagger && i > 0) await sleep(i * 0.35);
              const id = reqId++;
              try {
                await mod.render_tile_rgba_with_handle_cancelable(id, wl.url, t.z, t.x, t.y, handle);
                tileTimes.push(performance.now() - t0);
              } catch {
                // ignore out-of-bounds
              }
            }),
          );
        }

        const totalMs = performance.now() - t0;
        mod.drop_render_options(handle);
        tileTimes.sort((a, b) => a - b);
        const ttftMs = tileTimes.length > 0 ? tileTimes[0] : totalMs;
        const p50Ms = tileTimes.length > 0 ? tileTimes[Math.floor((tileTimes.length - 1) * 0.5)] : totalMs;
        const pStats = pool.stats();

        const rec = {
          round: r,
          workload: wl.name,
          strategy: strat.name,
          ok: tileTimes.length,
          gets: tx.stats.gets,
          waves: Math.ceil(tx.stats.gets / 6),
          egressMib: tx.stats.bytesServed / (1024 * 1024),
          ttftMs,
          p50Ms,
          totalMs,
          hedgesFired: pStats.hedgesFired || 0,
          hedgeWins: pStats.hedgeWins || 0,
          errors: tx.stats.errors,
        };
        rawTrials.push(rec);
        console.log(
          `[r${r}/${rounds}] ${wl.name.padEnd(16)} ${strat.name.padEnd(21)} ok=${rec.ok} gets=${String(rec.gets).padStart(2)} (${rec.waves}w) egress=${rec.egressMib.toFixed(1)}MiB hedges=${rec.hedgesFired}/${rec.hedgeWins} ttft=${rec.ttftMs.toFixed(0)}ms p50=${rec.p50Ms.toFixed(0)}ms total=${rec.totalMs.toFixed(0)}ms`,
        );
        // Brief pause so S3 doesn't rate-limit bursts
        await sleep(150);
      }
    }
  }

  console.log('\n### Summary (Mean ± SD | Median | P90 across ' + rounds + ' Interleaved Live S3 Rounds, valid ok>0 trials)');
  console.log('| workload | strategy | n | gets | egress_mib | hedges (w/f) | ttft_mean±sd | total_mean±sd | total_med | total_p90 | mean_speedup | med_speedup |');
  console.log('| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');

  const baseName = strategies[0].name;
  for (const wl of workloads) {
    const s0Rows = rawTrials.filter((x) => x.workload === wl.name && x.strategy === baseName && x.ok > 0);
    const s0MedTotal = s0Rows.length ? median(s0Rows.map((x) => x.totalMs)) : 0;
    const s0MeanTotal = s0Rows.length ? mean(s0Rows.map((x) => x.totalMs)) : 0;
    for (const strat of strategies) {
      const rows = rawTrials.filter((x) => x.workload === wl.name && x.strategy === strat.name && x.ok > 0);
      if (!rows.length) continue;
      const totArr = rows.map((x) => x.totalMs);
      const ttftArr = rows.map((x) => x.ttftMs);
      const medTotal = median(totArr);
      const meanTotal = mean(totArr);
      const sdTotal = stddev(totArr);
      const p90Total = percentile(totArr, 0.9);
      const meanTtft = mean(ttftArr);
      const sdTtft = stddev(ttftArr);
      const medSpeedup = s0MedTotal > 0 ? s0MedTotal / Math.max(1, medTotal) : 1;
      const meanSpeedup = s0MeanTotal > 0 ? s0MeanTotal / Math.max(1, meanTotal) : 1;
      const totHedges = rows.reduce((a, b) => a + b.hedgesFired, 0);
      const totWins = rows.reduce((a, b) => a + b.hedgeWins, 0);
      console.log(
        `| ${wl.name} | ${strat.name} | ${rows.length} | ${median(rows.map((x) => x.gets)).toFixed(0)} | ${median(rows.map((x) => x.egressMib)).toFixed(1)} | ${totWins}/${totHedges} | ${meanTtft.toFixed(0)}±${sdTtft.toFixed(0)} | ${meanTotal.toFixed(0)}±${sdTotal.toFixed(0)} | ${medTotal.toFixed(0)} | ${p90Total.toFixed(0)} | ${meanSpeedup.toFixed(2)}× | ${medSpeedup.toFixed(2)}× |`,
      );
    }
  }

  if (outPath) {
    fs.writeFileSync(outPath, JSON.stringify({ rounds, trials: rawTrials }, null, 2));
    console.log(`\nSaved raw JSON to ${outPath}`);
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
