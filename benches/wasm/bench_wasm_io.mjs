#!/usr/bin/env node
/**
 * cogzilla-wasm browser-to-origin I/O viewport replay benchmark (#1382).
 *
 * Replays realistic map viewport workloads against a local counting HTTP origin with
 * controllable latency (`--rtt-ms`) and browser-accurate CORS preflight simulation:
 *   1. Cold 4x4 viewport (16 tiles)
 *   2. One-tile pan right (+1x) and return to the original viewport
 *   3. Rapid pan/zoom burst (3 consecutive viewports)
 *
 * Covers both a Cloud Optimized GeoTIFF (COG) and a sharded Zarr v3 dataset, recording:
 *   - Origin GET, HEAD, and OPTIONS (CORS preflight) counts (split: metadata/index vs data)
 *   - Origin bytes served vs WASM `cache_stats().remote_bytes_fetched`
 *   - Time to first visible tile (TTFT) and median/p95 viewport completion (cold vs warm)
 *
 * Usage:
 *   node benches/wasm/bench_wasm_io.mjs --pkg /tmp/cogzilla-wasm-final-pkg [options]
 *
 * Options:
 *   --pkg <dir>            wasm-bindgen --target web output directory
 *   --fixtures-dir <dir>   optional directory containing mercator_4k_zstd_p3.tif
 *   --rtt-ms <n>           simulated origin round-trip latency in ms (default: 25)
 *   --cross-origin         simulate cross-origin CORS preflights (default: true)
 *   --same-origin          disable cross-origin CORS preflights
 *   --json <path>          write structured JSON report
 *   --compare <path>       compare against a saved JSON baseline
 */

import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';
import zlib from 'node:zlib';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../..');

function sleep(ms) {
  return ms > 0 ? new Promise((r) => setTimeout(r, ms)) : Promise.resolve();
}

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.floor(p * (sorted.length - 1)));
  return sorted[idx];
}

function fmtBytes(n) {
  if (n >= 1048576) return `${(n / 1048576).toFixed(2)} MiB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${n} B`;
}

/**
 * Determine whether a Fetch API `Range` header value is CORS-safelisted under the Fetch Standard.
 * Single `bytes=<start>-<end>` ranges (digits only) are safelisted; suffix ranges (`bytes=-N`),
 * open-ended ranges (`bytes=N-`), and multi-ranges trigger a browser CORS preflight (`OPTIONS`).
 */
export function isCorsSafelistedRange(rangeHeader) {
  if (!rangeHeader) return true;
  return /^bytes=\d+-\d+$/.test(String(rangeHeader).trim());
}

/**
 * Classify whether a request is a metadata/index read vs a tile/chunk data read.
 */
export function isMetadataRequest(urlPath, rangeHeader) {
  if (
    urlPath.endsWith('.json') ||
    urlPath.endsWith('.zmetadata') ||
    urlPath.endsWith('.zarray') ||
    urlPath.endsWith('.zattrs') ||
    urlPath.includes('/x/c/') ||
    urlPath.includes('/y/c/')
  ) {
    return true;
  }
  if (rangeHeader) {
    const r = String(rangeHeader).trim();
    // COG IFD header probe (offset 0) or Zarr v3 shard index suffix read (`bytes=-N`)
    if (r.startsWith('bytes=0-') || r.startsWith('bytes=-')) return true;
  }
  return false;
}

/**
 * Local counting HTTP origin with controllable latency, RFC 7233 Range & suffix-Range support,
 * optional `ignoreRange` (200 OK full-body) mode for #1383, and CORS headers.
 */
export async function createCountingOrigin({
  files,
  rttMs = 25,
  ignoreRange = false,
  exposeContentRange = true,
  cacheControl = null,
} = {}) {
  const stats = {
    get: 0,
    head: 0,
    options: 0,
    metadataGets: 0,
    metadataBytes: 0,
    dataGets: 0,
    dataBytes: 0,
    totalBytesServed: 0,
    requests: [],
  };

  function resetStats() {
    stats.get = 0;
    stats.head = 0;
    stats.options = 0;
    stats.metadataGets = 0;
    stats.metadataBytes = 0;
    stats.dataGets = 0;
    stats.dataBytes = 0;
    stats.totalBytesServed = 0;
    stats.requests = [];
  }

  function snapshotStats() {
    return {
      get: stats.get,
      head: stats.head,
      options: stats.options,
      metadata_gets: stats.metadataGets,
      metadata_bytes: stats.metadataBytes,
      data_gets: stats.dataGets,
      data_bytes: stats.dataBytes,
      total_bytes_served: stats.totalBytesServed,
    };
  }

  const server = http.createServer(async (req, res) => {
    const reqPath = new URL(req.url, 'http://127.0.0.1').pathname;
    const rangeHeader = req.headers.range || null;
    const method = (req.method || 'GET').toUpperCase();

    // Simulate network RTT
    await sleep(rttMs);

    const corsHeaders = {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'GET, HEAD, OPTIONS',
      'Access-Control-Allow-Headers': 'Range, If-Match, If-None-Match',
    };
    if (exposeContentRange) {
      corsHeaders['Access-Control-Expose-Headers'] = 'Content-Range, Content-Length, ETag, Accept-Ranges';
    }
    if (cacheControl) {
      corsHeaders['Cache-Control'] = cacheControl;
    }

    if (method === 'OPTIONS') {
      stats.options++;
      stats.requests.push({ method, path: reqPath, range: rangeHeader, status: 204, bytes: 0, isMetadata: true });
      res.writeHead(204, corsHeaders);
      res.end();
      return;
    }

    const buf = files.get(reqPath);
    if (!buf) {
      if (method === 'HEAD') stats.head++;
      else stats.get++;
      stats.requests.push({ method, path: reqPath, range: rangeHeader, status: 404, bytes: 0, isMetadata: true });
      res.writeHead(404, corsHeaders);
      res.end();
      return;
    }

    const etag = `"len-${buf.length}"`;
    const meta = isMetadataRequest(reqPath, rangeHeader);

    if (method === 'HEAD') {
      stats.head++;
      stats.requests.push({ method, path: reqPath, range: rangeHeader, status: 200, bytes: 0, isMetadata: true });
      res.writeHead(200, {
        ...corsHeaders,
        'Accept-Ranges': 'bytes',
        'Content-Length': String(buf.length),
        ETag: etag,
      });
      res.end();
      return;
    }

    stats.get++;
    if (rangeHeader && !ignoreRange) {
      const m = /^bytes=(\d*)-(\d*)$/.exec(String(rangeHeader).trim());
      if (m) {
        let start;
        let end;
        if (m[1] === '' && m[2] !== '') {
          // Suffix range: bytes=-N
          const suffix = Number(m[2]);
          start = Math.max(0, buf.length - suffix);
          end = buf.length - 1;
        } else {
          start = Number(m[1]);
          end = m[2] === '' ? buf.length - 1 : Math.min(buf.length - 1, Number(m[2]));
        }
        if (start >= buf.length || start > end) {
          stats.requests.push({ method, path: reqPath, range: rangeHeader, status: 416, bytes: 0, isMetadata: meta });
          res.writeHead(416, {
            ...corsHeaders,
            'Content-Range': `bytes */${buf.length}`,
          });
          res.end();
          return;
        }
        const slice = buf.subarray(start, end + 1);
        stats.totalBytesServed += slice.length;
        if (meta) {
          stats.metadataGets++;
          stats.metadataBytes += slice.length;
        } else {
          stats.dataGets++;
          stats.dataBytes += slice.length;
        }
        stats.requests.push({ method, path: reqPath, range: rangeHeader, status: 206, bytes: slice.length, isMetadata: meta });
        res.writeHead(206, {
          ...corsHeaders,
          'Accept-Ranges': 'bytes',
          'Content-Range': `bytes ${start}-${end}/${buf.length}`,
          'Content-Length': String(slice.length),
          ETag: etag,
        });
        res.end(slice);
        return;
      }
    }

    // Full 200 OK response
    stats.totalBytesServed += buf.length;
    if (meta) {
      stats.metadataGets++;
      stats.metadataBytes += buf.length;
    } else {
      stats.dataGets++;
      stats.dataBytes += buf.length;
    }
    stats.requests.push({ method, path: reqPath, range: rangeHeader, status: 200, bytes: buf.length, isMetadata: meta });
    res.writeHead(200, {
      ...corsHeaders,
      'Accept-Ranges': 'bytes',
      'Content-Length': String(buf.length),
      ETag: etag,
    });
    res.end(buf);
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;

  return {
    baseUrl,
    stats,
    resetStats,
    snapshotStats,
    close: () => new Promise((resolve) => server.close(resolve)),
  };
}

/**
 * Wrap `globalThis.fetch` to faithfully simulate browser cross-origin CORS preflights (`OPTIONS`)
 * when a request carries a non-safelisted `Range` header (such as `bytes=-N` suffix ranges) or
 * non-safelisted request headers (such as `If-Match`).
 *
 * Returns a `restore()` function.
 */
export function installBrowserCorsFetchShim({ crossOrigin = true } = {}) {
  const origFetch = globalThis.fetch;
  if (!crossOrigin) return () => {};

  globalThis.fetch = async (input, init) => {
    const req = input instanceof Request ? input : new Request(input, init);
    const range = req.headers.get('range');
    const ifMatch = req.headers.get('if-match');
    const needsPreflight = !isCorsSafelistedRange(range) || Boolean(ifMatch);
    if (needsPreflight && req.method !== 'OPTIONS') {
      const preflightHeaders = new Headers({
        Origin: 'https://demo.cogzilla.local',
        'Access-Control-Request-Method': req.method,
        'Access-Control-Request-Headers': [range ? 'range' : '', ifMatch ? 'if-match' : '']
          .filter(Boolean)
          .join(', '),
      });
      await origFetch(req.url, { method: 'OPTIONS', headers: preflightHeaders });
    }
    return origFetch(req);
  };

  return () => {
    globalThis.fetch = origFetch;
  };
}

/**
 * Synthesize a self-contained sharded Zarr v3 dataset (EPSG:4326, 1024x1024 float32,
 * 2x2 shards of 512x512, each shard containing 4x4=16 gzip-compressed 128x128 inner chunks
 * with a little-endian shard index at the end of each shard).
 *
 * Returns a `Map<string, Buffer>` keyed by URL path under `prefix` (default `/zarr`).
 */
export function buildShardedZarrV3Fixture(prefix = '/zarr') {
  const files = new Map();
  const H = 1024;
  const W = 1024;
  const SHARD = 512;
  const INNER = 128;
  const INNER_PER_SHARD = SHARD / INNER; // 4

  // Coordinate arrays: y (lat: 52.0 -> 44.0), x (lon: -126.0 -> -118.0) so a 4x4 viewport + pan
  // stays cleanly inside dataset bounds at maxzoom.
  const yCoords = new Float64Array(H);
  for (let i = 0; i < H; i++) yCoords[i] = 52.0 - (8.0 * (i + 0.5)) / H;
  const xCoords = new Float64Array(W);
  for (let i = 0; i < W; i++) xCoords[i] = -126.0 + (8.0 * (i + 0.5)) / W;

  const yMeta = {
    zarr_format: 3,
    node_type: 'array',
    shape: [H],
    data_type: 'float64',
    chunk_grid: { name: 'regular', configuration: { chunk_shape: [H] } },
    chunk_key_encoding: { name: 'default', configuration: { separator: '/' } },
    fill_value: 0.0,
    codecs: [{ name: 'bytes', configuration: { endian: 'little' } }],
    dimension_names: ['y'],
    attributes: { standard_name: 'latitude', units: 'degrees_north' },
  };
  files.set(`${prefix}/y/zarr.json`, Buffer.from(JSON.stringify(yMeta)));
  files.set(`${prefix}/y/c/0`, Buffer.from(yCoords.buffer, yCoords.byteOffset, yCoords.byteLength));

  const xMeta = {
    zarr_format: 3,
    node_type: 'array',
    shape: [W],
    data_type: 'float64',
    chunk_grid: { name: 'regular', configuration: { chunk_shape: [W] } },
    chunk_key_encoding: { name: 'default', configuration: { separator: '/' } },
    fill_value: 0.0,
    codecs: [{ name: 'bytes', configuration: { endian: 'little' } }],
    dimension_names: ['x'],
    attributes: { standard_name: 'longitude', units: 'degrees_east' },
  };
  files.set(`${prefix}/x/zarr.json`, Buffer.from(JSON.stringify(xMeta)));
  files.set(`${prefix}/x/c/0`, Buffer.from(xCoords.buffer, xCoords.byteOffset, xCoords.byteLength));

  // Data array: `elev` (float32, sharded 512x512 -> 128x128 gzip inner chunks)
  const elevMeta = {
    zarr_format: 3,
    node_type: 'array',
    shape: [H, W],
    data_type: 'float32',
    chunk_grid: { name: 'regular', configuration: { chunk_shape: [SHARD, SHARD] } },
    chunk_key_encoding: { name: 'default', configuration: { separator: '/' } },
    fill_value: 'NaN',
    codecs: [
      {
        name: 'sharding_indexed',
        configuration: {
          chunk_shape: [INNER, INNER],
          codecs: [
            { name: 'bytes', configuration: { endian: 'little' } },
            { name: 'gzip', configuration: { level: 1 } },
          ],
          index_codecs: [{ name: 'bytes', configuration: { endian: 'little' } }],
          index_location: 'end',
        },
      },
    ],
    dimension_names: ['y', 'x'],
    attributes: { _ARRAY_DIMENSIONS: ['y', 'x'], valid_min: 0.0, valid_max: 4000.0 },
  };
  files.set(`${prefix}/elev/zarr.json`, Buffer.from(JSON.stringify(elevMeta)));

  // Root group zarr.json with inline consolidated_metadata (standard Zarr v3 HTTP discovery)
  files.set(
    `${prefix}/zarr.json`,
    Buffer.from(
      JSON.stringify({
        zarr_format: 3,
        node_type: 'group',
        attributes: {},
        consolidated_metadata: {
          kind: 'inline',
          must_understand: false,
          metadata: {
            x: xMeta,
            y: yMeta,
            elev: elevMeta,
          },
        },
      }),
    ),
  );

  // Build 2x2 shards
  for (let sy = 0; sy < H / SHARD; sy++) {
    for (let sx = 0; sx < W / SHARD; sx++) {
      const compressedChunks = [];
      const indexBuf = Buffer.alloc(INNER_PER_SHARD * INNER_PER_SHARD * 16);
      let offset = 0;
      for (let iy = 0; iy < INNER_PER_SHARD; iy++) {
        for (let ix = 0; ix < INNER_PER_SHARD; ix++) {
          const raw = new Float32Array(INNER * INNER);
          const gy0 = sy * SHARD + iy * INNER;
          const gx0 = sx * SHARD + ix * INNER;
          for (let r = 0; r < INNER; r++) {
            for (let c = 0; c < INNER; c++) {
              const gy = gy0 + r;
              const gx = gx0 + c;
              raw[r * INNER + c] = 500.0 + 1200.0 * Math.sin(gx * 0.02) * Math.cos(gy * 0.02) + (gy % 64) * 8.0;
            }
          }
          const gz = zlib.gzipSync(Buffer.from(raw.buffer, raw.byteOffset, raw.byteLength), { level: 1 });
          const idxPos = (iy * INNER_PER_SHARD + ix) * 16;
          indexBuf.writeBigUInt64LE(BigInt(offset), idxPos);
          indexBuf.writeBigUInt64LE(BigInt(gz.length), idxPos + 8);
          offset += gz.length;
          compressedChunks.push(gz);
        }
      }
      compressedChunks.push(indexBuf);
      files.set(`${prefix}/elev/c/${sy}/${sx}`, Buffer.concat(compressedChunks));
    }
  }

  return files;
}

function centerTile(bounds, z) {
  const [minLon, minLat, maxLon, maxLat] = bounds;
  const lon = (minLon + maxLon) / 2;
  const lat = (minLat + maxLat) / 2;
  const n = 2 ** z;
  const x = Math.floor(((lon + 180) / 360) * n);
  const latRad = (lat * Math.PI) / 180;
  const y = Math.floor(((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) * n);
  return { z, x, y };
}

function viewportTiles(z, cx, cy, size = 4) {
  const half = Math.floor(size / 2);
  const out = [];
  for (let dy = -half; dy < size - half; dy++) {
    for (let dx = -half; dx < size - half; dx++) {
      out.push({ z, x: cx + dx, y: cy + dy });
    }
  }
  return out;
}

async function runViewportBatch(tiles, renderFn) {
  const t0 = performance.now();
  let firstTileMs = null;
  const tileLatencies = [];
  await Promise.all(
    tiles.map(async (t) => {
      const ts = performance.now();
      const png = await renderFn(t.z, t.x, t.y);
      const elapsed = performance.now() - t0;
      if (firstTileMs === null || elapsed < firstTileMs) firstTileMs = elapsed;
      tileLatencies.push(performance.now() - ts);
      return png;
    }),
  );
  const totalMs = performance.now() - t0;
  tileLatencies.sort((a, b) => a - b);
  return {
    tiles: tiles.length,
    ttft_ms: Number((firstTileMs ?? totalMs).toFixed(2)),
    total_ms: Number(totalMs.toFixed(2)),
    tile_p50_ms: Number(percentile(tileLatencies, 0.5).toFixed(2)),
    tile_p95_ms: Number(percentile(tileLatencies, 0.95).toFixed(2)),
  };
}

function readWasmTelemetry(mod) {
  const s = mod.cache_stats();
  try {
    return {
      opened_cogs: s.opened_cogs,
      cached_blocks: s.cached_blocks,
      cache_hits: s.cache_hits,
      cache_misses: s.cache_misses,
      remote_bytes_fetched: s.remote_bytes_fetched,
      tiles_rendered: s.tiles_rendered,
    };
  } finally {
    if (typeof s.free === 'function') s.free();
  }
}

async function replayDataset({ name, mod, origin, openFn, renderFn, baseCenter }) {
  const results = {};

  // 1. Cold 4x4 viewport (includes open + metadata/index + data reads)
  mod.clear_caches();
  origin.resetStats();
  const tOpen0 = performance.now();
  await openFn();
  const openMs = performance.now() - tOpen0;
  const openOrigin = origin.snapshotStats();

  const coldTiles = viewportTiles(baseCenter.z, baseCenter.x, baseCenter.y, 4);
  const coldTiming = await runViewportBatch(coldTiles, renderFn);
  const coldOrigin = origin.snapshotStats();
  const coldWasm = readWasmTelemetry(mod);
  results.cold_4x4 = {
    open_ms: Number(openMs.toFixed(2)),
    open_origin: openOrigin,
    viewport: coldTiming,
    origin: coldOrigin,
    wasm_telemetry: coldWasm,
  };

  // 2. Warm repeat of the exact same 4x4 viewport
  origin.resetStats();
  const warmTiming = await runViewportBatch(coldTiles, renderFn);
  results.warm_4x4 = {
    viewport: warmTiming,
    origin: origin.snapshotStats(),
  };

  // 3. One-tile pan (+1x) and return to original viewport
  origin.resetStats();
  const panTiles = viewportTiles(baseCenter.z, baseCenter.x + 1, baseCenter.y, 4);
  const panTiming = await runViewportBatch(panTiles, renderFn);
  const panOrigin = origin.snapshotStats();

  origin.resetStats();
  const returnTiming = await runViewportBatch(coldTiles, renderFn);
  const returnOrigin = origin.snapshotStats();
  results.pan_and_return = {
    pan_plus_1x: { viewport: panTiming, origin: panOrigin },
    return_origin_vp: { viewport: returnTiming, origin: returnOrigin },
  };

  // 4. Rapid pan/zoom (3 consecutive viewports: +2x, +3x, and zoom-in z+1)
  mod.clear_caches();
  await openFn();
  origin.resetStats();
  const burstVps = [
    viewportTiles(baseCenter.z, baseCenter.x, baseCenter.y, 4),
    viewportTiles(baseCenter.z, baseCenter.x + 2, baseCenter.y, 4),
    viewportTiles(baseCenter.z + 1, baseCenter.x * 2, baseCenter.y * 2, 4),
  ];
  const burstTimings = [];
  for (const vp of burstVps) {
    burstTimings.push(await runViewportBatch(vp, renderFn));
  }
  const burstTotalMs = burstTimings.map((b) => b.total_ms).sort((a, b) => a - b);
  results.rapid_pan_zoom = {
    viewports: burstTimings,
    p95_viewport_ms: percentile(burstTotalMs, 0.95),
    origin: origin.snapshotStats(),
    wasm_telemetry: readWasmTelemetry(mod),
  };

  return { dataset: name, ...results };
}

function parseArgs(argv) {
  const args = {
    pkg: path.join(REPO_ROOT, 'examples/wasm-demo/pkg'),
    fixturesDir: path.join(REPO_ROOT, 'benches/fixtures'),
    rttMs: 25,
    crossOrigin: true,
    json: null,
    compare: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--pkg') args.pkg = path.resolve(argv[++i]);
    else if (a === '--fixtures-dir') args.fixturesDir = path.resolve(argv[++i]);
    else if (a === '--rtt-ms') args.rttMs = Number(argv[++i]);
    else if (a === '--cross-origin') args.crossOrigin = true;
    else if (a === '--same-origin') args.crossOrigin = false;
    else if (a === '--json') args.json = path.resolve(argv[++i]);
    else if (a === '--compare') args.compare = path.resolve(argv[++i]);
  }
  return args;
}

export async function runIoBenchmark(args) {
  const jsPath = path.join(args.pkg, 'cogzilla_wasm.js');
  const wasmPath = path.join(args.pkg, 'cogzilla_wasm_bg.wasm');
  const mod = await import(pathToFileURL(jsPath).href);
  await mod.default({ module_or_path: fs.readFileSync(wasmPath) });

  const files = buildShardedZarrV3Fixture('/zarr');
  const cogPath = path.join(args.fixturesDir, 'mercator_4k_zstd_p3.tif');
  if (!fs.existsSync(cogPath)) {
    throw new Error(`COG fixture not found at ${cogPath} (pass --fixtures-dir)`);
  }
  files.set('/cog/dem.tif', fs.readFileSync(cogPath));

  const origin = await createCountingOrigin({
    files,
    rttMs: args.rttMs,
    exposeContentRange: true,
  });
  const restoreFetch = installBrowserCorsFetchShim({ crossOrigin: args.crossOrigin });

  try {
    const cogUrl = `${origin.baseUrl}/cog/dem.tif`;
    const zarrUrl = `${origin.baseUrl}/zarr`;

    // Probe bounds once to compute deterministic viewport centers
    const cogMeta = await mod.open_cog(cogUrl);
    const cogZ = Math.max(1, (cogMeta.maxzoom ?? cogMeta.max_zoom ?? 12) - 1);
    const cogCenter = centerTile(cogMeta.bounds, cogZ);

    const zarrMeta = await mod.open_zarr(zarrUrl, 'elev', '[]');
    const zarrZ = Math.max(8, zarrMeta.maxzoom ?? zarrMeta.max_zoom ?? 8);
    const zarrCenter = centerTile(zarrMeta.bounds, zarrZ);

    let cogHandle = 0;
    const cogReport = await replayDataset({
      name: 'cog_dem_zstd_p3',
      mod,
      origin,
      openFn: async () => {
        await mod.open_cog(cogUrl);
        cogHandle = mod.compile_render_options(
          JSON.stringify({ algorithm: 'hillshade', resample: 'cubic' }),
        );
      },
      renderFn: (z, x, y) => mod.render_tile_with_handle(cogUrl, z, x, y, cogHandle),
      baseCenter: cogCenter,
    });

    let zarrHandle = 0;
    const zarrReport = await replayDataset({
      name: 'zarr_v3_sharded_elev',
      mod,
      origin,
      openFn: async () => {
        await mod.open_zarr(zarrUrl, 'elev', '[]');
        zarrHandle = mod.compile_zarr_options(
          JSON.stringify({ variable: 'elev', colormap_name: 'viridis', rescale: [0, 4000] }),
        );
      },
      renderFn: (z, x, y) => mod.render_zarr_tile_with_handle(zarrUrl, z, x, y, zarrHandle),
      baseCenter: zarrCenter,
    });

    return {
      env: {
        node: process.version,
        v8: process.versions.v8,
        rtt_ms: args.rttMs,
        cross_origin: args.crossOrigin,
      },
      datasets: {
        cog: cogReport,
        zarr_v3_sharded: zarrReport,
      },
    };
  } finally {
    restoreFetch();
    await origin.close();
  }
}

function printReport(report) {
  console.log(
    `cogzilla-wasm Browser-to-Origin I/O Benchmark (node ${report.env.node}, rtt=${report.env.rtt_ms}ms, cross_origin=${report.env.cross_origin})`,
  );
  for (const [key, ds] of Object.entries(report.datasets)) {
    console.log(`\n  [${key}] (${ds.dataset})`);
    const c = ds.cold_4x4;
    console.log(
      `    cold_4x4       open=${c.open_ms}ms | ttft=${c.viewport.ttft_ms}ms | total=${c.viewport.total_ms}ms | ` +
        `GET=${c.origin.get} (meta=${c.origin.metadata_gets}, data=${c.origin.data_gets}) HEAD=${c.origin.head} OPT=${c.origin.options} | ` +
        `origin=${fmtBytes(c.origin.total_bytes_served)} (meta=${fmtBytes(c.origin.metadata_bytes)}, data=${fmtBytes(c.origin.data_bytes)}) | ` +
        `wasm_bytes=${fmtBytes(c.wasm_telemetry.remote_bytes_fetched)}`,
    );
    const w = ds.warm_4x4;
    console.log(
      `    warm_4x4       ttft=${w.viewport.ttft_ms}ms | total=${w.viewport.total_ms}ms | ` +
        `GET=${w.origin.get} HEAD=${w.origin.head} OPT=${w.origin.options} | origin=${fmtBytes(w.origin.total_bytes_served)}`,
    );
    const p = ds.pan_and_return.pan_plus_1x;
    const r = ds.pan_and_return.return_origin_vp;
    console.log(
      `    pan_+1x        ttft=${p.viewport.ttft_ms}ms | total=${p.viewport.total_ms}ms | ` +
        `GET=${p.origin.get} OPT=${p.origin.options} | origin=${fmtBytes(p.origin.total_bytes_served)}`,
    );
    console.log(
      `    pan_return     ttft=${r.viewport.ttft_ms}ms | total=${r.viewport.total_ms}ms | ` +
        `GET=${r.origin.get} OPT=${r.origin.options} | origin=${fmtBytes(r.origin.total_bytes_served)}`,
    );
    const rp = ds.rapid_pan_zoom;
    console.log(
      `    rapid_pan_zoom p95_vp=${rp.p95_viewport_ms}ms | ` +
        `GET=${rp.origin.get} (meta=${rp.origin.metadata_gets}, data=${rp.origin.data_gets}) HEAD=${rp.origin.head} OPT=${rp.origin.options} | ` +
        `origin=${fmtBytes(rp.origin.total_bytes_served)} | wasm_bytes=${fmtBytes(rp.wasm_telemetry.remote_bytes_fetched)}`,
    );
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = parseArgs(process.argv.slice(2));
  const report = await runIoBenchmark(args);
  printReport(report);
  if (args.json) {
    fs.writeFileSync(args.json, JSON.stringify(report, null, 2) + '\n');
    console.log(`\nWrote JSON report -> ${args.json}`);
  }
}
