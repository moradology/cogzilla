#!/usr/bin/env node
/**
 * Cross-engine WebAssembly benchmark suite for cogzilla-wasm (Node.js/V8, Bun/JSC, Deno/V8).
 *
 * Separately measures:
 *   1. Cold startup (`WebAssembly.compile` vs `init()` instantiation)
 *   2. Linear memory footprint & `memory.grow` delta (`WebAssembly.Memory.buffer.byteLength`)
 *   3. Host-WASM interop (`cache_stats()` JSON roundtrip, `register_local_cog()` copy throughput)
 *   4. Warmed tile rendering throughput (isolates resampling, DEM/OKLab/VM math, PNG encode)
 *   5. Cold-decode tile rendering throughput (isolates Deflate/Pred2/Pred3 decode + allocation)
 *
 * Uses self-contained synthetic tiled EPSG:3857 GeoTIFFs so it runs 100% offline with zero
 * external dependencies or fixtures, and optionally benchmarks real `.tif` fixtures when
 * `--fixtures-dir` is provided.
 */

import { readFileSync, writeFileSync, existsSync, mkdirSync } from 'node:fs';
import { resolve, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { deflateSync } from 'node:zlib';
import { execFileSync } from 'node:child_process';

function detectEngine() {
  if (typeof Bun !== 'undefined') return { name: 'bun', version: Bun.version };
  if (typeof Deno !== 'undefined') return { name: 'deno', version: Deno.version.deno };
  if (typeof process !== 'undefined' && process.versions?.node) {
    return {
      name: 'node',
      version: process.versions.node,
      v8: process.versions.v8 || null,
    };
  }
  return { name: 'unknown', version: 'unknown' };
}

function parseArgs(argv) {
  const args = {
    pkg: null,
    wasm: null,
    fixturesDir: null,
    iters: 15,
    warmup: 6,
    coldIters: 6,
    interopIters: 2000,
    json: null,
    compare: null,
    quiet: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--pkg') args.pkg = argv[++i];
    else if (a === '--wasm') args.wasm = argv[++i];
    else if (a === '--fixtures-dir') args.fixturesDir = argv[++i];
    else if (a === '--iters') args.iters = Number(argv[++i]);
    else if (a === '--warmup') args.warmup = Number(argv[++i]);
    else if (a === '--cold-iters') args.coldIters = Number(argv[++i]);
    else if (a === '--interop-iters') args.interopIters = Number(argv[++i]);
    else if (a === '--json') args.json = argv[++i];
    else if (a === '--compare') args.compare = argv[++i];
    else if (a === '--quiet') args.quiet = true;
    else if (a === '--help' || a === '-h') {
      console.log(`Usage: node benches/wasm/bench_wasm.mjs [options]
  --pkg <dir>            wasm-bindgen --target web output directory
  --wasm <file.wasm>     compile pkg into /tmp/cogzilla-wasm-bench-pkg via wasm-bindgen
  --fixtures-dir <dir>   optional directory with extra .tif fixtures (e.g. benches/fixtures)
  --iters <N>            measured iterations per warm scenario (default: 15)
  --warmup <N>           warmup iterations before timing (default: 6)
  --cold-iters <N>       measured iterations per cold-decode scenario (default: 6)
  --interop-iters <N>    iterations for cache_stats() interop microbench (default: 2000)
  --json <path>          write JSON benchmark report to path
  --compare <base.json>  compare against a baseline JSON report
  --quiet                suppress human-readable table`);
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }
  return args;
}

/**
 * Build a minimal, spec-compliant tiled EPSG:3857 GeoTIFF covering the WebMercator world extent.
 * Supports:
 *   - sampleType: 'u8' (3-band RGB) or 'f32' (1-band DEM/SAR)
 *   - compression: 1 (none) or 8 (Deflate)
 *   - predictor: 1 (none), 2 (horizontal diff for u8), or 3 (floating-point diff for f32)
 */
function buildSyntheticTiledGeoTiff({
  width = 512,
  height = 512,
  tileSize = 256,
  sampleType = 'f32',
  bands = 1,
  compression = 8,
  predictor = 1,
  seed = 0,
}) {
  const isF32 = sampleType === 'f32';
  const bps = isF32 ? 32 : 8;
  const sampleFormat = isF32 ? 3 : 1; // 3 = IEEE float, 1 = uint
  const photo = bands === 3 ? 2 : 1; // 2 = RGB, 1 = MinIsBlack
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
            // Smooth multi-frequency terrain elevation (100m..4200m, strictly positive for SAR dB too)
            const elev =
              1800.0 +
              950.0 * Math.sin(gx * 0.025 + seed) * Math.cos(gy * 0.021 - seed) +
              420.0 * Math.sin((gx + gy) * 0.06 + seed * 0.5) +
              120.0 * Math.cos((gx - gy) * 0.13);
            for (let b = 0; b < bands; b++) {
              const idx = ((r * tileSize + c) * bands + b) * 4;
              dv.setFloat32(idx, Math.max(1.0, elev + b * 50.0), true);
            }
          }
        }
        if (predictor === 3) {
          // TIFF Predictor 3: per-row big-endian byte-plane shuffle + horizontal byte diff
          const rowSamples = tileSize * bands;
          const rowBytes = rowSamples * 4;
          const out = new Uint8Array(tileBytes.length);
          for (let r = 0; r < tileSize; r++) {
            const rowOff = r * rowBytes;
            const shuffled = new Uint8Array(rowBytes);
            for (let s = 0; s < rowSamples; s++) {
              // little-endian bytes [b0,b1,b2,b3] -> big-endian planes [b3,b2,b1,b0]
              const base = rowOff + s * 4;
              shuffled[0 * rowSamples + s] = tileBytes[base + 3];
              shuffled[1 * rowSamples + s] = tileBytes[base + 2];
              shuffled[2 * rowSamples + s] = tileBytes[base + 1];
              shuffled[3 * rowSamples + s] = tileBytes[base + 0];
            }
            out[rowOff] = shuffled[0];
            for (let i = 1; i < rowBytes; i++) {
              out[rowOff + i] = (shuffled[i] - shuffled[i - 1]) & 0xff;
            }
          }
          tileBytes.set(out);
        }
      } else {
        for (let r = 0; r < tileSize; r++) {
          const gy = ty * tileSize + r;
          for (let c = 0; c < tileSize; c++) {
            const gx = tx * tileSize + c;
            for (let b = 0; b < bands; b++) {
              const v =
                ((gx * (3 + b) + gy * (5 - b) + seed * 37 + Math.floor(40 * Math.sin(gx * 0.04))) &
                  0xff) >>>
                0;
              tileBytes[(r * tileSize + c) * bands + b] = v;
            }
          }
        }
        if (predictor === 2) {
          const rowBytes = tileSize * bands;
          for (let r = 0; r < tileSize; r++) {
            const rowOff = r * rowBytes;
            for (let i = rowBytes - 1; i >= bands; i--) {
              tileBytes[rowOff + i] =
                (tileBytes[rowOff + i] - tileBytes[rowOff + i - bands]) & 0xff;
            }
          }
        }
      }

      const payload = compression === 8 ? new Uint8Array(deflateSync(tileBytes)) : tileBytes;
      encodedTiles.push(payload);
    }
  }

  // GeoTIFF tags for EPSG:3857 covering WebMercator world [-20037508.342789244, +20037508.342789244]
  const HALF = 20037508.342789244;
  const pixelScale = new Float64Array([(2 * HALF) / width, (2 * HALF) / height, 0.0]);
  const tiepoint = new Float64Array([0, 0, 0, -HALF, HALF, 0]);
  // GeoKeyDirectory: version 1, rev 1.0, 3 keys:
  //   1024 GTModelTypeGeoKey = 1 (Projected)
  //   1025 GTRasterTypeGeoKey = 1 (PixelIsArea)
  //   3072 ProjectedCSTypeGeoKey = 3857
  const geoKeys = new Uint16Array([
    1, 1, 0, 3,
    1024, 0, 1, 1,
    1025, 0, 1, 1,
    3072, 0, 1, 3857,
  ]);

  const extraBuffers = [];
  const addExtra = (u8) => {
    const idx = extraBuffers.length;
    extraBuffers.push(u8);
    return idx;
  };

  // Build IFD entries (sorted strictly by tag ID per TIFF spec)
  const entries = [];
  const pushTag = (tag, type, count, inlineOrExtraIdx, isExtra = false) => {
    entries.push({ tag, type, count, val: inlineOrExtraIdx, isExtra });
  };

  pushTag(256, 4, 1, width); // ImageWidth
  pushTag(257, 4, 1, height); // ImageLength
  if (bands === 1) {
    pushTag(258, 3, 1, bps); // BitsPerSample
  } else {
    const arr = new Uint16Array(bands).fill(bps);
    pushTag(258, 3, bands, addExtra(new Uint8Array(arr.buffer)), true);
  }
  pushTag(259, 3, 1, compression); // Compression
  pushTag(262, 3, 1, photo); // PhotometricInterpretation
  pushTag(277, 3, 1, bands); // SamplesPerPixel
  pushTag(284, 3, 1, 1); // PlanarConfiguration = Chunky
  pushTag(317, 3, 1, predictor); // Predictor
  pushTag(322, 4, 1, tileSize); // TileWidth
  pushTag(323, 4, 1, tileSize); // TileLength

  const tileOffsetsIdx = addExtra(new Uint8Array(numTiles * 4));
  const tileCountsArr = new Uint32Array(encodedTiles.map((t) => t.byteLength));
  const tileCountsIdx = addExtra(new Uint8Array(tileCountsArr.buffer));
  pushTag(324, 4, numTiles, tileOffsetsIdx, true); // TileOffsets
  pushTag(325, 4, numTiles, tileCountsIdx, true); // TileByteCounts

  if (bands === 1) {
    pushTag(339, 3, 1, sampleFormat); // SampleFormat
  } else {
    const arr = new Uint16Array(bands).fill(sampleFormat);
    pushTag(339, 3, bands, addExtra(new Uint8Array(arr.buffer)), true);
  }

  pushTag(33550, 12, 3, addExtra(new Uint8Array(pixelScale.buffer)), true); // ModelPixelScaleTag
  pushTag(33922, 12, 6, addExtra(new Uint8Array(tiepoint.buffer)), true); // ModelTiepointTag
  pushTag(34735, 3, geoKeys.length, addExtra(new Uint8Array(geoKeys.buffer)), true); // GeoKeyDirectoryTag

  entries.sort((a, b) => a.tag - b.tag);

  // Layout: [Header 8B] [IFD: 2 + 12*N + 4] [extra tag payloads] [tile payloads]
  const ifdOffset = 8;
  const ifdSize = 2 + entries.length * 12 + 4;
  let cursor = ifdOffset + ifdSize;
  const extraOffsets = extraBuffers.map((b) => {
    // 4-byte align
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
  // Little-endian TIFF header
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
    if (e.isExtra) {
      dv.setUint32(p + 8, extraOffsets[e.val], true);
    } else if (e.type === 3 && e.count === 1) {
      dv.setUint16(p + 8, e.val, true);
      dv.setUint16(p + 10, 0, true);
    } else {
      dv.setUint32(p + 8, e.val, true);
    }
    p += 12;
  }
  dv.setUint32(p, 0, true); // next IFD = 0

  for (let i = 0; i < extraBuffers.length; i++) {
    totalBytes.set(extraBuffers[i], extraOffsets[i]);
  }
  for (let i = 0; i < numTiles; i++) {
    totalBytes.set(encodedTiles[i], tileOffsetsArr[i]);
  }
  return totalBytes;
}

function statsFromSamples(samples) {
  const sorted = [...samples].sort((a, b) => a - b);
  const n = sorted.length;
  const median =
    n % 2 === 1 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
  const p95Idx = Math.min(n - 1, Math.floor(0.95 * (n - 1)));
  const sum = sorted.reduce((a, b) => a + b, 0);
  return {
    iters: n,
    min_ms: Number(sorted[0].toFixed(3)),
    median_ms: Number(median.toFixed(3)),
    mean_ms: Number((sum / n).toFixed(3)),
    p95_ms: Number(sorted[p95Idx].toFixed(3)),
    tiles_per_sec: Number((1000 / median).toFixed(1)),
  };
}

async function runBench() {
  const args = parseArgs(process.argv.slice(2));
  let pkgDir = args.pkg;
  if (!pkgDir && args.wasm) {
    pkgDir = '/tmp/cogzilla-wasm-bench-pkg';
    mkdirSync(pkgDir, { recursive: true });
    execFileSync('wasm-bindgen', ['--target', 'web', '--out-dir', pkgDir, resolve(args.wasm)], {
      stdio: 'pipe',
    });
  }
  if (!pkgDir) {
    pkgDir = existsSync('examples/wasm-demo/pkg/cogzilla_wasm.js')
      ? 'examples/wasm-demo/pkg'
      : '/tmp/cogzilla-wasm-bench-pkg';
  }
  pkgDir = resolve(pkgDir);
  const jsPath = join(pkgDir, 'cogzilla_wasm.js');
  const wasmPath = join(pkgDir, 'cogzilla_wasm_bg.wasm');
  if (!existsSync(jsPath) || !existsSync(wasmPath)) {
    throw new Error(`Missing wasm-bindgen artifacts in ${pkgDir} (pass --pkg or --wasm)`);
  }

  const mod = await import(pathToFileURL(jsPath).href);
  const wasmBytes = readFileSync(wasmPath);

  // 1. Cold startup: separate compile vs instantiate
  const tCompile0 = performance.now();
  const compiled = await WebAssembly.compile(wasmBytes);
  const compileMs = performance.now() - tCompile0;

  const tInst0 = performance.now();
  const wasmExports = await mod.default({ module_or_path: compiled });
  const instantiateMs = performance.now() - tInst0;

  const memory = wasmExports.memory;
  let lastMemBytes = memory.buffer.byteLength;
  let peakMemBytes = lastMemBytes;
  let memGrowCount = 0;
  const initialMemBytes = lastMemBytes;

  const trackMemory = () => {
    const cur = memory.buffer.byteLength;
    if (cur > lastMemBytes) {
      memGrowCount += 1;
      lastMemBytes = cur;
    }
    if (cur > peakMemBytes) peakMemBytes = cur;
  };

  // 2. Synthesize deterministic tiled EPSG:3857 GeoTIFFs
  const demP3 = buildSyntheticTiledGeoTiff({
    width: 512,
    height: 512,
    tileSize: 256,
    sampleType: 'f32',
    bands: 1,
    compression: 8,
    predictor: 3,
    seed: 1,
  });
  const rgbP2 = buildSyntheticTiledGeoTiff({
    width: 512,
    height: 512,
    tileSize: 256,
    sampleType: 'u8',
    bands: 3,
    compression: 8,
    predictor: 2,
    seed: 2,
  });
  const rgbScenes = [0, 1, 2, 3].map((s) =>
    buildSyntheticTiledGeoTiff({
      width: 512,
      height: 512,
      tileSize: 256,
      sampleType: 'u8',
      bands: 3,
      compression: 8,
      predictor: 2,
      seed: 10 + s,
    })
  );

  // 3. Interop microbenchmarks
  const tReg0 = performance.now();
  mod.register_local_cog('local://dem_p3.tif', demP3);
  const regDemMs = performance.now() - tReg0;
  trackMemory();

  mod.register_local_cog('local://rgb_p2.tif', rgbP2);
  for (let i = 0; i < rgbScenes.length; i++) {
    mod.register_local_cog(`local://mosaic_${i}.tif`, rgbScenes[i]);
  }
  trackMemory();
  const postRegisterMemBytes = memory.buffer.byteLength;

  // Warmup & measure cache_stats() JSON interop
  for (let i = 0; i < 100; i++) mod.cache_stats();
  const tStats0 = performance.now();
  for (let i = 0; i < args.interopIters; i++) mod.cache_stats();
  const statsTotalMs = performance.now() - tStats0;
  const cacheStatsUs = (statsTotalMs * 1000) / args.interopIters;

  // 4. Warm-cache tile rendering scenarios (isolates resampling, DEM/OKLab/VM math, PNG encode)
  const warmScenarios = [
    {
      id: 'warm_rgb_bilinear',
      url: 'local://rgb_p2.tif',
      z: 1,
      x: 0,
      y: 0,
      opts: { reproject: 'bilinear' },
    },
    {
      id: 'warm_rgb_cubic',
      url: 'local://rgb_p2.tif',
      z: 1,
      x: 0,
      y: 0,
      opts: { reproject: 'cubic' },
    },
    {
      id: 'warm_dem_hillshade_cubic',
      url: 'local://dem_p3.tif',
      z: 1,
      x: 0,
      y: 0,
      opts: { algorithm: 'hillshade', reproject: 'cubic' },
    },
    {
      id: 'warm_dem_shaded_relief_blend0',
      url: 'local://dem_p3.tif',
      z: 1,
      x: 0,
      y: 0,
      opts: {
        algorithm: 'shaded_relief',
        blend_intensity: 0.0,
        cast_shadows: false,
        rescale: [0, 4000],
        reproject: 'cubic',
      },
    },
    {
      id: 'warm_dem_shaded_relief_oklab',
      url: 'local://dem_p3.tif',
      z: 1,
      x: 0,
      y: 0,
      opts: {
        algorithm: 'shaded_relief',
        blend_intensity: 0.6,
        cast_shadows: false,
        rescale: [0, 4000],
        reproject: 'cubic',
      },
    },
    {
      id: 'warm_dem_horizon_shadows',
      url: 'local://dem_p3.tif',
      z: 1,
      x: 0,
      y: 0,
      opts: {
        algorithm: 'hillshade',
        cast_shadows: true,
        shadow_radius: 24,
        reproject: 'bilinear',
      },
    },
    {
      id: 'warm_expr_log10_vm',
      url: 'local://dem_p3.tif',
      z: 1,
      x: 0,
      y: 0,
      opts: {
        expression: '10*log10(b1)',
        rescale: [20, 40],
        colormap_name: 'viridis',
        reproject: 'bilinear',
      },
    },
    {
      id: 'warm_expr_db_preset',
      url: 'local://dem_p3.tif',
      z: 1,
      x: 0,
      y: 0,
      opts: { expression: 'db', rescale: [20, 40], colormap_name: 'viridis', reproject: 'bilinear' },
    },
    {
      id: 'warm_mosaic_4x_lowest',
      url: 'local://mosaic_0.tif',
      z: 1,
      x: 0,
      y: 0,
      opts: {
        extra_urls: ['local://mosaic_1.tif', 'local://mosaic_2.tif', 'local://mosaic_3.tif'],
        pixel_selection: 'lowest',
        reproject: 'bilinear',
      },
    },
  ];

  const results = {};

  const assertPng = (u8, id) => {
    if (
      u8.byteLength < 8 ||
      u8[0] !== 0x89 ||
      u8[1] !== 0x50 ||
      u8[2] !== 0x4e ||
      u8[3] !== 0x47
    ) {
      throw new Error(`Scenario ${id} did not return valid PNG bytes (len=${u8.byteLength})`);
    }
  };

  for (const sc of warmScenarios) {
    const optsJson = JSON.stringify(sc.opts);
    let outBytes = 0;
    for (let i = 0; i < args.warmup; i++) {
      const png = await mod.render_tile(sc.url, sc.z, sc.x, sc.y, optsJson);
      if (i === 0) assertPng(png, sc.id);
      outBytes = png.byteLength;
      trackMemory();
    }
    const samples = [];
    for (let i = 0; i < args.iters; i++) {
      const t0 = performance.now();
      const png = await mod.render_tile(sc.url, sc.z, sc.x, sc.y, optsJson);
      samples.push(performance.now() - t0);
      outBytes = png.byteLength;
      trackMemory();
    }
    results[sc.id] = { ...statsFromSamples(samples), out_bytes: outBytes };
  }

  // 5. Cold-decode scenarios (re-register local COG to invalidate block cache before each iter)
  const coldScenarios = [
    {
      id: 'cold_decode_dem_deflate_p3',
      name: 'local://cold_dem.tif',
      bytes: demP3,
      z: 0,
      x: 0,
      y: 0,
      opts: { algorithm: 'hillshade', reproject: 'bilinear' },
    },
    {
      id: 'cold_decode_rgb_deflate_p2',
      name: 'local://cold_rgb.tif',
      bytes: rgbP2,
      z: 0,
      x: 0,
      y: 0,
      opts: { reproject: 'bilinear' },
    },
  ];

  // Optional real Zstd / LZW fixtures when --fixtures-dir is supplied
  if (args.fixturesDir) {
    const extraFixtures = [
      ['cold_decode_fixture_zstd_p3', 'codec_zstd_p3.tif', { reproject: 'bilinear' }],
      ['cold_decode_fixture_lzw_p3', 'codec_lzw_p3.tif', { reproject: 'bilinear' }],
    ];
    for (const [id, fname, opts] of extraFixtures) {
      const fpath = join(resolve(args.fixturesDir), fname);
      if (existsSync(fpath)) {
        const bytes = new Uint8Array(readFileSync(fpath));
        const vurl = `local://${fname}`;
        mod.register_local_cog(vurl, bytes);
        const meta = await mod.open_cog(vurl);
        const cx = (meta.bounds[0] + meta.bounds[2]) / 2;
        const cy = (meta.bounds[1] + meta.bounds[3]) / 2;
        const z = Math.max(0, Math.min(14, meta.minzoom || 0));
        const n = 2 ** z;
        const tx = Math.max(0, Math.min(n - 1, Math.floor(((cx + 180) / 360) * n)));
        const latRad = (cy * Math.PI) / 180;
        const ty = Math.max(
          0,
          Math.min(
            n - 1,
            Math.floor(((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) * n)
          )
        );
        coldScenarios.push({ id, name: vurl, bytes, z, x: tx, y: ty, opts });
      }
    }
  }

  for (const sc of coldScenarios) {
    const optsJson = JSON.stringify(sc.opts);
    let outBytes = 0;
    for (let i = 0; i < 2; i++) {
      mod.register_local_cog(sc.name, sc.bytes);
      const png = await mod.render_tile(sc.name, sc.z, sc.x, sc.y, optsJson);
      outBytes = png.byteLength;
      trackMemory();
    }
    const samples = [];
    for (let i = 0; i < args.coldIters; i++) {
      mod.register_local_cog(sc.name, sc.bytes);
      const t0 = performance.now();
      const png = await mod.render_tile(sc.name, sc.z, sc.x, sc.y, optsJson);
      samples.push(performance.now() - t0);
      outBytes = png.byteLength;
      trackMemory();
    }
    results[sc.id] = { ...statsFromSamples(samples), out_bytes: outBytes };
  }

  const report = {
    engine: detectEngine(),
    wasm_path: wasmPath,
    wasm_raw_bytes: wasmBytes.byteLength,
    startup: {
      compile_ms: Number(compileMs.toFixed(2)),
      instantiate_ms: Number(instantiateMs.toFixed(2)),
      total_ms: Number((compileMs + instantiateMs).toFixed(2)),
    },
    memory: {
      initial_bytes: initialMemBytes,
      initial_pages: initialMemBytes / 65536,
      post_register_bytes: postRegisterMemBytes,
      peak_bytes: peakMemBytes,
      peak_pages: peakMemBytes / 65536,
      delta_bytes: peakMemBytes - initialMemBytes,
      added_pages: (peakMemBytes - initialMemBytes) / 65536,
      observed_grow_events: memGrowCount,
    },
    interop: {
      register_local_cog_ms: Number(regDemMs.toFixed(3)),
      register_local_cog_bytes: demP3.byteLength,
      register_local_cog_mib_s: Number(
        (demP3.byteLength / 1048576 / Math.max(regDemMs / 1000, 1e-6)).toFixed(1)
      ),
      cache_stats_us_per_call: Number(cacheStatsUs.toFixed(2)),
      cache_stats_iters: args.interopIters,
    },
    scenarios: results,
  };

  if (args.json) {
    writeFileSync(resolve(args.json), JSON.stringify(report, null, 2) + '\n');
  }

  if (!args.quiet) {
    const base = args.compare ? JSON.parse(readFileSync(resolve(args.compare), 'utf8')) : null;
    const fmtPct = (cur, prev) => {
      if (prev == null || prev === 0) return '';
      const pct = ((cur - prev) / prev) * 100;
      const sign = pct > 0 ? '+' : '';
      return `  [${sign}${pct.toFixed(1)}%]`;
    };
    const eng = report.engine;
    console.log(
      `cogzilla-wasm Benchmark (${eng.name} ${eng.version}${eng.v8 ? `, V8 ${eng.v8}` : ''})`
    );
    console.log(
      `  WASM raw: ${(report.wasm_raw_bytes / 1048576).toFixed(2)} MiB | ` +
        `Startup: compile=${report.startup.compile_ms}ms + inst=${report.startup.instantiate_ms}ms = ${report.startup.total_ms}ms` +
        (base ? fmtPct(report.startup.total_ms, base.startup?.total_ms) : '')
    );
    console.log(
      `  Memory:   init=${(report.memory.initial_bytes / 1048576).toFixed(2)} MiB -> ` +
        `peak=${(report.memory.peak_bytes / 1048576).toFixed(2)} MiB ` +
        `(Δ+${(report.memory.delta_bytes / 1048576).toFixed(2)} MiB, grows≥${report.memory.observed_grow_events})`
    );
    console.log(
      `  Interop:  cache_stats=${report.interop.cache_stats_us_per_call} µs/call` +
        (base
          ? fmtPct(report.interop.cache_stats_us_per_call, base.interop?.cache_stats_us_per_call)
          : '') +
        ` | register_local_cog=${report.interop.register_local_cog_ms} ms`
    );
    console.log('  Scenarios (median / p95 ms per 256×256 tile):');
    for (const [id, r] of Object.entries(report.scenarios)) {
      const delta = base?.scenarios?.[id] ? fmtPct(r.median_ms, base.scenarios[id].median_ms) : '';
      console.log(
        `    ${id.padEnd(32)} ${String(r.median_ms).padStart(7)} ms  ` +
          `(p95 ${String(r.p95_ms).padStart(7)} ms, ${String(r.tiles_per_sec).padStart(6)} t/s, ${r.out_bytes} B)${delta}`
      );
    }
  }
}

runBench().catch((err) => {
  console.error(err);
  process.exit(1);
});
