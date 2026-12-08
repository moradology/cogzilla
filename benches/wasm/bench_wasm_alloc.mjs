#!/usr/bin/env node
/**
 * Reproducible WASM allocator, linear-memory high-water mark, exact `memory.grow` opcode counter,
 * `.wasm` size (Raw / Gzip-9 / Brotli-11), and 208-tile multi-pipeline stress benchmark (#1326).
 *
 * Instruments every `memory.grow` (`0x40 <memidx>`) instruction in the WASM binary with an
 * exported mutable `i32` global (`__cogzilla_mem_grow_count`) so exact `memory.grow` invocations
 * are counted deterministically across:
 *   - Phase A: 96 mixed COG tiles across 8 DEMs + 4 RGBs with an 8 MiB block cache (forces LRU
 *     eviction + slab/heap block reuse under realistic worker memory pressure)
 *   - Phase B: 16 4-scene `lowest` Mosaic tiles (multi-scene composite + fold + PNG encode)
 *   - Phase C: 32 Sharded Zarr v3 tiles (HTTP range coalescer, shard index cache, gzip decode)
 *   - Phase D: 64 `colorize_f32_tile_png` client-side restyle frames (PNG output scratch reuse)
 */

import { readFileSync, writeFileSync, existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { resolve, join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { deflateSync, gzipSync, brotliCompressSync, constants as zlibConstants } from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { performance } from 'node:perf_hooks';
import { buildShardedZarrV3Fixture, createCountingOrigin } from './bench_wasm_io.mjs';

function parseArgs(argv) {
  const args = {
    pkg: null,
    wasm: null,
    json: null,
    compare: null,
    quiet: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--pkg') args.pkg = argv[++i];
    else if (a === '--wasm') args.wasm = argv[++i];
    else if (a === '--json') args.json = argv[++i];
    else if (a === '--compare') args.compare = argv[++i];
    else if (a === '--quiet') args.quiet = true;
    else if (a === '--help' || a === '-h') {
      console.log(`Usage: node benches/wasm/bench_wasm_alloc.mjs [options]
  --pkg <dir>            wasm-bindgen --target web output directory
  --wasm <file.wasm>     compile pkg into a unique temporary directory via wasm-bindgen
  --json <path>          write JSON report to path
  --compare <base.json>  compare against a baseline JSON report
  --quiet                suppress human-readable table`);
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }
  return args;
}

function resolvePkgDir(args) {
  if (args.pkg) return { pkgDir: resolve(args.pkg), tempDir: null };
  if (args.wasm) {
    const wasmPath = resolve(args.wasm);
    const outDir = mkdtempSync(join(tmpdir(), 'cogzilla-wasm-alloc-'));
    try {
      execFileSync('wasm-bindgen', ['--target', 'web', '--out-dir', outDir, wasmPath], {
        stdio: 'inherit',
      });
    } catch (err) {
      rmSync(outDir, { recursive: true, force: true });
      throw err;
    }
    return { pkgDir: outDir, tempDir: outDir };
  }
  const defaultWasm = resolve('target/wasm32-unknown-unknown/release/cogzilla_wasm.wasm');
  if (existsSync(defaultWasm)) {
    return resolvePkgDir({ ...args, wasm: defaultWasm });
  }
  throw new Error('Provide --pkg <wasm-bindgen-web-dir> or --wasm <cogzilla_wasm.wasm>');
}

function readUleb(buf, pos) {
  let val = 0;
  let shift = 0;
  while (true) {
    const b = buf[pos++];
    val |= (b & 0x7f) << shift;
    if ((b & 0x80) === 0) return [val >>> 0, pos];
    shift += 7;
  }
}

function readSleb(buf, pos) {
  let val = 0;
  let shift = 0;
  while (true) {
    const b = buf[pos++];
    val |= (b & 0x7f) << shift;
    shift += 7;
    if ((b & 0x80) === 0) {
      if ((b & 0x40) !== 0 && shift < 32) val |= (~0 << shift);
      return [val, pos];
    }
  }
}

function encodeUleb(val) {
  const out = [];
  let v = val >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return Uint8Array.from(out);
}

function skipLimits(buf, pos) {
  const flags = buf[pos++];
  [, pos] = readUleb(buf, pos);
  if (flags & 0x01) [, pos] = readUleb(buf, pos);
  return pos;
}

function skipMemarg(buf, pos) {
  let align;
  [align, pos] = readUleb(buf, pos);
  if (align & 0x40) [, pos] = readUleb(buf, pos);
  [, pos] = readUleb(buf, pos);
  return pos;
}

function concatChunks(chunks) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

/**
 * Instrument every `memory.grow` (`0x40 <memidx>`) opcode in a WASM v1 binary to increment an
 * exported mutable `i32` global `__cogzilla_mem_grow_count`.
 */
export function instrumentWasmMemoryGrow(rawBytes) {
  const buf = new Uint8Array(rawBytes);
  let pos = 8;
  const sections = [];
  let numImportedGlobals = 0;
  let numDefinedGlobals = 0;

  while (pos < buf.length) {
    const id = buf[pos++];
    let size;
    [size, pos] = readUleb(buf, pos);
    const payload = buf.subarray(pos, pos + size);
    pos += size;

    if (id === 2) {
      let p = 0;
      let count;
      [count, p] = readUleb(payload, p);
      for (let i = 0; i < count; i++) {
        let modLen, fieldLen;
        [modLen, p] = readUleb(payload, p);
        p += modLen;
        [fieldLen, p] = readUleb(payload, p);
        p += fieldLen;
        const kind = payload[p++];
        if (kind === 0) [, p] = readUleb(payload, p);
        else if (kind === 1) { p += 1; p = skipLimits(payload, p); }
        else if (kind === 2) p = skipLimits(payload, p);
        else if (kind === 3) { p += 2; numImportedGlobals++; }
        else if (kind === 4) { p += 1; [, p] = readUleb(payload, p); }
      }
    } else if (id === 6) {
      [numDefinedGlobals] = readUleb(payload, 0);
    }
    sections.push({ id, payload });
  }

  const growCountGlobalIdx = numImportedGlobals + numDefinedGlobals;
  const injectPrefix = concatChunks([
    Uint8Array.from([0x23]), encodeUleb(growCountGlobalIdx),
    Uint8Array.from([0x41, 0x01, 0x6a, 0x24]), encodeUleb(growCountGlobalIdx),
  ]);

  let growSitesFound = 0;

  function instrumentFunctionBody(body) {
    let p = 0;
    const end = body.length;
    let localDecls;
    [localDecls, p] = readUleb(body, p);
    for (let i = 0; i < localDecls; i++) {
      [, p] = readUleb(body, p);
      p += 1;
    }
    const edits = [];
    while (p < end) {
      const opPos = p;
      const op = body[p++];
      if (
        op === 0x00 || op === 0x01 || op === 0x05 || op === 0x0b || op === 0x0f ||
        op === 0x1a || op === 0x1b || (op >= 0x45 && op <= 0xc4) || op === 0xd1
      ) {
        // zero-immediate control, stack, numeric, conversion, sign-ext, and ref.is_null opcodes
      } else if (op === 0x02 || op === 0x03 || op === 0x04) {
        if (p < end && [0x40, 0x7f, 0x7e, 0x7d, 0x7c, 0x7b, 0x70, 0x6f].includes(body[p])) p += 1;
        else [, p] = readSleb(body, p);
      } else if (op === 0x0c || op === 0x0d || op === 0x10 || op === 0x12 || (op >= 0x20 && op <= 0x26) || op === 0x3f || op === 0xd2) {
        [, p] = readUleb(body, p);
      } else if (op === 0x0e) {
        let n;
        [n, p] = readUleb(body, p);
        for (let i = 0; i <= n; i++) [, p] = readUleb(body, p);
      } else if (op === 0x11 || op === 0x13) {
        [, p] = readUleb(body, p);
        [, p] = readUleb(body, p);
      } else if (op === 0x1c) {
        let n;
        [n, p] = readUleb(body, p);
        p += n;
      } else if (op >= 0x28 && op <= 0x3e) {
        p = skipMemarg(body, p);
      } else if (op === 0x40) {
        [, p] = readUleb(body, p);
        edits.push(opPos);
        growSitesFound++;
      } else if (op === 0x41 || op === 0x42 || op === 0xd0) {
        [, p] = readSleb(body, p);
      } else if (op === 0x43) {
        p += 4;
      } else if (op === 0x44) {
        p += 8;
      } else if (op === 0xfc) {
        let sub;
        [sub, p] = readUleb(body, p);
        if (sub <= 7) {
          // trunc_sat_* (0 immediates)
        } else if (sub === 8 || sub === 10 || sub === 12 || sub === 14) {
          [, p] = readUleb(body, p);
          [, p] = readUleb(body, p);
        } else if (sub === 9 || sub === 11 || sub === 13 || sub === 15 || sub === 16 || sub === 17) {
          [, p] = readUleb(body, p);
        } else {
          throw new Error(`Unsupported WASM 0xfc sub-opcode ${sub} at body offset ${opPos}`);
        }
      } else if (op === 0xfd) {
        let sub;
        [sub, p] = readUleb(body, p);
        if (sub <= 11 || sub === 92 || sub === 93) p = skipMemarg(body, p);
        else if (sub === 12 || sub === 13) p += 16;
        else if (sub >= 21 && sub <= 34) p += 1;
        else if (sub >= 84 && sub <= 91) { p = skipMemarg(body, p); p += 1; }
        else if ((sub >= 14 && sub <= 20) || (sub >= 35 && sub <= 83) || (sub >= 94 && sub <= 282)) {
          // SIMD128 / Relaxed-SIMD register ops (0 immediates)
        } else {
          throw new Error(`Unsupported WASM 0xfd sub-opcode ${sub} at body offset ${opPos}`);
        }
      } else if (op === 0xfe) {
        let sub;
        [sub, p] = readUleb(body, p);
        if (sub === 3) p += 1;
        else if (sub <= 2 || (sub >= 0x10 && sub <= 0x4e)) p = skipMemarg(body, p);
        else throw new Error(`Unsupported WASM 0xfe sub-opcode ${sub} at body offset ${opPos}`);
      } else {
        throw new Error(
          `Unsupported WASM opcode 0x${op.toString(16).padStart(2, '0')} at body offset ${opPos}`
        );
      }
    }
    if (edits.length === 0) return body;
    const parts = [];
    let last = 0;
    for (const at of edits) {
      parts.push(body.subarray(last, at));
      parts.push(injectPrefix);
      last = at;
    }
    parts.push(body.subarray(last));
    return concatChunks(parts);
  }

  const outChunks = [buf.subarray(0, 8)];
  let sawGlobalSection = false;
  for (const sec of sections) {
    let payload = sec.payload;
    if (sec.id === 6) {
      sawGlobalSection = true;
      const [oldCount, restPos] = readUleb(payload, 0);
      payload = concatChunks([
        encodeUleb(oldCount + 1),
        payload.subarray(restPos),
        Uint8Array.from([0x7f, 0x01, 0x41, 0x00, 0x0b]),
      ]);
    } else if (sec.id === 7) {
      if (!sawGlobalSection) {
        const gPay = Uint8Array.from([0x01, 0x7f, 0x01, 0x41, 0x00, 0x0b]);
        outChunks.push(Uint8Array.from([6]), encodeUleb(gPay.length), gPay);
        sawGlobalSection = true;
      }
      const [oldCount, restPos] = readUleb(payload, 0);
      const expName = new TextEncoder().encode('__cogzilla_mem_grow_count');
      payload = concatChunks([
        encodeUleb(oldCount + 1),
        payload.subarray(restPos),
        encodeUleb(expName.length),
        expName,
        Uint8Array.from([0x03]),
        encodeUleb(growCountGlobalIdx),
      ]);
    } else if (sec.id === 10) {
      let cp = 0;
      let fnCount;
      [fnCount, cp] = readUleb(payload, cp);
      const fnChunks = [encodeUleb(fnCount)];
      for (let i = 0; i < fnCount; i++) {
        let blen;
        [blen, cp] = readUleb(payload, cp);
        const newBody = instrumentFunctionBody(payload.subarray(cp, cp + blen));
        cp += blen;
        fnChunks.push(encodeUleb(newBody.length), newBody);
      }
      payload = concatChunks(fnChunks);
    }
    outChunks.push(Uint8Array.from([sec.id]), encodeUleb(payload.length), payload);
  }

  const instrumented = concatChunks(outChunks);
  if (!WebAssembly.validate(instrumented)) {
    throw new Error('Instrumented WASM failed WebAssembly.validate()!');
  }
  return { instrumented, growSitesFound };
}

function measureBinarySizes(rawWasm) {
  const gz = gzipSync(rawWasm, { level: 9 });
  const br = brotliCompressSync(rawWasm, {
    params: { [zlibConstants.BROTLI_PARAM_QUALITY]: 11 },
  });
  return {
    raw_bytes: rawWasm.byteLength,
    gzip_9_bytes: gz.byteLength,
    brotli_11_bytes: br.byteLength,
  };
}

function buildSyntheticCog({ width = 512, height = 512, tileSize = 256, isF32 = true, bands = 1, seed = 1 }) {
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
            const elev = 1500.0 + 900.0 * Math.sin(gx * 0.025 + seed) * Math.cos(gy * 0.021 - seed);
            dv.setFloat32((r * tileSize + c) * 4, Math.max(1.0, elev), true);
          }
        }
      } else {
        for (let i = 0; i < tileBytes.length; i++) {
          tileBytes[i] = (i * 17 + seed * 31 + tx * 7 + ty * 13) & 0xff;
        }
      }
      encodedTiles.push(new Uint8Array(deflateSync(tileBytes, { level: 1 })));
    }
  }

  const HALF = 20037508.342789244;
  const pixelScale = new Float64Array([(2 * HALF) / width, (2 * HALF) / height, 0.0]);
  const tiepoint = new Float64Array([0, 0, 0, -HALF, HALF, 0]);
  const geoKeys = new Uint16Array([1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857]);
  const extraBuffers = [];
  const addExtra = (u8) => { extraBuffers.push(u8); return extraBuffers.length - 1; };
  const entries = [];
  const pushTag = (tag, type, count, val, isExtra = false) => entries.push({ tag, type, count, val, isExtra });
  pushTag(256, 4, 1, width);
  pushTag(257, 4, 1, height);
  if (bands === 1) pushTag(258, 3, 1, bps);
  else pushTag(258, 3, bands, addExtra(new Uint8Array(new Uint16Array(bands).fill(bps).buffer)), true);
  pushTag(259, 3, 1, 8);
  pushTag(262, 3, 1, photo);
  pushTag(277, 3, 1, bands);
  pushTag(284, 3, 1, 1);
  pushTag(317, 3, 1, 1);
  pushTag(322, 4, 1, tileSize);
  pushTag(323, 4, 1, tileSize);
  const tileOffsetsIdx = addExtra(new Uint8Array(numTiles * 4));
  const tileCountsIdx = addExtra(new Uint8Array(new Uint32Array(encodedTiles.map((t) => t.byteLength)).buffer));
  pushTag(324, 4, numTiles, tileOffsetsIdx, true);
  pushTag(325, 4, numTiles, tileCountsIdx, true);
  if (bands === 1) pushTag(339, 3, 1, sampleFormat);
  else pushTag(339, 3, bands, addExtra(new Uint8Array(new Uint16Array(bands).fill(sampleFormat).buffer)), true);
  pushTag(33550, 12, 3, addExtra(new Uint8Array(pixelScale.buffer)), true);
  pushTag(33922, 12, 6, addExtra(new Uint8Array(tiepoint.buffer)), true);
  pushTag(34735, 3, geoKeys.length, addExtra(new Uint8Array(geoKeys.buffer)), true);
  entries.sort((a, b) => a.tag - b.tag);

  const ifdOffset = 8;
  let cursor = ifdOffset + 2 + entries.length * 12 + 4;
  const extraOffsets = extraBuffers.map((b) => { cursor = (cursor + 3) & ~3; const o = cursor; cursor += b.byteLength; return o; });
  const tileOffsetsArr = new Uint32Array(numTiles);
  for (let i = 0; i < numTiles; i++) { cursor = (cursor + 3) & ~3; tileOffsetsArr[i] = cursor; cursor += encodedTiles[i].byteLength; }
  extraBuffers[tileOffsetsIdx] = new Uint8Array(tileOffsetsArr.buffer);
  const totalBytes = new Uint8Array(cursor);
  const dv = new DataView(totalBytes.buffer);
  totalBytes[0] = 0x49; totalBytes[1] = 0x49;
  dv.setUint16(2, 42, true); dv.setUint32(4, ifdOffset, true);
  let p = ifdOffset;
  dv.setUint16(p, entries.length, true); p += 2;
  for (const e of entries) {
    dv.setUint16(p, e.tag, true); dv.setUint16(p + 2, e.type, true); dv.setUint32(p + 4, e.count, true);
    if (e.isExtra) dv.setUint32(p + 8, extraOffsets[e.val], true);
    else if (e.type === 3 && e.count === 1) { dv.setUint16(p + 8, e.val, true); dv.setUint16(p + 10, 0, true); }
    else dv.setUint32(p + 8, e.val, true);
    p += 12;
  }
  dv.setUint32(p, 0, true);
  for (let i = 0; i < extraBuffers.length; i++) totalBytes.set(extraBuffers[i], extraOffsets[i]);
  for (let i = 0; i < numTiles; i++) totalBytes.set(encodedTiles[i], tileOffsetsArr[i]);
  return totalBytes;
}

async function runStressSuite(pkgDir, rawWasm, fixtures, { instrument = false, compiledModule = null, runIdx = 0 } = {}) {
  const jsPath = join(pkgDir, 'cogzilla_wasm.js');
  const { instrumented, growSitesFound } = instrument
    ? instrumentWasmMemoryGrow(rawWasm)
    : { instrumented: rawWasm, growSitesFound: 0 };

  const mod = await import(`${pathToFileURL(jsPath).href}?t=${Date.now()}_${instrument}_${runIdx}`);
  const compiled = compiledModule || (await WebAssembly.compile(instrumented));
  const exports = await mod.default({ module_or_path: compiled });

  const getGrowCount = () =>
    instrument ? exports.__cogzilla_mem_grow_count.value >>> 0 : null;
  const getPages = () => exports.memory.buffer.byteLength / 65536;

  const initPages = getPages();
  const initGrows = getGrowCount();

  // Realistic 8 MiB decoded block cache forces LRU eviction + slab/heap reuse across 12 COGs
  mod.set_block_cache_bytes(8 * 1024 * 1024);

  for (let i = 0; i < fixtures.dems.length; i++) mod.register_local_cog(`local://dem_${i}.tif`, fixtures.dems[i]);
  for (let i = 0; i < fixtures.rgbs.length; i++) mod.register_local_cog(`local://rgb_${i}.tif`, fixtures.rgbs[i]);

  const postRegPages = getPages();
  const postRegGrows = getGrowCount();

  const hHill = mod.compile_render_options(JSON.stringify({ algorithm: 'hillshade', reproject: 'cubic' }));
  const hOklab = mod.compile_render_options(JSON.stringify({
    algorithm: 'shaded_relief', blend_intensity: 0.6, rescale: [0, 3500], reproject: 'cubic',
  }));
  const hExpr = mod.compile_render_options(JSON.stringify({
    expression: '10*log10(b1)', rescale: [20, 40], colormap_name: 'viridis', reproject: 'bilinear',
  }));
  const hRgb = mod.compile_render_options(JSON.stringify({ reproject: 'bilinear' }));
  const hMosaic = mod.compile_render_options(JSON.stringify({
    extra_urls: ['local://rgb_1.tif', 'local://rgb_2.tif', 'local://rgb_3.tif'],
    pixel_selection: 'lowest',
    reproject: 'bilinear',
  }));
  const hZarr = mod.compile_zarr_options(JSON.stringify({
    variable: 'elev', rescale: [0, 3000], colormap_name: 'viridis', reproject: 'bilinear',
  }));

  const origin = await createCountingOrigin({ files: fixtures.zarrFiles, rttMs: 0, exposeContentRange: true });

  const t0 = performance.now();
  let tilesRendered = 0;

  // Phase A: 96 mixed COG tiles across 8 DEMs + 4 RGBs (exceeds 8 MiB block cache -> eviction churn)
  for (let round = 0; round < 2; round++) {
    for (let d = 0; d < 8; d++) {
      for (let ty = 0; ty < 2; ty++) {
        for (let tx = 0; tx < 2; tx++) {
          const handle = ((d + tx + ty) % 3 === 0) ? hOklab : (((d + tx) % 2 === 0) ? hHill : hExpr);
          await mod.render_tile_with_handle(`local://dem_${d}.tif`, 2, tx, ty, handle);
          tilesRendered++;
        }
      }
    }
    for (let r = 0; r < 4; r++) {
      for (let tx = 0; tx < 4; tx++) {
        await mod.render_tile_with_handle(`local://rgb_${r}.tif`, 2, tx, r, hRgb);
        tilesRendered++;
      }
    }
  }
  const afterCogPages = getPages();
  const afterCogGrows = getGrowCount();

  // Phase B: 16 4-scene `lowest` Mosaic tiles
  for (let ty = 0; ty < 4; ty++) {
    for (let tx = 0; tx < 4; tx++) {
      await mod.render_tile_with_handle('local://rgb_0.tif', 2, tx, ty, hMosaic);
      tilesRendered++;
    }
  }
  const afterMosaicPages = getPages();
  const afterMosaicGrows = getGrowCount();

  // Phase C: 32 Sharded Zarr v3 tiles
  const rawZarrMeta = await mod.open_zarr(`${origin.baseUrl}/zarr`, 'elev', '[]');
  const zarrMeta = typeof rawZarrMeta === 'string' ? JSON.parse(rawZarrMeta) : rawZarrMeta;
  const z = Math.min(8, zarrMeta.maxzoom);
  const n = 2 ** z;
  const cx = (zarrMeta.bounds[0] + zarrMeta.bounds[2]) / 2;
  const cy = (zarrMeta.bounds[1] + zarrMeta.bounds[3]) / 2;
  const tx0 = Math.floor(((cx + 180) / 360) * n) - 1;
  const latRad = (cy * Math.PI) / 180;
  const ty0 = Math.floor(((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) * n) - 1;
  for (let pass = 0; pass < 2; pass++) {
    for (let dy = 0; dy < 4; dy++) {
      for (let dx = 0; dx < 4; dx++) {
        await mod.render_zarr_tile_with_handle(`${origin.baseUrl}/zarr`, z, tx0 + dx, ty0 + dy, hZarr);
        tilesRendered++;
      }
    }
  }
  const afterZarrPages = getPages();
  const afterZarrGrows = getGrowCount();

  // Phase D: 64 `colorize_f32_tile_png` client-side restyle frames
  for (let frame = 0; frame < 64; frame++) {
    mod.colorize_f32_tile_png(fixtures.samplePlane, 256, 256, frame * 10, 2500 + frame * 10, 'viridis');
    tilesRendered++;
  }
  const finalPages = getPages();
  const finalGrows = getGrowCount();
  const totalMs = performance.now() - t0;

  await origin.close();

  return {
    tiles_rendered: tilesRendered,
    total_ms: Number(totalMs.toFixed(2)),
    ms_per_tile: Number((totalMs / tilesRendered).toFixed(3)),
    grow_sites_in_binary: growSitesFound,
    pages: {
      init: initPages,
      post_register: postRegPages,
      after_cog_96: afterCogPages,
      after_mosaic_112: afterMosaicPages,
      after_zarr_144: afterZarrPages,
      final_208: finalPages,
      peak_bytes: finalPages * 65536,
      peak_mib: Number(((finalPages * 65536) / 1048576).toFixed(2)),
      added_pages: finalPages - initPages,
    },
    exact_memory_grows: instrument ? {
      init: initGrows,
      post_register: postRegGrows,
      after_cog_96: afterCogGrows,
      after_mosaic_112: afterMosaicGrows,
      after_zarr_144: afterZarrGrows,
      final_208: finalGrows,
    } : null,
  };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const { pkgDir, tempDir } = resolvePkgDir(args);
  try {
    const wasmPath = join(pkgDir, 'cogzilla_wasm_bg.wasm');
    const rawWasm = readFileSync(wasmPath);
    const binarySizes = measureBinarySizes(rawWasm);

    const samplePlane = new Float32Array(256 * 256);
    for (let i = 0; i < samplePlane.length; i++) {
      samplePlane[i] = (i % 19 === 0) ? NaN : (i * 0.05);
    }
    const fixtures = {
      dems: Array.from({ length: 8 }, (_, i) =>
        buildSyntheticCog({ width: 1024, height: 1024, isF32: true, bands: 1, seed: i + 1 })
      ),
      rgbs: Array.from({ length: 4 }, (_, i) =>
        buildSyntheticCog({ width: 1024, height: 1024, isF32: false, bands: 3, seed: 20 + i })
      ),
      zarrFiles: buildShardedZarrV3Fixture('/zarr'),
      samplePlane,
    };

    // Pre-compile WebAssembly.Module once and take the median of 3 fresh-instance runs to
    // eliminate V8 background Liftoff -> TurboFan tier-up variance while preserving cold WASM heap/caches.
    const compiledUninst = await WebAssembly.compile(rawWasm);
    const runs = [];
    for (let r = 0; r < 3; r++) {
      runs.push(await runStressSuite(pkgDir, rawWasm, fixtures, {
        instrument: false,
        compiledModule: compiledUninst,
        runIdx: r,
      }));
    }
    runs.sort((a, b) => a.total_ms - b.total_ms);
    const timed = runs[1];
    const counted = await runStressSuite(pkgDir, rawWasm, fixtures, { instrument: true, runIdx: 99 });

    const report = {
      pkg: pkgDir,
      binary_sizes: binarySizes,
      tiles_rendered: timed.tiles_rendered,
      total_ms: timed.total_ms,
      ms_per_tile: timed.ms_per_tile,
      grow_sites_in_binary: counted.grow_sites_in_binary,
      pages: timed.pages,
      exact_memory_grows: counted.exact_memory_grows,
    };

    if (args.json) {
      writeFileSync(resolve(args.json), `${JSON.stringify(report, null, 2)}\n`);
    }

    if (!args.quiet) {
      console.log('========================================================================');
      console.log(`  cogzilla-wasm Allocator & Exact memory.grow Stress Report (#1326)`);
      console.log('========================================================================');
      console.log(`  Package:      ${pkgDir}`);
      console.log(
        `  Binary size:  raw ${(binarySizes.raw_bytes / 1048576).toFixed(2)} MiB (${binarySizes.raw_bytes} B) | ` +
        `gzip-9 ${(binarySizes.gzip_9_bytes / 1048576).toFixed(2)} MiB | ` +
        `brotli-11 ${(binarySizes.brotli_11_bytes / 1048576).toFixed(2)} MiB (${binarySizes.brotli_11_bytes} B)`
      );
      console.log(`  Workload:     ${report.tiles_rendered} tiles (96 COG + 16 4x-Mosaic + 32 Sharded-Zarr + 64 restyle)`);
      console.log(`  Throughput:   ${report.total_ms.toFixed(2)} ms total (${report.ms_per_tile.toFixed(3)} ms/tile)`);
      console.log(
        `  Linear mem:   ${report.pages.init} -> ${report.pages.final_208} pages ` +
        `(${report.pages.peak_mib.toFixed(2)} MiB peak, +${report.pages.added_pages} pages; ` +
        `post_reg=${report.pages.post_register}, cog=${report.pages.after_cog_96}, ` +
        `mosaic=${report.pages.after_mosaic_112}, zarr=${report.pages.after_zarr_144})`
      );
      console.log(
        `  Exact grows:  ${report.exact_memory_grows.final_208} calls ` +
        `(post_reg=${report.exact_memory_grows.post_register}, cog=${report.exact_memory_grows.after_cog_96}, ` +
        `mosaic=${report.exact_memory_grows.after_mosaic_112}, zarr=${report.exact_memory_grows.after_zarr_144})`
      );
      if (args.compare) {
        const base = JSON.parse(readFileSync(resolve(args.compare), 'utf8'));
        const dPages = report.pages.final_208 - base.pages.final_208;
        const dGrows = report.exact_memory_grows.final_208 - base.exact_memory_grows.final_208;
        const dMsPct = ((report.total_ms - base.total_ms) / base.total_ms) * 100;
        console.log('------------------------------------------------------------------------');
        console.log(
          `  vs baseline:  pages ${dPages >= 0 ? '+' : ''}${dPages} (${(dPages * 64 / 1024).toFixed(2)} MiB) | ` +
          `exact grows ${dGrows >= 0 ? '+' : ''}${dGrows} | ` +
          `time ${dMsPct >= 0 ? '+' : ''}${dMsPct.toFixed(1)}%`
        );
      }
      console.log('========================================================================');
    }
  } finally {
    if (tempDir) rmSync(tempDir, { recursive: true, force: true });
  }
}

const isDirectRun =
  typeof process !== 'undefined' &&
  process.argv?.[1] &&
  resolve(process.argv[1]) === resolve(new URL(import.meta.url).pathname);

if (isDirectRun) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
