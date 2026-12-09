import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import vm from 'node:vm';

import {
  buildSyntheticMercatorCog,
  buildViewportCoords,
  packTileCoords,
} from './bench_wasm_1323.mjs';
import { buildShardedZarrV3Fixture, createCountingOrigin } from './bench_wasm_io.mjs';

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(THIS_DIR, '../..');

let cachedSessionPromise = null;

async function getWasmSession() {
  if (cachedSessionPromise) return cachedSessionPromise;
  cachedSessionPromise = (async () => {
    let pkgDir = process.env.COGZILLA_WASM_PKG ? resolve(process.env.COGZILLA_WASM_PKG) : null;
    if (!pkgDir) {
      const wasmArtifact = join(
        REPO_ROOT,
        'target/wasm32-unknown-unknown/release/cogzilla_wasm.wasm',
      );
      // Always delegate staleness detection across workspace crates to Cargo's own fingerprint check.
      execFileSync(
        'cargo',
        [
          'build',
          '--target',
          'wasm32-unknown-unknown',
          '--release',
          '--locked',
          '-p',
          'cogzilla-wasm',
        ],
        {
          cwd: REPO_ROOT,
          env: {
            ...process.env,
            CARGO_INCREMENTAL: '0',
            RUSTFLAGS: `${process.env.RUSTFLAGS || ''} -C target-feature=+simd128`.trim(),
          },
          stdio: 'pipe',
        },
      );
      pkgDir = join(tmpdir(), `cogzilla-wasm-test-1323-${process.pid}`);
      mkdirSync(pkgDir, { recursive: true });
      execFileSync('wasm-bindgen', ['--target', 'web', '--out-dir', pkgDir, wasmArtifact], {
        cwd: REPO_ROOT,
        stdio: 'pipe',
      });
    }

    const jsPath = join(pkgDir, 'cogzilla_wasm.js');
    const wasmPath = join(pkgDir, 'cogzilla_wasm_bg.wasm');
    const mod = await import(`${pathToFileURL(jsPath).href}?v=${Date.now()}`);
    const exports = await mod.default({ module_or_path: readFileSync(wasmPath) });
    return { mod, exports, memory: exports.memory, pkgDir };
  })();
  return cachedSessionPromise;
}

test('WasmTileView zero-copy linear-memory views match owned PNG, RGBA, strip, and aligned F32 exports byte-for-byte', async () => {
  const { mod, memory } = await getWasmSession();

  const rgbCog = buildSyntheticMercatorCog({
    width: 512,
    height: 512,
    sampleType: 'u8',
    bands: 3,
    compression: 8,
    predictor: 2,
    seed: 3,
  });
  const demCog = buildSyntheticMercatorCog({
    width: 512,
    height: 512,
    sampleType: 'f32',
    bands: 1,
    compression: 8,
    predictor: 3,
    seed: 5,
  });
  mod.register_local_cog('local://test_view_rgb.tif', rgbCog);
  mod.register_local_cog('local://test_view_dem.tif', demCog);

  const hRgb = mod.compile_render_options(JSON.stringify({ reproject: 'bilinear' }));
  const hDem = mod.compile_render_options(JSON.stringify({ reproject: 'bilinear' }));

  // 1. PNG view vs owned PNG
  const ownedPng = await mod.render_tile_with_handle('local://test_view_rgb.tif', 1, 0, 0, hRgb);
  const pngView = await mod.render_tile_view_with_handle('local://test_view_rgb.tif', 1, 0, 0, hRgb);
  assert.equal(pngView.is_empty(), false);
  assert.equal(pngView.len(), ownedPng.byteLength);
  assert.ok(pngView.ptr() > 0);
  const pngLive = pngView.as_view();
  assert.equal(pngLive.buffer, memory.buffer, 'as_view() must share WebAssembly.Memory.buffer');
  assert.equal(pngLive.byteOffset, pngView.ptr());
  assert.equal(pngView.format(), 'png');
  assert.equal(pngView.width(), 256);
  assert.equal(pngView.height(), 256);
  assert.equal(pngView.bands(), 4);
  assert.throws(
    () => pngView.as_f32_view(),
    (err) => err.code === 'BAD_REQUEST',
    'as_f32_view() must reject PNG views with BAD_REQUEST',
  );
  assert.deepEqual(Buffer.from(pngLive), Buffer.from(ownedPng));
  const pngOwnedMove = pngView.into_owned();
  assert.notEqual(pngOwnedMove.buffer, memory.buffer);
  assert.deepEqual(Buffer.from(pngOwnedMove), Buffer.from(ownedPng));
  assert.throws(() => pngView.len(), /null pointer passed to rust/);

  // 2. RGBA8 view + clamped view + strip view vs owned RGBA8
  const ownedRgba = await mod.render_tile_rgba_with_handle(
    'local://test_view_rgb.tif',
    1,
    1,
    0,
    hRgb,
  );
  const rgbaView = await mod.render_tile_rgba_view_with_handle_cancelable(
    101,
    'local://test_view_rgb.tif',
    1,
    1,
    0,
    hRgb,
  );
  assert.equal(rgbaView.len(), 256 * 256 * 4);
  assert.equal(rgbaView.format(), 'rgba');
  assert.equal(rgbaView.width(), 256);
  assert.equal(rgbaView.height(), 256);
  assert.equal(rgbaView.bands(), 4);
  assert.throws(
    () => rgbaView.as_f32_view(),
    (err) => err.code === 'BAD_REQUEST',
    'as_f32_view() must reject 262,144-byte RGBA views with BAD_REQUEST instead of aliasing floats',
  );
  const clamped = rgbaView.as_clamped_view();
  assert.ok(clamped instanceof Uint8ClampedArray);
  assert.equal(clamped.buffer, memory.buffer);
  assert.deepEqual(Buffer.from(rgbaView.as_view()), Buffer.from(ownedRgba));
  rgbaView.free();

  const ownedStrip = await mod.render_tile_strip_rgba_with_handle_cancelable(
    102,
    'local://test_view_rgb.tif',
    1,
    0,
    1,
    0,
    hRgb,
  );
  const stripView = await mod.render_tile_strip_rgba_view_with_handle_cancelable(
    103,
    'local://test_view_rgb.tif',
    1,
    0,
    1,
    0,
    hRgb,
  );
  assert.equal(stripView.len(), 2 * 256 * 256 * 4);
  assert.equal(stripView.format(), 'rgba');
  assert.equal(stripView.width(), 512);
  assert.equal(stripView.height(), 256);
  assert.equal(stripView.bands(), 4);
  assert.equal(stripView.as_view().buffer, memory.buffer);
  assert.deepEqual(Buffer.from(stripView.as_view()), Buffer.from(ownedStrip));
  stripView.free();

  // 3. F32 view: 4-byte alignment + metadata + Float32Array element parity + into_owned_f32()
  const ownedF32Bytes = await mod.render_tile_f32_with_handle_cancelable(
    104,
    'local://test_view_dem.tif',
    1,
    0,
    1,
    hDem,
  );
  const f32View = await mod.render_tile_f32_view_with_handle_cancelable(
    105,
    'local://test_view_dem.tif',
    1,
    0,
    1,
    hDem,
  );
  assert.equal(f32View.ptr() % 4, 0, 'f32 view pointer must be 4-byte aligned');
  assert.equal(f32View.len(), 256 * 256 * 4);
  assert.equal(f32View.format(), 'f32');
  assert.equal(f32View.width(), 256);
  assert.equal(f32View.height(), 256);
  assert.equal(f32View.bands(), 1);
  const f32Typed = f32View.as_f32_view();
  assert.ok(f32Typed instanceof Float32Array);
  assert.equal(f32Typed.buffer, memory.buffer);
  assert.equal(f32Typed.length, 256 * 256);
  assert.ok(Number.isFinite(f32Typed[0]) && f32Typed[0] > 100.0);
  assert.deepEqual(Buffer.from(f32View.as_view()), Buffer.from(ownedF32Bytes));
  const f32OwnedMove = f32View.into_owned_f32();
  assert.ok(f32OwnedMove instanceof Float32Array);
  assert.notEqual(f32OwnedMove.buffer, memory.buffer);
  assert.equal(f32OwnedMove.length, 256 * 256);
  assert.equal(f32OwnedMove[0], new Float32Array(ownedF32Bytes.buffer, ownedF32Bytes.byteOffset, 1)[0]);
  assert.throws(() => f32View.len(), /null pointer passed to rust/);

  // 3-band F32 view reports bands() === 3
  const hRgb3Band = mod.compile_render_options(JSON.stringify({ bidx: [1, 2, 3] }));
  const f32Multi = await mod.render_tile_f32_view_with_handle('local://test_view_rgb.tif', 1, 0, 0, hRgb3Band);
  assert.equal(f32Multi.format(), 'f32');
  assert.equal(f32Multi.bands(), 3);
  assert.equal(f32Multi.len(), 3 * 256 * 256 * 4);
  f32Multi.free();
  mod.drop_render_options(hRgb3Band);

  mod.drop_render_options(hRgb);
  mod.drop_render_options(hDem);
});

test('memory.grow() detaches stale views while pinned WasmTileView and WasmTileBatch recover live views and preserve copy_to_owned()', async () => {
  const { mod, memory } = await getWasmSession();

  const demCog = buildSyntheticMercatorCog({
    width: 512,
    height: 512,
    sampleType: 'f32',
    bands: 1,
    compression: 8,
    predictor: 3,
    seed: 19,
  });
  mod.register_local_cog('local://test_grow_dem.tif', demCog);
  const h = mod.compile_render_options(
    JSON.stringify({ algorithm: 'hillshade', reproject: 'bilinear' }),
  );

  const tileView = await mod.render_tile_rgba_view_with_handle(
    'local://test_grow_dem.tif',
    1,
    0,
    0,
    h,
  );
  const batchCoords = packTileCoords([
    [1, 0, 0],
    [1, 1, 0],
    [1, 0, 1],
    [1, 1, 1],
  ]);
  const batch = await mod.render_tiles_batch_with_handle(
    'local://test_grow_dem.tif',
    batchCoords,
    h,
    'rgba',
  );

  const ptrBefore = tileView.ptr();
  const batchPtrBefore = batch.payload_ptr();
  const staleTileView = tileView.as_view();
  const staleBatchPayload = batch.payload_view();
  const staleBatchSlot2 = batch.tile_view(2);

  // Owned copies taken before growth must survive both memory.grow() and .free()
  const ownedTileBefore = tileView.copy_to_owned();
  const ownedSlot2Before = batch.copy_tile(2);
  assert.notEqual(ownedTileBefore.buffer, memory.buffer);
  assert.notEqual(ownedSlot2Before.buffer, memory.buffer);

  // Force an explicit WASM linear-memory growth (+16 pages = +1 MiB)
  const oldBuf = memory.buffer;
  memory.grow(16);
  assert.notEqual(memory.buffer, oldBuf);

  // Old zero-copy views are detached by the JS engine (byteLength === 0)
  assert.equal(staleTileView.byteLength, 0);
  assert.equal(staleBatchPayload.byteLength, 0);
  assert.equal(staleBatchSlot2.byteLength, 0);
  if ('detached' in oldBuf) {
    assert.equal(oldBuf.detached, true);
  }

  // Owned JS copies remain 100% intact
  assert.equal(ownedTileBefore.byteLength, 256 * 256 * 4);
  assert.equal(ownedSlot2Before.byteLength, 256 * 256 * 4);

  // Pinned Rust allocations did NOT move in linear memory; re-calling as_view() / tile_view()
  // binds to the new grown WebAssembly.Memory.buffer with identical pixel bytes!
  assert.equal(tileView.ptr(), ptrBefore);
  assert.equal(batch.payload_ptr(), batchPtrBefore);

  const freshTileView = tileView.as_view();
  const freshSlot2 = batch.tile_view(2);
  assert.equal(freshTileView.buffer, memory.buffer);
  assert.equal(freshSlot2.buffer, memory.buffer);
  assert.deepEqual(Buffer.from(freshTileView), Buffer.from(ownedTileBefore));
  assert.deepEqual(Buffer.from(freshSlot2), Buffer.from(ownedSlot2Before));

  tileView.free();
  batch.free();

  // Owned copies STILL survive after .free()
  assert.equal(ownedTileBefore.byteLength, 256 * 256 * 4);
  assert.equal(ownedSlot2Before.byteLength, 256 * 256 * 4);
  mod.drop_render_options(h);
});

test('.free() and [Symbol.dispose]() prevent post-free UAF and double-free on WasmTileView and WasmTileBatch without poisoning WASM', async () => {
  const { mod } = await getWasmSession();

  const cog = buildSyntheticMercatorCog({
    width: 512,
    height: 512,
    sampleType: 'u8',
    bands: 3,
    seed: 23,
  });
  mod.register_local_cog('local://test_free_rgb.tif', cog);
  const h = mod.compile_render_options('{}');

  const view = await mod.render_tile_rgba_view_with_handle('local://test_free_rgb.tif', 0, 0, 0, h);
  if (Symbol.dispose) {
    assert.equal(typeof view[Symbol.dispose], 'function');
  }
  view.free();

  assert.throws(() => view.free(), /null pointer passed to rust/);
  assert.throws(() => view.ptr(), /null pointer passed to rust/);
  assert.throws(() => view.len(), /null pointer passed to rust/);
  assert.throws(() => view.as_view(), /null pointer passed to rust/);
  assert.throws(() => view.copy_to_owned(), /null pointer passed to rust/);

  const batch = await mod.render_tiles_batch_with_handle(
    'local://test_free_rgb.tif',
    packTileCoords([[0, 0, 0]]),
    h,
    'rgba',
  );
  if (Symbol.dispose) {
    batch[Symbol.dispose]();
  } else {
    batch.free();
  }
  assert.throws(() => batch.free(), /null pointer passed to rust/);
  assert.throws(() => batch.tile_view(0), /null pointer passed to rust/);
  assert.throws(() => batch.payload_view(), /null pointer passed to rust/);
  assert.throws(() => batch.copy_tile(0), /null pointer passed to rust/);

  // Verify the WASM instance remains completely healthy after caught post-free throws
  const verify = await mod.render_tile_rgba_with_handle('local://test_free_rgb.tif', 0, 0, 0, h);
  assert.equal(verify.byteLength, 256 * 256 * 4);
  mod.drop_render_options(h);
});

test('WasmTileBatch resists metadata tampering, caller Uint32Array mutation, oversized DoS arrays, and partial slot errors', async () => {
  const { mod, memory } = await getWasmSession();

  const dem = buildSyntheticMercatorCog({
    width: 512,
    height: 512,
    sampleType: 'f32',
    bands: 1,
    compression: 8,
    predictor: 3,
    seed: 29,
  });
  mod.register_local_cog('local://test_adv_batch.tif', dem);
  const h = mod.compile_render_options(JSON.stringify({ reproject: 'bilinear' }));

  // 1. Oversized coordinate array (> MAX_BATCH_TILES = 256) is rejected in O(1) before WASM malloc
  const memBeforeOversized = memory.buffer.byteLength;
  const hugeCoords = new Uint32Array(20_000 * 3);
  await assert.rejects(
    () => mod.render_tiles_batch_with_handle('local://test_adv_batch.tif', hugeCoords, h, 'rgba'),
    (err) => err.code === 'BAD_REQUEST',
  );
  assert.equal(
    memory.buffer.byteLength,
    memBeforeOversized,
    'oversized coords must not trigger WASM linear-memory growth',
  );

  // 2. Malformed length (% 3 !== 0) and unknown format reject with BAD_REQUEST
  await assert.rejects(
    () =>
      mod.render_tiles_batch_with_handle(
        'local://test_adv_batch.tif',
        new Uint32Array([0, 0]),
        h,
        'rgba',
      ),
    (err) => err.code === 'BAD_REQUEST',
  );
  await assert.rejects(
    () =>
      mod.render_tiles_batch_with_handle(
        'local://test_adv_batch.tif',
        new Uint32Array([0, 0, 0]),
        h,
        'avif',
      ),
    (err) => err.code === 'BAD_REQUEST',
  );

  // 3. Mutating caller's Uint32Array immediately after scheduling cancelable batch does NOT alter request
  const mutableCoords = new Uint32Array([
    1, 0, 0, // slot 0: valid
    299, 0, 0, // slot 1: z > 255 -> BAD_REQUEST (status = 1)
    1, 99, 0, // slot 2: x >= 2^1 -> BAD_REQUEST (status = 1)
    1, 1, 1, // slot 3: valid
  ]);
  const pendingPromise = mod.render_tiles_batch_with_handle_cancelable(
    401,
    'local://test_adv_batch.tif',
    mutableCoords,
    h,
    'f32',
  );
  // Corrupt caller-side array before awaiting
  mutableCoords.fill(9999);

  const batch = await pendingPromise;
  assert.equal(batch.tile_count(), 4);
  assert.equal(batch.ok_count(), 2);
  assert.equal(batch.error_count(), 2);
  assert.equal(batch.format(), 'f32');

  // 4. Mutating returned offsets() / lengths() / statuses() snapshots cannot corrupt Rust bounds
  const offs = batch.offsets();
  const lens = batch.lengths();
  const stats = batch.statuses();
  assert.deepEqual(Array.from(stats), [0, 1, 1, 0]);
  offs[0] = 0x7fff_fff0;
  lens[0] = 0x7fff_fff0;
  stats[0] = 99;

  assert.equal(batch.tile_status(0), 0);
  assert.equal(batch.tile_len(0), 256 * 256 * 4);
  assert.equal(batch.tile_error_code(0), undefined);
  const f32Slot0 = batch.tile_f32_view(0);
  assert.equal(f32Slot0.length, 256 * 256);
  assert.ok(Number.isFinite(f32Slot0[1024]));

  // Failed slots reject on tile_view / tile_f32_view / copy_tile with structured BAD_REQUEST
  assert.equal(batch.tile_status(1), 1);
  assert.equal(batch.tile_error_code(1), 'BAD_REQUEST');
  assert.match(batch.tile_error_message(1), /z=299/);
  assert.throws(
    () => batch.tile_view(1),
    (err) => err.code === 'BAD_REQUEST',
  );
  assert.throws(
    () => batch.copy_tile(2),
    (err) => err.code === 'BAD_REQUEST',
  );
  assert.throws(
    () => batch.tile_view(99),
    (err) => err.code === 'BAD_REQUEST',
  );

  batch.free();
  mod.drop_render_options(h);
});

test('cancel_render aborts in-flight zero-copy view & batch renders while surviving sibling shares HTTP range fetch, plus Zarr batch parity', async () => {
  const { mod } = await getWasmSession();

  const demBytes = buildSyntheticMercatorCog({
    width: 1024,
    height: 1024,
    sampleType: 'f32',
    bands: 1,
    compression: 8,
    predictor: 3,
    seed: 41,
  });
  const zarrFiles = buildShardedZarrV3Fixture('/zarr');
  const files = new Map(zarrFiles);
  files.set('/cog/scene.tif', Buffer.from(demBytes));

  const origin = await createCountingOrigin({ files, rttMs: 20, exposeContentRange: true });
  try {
    const cogUrl = `${origin.baseUrl}/cog/scene.tif`;
    await mod.open_cog(cogUrl);
    const h = mod.compile_render_options(
      JSON.stringify({ algorithm: 'hillshade', reproject: 'bilinear' }),
    );

    const grid16 = packTileCoords(buildViewportCoords(16));

    // Launch cancelable batch (id=700) + surviving sibling single-tile view (id=701) concurrently
    const canceledBatch = mod.render_tiles_batch_with_handle_cancelable(
      700,
      cogUrl,
      grid16,
      h,
      'rgba',
    );
    const survivingTile = mod.render_tile_rgba_view_with_handle_cancelable(
      701,
      cogUrl,
      2,
      0,
      0,
      h,
    );

    // Cancel id=700 and immediately reuse id=700 on the same tick (#1664 invariant)
    assert.equal(mod.cancel_render(700), true);
    assert.equal(mod.cancel_render(700), false);
    const reusedBatchPromise = mod.render_tiles_batch_with_handle_cancelable(
      700,
      cogUrl,
      packTileCoords([[2, 1, 1], [2, 2, 2]]),
      h,
      'rgba',
    );

    await assert.rejects(
      () => canceledBatch,
      (err) => err.name === 'AbortError' && err.code === 'ABORTED',
    );

    const [survivingView, reusedBatch] = await Promise.all([survivingTile, reusedBatchPromise]);
    assert.equal(survivingView.len(), 256 * 256 * 4);
    assert.equal(reusedBatch.ok_count(), 2);
    survivingView.free();
    reusedBatch.free();
    mod.drop_render_options(h);

    // Zarr v3 sharded fixture (bounds [-126..-118, 44..52]):
    // test 4 in-bounds z=7 tiles + 1 out-of-bounds z=1 tile (NOT_FOUND status = 2)
    const zarrUrl = `${origin.baseUrl}/zarr`;
    await mod.open_zarr(zarrUrl, 'elev', '[]');
    const zh = mod.compile_zarr_options(
      JSON.stringify({
        variable: 'elev',
        rescale: [0, 3000],
        colormap_name: 'viridis',
        reproject: 'bilinear',
      }),
    );

    const zInBounds = [
      [7, 20, 44],
      [7, 21, 44],
      [7, 20, 45],
      [7, 21, 45],
    ];
    const zMixedCoords = [...zInBounds, [1, 1, 1]];
    const zBatch = await mod.render_zarr_tiles_batch_with_handle_cancelable(
      702,
      zarrUrl,
      packTileCoords(zMixedCoords),
      zh,
      'rgba',
    );
    assert.equal(zBatch.tile_count(), 5);
    assert.equal(zBatch.ok_count(), 4);
    assert.equal(zBatch.error_count(), 1);
    assert.equal(zBatch.tile_status(4), 2);
    assert.equal(zBatch.tile_error_code(4), 'NOT_FOUND');

    for (let i = 0; i < zInBounds.length; i++) {
      const [z, x, y] = zInBounds[i];
      const ownedZ = await mod.render_zarr_tile_rgba_with_handle(zarrUrl, z, x, y, zh);
      const viewZ = await mod.render_zarr_tile_rgba_view_with_handle(zarrUrl, z, x, y, zh);
      assert.deepEqual(Buffer.from(viewZ.as_view()), Buffer.from(ownedZ));
      assert.deepEqual(Buffer.from(zBatch.tile_view(i)), Buffer.from(ownedZ));
      viewZ.free();
    }

    zBatch.free();
    mod.drop_zarr_options(zh);
  } finally {
    await origin.close();
  }
});

test('JS mutation of zero-copy views on all-nodata / empty tiles never corrupts shared kernel empty-tile singletons', async () => {
  const { mod } = await getWasmSession();

  // Build an all-nodata 512×512 Float32 COG so renders hit cogzilla-kernel's shared empty_tile_bytes()
  const nodataCog = buildSyntheticMercatorCog({
    width: 512,
    height: 512,
    sampleType: 'f32',
    bands: 1,
    compression: 8,
    predictor: 3,
    constantValue: -9999.0,
  });
  mod.register_local_cog('local://test_nodata_singleton.tif', nodataCog);
  const h = mod.compile_render_options(JSON.stringify({ nodata: -9999.0 }));

  // 1. RGBA empty tile isolation across WasmTileView and WasmTileBatch
  const rgbaView = await mod.render_tile_rgba_view_with_handle(
    'local://test_nodata_singleton.tif',
    0,
    0,
    0,
    h,
  );
  const liveRgba = rgbaView.as_view();
  assert.equal(liveRgba[0], 0);
  assert.equal(liveRgba[liveRgba.byteLength - 1], 0);
  liveRgba.fill(0xfe);
  rgbaView.free();

  const rgbaBatch = await mod.render_tiles_batch_with_handle(
    'local://test_nodata_singleton.tif',
    packTileCoords([[0, 0, 0], [1, 0, 0]]),
    h,
    'rgba',
  );
  const slot0 = rgbaBatch.tile_view(0);
  assert.equal(slot0[0], 0, 'prior JS view mutation must not pollute subsequent empty RGBA tiles');
  assert.equal(slot0[slot0.byteLength - 1], 0);
  slot0.fill(0xab);
  rgbaBatch.free();

  const cleanOwnedRgba = await mod.render_tile_rgba_with_handle(
    'local://test_nodata_singleton.tif',
    0,
    0,
    0,
    h,
  );
  assert.ok(cleanOwnedRgba.every((b) => b === 0), 'owned empty RGBA tile must remain all zeros');

  // 2. PNG and F32 empty tile isolation
  const cleanPngBaseline = Buffer.from(
    await mod.render_tile_with_handle('local://test_nodata_singleton.tif', 0, 0, 0, h),
  );
  const pngView = await mod.render_tile_view_with_handle(
    'local://test_nodata_singleton.tif',
    0,
    0,
    0,
    h,
  );
  pngView.as_view().fill(0x00); // overwrite PNG magic bytes in isolated view buffer
  pngView.free();
  const cleanPngAfter = Buffer.from(
    await mod.render_tile_with_handle('local://test_nodata_singleton.tif', 0, 0, 0, h),
  );
  assert.deepEqual(cleanPngAfter, cleanPngBaseline, 'PNG empty singleton must remain uncorrupted');

  const f32View = await mod.render_tile_f32_view_with_handle(
    'local://test_nodata_singleton.tif',
    0,
    0,
    0,
    h,
  );
  assert.ok(Number.isNaN(f32View.as_f32_view()[0]));
  f32View.as_f32_view().fill(12345.0);
  f32View.free();
  const f32After = await mod.render_tile_f32_view_with_handle(
    'local://test_nodata_singleton.tif',
    0,
    0,
    0,
    h,
  );
  assert.ok(Number.isNaN(f32After.as_f32_view()[0]), 'F32 NaN empty singleton must remain uncorrupted');
  f32After.free();

  mod.drop_render_options(h);
});

test('scoped with_view / consume_and_free, zero-gather-copy tile_ptr, and post-call Uint32Array mutation immunity across all 4 batch entrypoints', async () => {
  const { mod, memory } = await getWasmSession();

  const cog = buildSyntheticMercatorCog({
    width: 512,
    height: 512,
    sampleType: 'f32',
    bands: 1,
    compression: 8,
    predictor: 3,
    seed: 53,
  });
  mod.register_local_cog('local://test_scoped_helpers.tif', cog);
  const h = mod.compile_render_options(JSON.stringify({ reproject: 'bilinear' }));

  // 1. WasmTileView.with_view keeps handle alive; consume_and_free frees even if callback throws
  const v1 = await mod.render_tile_rgba_view_with_handle('local://test_scoped_helpers.tif', 1, 0, 0, h);
  const sum1 = v1.with_view((u8) => {
    assert.equal(u8.buffer, memory.buffer);
    return u8[0] + u8.byteLength;
  });
  assert.ok(sum1 >= 256 * 256 * 4);
  assert.equal(v1.len(), 256 * 256 * 4, 'with_view must not free handle');

  const consumedVal = v1.consume_and_free((u8) => u8.byteLength);
  assert.equal(consumedVal, 256 * 256 * 4);
  assert.throws(() => v1.len(), /null pointer passed to rust/);

  const vThrow = await mod.render_tile_rgba_view_with_handle(
    'local://test_scoped_helpers.tif',
    1,
    0,
    0,
    h,
  );
  assert.throws(
    () =>
      vThrow.consume_and_free(() => {
        throw new Error('consumer failure');
      }),
    /consumer failure/,
  );
  assert.throws(
    () => vThrow.len(),
    /null pointer passed to rust/,
    'consume_and_free must release WASM backing allocation even when callback throws',
  );

  // 2. WasmTileBatch per-slot tile_ptr / with_tile_view (zero gather copy) + lazy with_payload_view / copy_payload
  const cNonCancel = new Uint32Array([1, 0, 0, 1, 1, 0]);
  const pNonCancel = mod.render_tiles_batch_with_handle(
    'local://test_scoped_helpers.tif',
    cNonCancel,
    h,
    'rgba',
  );
  cNonCancel.fill(777); // mutate immediately before awaiting!
  const b = await pNonCancel;
  assert.equal(b.ok_count(), 2);
  assert.ok(b.tile_ptr(0) > 0 && b.tile_ptr(0) % 4 === 0);
  assert.ok(b.tile_ptr(1) > 0 && b.tile_ptr(1) % 4 === 0);

  const slotLen = b.with_tile_view(1, (u8) => u8.byteLength);
  assert.equal(slotLen, 256 * 256 * 4);
  const payloadLen = b.with_payload_view((u8) => u8.byteLength);
  assert.equal(payloadLen, 2 * 256 * 256 * 4);
  const ownedPayload = b.copy_payload();
  assert.notEqual(ownedPayload.buffer, memory.buffer);
  b.free();
  assert.equal(ownedPayload.byteLength, 2 * 256 * 256 * 4);

  // 3. Zarr non-cancelable & cancelable post-call Uint32Array mutation immunity
  const zarrFiles = buildShardedZarrV3Fixture('/zarr');
  const origin = await createCountingOrigin({ files: zarrFiles, rttMs: 2, exposeContentRange: true });
  try {
    const zarrUrl = `${origin.baseUrl}/zarr`;
    const zh = mod.compile_zarr_options(
      JSON.stringify({ variable: 'elev', rescale: [0, 3000], colormap_name: 'viridis' }),
    );
    const zc1 = new Uint32Array([7, 20, 44, 7, 21, 44]);
    const zp1 = mod.render_zarr_tiles_batch_with_handle(zarrUrl, zc1, zh, 'rgba');
    zc1.fill(999);
    const zb1 = await zp1;
    assert.equal(zb1.ok_count(), 2);
    zb1.free();

    const zc2 = new Uint32Array([7, 20, 45, 7, 21, 45]);
    const zp2 = mod.render_zarr_tiles_batch_with_handle_cancelable(910, zarrUrl, zc2, zh, 'rgba');
    zc2.fill(888);
    const zb2 = await zp2;
    assert.equal(zb2.ok_count(), 2);
    zb2.free();
    mod.drop_zarr_options(zh);
  } finally {
    await origin.close();
  }

  mod.drop_render_options(h);
});

test('gated mid-flight HTTP range cancellation and timer-driven warm CPU cooperative batch cancellation', async () => {
  const { mod } = await getWasmSession();

  const demBytes = Buffer.from(
    buildSyntheticMercatorCog({
      width: 2048,
      height: 2048,
      tileSize: 256,
      sampleType: 'f32',
      bands: 1,
      compression: 8,
      predictor: 3,
      seed: 61,
    }),
  );

  // 1. Gated HTTP range server: holds tile-data Range GET open until observed in-flight on the socket
  let gateActive = false;
  let notifyInFlight = null;
  let releaseGate = null;
  const inFlightObserved = new Promise((r) => {
    notifyInFlight = r;
  });
  const gateReleased = new Promise((r) => {
    releaseGate = r;
  });

  const server = createServer(async (req, res) => {
    // Gate specifically on the tile-data Range request after open_cog metadata probes finish
    if (gateActive && req.headers.range && notifyInFlight) {
      const notify = notifyInFlight;
      notifyInFlight = null;
      notify();
      await gateReleased;
    }
    const headers = {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Expose-Headers': 'Content-Range, Content-Length, Accept-Ranges, ETag',
      'Accept-Ranges': 'bytes',
      'Cache-Control': 'no-store',
      ETag: '"gated-1323"',
    };
    const m = /^bytes=(\d+)-(\d*)$/i.exec((req.headers.range || '').trim());
    if (m) {
      const start = Number(m[1]);
      const end = m[2] ? Math.min(Number(m[2]), demBytes.length - 1) : demBytes.length - 1;
      const slice = demBytes.subarray(start, end + 1);
      res.writeHead(206, {
        ...headers,
        'Content-Range': `bytes ${start}-${end}/${demBytes.length}`,
        'Content-Length': String(slice.length),
      });
      res.end(slice);
      return;
    }
    res.writeHead(200, { ...headers, 'Content-Length': String(demBytes.length) });
    res.end(demBytes);
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const gatedUrl = `http://127.0.0.1:${server.address().port}/gated_dem.tif`;

  try {
    await mod.open_cog(gatedUrl);
    const h = mod.compile_render_options(
      JSON.stringify({ algorithm: 'hillshade', reproject: 'cubic' }),
    );
    gateActive = true;

    const pAbort = mod.render_tiles_batch_with_handle_cancelable(
      950,
      gatedUrl,
      packTileCoords(buildViewportCoords(16)),
      h,
      'rgba',
    );
    const pSibling = mod.render_tile_rgba_view_with_handle_cancelable(951, gatedUrl, 3, 0, 0, h);

    // Wait until the tile-data Range GET is genuinely in-flight on the HTTP server (bounded deadline)
    let inFlightTimer = null;
    try {
      await Promise.race([
        inFlightObserved,
        new Promise((_, reject) => {
          inFlightTimer = setTimeout(
            () => reject(new Error('timed out waiting for gated tile-data Range GET')),
            5_000,
          );
        }),
      ]);
    } finally {
      if (inFlightTimer) clearTimeout(inFlightTimer);
    }
    assert.equal(mod.cancel_render(950), true);
    const pReused = mod.render_tiles_batch_with_handle_cancelable(
      950,
      gatedUrl,
      packTileCoords([[3, 1, 1]]),
      h,
      'rgba',
    );
    gateActive = false;
    releaseGate();

    await assert.rejects(
      () => pAbort,
      (err) => err.name === 'AbortError' && err.code === 'ABORTED',
    );
    const [sibView, reusedBatch] = await Promise.all([pSibling, pReused]);
    assert.equal(sibView.len(), 256 * 256 * 4);
    assert.equal(reusedBatch.ok_count(), 1);
    sibView.free();
    reusedBatch.free();

    // 2. Timer-driven mid-flight warm CPU batch cancellation via 24ms cooperative macrotask yield
    mod.register_local_cog('local://test_cpu_yield_dem.tif', demBytes);
    const coords256 = [];
    for (let i = 0; i < 256; i++) {
      coords256.push([3, i & 7, (i >> 3) & 7]);
    }
    const packed256 = packTileCoords(coords256);
    // Warm block cache first so the 256-tile cubic hillshade batch is 100% synchronous CPU
    const warmOnce = await mod.render_tiles_batch_with_handle(
      'local://test_cpu_yield_dem.tif',
      packTileCoords(buildViewportCoords(64)),
      h,
      'rgba',
    );
    warmOnce.free();

    let timerFiredMidBatch = false;
    const cpuBatchPromise = mod.render_tiles_batch_with_handle_cancelable(
      960,
      'local://test_cpu_yield_dem.tif',
      packed256,
      h,
      'rgba',
    );
    const timer = setTimeout(() => {
      timerFiredMidBatch = mod.cancel_render(960);
    }, 5);

    try {
      await assert.rejects(
        () => cpuBatchPromise,
        (err) => err.name === 'AbortError' && err.code === 'ABORTED',
      );
      assert.equal(
        timerFiredMidBatch,
        true,
        'setTimeout(..., 5) must fire during 24ms macrotask yield and abort active CPU batch',
      );
    } finally {
      clearTimeout(timer);
    }

    mod.drop_render_options(h);
  } finally {
    releaseGate();
    await new Promise((r) => server.close(r));
  }
});

test('WasmTileBatch Slots -> Packed transition pins prior tile_view(i) allocations against dlmalloc reuse (no silent UAF)', async () => {
  const { mod, memory } = await getWasmSession();

  const cogA = buildSyntheticMercatorCog({
    width: 1024,
    height: 1024,
    sampleType: 'u8',
    bands: 3,
    compression: 8,
    predictor: 2,
    seed: 71,
  });
  const cogB = buildSyntheticMercatorCog({
    width: 1024,
    height: 1024,
    sampleType: 'u8',
    bands: 3,
    compression: 8,
    predictor: 2,
    seed: 137,
  });
  mod.register_local_cog('local://uaf_probe_a.tif', cogA);
  mod.register_local_cog('local://uaf_probe_b.tif', cogB);
  const h = mod.compile_render_options(JSON.stringify({ reproject: 'bilinear' }));

  // 1. Prime dlmalloc free-lists with 32 MiB of transient buffers so subsequent allocations reuse
  //    in-place without triggering WebAssembly.Memory.prototype.grow().
  const primeBatch = await mod.render_tiles_batch_with_handle(
    'local://uaf_probe_b.tif',
    packTileCoords(buildViewportCoords(16)),
    h,
    'rgba',
  );
  primeBatch.payload_view();
  primeBatch.free();

  // 2. Render multi-slot batch (starts in BatchStorage::Slots) and capture live per-slot views FIRST
  const batch = await mod.render_tiles_batch_with_handle(
    'local://uaf_probe_a.tif',
    packTileCoords([
      [2, 0, 0],
      [2, 1, 0],
      [2, 0, 1],
      [2, 1, 1],
    ]),
    h,
    'rgba',
  );
  const memBufBefore = memory.buffer;
  const v0 = batch.tile_view(0);
  const v2 = batch.tile_view(2);
  const expected0 = Buffer.from(v0);
  const expected2 = Buffer.from(v2);

  // 3. Trigger Slots -> Packed arena transition while v0 and v2 are still held by JS!
  const packedArena = batch.payload_view();
  assert.equal(packedArena.byteLength, 4 * 256 * 256 * 4);

  // 4. Churn 12 unrelated tiles across cogB while `batch` remains alive (no memory.grow)
  for (let i = 0; i < 12; i++) {
    const churnView = await mod.render_tile_rgba_view_with_handle(
      'local://uaf_probe_b.tif',
      2,
      i & 3,
      (i >> 2) & 3,
      h,
    );
    // Actively write distinct pattern into churned buffer before freeing to expose any alias reuse
    churnView.as_view().fill(0xa5);
    churnView.free();
  }

  assert.equal(
    memory.buffer,
    memBufBefore,
    'probe must exercise in-place dlmalloc reuse without buffer detachment',
  );
  assert.equal(v0.byteLength, 256 * 256 * 4);
  assert.equal(v2.byteLength, 256 * 256 * 4);
  assert.deepEqual(
    Buffer.from(v0),
    expected0,
    'previously issued tile_view(0) must remain 100% intact across Slots -> Packed transition + allocator churn',
  );
  assert.deepEqual(
    Buffer.from(v2),
    expected2,
    'previously issued tile_view(2) must remain 100% intact across Slots -> Packed transition + allocator churn',
  );
  assert.deepEqual(Buffer.from(packedArena.subarray(0, 256 * 256 * 4)), expected0);

  // Re-entrant borrow check: calling .free() or .into_owned_payload() inside with_tile_view
  // must be rejected cleanly by wasm-bindgen without UAF or poisoning, while re-entrant
  // payload_view() inside with_tile_view succeeds safely without BorrowMutError or UAF!
  const batchRe = await mod.render_tiles_batch_with_handle(
    'local://uaf_probe_a.tif',
    packTileCoords([[2, 0, 0], [2, 1, 0]]),
    h,
    'rgba',
  );
  const firstByte = batchRe.with_tile_view(0, (liveSlot) => {
    const b0 = liveSlot[0];
    const arenaInCb = batchRe.payload_view();
    assert.equal(arenaInCb[0], b0);
    assert.equal(liveSlot[0], b0);
    return b0;
  });
  assert.equal(firstByte, expected0[0]);
  assert.throws(
    () => batchRe.with_tile_view(0, () => batchRe.free()),
    /attempted to take ownership of Rust value while it was borrowed/,
  );
  assert.throws(() => batchRe.free(), /null pointer passed to rust/);

  // Also verify 1-call move+copy into_owned_payload()
  const ownedArena = batch.into_owned_payload();
  assert.notEqual(ownedArena.buffer, memory.buffer);
  assert.equal(ownedArena.byteLength, 4 * 256 * 256 * 4);
  assert.throws(() => batch.tile_count(), /null pointer passed to rust/);

  mod.drop_render_options(h);
});

test('consume_and_free rejects escaped WASM-backed views and Promises/thenables, WASM-backed coords survive growth, and cogzilla.js snapshots cross-realm Uint32Arrays', async () => {
  const { mod, memory, pkgDir } = await getWasmSession();

  const cog = buildSyntheticMercatorCog({
    width: 512,
    height: 512,
    sampleType: 'u8',
    bands: 3,
    compression: 8,
    predictor: 2,
    seed: 199,
  });
  mod.register_local_cog('local://test_escape_and_realm.tif', cog);
  const h = mod.compile_render_options(JSON.stringify({ reproject: 'bilinear' }));

  // 1. consume_and_free rejects returning live Uint8Array, Subarray, DataView, ArrayBuffer, Promise, and thenable
  const badCallbacks = [
    (u8) => u8,
    (u8) => u8.subarray(0, 16),
    (u8) => new DataView(u8.buffer, u8.byteOffset, 16),
    (u8) => u8.buffer,
    async (u8) => u8[0],
    () => ({ then(resolve) { resolve(1); } }),
  ];
  for (const badCb of badCallbacks) {
    const v = await mod.render_tile_rgba_view_with_handle(
      'local://test_escape_and_realm.tif',
      1,
      0,
      0,
      h,
    );
    assert.throws(
      () => v.consume_and_free(badCb),
      (err) => err.code === 'BAD_REQUEST',
    );
    // Underlying WASM allocation must STILL be freed even when escaped return value is rejected!
    assert.throws(() => v.len(), /null pointer passed to rust/);
  }

  // Returning an owned JS copy (`u8.slice(...)`) from consume_and_free is safe and permitted
  const vOk = await mod.render_tile_rgba_view_with_handle(
    'local://test_escape_and_realm.tif',
    1,
    0,
    0,
    h,
  );
  const ownedPrefix = vOk.consume_and_free((u8) => u8.slice(0, 8));
  assert.equal(ownedPrefix.byteLength, 8);
  assert.notEqual(ownedPrefix.buffer, memory.buffer);
  assert.throws(() => vOk.len(), /null pointer passed to rust/);

  // 2. Passing a Uint32Array backed directly by WebAssembly.Memory.buffer works cleanly without
  //    detached-buffer failure even when WASM allocates during snapshot_js_tile_coords
  const scratchHolder = await mod.render_tile_rgba_view_with_handle(
    'local://test_escape_and_realm.tif',
    1,
    0,
    0,
    h,
  );
  // Ensure 4-byte alignment inside scratchHolder's exclusive WASM buffer
  const alignedPtr = (scratchHolder.ptr() + 3) & ~3;
  const wasmBackedCoords = new Uint32Array(memory.buffer, alignedPtr, 6);
  wasmBackedCoords.set([1, 0, 0, 1, 1, 1]);
  const bFromWasmCoords = await mod.render_tiles_batch_with_handle(
    'local://test_escape_and_realm.tif',
    wasmBackedCoords,
    h,
    'rgba',
  );
  assert.equal(bFromWasmCoords.ok_count(), 2);
  bFromWasmCoords.free();
  scratchHolder.free();

  // 3. Cross-realm `vm.runInNewContext` Uint32Array passed through `scripts/build-wasm.sh`'s
  //    generated `cogzilla.js` lazy facade is snapshotted synchronously across realm boundaries
  let facadePath = join(pkgDir, 'cogzilla.js');
  if (!existsSync(facadePath)) {
    const buildSh = readFileSync(join(REPO_ROOT, 'scripts/build-wasm.sh'), 'utf8');
    const lazyMatch = /cat >> "\$out_dir\/cogzilla\.js" <<'JS'\n([\s\S]*?)\nJS/.exec(buildSh);
    assert.ok(lazyMatch, 'must extract lazy() wrapper from scripts/build-wasm.sh');
    const dts = readFileSync(join(pkgDir, 'cogzilla_wasm.d.ts'), 'utf8');
    const exportsLines = [];
    for (const line of dts.split('\n')) {
      const m = /^export function ([a-zA-Z_][a-zA-Z0-9_]*)\(/.exec(line);
      if (m && m[1] !== 'initSync') {
        exportsLines.push(`export const ${m[1]} = lazy('${m[1]}');`);
      }
    }
    writeFileSync(
      facadePath,
      `const loadBindings = () => import('./cogzilla_wasm.js');\n${lazyMatch[1]}\n${exportsLines.join('\n')}\n`,
    );
  }

  // Pre-seed `./cogzilla_wasm.js` with WASM bytes (Node's undici `fetch` does not support `file://`),
  // while `cogzilla.js` still awaits `loadBindings()` + `bindings.default()` across microtask turns!
  const plainBindings = await import(pathToFileURL(join(pkgDir, 'cogzilla_wasm.js')).href);
  await plainBindings.default({ module_or_path: readFileSync(join(pkgDir, 'cogzilla_wasm_bg.wasm')) });

  const facade = await import(`${pathToFileURL(facadePath).href}?v=${Date.now()}`);
  await facade.register_local_cog('local://facade_realm.tif', cog);
  const fh = await facade.compile_render_options(JSON.stringify({ reproject: 'nearest' }));
  const crossRealmCoords = vm.runInNewContext('new Uint32Array([1, 0, 0, 1, 1, 1])');
  assert.equal(crossRealmCoords instanceof Uint32Array, false, 'must be a genuine cross-realm Uint32Array');

  const pendingFacadeBatch = facade.render_tiles_batch_with_handle(
    'local://facade_realm.tif',
    crossRealmCoords,
    fh,
    'rgba',
  );
  // Mutate cross-realm array synchronously BEFORE lazy dynamic import / init resolves!
  crossRealmCoords.fill(9999);

  const facadeBatch = await pendingFacadeBatch;
  assert.equal(facadeBatch.tile_count(), 2);
  assert.equal(facadeBatch.ok_count(), 2);
  facadeBatch.free();
  await facade.drop_render_options(fh);

  mod.drop_render_options(h);
});

test('render_zarr_tiles_batch_with_handle self-heals transactionally on mid-batch Zarr SourceChanged ETag rotation', async () => {
  const { mod } = await getWasmSession();
  const zarrFiles = buildShardedZarrV3Fixture('/zarr');

  // Local HTTP server that rotates ETag on `/zarr/elev/c/0/0` mid-flight to force ZarrError::SourceChanged
  // out of ZarrReader::render into WasmEngine::render_zarr_tiles_batch_inner's transactional retry loop.
  let currentEtagNum = 1;
  let pendingRotations = 0;
  const server = createServer((req, res) => {
    const reqPath = new URL(req.url, 'http://127.0.0.1').pathname;
    const buf = zarrFiles.get(reqPath);
    const headers = {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Expose-Headers': 'Content-Range, Content-Length, Accept-Ranges, ETag',
      'Accept-Ranges': 'bytes',
      'Cache-Control': 'no-store',
    };
    if (!buf) {
      res.writeHead(404, headers);
      res.end();
      return;
    }
    if (reqPath === '/zarr/elev/c/0/0' && pendingRotations > 0) {
      currentEtagNum += 1;
      pendingRotations -= 1;
    }
    const etag = `"zarr-rev-${currentEtagNum}"`;
    const m = /^bytes=(\d*)-(\d*)$/i.exec((req.headers.range || '').trim());
    if (m) {
      let start;
      let end;
      if (m[1] === '' && m[2] !== '') {
        start = Math.max(0, buf.length - Number(m[2]));
        end = buf.length - 1;
      } else {
        start = Number(m[1]);
        end = m[2] === '' ? buf.length - 1 : Math.min(buf.length - 1, Number(m[2]));
      }
      const slice = buf.subarray(start, end + 1);
      res.writeHead(206, {
        ...headers,
        'Content-Range': `bytes ${start}-${end}/${buf.length}`,
        'Content-Length': String(slice.length),
        ETag: etag,
      });
      res.end(slice);
      return;
    }
    res.writeHead(200, {
      ...headers,
      'Content-Length': String(buf.length),
      ETag: etag,
    });
    res.end(buf);
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const zarrUrl = `http://127.0.0.1:${server.address().port}/zarr`;

  try {
    await mod.open_zarr(zarrUrl, 'elev', '[]');
    const zh = mod.compile_zarr_options(
      JSON.stringify({
        variable: 'elev',
        rescale: [0, 3000],
        colormap_name: 'viridis',
        reproject: 'bilinear',
      }),
    );

    // Warm shard footer for `/zarr/elev/c/0/0` under `"zarr-rev-1"` while leaving sibling inner chunks cold
    const warmTile = await mod.render_zarr_tile_rgba_with_handle(zarrUrl, 9, 88, 180, zh);
    assert.equal(warmTile.byteLength, 256 * 256 * 4);

    // Trigger 2 consecutive ETag rotations (`rev-1 -> rev-2 -> rev-3`) on `/zarr/elev/c/0/0` so
    // cogzilla-zarr's single-tile shard retry exhausts on attempt 0 and surfaces ZarrError::SourceChanged
    // to WasmEngine::render_zarr_tiles_batch_inner, which invalidates Zarr caches and succeeds on attempt 1!
    pendingRotations = 2;
    const coords = packTileCoords([
      [7, 20, 44],
      [7, 21, 44],
      [7, 20, 45],
      [7, 21, 45],
    ]);
    const healedBatch = await mod.render_zarr_tiles_batch_with_handle(zarrUrl, coords, zh, 'rgba');
    assert.equal(pendingRotations, 0, 'ETag rotations must have fired mid-batch');
    assert.equal(currentEtagNum, 3);
    assert.equal(healedBatch.ok_count(), 4);
    for (let i = 0; i < 4; i++) {
      assert.equal(healedBatch.tile_len(i), 256 * 256 * 4);
    }
    healedBatch.free();
    mod.drop_zarr_options(zh);
  } finally {
    await new Promise((r) => server.close(r));
  }
});
