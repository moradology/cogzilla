import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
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

const TILE_RGBA_BYTES = 256 * 256 * 4;
const dem = (seed, size = 512) =>
  buildSyntheticMercatorCog({ width: size, height: size, sampleType: 'f32', bands: 1, compression: 8, predictor: 3, seed });
const nullPtr = /null pointer passed to rust/;
const isCode = (code) => (err) => err.code === code;
// Buffer.compare keeps failures readable; deepEqual on 256 KiB buffers renders a giant diff.
const assertSameBytes = (actual, expected, msg) =>
  assert.equal(Buffer.compare(Buffer.from(actual), Buffer.from(expected)), 0, msg);
const isAbort = (err) => err.name === 'AbortError' && err.code === 'ABORTED';

test('views alias WASM memory, match owned exports, and recover after memory.grow()', async () => {
  const { mod, memory } = await getWasmSession();
  const url = 'local://t_view.tif';
  mod.register_local_cog(url, dem(5));
  const h = mod.compile_render_options(JSON.stringify({ reproject: 'bilinear' }));

  const owned = {
    png: await mod.render_tile_with_handle(url, 1, 0, 0, h),
    rgba: await mod.render_tile_rgba_with_handle(url, 1, 0, 0, h),
    f32: await mod.render_tile_f32_with_handle_cancelable(1, url, 1, 0, 0, h),
  };
  for (const [format, bytes] of Object.entries(owned)) {
    const view = await mod.render_tile_view_with_handle(url, 1, 0, 0, h, format);
    assert.equal(view.format(), format);
    assert.deepEqual([view.width(), view.height(), view.bands()], [256, 256, format === 'f32' ? 1 : 4]);
    assert.equal(view.len(), bytes.byteLength);
    const live = view.as_view();
    assert.equal(live.buffer, memory.buffer, `${format} view must alias WebAssembly.Memory`);
    assertSameBytes(live, Buffer.from(bytes));
    view.free();
    assert.throws(() => view.len(), nullPtr);
  }
  await assert.rejects(() => mod.render_tile_view_with_handle(url, 1, 0, 0, h, 'avif'), isCode('BAD_REQUEST'));

  // memory.grow() detaches old views; pinned allocations do not move and re-acquired views match.
  const view = await mod.render_tile_view_with_handle(url, 1, 0, 0, h, 'rgba', 2);
  const batch = await mod.render_tiles_batch_with_handle(url, packTileCoords([[1, 0, 0], [1, 1, 0], [1, 0, 1]]), h, 'rgba');
  batch.payload_view(); // pack first: packing allocates and may itself grow memory
  const stale = [view.as_view(), batch.tile_view(2), batch.payload_view()];
  const offsets = stale.map((v) => v.byteOffset);
  const ownedView = view.copy_to_owned();
  const ownedSlot = batch.copy_tile(2);
  const oldBuf = memory.buffer;
  memory.grow(16);
  assert.notEqual(memory.buffer, oldBuf);
  for (const v of stale) assert.equal(v.byteLength, 0, 'stale views must detach');
  const fresh = [view.as_view(), batch.tile_view(2), batch.payload_view()];
  assert.deepEqual(fresh.map((v) => v.byteOffset), offsets, 'pinned allocations must not move');
  assertSameBytes(fresh[0], Buffer.from(ownedView));
  assertSameBytes(fresh[1], Buffer.from(ownedSlot));
  view.free();
  batch.free();
  assert.equal(ownedView.byteLength, TILE_RGBA_BYTES, 'owned copies survive grow() and free()');
  mod.drop_render_options(h);
});

test('f32 views are 4-byte aligned and reject non-f32 formats', async () => {
  const { mod } = await getWasmSession();
  const url = 'local://t_f32.tif';
  mod.register_local_cog(url, buildSyntheticMercatorCog({ width: 512, height: 512, sampleType: 'u8', bands: 3, seed: 3 }));
  const h3 = mod.compile_render_options(JSON.stringify({ bidx: [1, 2, 3] }));

  const view = await mod.render_tile_view_with_handle(url, 1, 0, 0, h3, 'f32');
  const f = view.as_f32_view();
  assert.ok(f instanceof Float32Array);
  assert.equal(f.byteOffset % 4, 0);
  assert.equal(f.length, 3 * 256 * 256);
  assert.equal(view.bands(), 3);
  view.free();

  const batch = await mod.render_tiles_batch_with_handle(url, packTileCoords([[1, 0, 0], [1, 1, 0]]), h3, 'f32');
  for (let i = 0; i < 2; i++) assert.equal(batch.tile_f32_view(i).byteOffset % 4, 0);
  batch.free();

  const rgba = await mod.render_tile_view_with_handle(url, 1, 0, 0, h3, 'rgba');
  assert.throws(() => rgba.as_f32_view(), isCode('BAD_REQUEST'));
  rgba.free();
  const rgbaBatch = await mod.render_tiles_batch_with_handle(url, packTileCoords([[1, 0, 0]]), h3, 'rgba');
  assert.throws(() => rgbaBatch.tile_f32_view(0), isCode('BAD_REQUEST'));
  rgbaBatch.free();
  mod.drop_render_options(h3);
});

test('writes through views never reach shared OnceLock<Bytes> empty-tile singletons', async () => {
  const { mod } = await getWasmSession();
  const url = 'local://t_nodata.tif';
  mod.register_local_cog(url, buildSyntheticMercatorCog({
    width: 512, height: 512, sampleType: 'f32', bands: 1, compression: 8, predictor: 3, constantValue: -9999.0,
  }));
  const h = mod.compile_render_options(JSON.stringify({ nodata: -9999.0 }));

  for (const format of ['png', 'rgba', 'f32']) {
    const first = await mod.render_tile_view_with_handle(url, 0, 0, 0, h, format);
    const baseline = Buffer.from(first.copy_to_owned());
    first.free();
    const v = await mod.render_tile_view_with_handle(url, 0, 0, 0, h, format);
    v.as_view().fill(0xab);
    v.free();
    const b = await mod.render_tiles_batch_with_handle(url, packTileCoords([[0, 0, 0], [1, 0, 0]]), h, format);
    assertSameBytes(b.tile_view(0), baseline, `${format} batch slot must be untouched`);
    b.tile_view(0).fill(0xcd);
    b.free();
    const after = await mod.render_tile_view_with_handle(url, 0, 0, 0, h, format);
    assertSameBytes(after.as_view(), baseline, `${format} singleton must stay clean`);
    after.free();
  }
  mod.drop_render_options(h);
});

test('consume_and_free frees on every path and rejects escaped WASM views and thenables', async () => {
  const { mod, memory } = await getWasmSession();
  const url = 'local://t_consume.tif';
  mod.register_local_cog(url, dem(53));
  const h = mod.compile_render_options('{}');
  const fresh = () => mod.render_tile_view_with_handle(url, 1, 0, 0, h, 'rgba');

  const bad = [
    (u8) => u8,
    (u8) => new DataView(u8.buffer, u8.byteOffset, 16),
    (u8) => u8.buffer,
    async (u8) => u8[0],
    () => ({ then(resolve) { resolve(1); } }),
    () => { throw new Error('consumer failure'); },
  ];
  for (const cb of bad) {
    const v = await fresh();
    assert.throws(() => v.consume_and_free(cb));
    assert.throws(() => v.len(), nullPtr, 'allocation must be freed even when rejected');
  }
  const v = await fresh();
  const prefix = v.consume_and_free((u8) => u8.slice(0, 8));
  assert.notEqual(prefix.buffer, memory.buffer);
  mod.drop_render_options(h);
});

test('Slots -> Packed transition keeps previously issued tile_view(i) allocations alive', async () => {
  const { mod, memory } = await getWasmSession();
  const rgb = (seed) => buildSyntheticMercatorCog({
    width: 1024, height: 1024, sampleType: 'u8', bands: 3, compression: 8, predictor: 2, seed,
  });
  mod.register_local_cog('local://uaf_a.tif', rgb(71));
  mod.register_local_cog('local://uaf_b.tif', rgb(137));
  const h = mod.compile_render_options(JSON.stringify({ reproject: 'bilinear' }));

  // Prime dlmalloc free lists so later allocations reuse memory in place instead of growing.
  const prime = await mod.render_tiles_batch_with_handle('local://uaf_b.tif', packTileCoords(buildViewportCoords(16)), h, 'rgba');
  prime.payload_view();
  prime.free();

  const batch = await mod.render_tiles_batch_with_handle(
    'local://uaf_a.tif', packTileCoords([[2, 0, 0], [2, 1, 0], [2, 0, 1], [2, 1, 1]]), h, 'rgba',
  );
  const bufBefore = memory.buffer;
  const v0 = batch.tile_view(0);
  const v2 = batch.tile_view(2);
  const [e0, e2] = [Buffer.from(v0), Buffer.from(v2)];
  const arena = batch.payload_view(); // Slots -> Packed while v0/v2 are live
  assert.equal(arena.byteLength, 4 * TILE_RGBA_BYTES);
  for (let i = 0; i < 12; i++) {
    const churn = await mod.render_tile_view_with_handle('local://uaf_b.tif', 2, i & 3, (i >> 2) & 3, h, 'rgba');
    churn.as_view().fill(0xa5);
    churn.free();
  }
  assert.equal(memory.buffer, bufBefore, 'probe must exercise in-place allocator reuse');
  assertSameBytes(v0, e0);
  assertSameBytes(v2, e2);
  assertSameBytes(arena.subarray(0, TILE_RGBA_BYTES), e0);
  const owned = batch.copy_payload();
  batch.free();
  assert.equal(owned.byteLength, 4 * TILE_RGBA_BYTES);
  mod.drop_render_options(h);
});

test('batch tiles match single-tile renders byte-for-byte (COG + Zarr) with per-slot errors', async () => {
  const { mod } = await getWasmSession();
  const url = 'local://t_parity.tif';
  mod.register_local_cog(url, dem(29));
  const h = mod.compile_render_options(JSON.stringify({ algorithm: 'hillshade', reproject: 'bilinear' }));
  const coords = buildViewportCoords(16);
  for (const format of ['png', 'rgba', 'f32']) {
    const batch = await mod.render_tiles_batch_with_handle(url, packTileCoords(coords), h, format);
    assert.equal(batch.len(), 16);
    assert.equal(batch.ok_count(), 16);
    const payload = Buffer.from(batch.copy_payload());
    const [offs, lens] = [batch.offsets(), batch.lengths()];
    for (let i = 0; i < coords.length; i++) {
      const { z, x, y } = coords[i];
      const single = await mod.render_tile_view_with_handle(url, z, x, y, h, format);
      const expected = Buffer.from(single.as_view());
      single.free();
      assertSameBytes(batch.tile_view(i), expected, `${format} slot ${i}`);
      assertSameBytes(payload.subarray(offs[i], offs[i] + lens[i]), expected, `${format} arena slot ${i}`);
    }
    batch.free();
  }

  // Invalid coordinates fail per slot; returned metadata arrays are snapshots.
  const mixed = await mod.render_tiles_batch_with_handle(url, new Uint32Array([1, 0, 0, 299, 0, 0, 1, 99, 0, 1, 1, 1]), h, 'rgba');
  const statuses = mixed.statuses();
  assert.deepEqual(Array.from(statuses), [0, 1, 1, 0]);
  statuses[0] = 99;
  assert.equal(mixed.tile_status(0), 0);
  assert.equal(mixed.tile_error_code(1), 'BAD_REQUEST');
  assert.match(mixed.tile_error_message(1), /z=299/);
  assert.throws(() => mixed.tile_view(2), isCode('BAD_REQUEST'));
  assert.throws(() => mixed.tile_view(99), isCode('BAD_REQUEST'));
  mixed.free();
  mod.drop_render_options(h);

  const origin = await createCountingOrigin({ files: buildShardedZarrV3Fixture('/zarr'), rttMs: 2, exposeContentRange: true });
  try {
    const zarrUrl = `${origin.baseUrl}/zarr`;
    await mod.open_zarr(zarrUrl, 'elev', '[]');
    const zh = mod.compile_zarr_options(JSON.stringify({ variable: 'elev', rescale: [0, 3000], reproject: 'bilinear' }));
    const zCoords = [[7, 20, 44], [7, 21, 44], [7, 20, 45], [7, 21, 45]];
    for (const format of ['png', 'rgba']) {
      const zb = await mod.render_zarr_tiles_batch_with_handle(zarrUrl, packTileCoords([...zCoords, [1, 1, 1]]), zh, format, 3);
      assert.deepEqual(Array.from(zb.statuses()), [0, 0, 0, 0, 2], 'out-of-bounds Zarr slot is NOT_FOUND');
      for (let i = 0; i < zCoords.length; i++) {
        const [z, x, y] = zCoords[i];
        const zv = await mod.render_zarr_tile_view_with_handle(zarrUrl, z, x, y, zh, format);
        assertSameBytes(zb.tile_view(i), Buffer.from(zv.as_view()), `zarr ${format} slot ${i}`);
        zv.free();
      }
      zb.free();
    }
    await assert.rejects(() => mod.render_zarr_tile_view_with_handle(zarrUrl, 7, 20, 44, zh, 'f32'), isCode('BAD_REQUEST'));
    mod.drop_zarr_options(zh);
  } finally {
    await origin.close();
  }
});

test('cancel_render aborts a warm CPU-bound batch from a timer via the zero-clamp macrotask yield', async () => {
  const { mod } = await getWasmSession();
  const url = 'local://t_cpu_cancel.tif';
  mod.register_local_cog(url, buildSyntheticMercatorCog({
    width: 2048, height: 2048, tileSize: 256, sampleType: 'f32', bands: 1, compression: 8, predictor: 3, seed: 61,
  }));
  const h = mod.compile_render_options(JSON.stringify({ algorithm: 'hillshade', reproject: 'cubic' }));
  (await mod.render_tiles_batch_with_handle(url, packTileCoords(buildViewportCoords(64)), h, 'rgba')).free();

  const coords = Array.from({ length: 256 }, (_, i) => [3, i & 7, (i >> 3) & 7]);
  const pending = mod.render_tiles_batch_with_handle(url, packTileCoords(coords), h, 'rgba', 960);
  let cancelledMidBatch = false;
  const timer = setTimeout(() => {
    cancelledMidBatch = mod.cancel_render(960);
  }, 5);
  try {
    await assert.rejects(() => pending, isAbort);
    assert.equal(cancelledMidBatch, true, 'timer must fire during the batch and abort it');
  } finally {
    clearTimeout(timer);
  }
  // The id is reusable immediately and a fresh batch completes.
  const again = await mod.render_tiles_batch_with_handle(url, packTileCoords([[3, 1, 1]]), h, 'rgba', 960);
  assert.equal(again.ok_count(), 1);
  again.free();
  mod.drop_render_options(h);
});

test('coords: oversized arrays rejected with 0 B growth; WASM-backed and cross-realm arrays are snapshotted', async () => {
  const { mod, memory, pkgDir } = await getWasmSession();
  const url = 'local://t_coords.tif';
  const cog = dem(199);
  mod.register_local_cog(url, cog);
  const h = mod.compile_render_options('{}');

  const before = memory.buffer.byteLength;
  await assert.rejects(() => mod.render_tiles_batch_with_handle(url, new Uint32Array(20_000 * 3), h, 'rgba'), isCode('BAD_REQUEST'));
  assert.equal(memory.buffer.byteLength, before, 'oversized coords must not grow WASM memory');
  await assert.rejects(() => mod.render_tiles_batch_with_handle(url, new Uint32Array([0, 0]), h, 'rgba'), isCode('BAD_REQUEST'));

  // Caller mutation after the call returns never reaches the in-flight batch.
  const mutable = new Uint32Array([1, 0, 0, 1, 1, 1]);
  const pending = mod.render_tiles_batch_with_handle(url, mutable, h, 'rgba', 4);
  mutable.fill(9999);
  const b1 = await pending;
  assert.equal(b1.ok_count(), 2);
  b1.free();

  // A Uint32Array living inside WASM memory survives allocations made while snapshotting it.
  const holder = await mod.render_tile_view_with_handle(url, 1, 0, 0, h, 'rgba');
  const wasmCoords = new Uint32Array(memory.buffer, holder.as_view().byteOffset, 6);
  wasmCoords.set([1, 0, 0, 1, 1, 1]);
  const b2 = await mod.render_tiles_batch_with_handle(url, wasmCoords, h, 'rgba');
  assert.equal(b2.ok_count(), 2);
  b2.free();
  holder.free();

  // The `cogzilla.js` lazy facade from scripts/build-wasm.sh snapshots cross-realm arrays
  // synchronously, before awaiting module initialization.
  const facadePath = join(pkgDir, 'cogzilla.js');
  if (!existsSync(facadePath)) {
    const buildSh = readFileSync(join(REPO_ROOT, 'scripts/build-wasm.sh'), 'utf8');
    const lazy = /cat >> "\$out_dir\/cogzilla\.js" <<'JS'\n([\s\S]*?)\nJS/.exec(buildSh);
    assert.ok(lazy, 'must extract lazy() wrapper from scripts/build-wasm.sh');
    const names = [...readFileSync(join(pkgDir, 'cogzilla_wasm.d.ts'), 'utf8').matchAll(/^export function (\w+)\(/gm)]
      .map((m) => m[1])
      .filter((n) => n !== 'initSync');
    writeFileSync(
      facadePath,
      `const loadBindings = () => import('./cogzilla_wasm.js');\n${lazy[1]}\n${names.map((n) => `export const ${n} = lazy('${n}');`).join('\n')}\n`,
    );
  }
  // Node's fetch cannot load file:// URLs, so initialise the plain bindings with bytes first.
  const plain = await import(pathToFileURL(join(pkgDir, 'cogzilla_wasm.js')).href);
  await plain.default({ module_or_path: readFileSync(join(pkgDir, 'cogzilla_wasm_bg.wasm')) });
  const facade = await import(`${pathToFileURL(facadePath).href}?v=${Date.now()}`);
  await facade.register_local_cog('local://t_realm.tif', cog);
  const fh = await facade.compile_render_options('{}');
  const foreign = vm.runInNewContext('new Uint32Array([1, 0, 0, 1, 1, 1])');
  assert.equal(foreign instanceof Uint32Array, false, 'must be a genuine cross-realm Uint32Array');
  const pendingFacade = facade.render_tiles_batch_with_handle('local://t_realm.tif', foreign, fh, 'rgba');
  foreign.fill(9999);
  const fb = await pendingFacade;
  assert.equal(fb.len(), 2);
  assert.equal(fb.ok_count(), 2);
  fb.free();
  await facade.drop_render_options(fh);
  mod.drop_render_options(h);
});
