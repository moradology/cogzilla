import assert from 'node:assert/strict';
import test from 'node:test';
import { deflateSync } from 'node:zlib';
import { planRowStrips, streamStrip } from '../../examples/wasm-demo/streaming-gpu.js';
import { CogzillaWorkerPool, WorkerClient } from '../../examples/wasm-demo/worker-pool.js';
import { CogzillaStripLayer } from '../../examples/wasm-demo/cogzilla-custom-layer.js';

const url = 'https://example.org/scene.tif';
const tile = (tx, offset, count, needRows = 100, compression = 1) => ({
  tx, ty: 0, drawH: 100, needRows,
  inputs: [{ url, offset: String(offset), byte_count: count, compression }],
});
const request = tiles => ({ url, ifd: 0, optsJson: '{}', tiles, id: 10 });

test('row strips preserve BigTIFF offsets, row breaks, gaps and independent clipped tails', () => {
  const base = 2n ** 60n;
  const tiles = [0, 5, 13, 17, 21, 25].map((off, i) => tile(i, base + BigInt(off), 4));
  tiles[3].needRows = 71;
  tiles[4].needRows = 72;
  tiles.push({ ...tile(0, base + 29n, 4), ty: 1 });
  const strips = planRowStrips(tiles.reverse(), { maxGapBytes: 1 });
  assert.deepEqual(strips.map(s => s.tiles.map(t => t.tx)), [[0, 1], [2], [3], [4, 5], [0]]);
});

function mockWasm(create) {
  const cancelled = [], freed = [];
  return {
    cancelled, freed,
    cancel_render: id => cancelled.push(id),
    create_streaming_tile_session: async (_url, _level, tx, _ty, _opts, id) => ({
      finish: () => ({ row_count: 0 }), free: () => freed.push(id), ...create(tx),
    }),
  };
}

test('demux passes subviews immediately, skips gaps, and splits a single chunk between sessions', async () => {
  const base = 2n ** 55n;
  const chunks = [[1, 2], [3, 99, 99, 4], [5, 6]].map(a => Uint8Array.from(a));
  const seen = [];
  let fetchSignal;
  const wasm = mockWasm(tx => ({ push_compressed(index, bytes) {
    assert.equal(index, 0);
    assert.ok(chunks.some(c => bytes.buffer === c.buffer));
    seen.push([tx, ...bytes]);
    return { row_count: 0 };
  } }));
  const fetch = async (uri, { headers, cache, signal }) => {
    assert.equal(uri, url);
    assert.equal(cache, 'no-store');
    assert.equal(headers.Range, `bytes=${base}-${base + 7n}`);
    fetchSignal = signal;
    return new Response(new ReadableStream({ start(c) { for (const b of chunks) c.enqueue(b); c.close(); } }),
      { status: 206 });
  };
  await streamStrip(request([tile(0, base, 3), tile(1, base + 5n, 3)]), wasm,
    new AbortController().signal, assert.fail, fetch);
  assert.deepEqual(seen, [[0, 1, 2], [0, 3], [1, 4], [1, 5, 6]]);
  assert.deepEqual(wasm.freed, [10, 11]);
  assert.deepEqual(wasm.cancelled, [10, 11]);
  assert.ok(fetchSignal.aborted);
});

test('native deflate cancels its output reader before waiting for a backpressured write', { timeout: 2000 }, async () => {
  let outputCancelled = false, bodyCancelled = false, gotBatch = false;
  const unwedge = Promise.withResolvers();
  class Decoder {
    constructor(format) {
      assert.equal(format, 'deflate');
      let controller;
      this.readable = new ReadableStream({
        start(c) { controller = c; },
        cancel() { outputCancelled = true; unwedge.resolve(); },
      });
      this.writable = new WritableStream({
        write(b) { controller.enqueue(b); return unwedge.promise; },
      });
    }
  }
  const wasm = mockWasm(() => ({
    push_raw_decompressed(index, bytes) {
      assert.equal(index, 0);
      return { start_row: 0, row_count: 1, width: 1, rgba: bytes };
    },
    finish: assert.fail,
  }));
  await streamStrip(request([tile(0, 0, 100, 1, 8)]), wasm, new AbortController().signal,
    batch => { gotBatch = true; assert.equal(batch.rowCount, 1); }, async () =>
      new Response(new ReadableStream({ start(c) { c.enqueue(new Uint8Array(4)); },
        cancel() { bodyCancelled = true; } }), { status: 206 }), Decoder);
  assert.ok(gotBatch && outputCancelled && bodyCancelled);
  assert.deepEqual(wasm.freed, [10]);
});

test('independent compressed band and native DEFLATE mask feed their WASM input indices', async () => {
  const compressed = deflateSync(Uint8Array.of(21, 34));
  const t = tile(0, 0, 1);
  t.inputs.push({ url: url + '?mask', offset: '32', byte_count: compressed.length, compression: 8 });
  const seen = [];
  const record = (index, bytes) => { seen.push([index, ...bytes]); return { row_count: 0 }; };
  const wasm = mockWasm(() => ({ push_compressed: record, push_raw_decompressed: record }));
  await streamStrip(request([t]), wasm, new AbortController().signal, assert.fail,
    async uri => new Response(uri === url ? Uint8Array.of(8) : compressed, { status: 206 }));
  assert.deepEqual(seen.sort(), [[0, 8], [1, 21, 34]]);
});

test('aborting while waiting for body data cancels reader, fetch and WASM session', async () => {
  const started = Promise.withResolvers();
  let bodyCancelled = false;
  let fetchSignal;
  const ac = new AbortController();
  const wasm = mockWasm(() => ({ finish: assert.fail }));
  const reading = streamStrip(request([tile(0, 0, 5)]), wasm, ac.signal, assert.fail,
    async (_, init) => {
      fetchSignal = init.signal;
      return new Response(new ReadableStream({
        pull() { started.resolve(); }, cancel() { bodyCancelled = true; },
      }), { status: 206 });
    });
  await started.promise;
  ac.abort();
  await assert.rejects(reading, { name: 'AbortError' });
  assert.ok(bodyCancelled && fetchSignal.aborted);
  assert.deepEqual(wasm.freed, [10]);
  assert.ok(wasm.cancelled.includes(10));
});

test('pool reserves at most six simultaneous input spans and routes intermediate rows until terminal ack', async () => {
  const workers = Array.from({ length: 2 }, () => ({ sent: [], postMessage(m) { this.sent.push(m); } }));
  const clients = workers.map(w => Object.assign(new WorkerClient(w), { ready: true }));
  const pool = new CogzillaWorkerPool({ clients });
  const t = tile(0, 0, 1);
  t.inputs.push(t.inputs[0]);
  const ac = new AbortController(), seen = [];
  const jobs = Array.from({ length: 4 }, () =>
    pool.streamTile(request([t]), ac.signal, batch => seen.push(batch.renderId)));
  await Promise.resolve();
  assert.deepEqual(workers.map(w => w.sent.length), [2, 1]);
  const queued = new AbortController();
  const abandoned = pool.streamTile(request([t]), queued.signal, assert.fail);
  queued.abort();
  await assert.rejects(abandoned, { name: 'AbortError' });
  const [a, b] = workers;
  const id = b.sent[0].id;
  b.onmessage({ data: { id, type: 'row-batch', renderId: id } });
  assert.deepEqual(seen, [id]);
  assert.equal(clients[1].pending.size, 1);
  b.onmessage({ data: { id, ok: true } });
  await new Promise(r => setImmediate(r));
  assert.equal(b.sent.length, 2);
  ac.abort();
  assert.equal(b.sent.at(-1).op, 'stream-cancel');
  for (const w of [a, b]) {
    for (const m of w.sent.filter(m => m.op === 'stream-tile')) w.onmessage({ data: { id: m.id, ok: true } });
  }
  await Promise.all(jobs);
});

for (const strategy of ['auto', 'streaming-gpu']) {
  for (const polar of [false, true]) {
    test(`${strategy} uses strip rendering after ${polar ? 'mesh rejection' : 'Tier 3 probe'}`, async () => {
      const drawn = Promise.withResolvers();
      const engine = {
        probe_streaming_plan: async () => ({ streamable: polar, ifds: [{ tiles_across: 1, tiles_down: 1 }],
          coarsest_ifd_index: 0 }),
        project_tile_mesh: async () => { throw new Error('pole'); },
        compileOptions: async () => 1,
        renderTileStripRgba: async () => ({}),
      };
      const layer = new CogzillaStripLayer({ url, engine, strategy });
      layer._map = { getBounds: () => ({ getWest: () => 0, getEast: () => 1,
        getNorth: () => 1, getSouth: () => 0 }), getZoom: () => 0, triggerRepaint() {} };
      layer._gl = { texStorage2D() {} };
      layer._uploadStripTexture = drawn.resolve;
      await layer._initAndLoad();
      await drawn.promise;
      assert.ok(!layer._streaming);
    });
  }
}

test('camera, style and removal abort active streams and suppress late texture uploads', async () => {
  const events = new Map(), streams = [];
  const map = {
    on: (name, fn) => events.set(name, fn), off: name => events.delete(name),
    getZoom: () => 0, triggerRepaint() {},
    getBounds: () => ({ getWest: () => -180, getEast: () => 180, getSouth: () => -80, getNorth: () => 80 }),
  };
  let next = Promise.withResolvers();
  const engine = {
    probe_streaming_plan: async () => ({ streamable: true, coarsest_ifd_index: 0, ifds: [{
      width: 1, height: 1, tile_width: 1, tile_height: 1, tiles_across: 1, tiles_down: 1, compression: 1,
    }] }),
    project_tile_mesh: async () => new Float32Array(81 * 4),
    streaming_tile_ranges: async () => ({ data: [{ offset: '0', byte_count: 1 }] }),
    streamTile(_request, signal, onBatch) {
      streams.push(signal);
      next.resolve();
      return new Promise((_, reject) => signal.addEventListener('abort', () => {
        onBatch({ tileIndex: 0, startRow: 0, rowCount: 1, width: 1, rgba: new Uint8Array(4) });
        reject(signal.reason);
      }));
    },
  };
  const layer = new CogzillaStripLayer({ engine, url, strategy: 'auto' });
  layer._initShaders = () => {};
  const gl = { texStorage2D() {}, createTexture: assert.fail };
  layer.onAdd(map, gl);
  await next.promise;
  events.get('movestart')();
  assert.ok(streams[0].aborted);
  next = Promise.withResolvers();
  events.get('moveend')();
  await next.promise;
  next = Promise.withResolvers();
  events.get('styledata')();
  await next.promise;
  assert.ok(streams[1].aborted);
  layer.onRemove(map, gl);
  assert.ok(streams[2].aborted);
  assert.equal(events.size, 0);
});
