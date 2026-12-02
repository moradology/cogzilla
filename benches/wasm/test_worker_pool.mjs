import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CogzillaWorkerPool,
  defaultPoolSize,
  pickWorkerIndex,
} from '../../examples/wasm-demo/worker-pool.js';

test('pickWorkerIndex keeps 2x2 tile super-blocks on the same worker', () => {
  const url = 'https://example.com/dem.tif';
  for (let bx = 0; bx < 8; bx++) {
    for (let by = 0; by < 8; by++) {
      const w00 = pickWorkerIndex(url, 11, bx * 2, by * 2, 4);
      const w10 = pickWorkerIndex(url, 11, bx * 2 + 1, by * 2, 4);
      const w01 = pickWorkerIndex(url, 11, bx * 2, by * 2 + 1, 4);
      const w11 = pickWorkerIndex(url, 11, bx * 2 + 1, by * 2 + 1, 4);
      assert.equal(w10, w00);
      assert.equal(w01, w00);
      assert.equal(w11, w00);
      assert.ok(w00 >= 0 && w00 < 4);
    }
  }
});

test('pickWorkerIndex achieves exact 1:1:1:1 balance across any 4x4 viewport with 4 workers', () => {
  const url = 'https://example.com/rainier.tif';
  for (const [x0, y0] of [[100, 200], [101, 201], [0, 0], [512, 1024]]) {
    const counts = [0, 0, 0, 0];
    for (let dx = 0; dx < 4; dx++) {
      for (let dy = 0; dy < 4; dy++) {
        counts[pickWorkerIndex(url, 11, x0 + dx, y0 + dy, 4)]++;
      }
    }
    assert.deepEqual(counts, [4, 4, 4, 4], `imbalanced 4x4 viewport at (${x0},${y0}): ${counts}`);
  }
});

test('pickWorkerIndex returns 0 for poolSize <= 1', () => {
  assert.equal(pickWorkerIndex('local://a.tif', 10, 5, 7, 1), 0);
  assert.equal(pickWorkerIndex('local://a.tif', 10, 5, 7, 0), 0);
});

test('defaultPoolSize is bounded in [1, 4]', () => {
  const n = defaultPoolSize();
  assert.ok(Number.isInteger(n) && n >= 1 && n <= 4);
});

test('CogzillaWorkerPool routes, aggregates stats, and supports AbortSignal', async () => {
  const calls = [];
  let nextHandle = 1;

  class MockClient {
    constructor(idx) {
      this.idx = idx;
      this.ready = true;
      this.terminated = false;
    }
    callWithId(payload) {
      return { id: calls.length + 1, promise: this.call(payload) };
    }
    cancelRender() {}
    async call(payload) {
      calls.push({ idx: this.idx, op: payload.op, payload });
      switch (payload.op) {
        case 'compile_options':
          return nextHandle++;
        case 'drop_options':
        case 'register_local_cog':
        case 'register_local_file':
        case 'clear_caches':
          return null;
        case 'open_cog':
          return { bounds: [-122, 46, -121, 47], minzoom: 0, maxzoom: 12 };
        case 'render_tile':
          return new Uint8Array([this.idx, payload.handle, payload.x & 0xff, payload.y & 0xff]).buffer;
        case 'cache_stats':
          return {
            tiles_rendered: 10 + this.idx,
            cache_hits: 5,
            cache_misses: 2,
            remote_bytes_fetched: 1000,
          };
        default:
          throw new Error(`unexpected op ${payload.op}`);
      }
    }
    terminate() {
      this.terminated = true;
    }
  }

  const clients = [0, 1, 2, 3].map((i) => new MockClient(i));
  const pool = new CogzillaWorkerPool({ clients });
  assert.equal(pool.size, 4);

  const meta = await pool.openCog('https://example.com/a.tif');
  assert.equal(meta.maxzoom, 12);

  const handle = await pool.compileOptions('cog', '{"algorithm":"hillshade"}');
  assert.deepEqual(handle, {
    kind: 'cog',
    optsJson: '{"algorithm":"hillshade"}',
    handles: [1, 2, 3, 4],
  });

  const url = 'https://example.com/a.tif';
  const expectedIdx = pickWorkerIndex(url, 11, 10, 20, 4);
  const buf = await pool.renderTile(url, 11, 10, 20, handle);
  const out = new Uint8Array(buf);
  assert.equal(out[0], expectedIdx);
  assert.equal(out[1], handle.handles[expectedIdx]);

  // Pre-aborted signal rejects immediately with AbortError
  const ac = new AbortController();
  ac.abort();
  await assert.rejects(
    pool.renderTile(url, 11, 10, 20, handle, ac.signal),
    (err) => err.name === 'AbortError',
  );

  const stats = await pool.cacheStats();
  assert.deepEqual(stats, {
    tiles_rendered: 10 + 11 + 12 + 13,
    cache_hits: 20,
    cache_misses: 8,
    remote_bytes_fetched: 4000,
    memory_bytes: 0,
  });

  await pool.registerLocalCog('local://drop.tif', new Uint8Array([1, 2, 3, 4]));
  const expectedLocalOp =
    typeof Blob !== 'undefined' ? 'register_local_file' : 'register_local_cog';
  assert.equal(calls.filter((c) => c.op === expectedLocalOp).length, 4);

  await pool.dropOptions(handle);
  assert.equal(calls.filter((c) => c.op === 'drop_options').length, 4);

  pool.terminate();
  assert.ok(clients.every((c) => c.terminated));
});
