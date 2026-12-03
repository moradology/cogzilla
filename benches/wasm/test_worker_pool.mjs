import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CogzillaWorkerPool,
  WorkerClient,
  defaultPoolSize,
  hasDynamicLatestSelector,
  pickWorkerIndex,
} from '../../examples/wasm-demo/worker-pool.js';
import { SharedFetchPool } from '../../examples/wasm-demo/shared-fetch-pool.js';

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

test('WorkerClient onerror aborts proxy fetches and pool automatically replaces crashed worker', async () => {
  let abortedFetches = 0;
  const fakeFetchPool = {
    fetch(_url, { signal }) {
      return new Promise((_resolve, reject) => {
        signal.addEventListener('abort', () => {
          abortedFetches++;
          reject(new DOMException('Aborted', 'AbortError'));
        });
      });
    },
  };

  let nextHandle = 10;
  let spawnCount = 0;
  const spawnedWorkers = [];

  function makeFakeWorker() {
    const id = spawnCount++;
    const w = {
      id,
      terminated: false,
      onmessage: null,
      onerror: null,
      postMessage(msg) {
        if (this.terminated) return;
        if (msg.type === 'proxy_fetch_response') return;
        queueMicrotask(() => {
          if (this.terminated) return;
          if (msg.op === 'init') {
            this.onmessage?.({ data: { id: msg.id, ok: true, result: null } });
          } else if (msg.op === 'compile_options') {
            this.onmessage?.({ data: { id: msg.id, ok: true, result: nextHandle++ } });
          } else if (msg.op === 'hang') {
            // Stay pending until crash
          }
        });
      },
      terminate() {
        this.terminated = true;
      },
    };
    spawnedWorkers.push(w);
    return w;
  }

  const clients = [];
  const pool = new CogzillaWorkerPool({
    clients,
    fetchPool: fakeFetchPool,
    createClient: (onCrash) => new WorkerClient(makeFakeWorker(), fakeFetchPool, onCrash),
  });
  clients.push(pool._spawnClient(0), pool._spawnClient(1));
  await Promise.all(clients.map((c, idx) => pool._initAndSyncClient(c, idx)));
  assert.equal(pool.readyCount, 2);

  const handle = await pool.compileOptions('cog', '{}');
  assert.deepEqual(handle.handles, [10, 11]);

  // Trigger an in-flight proxy fetch + pending RPC on worker 0, then crash it.
  spawnedWorkers[0].onmessage({
    data: { type: 'proxy_fetch', fetchId: 99, url: 'https://example.com/a.tif', method: 'GET', headers: {} },
  });
  const hungRpc = pool.clients[0].call({ op: 'hang' });
  spawnedWorkers[0].onerror({ message: 'OOM trap' });

  await assert.rejects(hungRpc, /OOM trap/);
  assert.equal(abortedFetches, 1, 'active proxy fetch must be aborted on crash');
  assert.equal(spawnedWorkers[0].terminated, true);

  // Wait for automatic replacement + state sync to settle.
  for (let i = 0; i < 20 && pool.readyCount < 2; i++) {
    await new Promise((r) => setTimeout(r, 5));
  }
  assert.equal(pool.readyCount, 2, 'crashed worker must be replaced automatically');
  assert.equal(spawnCount, 3);
  assert.equal(handle.handles[0], 12, 'replacement worker must replay compiled options');
  assert.equal(handle.handles[1], 11);

  pool.terminate();
});

test('compileOptions racing with late worker readiness leaves no null handles', async () => {
  let nextHandle = 50;
  let releaseWorker1Init;
  const worker1InitGate = new Promise((r) => {
    releaseWorker1Init = r;
  });

  function makeControlledClient(idx) {
    const compileCalls = [];
    const client = {
      idx,
      ready: false,
      draining: false,
      inFlightCount: 0,
      terminated: false,
      compileCalls,
      async call(payload) {
        if (payload.op === 'init') {
          if (idx === 1) await worker1InitGate;
          return null;
        }
        if (payload.op === 'compile_options') {
          compileCalls.push(payload);
          await new Promise((r) => setTimeout(r, 5));
          return nextHandle++;
        }
        return null;
      },
      terminate() {
        this.terminated = true;
      },
    };
    return client;
  }

  const c0 = makeControlledClient(0);
  const c1 = makeControlledClient(1);
  const pool = new CogzillaWorkerPool({ clients: [c0, c1] });

  const init0 = pool._initAndSyncClient(c0, 0);
  const init1 = pool._initAndSyncClient(c1, 1);
  await init0;
  assert.equal(pool.readyCount, 1);

  // Start compileOptions while worker 1 is still initializing, then let worker 1 finish mid-flight.
  const compilePromise = pool.compileOptions('cog', '{"algorithm":"hillshade"}');
  releaseWorker1Init();
  const [poolHandle] = await Promise.all([compilePromise, init1]);

  assert.equal(pool.readyCount, 2);
  assert.ok(poolHandle.handles[0] != null, 'worker 0 must have handle');
  assert.ok(poolHandle.handles[1] != null, 'worker 1 must have handle');
  assert.equal(c0.compileCalls.length, 1);
  assert.equal(c1.compileCalls.length, 1);

  pool.terminate();
});

test('throwing replay during recycle never leaves draining stuck true', async () => {
  let spawnIdx = 0;
  const makeClient = (shouldFailSync) => ({
    ready: !shouldFailSync,
    draining: false,
    inFlightCount: 0,
    terminated: false,
    async call(payload) {
      if (payload.op === 'cache_stats') {
        return { memory_bytes: 100 * 1024 * 1024 };
      }
      if (payload.op === 'init') return null;
      if (payload.op === 'compile_options') {
        if (shouldFailSync) throw new Error('sync boom');
        return 7;
      }
      return null;
    },
    terminate() {
      this.terminated = true;
    },
  });

  const c0 = makeClient(false);
  const c1 = makeClient(false);
  const pool = new CogzillaWorkerPool({
    clients: [c0, c1],
    createClient: () => {
      spawnIdx++;
      return makeClient(true);
    },
  });
  await pool.compileOptions('cog', '{}');

  const recycled = await pool.recycleIdleHighWaterWorkers(48 * 1024 * 1024);
  assert.equal(recycled, 0);
  assert.equal(spawnIdx, 1);
  assert.equal(pool.clients[0].draining, false, 'failed replacement must not leave draining=true');
  assert.equal(pool.clients[0].ready, false, 'failed replacement must be cleanly retired');
  assert.equal(pool.clients[0].terminated, true);
  assert.equal(pool.clients[1].ready, true, 'healthy peer must remain ready');
  assert.equal(pool.clients[1].draining, false);

  pool.terminate();
});

test('startup succeeds when worker 0 fails init as long as another worker succeeds', async () => {
  const c0 = {
    ready: false,
    draining: false,
    terminated: false,
    async call() {
      throw new Error('worker 0 init failed');
    },
    terminate() {
      this.terminated = true;
    },
  };
  const c1 = {
    ready: false,
    draining: false,
    terminated: false,
    async call(payload) {
      if (payload.op === 'init') return null;
      if (payload.op === 'open_cog') return { maxzoom: 14 };
      return null;
    },
    terminate() {
      this.terminated = true;
    },
  };
  const pool = new CogzillaWorkerPool({ clients: [c0, c1] });
  const initPromises = pool.clients.map((c, idx) => pool._initAndSyncClient(c, idx));
  await Promise.any(initPromises);
  await Promise.allSettled(initPromises);

  assert.equal(c0.ready, false);
  assert.equal(c0.terminated, true);
  assert.equal(c1.ready, true);
  assert.equal(pool.readyCount, 1);
  const meta = await pool.openCog('https://example.com/a.tif');
  assert.equal(meta.maxzoom, 14);

  pool.terminate();
});

test('terminated worker does not hang registerLocalFile and renderTile rejects promptly when no eligible worker exists', async () => {
  const deadWorker = {
    terminated: false,
    onmessage: null,
    onerror: null,
    postMessage() {},
    terminate() {
      this.terminated = true;
    },
  };
  const c0 = new WorkerClient(deadWorker, null);
  c0.terminate();
  const c1 = {
    ready: true,
    draining: false,
    inFlightCount: 0,
    terminated: false,
    registered: [],
    async call(payload) {
      if (payload.op === 'register_local_file') this.registered.push(payload.vurl);
      return null;
    },
    terminate() {
      this.terminated = true;
    },
  };
  const pool = new CogzillaWorkerPool({ clients: [c0, c1] });
  await pool.registerLocalFile('local://ok.tif', new Blob([new Uint8Array([1, 2])]));
  assert.deepEqual(c1.registered, ['local://ok.tif']);

  await assert.rejects(c0.call({ op: 'ping' }), /Worker terminated/);
  await assert.rejects(
    pool.renderTile('local://ok.tif', 0, 0, 0, { kind: 'cog', optsJson: '{}', handles: [null, null] }),
    /No ready workers available/,
  );

  pool.terminate();
});

test('recurring post-init crashes stop at per-slot retry budget instead of respawning forever', async () => {
  let spawned = 0;
  const workers = [];
  function makeWorker() {
    const w = {
      id: spawned++,
      terminated: false,
      onmessage: null,
      onerror: null,
      postMessage(msg) {
        if (this.terminated) return;
        queueMicrotask(() => {
          if (this.terminated) return;
          if (msg.op === 'init') {
            this.onmessage?.({ data: { id: msg.id, ok: true, result: null } });
          }
        });
      },
      terminate() {
        this.terminated = true;
      },
    };
    workers.push(w);
    return w;
  }

  const clients = [];
  const pool = new CogzillaWorkerPool({
    clients,
    createClient: (onCrash) => new WorkerClient(makeWorker(), null, onCrash),
  });
  clients.push(pool._spawnClient(0));
  await pool._initAndSyncClient(clients[0], 0);
  assert.equal(spawned, 1);

  for (let i = 0; i < 5; i++) {
    const cur = workers[workers.length - 1];
    cur.onerror?.({ message: `crash #${i}` });
    await new Promise((r) => setTimeout(r, 120));
  }
  assert.equal(spawned, 4, 'must cap automatic respawns at 3 replacements per slot');
  assert.equal(pool.readyCount, 0, 'exhausted slot must stay cleanly retired');

  pool.terminate();
});

test('stateEpoch loop catches options compiled mid-replay and clearCaches invalidates handles', async () => {
  let nextHandle = 100;
  let releaseReplayA;
  const replayAGate = new Promise((r) => {
    releaseReplayA = r;
  });

  const c0 = {
    ready: true,
    draining: false,
    inFlightCount: 0,
    terminated: false,
    async call(payload) {
      if (payload.op === 'compile_options') return nextHandle++;
      return null;
    },
    terminate() {
      this.terminated = true;
    },
  };
  const c1 = {
    ready: false,
    draining: false,
    inFlightCount: 0,
    terminated: false,
    compiled: [],
    async call(payload) {
      if (payload.op === 'init') return null;
      if (payload.op === 'compile_options') {
        if (payload.optsJson === '{"a":1}') await replayAGate;
        this.compiled.push(payload.optsJson);
        return nextHandle++;
      }
      return null;
    },
    terminate() {
      this.terminated = true;
    },
  };

  const pool = new CogzillaWorkerPool({ clients: [c0, c1] });
  const hA = await pool.compileOptions('cog', '{"a":1}');
  const init1 = pool._initAndSyncClient(c1, 1);
  await new Promise((r) => setTimeout(r, 5));
  const hB = await pool.compileOptions('cog', '{"b":2}');
  releaseReplayA();
  await init1;

  assert.ok(hA.handles[1] != null, 'c1 must have hA');
  assert.ok(hB.handles[1] != null, 'c1 must have hB compiled mid-replay');

  await pool.clearCaches();
  assert.deepEqual(hB.handles, [null, null]);

  pool.terminate();
});

test('compileOptions rejects if only compiled worker is draining when peer crashes', async () => {
  let resolvePeerCompile;
  const peerCompileStarted = new Promise((r) => {
    resolvePeerCompile = r;
  });
  let finishProbe;
  function makeClient(i) {
    const worker = {
      onmessage: null,
      onerror: null,
      terminate() {},
      postMessage(m) {
        const reply = (result) =>
          queueMicrotask(() => this.onmessage?.({ data: { id: m.id, ok: true, result } }));
        if (m.op === 'compile_options' && i === 1) {
          resolvePeerCompile();
          return;
        }
        if (m.op === 'cache_stats') {
          finishProbe = () => reply({ memory_bytes: 0 });
          return;
        }
        reply(41);
      },
    };
    const client = new WorkerClient(worker, null);
    client.ready = true;
    return client;
  }
  const clients = [makeClient(0), makeClient(1)];
  const pool = new CogzillaWorkerPool({ clients });
  const compiling = pool.compileOptions('cog', '{}');
  await peerCompileStarted;
  const recycling = pool.recycleIdleHighWaterWorkers();
  assert.equal(clients[0].draining, true);
  clients[1].worker.onerror({ message: 'peer crashed' });
  await assert.rejects(compiling, /No ready workers remained/);
  finishProbe();
  await recycling;
  pool.terminate();
});

test('setZarrLatestTtlMs broadcasts to ready workers and reconciles onto late/replaced workers (#1819)', async () => {
  let spawnCount = 0;
  const workerLogs = [];

  function makeWorker() {
    const id = spawnCount++;
    const log = [];
    workerLogs.push(log);
    return {
      id,
      terminated: false,
      onmessage: null,
      onerror: null,
      postMessage(msg) {
        if (this.terminated) return;
        log.push(msg);
        queueMicrotask(() => {
          if (this.terminated) return;
          this.onmessage?.({ data: { id: msg.id, ok: true, result: null } });
        });
      },
      terminate() {
        this.terminated = true;
      },
    };
  }

  const clients = [];
  const pool = new CogzillaWorkerPool({
    clients,
    createClient: (onCrash) => new WorkerClient(makeWorker(), null, onCrash),
  });
  clients.push(pool._spawnClient(0), pool._spawnClient(1));

  // Only worker 0 is ready initially
  await pool._initAndSyncClient(clients[0], 0);
  await pool.setZarrLatestTtlMs(0);

  assert.ok(
    workerLogs[0].some((m) => m.op === 'set_zarr_latest_ttl_ms' && m.ms === 0),
    'ready worker 0 must receive broadcast set_zarr_latest_ttl_ms(0)',
  );

  // Worker 1 initializes after setZarrLatestTtlMs(0) -> must reconcile via init + _syncWorkerState
  await pool._initAndSyncClient(clients[1], 1);
  assert.equal(workerLogs[1][0].op, 'init');
  assert.equal(workerLogs[1][0].zarrLatestTtlMs, 0);
  assert.ok(
    workerLogs[1].some((m) => m.op === 'set_zarr_latest_ttl_ms' && m.ms === 0),
    'late-initializing worker 1 must reconcile set_zarr_latest_ttl_ms(0)',
  );

  // Update TTL to 5000ms and crash worker 0 -> replacement must reconcile 5000ms
  await pool.setZarrLatestTtlMs(5000);
  assert.equal(
    workerLogs[0].filter((m) => m.op === 'set_zarr_latest_ttl_ms').at(-1).ms,
    5000,
  );
  assert.equal(
    workerLogs[1].filter((m) => m.op === 'set_zarr_latest_ttl_ms').at(-1).ms,
    5000,
  );

  pool.clients[0].worker.onerror({ message: 'simulated crash' });
  for (let i = 0; i < 20 && (spawnCount < 3 || pool.readyCount < 2); i++) {
    await new Promise((r) => setTimeout(r, 5));
  }
  assert.equal(spawnCount, 3);
  assert.equal(pool.readyCount, 2);
  assert.equal(workerLogs[2][0].zarrLatestTtlMs, 5000);
  assert.ok(
    workerLogs[2].some((m) => m.op === 'set_zarr_latest_ttl_ms' && m.ms === 5000),
    'replacement worker must reconcile current zarrLatestTtlMs',
  );

  await assert.rejects(pool.setZarrLatestTtlMs(-1), RangeError);
  await assert.rejects(pool.setZarrLatestTtlMs(Number.NaN), RangeError);

  pool.terminate();
});

test('openZarr and renderTile with dynamic latest selector invalidate SharedFetchPool prefix on TTL expiry (#1819)', async () => {
  assert.equal(hasDynamicLatestSelector('["time=latest"]'), true);
  assert.equal(hasDynamicLatestSelector('["init_time = LATEST"]'), true);
  assert.equal(hasDynamicLatestSelector('["time=2025-01-01"]'), false);
  assert.equal(hasDynamicLatestSelector('[]'), false);

  let clock = 10_000;
  let originGen = 1;
  let originCalls = 0;
  const fetchPool = new SharedFetchPool({
    now: () => clock,
    baseFetch: async (url) => {
      originCalls += 1;
      // Intentionally omit Cache-Control to simulate origins that do not send max-age=0
      return new Response(JSON.stringify({ url, gen: originGen }), { status: 200 });
    },
  });

  const makeClient = () => ({
    ready: true,
    draining: false,
    inFlightCount: 0,
    _terminated: false,
    callWithId(payload) {
      return { id: 1, promise: this.call(payload) };
    },
    cancelRender() {},
    async call(payload) {
      if (payload.op === 'set_zarr_latest_ttl_ms') return null;
      if (payload.op === 'compile_options') return 1;
      if (payload.op === 'open_zarr') {
        const resp = await fetchPool.fetch(`${payload.url}/.zmetadata`);
        return resp.json();
      }
      if (payload.op === 'render_tile') {
        const resp = await fetchPool.fetch(`${payload.url}/.zmetadata`);
        const meta = await resp.json();
        return new Uint8Array([meta.gen]).buffer;
      }
      return null;
    },
    terminate() {
      this._terminated = true;
    },
  });

  const pool = new CogzillaWorkerPool({
    clients: [makeClient()],
    fetchPool,
    now: () => clock,
  });

  // Seed an unrelated URL in SharedFetchPool to verify prefix invalidation is scoped
  await fetchPool.fetch('https://cdn.example/other.zarr/.zmetadata');
  assert.equal(originCalls, 1);

  // Gen 1 openZarr with time=latest
  const m1 = await pool.openZarr('https://cdn.example/live.zarr', 'temp', '["time=latest"]');
  assert.equal(m1.gen, 1);
  assert.equal(originCalls, 2);

  // Roll over origin to Gen 2: with default 60s TTL, within TTL window it reuses cache
  originGen = 2;
  clock += 10_000;
  const m2 = await pool.openZarr('https://cdn.example/live.zarr', 'temp', '["time=latest"]');
  assert.equal(m2.gen, 1, 'within TTL window, SharedFetchPool entry is reused');

  // After TTL expires (>= 60s), openZarr invalidates live.zarr/ prefix and sees Gen 2
  clock += 50_000;
  const m3 = await pool.openZarr('https://cdn.example/live.zarr', 'temp', '["time=latest"]');
  assert.equal(m3.gen, 2, 'after TTL expiry, openZarr must see rolled-over Gen 2 metadata');

  // Unrelated store must still be cached in SharedFetchPool
  const callsBeforeOther = originCalls;
  await fetchPool.fetch('https://cdn.example/other.zarr/.zmetadata');
  assert.equal(originCalls, callsBeforeOther, 'unrelated store must remain cached');

  // With setZarrLatestTtlMs(0), renderTile with a dynamic Zarr handle invalidates on every rollover
  await pool.setZarrLatestTtlMs(0);
  const handle = await pool.compileOptions(
    'zarr',
    JSON.stringify({ variable: 'temp', sel: ['time=latest'] }),
  );
  originGen = 3;
  const tile3 = new Uint8Array(await pool.renderTile('https://cdn.example/live.zarr', 0, 0, 0, handle));
  assert.equal(tile3[0], 3, 'renderTile with dynamic latest handle and TTL=0 must see Gen 3');

  // Non-dynamic selector does NOT invalidate cached metadata
  originGen = 4;
  const mStatic = await pool.openZarr('https://cdn.example/live.zarr', 'temp', '["time=2025-01-01"]');
  assert.equal(mStatic.gen, 3, 'non-dynamic selector must reuse cached metadata');

  pool.terminate();
});
