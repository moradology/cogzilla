import test from 'node:test';
import assert from 'node:assert/strict';

import { SharedFetchPool, parseExplicitRange } from './shared-fetch-pool.js';
import { CogzillaWorkerPool, WorkerClient } from './worker-pool.js';

const HEADER_BYTES = 131_072;
const FILE_BYTES = 262_144;
const COG_URL = 'https://origin.example/demo.tif';

function createCountingOrigin({ fileBytes = FILE_BYTES, etag = '"v1"', gate = null } = {}) {
  const payload = new Uint8Array(fileBytes);
  for (let i = 0; i < fileBytes; i++) payload[i] = i & 0xff;

  const log = { gets: 0, wireBytes: 0, ranges: [] };

  const baseFetch = async (url, init = {}) => {
    log.gets += 1;
    const headers = new Headers(init.headers);
    const rangeHeader = headers.get('range');
    log.ranges.push(rangeHeader);
    if (gate) {
      await gate();
    }
    const parsed = parseExplicitRange(rangeHeader);
    if (parsed) {
      const end = Math.min(parsed.end, payload.byteLength - 1);
      const slice = payload.subarray(parsed.start, end + 1);
      log.wireBytes += slice.byteLength;
      return new Response(new Uint8Array(slice), {
        status: 206,
        headers: {
          'content-range': `bytes ${parsed.start}-${end}/${payload.byteLength}`,
          'content-length': String(slice.byteLength),
          etag,
        },
      });
    }
    log.wireBytes += payload.byteLength;
    return new Response(new Uint8Array(payload), {
      status: 200,
      headers: {
        'content-length': String(payload.byteLength),
        etag,
      },
    });
  };

  return { baseFetch, log };
}

/**
 * Minimal in-process mock Web Worker mirroring `examples/wasm-demo/worker.js` and
 * `crates/cogzilla-wasm/src/store.rs` telemetry accounting:
 * - Every miss routes through `proxy_fetch` when `useSharedFetch` is true, or `directFetch`
 *   otherwise, and adds the received response payload bytes to worker `remote_bytes_fetched`.
 * - `clear_caches` resets worker counters to 0 (matching `browser_bindings::clear_caches()`).
 */
class MockWorker {
  constructor({ useSharedFetch, directFetch = null, memoryBytes = 4 * 1024 * 1024 }) {
    this.useSharedFetch = useSharedFetch;
    this.directFetch = directFetch;
    this.memoryBytes = memoryBytes;
    this.onmessage = null;
    this.onerror = null;
    this._terminated = false;
    this._nextFetchId = 1;
    this._pendingFetches = new Map();
    this._resetStats();
  }

  _resetStats() {
    this._stats = {
      tiles_rendered: 0,
      cache_hits: 0,
      cache_misses: 0,
      remote_bytes_fetched: 0,
      memory_bytes: this.memoryBytes,
    };
  }

  _proxyFetch(url, range) {
    const fetchId = this._nextFetchId++;
    return new Promise((resolve, reject) => {
      this._pendingFetches.set(fetchId, { resolve, reject });
      queueMicrotask(() => {
        if (this._terminated) return;
        this.onmessage?.({
          data: {
            type: 'proxy_fetch',
            fetchId,
            url,
            method: 'GET',
            headers: range ? { Range: range } : {},
          },
        });
      });
    });
  }

  async _fetchRange(url, range) {
    if (this.useSharedFetch) {
      const resp = await this._proxyFetch(url, range);
      return resp.body.byteLength;
    }
    const resp = await this.directFetch(url, {
      method: 'GET',
      headers: range ? { Range: range } : {},
    });
    const buf = await resp.arrayBuffer();
    return buf.byteLength;
  }

  postMessage(msg) {
    if (this._terminated) return;
    if (msg.type === 'proxy_fetch_response') {
      const pending = this._pendingFetches.get(msg.fetchId);
      if (!pending) return;
      this._pendingFetches.delete(msg.fetchId);
      if (msg.ok) pending.resolve(msg);
      else pending.reject(new Error(msg.error || 'proxy fetch failed'));
      return;
    }

    const { id, op } = msg;
    const reply = (ok, payload) => {
      queueMicrotask(() => {
        if (this._terminated) return;
        this.onmessage?.({
          data: ok ? { id, ok: true, result: payload } : { id, ok: false, error: payload },
        });
      });
    };

    if (op === 'cache_stats') {
      reply(true, { ...this._stats });
      return;
    }
    if (op === 'clear_caches') {
      this._resetStats();
      reply(true, null);
      return;
    }
    if (op === 'record_worker_hit') {
      this._stats.cache_hits += msg.hits ?? 1;
      this._stats.tiles_rendered += msg.tiles ?? 0;
      reply(true, null);
      return;
    }
    if (op === 'open_cog') {
      const range = msg.range ?? `bytes=0-${HEADER_BYTES - 1}`;
      this._stats.cache_misses += 1;
      this._fetchRange(msg.url, range).then(
        (byteLength) => {
          this._stats.remote_bytes_fetched += byteLength;
          reply(true, { byteLength });
        },
        (err) => reply(false, err instanceof Error ? err.message : String(err)),
      );
      return;
    }
    reply(false, `Unsupported mock op: ${op}`);
  }

  terminate() {
    this._terminated = true;
    for (const { reject } of this._pendingFetches.values()) {
      reject(new Error('Worker terminated'));
    }
    this._pendingFetches.clear();
  }
}

function createTestPool({ size = 2, sharedFetch = true, baseFetch }) {
  const fetchPool = sharedFetch
    ? new SharedFetchPool({ baseFetch, preflightGate: false })
    : null;
  const clients = [];
  for (let i = 0; i < size; i++) {
    const worker = new MockWorker({
      useSharedFetch: sharedFetch,
      directFetch: sharedFetch ? null : baseFetch,
    });
    const client = new WorkerClient(worker, fetchPool);
    client.ready = true;
    clients.push(client);
  }
  const pool = new CogzillaWorkerPool({
    clients,
    workerUrl: 'mock://worker.js',
    jsUrl: 'mock://cogzilla.js',
    compiled: null,
    blockCacheBytes: 32 * 1024 * 1024,
    compressedRangeCacheBytes: 0,
    fetchPool,
  });
  return { pool, fetchPool };
}

test('sequential broker exact hit does not double-count origin bytes or hide SharedFetchPool hits (#1890)', async () => {
  const { baseFetch, log } = createCountingOrigin();
  const { pool } = createTestPool({ size: 2, sharedFetch: true, baseFetch });

  try {
    // Worker 0 opens COG -> cold origin GET of 131,072 bytes.
    await pool.clients[0].call({ op: 'open_cog', url: COG_URL });
    assert.equal(log.gets, 1);
    assert.equal(log.wireBytes, HEADER_BYTES);

    const afterFirst = await pool.cacheStats();
    assert.equal(afterFirst.remote_bytes_fetched, HEADER_BYTES);
    assert.equal(afterFirst.cache_hits, 0);
    assert.equal(afterFirst.cache_misses, 1);
    assert.equal(afterFirst.worker_cache_hits, 0);
    assert.equal(afterFirst.worker_cache_misses, 1);
    assert.equal(afterFirst.worker_bytes_received, HEADER_BYTES);
    assert.equal(afterFirst.shared_fetch.originDispatches, 1);
    assert.equal(afterFirst.shared_fetch.cacheHits, 0);
    assert.equal(afterFirst.shared_fetch.bytesSaved, 0);

    // Worker 1 opens the same COG -> served by SharedFetchPool exact hit (0 origin GETs).
    await pool.clients[1].call({ op: 'open_cog', url: COG_URL });
    assert.equal(log.gets, 1);
    assert.equal(log.wireBytes, HEADER_BYTES);

    const afterSecond = await pool.cacheStats();
    assert.equal(afterSecond.remote_bytes_fetched, log.wireBytes);
    assert.equal(afterSecond.remote_bytes_fetched, HEADER_BYTES);
    assert.equal(afterSecond.cache_hits, 1);
    assert.equal(afterSecond.cache_misses, 1);
    assert.equal(afterSecond.worker_cache_hits, 0);
    assert.equal(afterSecond.worker_cache_misses, 2);
    assert.equal(afterSecond.worker_bytes_received, HEADER_BYTES * 2);
    assert.equal(afterSecond.shared_fetch.cacheHitsExact, 1);
    assert.equal(afterSecond.shared_fetch.cacheHitsSubrange, 0);
    assert.equal(afterSecond.shared_fetch.inFlightDedupHits, 0);
    assert.equal(afterSecond.shared_fetch.cacheHits, 1);
    assert.equal(afterSecond.shared_fetch.bytesServedFromCache, HEADER_BYTES);
    assert.equal(afterSecond.shared_fetch.bytesSaved, HEADER_BYTES);
    assert.equal(afterSecond.shared_fetch.originDispatches, 1);
  } finally {
    pool.terminate();
  }
});

test('broker sub-range hit subtracts served slice bytes and counts as a cache hit', async () => {
  const { baseFetch, log } = createCountingOrigin();
  const { pool } = createTestPool({ size: 2, sharedFetch: true, baseFetch });

  try {
    await pool.clients[0].call({ op: 'open_cog', url: COG_URL, range: 'bytes=0-131071' });
    await pool.clients[1].call({ op: 'open_cog', url: COG_URL, range: 'bytes=0-65535' });

    assert.equal(log.gets, 1);
    assert.equal(log.wireBytes, HEADER_BYTES);

    const stats = await pool.cacheStats();
    assert.equal(stats.remote_bytes_fetched, HEADER_BYTES);
    assert.equal(stats.cache_hits, 1);
    assert.equal(stats.cache_misses, 1);
    assert.equal(stats.worker_bytes_received, HEADER_BYTES + 65_536);
    assert.equal(stats.shared_fetch.cacheHitsSubrange, 1);
    assert.equal(stats.shared_fetch.bytesServedFromCache, 65_536);
  } finally {
    pool.terminate();
  }
});

test('concurrent in-flight dedup counts one origin fetch and one broker hit', async () => {
  let releaseOrigin;
  const originGate = new Promise((resolve) => {
    releaseOrigin = resolve;
  });
  const { baseFetch, log } = createCountingOrigin({ gate: () => originGate });
  const { pool } = createTestPool({ size: 2, sharedFetch: true, baseFetch });

  try {
    const p0 = pool.clients[0].call({ op: 'open_cog', url: COG_URL });
    const p1 = pool.clients[1].call({ op: 'open_cog', url: COG_URL });

    // Wait a tick so both workers dispatch proxy_fetch before releasing the origin.
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(log.gets, 1);
    releaseOrigin();

    await Promise.all([p0, p1]);
    assert.equal(log.gets, 1);
    assert.equal(log.wireBytes, HEADER_BYTES);

    const stats = await pool.cacheStats();
    assert.equal(stats.remote_bytes_fetched, log.wireBytes);
    assert.equal(stats.remote_bytes_fetched, HEADER_BYTES);
    assert.equal(stats.cache_hits, 1);
    assert.equal(stats.cache_misses, 1);
    assert.equal(stats.worker_cache_hits, 0);
    assert.equal(stats.worker_cache_misses, 2);
    assert.equal(stats.worker_bytes_received, HEADER_BYTES * 2);
    assert.equal(stats.shared_fetch.inFlightDedupHits, 1);
    assert.equal(stats.shared_fetch.bytesSavedByDedup, HEADER_BYTES);
    assert.equal(stats.shared_fetch.bytesSaved, HEADER_BYTES);
    assert.equal(stats.shared_fetch.originDispatches, 1);
  } finally {
    pool.terminate();
  }
});

test('sharedFetch: false sums worker telemetry directly with shared_fetch: null', async () => {
  const { baseFetch, log } = createCountingOrigin();
  const { pool } = createTestPool({ size: 2, sharedFetch: false, baseFetch });

  try {
    await pool.clients[0].call({ op: 'open_cog', url: COG_URL });
    await pool.clients[1].call({ op: 'open_cog', url: COG_URL });
    await pool.clients[0].call({ op: 'record_worker_hit', hits: 3, tiles: 2 });

    assert.equal(log.gets, 2);
    assert.equal(log.wireBytes, HEADER_BYTES * 2);

    const stats = await pool.cacheStats();
    assert.equal(stats.tiles_rendered, 2);
    assert.equal(stats.remote_bytes_fetched, HEADER_BYTES * 2);
    assert.equal(stats.cache_hits, 3);
    assert.equal(stats.cache_misses, 2);
    assert.equal(stats.worker_cache_hits, 3);
    assert.equal(stats.worker_cache_misses, 2);
    assert.equal(stats.worker_bytes_received, HEADER_BYTES * 2);
    assert.equal(stats.shared_fetch, null);
  } finally {
    pool.terminate();
  }
});

test('clearCaches() resets both worker and broker telemetry deltas cleanly', async () => {
  const { baseFetch, log } = createCountingOrigin();
  const { pool } = createTestPool({ size: 2, sharedFetch: true, baseFetch });

  try {
    await pool.clients[0].call({ op: 'open_cog', url: COG_URL });
    await pool.clients[1].call({ op: 'open_cog', url: COG_URL });

    const beforeClear = await pool.cacheStats();
    assert.equal(beforeClear.remote_bytes_fetched, HEADER_BYTES);
    assert.equal(beforeClear.cache_hits, 1);
    assert.equal(beforeClear.cache_misses, 1);

    await pool.clearCaches();

    const afterClear = await pool.cacheStats();
    assert.equal(afterClear.tiles_rendered, 0);
    assert.equal(afterClear.remote_bytes_fetched, 0);
    assert.equal(afterClear.cache_hits, 0);
    assert.equal(afterClear.cache_misses, 0);
    assert.equal(afterClear.worker_cache_hits, 0);
    assert.equal(afterClear.worker_cache_misses, 0);
    assert.equal(afterClear.worker_bytes_received, 0);
    assert.equal(afterClear.shared_fetch.cacheHits, 0);
    assert.equal(afterClear.shared_fetch.cacheHitsExact, 0);
    assert.equal(afterClear.shared_fetch.bytesServedFromCache, 0);
    assert.equal(afterClear.shared_fetch.bytesSaved, 0);
    assert.equal(afterClear.shared_fetch.originDispatches, 0);
    assert.equal(afterClear.shared_fetch.cachedSpans, 0);
    assert.equal(afterClear.shared_fetch.usedBytes, 0);

    // Subsequent requests after clearCaches() report fresh post-clear totals.
    await pool.clients[0].call({ op: 'open_cog', url: COG_URL });
    await pool.clients[1].call({ op: 'open_cog', url: COG_URL });
    assert.equal(log.gets, 2);

    const afterReopen = await pool.cacheStats();
    assert.equal(afterReopen.remote_bytes_fetched, HEADER_BYTES);
    assert.equal(afterReopen.cache_hits, 1);
    assert.equal(afterReopen.cache_misses, 1);
    assert.equal(afterReopen.shared_fetch.originDispatches, 1);
    assert.equal(afterReopen.shared_fetch.cacheHitsExact, 1);
  } finally {
    pool.terminate();
  }
});

test('a worker invalidation detaches in-flight fetches shared with other workers (#3513)', async () => {
  const settle = [];
  const fetchPool = new SharedFetchPool({
    baseFetch: () => new Promise((resolve) => {
      settle.push((body) => resolve(new Response(body, {
        status: 206, headers: { 'content-range': 'bytes 0-1/8' },
      })));
    }),
  });
  const replies = new Map();
  const worker = (name) => {
    const w = { postMessage: (msg) => replies.set(name + msg.fetchId, Buffer.from(msg.body).toString()) };
    new WorkerClient(w, fetchPool);
    return w;
  };
  const [a, b] = [worker('a'), worker('b')];
  const read = (w, fetchId) => w.onmessage({
    data: { type: 'proxy_fetch', fetchId, url: COG_URL, method: 'GET', headers: { Range: 'bytes=0-1' } },
  });
  read(a, 1);
  read(b, 1);
  a.onmessage({ data: { type: 'proxy_fetch_invalidate', scope: 'url', url: COG_URL } });
  read(a, 2);
  read(b, 2);
  assert.equal(settle.length, 2);
  settle[0]('v1');
  settle[1]('v2');
  while (replies.size < 4) await new Promise(setImmediate);
  assert.deepEqual(Object.fromEntries(replies), { a1: 'v1', b1: 'v1', a2: 'v2', b2: 'v2' });
});
