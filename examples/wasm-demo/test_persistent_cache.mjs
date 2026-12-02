import test from 'node:test';
import assert from 'node:assert/strict';
import {
  PersistentRangeCache,
  SimulatedIdbBackend,
  makePersistentKey,
  normalizeRangeKey,
  extractValidator,
  isNoStore,
  wrapFetchWithPersistentCache,
} from './persistent-cache.js';

test('key helpers normalize range headers and extract validators', () => {
  assert.equal(normalizeRangeKey('  BYTES=0-1023 '), 'bytes=0-1023');
  assert.equal(normalizeRangeKey(null), 'full');
  assert.equal(
    makePersistentKey('https://ex.com/a.tif', 'etag:"v1"', 'bytes=0-15'),
    'https://ex.com/a.tif\0etag:"v1"\0bytes=0-15',
  );
  assert.equal(
    extractValidator(new Headers({ ETag: '"abc"', 'Last-Modified': 'Mon, 01 Jan 2025 00:00:00 GMT' })),
    'etag:"abc"',
  );
  assert.equal(
    extractValidator(new Headers({ 'Last-Modified': 'Mon, 01 Jan 2025 00:00:00 GMT' })),
    'lm:Mon, 01 Jan 2025 00:00:00 GMT',
  );
  assert.equal(isNoStore(new Headers({ 'Cache-Control': 'private, no-store' })), true);
  assert.equal(isNoStore(new Headers({ 'Cache-Control': 'public, max-age=3600' })), false);
});

test('cold store survives simulated page reload via hydrate()', async () => {
  const backend = new SimulatedIdbBackend();
  const session1 = new PersistentRangeCache({ backend });
  const payload = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);

  const stored = await session1.put({
    datasetId: 'https://cdn.example/scene.tif',
    version: 'etag:"v1"',
    rangeKey: 'bytes=0-7',
    bytes: payload,
    status: 206,
    contentRange: 'bytes 0-7/100',
    etag: '"v1"',
  });
  assert.equal(stored, true);

  // New cache instance simulates a fresh page reload over the same IndexedDB store
  const session2 = new PersistentRangeCache({ backend });
  const hit = await session2.get('https://cdn.example/scene.tif', 'bytes=0-7');
  assert.ok(hit);
  assert.deepEqual(Array.from(hit.bytes), Array.from(payload));
  assert.equal(hit.contentRange, 'bytes 0-7/100');
  assert.equal(session2.stats().hits, 1);
  assert.equal(session2.stats().bytesServedFromCache, 8);
});

test('version/ETag change invalidates stale entries for that dataset only', async () => {
  const backend = new SimulatedIdbBackend();
  const cache = new PersistentRangeCache({ backend });

  await cache.put({
    datasetId: 'https://cdn.example/a.tif',
    version: 'etag:"v1"',
    rangeKey: 'bytes=0-3',
    bytes: new Uint8Array([10, 20, 30, 40]),
  });
  await cache.put({
    datasetId: 'https://cdn.example/b.tif',
    version: 'etag:"b1"',
    rangeKey: 'bytes=0-3',
    bytes: new Uint8Array([99, 98, 97, 96]),
  });

  // Dataset A updates to v2 -> v1 invalidated, dataset B untouched
  await cache.put({
    datasetId: 'https://cdn.example/a.tif',
    version: 'etag:"v2"',
    rangeKey: 'bytes=0-3',
    bytes: new Uint8Array([11, 22, 33, 44]),
  });

  assert.equal(await cache.get('https://cdn.example/a.tif', 'bytes=0-3', 'etag:"v1"'), null);
  const aV2 = await cache.get('https://cdn.example/a.tif', 'bytes=0-3');
  assert.deepEqual(Array.from(aV2.bytes), [11, 22, 33, 44]);
  const bHit = await cache.get('https://cdn.example/b.tif', 'bytes=0-3');
  assert.deepEqual(Array.from(bHit.bytes), [99, 98, 97, 96]);
  assert.equal(cache.stats().invalidations, 1);
});

test('byte-bounded LRU eviction enforces maxBytes and keeps hot entries', async () => {
  const backend = new SimulatedIdbBackend();
  const cache = new PersistentRangeCache({ backend, maxBytes: 100 });

  await cache.put({ datasetId: 'u', version: 'v1', rangeKey: 'r1', bytes: new Uint8Array(40) });
  await cache.put({ datasetId: 'u', version: 'v1', rangeKey: 'r2', bytes: new Uint8Array(40) });
  // Touch r1 so r2 becomes LRU
  assert.ok(await cache.get('u', 'r1'));

  // Insert 40B -> must evict r2 (not r1) to fit within 100B
  await cache.put({ datasetId: 'u', version: 'v1', rangeKey: 'r3', bytes: new Uint8Array(40) });

  assert.ok(await cache.get('u', 'r1'));
  assert.equal(await cache.get('u', 'r2'), null);
  assert.ok(await cache.get('u', 'r3'));
  assert.equal(cache.stats().usedBytes, 80);
  assert.equal(cache.stats().evictions, 1);
});

test('QuotaExceededError evicts and retries or degrades gracefully without throwing', async () => {
  const backend = new SimulatedIdbBackend({ quotaBytes: 60 });
  const cache = new PersistentRangeCache({ backend, maxBytes: 1000 });

  assert.equal(
    await cache.put({ datasetId: 'u', version: 'v1', rangeKey: 'r1', bytes: new Uint8Array(30) }),
    true,
  );
  assert.equal(
    await cache.put({ datasetId: 'u', version: 'v1', rangeKey: 'r2', bytes: new Uint8Array(30) }),
    true,
  );
  // Exceeds backend quota (60B) -> evicts half (r1) and succeeds on retry
  assert.equal(
    await cache.put({ datasetId: 'u', version: 'v1', rangeKey: 'r3', bytes: new Uint8Array(30) }),
    true,
  );
  assert.equal(cache.stats().quotaErrors, 1);
  assert.ok(await cache.get('u', 'r3'));

  // Entry larger than total backend quota -> degrades cleanly (returns false, never throws)
  assert.equal(
    await cache.put({ datasetId: 'u', version: 'v1', rangeKey: 'huge', bytes: new Uint8Array(80) }),
    false,
  );
});

test('unavailable IndexedDB degrades cleanly to pass-through', async () => {
  const backend = new SimulatedIdbBackend({ failOpen: true });
  const cache = new PersistentRangeCache({ backend });
  assert.equal(
    await cache.put({ datasetId: 'u', version: 'v1', rangeKey: 'r1', bytes: new Uint8Array(16) }),
    false,
  );
  assert.equal(await cache.get('u', 'r1'), null);
});

test('wrapFetchWithPersistentCache caches versioned GETs and bypasses no-store', async () => {
  const backend = new SimulatedIdbBackend();
  const cache = new PersistentRangeCache({ backend });
  let originCalls = 0;

  const baseFetch = async (url, init) => {
    originCalls += 1;
    const isNoStoreUrl = String(url).includes('nostore');
    return new Response(new Uint8Array([7, 8, 9, 10]), {
      status: 206,
      headers: {
        ETag: '"e1"',
        'Content-Range': 'bytes 0-3/100',
        ...(isNoStoreUrl ? { 'Cache-Control': 'no-store' } : {}),
      },
    });
  };

  const cachedFetch = wrapFetchWithPersistentCache(cache, baseFetch);

  // First call misses origin and stores
  const r1 = await cachedFetch('https://cdn.example/tile.tif', { headers: { Range: 'bytes=0-3' } });
  assert.deepEqual(Array.from(new Uint8Array(await r1.arrayBuffer())), [7, 8, 9, 10]);
  assert.equal(originCalls, 1);

  // Second call hits persistent cache (0 origin calls)
  const r2 = await cachedFetch('https://cdn.example/tile.tif', { headers: { Range: 'bytes=0-3' } });
  assert.deepEqual(Array.from(new Uint8Array(await r2.arrayBuffer())), [7, 8, 9, 10]);
  assert.equal(originCalls, 1);

  // Cache-Control: no-store is never cached
  await cachedFetch('https://cdn.example/nostore.tif', { headers: { Range: 'bytes=0-3' } });
  await cachedFetch('https://cdn.example/nostore.tif', { headers: { Range: 'bytes=0-3' } });
  assert.equal(originCalls, 3);
});
