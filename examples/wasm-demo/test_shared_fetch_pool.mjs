import test from 'node:test';
import assert from 'node:assert/strict';
import {
  MAX_RANGE_FALLBACK_200_BYTES,
  SharedFetchPool,
  isNonReusable,
  parseMaxAgeMs,
  parseExplicitRange,
  parseContentRange,
} from './shared-fetch-pool.js';

test('parseExplicitRange and parseContentRange parse valid headers and reject suffix ranges', () => {
  assert.deepEqual(parseExplicitRange('bytes=0-1023'), { start: 0, end: 1023 });
  assert.equal(parseExplicitRange('bytes=-512'), null);
  assert.deepEqual(parseContentRange('bytes 100-199/1000'), { start: 100, end: 199, total: 1000 });
  assert.deepEqual(parseContentRange('bytes 0-9/*'), { start: 0, end: 9, total: null });
});

test('canceling one consumer preserves shared in-flight fetch; canceling final consumer aborts it', async () => {
  let originCalls = 0;
  let originAborts = 0;
  let resolveOrigin;

  const baseFetch = (_url, init) =>
    new Promise((resolve, reject) => {
      originCalls += 1;
      init.signal.addEventListener('abort', () => {
        originAborts += 1;
        const err = new Error('aborted');
        err.name = 'AbortError';
        reject(err);
      });
      resolveOrigin = () =>
        resolve(
          new Response(new Uint8Array([1, 2, 3, 4]), {
            status: 206,
            headers: { 'Content-Range': 'bytes 0-3/100', ETag: '"v1"' },
          }),
        );
    });

  const pool = new SharedFetchPool({ baseFetch });

  // Case 1: 2 consumers share 1 fetch; consumer 1 cancels -> fetch stays alive for consumer 2
  const ac1 = new AbortController();
  const ac2 = new AbortController();
  const p1 = pool.fetch('https://cdn.example/a.tif', {
    headers: { Range: 'bytes=0-3' },
    signal: ac1.signal,
  });
  const p2 = pool.fetch('https://cdn.example/a.tif', {
    headers: { Range: 'bytes=0-3' },
    signal: ac2.signal,
  });

  ac1.abort();
  await assert.rejects(p1, { name: 'AbortError' });
  assert.equal(originAborts, 0, 'shared fetch must NOT abort while consumer 2 is still active');
  assert.equal(pool.stats().sharedFetchesPreserved, 1);

  resolveOrigin();
  const resp2 = await p2;
  assert.deepEqual(Array.from(new Uint8Array(await resp2.arrayBuffer())), [1, 2, 3, 4]);
  assert.equal(originCalls, 1);

  // Case 2: 2 consumers share 1 fetch; BOTH cancel -> underlying fetch aborts immediately
  const ac3 = new AbortController();
  const ac4 = new AbortController();
  const p3 = pool.fetch('https://cdn.example/a.tif', {
    headers: { Range: 'bytes=10-13' },
    signal: ac3.signal,
  });
  const p4 = pool.fetch('https://cdn.example/a.tif', {
    headers: { Range: 'bytes=10-13' },
    signal: ac4.signal,
  });

  ac3.abort();
  await assert.rejects(p3, { name: 'AbortError' });
  assert.equal(originAborts, 0);

  ac4.abort();
  await assert.rejects(p4, { name: 'AbortError' });
  assert.equal(originAborts, 1, 'origin fetch must abort once final consumer cancels');
  assert.equal(pool.stats().abortedOriginFetches, 1);
});

test('queued request canceled during queueDelayMs is pruned before origin dispatch', async () => {
  let originCalls = 0;
  const baseFetch = async () => {
    originCalls += 1;
    return new Response(new Uint8Array([9, 9]), { status: 206 });
  };
  const pool = new SharedFetchPool({ baseFetch, queueDelayMs: 20 });
  const ac = new AbortController();
  const p = pool.fetch('https://cdn.example/b.tif', {
    headers: { Range: 'bytes=0-1' },
    signal: ac.signal,
  });
  ac.abort();
  await assert.rejects(p, { name: 'AbortError' });
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(originCalls, 0);
  assert.equal(pool.stats().prunedBeforeDispatch, 1);
});

test('coalesced span cached in pool serves subsequent covered sub-ranges with 0 origin GETs', async () => {
  let originCalls = 0;
  const fullData = new Uint8Array(100);
  for (let i = 0; i < 100; i++) fullData[i] = i;

  const baseFetch = async (_url, init) => {
    originCalls += 1;
    const r = parseExplicitRange(init.headers.get('range'));
    const slice = fullData.subarray(r.start, r.end + 1);
    return new Response(slice, {
      status: 206,
      headers: { 'Content-Range': `bytes ${r.start}-${r.end}/100`, ETag: '"v1"' },
    });
  };

  const pool = new SharedFetchPool({ baseFetch, maxCacheBytes: 1024 });

  // Fetch wide coalesced span [0..99]
  const wide = await pool.fetch('https://cdn.example/c.tif', { headers: { Range: 'bytes=0-99' } });
  assert.equal((await wide.arrayBuffer()).byteLength, 100);
  assert.equal(originCalls, 1);

  // Subsequent sub-range [20..29] hits cache without touching origin
  const sub = await pool.fetch('https://cdn.example/c.tif', { headers: { Range: 'bytes=20-29' } });
  assert.equal(sub.status, 206);
  assert.equal(sub.headers.get('content-range'), 'bytes 20-29/100');
  assert.deepEqual(Array.from(new Uint8Array(await sub.arrayBuffer())), [20, 21, 22, 23, 24, 25, 26, 27, 28, 29]);
  assert.equal(originCalls, 1);
  assert.equal(pool.stats().cacheHitsSubrange, 1);
});

test('byte-bounded LRU eviction enforces maxCacheBytes', async () => {
  let originCalls = 0;
  const baseFetch = async (_url, init) => {
    originCalls += 1;
    const r = parseExplicitRange(init.headers.get('range'));
    return new Response(new Uint8Array(r.end - r.start + 1), {
      status: 206,
      headers: { 'Content-Range': `bytes ${r.start}-${r.end}/500`, ETag: '"v1"' },
    });
  };
  const pool = new SharedFetchPool({ baseFetch, maxCacheBytes: 100 });

  await pool.fetch('https://cdn.example/d.tif', { headers: { Range: 'bytes=0-49' } }); // 50B
  await pool.fetch('https://cdn.example/d.tif', { headers: { Range: 'bytes=50-99' } }); // 50B
  await pool.fetch('https://cdn.example/d.tif', { headers: { Range: 'bytes=100-149' } }); // evicts 0-49

  assert.equal(pool.stats().usedBytes, 100);
  assert.equal(pool.stats().evictions, 1);
  assert.equal(originCalls, 3);
});

test('200 OK range fallback with Content-Length > 4 MiB cancels stream and is not cached', async () => {
  let originCalls = 0;
  let canceled = false;
  let pulls = 0;
  const bigLen = MAX_RANGE_FALLBACK_200_BYTES + 1024;

  const baseFetch = async () => {
    originCalls += 1;
    const stream = new ReadableStream(
      {
        pull(controller) {
          pulls += 1;
          controller.enqueue(new Uint8Array(64 * 1024));
        },
        cancel() {
          canceled = true;
        },
      },
      { highWaterMark: 0 },
    );
    return new Response(stream, {
      status: 200,
      headers: { 'Content-Length': String(bigLen) },
    });
  };

  const pool = new SharedFetchPool({ baseFetch, maxCacheBytes: 1024 * 1024 });
  const resp1 = await pool.fetch('https://cdn.example/big-200.tif', {
    headers: { Range: 'bytes=0-1023' },
  });
  assert.equal(resp1.status, 200);
  assert.equal((await resp1.arrayBuffer()).byteLength, 0);
  assert.equal(resp1.headers.get('content-length'), String(bigLen));
  assert.equal(canceled, true, 'oversized 200 stream must be canceled via Content-Length');
  assert.equal(pulls, 0, 'stream must not be pulled when Content-Length exceeds cap');
  assert.equal(pool.stats().usedBytes, 0, 'capped 200 response must not be cached');

  // A second request must hit origin again because the capped record was not cached.
  await pool.fetch('https://cdn.example/big-200.tif', {
    headers: { Range: 'bytes=0-1023' },
  });
  assert.equal(originCalls, 2);
});

test('chunked 200 OK range fallback exceeding 4 MiB cancels mid-stream and is not cached', async () => {
  let originCalls = 0;
  let canceled = false;
  let chunksProduced = 0;
  const chunkSize = 512 * 1024; // 512 KiB chunks; 9 chunks = 4.5 MiB > 4 MiB

  const baseFetch = async () => {
    originCalls += 1;
    let produced = 0;
    const stream = new ReadableStream({
      pull(controller) {
        produced += 1;
        chunksProduced += 1;
        if (produced > 32) {
          controller.close();
          return;
        }
        controller.enqueue(new Uint8Array(chunkSize));
      },
      cancel() {
        canceled = true;
      },
    });
    // No Content-Length header (chunked transfer)
    return new Response(stream, { status: 200 });
  };

  const pool = new SharedFetchPool({ baseFetch, maxCacheBytes: 8 * 1024 * 1024 });
  const resp = await pool.fetch('https://cdn.example/chunked-200.tif', {
    headers: { Range: 'bytes=0-1023' },
  });
  assert.equal(resp.status, 200);
  assert.equal((await resp.arrayBuffer()).byteLength, 0);
  assert.equal(canceled, true, 'chunked 200 stream exceeding cap must be canceled');
  assert.ok(
    chunksProduced <= 12,
    `expected stream to stop shortly after 4 MiB cap, produced ${chunksProduced} chunks`,
  );
  assert.equal(pool.stats().usedBytes, 0, 'capped chunked 200 response must not be cached');

  await pool.fetch('https://cdn.example/chunked-200.tif', {
    headers: { Range: 'bytes=0-1023' },
  });
  assert.equal(originCalls, 2);
});

test('small 200 OK range fallback within 4 MiB cap is returned intact and cached', async () => {
  let originCalls = 0;
  const payload = new Uint8Array([10, 20, 30, 40, 50, 60]);

  const baseFetch = async () => {
    originCalls += 1;
    return new Response(payload, {
      status: 200,
      headers: { 'Content-Length': String(payload.byteLength), ETag: '"small-v1"' },
    });
  };

  const pool = new SharedFetchPool({ baseFetch, maxCacheBytes: 1024 * 1024 });
  const resp1 = await pool.fetch('https://cdn.example/small-200.tif', {
    headers: { Range: 'bytes=0-5' },
  });
  assert.equal(resp1.status, 200);
  assert.deepEqual(Array.from(new Uint8Array(await resp1.arrayBuffer())), Array.from(payload));
  assert.equal(originCalls, 1);
  assert.equal(pool.stats().usedBytes, payload.byteLength);

  // Second request hits cache with 0 additional origin calls
  const resp2 = await pool.fetch('https://cdn.example/small-200.tif', {
    headers: { Range: 'bytes=0-5' },
  });
  assert.equal(resp2.status, 200);
  assert.deepEqual(Array.from(new Uint8Array(await resp2.arrayBuffer())), Array.from(payload));
  assert.equal(originCalls, 1);
  assert.equal(pool.stats().cacheHitsExact, 1);
});

test('range-ignored 200 OK for nonzero Range stores true [0..N-1] extent for subsequent sub-ranges', async () => {
  let originCalls = 0;
  const payload = Uint8Array.from({ length: 64 }, (_, i) => i);

  const baseFetch = async () => {
    originCalls += 1;
    return new Response(payload, {
      status: 200,
      headers: { 'Content-Length': String(payload.byteLength), ETag: '"nonzero-v1"' },
    });
  };

  const pool = new SharedFetchPool({ baseFetch, maxCacheBytes: 1024 * 1024 });
  const resp1 = await pool.fetch('https://cdn.example/nonzero-200.tif', {
    headers: { Range: 'bytes=16-31' },
  });
  assert.equal(resp1.status, 200);
  assert.equal(originCalls, 1);

  const resp2 = await pool.fetch('https://cdn.example/nonzero-200.tif', {
    headers: { Range: 'bytes=20-23' },
  });
  assert.equal(resp2.status, 206);
  assert.equal(resp2.headers.get('content-range'), 'bytes 20-23/64');
  assert.deepEqual(Array.from(new Uint8Array(await resp2.arrayBuffer())), [20, 21, 22, 23]);
  assert.equal(originCalls, 1);
});

test('200 OK ignores stray Content-Range header and honors If-Match validator on sub-range lookup', async () => {
  let originCalls = 0;
  const payload = Uint8Array.from({ length: 64 }, (_, i) => i);

  const baseFetch = async (_url, init) => {
    originCalls += 1;
    const ifMatch = new Headers(init?.headers).get('if-match');
    if (ifMatch && ifMatch !== '"v1"') {
      return new Response(null, { status: 412 });
    }
    return new Response(payload, {
      status: 200,
      headers: {
        'Content-Length': String(payload.byteLength),
        'Content-Range': 'bytes 16-31/64',
        ETag: '"v1"',
      },
    });
  };

  const pool = new SharedFetchPool({ baseFetch, maxCacheBytes: 1024 * 1024 });
  const resp1 = await pool.fetch('https://cdn.example/stray-cr.tif', {
    headers: { Range: 'bytes=0-7' },
  });
  assert.equal(resp1.status, 200);
  assert.equal(originCalls, 1);

  // Sub-range lookup must use true [0..63] extent (ignoring stray Content-Range on 200).
  const resp2 = await pool.fetch('https://cdn.example/stray-cr.tif', {
    headers: { Range: 'bytes=20-23', 'If-Match': '"v1"' },
  });
  assert.equal(resp2.status, 206);
  assert.deepEqual(Array.from(new Uint8Array(await resp2.arrayBuffer())), [20, 21, 22, 23]);
  assert.equal(originCalls, 1);

  // Mismatched If-Match must bypass cache and hit origin (returning 412).
  const resp3 = await pool.fetch('https://cdn.example/stray-cr.tif', {
    headers: { Range: 'bytes=40-43', 'If-Match': '"v2"' },
  });
  assert.equal(resp3.status, 412);
  assert.equal(originCalls, 2);

  // Weak ETag must NOT satisfy If-Match from cache (RFC 9110 §13.1.1 strong comparison).
  let weakOriginCalls = 0;
  const weakPool = new SharedFetchPool({
    baseFetch: async (_url, init) => {
      weakOriginCalls += 1;
      if (new Headers(init?.headers).get('if-match')) {
        return new Response(null, { status: 412 });
      }
      return new Response(payload, {
        status: 200,
        headers: { 'Content-Length': String(payload.byteLength), ETag: 'W/"v1"' },
      });
    },
    maxCacheBytes: 1024 * 1024,
  });
  const w1 = await weakPool.fetch('https://cdn.example/weak.tif', {
    headers: { Range: 'bytes=0-7' },
  });
  assert.equal(w1.status, 200);
  const w2 = await weakPool.fetch('https://cdn.example/weak.tif', {
    headers: { Range: 'bytes=0-7', 'If-Match': 'W/"v1"' },
  });
  assert.equal(w2.status, 412);
  const w3 = await weakPool.fetch('https://cdn.example/weak.tif', {
    headers: { Range: 'bytes=20-23', 'If-Match': 'W/"v1"' },
  });
  assert.equal(w3.status, 412);
  assert.equal(weakOriginCalls, 3);
});

test('CORS preflight gate serializes first Range request per URL until headers arrive, then fans out', async () => {
  const dispatched = [];
  let releaseFirstHeaders;
  const firstHeadersGate = new Promise((resolve) => {
    releaseFirstHeaders = resolve;
  });

  const pool = new SharedFetchPool({
    baseFetch: async (url, init) => {
      const range = new Headers(init?.headers).get('range');
      dispatched.push({ url, range });
      if (dispatched.length === 1) {
        await firstHeadersGate;
      }
      const r = parseExplicitRange(range);
      const len = r.end - r.start + 1;
      return new Response(new Uint8Array(len), {
        status: 206,
        headers: { 'Content-Range': `bytes ${r.start}-${r.end}/1000` },
      });
    },
  });

  const p1 = pool.fetch('https://s3.example/sar.tif', { headers: { Range: 'bytes=0-3' } });
  const p2 = pool.fetch('https://s3.example/sar.tif', { headers: { Range: 'bytes=10-13' } });
  const p3 = pool.fetch('https://s3.example/sar.tif', { headers: { Range: 'bytes=20-23' } });

  // Yield a microtask: only the leader should have hit origin while preflight is cold
  await Promise.resolve();
  assert.equal(dispatched.length, 1);
  assert.equal(dispatched[0].range, 'bytes=0-3');
  assert.equal(pool.stats().preflightGateWaits, 2);

  // Release the leader's headers: followers should fan out immediately
  releaseFirstHeaders();
  const [r1, r2, r3] = await Promise.all([p1, p2, p3]);
  assert.equal(r1.status, 206);
  assert.equal(r2.status, 206);
  assert.equal(r3.status, 206);
  assert.equal(dispatched.length, 3);

  // Subsequent burst on the now-warm URL must not wait on the preflight gate
  const waitsBefore = pool.stats().preflightGateWaits;
  await Promise.all([
    pool.fetch('https://s3.example/sar.tif', { headers: { Range: 'bytes=30-33' } }),
    pool.fetch('https://s3.example/sar.tif', { headers: { Range: 'bytes=40-43' } }),
  ]);
  assert.equal(pool.stats().preflightGateWaits, waitsBefore);
});

test('aborted follower waiting on preflight gate is pruned; aborted leader promotes next waiter', async () => {
  const dispatched = [];
  const pool = new SharedFetchPool({
    baseFetch: (url, init) => {
      const range = new Headers(init?.headers).get('range');
      dispatched.push(range);
      if (range === 'bytes=0-3') {
        return new Promise((_resolve, reject) => {
          init.signal.addEventListener('abort', () => {
            const err = new Error('aborted');
            err.name = 'AbortError';
            reject(err);
          });
        });
      }
      return Promise.resolve(
        new Response(new Uint8Array([1, 2, 3, 4]), {
          status: 206,
          headers: { 'Content-Range': 'bytes 20-23/100' },
        }),
      );
    },
  });

  const acLeader = new AbortController();
  const acPruned = new AbortController();

  const pLeader = pool.fetch('https://s3.example/abort.tif', {
    headers: { Range: 'bytes=0-3' },
    signal: acLeader.signal,
  });
  const pPruned = pool.fetch('https://s3.example/abort.tif', {
    headers: { Range: 'bytes=10-13' },
    signal: acPruned.signal,
  });
  const pSurvivor = pool.fetch('https://s3.example/abort.tif', {
    headers: { Range: 'bytes=20-23' },
  });

  await Promise.resolve();
  assert.deepEqual(dispatched, ['bytes=0-3']);

  // Cancel the waiting follower before leader finishes -> never touches origin
  acPruned.abort();
  await assert.rejects(pPruned, { name: 'AbortError' });

  // Cancel the leader -> gate releases without warming, survivor takes over and succeeds
  acLeader.abort();
  await assert.rejects(pLeader, { name: 'AbortError' });

  const survivorResp = await pSurvivor;
  assert.equal(survivorResp.status, 206);
  assert.deepEqual(dispatched, ['bytes=0-3', 'bytes=20-23']);
  assert.equal(pool.stats().prunedBeforeDispatch, 1);
});

test('leader network failure releases waiting burst concurrently instead of serializing timeouts', async () => {
  let rejectLeader;
  const followerRejectors = [];
  const dispatched = [];

  const pool = new SharedFetchPool({
    baseFetch: (_url, init) => {
      const range = new Headers(init?.headers).get('range');
      dispatched.push(range);
      if (range === 'bytes=0-3') {
        return new Promise((_resolve, reject) => {
          rejectLeader = reject;
        });
      }
      return new Promise((_resolve, reject) => {
        followerRejectors.push(reject);
      });
    },
  });

  const p1 = pool.fetch('https://down.example/fail.tif', { headers: { Range: 'bytes=0-3' } });
  const p2 = pool.fetch('https://down.example/fail.tif', { headers: { Range: 'bytes=10-13' } });
  const p3 = pool.fetch('https://down.example/fail.tif', { headers: { Range: 'bytes=20-23' } });

  await Promise.resolve();
  assert.deepEqual(dispatched, ['bytes=0-3']);

  // Leader fails with a real network/CORS error -> both followers must dispatch together
  rejectLeader(new TypeError('Failed to fetch'));
  await assert.rejects(p1, { name: 'TypeError' });

  // Flush microtasks so woken waiters dispatch
  await Promise.resolve();
  await Promise.resolve();
  assert.deepEqual(dispatched, ['bytes=0-3', 'bytes=10-13', 'bytes=20-23']);
  assert.equal(followerRejectors.length, 2);

  for (const rej of followerRejectors) rej(new TypeError('Failed to fetch'));
  await assert.rejects(p2, { name: 'TypeError' });
  await assert.rejects(p3, { name: 'TypeError' });
});

test('preflight warm cache enforces TTL expiry, max entry cap, and clearCache reset', async () => {
  let clock = 10_000;
  let releaseHeaders = null;
  const dispatched = [];

  const pool = new SharedFetchPool({
    now: () => clock,
    preflightWarmTtlMs: 5_000,
    maxPreflightWarmEntries: 2,
    baseFetch: async (url, init) => {
      const range = new Headers(init?.headers).get('range');
      dispatched.push({ url, range });
      if (releaseHeaders) {
        const gate = releaseHeaders;
        releaseHeaders = null;
        await gate;
      }
      const r = parseExplicitRange(range);
      return new Response(new Uint8Array(r.end - r.start + 1), {
        status: 206,
        headers: { 'Content-Range': `bytes ${r.start}-${r.end}/1000` },
      });
    },
  });

  // Warm url1 at t=10_000
  await pool.fetch('https://s3.example/u1.tif', { headers: { Range: 'bytes=0-3' } });
  // Advance past 5_000ms TTL -> next burst on u1 must re-gate
  clock += 5_001;
  let unlock;
  releaseHeaders = new Promise((r) => {
    unlock = r;
  });
  const p1 = pool.fetch('https://s3.example/u1.tif', { headers: { Range: 'bytes=10-13' } });
  const p2 = pool.fetch('https://s3.example/u1.tif', { headers: { Range: 'bytes=20-23' } });
  await Promise.resolve();
  assert.equal(pool.stats().preflightGateWaits, 1);
  unlock();
  await Promise.all([p1, p2]);

  // Size cap = 2: warming u2 and u3 evicts u1
  await pool.fetch('https://s3.example/u2.tif', { headers: { Range: 'bytes=0-3' } });
  await pool.fetch('https://s3.example/u3.tif', { headers: { Range: 'bytes=0-3' } });
  assert.equal(pool._preflightWarm.size, 2);

  // clearCache() clears warm entries too
  pool.clearCache();
  assert.equal(pool._preflightWarm.size, 0);
});

test('abort arriving immediately after gate release prunes waiter before origin dispatch', async () => {
  let releaseLeader;
  const dispatched = [];
  const acWaiter = new AbortController();

  const pool = new SharedFetchPool({
    baseFetch: async (_url, init) => {
      const range = new Headers(init?.headers).get('range');
      dispatched.push(range);
      if (range === 'bytes=0-3') {
        await new Promise((resolve) => {
          releaseLeader = resolve;
        });
      }
      const r = parseExplicitRange(range);
      return new Response(new Uint8Array(r.end - r.start + 1), {
        status: 206,
        headers: { 'Content-Range': `bytes ${r.start}-${r.end}/100` },
      });
    },
  });

  const pLeader = pool.fetch('https://s3.example/race.tif', { headers: { Range: 'bytes=0-3' } });
  const pWaiter = pool.fetch('https://s3.example/race.tif', {
    headers: { Range: 'bytes=10-13' },
    signal: acWaiter.signal,
  });

  await Promise.resolve();
  assert.deepEqual(dispatched, ['bytes=0-3']);

  // Resolve leader headers, then abort waiter before the waiter's microtask resumes
  releaseLeader();
  await Promise.resolve();
  acWaiter.abort();

  await pLeader;
  await assert.rejects(pWaiter, { name: 'AbortError' });
  assert.deepEqual(dispatched, ['bytes=0-3']);
  assert.equal(pool.stats().prunedBeforeDispatch, 1);
});

test('Cache-Control max-age=0, no-cache, no-store, and bare must-revalidate are never served stale', async () => {
  assert.equal(isNonReusable(new Headers({ 'Cache-Control': 'max-age=0' })), true);
  assert.equal(isNonReusable(new Headers({ 'Cache-Control': 'public, max-age=0, must-revalidate' })), true);
  assert.equal(isNonReusable(new Headers({ 'Cache-Control': 'no-cache' })), true);
  assert.equal(isNonReusable(new Headers({ 'Cache-Control': 'no-store' })), true);
  assert.equal(isNonReusable(new Headers({ 'Cache-Control': 'must-revalidate' })), true);
  assert.equal(isNonReusable(new Headers({ 'Cache-Control': 'public, max-age=60, must-revalidate' })), false);
  assert.equal(parseMaxAgeMs(new Headers({ 'Cache-Control': 'public, max-age=60' })), 60_000);
  assert.equal(parseMaxAgeMs(new Headers({ 'Cache-Control': 'max-age=0' })), 0);

  for (const cc of ['max-age=0', 'no-cache', 'no-store', 'must-revalidate']) {
    let gen = 0;
    const pool = new SharedFetchPool({
      baseFetch: async () => {
        gen += 1;
        return new Response(JSON.stringify({ gen }), {
          status: 200,
          headers: { 'Content-Type': 'application/json', 'Cache-Control': cc },
        });
      },
    });
    const r1 = await pool.fetch('https://cdn.example/store.zarr/.zmetadata');
    const r2 = await pool.fetch('https://cdn.example/store.zarr/.zmetadata');
    assert.deepEqual(await r1.json(), { gen: 1 }, `first fetch for ${cc}`);
    assert.deepEqual(await r2.json(), { gen: 2 }, `second fetch must revalidate for ${cc}`);
    assert.equal(pool.stats().usedBytes, 0, `must not cache response with ${cc}`);
  }
});

test('positive max-age TTL expires cached entries and invalidateUrl/invalidatePrefix evict selectively', async () => {
  let clock = 1_000;
  let calls = 0;
  const pool = new SharedFetchPool({
    now: () => clock,
    baseFetch: async (url) => {
      calls += 1;
      return new Response(JSON.stringify({ url, calls }), {
        status: 200,
        headers: {
          'Content-Type': 'application/json',
          ...(url.includes('ttl') ? { 'Cache-Control': 'public, max-age=5, must-revalidate' } : {}),
        },
      });
    },
  });

  // Positive max-age=5: reused before 5s, revalidated at >= 5s
  const t1 = await (await pool.fetch('https://cdn.example/ttl/.zmetadata')).json();
  clock += 4_999;
  const t2 = await (await pool.fetch('https://cdn.example/ttl/.zmetadata')).json();
  assert.equal(t2.calls, t1.calls);
  clock += 1;
  const t3 = await (await pool.fetch('https://cdn.example/ttl/.zmetadata')).json();
  assert.equal(t3.calls, t1.calls + 1);

  // invalidatePrefix evicts only matching Zarr store URLs, leaving other stores intact
  await pool.fetch('https://cdn.example/store-a.zarr/.zmetadata');
  await pool.fetch('https://cdn.example/store-a.zarr/time/0');
  await pool.fetch('https://cdn.example/store-b.zarr/.zmetadata');
  const removed = pool.invalidatePrefix('https://cdn.example/store-a.zarr/');
  assert.equal(removed, 2);

  const callsBefore = calls;
  await pool.fetch('https://cdn.example/store-b.zarr/.zmetadata');
  assert.equal(calls, callsBefore, 'unrelated store must remain cached');
  await pool.fetch('https://cdn.example/store-a.zarr/.zmetadata');
  assert.equal(calls, callsBefore + 1, 'invalidated prefix must re-fetch from origin');
});
