import test from 'node:test';
import { readFile } from 'node:fs/promises';
import assert from 'node:assert/strict';
import {
  MAX_RANGE_FALLBACK_200_BYTES,
  SharedFetchPool,
  computePreflightKey,
  isNonReusable,
  isSimpleRangeHeaderValue,
  parseAgeMs,
  parseMaxAgeMs,
  parseExplicitRange,
  parseContentRange,
  sanitizeCacheMode,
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

test('CORS preflight gate skips safelisted explicit ranges and gates non-safelisted headers/ranges (#1891)', async () => {
  const url = 'https://s3.example/sar.tif';

  // Fetch Standard simple range header value classification
  assert.equal(isSimpleRangeHeaderValue('bytes=0-3'), true);
  assert.equal(isSimpleRangeHeaderValue('bytes=10-'), true);
  assert.equal(isSimpleRangeHeaderValue('bytes=-100'), false);
  assert.equal(isSimpleRangeHeaderValue('bytes=0-3,5-8'), false);
  assert.equal(isSimpleRangeHeaderValue('bytes=10-5'), false);
  assert.equal(isSimpleRangeHeaderValue('BYTES=0-3'), false);
  assert.equal(isSimpleRangeHeaderValue('bytes=0 - 3'), false);
  assert.equal(isSimpleRangeHeaderValue(`bytes=0-${'9'.repeat(125)}`), false);

  assert.equal(computePreflightKey(url, new Headers({ Range: 'bytes=0-3' })), null);
  assert.equal(computePreflightKey(url, new Headers({ Range: 'bytes=10-' })), null);
  assert.equal(computePreflightKey(url, new Headers({ Range: 'bytes=-100' })), `${url}\0range`);
  assert.equal(computePreflightKey(url, new Headers({ Range: 'bytes=0-3,5-8' })), `${url}\0range`);
  assert.equal(
    computePreflightKey(url, new Headers({ Range: 'bytes=0-3', 'X-Custom': '1' })),
    `${url}\0x-custom`,
  );
  assert.equal(
    computePreflightKey(url, new Headers({ Range: 'bytes=0-3', Authorization: 'Bearer tok' })),
    `${url}\0authorization`,
  );

  // 1. Simple explicit ranges must NOT be gated: all three dispatch concurrently
  {
    const dispatched = [];
    let releaseFirstHeaders;
    const firstHeadersGate = new Promise((resolve) => {
      releaseFirstHeaders = resolve;
    });
    const pool = new SharedFetchPool({
      baseFetch: async (reqUrl, init) => {
        const range = new Headers(init?.headers).get('range');
        dispatched.push({ url: reqUrl, range });
        if (dispatched.length === 1) {
          await firstHeadersGate;
        }
        const r = parseExplicitRange(range);
        return new Response(new Uint8Array(r.end - r.start + 1), {
          status: 206,
          headers: { 'Content-Range': `bytes ${r.start}-${r.end}/1000` },
        });
      },
    });

    const p1 = pool.fetch(url, { headers: { Range: 'bytes=0-3' } });
    const p2 = pool.fetch(url, { headers: { Range: 'bytes=10-13' } });
    const p3 = pool.fetch(url, { headers: { Range: 'bytes=20-23' } });

    await Promise.resolve();
    assert.deepEqual(
      dispatched.map((d) => d.range),
      ['bytes=0-3', 'bytes=10-13', 'bytes=20-23'],
    );
    assert.equal(pool.stats().preflightGateWaits, 0);

    releaseFirstHeaders();
    const [r1, r2, r3] = await Promise.all([p1, p2, p3]);
    assert.equal(r1.status, 206);
    assert.equal(r2.status, 206);
    assert.equal(r3.status, 206);
  }

  // 2. Suffix and multi-range headers are NOT safelisted -> still gated
  {
    const dispatched = [];
    let releaseLeader;
    const leaderGate = new Promise((resolve) => {
      releaseLeader = resolve;
    });
    const pool = new SharedFetchPool({
      baseFetch: async (_reqUrl, init) => {
        const range = new Headers(init?.headers).get('range');
        dispatched.push(range);
        if (dispatched.length === 1) {
          await leaderGate;
        }
        return new Response(new Uint8Array([1, 2, 3, 4]), {
          status: 206,
          headers: { 'Content-Range': 'bytes 0-3/1000' },
        });
      },
    });

    const pSuffix = pool.fetch(url, { headers: { Range: 'bytes=-100' } });
    const pMulti = pool.fetch(url, { headers: { Range: 'bytes=0-3,5-8' } });

    await Promise.resolve();
    assert.deepEqual(dispatched, ['bytes=-100']);
    assert.equal(pool.stats().preflightGateWaits, 1);

    releaseLeader();
    await Promise.all([pSuffix, pMulti]);
    assert.deepEqual(dispatched, ['bytes=-100', 'bytes=0-3,5-8']);
  }

  // 3. Non-safelisted custom header IS gated and shares warm-up across ranges
  {
    const dispatched = [];
    let releaseFirstHeaders;
    const firstHeadersGate = new Promise((resolve) => {
      releaseFirstHeaders = resolve;
    });

    const pool = new SharedFetchPool({
      baseFetch: async (reqUrl, init) => {
        const range = new Headers(init?.headers).get('range');
        dispatched.push({ url: reqUrl, range });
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

    const p1 = pool.fetch(url, { headers: { Range: 'bytes=0-3', 'X-Custom': '1' } });
    const p2 = pool.fetch(url, { headers: { Range: 'bytes=10-13', 'X-Custom': '1' } });
    const p3 = pool.fetch(url, { headers: { Range: 'bytes=20-23', 'X-Custom': '1' } });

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
      pool.fetch(url, { headers: { Range: 'bytes=30-33', 'X-Custom': '1' } }),
      pool.fetch(url, { headers: { Range: 'bytes=40-43', 'X-Custom': '1' } }),
    ]);
    assert.equal(pool.stats().preflightGateWaits, waitsBefore);
  }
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
    headers: { Range: 'bytes=0-3', 'X-Custom': '1' },
    signal: acLeader.signal,
  });
  const pPruned = pool.fetch('https://s3.example/abort.tif', {
    headers: { Range: 'bytes=10-13', 'X-Custom': '1' },
    signal: acPruned.signal,
  });
  const pSurvivor = pool.fetch('https://s3.example/abort.tif', {
    headers: { Range: 'bytes=20-23', 'X-Custom': '1' },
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

  const p1 = pool.fetch('https://down.example/fail.tif', {
    headers: { Range: 'bytes=0-3', 'X-Custom': '1' },
  });
  const p2 = pool.fetch('https://down.example/fail.tif', {
    headers: { Range: 'bytes=10-13', 'X-Custom': '1' },
  });
  const p3 = pool.fetch('https://down.example/fail.tif', {
    headers: { Range: 'bytes=20-23', 'X-Custom': '1' },
  });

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
  await pool.fetch('https://s3.example/u1.tif', {
    headers: { Range: 'bytes=0-3', 'X-Custom': '1' },
  });
  // Advance past 5_000ms TTL -> next burst on u1 must re-gate
  clock += 5_001;
  let unlock;
  releaseHeaders = new Promise((r) => {
    unlock = r;
  });
  const p1 = pool.fetch('https://s3.example/u1.tif', {
    headers: { Range: 'bytes=10-13', 'X-Custom': '1' },
  });
  const p2 = pool.fetch('https://s3.example/u1.tif', {
    headers: { Range: 'bytes=20-23', 'X-Custom': '1' },
  });
  await Promise.resolve();
  assert.equal(pool.stats().preflightGateWaits, 1);
  unlock();
  await Promise.all([p1, p2]);

  // Size cap = 2: warming u2 and u3 evicts u1
  await pool.fetch('https://s3.example/u2.tif', {
    headers: { Range: 'bytes=0-3', 'X-Custom': '1' },
  });
  await pool.fetch('https://s3.example/u3.tif', {
    headers: { Range: 'bytes=0-3', 'X-Custom': '1' },
  });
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

  const pLeader = pool.fetch('https://s3.example/race.tif', {
    headers: { Range: 'bytes=0-3', 'X-Custom': '1' },
  });
  const pWaiter = pool.fetch('https://s3.example/race.tif', {
    headers: { Range: 'bytes=10-13', 'X-Custom': '1' },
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

test('H2: slow pre-reload flight cannot overwrite fresher reload in cache', async () => {
  const pending = [];
  const pool = new SharedFetchPool({
    baseFetch: (url, init) =>
      new Promise((resolve) => {
        pending.push({ url, cache: init.cache, resolve });
      }),
  });

  const url = 'https://cdn.example/live.zarr/.zmetadata';
  const pSlowGen1 = pool.fetch(url);
  assert.equal(pending.length, 1);
  assert.equal(pending[0].cache, undefined);

  // While gen1 is still in flight, a `reload` probe arrives and completes first with gen2
  const pReloadGen2 = pool.fetch(url, { cache: 'reload' });
  assert.equal(pending.length, 2);
  assert.equal(pending[1].cache, 'reload');

  pending[1].resolve(new Response(JSON.stringify({ gen: 2 }), { status: 200 }));
  assert.deepEqual(await (await pReloadGen2).json(), { gen: 2 });

  // Now the slow gen1 flight finishes — it must NOT overwrite gen2 in cache
  pending[0].resolve(new Response(JSON.stringify({ gen: 1 }), { status: 200 }));
  assert.deepEqual(await (await pSlowGen1).json(), { gen: 1 });

  // Subsequent normal fetch must hit cache and observe gen2 (not stale gen1)
  const cached = await pool.fetch(url);
  assert.deepEqual(await cached.json(), { gen: 2 });
  assert.equal(pending.length, 2, 'subsequent fetch must be served from gen2 cache');
});

test('H2: post-invalidation fetch does not join pre-invalidation in-flight request', async () => {
  const pending = [];
  const pool = new SharedFetchPool({
    baseFetch: (url) =>
      new Promise((resolve) => {
        pending.push({ url, resolve });
      }),
  });

  const url = 'https://cdn.example/live.zarr/.zmetadata';
  const pGen1 = pool.fetch(url);
  assert.equal(pending.length, 1);

  // Invalidate prefix while gen1 is in-flight
  pool.invalidatePrefix('https://cdn.example/live.zarr');

  // New fetch must dispatch a fresh origin request rather than coalescing onto gen1
  const pGen2 = pool.fetch(url);
  assert.equal(pending.length, 2, 'post-invalidation fetch must dispatch new origin request');

  pending[1].resolve(new Response(JSON.stringify({ gen: 2 }), { status: 200 }));
  assert.deepEqual(await (await pGen2).json(), { gen: 2 });

  // Slow pre-invalidation gen1 finishes later — must not overwrite gen2
  pending[0].resolve(new Response(JSON.stringify({ gen: 1 }), { status: 200 }));
  assert.deepEqual(await (await pGen1).json(), { gen: 1 });

  const after = await pool.fetch(url);
  assert.deepEqual(await after.json(), { gen: 2 });
  assert.equal(pending.length, 2);
});

test('M2: Age header subtracts elapsed lifetime from max-age when computing freshness', async () => {
  assert.equal(parseAgeMs(new Headers({ Age: '59' })), 59_000);
  assert.equal(parseAgeMs(new Headers({ Age: 'invalid' })), 0);
  assert.equal(parseAgeMs(new Headers()), 0);

  let clock = 10_000;
  let calls = 0;
  const pool = new SharedFetchPool({
    now: () => clock,
    baseFetch: async (url) => {
      calls += 1;
      const age = url.includes('expired') ? '60' : '59';
      return new Response(JSON.stringify({ calls }), {
        status: 200,
        headers: { 'Cache-Control': 'public, max-age=60', Age: age },
      });
    },
  });

  // max-age=60, Age: 59 -> fresh for 1s only
  const r1 = await (await pool.fetch('https://cdn.example/fresh/.zmetadata')).json();
  clock += 999;
  const r2 = await (await pool.fetch('https://cdn.example/fresh/.zmetadata')).json();
  assert.equal(r2.calls, r1.calls, 'must still be fresh at 999ms');
  clock += 1;
  const r3 = await (await pool.fetch('https://cdn.example/fresh/.zmetadata')).json();
  assert.equal(r3.calls, r1.calls + 1, 'must revalidate at 1000ms (max-age - Age)');

  // max-age=60, Age: 60 -> already stale, must not be stored in cache
  const beforeExpired = calls;
  await pool.fetch('https://cdn.example/expired/.zmetadata');
  await pool.fetch('https://cdn.example/expired/.zmetadata');
  assert.equal(calls, beforeExpired + 2, 'zero remaining freshness must not be cached');
});

test('H3/L2/L3/L6: _urlVersion pruned on LRU eviction, prefix boundary guard, and cache mode whitelist', async () => {
  assert.equal(sanitizeCacheMode('reload'), 'reload');
  assert.equal(sanitizeCacheMode('only-if-cached'), undefined);
  assert.equal(sanitizeCacheMode('bogus'), undefined);
  assert.equal(isNonReusable(new Headers({ 'Cache-Control': 'x-no-cache-ext' })), false);
  assert.equal(isNonReusable(new Headers({ 'Cache-Control': 'max-age=60, max-age=0' })), true);
  assert.equal(isNonReusable(new Headers({ 'Cache-Control': 'max-age=-1' })), true);
  assert.equal(parseMaxAgeMs(new Headers({ 'Cache-Control': 'max-age=60, max-age=0' })), 0);

  const seenCacheModes = [];
  const pool = new SharedFetchPool({
    maxCacheBytes: 12,
    baseFetch: async (url, init) => {
      seenCacheModes.push(init.cache);
      const isNoCache = url.includes('nocache');
      return new Response('12345678', {
        status: 200,
        headers: {
          ETag: `"v-${url}"`,
          ...(isNoCache ? { 'Cache-Control': 'no-cache' } : {}),
        },
      });
    },
  });

  // only-if-cached is filtered out, Request default is omitted
  await pool.fetch('https://cdn.example/a.zarr/c', { cache: 'only-if-cached' });
  assert.equal(seenCacheModes[0], undefined);
  assert.equal(pool._urlVersion.size, 1);

  // LRU eviction of a.zarr/c when b.zarr/c arrives must prune _urlVersion for a.zarr/c
  await pool.fetch('https://cdn.example/b.zarr/c');
  assert.equal(pool._urlVersion.has('https://cdn.example/a.zarr/c'), false);
  assert.equal(pool._urlVersion.has('https://cdn.example/b.zarr/c'), true);

  // Path-boundary guard: invalidatePrefix('.../b.zarr') matches '.../b.zarr/c' but NOT '.../b.zarr2/c'
  const pool2 = new SharedFetchPool({
    baseFetch: async () => new Response('ok', { status: 200, headers: { ETag: '"e1"' } }),
  });
  await pool2.fetch('https://cdn.example/x.zarr/c');
  await pool2.fetch('https://cdn.example/x.zarr2/c');
  assert.equal(pool2.invalidatePrefix('https://cdn.example/x.zarr'), 1);
  assert.equal(pool2._urlSpans.has('https://cdn.example/x.zarr2/c'), true);

  // Non-reusable response clears _urlVersion via invalidateUrl (L3)
  await pool.fetch('https://cdn.example/nocache');
  assert.equal(pool._urlVersion.has('https://cdn.example/nocache'), false);
});

test('M1: reload receiving Age >= max-age evicts prior cached entry instead of leaving stale bytes', async () => {
  let step = 0;
  const pool = new SharedFetchPool({
    baseFetch: async () => {
      step += 1;
      if (step === 1) {
        return new Response(JSON.stringify({ gen: 1 }), { status: 200 });
      }
      if (step === 2) {
        return new Response(JSON.stringify({ gen: 2 }), {
          status: 200,
          headers: { 'Cache-Control': 'public, max-age=60', Age: '60' },
        });
      }
      return new Response(JSON.stringify({ gen: 3 }), { status: 200 });
    },
  });

  const url = 'https://cdn.example/live.zarr/.zmetadata';
  assert.deepEqual(await (await pool.fetch(url)).json(), { gen: 1 });
  assert.deepEqual(await (await pool.fetch(url, { cache: 'reload' })).json(), { gen: 2 });

  // Prior gen1 must have been evicted, so next normal fetch hits origin and gets gen3 (not gen1)
  assert.deepEqual(await (await pool.fetch(url)).json(), { gen: 3 });
  assert.equal(step, 3);
});

test('M2: concurrent normal fetch dispatched during in-flight reload cannot overwrite reload result', async () => {
  const pending = [];
  const pool = new SharedFetchPool({
    baseFetch: (url, init) =>
      new Promise((resolve) => {
        pending.push({ url, cache: init.cache, resolve });
      }),
  });

  const url = 'https://cdn.example/live.zarr/.zmetadata';
  // Start a reload probe first (bumps generation 0:0 -> 0:1)
  const pReload = pool.fetch(url, { cache: 'reload' });
  assert.equal(pending.length, 1);
  assert.equal(pending[0].cache, 'reload');

  // While reload is still in flight, a normal fetch starts (also sees 0:1)
  const pNormal = pool.fetch(url);
  assert.equal(pending.length, 2);
  assert.equal(pending[1].cache, undefined);

  // Reload finishes first with gen2 and bumps generation on store (0:1 -> 0:2)
  pending[0].resolve(new Response(JSON.stringify({ gen: 2 }), { status: 200 }));
  assert.deepEqual(await (await pReload).json(), { gen: 2 });

  // Concurrent normal fetch finishes second with stale gen1 — must NOT overwrite gen2 in cache
  pending[1].resolve(new Response(JSON.stringify({ gen: 1 }), { status: 200 }));
  assert.deepEqual(await (await pNormal).json(), { gen: 1 });

  // Subsequent normal fetch must hit gen2 in cache (0 additional origin calls)
  const after = await pool.fetch(url);
  assert.deepEqual(await after.json(), { gen: 2 });
  assert.equal(pending.length, 2);
});

test('#1886: late range response from old validator cannot roll back newer validator or poison cache', async () => {
  let version = 'A';
  let originCalls = 0;
  let releaseDelayedA = null;
  const url = 'https://cdn.example/versioned.tif';

  const makeRangeResp = (rangeHeader, ver) => {
    const r = parseExplicitRange(rangeHeader);
    const fill = ver === 'A' ? 10 : 20;
    return new Response(new Uint8Array(r.end - r.start + 1).fill(fill), {
      status: 206,
      headers: {
        'Content-Range': `bytes ${r.start}-${r.end}/100`,
        ETag: `"${ver}"`,
        'Cache-Control': 'max-age=300',
      },
    });
  };

  const pool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: (_reqUrl, init) => {
      originCalls += 1;
      const range = new Headers(init?.headers).get('range');
      if (originCalls === 2) {
        // Hold A's bytes=4-7 response in a deferred promise
        const snapVersion = version;
        return new Promise((resolve) => {
          releaseDelayedA = () => resolve(makeRangeResp(range, snapVersion));
        });
      }
      return Promise.resolve(makeRangeResp(range, version));
    },
  });

  // 1. Fetch bytes=0-3 from A
  const r1 = await pool.fetch(url, { headers: { Range: 'bytes=0-3' } });
  assert.equal(r1.headers.get('etag'), '"A"');
  assert.deepEqual(Array.from(new Uint8Array(await r1.arrayBuffer())), [10, 10, 10, 10]);

  // 2. Start bytes=4-7 while origin is at A (held in deferred promise)
  const pDelayedA = pool.fetch(url, { headers: { Range: 'bytes=4-7' } });

  // 3. Switch origin to B and fetch bytes=8-11
  version = 'B';
  const r3 = await pool.fetch(url, { headers: { Range: 'bytes=8-11' } });
  assert.equal(r3.headers.get('etag'), '"B"');
  assert.deepEqual(Array.from(new Uint8Array(await r3.arrayBuffer())), [20, 20, 20, 20]);

  // 4. Resolve the pending A response; it must NOT roll back the validator or cache stale A bytes
  releaseDelayedA();
  const rDelayed = await pDelayedA;
  assert.equal(rDelayed.headers.get('etag'), '"A"');

  // 5. Re-request bytes=4-7 -> must fetch B from origin (4th GET), NOT serve stale A from cache
  const r4 = await pool.fetch(url, { headers: { Range: 'bytes=4-7' } });
  assert.equal(r4.status, 206);
  assert.equal(r4.headers.get('etag'), '"B"');
  assert.deepEqual(Array.from(new Uint8Array(await r4.arrayBuffer())), [20, 20, 20, 20]);
  assert.equal(originCalls, 4);

  // B's earlier cached span (bytes=8-11) must still be served from cache without another GET
  const rCachedB = await pool.fetch(url, { headers: { Range: 'bytes=8-11' } });
  assert.equal(rCachedB.headers.get('etag'), '"B"');
  assert.deepEqual(Array.from(new Uint8Array(await rCachedB.arrayBuffer())), [20, 20, 20, 20]);
  assert.equal(originCalls, 4);
});

test('#1889: new consumer does not join aborted flight while old rejection is still pending', async () => {
  const url = 'https://cdn.example/pan.tif';
  let originCalls = 0;
  let releaseFirstAbort = null;
  let firstSignalAborted = false;
  let releaseSecond = null;

  const pool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: (_reqUrl, init) => {
      originCalls += 1;
      if (originCalls === 1) {
        return new Promise((_resolve, reject) => {
          init.signal.addEventListener('abort', () => {
            firstSignalAborted = true;
            releaseFirstAbort = () => {
              const err = new Error('aborted');
              err.name = 'AbortError';
              reject(err);
            };
          });
        });
      }
      return new Promise((resolve) => {
        releaseSecond = () =>
          resolve(
            new Response(new Uint8Array([20, 20, 20, 20]), {
              status: 206,
              headers: { 'Content-Range': 'bytes 0-3/100', ETag: '"B"' },
            }),
          );
      });
    },
  });

  // 1. Start first request with an AbortController
  const ac = new AbortController();
  const p1 = pool.fetch(url, {
    headers: { Range: 'bytes=0-3' },
    signal: ac.signal,
  });
  assert.equal(originCalls, 1);

  // 2. Abort last consumer; before first origin promise rejects, submit a new uncancelled request
  ac.abort();
  assert.equal(firstSignalAborted, true);
  assert.ok(releaseFirstAbort, 'first origin fetch must have observed abort');

  const p2 = pool.fetch(url, { headers: { Range: 'bytes=0-3' } });
  assert.equal(originCalls, 2, 'second caller must dispatch a fresh origin request');

  // 3. Release the old aborted flight's rejection; its finally cleanup must NOT delete p2's slot
  releaseFirstAbort();
  await assert.rejects(p1, { name: 'AbortError' });

  // A 3rd identical request arriving while p2 is still in flight must coalesce onto p2
  const p3 = pool.fetch(url, { headers: { Range: 'bytes=0-3' } });
  assert.equal(originCalls, 2, 'old flight cleanup must not evict replacement flight');

  releaseSecond();
  const [r2, r3] = await Promise.all([p2, p3]);
  assert.equal(r2.status, 206);
  assert.equal(r2.headers.get('etag'), '"B"');
  assert.deepEqual(Array.from(new Uint8Array(await r2.arrayBuffer())), [20, 20, 20, 20]);
  assert.equal(r3.status, 206);
  assert.deepEqual(Array.from(new Uint8Array(await r3.arrayBuffer())), [20, 20, 20, 20]);
});

test('#1886: cold-cache delayed A cannot roll back B; concurrent same-version B flights both cache', async () => {
  const url = 'https://cdn.example/cold.tif';
  let version = 'A';
  let originCalls = 0;
  let releaseDelayedA = null;
  let releaseConcurrentB = null;

  const makeRangeResp = (rangeHeader, ver) => {
    const r = parseExplicitRange(rangeHeader);
    const fill = ver === 'A' ? 10 : 20;
    return new Response(new Uint8Array(r.end - r.start + 1).fill(fill), {
      status: 206,
      headers: {
        'Content-Range': `bytes ${r.start}-${r.end}/100`,
        ETag: `"${ver}"`,
        'Cache-Control': 'max-age=300',
      },
    });
  };

  const pool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: (_reqUrl, init) => {
      originCalls += 1;
      const range = new Headers(init?.headers).get('range');
      if (originCalls === 1) {
        const snap = version;
        return new Promise((resolve) => {
          releaseDelayedA = () => resolve(makeRangeResp(range, snap));
        });
      }
      if (originCalls === 3) {
        const snap = version;
        return new Promise((resolve) => {
          releaseConcurrentB = () => resolve(makeRangeResp(range, snap));
        });
      }
      return Promise.resolve(makeRangeResp(range, version));
    },
  });

  // Cold cache: start delayed A (bytes=0-3), then switch to B and start B1 + concurrent B2
  const pDelayedA = pool.fetch(url, { headers: { Range: 'bytes=0-3' } });
  version = 'B';
  const pB1 = pool.fetch(url, { headers: { Range: 'bytes=4-7' } });
  const pB2 = pool.fetch(url, { headers: { Range: 'bytes=8-11' } });

  const rB1 = await pB1;
  assert.equal(rB1.headers.get('etag'), '"B"');

  // Resolve concurrent B2 (dispatched at gen=0 before B1 learned validator) -> must cache cleanly
  releaseConcurrentB();
  await pB2;

  // Resolve delayed A -> must NOT overwrite _urlVersion or publish A bytes
  releaseDelayedA();
  await pDelayedA;

  // Both B spans must hit cache (0 additional origin calls)
  const callsAfter = originCalls;
  const c1 = await pool.fetch(url, { headers: { Range: 'bytes=4-7' } });
  const c2 = await pool.fetch(url, { headers: { Range: 'bytes=8-11' } });
  assert.equal(c1.headers.get('etag'), '"B"');
  assert.equal(c2.headers.get('etag'), '"B"');
  assert.equal(originCalls, callsAfter);

  // Re-requesting bytes=0-3 must fetch B from origin (not stale A)
  const rFreshB = await pool.fetch(url, { headers: { Range: 'bytes=0-3' } });
  assert.equal(rFreshB.headers.get('etag'), '"B"');
  assert.deepEqual(Array.from(new Uint8Array(await rFreshB.arrayBuffer())), [20, 20, 20, 20]);
  assert.equal(originCalls, callsAfter + 1);
});

test('#1886: tight LRU eviction preserves _urlVersion and empty 200 validator transition invalidates stale spans', async () => {
  const url = 'https://cdn.example/tiny-lru.tif';
  let originCalls = 0;
  let releaseDelayedA = null;

  const pool = new SharedFetchPool({
    preflightGate: false,
    maxCacheBytes: 1,
    baseFetch: (_reqUrl, init) => {
      originCalls += 1;
      const range = new Headers(init?.headers).get('range');
      if (originCalls === 1) {
        return new Promise((resolve) => {
          releaseDelayedA = () =>
            resolve(
              new Response(new Uint8Array([10]), {
                status: 206,
                headers: { 'Content-Range': 'bytes 0-0/10', ETag: '"A"' },
              }),
            );
        });
      }
      if (originCalls === 2 || originCalls === 3) {
        const r = parseExplicitRange(range);
        return Promise.resolve(
          new Response(new Uint8Array([20]), {
            status: 206,
            headers: { 'Content-Range': `bytes ${r.start}-${r.end}/10`, ETag: '"B"' },
          }),
        );
      }
      if (originCalls === 4) {
        return Promise.resolve(
          new Response(new Uint8Array([20]), {
            status: 206,
            headers: { 'Content-Range': 'bytes 0-0/10', ETag: '"B"' },
          }),
        );
      }
      // 5th call: empty 200 with ETag "C" must invalidate cached B span
      return Promise.resolve(
        new Response(new Uint8Array(0), {
          status: 200,
          headers: { ETag: '"C"' },
        }),
      );
    },
  });

  // 1. Start delayed A (bytes=0-0)
  const pDelayedA = pool.fetch(url, { headers: { Range: 'bytes=0-0' } });

  // 2. Fetch B bytes=1-1, then B bytes=2-2 (evicts bytes=1-1 under 1-byte cap)
  await pool.fetch(url, { headers: { Range: 'bytes=1-1' } });
  await pool.fetch(url, { headers: { Range: 'bytes=2-2' } });
  assert.equal(pool._urlVersion.get(url), 'etag:"B"');

  // 3. Resolve delayed A -> must NOT roll back _urlVersion or publish A
  releaseDelayedA();
  await pDelayedA;
  assert.equal(pool._urlVersion.get(url), 'etag:"B"');

  // 4. Re-request bytes=0-0 -> fetches B from origin
  const rB = await pool.fetch(url, { headers: { Range: 'bytes=0-0' } });
  assert.equal(rB.headers.get('etag'), '"B"');
  assert.deepEqual(Array.from(new Uint8Array(await rB.arrayBuffer())), [20]);
  assert.equal(originCalls, 4);

  // 5. Empty 200 with new validator "C" must invalidate cached B span
  await pool.fetch(url);
  assert.equal(pool.stats().usedBytes, 0);
  assert.equal(pool._urlVersion.has(url), false);
});

test('#1889: aborted flight whose body resolves before continuation does not publish to cache', async () => {
  const url = 'https://cdn.example/abort-race.tif';
  let originCalls = 0;
  let resolveBody = null;

  const pool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async () => {
      originCalls += 1;
      if (originCalls === 1) {
        return {
          status: 206,
          headers: new Headers({ 'Content-Range': 'bytes 0-3/100', ETag: '"stale"' }),
          arrayBuffer: () =>
            new Promise((resolve) => {
              resolveBody = () => resolve(new Uint8Array([1, 2, 3, 4]).buffer);
            }),
        };
      }
      return new Response(new Uint8Array([9, 9, 9, 9]), {
        status: 206,
        headers: { 'Content-Range': 'bytes 0-3/100', ETag: '"fresh"' },
      });
    },
  });

  const ac = new AbortController();
  const p1 = pool.fetch(url, { headers: { Range: 'bytes=0-3' }, signal: ac.signal });
  await Promise.resolve();
  assert.ok(resolveBody, 'body read must be in progress');

  // Resolve body promise, then abort consumer before the async continuation runs
  resolveBody();
  ac.abort();
  await assert.rejects(p1, { name: 'AbortError' });

  // Flush microtasks so the aborted flight's continuation settles
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(pool.stats().usedBytes, 0, 'aborted flight must not publish bytes to cache');

  // Subsequent request must hit origin and receive fresh bytes
  const r2 = await pool.fetch(url, { headers: { Range: 'bytes=0-3' } });
  assert.equal(r2.headers.get('etag'), '"fresh"');
  assert.deepEqual(Array.from(new Uint8Array(await r2.arrayBuffer())), [9, 9, 9, 9]);
  assert.equal(originCalls, 2);
});

test('#1889: aborted preflight leader immediately unblocks replacement before old transport settles', async () => {
  const url = 'https://s3.example/preflight-abort.tif';
  let originCalls = 0;
  let releaseOldAbort = null;

  const pool = new SharedFetchPool({
    baseFetch: (_reqUrl, init) => {
      originCalls += 1;
      if (originCalls === 1) {
        return new Promise((_resolve, reject) => {
          init.signal.addEventListener('abort', () => {
            releaseOldAbort = () => {
              const err = new Error('aborted');
              err.name = 'AbortError';
              reject(err);
            };
          });
        });
      }
      return Promise.resolve(
        new Response(new Uint8Array([7, 7, 7, 7]), {
          status: 206,
          headers: { 'Content-Range': 'bytes 0-3/100', ETag: '"v2"' },
        }),
      );
    },
  });

  const ac = new AbortController();
  const p1 = pool.fetch(url, {
    headers: { Range: 'bytes=0-3', 'X-Custom': '1' },
    signal: ac.signal,
  });
  assert.equal(originCalls, 1);

  // Abort leader while its transport defers rejecting
  ac.abort();
  assert.ok(releaseOldAbort, 'leader transport must have observed abort');

  // Replacement request must dispatch immediately without waiting on old transport
  const p2 = pool.fetch(url, {
    headers: { Range: 'bytes=0-3', 'X-Custom': '1' },
  });
  const r2 = await p2;
  assert.equal(originCalls, 2);
  assert.equal(r2.status, 206);
  assert.equal(r2.headers.get('etag'), '"v2"');
  assert.equal(pool.stats().preflightGateWaits, 0);

  // Now settle the old aborted transport
  releaseOldAbort();
  await assert.rejects(p1, { name: 'AbortError' });
});

test('cache: reload evicts stale validatorless cached spans for the URL (#1888)', async () => {
  const url = 'https://cdn.example/rolling.zarr/shard/0';
  let body = new Uint8Array([1, 1, 1, 1, 1, 1, 1, 1]);
  let originCalls = 0;

  const pool = new SharedFetchPool({
    baseFetch: async (_url, init) => {
      originCalls += 1;
      const r = parseExplicitRange(init.headers.get('range'));
      const slice = body.subarray(r.start, r.end + 1);
      return new Response(slice, {
        status: 206,
        headers: { 'Content-Range': `bytes ${r.start}-${r.end}/${body.byteLength}` },
      });
    },
  });

  // 1. Populate validatorless cached span 0-7 with v1 bytes.
  const r1 = await pool.fetch(url, { headers: { Range: 'bytes=0-7' } });
  assert.deepEqual(Array.from(new Uint8Array(await r1.arrayBuffer())), [1, 1, 1, 1, 1, 1, 1, 1]);
  assert.equal(originCalls, 1);

  // 2. Rotate origin to v2 (still without ETag/Last-Modified) and reload sub-ranges 0-3 and 4-7.
  body = new Uint8Array([2, 2, 2, 2, 3, 3, 3, 3]);
  const r2a = await pool.fetch(url, { headers: { Range: 'bytes=0-3' }, cache: 'reload' });
  assert.deepEqual(Array.from(new Uint8Array(await r2a.arrayBuffer())), [2, 2, 2, 2]);
  const r2b = await pool.fetch(url, { headers: { Range: 'bytes=4-7' }, cache: 'reload' });
  assert.deepEqual(Array.from(new Uint8Array(await r2b.arrayBuffer())), [3, 3, 3, 3]);

  // 3. Subsequent normal GET for 0-7 must NOT hit the stale v1 0-7 span; it must return v2.
  const r3 = await pool.fetch(url, { headers: { Range: 'bytes=0-7' } });
  assert.deepEqual(Array.from(new Uint8Array(await r3.arrayBuffer())), [2, 2, 2, 2, 3, 3, 3, 3]);
  assert.equal(originCalls, 4);
});

test('adaptive 206 streaming resolves early sub-range before tail chunk arrives and caches full span', async () => {
  const payload = new Uint8Array(2048);
  for (let i = 0; i < payload.length; i++) payload[i] = i & 0xff;

  let releaseSecondChunk;
  let originCalls = 0;
  let secondChunkReleased = false;

  const pool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async (_url, init) => {
      originCalls += 1;
      assert.equal(init.headers.get('range'), 'bytes=0-2047');
      let chunkIdx = 0;
      const stream = new ReadableStream({
        async pull(controller) {
          if (chunkIdx === 0) {
            chunkIdx = 1;
            controller.enqueue(payload.slice(0, 1024));
          } else if (chunkIdx === 1) {
            chunkIdx = 2;
            await new Promise((r) => {
              releaseSecondChunk = r;
            });
            secondChunkReleased = true;
            controller.enqueue(payload.slice(1024, 2048));
            controller.close();
          }
        },
      });
      return new Response(stream, {
        status: 206,
        headers: {
          'content-range': 'bytes 0-2047/4096',
          'content-length': '2048',
          etag: '"s1"',
        },
      });
    },
  });
  pool.setAdaptiveCoalesce({
    initialMs: 5,
    extendMs: 2,
    maxDeadlineMs: 15,
    maxGapBytes: 32768,
    maxSpanBytes: 4 * 1024 * 1024,
    streaming: true,
  });

  const url = 'https://cdn.example/stream.tif';
  const pFirst = pool.fetch(url, { headers: { Range: 'bytes=0-1023' } });
  const pSecond = pool.fetch(url, { headers: { Range: 'bytes=1024-2047' } });

  // First sub-range MUST resolve while second chunk is still blocked!
  const r1 = await pFirst;
  assert.equal(secondChunkReleased, false, 'first sub-range must resolve before tail chunk arrives');
  assert.equal(r1.status, 206);
  assert.equal(r1.headers.get('content-range'), 'bytes 0-1023/4096');
  const b1 = new Uint8Array(await r1.arrayBuffer());
  assert.equal(b1.byteLength, 1024);
  assert.equal(b1[0], 0);
  assert.equal(b1[1023], 255);

  // Now release the tail chunk -> second sub-range resolves
  releaseSecondChunk();
  const r2 = await pSecond;
  assert.equal(r2.status, 206);
  const b2 = new Uint8Array(await r2.arrayBuffer());
  assert.equal(b2.byteLength, 1024);
  assert.equal(b2[0], 0);
  assert.equal(originCalls, 1);

  // Subsequent request inside [0, 2047] must hit cache with 0 additional origin calls
  const r3 = await pool.fetch(url, { headers: { Range: 'bytes=512-1535' } });
  assert.equal((await r3.arrayBuffer()).byteLength, 1024);
  assert.equal(originCalls, 1);
});

test('in-flight covering span joins overlapping sub-range without duplicate origin GET', async () => {
  const payload = new Uint8Array(2048);
  for (let i = 0; i < payload.length; i++) payload[i] = (i * 7) & 0xff;

  let releaseSecondChunk;
  let originCalls = 0;
  const pool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async () => {
      originCalls += 1;
      let step = 0;
      const stream = new ReadableStream({
        async pull(controller) {
          if (step === 0) {
            step = 1;
            controller.enqueue(payload.slice(0, 1024));
          } else if (step === 1) {
            step = 2;
            await new Promise((r) => {
              releaseSecondChunk = r;
            });
            controller.enqueue(payload.slice(1024, 2048));
            controller.close();
          }
        },
      });
      return new Response(stream, {
        status: 206,
        headers: {
          'content-range': 'bytes 0-2047/4096',
          'content-length': '2048',
          etag: '"v1"',
        },
      });
    },
  });

  const url = 'https://cdn.example/overlap.tif';
  const pFull = pool.fetch(url, { headers: { Range: 'bytes=0-2047' } });

  // Wait a tick for chunk 0 (0..1023) to arrive while chunk 1 is still in flight
  await new Promise((r) => setTimeout(r, 10));

  // Sub-range inside chunk 0 resolves IMMEDIATELY from live streaming buffer with 0 origin calls
  const rEarly = await pool.fetch(url, { headers: { Range: 'bytes=256-767' } });
  assert.equal(originCalls, 1);
  const bEarly = new Uint8Array(await rEarly.arrayBuffer());
  assert.equal(bEarly.byteLength, 512);
  assert.equal(bEarly[0], payload[256]);
  assert.equal(bEarly[511], payload[767]);

  // Sub-range inside chunk 1 joins the in-flight span and resolves when chunk 1 arrives (still 1 origin call!)
  const pLate = pool.fetch(url, { headers: { Range: 'bytes=1024-1535' } });
  assert.equal(originCalls, 1);
  releaseSecondChunk();
  const [rFull, rLate] = await Promise.all([pFull, pLate]);
  assert.equal((await rFull.arrayBuffer()).byteLength, 2048);
  const bLate = new Uint8Array(await rLate.arrayBuffer());
  assert.equal(bLate.byteLength, 512);
  assert.equal(bLate[0], payload[1024]);
  assert.equal(originCalls, 1);
  assert.equal(pool.stats().inFlightSubrangeHits, 2);
});

test('Stage 7 socket-budget-aware coalescing preserves parallel sockets for <=4 large disjoint blocks and merges >4 down to budget', async () => {
  const seenRanges = [];
  const pool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async (_url, init) => {
      const r = init.headers.get('range');
      seenRanges.push(r);
      const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(r);
      const len = Number(e) - Number(s) + 1;
      return new Response(new Uint8Array(len), {
        status: 206,
        headers: { 'content-range': `bytes ${s}-${e}/16777216`, 'content-length': String(len) },
      });
    },
  });
  pool.setAdaptiveCoalesce({
    initialMs: 4,
    extendMs: 2,
    maxDeadlineMs: 12,
    maxGapBytes: 32768,
    maxSpanBytes: 4 * 1024 * 1024,
    targetParallelSpans: 4,
    minParallelSpanBytes: 256 * 1024,
    streaming: true,
  });

  // Case 1: Two adjacent disjoint 1 MiB blocks -> MUST stay 2 parallel GETs (never collapse onto 1 socket)
  const MB = 1024 * 1024;
  await Promise.all([
    pool.fetch('https://cdn.example/two.tif', { headers: { Range: `bytes=0-${MB - 1}` } }),
    pool.fetch('https://cdn.example/two.tif', { headers: { Range: `bytes=${MB}-${2 * MB - 1}` } }),
  ]);
  assert.equal(seenRanges.length, 2, '2 large disjoint blocks must stay 2 parallel GETs');

  // Case 2: Six adjacent disjoint 512 KiB blocks -> MUST merge down to exactly 4 parallel GETs
  seenRanges.length = 0;
  const H = 512 * 1024;
  await Promise.all(
    Array.from({ length: 6 }, (_, i) =>
      pool.fetch('https://cdn.example/six.tif', { headers: { Range: `bytes=${i * H}-${(i + 1) * H - 1}` } }),
    ),
  );
  assert.equal(seenRanges.length, 4, '6 large blocks must coalesce down to targetParallelSpans=4');

  // Case 3: Four adjacent tiny 32 KiB blocks -> MUST still merge aggressively into 1 GET
  seenRanges.length = 0;
  const K32 = 32 * 1024;
  await Promise.all(
    Array.from({ length: 4 }, (_, i) =>
      pool.fetch('https://cdn.example/tiny.tif', { headers: { Range: `bytes=${i * K32}-${(i + 1) * K32 - 1}` } }),
    ),
  );
  assert.equal(seenRanges.length, 1, 'tiny <256 KiB blocks must merge into 1 GET');
});

test('Stage 8 stalled-socket hedging fires hedge after hedgeMs, resolves fast, and aborts stalled primary', async () => {
  let calls = 0;
  let primaryAborted = false;
  const pool = new SharedFetchPool({
    preflightGate: false,
    hedgeMs: 25,
    baseFetch: (_url, init) => {
      calls += 1;
      const attempt = calls;
      if (attempt === 1) {
        return new Promise((_resolve, reject) => {
          init.signal.addEventListener('abort', () => {
            primaryAborted = true;
            const err = new Error('aborted');
            err.name = 'AbortError';
            reject(err);
          });
        });
      }
      return Promise.resolve(
        new Response(new Uint8Array([1, 2, 3, 4]), {
          status: 206,
          headers: { 'content-range': 'bytes 0-3/100', 'content-length': '4' },
        }),
      );
    },
  });

  const t0 = performance.now();
  const resp = await pool.fetch('https://cdn.example/stalled.tif', { headers: { Range: 'bytes=0-3' } });
  const dt = performance.now() - t0;
  const bytes = new Uint8Array(await resp.arrayBuffer());
  assert.deepEqual(Array.from(bytes), [1, 2, 3, 4]);
  assert.equal(calls, 2);
  assert.equal(primaryAborted, true, 'losing stalled primary socket must be aborted');
  assert.equal(pool.stats().hedgesFired, 1);
  assert.equal(pool.stats().hedgeWins, 1);
  assert.ok(dt < 150, `hedged fetch should complete quickly, got ${dt}ms`);
});

test('Stage 9 mid-body resume-hedging requests only remaining suffix on stall and returns intact buffer', async () => {
  const payload = new Uint8Array(1024);
  for (let i = 0; i < 1024; i++) payload[i] = (i * 13) & 0xff;

  const seenRanges = [];
  let primaryCanceled = false;

  const pool = new SharedFetchPool({
    preflightGate: false,
    bodyStallMs: 25,
    bodyMinBytesPerSec: 1024 * 1024, // 1 MiB/s threshold so 512B in 25ms (~20 KiB/s) triggers resume-hedge
    baseFetch: async (_url, init) => {
      const r = init.headers.get('range');
      seenRanges.push(r);
      if (r === 'bytes=0-1023') {
        let step = 0;
        const stream = new ReadableStream({
          async pull(controller) {
            if (step === 0) {
              step = 1;
              controller.enqueue(payload.slice(0, 512));
            } else {
              // Stall indefinitely until canceled
              await new Promise(() => {});
            }
          },
          cancel() {
            primaryCanceled = true;
          },
        });
        return new Response(stream, {
          status: 206,
          headers: { 'content-range': 'bytes 0-1023/4096', 'content-length': '1024', etag: '"v1"' },
        });
      }
      assert.equal(r, 'bytes=512-1023', 'resume-hedge must request only the remaining suffix');
      assert.equal(init.headers.get('if-match'), null, 'resume-hedge must not add If-Match (avoids CORS preflight)');
      return new Response(payload.slice(512, 1024), {
        status: 206,
        headers: { 'content-range': 'bytes 512-1023/4096', 'content-length': '512', etag: '"v1"' },
      });
    },
  });

  const resp = await pool.fetch('https://cdn.example/bodystall.tif', { headers: { Range: 'bytes=0-1023' } });
  const got = new Uint8Array(await resp.arrayBuffer());
  assert.equal(got.byteLength, 1024);
  assert.equal(got[0], payload[0]);
  assert.equal(got[511], payload[511]);
  assert.equal(got[512], payload[512]);
  assert.equal(got[1023], payload[1023]);
  assert.deepEqual(seenRanges, ['bytes=0-1023', 'bytes=512-1023']);
  assert.equal(primaryCanceled, true);
  assert.equal(pool.stats().hedgesFired, 1);
  assert.equal(pool.stats().hedgeWins, 1);
});

test('Stage 10 motion-aware coalescing window prunes aborted intermediate pan tiles and flushes immediately on moveend', async () => {
  let originCalls = 0;
  const pool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async (_url, init) => {
      originCalls += 1;
      const r = init.headers.get('range');
      const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(r);
      const len = Number(e) - Number(s) + 1;
      return new Response(new Uint8Array(len), {
        status: 206,
        headers: { 'content-range': `bytes ${s}-${e}/4096`, 'content-length': String(len) },
      });
    },
  });
  pool.setAdaptiveCoalesce({
    initialMs: 3,
    extendMs: 2,
    maxDeadlineMs: 12,
    motionInitialMs: 60,
    motionExtendMs: 30,
    motionMaxDeadlineMs: 120,
    streaming: true,
  });

  // Camera starts moving -> widened 60ms window
  pool.setMotionActive(true);
  const acOld = new AbortController();
  const pOld = pool.fetch('https://cdn.example/pan.tif', {
    headers: { Range: 'bytes=0-1023' },
    signal: acOld.signal,
  });

  // Intermediate tile is aborted 10ms later -> pruned BEFORE ever touching origin!
  await new Promise((r) => setTimeout(r, 10));
  acOld.abort();
  await assert.rejects(pOld, { name: 'AbortError' });
  assert.equal(originCalls, 0, 'aborted intermediate pan tile must never hit origin');
  assert.equal(pool.stats().prunedBeforeDispatch, 1);

  // Target viewport tile arrives, then camera stops (moveend) -> flushes IMMEDIATELY (<15ms, not 60ms!)
  const t0 = performance.now();
  const pTarget = pool.fetch('https://cdn.example/pan.tif', {
    headers: { Range: 'bytes=1024-2047' },
  });
  pool.setMotionActive(false);
  const resp = await pTarget;
  const dt = performance.now() - t0;
  assert.equal((await resp.arrayBuffer()).byteLength, 1024);
  assert.equal(originCalls, 1);
  assert.ok(dt < 30, `moveend must flush immediately without waiting 60ms, got ${dt}ms`);
});

test('Stage 9 resume-hedging rejects mismatched ETag and skips validatorless responses', async () => {
  const v1 = new Uint8Array(1024).fill(0x11);
  const v2 = new Uint8Array(1024).fill(0x22);
  let releasePrimary = null;

  const pool = new SharedFetchPool({
    preflightGate: false,
    bodyStallMs: 20,
    bodyMinBytesPerSec: 1024 * 1024,
    baseFetch: async (_url, init) => {
      if (init.headers.get('range') === 'bytes=0-1023') {
        let step = 0;
        return new Response(
          new ReadableStream({
            async pull(c) {
              if (step++ === 0) c.enqueue(v1.slice(0, 512));
              else {
                await new Promise((r) => (releasePrimary = r));
                c.enqueue(v1.slice(512));
                c.close();
              }
            },
          }),
          { status: 206, headers: { 'content-range': 'bytes 0-1023/4096', 'content-length': '1024', etag: '"v1"' } },
        );
      }
      setTimeout(() => releasePrimary?.(), 10);
      return new Response(v2.slice(512), {
        status: 206,
        headers: { 'content-range': 'bytes 512-1023/4096', 'content-length': '512', etag: '"v2"' },
      });
    },
  });

  const got = new Uint8Array(
    await (await pool.fetch('https://cdn.example/ver.tif', { headers: { Range: 'bytes=0-1023' } })).arrayBuffer(),
  );
  assert.equal(got[0], 0x11);
  assert.equal(got[512], 0x11, 'must never splice mismatched-ETag bytes');
  assert.equal(pool.stats().hedgeWins, 0);
});

test('Wave-packer splits staircase-overlapping spans into disjoint wire GETs with zero duplicate bytes and intact streaming reassembly', async () => {
  const totalBytes = 5 * 1024 * 1024;
  const backing = new Uint8Array(totalBytes);
  for (let i = 0; i < totalBytes; i += 4096) {
    backing[i] = (i >>> 12) & 0xff;
    backing[i + 1] = ((i >>> 12) * 31) & 0xff;
  }

  const seenRanges = [];
  let wireBytes = 0;
  const pool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async (_url, init) => {
      const r = parseExplicitRange(init.headers.get('range'));
      seenRanges.push(r);
      const slice = backing.subarray(r.start, r.end + 1);
      wireBytes += slice.byteLength;
      return new Response(slice, {
        status: 206,
        headers: {
          'content-range': `bytes ${r.start}-${r.end}/${totalBytes}`,
          'content-length': String(slice.byteLength),
          etag: '"wp-v1"',
        },
      });
    },
  });
  pool.setAdaptiveCoalesce({
    initialMs: 3,
    extendMs: 2,
    maxDeadlineMs: 10,
    maxGapBytes: 32 * 1024,
    maxSpanBytes: 4 * 1024 * 1024,
    targetParallelSpans: 6,
    balanceSpans: true,
    minSplitSpanBytes: 1536 * 1024,
    streaming: true,
  });

  // Staircase of 5 overlapping 1.6 MiB ranges spanning 4.8 MiB (> 4 MiB maxSpanBytes)
  const K800 = 800 * 1024;
  const reqs = [
    [0, 2 * K800 - 1],
    [1 * K800, 3 * K800 - 1],
    [2 * K800, 4 * K800 - 1],
    [3 * K800, 5 * K800 - 1],
    [4 * K800, 6 * K800 - 1],
  ];
  const resps = await Promise.all(
    reqs.map(([s, e]) =>
      pool.fetch('https://cdn.example/staircase.tif', { headers: { Range: `bytes=${s}-${e}` } }),
    ),
  );

  // Wire ranges must be strictly disjoint and total wire bytes == exact union size (4800 KiB)
  seenRanges.sort((a, b) => a.start - b.start);
  assert.ok(seenRanges.length >= 2 && seenRanges.length <= 6, `expected 2..6 balanced spans, got ${seenRanges.length}`);
  for (let i = 1; i < seenRanges.length; i++) {
    assert.ok(seenRanges[i].start > seenRanges[i - 1].end, 'split wire spans must be strictly disjoint');
  }
  assert.equal(wireBytes, 6 * K800, 'zero duplicate bytes over the wire');

  // Every consumer (including straddling consumers) must receive exact bytes
  for (let i = 0; i < reqs.length; i++) {
    const [s, e] = reqs[i];
    const buf = new Uint8Array(await resps[i].arrayBuffer());
    assert.equal(buf.byteLength, e - s + 1);
    assert.equal(buf[0], backing[s]);
    assert.equal(buf[buf.byteLength - 4096], backing[s + buf.byteLength - 4096]);
  }
});

test('Wave-packer preserves ref-counted AbortController hygiene across split wire spans', async () => {
  const abortedRanges = [];
  const resolvers = [];
  const pool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: (_url, init) => {
      const r = parseExplicitRange(init.headers.get('range'));
      return new Promise((resolve, reject) => {
        init.signal.addEventListener('abort', () => {
          abortedRanges.push(r);
          const err = new Error('aborted');
          err.name = 'AbortError';
          reject(err);
        });
        resolvers.push(() => {
          const len = r.end - r.start + 1;
          resolve(
            new Response(new Uint8Array(len), {
              status: 206,
              headers: { 'content-range': `bytes ${r.start}-${r.end}/8388608`, 'content-length': String(len), etag: '"a1"' },
            }),
          );
        });
      });
    },
  });
  pool.setAdaptiveCoalesce({
    initialMs: 2,
    extendMs: 1,
    maxDeadlineMs: 8,
    maxSpanBytes: 4 * 1024 * 1024,
    targetParallelSpans: 2,
    balanceSpans: true,
    minSplitSpanBytes: 1024 * 1024,
    streaming: true,
  });

  const MB = 1024 * 1024;
  const acLeft = new AbortController();
  const acStraddle = new AbortController();
  // 0..1M (left only) + 0.5M..2.5M (straddles midpoint) -> splits into 2 wire spans
  const pLeft = pool.fetch('https://cdn.example/abort-split.tif', {
    headers: { Range: `bytes=0-${MB - 1}` },
    signal: acLeft.signal,
  });
  const pStraddle = pool.fetch('https://cdn.example/abort-split.tif', {
    headers: { Range: `bytes=${0.5 * MB}-${2.5 * MB - 1}` },
    signal: acStraddle.signal,
  });

  await new Promise((r) => setTimeout(r, 15));
  assert.equal(resolvers.length, 2, 'must dispatch 2 split wire spans');

  // Aborting only pLeft must preserve both wire spans (pStraddle still needs both!)
  acLeft.abort();
  await assert.rejects(pLeft, { name: 'AbortError' });
  assert.equal(abortedRanges.length, 0, 'aborting one consumer must not abort shared split spans');

  // Aborting the final live consumer (pStraddle) must abort BOTH wire spans
  acStraddle.abort();
  await assert.rejects(pStraddle, { name: 'AbortError' });
  assert.equal(abortedRanges.length, 2, 'aborting final consumer must abort every split wire span');
});

test('Wave-packer falls back to single coherent fetch when split sub-spans return mismatched ETags', async () => {
  const MB = 1024 * 1024;
  let calls = 0;
  const pool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async (_url, init) => {
      calls += 1;
      const r = parseExplicitRange(init.headers.get('range'));
      const len = r.end - r.start + 1;
      // First split span returns v1, second returns v2, fallback single fetch returns v2
      const etag = calls === 1 ? '"v1"' : '"v2"';
      const fill = calls === 1 ? 0x11 : 0x22;
      return new Response(new Uint8Array(len).fill(fill), {
        status: 206,
        headers: { 'content-range': `bytes ${r.start}-${r.end}/${4 * MB}`, 'content-length': String(len), etag },
      });
    },
  });
  pool.setAdaptiveCoalesce({
    initialMs: 2,
    extendMs: 1,
    maxDeadlineMs: 8,
    maxSpanBytes: 4 * 1024 * 1024,
    targetParallelSpans: 2,
    balanceSpans: true,
    minSplitSpanBytes: 1024 * 1024,
    streaming: true,
  });

  const resp = await pool.fetch('https://cdn.example/etag-split.tif', {
    headers: { Range: `bytes=0-${2 * MB - 1}` },
  });
  const buf = new Uint8Array(await resp.arrayBuffer());
  assert.equal(resp.headers.get('etag'), '"v2"');
  assert.equal(buf[0], 0x22);
  assert.equal(buf[buf.byteLength - 1], 0x22);
  assert.equal(calls, 3, '2 mismatched split spans + 1 coherent fallback fetch');
});

test('Wave-packer cold header fast-path dispatches on microtask and orders warm-socket dispatch cleanly', async () => {
  const dispatchOrder = [];
  const pool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async (url, init) => {
      const r = parseExplicitRange(init.headers.get('range'));
      const len = r.end - r.start + 1;
      dispatchOrder.push({ url, start: r.start, end: r.end, len });
      return new Response(new Uint8Array(len), {
        status: 206,
        headers: { 'content-range': `bytes ${r.start}-${r.end}/16777216`, 'content-length': String(len) },
      });
    },
  });
  pool.setAdaptiveCoalesce({
    initialMs: 30,
    extendMs: 2,
    maxDeadlineMs: 40,
    maxGapBytes: 32 * 1024,
    maxSpanBytes: 4 * 1024 * 1024,
    targetParallelSpans: 5,
    balanceSpans: true,
    minSplitSpanBytes: 2400 * 1024,
    headerFastPath: true,
    streaming: true,
  });

  // 1. Cold header probe (start === 0) must dispatch immediately via microtask (before setTimeout(0))
  const hdrPromise = pool.fetch('https://s3.example/B08.tif', { headers: { Range: 'bytes=0-131071' } });
  let enteredBeforeTimer = false;
  await new Promise((r) => setTimeout(() => {
    enteredBeforeTimer = dispatchOrder.length > 0;
    r();
  }, 0));
  await hdrPromise;
  assert.equal(enteredBeforeTimer, true, 'cold header fast-path must enter baseFetch before setTimeout(0)');

  // 2. Symmetric disjoint spans dispatch earliest-arriving (center-viewport) span first
  dispatchOrder.length = 0;
  pool.setAdaptiveCoalesce({
    initialMs: 4,
    extendMs: 1,
    maxDeadlineMs: 10,
    maxGapBytes: 32 * 1024,
    maxSpanBytes: 4 * 1024 * 1024,
    targetParallelSpans: 5,
    balanceSpans: true,
    minSplitSpanBytes: 2400 * 1024,
    headerFastPath: true,
    streaming: true,
  });
  const MB = 1024 * 1024;
  await Promise.all([
    pool.fetch('https://s3.example/rgb.tif', { headers: { Range: `bytes=${4 * MB}-${5 * MB - 1}` } }),
    pool.fetch('https://s3.example/rgb.tif', { headers: { Range: `bytes=${1 * MB}-${2 * MB - 1}` } }),
  ]);
  assert.deepEqual(
    dispatchOrder.map((d) => d.start / MB),
    [4, 1],
    'symmetric spans must dispatch earliest-arriving center span first',
  );

  // 3. Even when later span is larger, strict center-first (minSeq) keeps center tiles on the warm socket
  dispatchOrder.length = 0;
  await Promise.all([
    pool.fetch('https://s3.example/dem.tif', { headers: { Range: `bytes=${1 * MB}-${2 * MB - 1}` } }),
    pool.fetch('https://s3.example/dem.tif', { headers: { Range: `bytes=${6 * MB}-${8 * MB - 1}` } }),
  ]);
  assert.deepEqual(
    dispatchOrder.map((d) => d.len / MB),
    [1, 2],
    'strict center-first must preserve earliest-arriving center span on warm keep-alive socket',
  );
});

test('W1 review fixes: split truncation rejects, EOF 416 assembles prefix, validatorless reloads, and sibling aborts', async () => {
  // 1. Short left part in a split range must reject (never return zero-filled hole)
  for (const totalStr of ['8', '*']) {
    const pool = new SharedFetchPool({
      preflightGate: false,
      baseFetch: async (_url, init) => {
        const [, s, e] = /^bytes=(\d+)-(\d+)$/.exec(init.headers.get('range'));
        const start = Number(s);
        const end = Number(e);
        if (start === 0) {
          // Mid-file truncation: only 2 of 4 bytes returned
          return new Response(new Uint8Array([1, 1]), {
            status: 206,
            headers: { 'content-range': `bytes 0-1/${totalStr}`, 'content-length': '2', etag: '"v1"' },
          });
        }
        const len = end - start + 1;
        return new Response(new Uint8Array(len).fill(2), {
          status: 206,
          headers: { 'content-range': `bytes ${start}-${end}/${totalStr}`, 'content-length': String(len), etag: '"v1"' },
        });
      },
    });
    pool.setAdaptiveCoalesce({
      initialMs: 2, extendMs: 1, maxDeadlineMs: 8, maxGapBytes: 4, maxSpanBytes: 8,
      targetParallelSpans: 2, balanceSpans: true, minSplitSpanBytes: 6, headerFastPath: false, streaming: true,
    });
    await assert.rejects(
      pool.fetch('https://s3.example/trunc.tif', { headers: { Range: 'bytes=0-7' } }),
      /Truncated split range/,
      `short left part (total=${totalStr}) must reject`,
    );
  }

  // 2. Valid EOF read on a split range (0-7 on a 3-byte file -> 206 0-2/3 + 416 */3) in both orders
  for (const delayLeftMs of [0, 15]) {
    const pool = new SharedFetchPool({
      preflightGate: false,
      baseFetch: async (_url, init) => {
        const [, s] = /^bytes=(\d+)-(\d+)$/.exec(init.headers.get('range'));
        if (Number(s) === 0) {
          if (delayLeftMs > 0) await new Promise((r) => setTimeout(r, delayLeftMs));
          return new Response(new Uint8Array([10, 20, 30]), {
            status: 206,
            headers: { 'content-range': 'bytes 0-2/3', 'content-length': '3', etag: '"eof"' },
          });
        }
        return new Response(null, { status: 416, headers: { 'content-range': 'bytes */3' } });
      },
    });
    pool.setAdaptiveCoalesce({
      initialMs: 2, extendMs: 1, maxDeadlineMs: 8, maxGapBytes: 4, maxSpanBytes: 8,
      targetParallelSpans: 2, balanceSpans: true, minSplitSpanBytes: 6, headerFastPath: false, streaming: true,
    });
    const resp = await pool.fetch('https://s3.example/eof.tif', { headers: { Range: 'bytes=0-7' } });
    assert.equal(resp.status, 206);
    assert.deepEqual(Array.from(new Uint8Array(await resp.arrayBuffer())), [10, 20, 30]);
  }

  // 3. Validatorless split parts fall back to a plain single GET (not cache:'reload'), abort sibling, and disable future splits
  let siblingAborted = false;
  const vlessCalls = [];
  const vlessPool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async (_url, init) => {
      const r = init.headers.get('range');
      vlessCalls.push({ r, cache: init.cache });
      if (r === 'bytes=0-7') {
        return new Response(new Uint8Array([9, 9, 9, 9, 9, 9, 9, 9]), {
          status: 206,
          headers: { 'content-range': 'bytes 0-7/16', 'content-length': '8' },
        });
      }
      if (r === 'bytes=8-15') {
        return new Response(new Uint8Array([8, 8, 8, 8, 8, 8, 8, 8]), {
          status: 206,
          headers: { 'content-range': 'bytes 8-15/16', 'content-length': '8' },
        });
      }
      if (r === 'bytes=0-3') {
        return new Response(new Uint8Array([1, 1, 1, 1]), {
          status: 206,
          headers: { 'content-range': 'bytes 0-3/16', 'content-length': '4' }, // no strong ETag
        });
      }
      return new Promise((_res, rej) => {
        init.signal?.addEventListener('abort', () => {
          siblingAborted = true;
          rej(Object.assign(new Error('aborted'), { name: 'AbortError' }));
        });
      });
    },
  });
  vlessPool.setAdaptiveCoalesce({
    initialMs: 2, extendMs: 1, maxDeadlineMs: 8, maxGapBytes: 4, maxSpanBytes: 8,
    targetParallelSpans: 2, balanceSpans: true, minSplitSpanBytes: 6, headerFastPath: false, streaming: true,
  });
  const vResp = await vlessPool.fetch('https://s3.example/noval.tif', { headers: { Range: 'bytes=0-7' } });
  const fbCall = vlessCalls.find((c) => c.r === 'bytes=0-7');
  assert.ok(fbCall && fbCall.cache !== 'reload', 'missing strong ETag must fall back to plain GET without cache:reload');
  assert.equal(siblingAborted, true, 'sibling wire GET must be aborted on validatorless fallback');
  assert.deepEqual(Array.from(new Uint8Array(await vResp.arrayBuffer())), [9, 9, 9, 9, 9, 9, 9, 9]);
  // Subsequent request on the same URL must not be split
  vlessCalls.length = 0;
  const vResp2 = await vlessPool.fetch('https://s3.example/noval.tif', { headers: { Range: 'bytes=8-15' } });
  assert.deepEqual(vlessCalls.map((c) => c.r), ['bytes=8-15'], 'remembered no-strong-ETag URL must not split');
  assert.deepEqual(Array.from(new Uint8Array(await vResp2.arrayBuffer())), [8, 8, 8, 8, 8, 8, 8, 8]);
});

test('W1 review fixes: suffix hedge rejects wrong Content-Range start, header hedge keeps post-header abort, motion+headerFastPath flushes once, oversized lone range not split', async () => {
  // 1. Suffix resume-hedge returning wrong Content-Range start (bytes 0-...) must be rejected
  const payload = new Uint8Array(1024);
  for (let i = 0; i < 1024; i++) payload[i] = (i * 7 + 3) & 0xff;
  let callNum = 0;
  const hedgePool = new SharedFetchPool({
    preflightGate: false,
    bodyStallMs: 30,
    bodyMinBytesPerSec: 1024 * 1024,
    baseFetch: async (_url, init) => {
      callNum += 1;
      if (callNum === 1) {
        let sent = 0;
        const stream = new ReadableStream({
          async pull(ctrl) {
            if (sent === 0) {
              ctrl.enqueue(payload.slice(0, 512));
              sent = 512;
            } else {
              await new Promise((r) => setTimeout(r, 80));
              ctrl.enqueue(payload.slice(512, 1024));
              ctrl.close();
            }
          },
        });
        return new Response(stream, {
          status: 206,
          headers: { 'content-range': 'bytes 0-1023/4096', 'content-length': '1024', etag: '"v1"' },
        });
      }
      // Buggy origin returns bytes starting at 0 instead of 512!
      return new Response(new Uint8Array(512).fill(0xee), {
        status: 206,
        headers: { 'content-range': 'bytes 0-511/4096', 'content-length': '512', etag: '"v1"' },
      });
    },
  });
  const hResp = await hedgePool.fetch('https://s3.example/badhedge.tif', { headers: { Range: 'bytes=0-1023' } });
  assert.deepEqual(new Uint8Array(await hResp.arrayBuffer()), payload, 'wrong-start hedge must not corrupt primary');

  // 2. Header hedge preserves parent abort signal after winning headers arrive
  let winnerAborted = false;
  const acPool = new SharedFetchPool({
    preflightGate: false,
    hedgeMs: 200,
    baseFetch: async (_url, init) => {
      init.signal?.addEventListener('abort', () => { winnerAborted = true; });
      const stream = new ReadableStream({ pull() { return new Promise(() => {}); } });
      return new Response(stream, {
        status: 206,
        headers: { 'content-range': 'bytes 0-1023/4096' }, // chunked, no content-length
      });
    },
  });
  const callerAc = new AbortController();
  const p = acPool.fetch('https://s3.example/chunked.tif', {
    headers: { Range: 'bytes=0-1023' },
    signal: callerAc.signal,
  });
  await new Promise((r) => setTimeout(r, 20));
  callerAc.abort();
  await assert.rejects(p, /Abort/);
  assert.equal(winnerAborted, true, 'winning header-hedged transport must receive post-header abort');

  // 3. setMotionActive(true->false) before headerFastPath microtask flushes only once
  let motionOriginCalls = 0;
  const mPool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async () => {
      motionOriginCalls += 1;
      return new Response(new Uint8Array(16), {
        status: 206,
        headers: { 'content-range': 'bytes 0-15/64', 'content-length': '16', etag: '"m1"' },
      });
    },
  });
  mPool.setAdaptiveCoalesce({
    initialMs: 10, extendMs: 5, maxDeadlineMs: 30, motionInitialMs: 50, motionMaxDeadlineMs: 100,
    headerFastPath: true, streaming: true,
  });
  const mp = mPool.fetch('https://s3.example/motion.tif', { headers: { Range: 'bytes=0-15' } });
  mPool.setMotionActive(true);
  mPool.setMotionActive(false);
  await mp;
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(motionOriginCalls, 1, 'headerFastPath + motion end must flush only once');

  // 4. Lone oversized individual range (> maxSpanBytes) is not split recursively
  const bigRanges = [];
  const bigPool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async (_url, init) => {
      bigRanges.push(init.headers.get('range'));
      return new Response(new Uint8Array(32), {
        status: 200,
        headers: { 'content-length': '32' },
      });
    },
  });
  bigPool.setAdaptiveCoalesce({
    initialMs: 2, extendMs: 1, maxDeadlineMs: 8, maxSpanBytes: 1024,
    targetParallelSpans: 4, balanceSpans: true, minSplitSpanBytes: 512, headerFastPath: false, streaming: true,
  });
  const bigResp = await bigPool.fetch('https://s3.example/huge.tif', { headers: { Range: 'bytes=0-999999999' } });
  assert.equal(bigResp.status, 200);
  assert.deepEqual(bigRanges, ['bytes=0-999999999'], 'oversized lone range must not be split');
});

test('PR #2662 review fixes: weak ETag fallback, 503 hedge, all-416 split, oversized overlap, mismatch reload, per-origin hedge budget', async () => {
  // 1. Weak ETag (W/"a") on both split parts must NOT splice into a 206; falls back to single GET
  const weakRanges = [];
  const weakPool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async (_url, init) => {
      const r = init.headers.get('range');
      weakRanges.push(r);
      if (r === 'bytes=0-7') {
        return new Response(new Uint8Array(8).fill(0x77), {
          status: 206,
          headers: { 'content-range': 'bytes 0-7/16', 'content-length': '8', etag: 'W/"a"' },
        });
      }
      const { start, end } = parseExplicitRange(r);
      return new Response(new Uint8Array(end - start + 1).fill(start === 0 ? 0x11 : 0x22), {
        status: 206,
        headers: { 'content-range': `bytes ${start}-${end}/16`, 'content-length': String(end - start + 1), etag: 'W/"a"' },
      });
    },
  });
  weakPool.setAdaptiveCoalesce({
    initialMs: 2, extendMs: 1, maxDeadlineMs: 8, maxGapBytes: 4, maxSpanBytes: 8,
    targetParallelSpans: 2, balanceSpans: true, minSplitSpanBytes: 6, headerFastPath: false, streaming: true,
  });
  const weakResp = await weakPool.fetch('https://s3.example/weak.tif', { headers: { Range: 'bytes=0-7' } });
  assert.ok(weakRanges.includes('bytes=0-7'), 'weak ETag split must fall back to single GET');
  assert.deepEqual(Array.from(new Uint8Array(await weakResp.arrayBuffer())), Array(8).fill(0x77));

  // 2. Fast 503 hedge racing slower 206 primary keeps primary alive and returns 206
  let hedgeCall = 0;
  let primaryAborted = false;
  const errHedgePool = new SharedFetchPool({
    preflightGate: false,
    hedgeMs: 15,
    baseFetch: async (_url, init) => {
      hedgeCall += 1;
      if (hedgeCall === 1) {
        init.signal?.addEventListener('abort', () => { primaryAborted = true; });
        await new Promise((r) => setTimeout(r, 50));
        return new Response(new Uint8Array([4, 5, 6, 7]), {
          status: 206,
          headers: { 'content-range': 'bytes 0-3/8', 'content-length': '4', etag: '"ok"' },
        });
      }
      return new Response('busy', { status: 503 });
    },
  });
  const ehResp = await errHedgePool.fetch('https://s3.example/slow.tif', { headers: { Range: 'bytes=0-3' } });
  assert.equal(ehResp.status, 206, 'fast 503 hedge must not override live 206 primary');
  assert.equal(primaryAborted, false, '503 hedge must not abort primary');
  assert.equal(errHedgePool.stats().hedgeWins, 0, '503 hedge must not count as a hedge win');
  assert.deepEqual(Array.from(new Uint8Array(await ehResp.arrayBuffer())), [4, 5, 6, 7]);

  // 3. All-416 split (bytes=8-15 on a 3-byte object) returns 416 with Content-Range: bytes */3
  const eof416Pool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async () => new Response(null, { status: 416, headers: { 'content-range': 'bytes */3' } }),
  });
  eof416Pool.setAdaptiveCoalesce({
    initialMs: 2, extendMs: 1, maxDeadlineMs: 8, maxGapBytes: 4, maxSpanBytes: 8,
    targetParallelSpans: 2, balanceSpans: true, minSplitSpanBytes: 6, headerFastPath: false, streaming: true,
  });
  const r416 = await eof416Pool.fetch('https://s3.example/tiny.tif', { headers: { Range: 'bytes=8-15' } });
  assert.equal(r416.status, 416);
  assert.equal(r416.headers.get('content-range'), 'bytes */3');

  // 4. Oversized request (> maxSpanBytes) overlapping a normal tile stays on single-fetch path
  const ovRanges = [];
  const ovPool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async (_url, init) => {
      const r = init.headers.get('range');
      ovRanges.push(r);
      if (r === 'bytes=500-999999') {
        return new Response(new Uint8Array(16), { status: 200, headers: { 'content-length': '16' } });
      }
      const { start, end } = parseExplicitRange(r);
      return new Response(new Uint8Array(end - start + 1).fill(0x33), {
        status: 206,
        headers: { 'content-range': `bytes ${start}-${end}/1000000`, 'content-length': String(end - start + 1), etag: '"ov"' },
      });
    },
  });
  ovPool.setAdaptiveCoalesce({
    initialMs: 3, extendMs: 1, maxDeadlineMs: 10, maxGapBytes: 16, maxSpanBytes: 1024,
    targetParallelSpans: 4, balanceSpans: true, minSplitSpanBytes: 512, headerFastPath: false, streaming: true,
  });
  const [ovSmall, ovBig] = await Promise.all([
    ovPool.fetch('https://s3.example/ov.tif', { headers: { Range: 'bytes=100-600' } }),
    ovPool.fetch('https://s3.example/ov.tif', { headers: { Range: 'bytes=500-999999' } }),
  ]);
  assert.equal(ovSmall.status, 206);
  assert.equal(ovBig.status, 200);
  assert.deepEqual(ovRanges.sort(), ['bytes=100-600', 'bytes=500-999999'], 'oversized overlapping item must stay isolated');

  // 5. Actual strong ETag mismatch uses cache:'reload' and invalidates cached URL
  const mmCaches = [];
  let mmPart = 0;
  const mmPool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async (_url, init) => {
      mmCaches.push({ r: init.headers.get('range'), cache: init.cache });
      const { start, end } = parseExplicitRange(init.headers.get('range'));
      const len = end - start + 1;
      if (init.cache === 'reload') {
        return new Response(new Uint8Array(len).fill(0xbb), {
          status: 206,
          headers: { 'content-range': `bytes ${start}-${end}/32`, 'content-length': String(len), etag: '"v2"' },
        });
      }
      mmPart += 1;
      const etag = mmPart === 1 ? '"v1"' : '"v2"';
      return new Response(new Uint8Array(len).fill(mmPart === 1 ? 0xaa : 0xbb), {
        status: 206,
        headers: { 'content-range': `bytes ${start}-${end}/32`, 'content-length': String(len), etag },
      });
    },
  });
  // Seed cache with v1 so we can verify invalidation on mismatch
  await mmPool.fetch('https://s3.example/mm.tif', { headers: { Range: 'bytes=16-19' } });
  mmPart = 0;
  mmCaches.length = 0;
  mmPool.setAdaptiveCoalesce({
    initialMs: 2, extendMs: 1, maxDeadlineMs: 8, maxGapBytes: 4, maxSpanBytes: 8,
    targetParallelSpans: 2, balanceSpans: true, minSplitSpanBytes: 6, headerFastPath: false, streaming: true,
  });
  const mmResp = await mmPool.fetch('https://s3.example/mm.tif', { headers: { Range: 'bytes=0-7' } });
  assert.equal(mmResp.headers.get('etag'), '"v2"');
  assert.ok(mmCaches.some((c) => c.r === 'bytes=0-7' && c.cache === 'reload'), 'mismatch must use cache:reload');
  assert.ok(mmPool.stats().versionInvalidations >= 1, 'mismatch must invalidate cached URL entries');

  // 6. Per-origin hedge budget: 6 active flights on origin A do NOT block hedging on origin B
  let originBCalls = 0;
  const releaseOriginA = [];
  const twoOriginPool = new SharedFetchPool({
    preflightGate: false,
    hedgeMs: 15,
    baseFetch: async (url, init) => {
      if (url.startsWith('https://a.example/')) {
        return new Promise((res) => {
          releaseOriginA.push(() =>
            res(new Response(new Uint8Array(4), {
              status: 206,
              headers: { 'content-range': 'bytes 0-3/8', 'content-length': '4' },
            })),
          );
        });
      }
      originBCalls += 1;
      if (originBCalls === 1) {
        return new Promise((_res, rej) => {
          init.signal?.addEventListener('abort', () =>
            rej(Object.assign(new Error('aborted'), { name: 'AbortError' })),
          );
        });
      }
      return new Response(new Uint8Array([7, 7, 7, 7]), {
        status: 206,
        headers: { 'content-range': 'bytes 0-3/8', 'content-length': '4' },
      });
    },
  });
  const aPromises = Array.from({ length: 6 }, (_, i) =>
    twoOriginPool.fetch(`https://a.example/f${i}.tif`, { headers: { Range: 'bytes=0-3' } }),
  );
  const bResp = await twoOriginPool.fetch('https://b.example/tile.tif', { headers: { Range: 'bytes=0-3' } });
  assert.equal(bResp.status, 206);
  assert.equal(originBCalls, 2, 'origin B hedge must fire even when origin A has 6 active flights');
  assert.equal(twoOriginPool.stats().hedgeWins, 1);
  for (const fn of releaseOriginA) fn();
  await Promise.all(aPromises);
});

test('in-flight cache:reload singleflights concurrent callers but never coalesces across invalidation', async () => {
  const url = 'https://zarr.example/store/zarr.json';
  let calls = 0;
  let releaseFirst;
  const firstEntered = new Promise((r) => { releaseFirst = r; });
  let resolveFirstFetch;
  const pool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async () => {
      calls += 1;
      if (calls === 1) {
        releaseFirst();
        return new Promise((res) => {
          resolveFirstFetch = () =>
            res(new Response('{"v":1}', { status: 200, headers: { 'content-type': 'application/json', etag: '"v1"' } }));
        });
      }
      return new Response('{"v":2}', { status: 200, headers: { 'content-type': 'application/json', etag: '"v2"' } });
    },
  });

  // Two concurrent reload requests share a single origin GET.
  const p1 = pool.fetch(url, { cache: 'reload' });
  await firstEntered;
  const p2 = pool.fetch(url, { cache: 'reload' });
  assert.equal(calls, 1, 'concurrent identical cache:reload must singleflight');

  // Explicit invalidation while reload is in flight must prevent a new reload from joining it.
  pool.invalidateUrl(url);
  const p3 = pool.fetch(url, { cache: 'reload' });
  assert.equal(calls, 2, 'post-invalidation cache:reload must dispatch a fresh origin GET');

  resolveFirstFetch();
  const [r1, r2, r3] = await Promise.all([p1, p2, p3]);
  assert.equal(await r1.text(), '{"v":1}');
  assert.equal(await r2.text(), '{"v":1}');
  assert.equal(await r3.text(), '{"v":2}');
});

test('credentials, mode, and authorization headers isolate concurrent GETs, cached bytes, and adaptive groups', async () => {
  const url = 'https://cdn.example/private/data';
  const contexts = [
    { credentials: 'include', mode: 'cors' },
    { credentials: 'omit', mode: 'cors' },
    { credentials: 'include', mode: 'same-origin' },
    { credentials: 'same-origin', mode: 'cors' },
    { auth: 'Bearer A', proxy: 'Basic P' },
    { auth: 'Bearer B', proxy: 'Basic P' },
    { auth: 'Bearer A', proxy: 'Basic Q' },
  ];
  for (const adaptive of [false, true]) {
    let calls = 0;
    const pool = new SharedFetchPool({
      baseFetch: async (_, { credentials, mode, headers }) => {
        calls++;
        const id = contexts.findIndex(ctx => (ctx.credentials ?? 'same-origin') === credentials &&
          (ctx.mode ?? 'cors') === mode && (ctx.auth ?? null) === headers.get('authorization') &&
          (ctx.proxy ?? null) === headers.get('proxy-authorization'));
        assert.ok(id >= 0);
        const { start, end } = parseExplicitRange(headers.get('range'));
        return new Response(new Uint8Array(end - start + 1).fill(id), {
          status: 206,
          headers: { 'Content-Range': `bytes ${start}-${end}/100`, ETag: `"${id}"` },
        });
      },
    });
    if (adaptive) pool.setAdaptiveCoalesce({ initialMs: 2, extendMs: 1, maxDeadlineMs: 4 });
    const fetchBytes = async (context, range) => {
      const { auth, proxy, ...init } = context;
      const headers = { Range: range };
      if (auth) headers.Authorization = auth;
      if (proxy) headers['Proxy-Authorization'] = proxy;
      const response = await pool.fetch(url, { ...init, headers });
      return [...new Uint8Array(await response.arrayBuffer())];
    };
    const results = await Promise.all(contexts.map(ctx => fetchBytes(ctx, 'bytes=0-3')));
    assert.deepEqual(results, contexts.map((_, i) => Array(4).fill(i)));
    for (const [i, ctx] of contexts.entries()) {
      assert.deepEqual(await fetchBytes(ctx, 'bytes=1-1'), [i]);
    }
    assert.deepEqual(await fetchBytes({}, 'bytes=1-1'), [3]);
    assert.deepEqual(await fetchBytes({ auth: ' Bearer A ', proxy: 'Basic P' }, 'bytes=1-1'), [4]);
    assert.equal(calls, contexts.length);
    assert.equal(pool.invalidateUrl(url), contexts.length);
    await Promise.all(contexts.map(ctx => fetchBytes(ctx, 'bytes=1-1')));
    assert.equal(calls, 2 * contexts.length);
    assert.equal(pool.invalidatePrefix('https://cdn.example/private'), contexts.length);
  }
});

test('known suffix joins a covering flight and caches its own returned extent after a resize', async () => {
  const url = 'https://cdn.example/tail';
  let size = 16;
  const calls = [];
  let release;
  const pause = new Promise(resolve => { release = resolve; });
  const pool = new SharedFetchPool({
    baseFetch: async (_, { headers }) => {
      const range = headers.get('range');
      calls.push(range);
      if (range === 'bytes=8-15') await pause;
      const { start, end } = range === 'bytes=-6'
        ? { start: size - 6, end: size - 1 }
        : parseExplicitRange(range);
      return new Response(Uint8Array.from({ length: end - start + 1 }, (_, i) => start + i), {
        status: 206,
        headers: { 'Content-Range': `bytes ${start}-${end}/${size}`, ETag: `"${size}"` },
      });
    },
  });
  const get = range => pool.fetch(url, { headers: { Range: range } });
  const bytes = async range => [...new Uint8Array(await (await get(range)).arrayBuffer())];
  await get('bytes=0-0');
  const wide = get('bytes=8-15');
  const joined = get('bytes=-4');
  release();
  await wide;
  assert.deepEqual([...new Uint8Array(await (await joined).arrayBuffer())], [12, 13, 14, 15]);
  assert.equal(pool.stats().inFlightSubrangeHits, 1);
  assert.deepEqual(await bytes('bytes=-3'), [13, 14, 15]);

  size = 24;
  await get('bytes=16-16'); // Observe a new validator and total.
  assert.deepEqual(await bytes('bytes=-6'), [18, 19, 20, 21, 22, 23]);
  assert.deepEqual(await bytes('bytes=18-23'), [18, 19, 20, 21, 22, 23]);
  assert.deepEqual(await bytes('bytes=-3'), [21, 22, 23]);
  assert.deepEqual(calls, ['bytes=0-0', 'bytes=8-15', 'bytes=16-16', 'bytes=-6']);
});

test('full-body size resolves suffixes longer than the representation', async () => {
  let calls = 0;
  const pool = new SharedFetchPool({ baseFetch: async () => {
    calls++;
    return new Response('abcd');
  } });
  const url = 'https://cdn.example/full';
  await pool.fetch(url);
  const response = await pool.fetch(url, { headers: { Range: 'bytes=-100' } });
  assert.equal(response.status, 206);
  assert.equal(response.headers.get('content-range'), 'bytes 0-3/4');
  assert.equal(await response.text(), 'abcd');
  assert.equal(calls, 1);
});

test('sorted span lookup finds an earlier enclosing span through nested spans and expiry', async () => {
  let calls = 0;
  let now = 0;
  const pool = new SharedFetchPool({
    now: () => now,
    baseFetch: async (_, { headers }) => {
      calls++;
      const { start, end } = parseExplicitRange(headers.get('range'));
      return new Response(Uint8Array.from({ length: end - start + 1 }, (_, i) => (start + i) % 251), {
        status: 206,
        headers: {
          'Content-Range': `bytes ${start}-${end}/512`,
          'Cache-Control': start === 0 ? 'max-age=1' : 'max-age=60',
        },
      });
    },
  });
  const get = (start, end) => pool.fetch('https://cdn.example/nested', {
    headers: { Range: `bytes=${start}-${end}` },
  });
  for (let start = 64; start >= 0; start--) await get(start, 500 - start);
  assert.equal(calls, 65);
  const bytes = async (start, end) => [...new Uint8Array(await (await get(start, end)).arrayBuffer())];
  assert.deepEqual(await bytes(100, 499), Array.from({ length: 400 }, (_, i) => (100 + i) % 251));
  now = 1000;
  assert.deepEqual(await bytes(498, 499), [247, 248]);
  assert.equal(calls, 65);
  assert.deepEqual(await bytes(499, 500), [248, 249]);
  assert.equal(calls, 66);
});

test('suffix with a hidden Content-Range caches an explicit span only for the known version', async () => {
  const url = 'https://cdn.example/hidden-range';
  let calls = 0;
  let etag = '"A"';
  const pool = new SharedFetchPool({
    baseFetch: async (_, { headers }) => {
      calls++;
      if (headers.get('range') === 'bytes=0-0') {
        return new Response('a', {
          status: 206, headers: { ETag: etag, 'Content-Range': 'bytes 0-0/8' },
        });
      }
      const body = headers.get('range') === 'bytes=-4' ? 'efgh' : 'gh';
      return new Response(body, { status: 206, headers: { ETag: etag } });
    },
  });
  const get = range => pool.fetch(url, { headers: { Range: range } });
  await get('bytes=0-0');
  await get('bytes=-2');
  assert.equal(await (await get('bytes=6-7')).text(), 'gh');
  assert.equal(calls, 2);
  etag = '"B"';
  const changed = await get('bytes=-4');
  assert.equal(changed.headers.get('content-range'), null);
  await get('bytes=6-7');
  assert.equal(calls, 4);
});

test('standalone demo ships the package pool byte for byte', async () => {
  const contents = await Promise.all([
    './shared-fetch-pool.js',
    '../../packages/cogzilla-wasm/src/shared-fetch-pool.js',
  ].map(path => readFile(new URL(path, import.meta.url))));
  assert.deepEqual(contents[0], contents[1]);
});

test('validatorless suffix with hidden Content-Range cannot establish a cached extent', async () => {
  const url = 'https://cdn.example/validatorless';
  const calls = [];
  const pool = new SharedFetchPool({ baseFetch: async (_, { headers }) => {
    const range = headers.get('range');
    calls.push(range);
    if (range === 'bytes=0-0') {
      return new Response('a', { status: 206, headers: { 'Content-Range': 'bytes 0-0/8' } });
    }
    return new Response(range === 'bytes=-2' ? 'ij' : 'gh', { status: 206 });
  } });
  const get = range => pool.fetch(url, { headers: { Range: range } });
  await get('bytes=0-0');
  const tail = await get('bytes=-2');
  assert.equal(tail.headers.get('content-range'), null);
  assert.equal(await tail.text(), 'ij');
  assert.equal(await (await get('bytes=6-7')).text(), 'gh');
  assert.deepEqual(calls, ['bytes=0-0', 'bytes=-2', 'bytes=6-7']);
});

test('no-cors forwards URL and Request inputs and returns the original status-zero response', async () => {
  const url = 'https://cdn.example/opaque';
  const request = new Request(url, { mode: 'no-cors' });
  const init = { mode: 'no-cors' };
  const opaque = Response.error();
  const calls = [];
  const pool = new SharedFetchPool({ baseFetch: (input, options) => {
    calls.push([input, options]);
    return opaque;
  } });
  const responses = await Promise.all([pool.fetch(url, init), pool.fetch(request)]);
  for (const response of responses) assert.equal(response, opaque);
  assert.deepEqual(calls, [[url, init], [request, {}]]);
});

test('disabled caches skip metadata and oversized responses retain at most 1024 buckets', async () => {
  const baseFetch = () => new Response('ab', { headers: { ETag: '"A"' } });
  const url = 'https://cdn.example/meta/';
  for (const [budget, count] of [[0, 1], [1, 1025]]) {
    const pool = new SharedFetchPool({ baseFetch, maxCacheBytes: budget });
    for (let i = 0; i < count; i++) await pool.fetch(url + i);
    for (const map of [pool._totalSize, pool._urlVersion]) {
      assert.equal(map.size, count - 1);
      assert.equal(map.has(url + 0), false);
      if (budget) assert.ok(map.has(url + 1) && map.has(url + 1024));
    }
  }
});

test('suffix falling back to origin after a covering flight sees a resize records no hit', async () => {
  const url = 'https://cdn.example/resized';
  const calls = [];
  const pool = new SharedFetchPool({ baseFetch: async (_, { headers }) => {
    const range = headers.get('range');
    calls.push(range);
    const [extent, body] = {
      'bytes=0-0': ['0-0/4', 'a'],
      'bytes=1-3': ['1-3/6', 'bcd'],
      'bytes=-2': ['4-5/6', 'ef'],
    }[range];
    return new Response(body, { status: 206, headers: { 'Content-Range': 'bytes ' + extent } });
  } });
  const get = range => pool.fetch(url, { headers: { Range: range } });
  await get('bytes=0-0');
  const [, suffix] = await Promise.all([get('bytes=1-3'), get('bytes=-2')]);
  assert.equal(await suffix.text(), 'ef');
  assert.equal(pool.stats().inFlightSubrangeHits, 0);
  assert.deepEqual(calls, ['bytes=0-0', 'bytes=1-3', 'bytes=-2']);
});
