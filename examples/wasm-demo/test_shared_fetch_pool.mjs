import test from 'node:test';
import assert from 'node:assert/strict';
import { SharedFetchPool, parseExplicitRange, parseContentRange } from './shared-fetch-pool.js';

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
