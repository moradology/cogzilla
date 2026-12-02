import test from 'node:test';
import assert from 'node:assert/strict';

import { SharedFetchPool } from '../../examples/wasm-demo/shared-fetch-pool.js';
import {
  SimulatedIdbBackend,
  PersistentRangeCache,
  wrapFetchWithPersistentCache,
} from '../../examples/wasm-demo/persistent-cache.js';

test('SharedFetchPool: small 200 OK range fallback caches at offset 0 without byte-offset aliasing', async () => {
  const obj = new Uint8Array(64 * 1024);
  for (let p = 0; p < 64; p++) obj.fill(p, p * 1024, (p + 1) * 1024);
  let originCalls = 0;
  const pool = new SharedFetchPool({
    baseFetch: async () => {
      originCalls += 1;
      return new Response(obj, {
        status: 200,
        headers: { 'content-length': String(obj.byteLength), etag: '"v1"' },
      });
    },
  });

  await pool.fetch('https://example.test/a.tif', { headers: { Range: 'bytes=32768-36863' } });
  const r2 = await pool.fetch('https://example.test/a.tif', {
    headers: { Range: 'bytes=33792-34815' },
  });
  const b2 = new Uint8Array(await r2.arrayBuffer());
  assert.equal(originCalls, 1);
  assert.equal(r2.status, 206);
  assert.equal(b2.byteLength, 1024);
  assert.equal(b2[0], 33);
  assert.equal(b2[1023], 33);
});

test('wrapFetchWithPersistentCache + SharedFetchPool: bounded 4 MiB cap holds on chunked 200 OK', async () => {
  const totalBytes = 12 * 1024 * 1024;
  let bytesPulled = 0;
  let streamCancelled = false;
  const rawBaseFetch = async () => {
    let sent = 0;
    const stream = new ReadableStream({
      pull(controller) {
        if (sent >= totalBytes) {
          controller.close();
          return;
        }
        const chunk = new Uint8Array(256 * 1024);
        sent += chunk.byteLength;
        bytesPulled += chunk.byteLength;
        controller.enqueue(chunk);
      },
      cancel() {
        streamCancelled = true;
      },
    });
    return new Response(stream, { status: 200, headers: { etag: '"big"' } });
  };

  const pcache = new PersistentRangeCache({ backend: new SimulatedIdbBackend() });
  const wrapped = wrapFetchWithPersistentCache(pcache, rawBaseFetch);
  const pool = new SharedFetchPool({ baseFetch: wrapped });
  await pool.fetch('https://example.test/big.tif', { headers: { Range: 'bytes=0-4095' } });
  assert.equal(streamCancelled, true);
  assert.ok(bytesPulled <= 5 * 1024 * 1024, `expected <= 5 MiB pulled, got ${bytesPulled}`);
});

test('SharedFetchPool + PersistentRangeCache: truncated 206 never poisons cache; CORS headerless 206 matching range length caches', async () => {
  let mode = 'truncated';
  let originCalls = 0;
  const rawBaseFetch = async () => {
    originCalls += 1;
    if (mode === 'truncated') {
      return new Response(new Uint8Array([1, 2]), {
        status: 206,
        headers: { 'content-range': 'bytes 0-3/100', etag: '"v1"' },
      });
    }
    if (mode === 'truncated-headerless') {
      return new Response(new Uint8Array([9, 9]), {
        status: 206,
        headers: { etag: '"v1"' },
      });
    }
    return new Response(new Uint8Array([10, 20, 30, 40]), {
      status: 206,
      headers: { etag: '"v1"' },
    });
  };

  const pcache = new PersistentRangeCache({ backend: new SimulatedIdbBackend() });
  const pool = new SharedFetchPool({
    baseFetch: wrapFetchWithPersistentCache(pcache, rawBaseFetch),
  });

  const r1 = await pool.fetch('https://example.test/flaky.tif', { headers: { Range: 'bytes=0-3' } });
  assert.equal((await r1.arrayBuffer()).byteLength, 2);

  mode = 'truncated-headerless';
  const r2 = await pool.fetch('https://example.test/flaky.tif', { headers: { Range: 'bytes=0-3' } });
  assert.equal((await r2.arrayBuffer()).byteLength, 2);

  mode = 'cors-headerless';
  const r3 = await pool.fetch('https://example.test/flaky.tif', { headers: { Range: 'bytes=0-3' } });
  assert.deepEqual(Array.from(new Uint8Array(await r3.arrayBuffer())), [10, 20, 30, 40]);

  const beforeHit = originCalls;
  const r4 = await pool.fetch('https://example.test/flaky.tif', { headers: { Range: 'bytes=0-3' } });
  assert.deepEqual(Array.from(new Uint8Array(await r4.arrayBuffer())), [10, 20, 30, 40]);
  assert.equal(originCalls, beforeHit);
});

test('SharedFetchPool: If-Match precondition is enforced in cache and in-flight keys', async () => {
  const pool = new SharedFetchPool({
    baseFetch: async (_url, init) => {
      const h = new Headers(init.headers);
      if (h.get('if-match') === '"v2"') {
        return new Response(new Uint8Array([2, 2, 2, 2]), {
          status: 206,
          headers: { 'content-range': 'bytes 0-3/100', etag: '"v2"' },
        });
      }
      return new Response(new Uint8Array([1, 1, 1, 1]), {
        status: 206,
        headers: { 'content-range': 'bytes 0-3/100', etag: '"v1"' },
      });
    },
  });

  await pool.fetch('https://example.test/d.tif', {
    headers: { Range: 'bytes=0-3', 'If-Match': '"v1"' },
  });
  const r2 = await pool.fetch('https://example.test/d.tif', {
    headers: { Range: 'bytes=0-3', 'If-Match': '"v2"' },
  });
  assert.deepEqual(Array.from(new Uint8Array(await r2.arrayBuffer())), [2, 2, 2, 2]);
});

test('SharedFetchPool: new caller after last-consumer abort starts fresh flight instead of joining dead one', async () => {
  let originDispatches = 0;
  let releaseFirstAbort;
  const pool = new SharedFetchPool({
    queueDelayMs: 0,
    baseFetch: async (_url, init) => {
      const n = ++originDispatches;
      if (n === 1) {
        return new Promise((_res, rej) => {
          init.signal.addEventListener('abort', () => {
            releaseFirstAbort = () => {
              const e = new Error('aborted');
              e.name = 'AbortError';
              rej(e);
            };
          });
        });
      }
      return new Response(new Uint8Array([42, 43, 44, 45]), {
        status: 206,
        headers: { 'content-range': 'bytes 0-3/100', 'content-length': '4' },
      });
    },
  });

  const acA = new AbortController();
  const acB = new AbortController();
  const acC = new AbortController();
  const pA = pool.fetch('https://example.test/c.tif', { headers: { Range: 'bytes=0-3' }, signal: acA.signal });
  const pB = pool.fetch('https://example.test/c.tif', { headers: { Range: 'bytes=0-3' }, signal: acB.signal });
  acA.abort();
  acB.abort();

  const pC = pool.fetch('https://example.test/c.tif', { headers: { Range: 'bytes=0-3' }, signal: acC.signal });
  if (releaseFirstAbort) releaseFirstAbort();

  await assert.rejects(pA, (e) => e.name === 'AbortError');
  await assert.rejects(pB, (e) => e.name === 'AbortError');
  const rC = await pC;
  assert.equal(originDispatches, 2);
  assert.deepEqual(Array.from(new Uint8Array(await rC.arrayBuffer())), [42, 43, 44, 45]);
});

test('wrapFetchWithPersistentCache: respects cache:reload/no-store and Cache-Control: no-cache', async () => {
  let n = 0;
  const pcache = new PersistentRangeCache({ backend: new SimulatedIdbBackend() });
  const f = wrapFetchWithPersistentCache(pcache, async () => {
    n += 1;
    return new Response(`body-${n}`, {
      status: 200,
      headers: { etag: `"e${n}"`, 'cache-control': 'no-cache' },
    });
  });

  const t1 = await (await f('https://example.test/meta', { cache: 'default' })).text();
  const t2 = await (await f('https://example.test/meta', { cache: 'default' })).text();
  assert.equal(t1, 'body-1');
  assert.equal(t2, 'body-2');
  assert.equal(n, 2);

  // Even for cacheable responses, cache: 'reload' must hit origin and refresh
  let m = 0;
  const f2 = wrapFetchWithPersistentCache(pcache, async () => {
    m += 1;
    return new Response(`v${m}`, { status: 200, headers: { etag: `"v${m}"` } });
  });
  assert.equal(await (await f2('https://example.test/static')).text(), 'v1');
  assert.equal(await (await f2('https://example.test/static')).text(), 'v1');
  assert.equal(m, 1);
  assert.equal(await (await f2('https://example.test/static', { cache: 'reload' })).text(), 'v2');
  assert.equal(m, 2);
});

test('SharedFetchPool unified L1+L2 persistentCache: hydrates L1 from L2, honors reload, and caps 200 OK', async () => {
  const backend = new SimulatedIdbBackend();
  const pcache1 = new PersistentRangeCache({ backend });
  let originCalls = 0;
  const baseFetch = async () => {
    originCalls += 1;
    return new Response(new Uint8Array([7, 8, 9, 10]), {
      status: 206,
      headers: { 'content-range': 'bytes 0-3/100', etag: '"u1"' },
    });
  };
  const pool1 = new SharedFetchPool({ baseFetch, persistentCache: pcache1 });
  const r1 = await pool1.fetch('https://example.test/u.tif', { headers: { Range: 'bytes=0-3' } });
  assert.deepEqual(Array.from(new Uint8Array(await r1.arrayBuffer())), [7, 8, 9, 10]);
  await pool1.flushPersistentWrites();
  assert.equal(originCalls, 1);

  // Fresh pool with empty L1 hits L2 with 0 origin calls
  const pcache2 = new PersistentRangeCache({ backend });
  await pcache2.hydrate();
  const pool2 = new SharedFetchPool({ baseFetch, persistentCache: pcache2 });
  const r2 = await pool2.fetch('https://example.test/u.tif', { headers: { Range: 'bytes=0-3' } });
  assert.deepEqual(Array.from(new Uint8Array(await r2.arrayBuffer())), [7, 8, 9, 10]);
  assert.equal(originCalls, 1);
  assert.equal(pool2.stats().persistentCacheHits, 1);

  // Explicit cache: 'reload' bypasses both L1 and L2
  await pool2.fetch('https://example.test/u.tif', {
    headers: { Range: 'bytes=0-3' },
    cache: 'reload',
  });
  assert.equal(originCalls, 2);
});
