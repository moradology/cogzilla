import assert from 'node:assert/strict';
import test from 'node:test';
import {
  SharedFetchPool,
  isNonReusable,
  parseMaxAgeMs,
} from '../../examples/wasm-demo/shared-fetch-pool.js';

test('Zarr dynamic latest rollover with Cache-Control: max-age=0 revalidates .zmetadata and coordinate chunks (#1819)', async () => {
  let generation = 1;
  const originFetches = [];

  const pool = new SharedFetchPool({
    baseFetch: async (url) => {
      originFetches.push({ url, generation });
      if (url.endsWith('/.zmetadata')) {
        const timeSteps = generation === 1 ? 2 : 3;
        return new Response(
          JSON.stringify({
            metadata: { 'time/.zarray': { shape: [timeSteps] } },
          }),
          {
            status: 200,
            headers: {
              'Content-Type': 'application/json',
              'Cache-Control': 'max-age=0',
              ETag: `"meta-gen-${generation}"`,
            },
          },
        );
      }
      if (url.endsWith('/time/0')) {
        const coords = generation === 1 ? [0, 1] : [0, 1, 2];
        return new Response(new Uint8Array(coords), {
          status: 200,
          headers: {
            'Cache-Control': 'max-age=0, must-revalidate',
            ETag: `"time-gen-${generation}"`,
          },
        });
      }
      return new Response('not found', { status: 404 });
    },
  });

  // Generation 1: 2 time steps
  const meta1 = await (await pool.fetch('https://cdn.example/live.zarr/.zmetadata')).json();
  const time1 = Array.from(
    new Uint8Array(await (await pool.fetch('https://cdn.example/live.zarr/time/0')).arrayBuffer()),
  );
  assert.deepEqual(meta1.metadata['time/.zarray'].shape, [2]);
  assert.deepEqual(time1, [0, 1]);
  assert.equal(pool.stats().usedBytes, 0);

  // Roll over origin to Generation 2: 3 time steps
  generation = 2;
  const meta2 = await (await pool.fetch('https://cdn.example/live.zarr/.zmetadata')).json();
  const time2 = Array.from(
    new Uint8Array(await (await pool.fetch('https://cdn.example/live.zarr/time/0')).arrayBuffer()),
  );
  assert.deepEqual(meta2.metadata['time/.zarray'].shape, [3]);
  assert.deepEqual(time2, [0, 1, 2]);
  assert.equal(originFetches.length, 4);
});

test('Cache-Control directives (no-cache, max-age=0, s-maxage=0, bare must-revalidate) prevent stale reuse', async () => {
  assert.equal(isNonReusable(new Headers({ 'Cache-Control': 'no-cache' })), true);
  assert.equal(isNonReusable(new Headers({ 'Cache-Control': 'no-store' })), true);
  assert.equal(isNonReusable(new Headers({ 'Cache-Control': 'max-age=0' })), true);
  assert.equal(isNonReusable(new Headers({ 'Cache-Control': 's-maxage=0' })), true);
  assert.equal(isNonReusable(new Headers({ 'Cache-Control': 'must-revalidate' })), true);
  assert.equal(isNonReusable(new Headers({ 'Cache-Control': 'public, max-age=300, must-revalidate' })), false);
  assert.equal(parseMaxAgeMs(new Headers({ 'Cache-Control': 'public, max-age=300' })), 300_000);

  // Request-side `cache: 'reload'` bypasses cached entries and refreshes the cache
  let gen = 1;
  const seenCacheModes = [];
  const pool = new SharedFetchPool({
    baseFetch: async (_url, init) => {
      seenCacheModes.push(init?.cache ?? null);
      return new Response(new Uint8Array([gen]), {
        status: 200,
        headers: { ETag: `"v${gen}"` },
      });
    },
  });

  const r1 = new Uint8Array(await (await pool.fetch('https://cdn.example/store.zarr/zarr.json')).arrayBuffer());
  assert.deepEqual(Array.from(r1), [1]);

  gen = 2;
  // Normal fetch hits L1 cache (still gen 1)
  const r2 = new Uint8Array(await (await pool.fetch('https://cdn.example/store.zarr/zarr.json')).arrayBuffer());
  assert.deepEqual(Array.from(r2), [1]);

  // `cache: 'reload'` bypasses L1 cache, forwards `cache: 'reload'` to origin, and updates cache
  const r3 = new Uint8Array(
    await (await pool.fetch('https://cdn.example/store.zarr/zarr.json', { cache: 'reload' })).arrayBuffer(),
  );
  assert.deepEqual(Array.from(r3), [2]);
  assert.deepEqual(seenCacheModes, [null, 'reload']);

  // Subsequent normal fetch sees the refreshed gen 2 entry
  const r4 = new Uint8Array(await (await pool.fetch('https://cdn.example/store.zarr/zarr.json')).arrayBuffer());
  assert.deepEqual(Array.from(r4), [2]);
});

test('transitioning a previously cached URL to Cache-Control: max-age=0 evicts stale entry', async () => {
  let step = 0;
  const pool = new SharedFetchPool({
    baseFetch: async () => {
      step += 1;
      if (step === 1) {
        return new Response('v1', { status: 200 });
      }
      return new Response(`v${step}`, {
        status: 200,
        headers: { 'Cache-Control': 'max-age=0' },
      });
    },
  });

  assert.equal(await (await pool.fetch('https://cdn.example/flip.zarr/.zmetadata')).text(), 'v1');
  assert.ok(pool.stats().usedBytes > 0);

  // Forced reload receives max-age=0 -> must evict v1 so subsequent normal fetches also hit origin
  assert.equal(
    await (await pool.fetch('https://cdn.example/flip.zarr/.zmetadata', { cache: 'reload' })).text(),
    'v2',
  );
  assert.equal(pool.stats().usedBytes, 0);
  assert.equal(await (await pool.fetch('https://cdn.example/flip.zarr/.zmetadata')).text(), 'v3');
});

test('span-joiner abort then same-key re-request does not leak the origin slot', async () => {
  const pending = [];
  const pool = new SharedFetchPool({
    baseFetch: (url, init) =>
      new Promise((resolve, reject) => {
        const req = { resolve, signal: init.signal };
        pending.push(req);
        // The aborted fetch rejects late, leaving room for a same-key request to slip in.
        init.signal.addEventListener('abort', () => setTimeout(() => reject(init.signal.reason), 20), {
          once: true,
        });
      }),
  });
  const url = 'https://cdn.example/leak.tif';
  const origin = 'https://cdn.example';

  const ctlA = new AbortController();
  const a = pool.fetch(url, { headers: { Range: 'bytes=0-99' }, signal: ctlA.signal });
  const ctlB = new AbortController();
  const b = pool.fetch(url, { headers: { Range: 'bytes=10-19' }, signal: ctlB.signal });
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(pending.length, 1, 'B joins A’s span');
  assert.equal(pool.stats().inFlightSubrangeHits, 1);

  ctlA.abort();
  ctlB.abort();
  await assert.rejects(a, { name: 'AbortError' });
  await assert.rejects(b, { name: 'AbortError' });

  // C reuses A's flight key before the aborted fetch has rejected.
  const c = pool.fetch(url, { headers: { Range: 'bytes=0-99' } });
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(pending.length, 2, 'C dispatches a fresh fetch');
  pending[1].resolve(
    new Response(new Uint8Array(100), {
      status: 206,
      headers: { 'Content-Range': 'bytes 0-99/1000' },
    }),
  );
  assert.equal((await (await c).arrayBuffer()).byteLength, 100);
  await new Promise((r) => setTimeout(r, 40));

  assert.equal(pool._originFlights.get(origin) ?? 0, 0);
  assert.equal(pool._originBusyCount(origin), 0);
  assert.equal(pool._slotWaiters.size, 0);
  assert.equal(pool._inFlight.size, 0);
  assert.equal(pool._inFlightSpans.size, 0);
});

test('synchronous baseFetch throw leaves no flight registered', async () => {
  const pool = new SharedFetchPool({
    baseFetch: () => {
      throw new TypeError('sync boom');
    },
  });
  await assert.rejects(
    pool.fetch('https://cdn.example/sync.tif', { headers: { Range: 'bytes=0-99' } }),
    { message: 'sync boom' },
  );
  assert.equal(pool._originFlights.size, 0);
  assert.equal(pool._inFlight.size, 0);
  assert.equal(pool._inFlightSpans.size, 0);
});

test('last-consumer abort does not dispatch its own waiting hedge', async () => {
  const calls = [];
  const pool = new SharedFetchPool({
    hedgeMs: 5,
    baseFetch: (url, init) => {
      calls.push(url);
      return new Promise((_, reject) => {
        init.signal.addEventListener('abort', () => reject(init.signal.reason), { once: true });
      });
    },
  });
  // Five un-hedged full-object flights hold the other origin slots.
  const fillers = new AbortController();
  const held = [];
  for (let i = 0; i < 5; i++) {
    held.push(pool.fetch(`https://cdn.example/fill${i}`, { signal: fillers.signal }).catch(() => {}));
  }
  const ctl = new AbortController();
  const p = pool.fetch('https://cdn.example/hedge.tif', {
    headers: { Range: 'bytes=0-99' },
    signal: ctl.signal,
  });
  await new Promise((r) => setTimeout(r, 30)); // hedge timer fires and waits on a slot
  assert.equal(calls.length, 6);
  assert.equal(pool.stats().hedgesFired, 0);

  ctl.abort();
  await assert.rejects(p, { name: 'AbortError' });
  assert.equal(calls.length, 6, 'no hedge GET after the last consumer aborted');
  assert.equal(pool.stats().hedgesFired, 0);

  fillers.abort();
  await Promise.all(held);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(pool._originBusyCount('https://cdn.example'), 0);
});
