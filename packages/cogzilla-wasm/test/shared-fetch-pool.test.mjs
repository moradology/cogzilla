import assert from 'node:assert/strict';
import test from 'node:test';
import { SharedFetchPool } from '../src/shared-fetch-pool.js';

const url = 'https://example.test/data';
const get = (pool, range, headers = {}) =>
  pool.fetch(url, { headers: { Range: 'bytes=' + range, ...headers } });
const partial = (body, extent, headers = {}) =>
  new Response(body, { status: 206, headers: { 'Content-Range': 'bytes ' + extent, ...headers } });

function makePool(mode, baseFetch) {
  const pool = new SharedFetchPool({ baseFetch });
  if (mode !== 'direct') {
    pool.setAdaptiveCoalesce({ headerFastPath: false, streaming: mode === 'streaming' });
  }
  return pool;
}

for (const mode of ['direct', 'streaming', 'buffered']) {
  test(mode + ' rejects invalid 206 geometry before delivering any subrange', async () => {
    for (const [extent, length] of [
      ['0-3/10', 4], ['4-7/7', 4], ['4-8/10', 5], ['4-5/10', 2],
      ['4-7/10', 3], ['invalid', 4], ['4-7/9007199254740992', 4],
    ]) {
      const pool = makePool(mode, () => partial('abcd', extent, { 'Content-Length': length }));
      await Promise.all([get(pool, '4-7'), get(pool, '5-5')].map(p =>
        assert.rejects(p, /Content-Range/, extent)));
      assert.equal(pool.stats().cachedSpans, 0);
      assert.equal(pool.stats().originDispatches, 1);
    }
  });

  test(mode + ' clips overlapping ranges and returns 416 at and past EOF', async () => {
    const pool = makePool(mode, () => partial('ab', '4-5/6'));
    const [leader, overlap, ...outside] = await Promise.all(
      ['4-9', '5-8', '6-7', '8-9'].map(r => get(pool, r)));
    assert.equal(await leader.text(), 'ab');
    assert.equal(await overlap.text(), 'b');
    assert.equal(overlap.headers.get('content-range'), 'bytes 5-5/6');
    for (const response of outside) {
      assert.equal(response.status, 416);
      assert.equal(response.headers.get('content-range'), 'bytes */6');
      assert.equal(await response.text(), '');
    }
    assert.equal(pool.stats().originDispatches, 1);
  });
}

test('waiting and late followers can read validated bytes before the stream closes', async () => {
  let stream;
  const body = new ReadableStream({ start(controller) { stream = controller; } });
  const pool = makePool('direct', () => partial(body, '4-7/8'));
  const leader = get(pool, '4-7');
  const waiting = get(pool, '5-5');
  stream.enqueue(new TextEncoder().encode('ab'));
  assert.equal(await (await waiting).text(), 'b');
  assert.equal(await (await get(pool, '4-4')).text(), 'a');
  stream.enqueue(new TextEncoder().encode('cd'));
  stream.close();
  assert.equal(await (await leader).text(), 'abcd');
});

test('truncated and oversized bodies cannot populate the cache', async () => {
  for (const body of ['a', 'abc']) {
    const pool = makePool('direct', () => partial(body, '0-1/2'));
    await assert.rejects(get(pool, '0-1'), /Content-Range/);
    assert.equal(pool.stats().cachedSpans, 0);
  }
});

for (const [reason, oldTag, newTag, total] of [
  ['validator disappears', '"v1"', null, 8],
  ['size changes with same validator', '"v1"', '"v1"', 6],
  ['size changes without validator', null, null, 6],
]) {
  test(reason + ' evicts earlier spans and prevents stale in-flight writes', async () => {
    const stale = Promise.withResolvers();
    const old = oldTag ? { ETag: oldTag } : {};
    const current = newTag ? { ETag: newTag } : {};
    let calls = 0;
    const pool = makePool('direct', () => {
      switch (++calls) {
        case 1: return partial('ab', '0-1/8', old);
        case 2: return stale.promise;
        case 3: return partial('EF', '4-5/' + total, current);
        default: return new Response(null, { status: 412 });
      }
    });
    await get(pool, '0-1');
    const pending = get(pool, '2-3');
    await get(pool, '4-5');
    stale.resolve(partial('cd', '2-3/8', old));
    await pending;
    assert.equal(pool.stats().cachedSpans, 1);
    assert.equal(await (await get(pool, '4-4')).text(), 'E');
    const retry = await get(pool, '0-1', oldTag ? { 'If-Match': oldTag } : {});
    assert.equal(retry.status, 412);
    assert.equal(calls, 4);
  });
}

for (const failure of [false, true]) {
  test('synchronous cancellation wins over origin ' + (failure ? 'failure' : 'success'), async () => {
    const caller = new AbortController();
    let origin;
    const pool = makePool('direct', (_, { signal }) => {
      origin = signal;
      caller.abort();
      if (failure) return Promise.reject(new Error('abandoned origin'));
      return new Response('stale');
    });
    await assert.rejects(pool.fetch(url, { signal: caller.signal }), { name: 'AbortError' });
    assert.equal(origin.aborted, true);
    assert.equal(pool.stats().inFlight, 0);
    assert.equal(pool.stats().cachedSpans, 0);
  });
}

test('a hidden Content-Range requires a full body before sharing bytes', async () => {
  for (const body of ['ab', 'abcd']) {
    const pool = makePool('direct', () => new Response(body, { status: 206 }));
    const leader = get(pool, '4-7');
    const follower = get(pool, '4-5');
    if (body.length === 4) {
      assert.equal(await (await leader).text(), body);
      assert.equal(await (await follower).text(), 'ab');
    } else {
      await Promise.all([leader, follower].map(p => assert.rejects(p, /Content-Range/)));
    }
  }
});

test('adaptive split parts must agree on total size even with matching ETags', async () => {
  const pool = new SharedFetchPool({
    baseFetch: (_, { headers }) => headers.get('range') === 'bytes=0-3'
      ? partial('abcd', '0-3/8', { ETag: '"v1"' })
      : partial('efgh', '4-7/9', { ETag: '"v1"' }),
  });
  pool.setAdaptiveCoalesce({
    maxSpanBytes: 8, minSplitSpanBytes: 6, targetParallelSpans: 2, headerFastPath: false,
  });
  await assert.rejects(get(pool, '0-7'), /Inconsistent split range totals/);
  assert.equal(pool.stats().originDispatches, 2);
});

function makeControlledStreamResponse(status, headers) {
  let ctrl;
  const body = new ReadableStream({
    start(c) {
      ctrl = c;
    },
  });
  return {
    resp: new Response(body, { status, headers }),
    push(str) {
      ctrl.enqueue(new TextEncoder().encode(str));
    },
    close() {
      ctrl.close();
    },
    error(err) {
      ctrl.error(err);
    },
  };
}

async function flushMicrotasks() {
  for (let i = 0; i < 6; i++) await Promise.resolve();
}

test('terminal span followers wait for EOF framing validation while interior slices wake early (#3399)', async () => {
  const stream = makeControlledStreamResponse(206, {
    'Content-Range': 'bytes 0-7/32',
    'Content-Length': '8',
    ETag: '"v1"',
  });
  const pool = makePool('direct', () => stream.resp);

  let interiorDone = false;
  let waitingTerminalDone = false;
  let lateTerminalDone = false;

  const leader = get(pool, '0-7');
  const interior = get(pool, '0-2').then(async (r) => {
    interiorDone = true;
    return r.text();
  });
  const waitingTerminal = get(pool, '4-7').then(
    async (r) => {
      waitingTerminalDone = true;
      return { ok: true, text: await r.text() };
    },
    (err) => {
      waitingTerminalDone = true;
      return { ok: false, err };
    },
  );

  // Deliver all 8 advertised bytes, but hold EOF open.
  stream.push('abcdefgh');
  await flushMicrotasks();

  // Strictly interior slice wakes early; terminal waiting follower MUST stay pending until EOF.
  assert.equal(interiorDone, true);
  assert.equal(await interior, 'abc');
  assert.equal(waitingTerminalDone, false);

  // Late terminal follower joining after all 8 bytes arrived MUST also stay pending until EOF.
  const lateTerminal = get(pool, '6-7').then(
    async (r) => {
      lateTerminalDone = true;
      return { ok: true, text: await r.text() };
    },
    (err) => {
      lateTerminalDone = true;
      return { ok: false, err };
    },
  );
  await flushMicrotasks();
  assert.equal(lateTerminalDone, false);

  // Now send an erroneous 9th byte -> leader AND both terminal followers MUST reject!
  stream.push('X');
  await assert.rejects(leader, /Body exceeds Content-Range/);
  const wRes = await waitingTerminal;
  const lRes = await lateTerminal;
  assert.equal(wRes.ok, false);
  assert.match(String(wRes.err), /Body exceeds Content-Range/);
  assert.equal(lRes.ok, false);
  assert.match(String(lRes.err), /Body exceeds Content-Range/);
});

test('terminal span followers resolve with exact bytes on clean EOF and reject on stream error (#3399)', async () => {
  // 1. Clean EOF
  {
    const stream = makeControlledStreamResponse(206, {
      'Content-Range': 'bytes 0-7/32',
      'Content-Length': '8',
      ETag: '"v1"',
    });
    const pool = makePool('direct', () => stream.resp);
    let termDone = false;
    const leader = get(pool, '0-7');
    const terminal = get(pool, '4-7').then(async (r) => {
      termDone = true;
      return r.text();
    });
    stream.push('abcdefgh');
    await flushMicrotasks();
    assert.equal(termDone, false);
    stream.close();
    assert.equal(await (await leader).text(), 'abcdefgh');
    assert.equal(await terminal, 'efgh');
  }

  // 2. Stream error before EOF
  {
    const stream = makeControlledStreamResponse(206, {
      'Content-Range': 'bytes 0-7/32',
      'Content-Length': '8',
      ETag: '"v1"',
    });
    const pool = makePool('direct', () => stream.resp);
    const leader = get(pool, '0-7');
    const terminal = get(pool, '4-7');
    stream.push('abcdefgh');
    await flushMicrotasks();
    stream.error(new Error('upstream reset'));
    await assert.rejects(leader, /upstream reset/);
    await assert.rejects(terminal, /upstream reset/);
  }
});

test('synthetic responses preserve Cache-Control non-reuse and remaining max-age accounting for Age and clock (#3399)', async () => {
  // 1. no-store and no-cache must survive synthetic _buildResponse & subrangeResponse
  for (const cc of ['no-store', 'no-cache']) {
    let calls = 0;
    const pool = makePool('direct', () => {
      calls += 1;
      return partial('abcdefgh', '0-7/32', { ETag: '"v1"', 'Cache-Control': cc });
    });
    const r1 = await get(pool, '0-7');
    assert.equal(r1.headers.get('cache-control'), cc);
    const r2 = await get(pool, '0-7');
    assert.equal(r2.headers.get('cache-control'), cc);
    assert.equal(calls, 2);
  }

  // 2. max-age=3 with Age: 1 -> initial response has max-age=2; after 1s in pool cache, cached
  //    hit and subrange responses carry max-age=1.
  let now = 10_000;
  let calls = 0;
  const pool = new SharedFetchPool({
    now: () => now,
    baseFetch: () => {
      calls += 1;
      return partial('abcdefgh', '0-7/32', {
        ETag: '"v1"',
        'Cache-Control': 'public, max-age=3',
        Age: '1',
      });
    },
  });
  const first = await get(pool, '0-7');
  assert.equal(first.headers.get('cache-control'), 'public, max-age=2');
  now += 1000;
  const cachedExact = await get(pool, '0-7');
  assert.equal(cachedExact.headers.get('cache-control'), 'public, max-age=1');
  const cachedSub = await get(pool, '2-5');
  assert.equal(cachedSub.headers.get('cache-control'), 'public, max-age=1');
  assert.equal(calls, 1);
});

test('body-hedged streaming waits for EOF, body delay does not reset expiry, and adaptive split preserves no-store & pool clock (#3399)', async () => {
  // 1. Body-hedged streaming (`bodyStallMs: 700`) must wait for EOF and reject overrun 9th byte.
  {
    const stream = makeControlledStreamResponse(206, {
      'Content-Range': 'bytes 0-7/32',
      'Content-Length': '8',
      ETag: '"v1"',
    });
    const pool = new SharedFetchPool({ bodyStallMs: 700, baseFetch: () => stream.resp });
    let termDone = false;
    const leader = get(pool, '0-7');
    const terminal = get(pool, '4-7').then(
      () => {
        termDone = true;
        return 'ok';
      },
      (err) => {
        termDone = true;
        return err;
      },
    );
    stream.push('abcdefgh');
    await flushMicrotasks();
    assert.equal(termDone, false);
    stream.push('X');
    await assert.rejects(leader, /Body exceeds Content-Range/);
    assert.match(String(await terminal), /Body exceeds Content-Range/);
    assert.equal(pool.stats().cachedSpans, 0);
  }

  // 2. Slow body (4s on max-age=3) uses header-receipt expiry, returns max-age=0, and does not cache.
  {
    let now = 50_000;
    const stream = makeControlledStreamResponse(206, {
      'Content-Range': 'bytes 0-7/32',
      'Content-Length': '8',
      ETag: '"v1"',
      'Cache-Control': 'max-age=3',
    });
    const pool = new SharedFetchPool({ now: () => now, baseFetch: () => stream.resp });
    const leader = get(pool, '0-7');
    stream.push('abcd');
    await flushMicrotasks();
    now += 4000;
    stream.push('efgh');
    stream.close();
    const r = await leader;
    assert.equal(r.headers.get('cache-control'), 'max-age=0');
    assert.equal(pool.stats().cachedSpans, 0);
  }

  // 3. Adaptive split with max-age=60 on part 1 and no-store on part 2 must emit no-store,
  //    and adaptive buffered/streaming responses must use pool clock (not Date.now()).
  {
    let now = 10_000;
    const pool = new SharedFetchPool({
      now: () => now,
      baseFetch: (_, { headers }) =>
        headers.get('range') === 'bytes=0-3'
          ? partial('abcd', '0-3/8', { ETag: '"v1"', 'Cache-Control': 'max-age=60' })
          : partial('efgh', '4-7/8', { ETag: '"v1"', 'Cache-Control': 'no-store' }),
    });
    pool.setAdaptiveCoalesce({
      maxSpanBytes: 8,
      minSplitSpanBytes: 6,
      targetParallelSpans: 2,
      headerFastPath: false,
    });
    const resp = await get(pool, '0-7');
    assert.equal(resp.headers.get('cache-control'), 'no-store');
    assert.equal(await resp.text(), 'abcdefgh');
  }

  // 4. Adaptive single-span delivery uses pool clock (not Date.now()) for max-age.
  {
    let now = 10_000;
    const pool = new SharedFetchPool({
      now: () => now,
      baseFetch: () =>
        partial('abcdefgh', '0-7/32', { ETag: '"v1"', 'Cache-Control': 'max-age=3' }),
    });
    pool.setAdaptiveCoalesce({
      maxSpanBytes: 64,
      minSplitSpanBytes: 128,
      headerFastPath: false,
      streaming: false,
    });
    const resp = await get(pool, '0-7');
    assert.equal(resp.headers.get('cache-control'), 'max-age=3');
  }
});

// Origin whose responses the test settles by hand, in any order.
function gatedOrigin() {
  const calls = [];
  const baseFetch = (input, init) => {
    const { promise, resolve, reject } = Promise.withResolvers();
    const range = init.headers.get('range');
    const [start, end] = range.slice(6).split('-').map(Number);
    calls.push({ url: input, range: `${start}-${end}`, init, reject,
      reply: (fill, etag = `"${fill}"`, headers = {}) => resolve(partial(fill.repeat(end - start + 1),
        `${start}-${end}/100`, { ...(etag && { ETag: etag }), ...headers })) });
    return promise;
  };
  return { calls, baseFetch };
}
const text = async response => (await response).text();
async function dispatched(calls, count) {
  for (let i = 0; calls.length < count && i < 200; i++) await new Promise(resolve => setTimeout(resolve, 1));
  assert.equal(calls.length, count, 'origin GETs dispatched');
}
const other = 'https://example.test/other';
const getOther = (pool, range) => pool.fetch(other, { headers: { Range: 'bytes=' + range } });
const invalidations = {
  invalidateUrl: pool => pool.invalidateUrl(url),
  invalidatePrefix: pool => pool.invalidatePrefix('https://example.test/data'),
  invalidateAll: pool => pool.invalidateAll(),
};

for (const [name, invalidate] of Object.entries(invalidations)) {
  for (const [shape, before, after] of [['exact-match', '0-9', '0-9'], ['covering-span', '0-9', '2-5']]) {
    test(`${name} detaches an in-flight ${shape} fetch and keeps its successor joinable (#3513)`, async () => {
      const { calls, baseFetch } = gatedOrigin();
      const pool = new SharedFetchPool({ baseFetch });
      const old = text(get(pool, before));
      invalidate(pool);
      const fresh = text(get(pool, after));
      assert.deepEqual(calls.map(c => c.range), [before, after]);
      assert.equal(calls[0].init.signal.aborted, false, 'the old caller keeps its fetch');

      // The retired fetch settles while its successor is still pending.
      calls[0].reply('a');
      assert.equal(await old, 'a'.repeat(10));
      assert.equal(pool.stats().cachedSpans, 0, 'retired bytes are not cached');
      const joined = text(get(pool, after));
      assert.equal(calls.length, 2, 'the successor is still joinable');

      calls[1].reply('b');
      assert.match(await fresh, /^b+$/);
      assert.match(await joined, /^b+$/);
      assert.match(await text(get(pool, after)), /^b+$/);
      assert.equal(calls.length, 2, 'the successor was cached');
    });
  }

  for (const headerFastPath of [false, true]) {
    test(`${name} detaches a pending batch (microtask flush: ${headerFastPath}) (#3513)`, async () => {
      const { calls, baseFetch } = gatedOrigin();
      const pool = new SharedFetchPool({ baseFetch });
      pool.setAdaptiveCoalesce({ headerFastPath, initialMs: 5, maxDeadlineMs: 20 });
      const old = text(get(pool, '0-9'));
      invalidate(pool);
      const fresh = text(get(pool, '10-19'));
      await dispatched(calls, 2);
      assert.deepEqual(calls.map(c => c.range), ['0-9', '10-19'], 'the two batches never merge');
      calls[0].reply('a');
      calls[1].reply('b');
      assert.equal(await old, 'a'.repeat(10));
      assert.equal(await fresh, 'b'.repeat(10));
    });
  }
}

for (const outcome of ['error', 'abort']) {
  test(`a retired fetch that ends in ${outcome} leaves its successor joinable (#3513)`, async () => {
    const { calls, baseFetch } = gatedOrigin();
    const pool = new SharedFetchPool({ baseFetch });
    const controller = new AbortController();
    const old = pool.fetch(url, { headers: { Range: 'bytes=0-9' }, signal: controller.signal });
    pool.invalidateUrl(url);
    const fresh = text(get(pool, '0-9'));
    if (outcome === 'abort') controller.abort();
    else calls[0].reject(new TypeError('network'));
    await assert.rejects(old, { name: outcome === 'abort' ? 'AbortError' : 'TypeError' });
    assert.equal(calls[0].init.signal.aborted, outcome === 'abort');
    const joined = text(get(pool, '2-5'));
    assert.equal(calls.length, 2);
    calls[1].reply('b');
    assert.equal(await fresh, 'b'.repeat(10));
    assert.equal(await joined, 'bbbb');
  });
}

test('invalidateUrl leaves in-flight and pending work of other URLs shared (#3513)', async () => {
  const { calls, baseFetch } = gatedOrigin();
  const pool = new SharedFetchPool({ baseFetch });
  const inFlight = text(getOther(pool, '0-9'));
  pool.invalidateUrl(url);
  const covered = text(getOther(pool, '2-5'));
  assert.equal(calls.length, 1);
  calls[0].reply('o');
  assert.equal(await inFlight, 'o'.repeat(10));
  assert.equal(await covered, 'oooo');

  pool.setAdaptiveCoalesce({ initialMs: 5, maxDeadlineMs: 20 });
  const batch = [text(getOther(pool, '20-29'))];
  pool.invalidateUrl(url);
  batch.push(text(getOther(pool, '30-39')));
  await dispatched(calls, 2);
  assert.equal(calls[1].range, '20-39');
  calls[1].reply('o');
  assert.deepEqual(await Promise.all(batch), ['o'.repeat(10), 'o'.repeat(10)]);
  assert.equal(calls.length, 2);
});

test('invalidation matches the normalized URL a Request carries (#3513)', async () => {
  const raw = 'HTTPS://Example.test:443/a b/../data dir/x.tif?sig=1';
  for (const invalidate of [p => p.invalidateUrl(raw), p => p.invalidatePrefix('HTTPS://Example.test/data dir')]) {
    const { calls, baseFetch } = gatedOrigin();
    const pool = new SharedFetchPool({ baseFetch });
    const init = { headers: { Range: 'bytes=0-9' } };
    const old = text(pool.fetch(new Request(raw, init)));
    invalidate(pool);
    const fresh = text(pool.fetch(new Request(raw, init)));
    assert.equal(calls.length, 2);
    calls[0].reply('a');
    calls[1].reply('b');
    assert.equal(await old, 'a'.repeat(10));
    assert.equal(await fresh, 'b'.repeat(10));
  }
});

test('retired split responses neither disable splitting nor reload over the successor (#3513)', async () => {
  for (const etags of [[null, null], ['"x"', '"y"']]) {
    const { calls, baseFetch } = gatedOrigin();
    const pool = new SharedFetchPool({ baseFetch });
    pool.setAdaptiveCoalesce({ headerFastPath: false, initialMs: 1, minSplitSpanBytes: 8, targetParallelSpans: 2 });
    const old = text(get(pool, '0-9'));
    await dispatched(calls, 2);
    pool.invalidateUrl(url);
    pool.setAdaptiveCoalesce(null);
    const fresh = text(get(pool, '0-99'));
    assert.equal(calls.length, 3);
    calls.slice(0, 2).forEach((call, i) => call.reply('a', etags[i]));
    await dispatched(calls, 4);
    assert.notEqual(calls[3].init.cache, 'reload');
    assert.equal(pool._noStrongEtagUrls.size, 0);
    const joined = text(get(pool, '50-59'));
    assert.equal(calls.length, 4, 'the successor is still joinable');
    calls[2].reply('b');
    calls[3].reply('b');
    assert.equal(await old, 'b'.repeat(10));
    assert.equal(await fresh, 'b'.repeat(100));
    assert.equal(await joined, 'b'.repeat(10));
  }
});

// Requests that invalidation catches before they dispatch.
const waits = {
  'pending batch': () => ({ adaptive: { headerFastPath: false, initialMs: 5, maxDeadlineMs: 20 } }),
  'header batch': () => ({ adaptive: { initialMs: 5, maxDeadlineMs: 20 } }),
  'queue delay': () => ({ options: { queueDelayMs: 5 } }),
};
for (const [name, invalidate] of Object.entries(invalidations)) {
  for (const [wait, config] of Object.entries(waits)) {
    for (const [shape, after] of [['identical', '0-9'], ['covered', '2-5']]) {
      test(`${name} isolates a request in a ${wait} from ${shape} later reads (#3513)`, async () => {
        for (const order of ['old first', 'new first']) {
          const { calls, baseFetch } = gatedOrigin();
          const { adaptive, options } = config();
          const pool = new SharedFetchPool({ baseFetch, ...options });
          if (adaptive) pool.setAdaptiveCoalesce(adaptive);
          const old = text(get(pool, '0-9'));
          invalidate(pool);
          const fresh = text(get(pool, after));
          await dispatched(calls, 2);
          assert.deepEqual(calls.map(c => c.range), ['0-9', after]);
          const [first, second] = order === 'old first' ? [0, 1] : [1, 0];
          calls[first].reply(first ? 'b' : 'a');
          await (first ? fresh : old);
          assert.equal(pool.stats().cachedSpans, first, 'only the new read is cached');
          const joined = text(get(pool, after));
          calls[second].reply(second ? 'b' : 'a');
          assert.equal(await old, 'a'.repeat(10));
          assert.match(await fresh, /^b+$/);
          assert.match(await joined, /^b+$/);
          assert.match(await text(get(pool, after)), /^b+$/);
          assert.equal(calls.length, 2);
          assert.equal(pool.stats().cachedSpans, 1);
        }
      });
    }
  }
}

for (const [wait, config] of Object.entries(waits)) {
  test(`a request retired in a ${wait} ignores a newer cached read and its metadata (#3513)`, async () => {
    const { calls, baseFetch } = gatedOrigin();
    const { adaptive, options } = config();
    const pool = new SharedFetchPool({ baseFetch, ...options });
    if (adaptive) pool.setAdaptiveCoalesce(adaptive);
    const old = text(get(pool, '0-9'));
    pool.invalidateUrl(url);
    pool.queueDelayMs = 0;
    pool.setAdaptiveCoalesce(null);
    const fresh = text(get(pool, '0-19'));
    calls.find(c => c.range === '0-19').reply('b');
    assert.equal(await fresh, 'b'.repeat(20));
    await dispatched(calls, 2);
    // A no-store reply from the retired request must not evict the newer bytes.
    calls.find(c => c.range === '0-9').reply('a', '"a"', { 'Cache-Control': 'no-store' });
    assert.equal(await old, 'a'.repeat(10));
    assert.equal(await text(get(pool, '0-9')), 'b'.repeat(10));
    assert.equal(calls.length, 2);
  });
}

test('a retired queued reload does not detach the newer read (#3513)', async () => {
  const { calls, baseFetch } = gatedOrigin();
  const pool = new SharedFetchPool({ baseFetch, queueDelayMs: 5 });
  const old = text(pool.fetch(url, { headers: { Range: 'bytes=0-9' }, cache: 'reload' }));
  pool.invalidateUrl(url);
  pool.queueDelayMs = 0;
  const fresh = text(get(pool, '0-9'));
  await dispatched(calls, 2);
  const joined = text(get(pool, '2-5'));
  assert.equal(calls.length, 2);
  calls[1].reply('a');
  calls[0].reply('b');
  assert.equal(await old, 'a'.repeat(10));
  assert.equal(await fresh, 'b'.repeat(10));
  assert.equal(await joined, 'bbbb');
  assert.equal(pool.stats().inFlight, 0);
  assert.equal(pool._pendingRequests.size, 0);
  assert.equal(pool._originFlights.size, 0);
});

test('a retired split batch falls back without touching the newer read (#3513)', async () => {
  for (const etags of [[null, null], ['"x"', '"y"']]) {
    const { calls, baseFetch } = gatedOrigin();
    const pool = new SharedFetchPool({ baseFetch });
    pool.setAdaptiveCoalesce({ headerFastPath: false, initialMs: 1, minSplitSpanBytes: 8, targetParallelSpans: 2 });
    const old = text(get(pool, '0-9'));
    pool.invalidateUrl(url);
    pool.setAdaptiveCoalesce(null);
    const fresh = text(get(pool, '0-99'));
    await dispatched(calls, 3);
    calls[0].reply('b');
    assert.equal(await fresh, 'b'.repeat(100));
    calls.slice(1).forEach((call, i) => call.reply('a', etags[i]));
    await dispatched(calls, 4);
    assert.notEqual(calls[3].init.cache, 'reload');
    calls[3].reply('a');
    assert.equal(await old, 'a'.repeat(10));
    assert.equal(pool._noStrongEtagUrls.size, 0);
    assert.equal(await text(get(pool, '0-9')), 'b'.repeat(10));
    assert.equal(calls.length, 4);
  }
});
