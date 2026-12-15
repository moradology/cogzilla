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
