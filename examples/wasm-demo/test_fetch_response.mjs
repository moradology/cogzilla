import test from 'node:test';
import assert from 'node:assert/strict';
import { SharedFetchPool } from './shared-fetch-pool.js';

const url = 'https://example.org/data';
const bytes = Uint8Array.of(0, 255, 128, 42);
const headers = { 'x-origin': 'test', etag: '"v1"', 'content-type': 'application/octet-stream' };

function poolFetch(status, adaptive = false) {
  const pool = new SharedFetchPool({
    preflightGate: false,
    baseFetch: async () => {
      // Let the pool's constructor validate synthetic invalid statuses.
      if (status < 200 || status >= 600) {
        return Object.defineProperty(new Response(null), 'status', { value: status });
      }
      return new Response([204, 205, 304].includes(status) ? null : bytes, { status, headers });
    },
  });
  if (adaptive) pool.setAdaptiveCoalesce({ initialMs: 1, headerFastPath: false });
  const init = adaptive ? { headers: { Range: 'bytes=0-3' } } : {};
  return [pool.fetch(url, init), pool.fetch(url, init)];
}

// Exercise the actual worker message handler with a minimal WASM module.
let request;
globalThis.self = { postMessage(msg) { request = msg; } };
await import('./worker.js');
const jsUrl = 'data:text/javascript,export default function init(){} export let transport; export function set_fetch(f){transport=f;invalidated=undefined} export let invalidated; export function set_fetch_invalidation(f){invalidated=f}';
await self.onmessage({ data: { op: 'init', jsUrl, useSharedFetch: true } });
const { transport, invalidated } = await import(jsUrl);

async function workerFetch(status, responseHeaders = headers) {
  const pending = transport(url);
  assert.equal(request.type, 'proxy_fetch');
  await assert.doesNotReject(self.onmessage({ data: {
    type: 'proxy_fetch_response', fetchId: request.fetchId, ok: true, status,
    headers: responseHeaders, body: [204, 205, 304].includes(status) ? new ArrayBuffer(0) : bytes.buffer,
  } }));
  return pending;
}

for (const status of [204, 205, 304, 200, 206, 404]) {
  const bodyless = [204, 205, 304].includes(status);
  async function check(response) {
    assert.equal(response.status, status);
    for (const key of ['etag', 'content-type']) assert.equal(response.headers.get(key), headers[key]);
    if (bodyless) {
      assert.equal(response.body, null);
      assert.equal(response.headers.get('x-origin'), 'test');
    }
    assert.deepEqual(new Uint8Array(await response.arrayBuffer()), bodyless ? new Uint8Array() : bytes);
  }
  test('pool settles both consumers for ' + status, { timeout: 1000 }, async () => {
    await Promise.all(poolFetch(status).map(p => p.then(check)));
    if (bodyless) await Promise.all(poolFetch(status, true).map(p => p.then(check)));
  });
  test('worker settles ' + status, { timeout: 1000 }, async () => check(await workerFetch(status)));
}

for (const status of [0, 101, 999]) {
  test('pool rejects both consumers for ' + status, { timeout: 1000 }, async () => {
    await Promise.all(poolFetch(status).map(p => assert.rejects(p, RangeError)));
  });
  test('worker rejects invalid status ' + status, { timeout: 1000 }, async () => {
    await assert.rejects(workerFetch(status), RangeError);
  });
}
test('worker rejects malformed headers', { timeout: 1000 }, async () => {
  await assert.rejects(workerFetch(200, { 'bad header': 'x' }), TypeError);
});

test('worker forwards engine invalidations to the shared pool (#3513)', () => {
  invalidated('url', url);
  assert.deepEqual(request, { type: 'proxy_fetch_invalidate', scope: 'url', url });
  invalidated('all');
  assert.deepEqual(request, { type: 'proxy_fetch_invalidate', scope: 'all', url: undefined });
});
