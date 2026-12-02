import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildShardedZarrV3Fixture,
  createCountingOrigin,
  installBrowserCorsFetchShim,
  isCorsSafelistedRange,
} from './bench_wasm_io.mjs';

test('isCorsSafelistedRange allows single start-end and flags suffix/multi ranges', () => {
  assert.equal(isCorsSafelistedRange(null), true);
  assert.equal(isCorsSafelistedRange('bytes=0-16383'), true);
  assert.equal(isCorsSafelistedRange('bytes=1024-4095'), true);
  assert.equal(isCorsSafelistedRange('bytes=-16384'), false);
  assert.equal(isCorsSafelistedRange('bytes=0-100, 200-300'), false);
  assert.equal(isCorsSafelistedRange('bytes=100-'), false);
});

test('createCountingOrigin serves ranges, suffix ranges, ignoreRange 200s, and counts OPTIONS preflights', async () => {
  const payload = Buffer.alloc(1024);
  for (let i = 0; i < payload.length; i++) payload[i] = i & 0xff;
  const files = new Map([['/data/shard.bin', payload]]);

  const origin = await createCountingOrigin({ files, rttMs: 0, exposeContentRange: true });
  const restore = installBrowserCorsFetchShim({ crossOrigin: true });
  try {
    // Safelisted range: 0 OPTIONS, 1 GET (206)
    const r1 = await fetch(`${origin.baseUrl}/data/shard.bin`, {
      headers: { Range: 'bytes=100-199' },
    });
    assert.equal(r1.status, 206);
    assert.equal(r1.headers.get('content-range'), 'bytes 100-199/1024');
    const b1 = new Uint8Array(await r1.arrayBuffer());
    assert.equal(b1.length, 100);
    assert.equal(b1[0], 100);
    assert.equal(origin.stats.options, 0);
    assert.equal(origin.stats.get, 1);

    // Suffix range: triggers 1 OPTIONS preflight + 1 GET (206)
    const r2 = await fetch(`${origin.baseUrl}/data/shard.bin`, {
      headers: { Range: 'bytes=-64' },
    });
    assert.equal(r2.status, 206);
    const b2 = new Uint8Array(await r2.arrayBuffer());
    assert.equal(b2.length, 64);
    assert.equal(b2[0], (1024 - 64) & 0xff);
    assert.equal(origin.stats.options, 1);
    assert.equal(origin.stats.get, 2);
    assert.equal(origin.stats.metadataGets, 1);
    assert.equal(origin.stats.dataGets, 1);
  } finally {
    restore();
    await origin.close();
  }
});

test('buildShardedZarrV3Fixture produces valid metadata, coords, and 2x2 shards', () => {
  const files = buildShardedZarrV3Fixture('/zarr');
  assert.ok(files.has('/zarr/zarr.json'));
  assert.ok(files.has('/zarr/elev/zarr.json'));
  assert.ok(files.has('/zarr/x/c/0'));
  assert.ok(files.has('/zarr/y/c/0'));
  for (const key of ['/zarr/elev/c/0/0', '/zarr/elev/c/0/1', '/zarr/elev/c/1/0', '/zarr/elev/c/1/1']) {
    const shard = files.get(key);
    assert.ok(shard && shard.length > 256, `missing or empty shard ${key}`);
  }
});
