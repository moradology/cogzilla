import test from 'node:test';
import assert from 'node:assert/strict';

import {
  buildDatetimeRange,
  buildStacMosaicSpec,
  createCatalogRequestGuard,
  discoverStacScenes,
  extractScenesFromPayload,
  needsAllOverlaps,
  normalizeBbox,
} from './stac-catalog.js';

test('normalizeBbox and buildDatetimeRange validate bounds and dates', () => {
  assert.deepEqual(normalizeBbox('-122.6, 47.4, -122.0, 47.8'), [-122.6, 47.4, -122, 47.8]);
  assert.throws(() => normalizeBbox('-122.0, 47.4, -122.6, 47.8'), /Invalid WGS84 bbox/);
  assert.throws(() => normalizeBbox('not,a,bbox'), /4 finite numbers/);

  assert.equal(
    buildDatetimeRange('2025-07-01', '2025-08-31'),
    '2025-07-01T00:00:00Z/2025-08-31T23:59:59Z',
  );
  assert.equal(buildDatetimeRange('', ''), undefined);
  assert.throws(() => buildDatetimeRange('2025-08-31', '2025-07-01'), /on or before/);
});

test('discoverStacScenes queries POST /search, sorts newest-first, and supports cloud filter', async () => {
  const calls = [];
  const fakeFetch = async (url, init = {}) => {
    calls.push({ url, method: init.method, body: JSON.parse(init.body) });
    return {
      ok: true,
      status: 200,
      async json() {
        return {
          type: 'FeatureCollection',
          features: [
            {
              id: 'scene-older',
              properties: { datetime: '2025-07-10T18:00:00Z', 'eo:cloud_cover': 12.5 },
              assets: { visual: { href: 'https://cdn.example/older.tif' } },
            },
            {
              id: 'scene-newest',
              properties: { datetime: '2025-08-29T18:00:00Z', 'eo:cloud_cover': 85.0 },
              assets: { visual: { href: 'https://cdn.example/newest.tif' } },
            },
            {
              id: 'scene-mid',
              properties: { datetime: '2025-08-05T18:00:00Z', 'eo:cloud_cover': 5.0 },
              assets: { visual: { href: 'https://cdn.example/mid.tif' } },
            },
          ],
        };
      },
    };
  };

  const res = await discoverStacScenes({
    catalogUrl: 'https://earth-search.aws.element84.com/v1',
    collection: 'sentinel-2-l2a',
    bbox: [-122.55, 47.45, -122.15, 47.75],
    startDate: '2025-07-01',
    endDate: '2025-08-31',
    assetKey: 'visual',
    compositing: 'p25',
    maxScenes: 2,
    maxCloudCover: 90,
    fetchImpl: fakeFetch,
  });

  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, 'https://earth-search.aws.element84.com/v1/search');
  assert.deepEqual(calls[0].body.collections, ['sentinel-2-l2a']);
  assert.deepEqual(calls[0].body.query, { 'eo:cloud_cover': { lte: 90 } });
  assert.equal(res.mode, 'stac');
  assert.equal(res.needsAllOverlaps, true);
  assert.deepEqual(
    res.scenes.map((s) => s.id),
    ['scene-newest', 'scene-mid'],
  );
  assert.equal(res.scenes[0].cloudCover, 85);

  const spec = buildStacMosaicSpec(res.scenes, { compositing: 'p25' });
  assert.equal(spec.url, 'https://cdn.example/newest.tif');
  assert.deepEqual(spec.opts.extra_urls, ['https://cdn.example/mid.tif']);
  assert.equal(spec.opts.pixel_selection, 'p25');
});

test('discoverStacScenes supports optional pgstac mode with exitwhenfull/skipcovered toggle', async () => {
  const seenUrls = [];
  const fakeFetch = async (url, init = {}) => {
    seenUrls.push({ url, method: init.method || 'GET' });
    if (url.endsWith('/searches/register')) {
      return { ok: true, status: 200, async json() { return { id: 'hash123' }; } };
    }
    return {
      ok: true,
      status: 200,
      async json() {
        return [
          {
            id: 'scene-2026-06-22',
            datetime: '2026-06-22T18:00:00Z',
            assets: { visual: { href: '/cogs/scene-2026-06-22.tif' } },
          },
          {
            id: 'scene-2026-06-15',
            datetime: '2026-06-15T18:00:00Z',
            assets: { visual: { href: '/cogs/scene-2026-06-15.tif' } },
          },
        ];
      },
    };
  };

  assert.equal(needsAllOverlaps('first'), false);
  assert.equal(needsAllOverlaps('p25'), true);

  await discoverStacScenes({
    catalogUrl: 'http://127.0.0.1:8080/pgstac',
    mode: 'pgstac',
    collection: 'demo-puget-overlap',
    bbox: [-122.6, 47.4, -122.0, 47.8],
    compositing: 'first',
    fetchImpl: fakeFetch,
  });
  assert.match(seenUrls[1].url, /exitwhenfull=true/);
  assert.match(seenUrls[1].url, /skipcovered=true/);

  await discoverStacScenes({
    catalogUrl: 'http://127.0.0.1:8080/pgstac',
    mode: 'pgstac',
    collection: 'demo-puget-overlap',
    bbox: [-122.6, 47.4, -122.0, 47.8],
    compositing: 'p25',
    fetchImpl: fakeFetch,
  });
  assert.match(seenUrls[3].url, /exitwhenfull=false/);
  assert.match(seenUrls[3].url, /skipcovered=false/);
});

test('createCatalogRequestGuard aborts previous request and rejects stale completions', () => {
  const guard = createCatalogRequestGuard();
  const req1 = guard.begin();
  assert.equal(req1.isCurrent(), true);
  assert.equal(req1.signal.aborted, false);

  const req2 = guard.begin();
  assert.equal(req1.signal.aborted, true);
  assert.equal(req1.isCurrent(), false);
  assert.equal(req2.isCurrent(), true);

  guard.cancel();
  assert.equal(req2.signal.aborted, true);
  assert.equal(req2.isCurrent(), false);
});

test('extractScenesFromPayload rejects malformed payload', () => {
  assert.throws(() => extractScenesFromPayload({ hello: 'world' }), /Unexpected STAC catalog payload/);
});
