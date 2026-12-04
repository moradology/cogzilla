import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildCogzillaTileUrl,
  parseCogzillaTileUrl,
  registerCogzillaProtocol,
} from './cogzilla-maplibre.js';
import { CogzillaWorkerPool } from './worker-pool.js';

test('buildCogzillaTileUrl and parseCogzillaTileUrl round-trip stateless style-JSON URLs', () => {
  const tpl = buildCogzillaTileUrl('https://s3.example/B08.tif', {
    extra_urls: ['https://s3.example/B04.tif'],
    expression: '(b1 - b2) / (b1 + b2)',
    rescale: [-0.2, 0.8],
    colormap_name: 'rdylgn',
    reproject: 'bilinear',
    azimuth: 315,
    unscale: true,
  });
  assert.ok(tpl.startsWith('cogzilla://cog?'));
  assert.ok(tpl.endsWith('&z={z}&x={x}&y={y}'));

  const concrete = tpl.replace('{z}', '12').replace('{x}', '655').replace('{y}', '1430');
  const parsed = parseCogzillaTileUrl(concrete);
  assert.equal(parsed.mode, 'stateless');
  assert.equal(parsed.url, 'https://s3.example/B08.tif');
  assert.equal(parsed.z, 12);
  assert.equal(parsed.x, 655);
  assert.equal(parsed.y, 1430);
  assert.deepEqual(parsed.opts, {
    extra_urls: ['https://s3.example/B04.tif'],
    expression: '(b1 - b2) / (b1 + b2)',
    rescale: [-0.2, 0.8],
    colormap_name: 'rdylgn',
    reproject: 'bilinear',
    azimuth: 315,
    unscale: true,
  });
});

test('registerCogzillaProtocol handles stateless LRU eviction, AbortSignal forwarding, and reactive addCogLayer lifecycle', async () => {
  let nextHandle = 1;
  const compiled = new Map();
  const dropped = [];
  const renders = [];

  const mockEngine = {
    async compileOptions(_kind, optsJson) {
      const h = nextHandle++;
      compiled.set(h, optsJson);
      return h;
    },
    async dropOptions(h) {
      dropped.push(h);
      compiled.delete(h);
    },
    async openCog(url) {
      return { url, bounds: [-122, 46, -121, 47], minzoom: 8, maxzoom: 14 };
    },
    async renderTile(url, z, x, y, handle, signal) {
      renders.push({ url, z, x, y, handle, aborted: !!signal?.aborted });
      return new Uint8Array([1, 2, 3]).buffer;
    },
    fetchStats() {
      return { originDispatches: 4, hedgesFired: 1, hedgeWins: 1 };
    },
  };

  let registeredHandler = null;
  let removedProtocol = null;
  const mockMapLibre = {
    addProtocol(name, fn) {
      assert.equal(name, 'cogzilla');
      registeredHandler = fn;
    },
    removeProtocol(name) {
      removedProtocol = name;
    },
  };

  const sources = new Map();
  const layers = new Map();
  const fitCalls = [];
  const mockMap = {
    addSource(id, def) {
      sources.set(id, {
        ...def,
        setTiles(newTiles) {
          this.tiles = newTiles;
        },
      });
    },
    getSource(id) {
      return sources.get(id);
    },
    removeSource(id) {
      sources.delete(id);
    },
    addLayer(def) {
      layers.set(def.id, { ...def });
    },
    getLayer(id) {
      return layers.get(id);
    },
    removeLayer(id) {
      layers.delete(id);
    },
    setPaintProperty(id, k, v) {
      layers.get(id).paint[k] = v;
    },
    setLayoutProperty(id, k, v) {
      layers.get(id).layout = { ...(layers.get(id).layout || {}), [k]: v };
    },
    fitBounds(bounds, opts) {
      fitCalls.push({ bounds, opts });
    },
  };

  const cogzilla = await registerCogzillaProtocol(mockMapLibre, {
    engine: mockEngine,
    maxCompiledHandles: 2,
    preferBitmap: false,
  });

  // 1. Stateless URLs + LRU handle eviction (maxCompiledHandles = 2)
  const ac = new AbortController();
  const u1 = cogzilla.buildTileUrl('https://s3.example/a.tif', { algorithm: 'hillshade' }).replace('{z}', '11').replace('{x}', '1').replace('{y}', '2');
  const u2 = cogzilla.buildTileUrl('https://s3.example/a.tif', { colormap_name: 'viridis' }).replace('{z}', '11').replace('{x}', '1').replace('{y}', '2');
  const u3 = cogzilla.buildTileUrl('https://s3.example/a.tif', { colormap_name: 'inferno' }).replace('{z}', '11').replace('{x}', '1').replace('{y}', '2');

  await registeredHandler({ url: u1 }, ac);
  await registeredHandler({ url: u2 }, ac);
  await registeredHandler({ url: u3 }, ac); // evicts handle 1!
  await new Promise((r) => setTimeout(r, 5));
  assert.ok(dropped.includes(1), 'oldest stateless handle must be evicted and dropped');
  assert.equal(renders.length, 3);

  // 2. Reactive addCogLayer + fitBounds + setOptions + remove
  const layer = await cogzilla.addCogLayer(mockMap, 'rainier', {
    url: 'https://s3.example/dem.tif',
    algorithm: 'hillshade',
    opacity: 0.85,
  });
  assert.ok(sources.has('rainier-source'));
  assert.ok(layers.has('rainier'));

  const tileUrlBefore = sources.get('rainier-source').tiles[0].replace('{z}', '11').replace('{x}', '5').replace('{y}', '6');
  await registeredHandler({ url: tileUrlBefore }, ac);
  assert.equal(renders[renders.length - 1].url, 'https://s3.example/dem.tif');

  await layer.fitBounds();
  assert.equal(fitCalls.length, 1);
  assert.deepEqual(fitCalls[0].bounds, [[-122, 46], [-121, 47]]);

  const oldHandleCount = dropped.length;
  await layer.setOptions({ algorithm: 'shaded_relief', rescale: [0, 4400] });
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(dropped.length, oldHandleCount + 1, 'setOptions must drop previous handle');

  layer.setOpacity(0.5);
  assert.equal(layers.get('rainier').paint['raster-opacity'], 0.5);
  layer.setVisible(false);
  assert.equal(layers.get('rainier').layout.visibility, 'none');

  layer.remove();
  assert.equal(layers.has('rainier'), false);
  assert.equal(sources.has('rainier-source'), false);

  assert.equal(cogzilla.stats().hedgeWins, 1);
  await cogzilla.dispose();
  assert.equal(removedProtocol, 'cogzilla');
});

test('addCogLayer.setOptions discards stale out-of-order compile results', async () => {
  const compiles = [];
  const dropped = [];
  const applied = [];
  const sources = new Map();
  const mockEngine = {
    compileOptions: () => {
      const id = compiles.length + 1;
      return new Promise((r) => compiles.push(() => r(id)));
    },
    dropOptions: async (h) => dropped.push(h),
    setMotionActive() {},
    clearCaches() {},
  };
  const mockMap = {
    addSource: (id, def) => sources.set(id, { ...def, setTiles(t) { this.tiles = t; applied.push(t[0]); } }),
    getSource: (id) => sources.get(id),
    removeSource: (id) => sources.delete(id),
    addLayer() {},
    getLayer: () => null,
    removeLayer() {},
  };
  const cogzilla = await registerCogzillaProtocol(
    { addProtocol() {}, removeProtocol() {} },
    { engine: mockEngine, preferBitmap: false },
  );

  const pAdd = cogzilla.addCogLayer(mockMap, 'dem', { url: 'https://s3.example/dem.tif', rescale: [0, 1000] });
  compiles[0]();
  const layer = await pAdd;

  const pStale = layer.setOptions({ rescale: [0, 2000] });
  const pLatest = layer.setOptions({ rescale: [0, 3000] });
  compiles[2]();
  await pLatest;
  compiles[1]();
  await pStale;

  assert.equal(applied.length, 1, 'stale setOptions must not overwrite tiles');
  assert.ok(dropped.includes(2), 'stale handle must be dropped');
  await cogzilla.dispose();
});

test('_flushStripGroup single-tile fallback keeps shared tile alive if one waiter aborts', async () => {
  let dispatchSignal = null;
  let resolveRender = null;
  const fakePool = {
    _stripSingleTiles: 0,
    _dispatchRender: (_op, _u, _z, _x, _y, _h, sig) => {
      dispatchSignal = sig;
      return new Promise((res) => (resolveRender = res));
    },
  };
  const mk = (ac) => {
    const w = { x: 10, signal: ac.signal, aborted: false };
    w.promise = new Promise((res, rej) => {
      w.resolve = res;
      w.reject = rej;
      ac.signal.addEventListener('abort', () => { w.aborted = true; rej(Object.assign(new Error(), { name: 'AbortError' })); }, { once: true });
    });
    return w;
  };
  const ac1 = new AbortController();
  const ac2 = new AbortController();
  const w1 = mk(ac1);
  const w2 = mk(ac2);
  CogzillaWorkerPool.prototype._flushStripGroup.call(fakePool, { url: 'u', z: 11, y: 20, poolHandle: {}, waiters: [w1, w2] });

  ac1.abort();
  await assert.rejects(w1.promise, { name: 'AbortError' });
  assert.equal(dispatchSignal.aborted, false);
  resolveRender('bm');
  assert.equal(await w2.promise, 'bm');
});
