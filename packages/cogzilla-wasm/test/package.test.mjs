import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { CogzillaError, SharedFetchPool, createRenderer } from '../src/index.js';

const root = fileURLToPath(new URL('..', import.meta.url));
const tile = { z: 0, x: 0, y: 0 };
const metadata = { bounds: [-180, -85, 180, 85], epsg: 3857, width: 16, height: 16,
  bands: 1, dtype: 'uint8', minzoom: 0, maxzoom: 1 };

function mock() {
  const locals = new Map(), handles = new Map(), requests = new Map();
  const renders = [], opens = [], canceled = [];
  let next = 0;
  const w = {
    locals, handles, requests, renders, opens, canceled,
    register_local_file: (uri, blob) => locals.set(uri, blob),
    register_local_cog: (uri, bytes) => locals.set(uri, new Blob([bytes])),
    unregister_local(uri) { assert.ok(locals.delete(uri)); },
    async open_cog(url) {
      opens.push(url);
      return { ...metadata, width: locals.get(url)?.size ?? 16 };
    },
    async open_zarr(url, variable, encoded, reload) {
      const selectors = JSON.parse(encoded);
      opens.push({ url, variable, selectors, reload });
      const selection = Object.fromEntries(selectors.map(s => [s.split('=')[0],
        { index: s.startsWith('i=') ? 1 : reload ? 2 : 1, label: reload ? '9007199254740994' : '9007199254740993' }]));
      return { ...metadata, variable, selection };
    },
    compile_render_options(s) { handles.set(++next, JSON.parse(s)); return next; },
    compile_zarr_options(s) { return this.compile_render_options(s); },
    drop_render_options(id) { assert.ok(handles.delete(id)); },
    drop_zarr_options(id) { this.drop_render_options(id); },
    set_fetch(f) { this.transport = f; },
    async render_tile_with_handle_cancelable(id, url, z, x, y, handle) {
      renders.push({ id, url, z, x, y, ...handles.get(handle) });
      if (this.transport) {
        const ac = new AbortController();
        requests.set(id, ac);
        try {
          const r = await this.transport(url, { headers: { Range: 'bytes=0-1' }, signal: ac.signal });
          return new Uint8Array(await r.arrayBuffer());
        } finally { requests.delete(id); }
      }
      if (locals.has(url)) return new Uint8Array(await locals.get(url).arrayBuffer());
      return new Uint8Array([137, 80]);
    },
    render_zarr_tile_with_handle_cancelable(...args) { return this.render_tile_with_handle_cancelable(...args); },
    cancel_render(id) { canceled.push(id); requests.get(id)?.abort(); },
  };
  return w;
}

test('both npm entry points import without reading browser globals', () => {
  execFileSync(process.execPath, ['--input-type=module', '-e', `
    for (const key of ['window','fetch','WebAssembly']) {
      Object.defineProperty(globalThis, key, { get() { throw Error(key); } });
    }
    const a = await import('@cogzilla/wasm');
    const b = await import('@cogzilla/wasm/shared-fetch-pool');
    if (a.SharedFetchPool !== b.SharedFetchPool) throw Error('pool export');
  `], { cwd: root });
});

test('sessions own aliases and compiled options and returned buffers are independent', async () => {
  const w = mock();
  const a = await createRenderer({ wasmModule: w }), b = await createRenderer({ wasmModule: w });
  const bytes = Uint8Array.of(37, 4).subarray(0, 1);
  const inputs = [new File([bytes], 'scene.tif'), new File([Uint8Array.of(193)], 'scene.tif'),
    new Blob([bytes]), bytes, bytes.slice().buffer];
  const handles = await Promise.all(inputs.map(input => a.openCog(input)));
  const other = await b.openCog(inputs[1]);
  assert.equal(w.locals.size, 6);
  assert.ok(Object.isFrozen(handles[0].metadata.boundsWgs84));
  assert.ok(Object.isFrozen(handles[0].metadata));
  const png = await handles[0].renderTile(tile);
  assert.deepEqual(new Uint8Array(await handles[1].renderTile(tile)), Uint8Array.of(193));
  await other.renderTile(tile);
  assert.equal(w.handles.size, 2);
  a.dispose(); a.dispose();
  assert.equal(w.locals.size, 1);
  assert.equal(w.handles.size, 1);
  for (const call of [a.openCog('test'), ...handles.map(h => h.renderTile(tile))]) {
    await assert.rejects(call, e => e instanceof CogzillaError && e.code === 'DISPOSED');
  }
  assert.deepEqual(new Uint8Array(png), Uint8Array.of(37));
  assert.deepEqual(new Uint8Array(await other.renderTile(tile)), Uint8Array.of(193));
  b.dispose();
  assert.equal(w.handles.size, 0);
  assert.equal(w.locals.size, 0);
});

test('invalid coordinates and style/options reject before compilation or fetch', async () => {
  const w = mock(), r = await createRenderer({ wasmModule: w });
  const cog = await r.openCog('url');
  for (const coords of [null, {}, { ...tile, z: 256 }, { ...tile, x: 2 ** 32 },
    { ...tile, z: 0.5 }, { ...tile, z: -1 }, { ...tile, x: NaN }, { ...tile, y: -1 }, { ...tile, y: 1 }]) {
    await assert.rejects(cog.renderTile(coords), { code: 'INVALID_TILE' });
  }
  for (const opts of [{ colormpa: 'gray' }, { style: { kind: 'band', band: 1, colormpa: 'gray' } },
    { style: { kind: 'rgb', bands: [1, 2] } }, { style: { kind: 'band', band: 0 } },
    { style: { kind: 'expression', expression: 'b1', rescale: [null, 255] } }, { unscale: 'yes' }]) {
    await assert.rejects(cog.renderTile(tile, opts), { code: 'BAD_REQUEST' });
  }
  assert.equal(w.renders.length, 0);
  assert.equal(w.handles.size, 0);
  r.dispose();
});

test('Zarr selectors are lossless, immutable and refreshable', async () => {
  const w = mock(), r = await createRenderer({ wasmModule: w });
  const select = { i: { by: 'index', index: 1 }, exact: { by: 'label', label: '9007199254740993' },
    n: { by: 'nearest', label: '123' }, time: { by: 'latest' }, first: { by: 'first' } };
  for (const invalid of [{ by: 'label', label: 3 }, { by: 'nearest', label: NaN },
    ...[-1, 0.5, 2 ** 53].map(index => ({ by: 'index', index }))]) {
    await assert.rejects(r.openZarr('/z', { variable: 't', select: { i: invalid } }), { code: 'BAD_REQUEST' });
  }
  assert.equal(w.opens.length, 0);
  const view = await r.openZarr('/z', { variable: 't', select });
  assert.deepEqual(w.opens[0].selectors, ['i=index::1','exact=exact::9007199254740993','n=nearest::123','time=latest','first=first']);
  select.time.by = 'first';
  const updated = await view.refresh();
  assert.notEqual(view, updated);
  assert.deepEqual(w.opens[1].selectors, w.opens[0].selectors);
  assert.equal(w.opens[1].reload, true);
  assert.ok(Object.isFrozen(view.metadata.selection) && Object.isFrozen(view.metadata.selection.time));
  for (const [v, i] of [[updated, 2], [view, 1]]) {
    assert.equal(v.metadata.selection.time.index, i);
    await v.renderTile(tile, { style: { kind: 'band', band: 1, colormap: 'gray' } });
    assert.deepEqual(w.renders.at(-1).sel, Object.keys(select).map(k => k + '=index::' + (k === 'i' ? 1 : i)));
    assert.equal(w.renders.at(-1).variable, 't');
    assert.equal(w.renders.at(-1).bidx, undefined);
  }
  r.dispose();
  await assert.rejects(view.refresh(), { code: 'DISPOSED' });
});

test('pre-abort, mid-flight abort and disposal preserve a sibling shared fetch', async () => {
  const w = mock(), gate = Promise.withResolvers(), started = Promise.withResolvers();
  let count = 0;
  const pool = new SharedFetchPool({ baseFetch: async () => {
    ++count; started.resolve(); await gate.promise;
    return new Response(Uint8Array.of(137, 80), { status: 206, headers: { 'Content-Range': 'bytes 0-1/2' } });
  } });
  const opts = { wasmModule: w, fetch: pool.fetch.bind(pool) };
  const a = await createRenderer(opts), b = await createRenderer(opts);
  const url = 'https://example.test/scene.tif';
  const first = await a.openCog(url), sibling = await b.openCog(url);
  const err = { name: 'AbortError', code: 'ABORTED' };
  await assert.rejects(first.renderTile(tile, { signal: AbortSignal.abort() }), err);
  assert.equal(w.renders.length, 0);
  const ac = new AbortController();
  const canceled = assert.rejects(first.renderTile(tile, { signal: ac.signal }), err);
  const disposed = assert.rejects(first.renderTile(tile), err);
  const survivor = sibling.renderTile(tile);
  await started.promise;
  ac.abort(); await canceled;
  a.dispose(); await disposed;
  assert.deepEqual(w.canceled, w.renders.slice(0, 2).map(r => r.id));
  gate.resolve();
  assert.deepEqual(new Uint8Array(await survivor), Uint8Array.of(137, 80));
  assert.equal(count, 1);
  assert.equal(pool.stats().inFlightDedupHits, 2);
  b.dispose();
});

test('band stacks and mosaics preserve URL order and replace default styles', async () => {
  const w = mock(), r = await createRenderer({ wasmModule: w });
  const urls = ['a','b','c'];
  const stack = await r.openBandStack(urls, { style: { kind: 'expression', expression: 'b1/b2' } });
  const mosaic = await r.openMosaic(urls, { pixelSelection: 'highest' });
  urls[1] = 'changed';
  await stack.renderTile(tile);
  await mosaic.renderTile(tile);
  await stack.renderTile(tile, { style: { kind: 'rgb', bands: [3, 2, 1], rescale: [[0,1],[2,3],[4,5]] } });
  assert.deepEqual(w.opens, ['a', 'a']);
  for (const row of w.renders) assert.deepEqual(row.extra_urls, ['b','c']);
  assert.equal(w.renders[0].expression, 'b1/b2');
  assert.equal(w.renders[0].pixel_selection, undefined);
  assert.equal(w.renders[1].pixel_selection, 'highest');
  assert.equal(w.renders[2].expression, undefined);
  assert.deepEqual(w.renders[2].bidx, [3,2,1]);
  assert.deepEqual(w.renders[2].rescale_rgb, [[0,1],[2,3],[4,5]]);
  r.dispose();
});

test('npm pack includes the matching binary, JS, declarations and example', () => {
  const cache = mkdtempSync(join(tmpdir(), 'cogzilla-pack-'));
  try {
    const result = JSON.parse(execFileSync('npm', ['pack', '--dry-run', '--json', '--cache', cache], { cwd: root }));
    const [pack] = Object.values(result);
    const files = pack.files.map(f => f.path);
    assert.equal(pack.name, '@cogzilla/wasm');
    for (const path of ['src/index.js','src/index.d.ts','src/shared-fetch-pool.js','src/shared-fetch-pool.d.ts',
      'pkg/LICENSE','pkg/NOTICE','pkg/cogzilla_wasm.js','pkg/cogzilla_wasm_bg.wasm','examples/maplibre-protocol.js','README.md']) {
      assert.ok(files.includes(path), path);
    }
    assert.ok(files.every(p => !p.startsWith('test/') && !p.startsWith('scripts/')));
  } finally { rmSync(cache, { recursive: true, force: true }); }
});

test('packaged WASM renders real COG and Zarr PNGs and preserves sibling range reads', async () => {
  const { readFile } = await import('node:fs/promises');
  const { fixtureStore } = await import('./fixtures.mjs');
  const { checkPackage } = await import('./browser/check.js');
  const store = fixtureStore();
  const base = 'https://fixtures.test';
  const previous = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const path = new URL(input.url ?? input).pathname;
    const controls = {
      '/control/append': () => store.append(),
      '/control/release': () => store.release(),
      '/control/requested': () => store.requested,
      '/control/counts': () => store.counts.get('/first'),
      '/control/payloads': store.payloads,
    };
    if (Object.hasOwn(controls, path)) return Response.json(await controls[path]() ?? true);
    return store.fetch(input, init);
  };
  try {
    const module = await WebAssembly.compile(await readFile(new URL('../pkg/cogzilla_wasm_bg.wasm', import.meta.url)));
    await checkPackage(base, { module });
    const r = await createRenderer({ module });
    try {
      for (const [selector, index] of [[{ by: 'index', index: 1 }, 1], [{ by: 'first' }, 0],
        [{ by: 'label', label: '2026-01-03T00:00:00Z' }, 2]]) {
        const view = await r.openZarr(base + '/forecast', { variable: 'temperature_2m', select: { init_time: selector } });
        assert.equal(view.metadata.selection.init_time.index, index);
      }
    } finally { r.dispose(); }
  } finally { globalThis.fetch = previous; }
});

test('injected direct cancelable bindings receive serialized options and abort promptly', async () => {
  const w = mock(), pending = Promise.withResolvers();
  let request;
  delete w.compile_render_options;
  delete w.render_tile_with_handle_cancelable;
  delete w.compile_zarr_options;
  delete w.render_zarr_tile_with_handle_cancelable;
  w.render_zarr_tile_cancelable = async (id, url, z, x, y, json) => {
    assert.deepEqual(JSON.parse(json), { variable: 't', sel: [] });
    return Uint8Array.of(42);
  };
  w.render_tile_cancelable = (id, url, z, x, y, json) => {
    request = { id, url, z, x, y, options: JSON.parse(json) };
    return pending.promise;
  };
  const renderer = await createRenderer({ wasmModule: w });
  try {
    const cog = await renderer.openCog('example');
    const ac = new AbortController();
    const failed = assert.rejects(cog.renderTile(tile, { style: { kind: 'dem', algorithm: 'slope', zFactor: 2 },
      signal: ac.signal }), { name: 'AbortError', code: 'ABORTED' });
    ac.abort();
    await failed;
    assert.deepEqual(w.canceled, [request.id]);
    assert.deepEqual(request.options, { algorithm: 'slope', z_factor: 2 });
    const view = await renderer.openZarr('/z', { variable: 't' });
    assert.deepEqual(new Uint8Array(await view.renderTile(tile)), Uint8Array.of(42));
  } finally {
    pending.resolve(Uint8Array.of(1));
    renderer.dispose();
  }
});

test('real WASM preserves uint64 labels in positional, exact and nearest selections', async () => {
  const { readFile } = await import('node:fs/promises');
  const { fixtureStore } = await import('./fixtures.mjs');
  const store = fixtureStore({numericTime: true});
  const module = await readFile(new URL('../pkg/cogzilla_wasm_bg.wasm', import.meta.url));
  const renderer = await createRenderer({ module, fetch: store.fetch });
  try {
    for (const [selector, index, label] of [
      [{by: 'index', index: 0}, 0, '9007199254740993'],
      [{by: 'label', label: '9007199254740993'}, 0, '9007199254740993'],
      [{by: 'nearest', label: '9007199254740996'}, 1, '9007199254740997'],
    ]) {
      const view = await renderer.openZarr('https://fixtures.test/forecast', {variable: 'temperature_2m',
        select: {init_time: selector}});
      assert.deepEqual(view.metadata.selection.init_time, {index, label});
      assert.ok((await view.renderTile(tile)).byteLength > 8);
    }
  } finally { renderer.dispose(); }
});

test('default binding locates its sibling binary and respects an explicit wasmUrl', async () => {
  const { readFile } = await import('node:fs/promises');
  const { geotiff } = await import('./fixtures.mjs');
  const binary = new URL('../pkg/cogzilla_wasm_bg.wasm', import.meta.url);
  const bytes = await readFile(binary), fetched = [];
  const original = globalThis.fetch, override = 'https://assets.test/maps/custom.wasm';
  globalThis.fetch = async input => {
    const url = String(input.url ?? input);
    assert.ok(url === binary.href || url === override, url);
    fetched.push(url);
    return new Response(bytes, {headers: {'Content-Type': 'application/wasm'}});
  };
  try {
    for (const opts of [{}, {wasmUrl: override}]) {
      const renderer = await createRenderer(opts);
      try {
        const cog = await renderer.openCog(geotiff(8, 193));
        const png = await cog.renderTile(tile);
        assert.deepEqual([...new Uint8Array(png, 0, 8)], [137,80,78,71,13,10,26,10]);
      } finally { renderer.dispose(); }
    }
    assert.deepEqual(fetched, [binary.href, override]);
  } finally { globalThis.fetch = original; }
});

test('tile bounds follow the open TMS and per-render overrides', async () => {
  const { readFile } = await import('node:fs/promises');
  const { geotiff } = await import('./fixtures.mjs');
  const module = await readFile(new URL('../pkg/cogzilla_wasm_bg.wasm', import.meta.url));
  const renderer = await createRenderer({ module });
  const source = geotiff(16, 37);
  try {
    const cog = await renderer.openCog(source, { tms: 'WorldCRS84Quad' });
    const east = { ...tile, x: 1 };
    const png = await cog.renderTile(east);
    assert.deepEqual([...new Uint8Array(png, 0, 8)], [137,80,78,71,13,10,26,10]);
    for (const tms of ['WebMercatorQuad', 'WorldMercatorWGS84Quad']) {
      await assert.rejects(cog.renderTile(east, { tms }), { code: 'INVALID_TILE' });
    }
    await assert.rejects(cog.renderTile({ ...east, x: 2 }), { code: 'INVALID_TILE' });
    await assert.rejects(cog.renderTile({ ...east, y: 1 }), { code: 'INVALID_TILE' });
    const web = await renderer.openCog(source);
    await assert.rejects(web.renderTile(east), { code: 'INVALID_TILE' });
    assert.deepEqual(await web.renderTile(east, { tms: 'WorldCRS84Quad' }), png);
  } finally { renderer.dispose(); }
});

test('compiled styles use a bounded LRU and retire active handles after their last render', async () => {
  const w = mock(), gates = [Promise.withResolvers(), Promise.withResolvers()];
  let started = 0;
  w.render_tile_with_handle_cancelable = async (_id, _url, _z, _x, _y, handle) => {
    if (handle === 1) await gates[started++].promise;
    assert.ok(w.handles.has(handle));
    return Uint8Array.of(1);
  };
  const r = await createRenderer({ wasmModule: w });
  try {
    const cog = await r.openCog('scene');
    const render = max => cog.renderTile(tile, { style: { kind: 'band', band: 1, rescale: [0, max] } });
    const first = render(1), second = render(1);
    for (let i = 2; i <= 64; i++) await render(i);
    await render(2); // Retain handle 2 when the oldest inactive handle is evicted.
    await render(65);
    await render(66);
    assert.equal(w.handles.size, 65);
    assert.ok(w.handles.has(2));
    assert.ok(!w.handles.has(3));
    gates[0].resolve();
    await first;
    assert.ok(w.handles.has(1));
    gates[1].resolve();
    await second;
    assert.ok(!w.handles.has(1));
    assert.equal(w.handles.size, 64);
  } finally {
    for (const gate of gates) gate.resolve();
    r.dispose();
  }
  assert.equal(w.handles.size, 0);
});

test('real WASM distinguishes the literal label latest from the latest selector', async () => {
  const { readFile } = await import('node:fs/promises');
  const { fixtureStore } = await import('./fixtures.mjs');
  const store = fixtureStore({ timeLabels: ['latest', 'first'] });
  const module = await readFile(new URL('../pkg/cogzilla_wasm_bg.wasm', import.meta.url));
  const renderer = await createRenderer({ module, fetch: store.fetch });
  try {
    const open = selector => renderer.openZarr('https://fixtures.test/forecast', {
      variable: 'temperature_2m', select: { init_time: selector },
    });
    const exact = await open({ by: 'label', label: 'latest' });
    assert.deepEqual(exact.metadata.selection.init_time, { index: 0, label: 'latest' });
    await assert.rejects(open({ by: 'latest' }), /cannot resolve 'latest'/);
    const exactFirst = await open({ by: 'label', label: 'first' });
    const first = await open({ by: 'first' });
    assert.deepEqual(exactFirst.metadata.selection.init_time, { index: 1, label: 'first' });
    assert.deepEqual(first.metadata.selection.init_time, { index: 0, label: 'latest' });
  } finally { renderer.dispose(); }
});

test('aborting one style preserves the gated COG payload for a sibling style', async () => {
  const { readFile } = await import('node:fs/promises');
  const { fixtureStore } = await import('./fixtures.mjs');
  const store = fixtureStore();
  const module = await readFile(new URL('../pkg/cogzilla_wasm_bg.wasm', import.meta.url));
  const renderer = await createRenderer({ module, fetch: store.fetch });
  try {
    const cog = await renderer.openCog('https://fixtures.test/gated');
    const controller = new AbortController();
    const aborted = assert.rejects(cog.renderTile(tile, { signal: controller.signal }), { code: 'ABORTED' });
    await store.requested;
    const sibling = cog.renderTile(tile, { style: { kind: 'band', band: 1, rescale: [0, 80] } });
    controller.abort();
    await aborted;
    store.release();
    assert.deepEqual([...new Uint8Array(await sibling, 0, 8)], [137,80,78,71,13,10,26,10]);
    assert.equal(store.payloads(), 1);
  } finally { store.release(); renderer.dispose(); }
});

test('SharedFetchPool inherits an aborted Request signal unless explicitly cleared or replaced', async () => {
  const req = new Request('https://example.test/file', { signal: AbortSignal.abort() });
  const pool = new SharedFetchPool({ baseFetch: async (input, init) => {
    assert.equal(new Request(input, init).signal.aborted, false);
    return new Response('ok');
  } });
  await assert.rejects(pool.fetch(req), { name: 'AbortError' });
  assert.equal(await (await pool.fetch(req, { signal: null })).text(), 'ok');
  await assert.rejects(pool.fetch(req, { signal: undefined }), { name: 'AbortError' });
  assert.equal(await (await pool.fetch(req, { signal: new AbortController().signal })).text(), 'ok');
  assert.equal(pool.stats().originDispatches, 1);
});

test('binding errors preserve code, message, cause and stack while aborts pass through', async () => {
  const w = mock(), r = await createRenderer({ wasmModule: w });
  const cog = await r.openCog('url');
  const view = await r.openZarr('/z', { variable: 't' });
  const cause = Error('bad data');
  const native = Object.assign(Error('native failure', { cause }), { code: 'IO_ERROR' });
  const stack = native.stack;
  const failed = async call => assert.rejects(call, e => {
    assert.ok(e instanceof CogzillaError);
    assert.equal(e.code, native.code);
    assert.equal(e.message, native.message);
    assert.equal(e.cause, cause);
    assert.equal(e.stack, stack);
    return true;
  });
  w.open_cog = w.open_zarr = async () => { throw native; };
  await failed(r.openCog(new Uint8Array(1)));
  assert.equal(w.locals.size, 0);
  await failed(r.openZarr('/z', { variable: 't' }));
  await failed(view.refresh());
  w.render_tile_with_handle_cancelable = async () => { throw native; };
  await failed(cog.renderTile(tile));
  await failed(view.renderTile(tile));
  w.compile_render_options = () => { throw native; };
  await failed(cog.renderTile(tile, { unscale: true }));
  await failed(view.renderTile(tile, { unscale: true }));
  const abort = Object.assign(Error('native abort'), { name: 'AbortError', code: 'ABORTED' });
  w.open_cog = async () => { throw abort; };
  await assert.rejects(r.openCog('url'), e => e === abort && !(e instanceof CogzillaError));
  r.dispose();
});

test('metadata signals are per call, checked before work, and removed after settlement', async () => {
  const { getEventListeners } = await import('node:events');
  const w = mock(), r = await createRenderer({ wasmModule: w });
  const ac = new AbortController(), signal = ac.signal;
  const options = { variable: 't', select: { time: { by: 'latest' } } };
  const view = await r.openZarr('/z', { ...options, signal });
  const cog = await r.openCog('url', { signal });
  assert.equal(getEventListeners(signal, 'abort').length, 0);
  ac.abort();
  await cog.renderTile(tile);
  await view.refresh();
  assert.deepEqual(w.canceled, []);
  const abort = { name: 'AbortError', code: 'ABORTED' };
  const pending = Promise.withResolvers(), ids = [];
  w.open_cog = w.open_zarr = (...args) => { ids.push(args.at(-1)); return pending.promise; };
  for (const start of [
    signal => r.openCog(new Uint8Array(1), { signal }),
    signal => r.openZarr('/z', { ...options, signal }),
    signal => view.refresh({ signal }),
  ]) {
    const before = ids.length;
    await assert.rejects(start(signal), abort);
    await assert.rejects(start({}), { code: 'BAD_REQUEST' });
    assert.equal(ids.length, before);
    assert.equal(w.locals.size, 0);
    const controller = new AbortController();
    const canceled = assert.rejects(start(controller.signal), abort);
    assert.ok(Number.isInteger(ids[before]));
    controller.abort();
    await canceled;
    assert.equal(getEventListeners(controller.signal, 'abort').length, 0);
    assert.equal(w.locals.size, 0);
    assert.deepEqual(w.canceled, ids);
  }
  const disposed = assert.rejects(r.openCog(new Blob([])), abort);
  r.dispose();
  await disposed;
  assert.equal(w.locals.size, 0);
  assert.deepEqual(w.canceled, ids);
  pending.reject(Error('late native failure'));
});

test('MapLibre teardown disposes local COGs even when removal throws', async () => {
  const { addCogLayer } = await import('../examples/maplibre-protocol.js');
  for (const step of ['removeLayer', 'removeSource', 'removeProtocol']) {
    const w = mock(), failure = Error(step);
    const map = { addLayer() {}, addSource() {}, addProtocol() {}, getLayer: () => true,
      getSource: () => true, removeLayer() {}, removeSource() {}, removeProtocol() {},
      [step]() { throw failure; } };
    const remove = await addCogLayer(map, map, new Uint8Array(1), { wasmModule: w });
    assert.equal(w.locals.size, 1);
    assert.throws(remove, failure);
    assert.equal(w.locals.size, 0);
  }
});

test('real WASM failures use CogzillaError for metadata, option compilation and rendering', async () => {
  const { readFile } = await import('node:fs/promises');
  const { geotiff } = await import('./fixtures.mjs');
  const module = await readFile(new URL('../pkg/cogzilla_wasm_bg.wasm', import.meta.url));
  const r = await createRenderer({ module });
  const native = error => {
    assert.ok(error instanceof CogzillaError);
    assert.ok(error.cause instanceof Error);
    assert.equal(error.stack, error.cause.stack);
    assert.equal(error.message, error.cause.message);
    assert.ok(error.code && error.code === error.cause.code);
    return true;
  };
  try {
    await assert.rejects(r.openCog(Uint8Array.of(0)), native);
    await assert.rejects(r.openZarr('/z', { variable: 'invalid/' }), native);
    const cog = await r.openCog(geotiff(16, 42));
    await assert.rejects(cog.renderTile(tile, { reproject: 'invalid' }), native);
    await assert.rejects(cog.renderTile(tile, { style: { kind: 'band', band: 99 } }), native);
  } finally { r.dispose(); }
});

test('real WASM metadata cancellation detaches only its own fetches and allows retry', async () => {
  const { readFile } = await import('node:fs/promises');
  const { fixtureStore } = await import('./fixtures.mjs');
  const module = await WebAssembly.compile(await readFile(new URL('../pkg/cogzilla_wasm_bg.wasm', import.meta.url)));
  const base = 'https://fixtures.test';
  const opts = { variable: 'temperature_2m', select: { init_time: { by: 'latest' } } };
  for (const op of ['cog', 'zarr', 'refresh', 'shared']) {
    const store = fixtureStore(), started = Promise.withResolvers(), gate = Promise.withResolvers();
    let block = false, transfers = 0;
    const renderer = await createRenderer({ module, fetch: async (input, init) => {
      if (block) {
        ++transfers;
        started.resolve(init.signal);
        await gate.promise;
      }
      return store.fetch(input, init);
    } });
    try {
      const view = op === 'refresh' && await renderer.openZarr(base + '/forecast', opts);
      if (view) store.append();
      const start = signal => {
        if (view) return view.refresh({ signal });
        if (op === 'zarr') return renderer.openZarr(base + '/forecast', { ...opts, signal });
        return renderer.openCog(base + '/first', { signal });
      };
      const ac = new AbortController();
      block = true;
      const canceled = assert.rejects(start(ac.signal), { name: 'AbortError', code: 'ABORTED' });
      const sibling = op === 'shared' && start();
      const origin = await started.promise;
      ac.abort();
      await canceled;
      assert.equal(origin.aborted, !sibling, op);
      block = false;
      gate.resolve();
      const fresh = await (sibling || start());
      if (sibling) assert.equal(transfers, 1);
      if (op === 'cog' || sibling) assert.equal(fresh.metadata.width, 16);
      else assert.equal(fresh.metadata.selection.init_time.index, view ? 2 : 1);
    } finally { gate.resolve(); renderer.dispose(); }
  }
});

test('real WASM honors explicit Zarr reloads under a long TTL for pinned and latest selectors', async () => {
  const { readFile } = await import('node:fs/promises');
  const { fixtureStore } = await import('./fixtures.mjs');
  const store = fixtureStore();
  const module = await readFile(new URL('../pkg/cogzilla_wasm_bg.wasm', import.meta.url));
  const r = await createRenderer({ module, fetch: store.fetch, zarrLatestTtlMs: 3600000 });
  const open = by => r.openZarr('https://fixtures.test/forecast',
    { variable: 'temperature_2m', select: { init_time: { by } } });
  try {
    const first = await open('first'), latest = await open('latest');
    store.append();
    assert.equal((await open('latest')).metadata.time_steps, 2);
    const refreshed = await first.refresh();
    assert.equal(refreshed.metadata.time_steps, 3);
    assert.equal(refreshed.metadata.selection.init_time.index, 0);
    assert.equal(first.metadata.time_steps, 2);
    assert.equal((await latest.refresh()).metadata.selection.init_time.index, 2);
    assert.equal(latest.metadata.selection.init_time.index, 1);
  } finally { r.dispose(); }
});

test('packaged bindings return effective budgets and cancel metadata by ID', async () => {
  const { readFile } = await import('node:fs/promises');
  const { createSessionBindings } = await import('../pkg/cogzilla_wasm.js');
  const { fixtureStore } = await import('./fixtures.mjs');
  const w = createSessionBindings();
  await w.default({ module_or_path: await readFile(new URL('../pkg/cogzilla_wasm_bg.wasm', import.meta.url)) });
  assert.equal(w.set_block_cache_bytes(1), 1024 * 1024);
  w.set_fetch(null);
  w.set_fetch();
  const store = fixtureStore();
  w.set_fetch(store.fetch);
  const url = 'https://fixtures.test';
  const selectors = '["init_time=latest"]';
  for (const start of [
    () => w.open_cog(url + '/first', 7),
    () => w.open_zarr(url + '/forecast', 'temperature_2m', selectors, true, 7),
  ]) {
    const pending = start();
    assert.equal(w.cancel_render(7), true);
    assert.equal(w.cancel_render(7), false);
    await assert.rejects(pending, { name: 'AbortError', code: 'ABORTED' });
  }
  assert.equal(store.counts.size, 0);
  assert.equal((await w.open_cog(url + '/first')).width, 16);
  const open = (...args) => w.open_zarr(url + '/forecast', 'temperature_2m', selectors, ...args);
  assert.equal((await open()).time_steps, 2);
  store.append();
  assert.equal((await open(false)).time_steps, 2);
  assert.equal((await open(true)).time_steps, 3);
});

// A session whose binding layer reports a source invalidation the way WasmByteStore does.
function invalidatingSession() {
  const session = mock();
  // Like the real binding, replacing the transport drops the old transport's hook.
  session.set_fetch = f => { session.transport = f; session.invalidated = undefined; };
  session.set_fetch_invalidation = hook => { session.invalidated = hook; };
  return { session, bindings: { ...session, createSessionBindings: () => session } };
}

for (const wiring of ['owned pool', 'caller pool', 'caller pool without sessions']) {
  test('Rust invalidation detaches in-flight fetches of the ' + wiring + ' (#3513)', async () => {
    const sessions = !wiring.endsWith('without sessions');
    const { session, bindings } = invalidatingSession();
    const calls = [];
    const origin = (input, init) => {
      const call = Promise.withResolvers();
      calls.push(call);
      return call.promise;
    };
    const reply = (i, body) => calls[i].resolve(new Response(body, { status: 206, headers: { 'Content-Range': 'bytes 0-1/8' } }));
    const pool = new SharedFetchPool({ baseFetch: origin });
    const renderer = await createRenderer({ wasmModule: sessions ? bindings : session,
      fetch: wiring === 'owned pool' ? origin : pool });
    const url = 'https://example.test/a.tif';
    const read = async source => (await session.transport(source, { headers: { Range: 'bytes=0-1' } })).text();
    try {
      let n = 0;
      for (const report of [['url', url], ['prefix', 'https://example.test'], ['all']]) {
        const old = read(url);
        await new Promise(setImmediate);
        session.invalidated?.(...report);
        const fresh = read(url);
        await new Promise(setImmediate);
        reply(n, 'v1');
        if (calls[n + 1]) reply(n + 1, 'v2');
        assert.equal(await old, 'v1');
        assert.equal(await fresh, 'v2', report[0] + ' invalidation served stale bytes');
        n += 2;
        session.invalidated('all');
      }
    } finally { renderer.dispose(); }
  });
}

test('real WASM reports invalidations so later reads never join older fetches (#3513)', async () => {
  const { readFile } = await import('node:fs/promises');
  const { createSessionBindings } = await import('../pkg/cogzilla_wasm.js');
  const { geotiff, payloadOffset } = await import('./fixtures.mjs');
  const module = await WebAssembly.compile(await readFile(new URL('../pkg/cogzilla_wasm_bg.wasm', import.meta.url)));
  const url = 'https://fixtures.test/scene.tif';
  const reports = [];
  let session, version = 1, hold = null;
  const held = Promise.withResolvers();
  const origin = async (input, init) => {
    const [, start, last] = /^bytes=(\d+)-(\d+)$/.exec(new Request(input, init).headers.get('range')).map(Number);
    const bytes = geotiff(16, version === 1 ? 37 : 193), etag = '"v' + version + '"';
    const end = Math.min(last, bytes.length - 1);
    if (hold && start >= payloadOffset) { const gate = hold; hold = null; held.resolve(); await gate; }
    return new Response(bytes.subarray(start, end + 1), { status: 206, headers: { ETag: etag,
      'Cache-Control': 'max-age=3600', 'Content-Range': `bytes ${start}-${end}/${bytes.length}` } });
  };
  const bindings = { createSessionBindings() {
    session = createSessionBindings();
    const install = session.set_fetch_invalidation;
    if (install) session.set_fetch_invalidation = hook => install((...args) => { reports.push(args); hook(...args); });
    return session;
  } };
  const renderer = await createRenderer({ module, wasmModule: bindings, fetch: origin });
  const reference = createSessionBindings();
  await reference.default({ module_or_path: module });
  reference.set_fetch(origin);
  // JSON options, because clear_caches() drops compiled handles.
  const png = async (wasm = session) =>
    Buffer.from(await wasm.render_tile(url, 0, 0, 0, JSON.stringify({ bidx: 1, rescale: [0, 255] })));
  try {
    const gate = Promise.withResolvers();
    hold = gate.promise;
    const old = png();
    await held.promise;
    version = 2;
    session.clear_caches();
    const fresh = png();
    // Give the second render time to either join the held payload or fetch its own.
    await new Promise(resolve => setTimeout(resolve, 100));
    gate.resolve();
    const [stale, current] = await Promise.all([old, fresh]);
    assert.notDeepEqual(current, stale, 'render after clear_caches() returned pre-invalidation pixels');
    assert.deepEqual(current, await png(reference));
    assert.deepEqual(reports.map(r => r[0]), ['all']);

    // An ETag rotation is detected inside Rust and reported for that URL alone.
    session.clear_caches();
    await renderer.openCog(url);
    version = 1;
    reports.length = 0;
    assert.deepEqual(await png(), stale);
    assert.ok(reports.length > 0);
    for (const report of reports) assert.deepEqual(report, ['url', url]);

    // The hook survives clear_caches() but not a new transport.
    let calls = 0;
    for (const fetch of [origin, null]) {
      session.set_fetch(origin);
      session.set_fetch_invalidation(() => ++calls);
      session.clear_caches();
      session.clear_caches();
      assert.equal(calls, 2);
      session.set_fetch(fetch);
      session.clear_caches();
      assert.equal(calls, 2);
      calls = 0;
    }
  } finally { renderer.dispose(); }
});
