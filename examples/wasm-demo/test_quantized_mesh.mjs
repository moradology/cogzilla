import test from 'node:test';
import assert from 'node:assert/strict';
import { OFFSCREEN_TILE_LIMIT, createTerrainLayer, decodeQuantizedMesh, meshGeometry } from './terrain-layer.mjs';
import { CogzillaWorkerPool } from './worker-pool.js';

// Four corners in SW, SE, NE, NW order. Include all four edge lists after
// the triangles so this fixture has the complete Quantized-Mesh 1.0 layout.
function terrainQuad() {
  const buf = new ArrayBuffer(164), dv = new DataView(buf);
  dv.setFloat64(0, 6378200, true);
  dv.setFloat32(24, 50, true);
  dv.setFloat32(28, 150, true);
  dv.setFloat64(32, 6378200, true);
  dv.setFloat64(56, 5000, true);
  dv.setFloat64(64, 1.001, true);
  let offset = 88;
  function u32(v) { dv.setUint32(offset, v, true); offset += 4; }
  function u16(v) { dv.setUint16(offset, v, true); offset += 2; }
  u32(4);
  [0, 65534, 0, 65533, 0, 0, 65534, 0, 0, 65534, 65533, 20].forEach(u16);
  u32(2);
  [0, 0, 0, 3, 1, 0].forEach(u16);
  for (const edge of [[3, 0], [0, 1], [1, 2], [2, 3]]) {
    u32(2);
    edge.forEach(u16);
  }
  assert.equal(offset, buf.byteLength);
  return buf;
}

test('decodes zigzag coordinates, height range and high-water triangle indices', () => {
  const mesh = decodeQuantizedMesh(terrainQuad());
  assert.deepEqual([mesh.nv, mesh.nt, mesh.minH, mesh.maxH, mesh.wide], [4, 2, 50, 150, false]);
  assert.deepEqual([...mesh.u], [0, 32767, 32767, 0]);
  assert.deepEqual([...mesh.v], [0, 0, 32767, 32767]);
  assert.deepEqual([...mesh.h], [0, 32767, 0, 10]);
  assert.deepEqual([...mesh.indices], [0, 1, 2, 0, 2, 3]);
});

test('rejects truncated triangle data', () => {
  assert.throws(() => decodeQuantizedMesh(terrainQuad().slice(0, 125)), /Incomplete terrain triangles/);
});

// The pre-inlining geometry loop over MapLibre 4.7.1's `MercatorCoordinate.fromLngLat`.
function referenceGeometry(mesh, tile) {
  const R = 6371008.8, C = 2 * Math.PI * R;
  const fromLngLat = ([lng, lat], alt) => ({
    x: (180 + lng) / 360,
    y: (180 - (180 / Math.PI * Math.log(Math.tan(Math.PI / 4 + lat * Math.PI / 360)))) / 360,
    z: alt / (C * Math.cos(lat * Math.PI / 180)),
  });
  const { nv, u, v, h, minH, maxH, indices } = mesh;
  const vertices = new Float32Array(nv * 7);
  for (let i = 0; i < nv; i++) {
    const lon = tile.west + tile.span * u[i] / 32767;
    const lat = tile.south + tile.span * v[i] / 32767;
    const height = h[i] / 32767;
    const p = fromLngLat([lon, lat], minH + height * (maxH - minH));
    vertices.set([p.x, p.y, p.z, 0, 0, 0, height], i * 7);
  }
  const lines = new indices.constructor(indices.length * 2);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i], b = indices[i + 1], c = indices[i + 2];
    lines.set([a, b, b, c, c, a], 2 * i);
    const ia = a * 7, ib = b * 7, ic = c * 7;
    const ax = vertices[ib] - vertices[ia], bx = vertices[ic] - vertices[ia];
    const ay = vertices[ib + 1] - vertices[ia + 1], by = vertices[ic + 1] - vertices[ia + 1];
    const az = vertices[ib + 2] - vertices[ia + 2], bz = vertices[ic + 2] - vertices[ia + 2];
    for (const j of [ia, ib, ic]) {
      vertices[j + 3] += by * az - bz * ay;
      vertices[j + 4] += bz * ax - bx * az;
      vertices[j + 5] += bx * ay - by * ax;
    }
  }
  for (let i = 3; i < vertices.length; i += 7) {
    const len = Math.hypot(vertices[i], vertices[i + 1], vertices[i + 2]) || 1;
    for (let j = i; j < i + 3; j++) vertices[j] /= len;
  }
  return { vertices, lines };
}

test('inlined Mercator geometry matches MapLibre fromLngLat bit for bit', () => {
  // A 17×17 lattice split into right triangles, with a ridge.
  const n = 17, nv = n * n, idx = [];
  const u = new Uint16Array(nv), v = new Uint16Array(nv), h = new Uint16Array(nv);
  for (let i = 0; i < nv; i++) {
    const [c, r] = [i % n, Math.floor(i / n)];
    u[i] = Math.round(c / (n - 1) * 32767);
    v[i] = Math.round(r / (n - 1) * 32767);
    h[i] = Math.round(32767 * Math.abs(Math.sin(c * 0.7) * Math.cos(r * 0.4)));
    if (c < n - 1 && r < n - 1) idx.push(i, i + 1, i + n + 1, i, i + n + 1, i + n);
  }
  const mesh = { nv, nt: idx.length / 3, u, v, h, minH: 120, maxH: 4392, indices: new Uint16Array(idx) };
  const tile = { west: -121.9921875, south: 46.7578125, span: 0.17578125 };
  const got = meshGeometry(mesh, tile), want = referenceGeometry(mesh, tile);
  assert.deepEqual(new Uint32Array(got.vertices.buffer), new Uint32Array(want.vertices.buffer));
  assert.deepEqual(got.lines, want.lines);
});

test('overlapping refreshes share in-flight tiles and abort only unwanted ones', async () => {
  const controls = { 'qm-grid': { value: '65' }, 'qm-error': { value: '1' }, 'qmesh-stats': {} };
  globalThis.document = { getElementById: id => controls[id] };
  let view = { lng: 10, lat: 46 };
  const map = {
    getZoom: () => 10,
    getCenter: () => view,
    getBounds: () => ({ getNorth: () => view.lat + 0.3, getSouth: () => view.lat - 0.3, getWest: () => view.lng - 0.5, getEast: () => view.lng + 0.5 }),
    triggerRepaint() {}, on() {}, off() {},
  };
  const calls = [], aborted = [];
  const fetchTile = (_url, tile, _opts, signal) => new Promise((resolve, reject) => {
    calls.push(tile.key);
    signal.addEventListener('abort', () => { aborted.push(tile.key); reject(new DOMException('Aborted', 'AbortError')); });
    setTimeout(() => resolve(new ArrayBuffer(0)), 20);
  });
  const layer = createTerrainLayer(map, 'mem://dem.tif', fetchTile);
  layer.onAdd(map, { createVertexArray() {}, createProgram: () => ({}), createShader: () => ({}), shaderSource() {}, compileShader() {},
    getShaderParameter: () => true, attachShader() {}, deleteShader() {}, linkProgram() {}, getProgramParameter: () => true,
    getAttribLocation: () => 0, getUniformLocation: () => ({}), deleteProgram() {} });
  const first = new Set(calls);
  // Pan a little before the first batch lands: overlapping tiles are not requested again.
  view = { lng: 10.2, lat: 46 };
  await layer.refresh();
  assert.equal(calls.length, new Set(calls).size, 'no tile requested twice');
  assert.ok([...first].some(k => !calls.slice(first.size).includes(k)), 'the pan kept some first-batch tiles');
  assert.ok(aborted.every(k => first.has(k)), 'only first-batch tiles abort');
  layer.onRemove();
  delete globalThis.document;
});

test('terrain tiles spread across the least-loaded ready workers', async () => {
  const clients = [0, 1, 2, 3].map(() => {
    const c = { ready: true, draining: false, inFlightCount: 0, served: 0,
      async call() { c.inFlightCount++; c.served++; await new Promise(r => setTimeout(r, 5)); c.inFlightCount--; return null; } };
    return c;
  });
  clients[3].ready = false;
  const pool = new CogzillaWorkerPool({ clients, workerUrl: 'mock://w.js', jsUrl: 'mock://c.js', compiled: null, blockCacheBytes: 0, fetchPool: null });
  await Promise.all(Array.from({ length: 12 }, (_, i) => pool.renderTerrainTile('mem://dem.tif', 10, i % 4, i >> 2)));
  assert.deepEqual(clients.map(c => c.served), [4, 4, 4, 0]);
});

test('panning A -> B -> A reuses offscreen tiles without refetch or re-upload', async () => {
  const controls = { 'qm-grid': { value: '65' }, 'qm-error': { value: '1' }, 'qmesh-stats': {}, 'qm-wire': { checked: false }, 'qm-exag': { value: '1' } };
  globalThis.document = { getElementById: id => controls[id] };
  let view = { lng: 10, lat: 46 };
  const map = {
    getZoom: () => 10, getCenter: () => view,
    getBounds: () => ({ getNorth: () => view.lat + 0.3, getSouth: () => view.lat - 0.3, getWest: () => view.lng - 0.5, getEast: () => view.lng + 0.5 }),
    triggerRepaint() {}, on() {}, off() {},
  };
  const fetched = [];
  const fetchTile = async (_url, tile) => { fetched.push(tile.key); return terrainQuad(); };
  let created = 0, deleted = 0;
  const noop = () => {};
  const gl = new Proxy({ createVertexArray: noop, createProgram: () => ({}), createShader: () => ({}), getShaderParameter: () => true,
    getProgramParameter: () => true, getAttribLocation: () => 0, getUniformLocation: () => ({}),
    createBuffer: () => ({ id: ++created }), deleteBuffer: () => { deleted++; } }, { get: (t, k) => t[k] ?? noop });
  const layer = createTerrainLayer(map, 'mem://dem.tif', fetchTile);
  layer.onAdd(map, gl);
  await layer.refresh();
  layer.render(gl, new Float32Array(16));
  const [fetchesA, buffersA] = [fetched.length, created];
  assert.ok(fetchesA > 0 && buffersA > 0);
  view = { lng: 20, lat: 46 }; // B: no tile in common with A
  await layer.refresh();
  layer.render(gl, new Float32Array(16));
  assert.equal(deleted, 0, 'A stays uploaded while offscreen');
  const [fetchesB, buffersB] = [fetched.length, created];
  view = { lng: 10, lat: 46 }; // back to A
  await layer.refresh();
  layer.render(gl, new Float32Array(16));
  assert.equal(fetched.length, fetchesB, 'no refetch of A');
  assert.equal(created, buffersB, 'no re-upload of A');
  // New mesh settings drop every offscreen buffer; removal drops the rest.
  controls['qm-error'].value = '2';
  await layer.refresh();
  assert.ok(deleted > 0);
  layer.onRemove();
  assert.equal(deleted, created, 'every buffer deleted');
  delete globalThis.document;
});

test('offscreen retention evicts the least recently visible tiles past the limit', async () => {
  const controls = { 'qm-grid': { value: '65' }, 'qm-error': { value: '1' }, 'qmesh-stats': {} };
  globalThis.document = { getElementById: id => controls[id] };
  let view = { lng: 0, lat: 0 };
  const map = {
    getZoom: () => 10, getCenter: () => view,
    getBounds: () => ({ getNorth: () => view.lat + 0.1, getSouth: () => view.lat - 0.1, getWest: () => view.lng - 0.1, getEast: () => view.lng + 0.1 }),
    triggerRepaint() {}, on() {}, off() {},
  };
  const fetched = [];
  const layer = createTerrainLayer(map, 'mem://dem.tif', async (_u, tile) => { fetched.push(tile.key); return terrainQuad(); });
  const gl = new Proxy({ getShaderParameter: () => true, getProgramParameter: () => true }, { get: (t, k) => t[k] ?? (() => ({})) });
  layer.onAdd(map, gl);
  // Visit far more one-tile views than the cache holds, then return to the first.
  const first = { lng: 0.17, lat: 0.17 };
  for (let i = 0; i < OFFSCREEN_TILE_LIMIT + 4; i++) {
    view = { lng: first.lng + i, lat: first.lat };
    await layer.refresh();
  }
  const before = fetched.length;
  view = { lng: first.lng + OFFSCREEN_TILE_LIMIT + 2, lat: first.lat }; // recently seen: reused
  await layer.refresh();
  assert.equal(fetched.length, before);
  view = first; // evicted long ago: fetched again
  await layer.refresh();
  assert.equal(fetched.length, before + 1);
  layer.onRemove();
  delete globalThis.document;
});
