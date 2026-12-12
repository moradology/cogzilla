// Quantized-mesh terrain layer benchmark: mesh → WebGL vertex geometry, worker-pool dispatch of a
// screenful of `.terrain` tiles, and a pan sequence that refreshes while tiles are in flight.
//
//   node benches/wasm/bench_terrain_layer.mjs [wasm-demo dir, default examples/wasm-demo]
//
// Run it once against each checkout's `examples/wasm-demo` to compare them. Workers are modelled
// as serial queues with a fixed per-tile render time, so dispatch rows measure scheduling only.
import { performance } from 'node:perf_hooks';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const dir = resolve(process.argv[2] || 'examples/wasm-demo');
const layerMod = await import(pathToFileURL(`${dir}/terrain-layer.mjs`));
const { CogzillaWorkerPool } = await import(pathToFileURL(`${dir}/worker-pool.js`));
const RENDER_MS = 30, WORKERS = 4;
const sleep = ms => new Promise(r => setTimeout(r, ms));

// MapLibre 4.7.1 `LngLat.convert` + `MercatorCoordinate.fromLngLat`, as the pre-inlining loop used them.
class LngLat {
  constructor(lng, lat) {
    if (isNaN(lng) || isNaN(lat)) throw new Error(`Invalid LngLat object: (${lng}, ${lat})`);
    this.lng = +lng; this.lat = +lat;
    if (this.lat > 90 || this.lat < -90) throw new Error('Invalid LngLat latitude value');
  }
  static convert(input) {
    if (input instanceof LngLat) return input;
    if (Array.isArray(input) && (input.length === 2 || input.length === 3)) return new LngLat(Number(input[0]), Number(input[1]));
    throw new Error('`LngLatLike` argument must be specified as a LngLat instance or an array');
  }
}
class MercatorCoordinate {
  constructor(x, y, z = 0) { this.x = +x; this.y = +y; this.z = +z; }
  static fromLngLat(lngLatLike, altitude = 0) {
    const ll = LngLat.convert(lngLatLike);
    return new MercatorCoordinate((180 + ll.lng) / 360,
      (180 - (180 / Math.PI * Math.log(Math.tan(Math.PI / 4 + ll.lat * Math.PI / 360)))) / 360,
      altitude / (2 * Math.PI * 6371008.8 * Math.cos(ll.lat * Math.PI / 180)));
  }
}

// The pre-inlining `geometry()` from terrain-layer.mjs.
function oldGeometry(mesh, tile) {
  const { nv, u, v, h, minH, maxH, indices } = mesh;
  const vertices = new Float32Array(nv * 7);
  for (let i = 0; i < nv; i++) {
    const lon = tile.west + tile.span * u[i] / 32767;
    const lat = tile.south + tile.span * v[i] / 32767;
    const height = h[i] / 32767;
    const p = MercatorCoordinate.fromLngLat([lon, lat], minH + height * (maxH - minH));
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
  return { vertices, indices, lines };
}

// A full `n × n` lattice mesh (what `mesh_error=0` decodes to) over rough terrain.
function latticeMesh(n) {
  const nv = n * n, nt = 2 * (n - 1) ** 2;
  const u = new Uint16Array(nv), v = new Uint16Array(nv), h = new Uint16Array(nv);
  const indices = nv > 65536 ? new Uint32Array(nt * 3) : new Uint16Array(nt * 3);
  for (let i = 0; i < nv; i++) {
    const c = i % n, r = Math.floor(i / n);
    u[i] = Math.round(c / (n - 1) * 32767);
    v[i] = Math.round(32767 - r / (n - 1) * 32767);
    h[i] = Math.round(16000 + 15000 * Math.sin(c * 0.11) * Math.cos(r * 0.07));
  }
  let k = 0;
  for (let r = 0; r < n - 1; r++) for (let c = 0; c < n - 1; c++) {
    const i = r * n + c;
    indices.set([i, i + n + 1, i + 1, i, i + n, i + n + 1], k);
    k += 6;
  }
  return { nv, nt, u, v, h, minH: 520, maxH: 4392, indices };
}

function time(name, iters, f) {
  for (let i = 0; i < 3; i++) f();
  const ms = [];
  for (let i = 0; i < iters; i++) {
    const t = performance.now();
    f();
    ms.push(performance.now() - t);
  }
  ms.sort((a, b) => a - b);
  console.log(`${name.padEnd(52)} median ${ms[iters >> 1].toFixed(2).padStart(8)} ms`);
}

// A worker that renders one request at a time, like a WASM worker's event loop.
function serialClient() {
  let tail = Promise.resolve();
  const c = {
    ready: true, draining: false, inFlightCount: 0, requests: 0,
    call() {
      c.inFlightCount++;
      c.requests++;
      const done = tail.then(() => sleep(RENDER_MS)).then(() => { c.inFlightCount--; return new ArrayBuffer(0); });
      tail = done;
      return done;
    },
  };
  return c;
}

function makePool() {
  const clients = Array.from({ length: WORKERS }, serialClient);
  const pool = new CogzillaWorkerPool({ clients, workerUrl: 'mock://w.js', jsUrl: 'mock://c.js', compiled: null, blockCacheBytes: 0, fetchPool: null });
  return { pool, requests: () => clients.reduce((s, c) => s + c.requests, 0) };
}

const tile = { west: -121.9921875, south: 46.7578125, span: 0.17578125 };
if (layerMod.meshGeometry) {
  for (const n of [129, 257]) {
    const mesh = latticeMesh(n);
    time(`geometry ${n}² lattice, MapLibre fromLngLat loop (before)`, 20, () => oldGeometry(mesh, tile));
    time(`geometry ${n}² lattice, meshGeometry (after)`, 20, () => layerMod.meshGeometry(mesh, tile));
  }
}

{
  const { pool } = makePool();
  const t = performance.now();
  await Promise.all(Array.from({ length: 12 }, (_, i) => pool.renderTerrainTile('mem://dem.tif', 10, 300 + (i % 4), 100 + (i >> 2))));
  console.log(`${`dispatch 12 tiles, ${WORKERS} workers × ${RENDER_MS} ms/tile`.padEnd(52)} wall   ${(performance.now() - t).toFixed(1).padStart(8)} ms`);
}

{
  const controls = { 'qm-grid': { value: '65' }, 'qm-error': { value: '1' }, 'qmesh-stats': {} };
  globalThis.document = { getElementById: id => controls[id] };
  let view = { lng: -121.76, lat: 46.85 };
  const map = {
    getZoom: () => 10.5, getCenter: () => view,
    getBounds: () => ({ getNorth: () => view.lat + 0.25, getSouth: () => view.lat - 0.25, getWest: () => view.lng - 0.45, getEast: () => view.lng + 0.45 }),
    triggerRepaint() {}, on() {}, off() {},
  };
  const { pool, requests } = makePool();
  const layer = layerMod.createTerrainLayer(map, 'mem://dem.tif', (url, { z, x, y }, opts) => pool.renderTerrainTile(url, z, x, y, opts));
  const gl = { createVertexArray() {}, createProgram: () => ({}), createShader: () => ({}), shaderSource() {}, compileShader() {},
    getShaderParameter: () => true, attachShader() {}, deleteShader() {}, linkProgram() {}, getProgramParameter: () => true,
    getAttribLocation: () => 0, getUniformLocation: () => ({}), deleteProgram() {} };
  const t = performance.now();
  layer.onAdd(map, gl);
  // Three `moveend`s 40 ms apart, each nudging the view east by a fifth of a tile.
  let last;
  for (let i = 1; i <= 3; i++) {
    await sleep(40);
    view = { lng: view.lng + 0.035, lat: view.lat };
    last = layer.refresh();
  }
  await last;
  console.log(`${'pan: 3 refreshes 40 ms apart, until last view loaded'.padEnd(52)} wall   ${(performance.now() - t).toFixed(1).padStart(8)} ms   tile renders requested ${requests()}`);
  layer.onRemove();
}
