import test from 'node:test';
import assert from 'node:assert/strict';
import { decodeQuantizedMesh } from './terrain-layer.mjs';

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
