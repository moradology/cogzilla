// Quantized-Mesh 1.0 vertex planes are zigzag deltas. Triangle indices use
// high-water-mark coding. Edge lists and optional extensions follow the triangles.
export function decodeQuantizedMesh(buf) {
  const view = new DataView(buf);
  const minH = view.getFloat32(24, true), maxH = view.getFloat32(28, true);
  const nv = view.getUint32(88, true);
  let offset = 92;
  if (nv * 6 > buf.byteLength - offset) throw new Error('Incomplete terrain vertices');
  function plane() {
    const values = new Uint16Array(nv);
    let value = 0;
    for (let i = 0; i < nv; i++) {
      const delta = view.getUint16(offset, true);
      offset += 2;
      value += (delta >>> 1) ^ -(delta & 1);
      if (value < 0 || value > 32767) throw new Error('Invalid quantized coordinate');
      values[i] = value;
    }
    return values;
  }
  const u = plane(), v = plane(), h = plane();
  const wide = nv > 65536;
  const size = wide ? 4 : 2;
  offset = Math.ceil(offset / size) * size;
  const nt = view.getUint32(offset, true);
  offset += 4;
  if (nt * 3 * size > buf.byteLength - offset) throw new Error('Incomplete terrain triangles');
  const indices = wide ? new Uint32Array(nt * 3) : new Uint16Array(nt * 3);
  let highest = 0;
  for (let i = 0; i < indices.length; i++, offset += size) {
    const code = wide ? view.getUint32(offset, true) : view.getUint16(offset, true);
    const index = highest - code;
    if (index < 0 || index >= nv) throw new Error('Invalid terrain index');
    indices[i] = index;
    if (code === 0) highest++;
  }
  return { minH, maxH, nv, nt, u, v, h, indices, wide };
}

function visibleTiles(map) {
  const z = Math.min(11, Math.max(6, Math.floor(map.getZoom()) - 1));
  const rows = 2 ** z, cols = 2 * rows, span = 180 / rows;
  const bounds = map.getBounds(), center = map.getCenter();
  const col = lon => (lon + 180) / span;
  const row = lat => (90 - lat) / span;
  const cx = col(center.lng), cy = row(center.lat);
  const tiles = [];
  // Limit the search even when the minimum mesh zoom covers a whole world.
  for (let y = Math.max(0, Math.floor(row(bounds.getNorth())), Math.floor(cy) - 12);
       y <= Math.min(rows - 1, Math.floor(row(bounds.getSouth())), Math.floor(cy) + 12); y++) {
    for (let worldX = Math.max(Math.floor(col(bounds.getWest())), Math.floor(cx) - 12);
         worldX <= Math.min(Math.floor(col(bounds.getEast())), Math.floor(cx) + 12); worldX++) {
      const x = ((worldX % cols) + cols) % cols;
      tiles.push({ z, x, y, west: worldX * span - 180, south: 90 - (y + 1) * span, span,
        key: [z, worldX, y].join('/'), distance: Math.hypot(worldX + 0.5 - cx, y + 0.5 - cy) });
    }
  }
  return tiles.sort((a, b) => a.distance - b.distance).slice(0, 12);
}

function geometry(mesh, tile) {
  const { nv, u, v, h, minH, maxH, indices } = mesh;
  // Interleaved position, area-weighted normal, normalized elevation.
  const vertices = new Float32Array(nv * 7);
  for (let i = 0; i < nv; i++) {
    const lon = tile.west + tile.span * u[i] / 32767;
    const lat = tile.south + tile.span * v[i] / 32767;
    const height = h[i] / 32767;
    const p = maplibregl.MercatorCoordinate.fromLngLat([lon, lat], minH + height * (maxH - minH));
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
    // Mercator Y increases southwards, reversing the geographic winding.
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

function terrainProgram(gl) {
  const program = gl.createProgram();
  function attach(type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, '#version 100\n' + source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const message = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(message || 'Terrain shader compilation failed');
    }
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  try {
    attach(gl.VERTEX_SHADER, `
      attribute vec3 pos, normal;
      attribute float height;
      uniform mat4 matrix;
      uniform float exag;
      varying lowp vec3 color;
      void main() {
        gl_Position = matrix * vec4(pos.xy, pos.z * exag, 1.0);
        vec3 n = normalize(vec3(normal.xy * exag, normal.z));
        vec3 ramp = mix(vec3(.18,.37,.24), vec3(.68,.54,.35), smoothstep(.0,.65,height));
        ramp = mix(ramp, vec3(.96,.95,.92), smoothstep(.65,1.,height));
        color = ramp * (.55 + .45 * max(dot(n, normalize(vec3(-.5,-.6,.8))), 0.));
      }`);
    attach(gl.FRAGMENT_SHADER, `
      precision mediump float;
      uniform bool wire;
      varying lowp vec3 color;
      void main() { gl_FragColor = vec4(wire ? vec3(.09,.12,.14) : color, 1.0); }`);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    return program;
  } catch (error) {
    gl.deleteProgram(program);
    throw error;
  }
}

function upload(gl, data, uintIndices) {
  const buffers = [];
  function buffer(target, values) {
    const id = gl.createBuffer();
    buffers.push(id);
    gl.bindBuffer(target, id);
    gl.bufferData(target, values, gl.STATIC_DRAW);
    return id;
  }
  const { vertices, indices, lines } = data;
  const wide = indices.BYTES_PER_ELEMENT === 4;
  if (wide && !uintIndices) {
    // WebGL1 without uint indices: expand this tile's two draw streams.
    const expand = ids => {
      const out = new Float32Array(ids.length * 7);
      ids.forEach((v, i) => out.set(vertices.subarray(v * 7, v * 7 + 7), i * 7));
      return buffer(gl.ARRAY_BUFFER, out);
    };
    return { buffers, solid: expand(indices), wire: expand(lines) };
  }
  return { buffers, attributes: buffer(gl.ARRAY_BUFFER, vertices),
    solid: buffer(gl.ELEMENT_ARRAY_BUFFER, indices), wire: buffer(gl.ELEMENT_ARRAY_BUFFER, lines),
    indexType: wide ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT };
}

export function createTerrainLayer(map, demUrl, fetchTile) {
  const el = id => document.getElementById(id);
  const tiles = new Map();
  let gl, program, attributes, uniforms, uintIndices, reqId = 0, qmeshActive = false;
  let controller;
  function dispose(tile) {
    tile.gpu?.buffers.forEach(b => gl.deleteBuffer(b));
  }
  async function refresh() {
    const request = ++reqId;
    controller?.abort();
    controller = new AbortController();
    const { signal } = controller;
    const current = () => qmeshActive && request === reqId;
    const started = performance.now();
    const grid = Number(el('qm-grid').value), error = Number(el('qm-error').value);
    const visible = visibleTiles(map);
    const key = tile => [grid, error, tile.key].join('/');
    const wanted = new Set(visible.map(key));
    for (const [id, tile] of tiles) {
      if (!wanted.has(id)) { dispose(tile); tiles.delete(id); }
    }
    let failure = '';
    function stats() {
      let count = 0, verts = 0, tris = 0, bytes = 0;
      for (const t of tiles.values()) {
        if (!t.nt) continue;
        count++; verts += t.nv; tris += t.nt; bytes += t.bytes;
      }
      const reduction = count ? Math.round(100 * (1 - tris / (count * 2 * (grid - 1) ** 2))) : 0;
      el('qmesh-stats').textContent = `${count} tiles · ${verts.toLocaleString()} verts · ${tris.toLocaleString()} tris (−${reduction}% vs ${grid}²) · ${(bytes / 1024).toFixed(1)} KB · ${Math.round(performance.now() - started)} ms${failure}`;
    }
    stats();
    map.triggerRepaint();
    await Promise.all(visible.map(async tile => {
      if (tiles.has(key(tile))) return;
      try {
        const buf = await fetchTile(demUrl, tile, { mesh_error: error, grid_size: grid }, signal);
        if (!current()) return;
        if (buf?.byteLength) {
          const mesh = decodeQuantizedMesh(buf);
          tiles.set(key(tile), { data: geometry(mesh, tile), nv: mesh.nv, nt: mesh.nt, bytes: buf.byteLength });
        } else {
          tiles.set(key(tile), { nt: 0 });
        }
        map.triggerRepaint();
      } catch (err) {
        if (!current()) return;
        failure = ' · ' + (err.message || err);
      }
      stats();
    }));
  }
  return {
    id: 'qmesh-3d', type: 'custom', renderingMode: '3d',
    refresh,
    onAdd(_map, context) {
      gl = context;
      program = terrainProgram(gl);
      uintIndices = typeof gl.createVertexArray === 'function' || gl.getExtension('OES_element_index_uint');
      attributes = ['pos','normal','height'].map(name => gl.getAttribLocation(program, name));
      uniforms = Object.fromEntries(['matrix','exag','wire'].map(name => [name, gl.getUniformLocation(program, name)]));
      qmeshActive = true;
      map.on('moveend', refresh);
      void refresh();
    },
    render(gl, matrix) {
      const wireframe = el('qm-wire').checked;
      gl.useProgram(program);
      gl.uniformMatrix4fv(uniforms.matrix, false, matrix);
      gl.uniform1f(uniforms.exag, Number(el('qm-exag').value));
      gl.disable(gl.CULL_FACE);
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(true);
      attributes.forEach(a => gl.enableVertexAttribArray(a));
      for (const tile of tiles.values()) {
        if (!tile.nt) continue;
        if (!tile.gpu) {
          tile.gpu = upload(gl, tile.data, uintIndices);
          tile.data = null;
        }
        const gpu = tile.gpu;
        function draw(wire) {
          const stream = wire ? gpu.wire : gpu.solid;
          const mode = wire ? gl.LINES : gl.TRIANGLES;
          const count = tile.nt * (wire ? 6 : 3);
          gl.bindBuffer(gl.ARRAY_BUFFER, gpu.attributes || stream);
          attributes.forEach((a, i) => gl.vertexAttribPointer(a, i === 2 ? 1 : 3, gl.FLOAT, false, 28, i * 12));
          gl.uniform1i(uniforms.wire, Number(wire));
          if (gpu.attributes) {
            gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, stream);
            gl.drawElements(mode, count, gpu.indexType, 0);
          } else gl.drawArrays(mode, 0, count);
        }
        if (wireframe) {
          gl.enable(gl.POLYGON_OFFSET_FILL);
          gl.polygonOffset(1, 1);
        }
        draw(false);
        if (wireframe) {
          gl.disable(gl.POLYGON_OFFSET_FILL);
          draw(true);
        }
      }
      attributes.forEach(a => gl.disableVertexAttribArray(a));
    },
    onRemove() {
      qmeshActive = false;
      reqId++;
      controller?.abort();
      map.off('moveend', refresh);
      tiles.forEach(dispose);
      tiles.clear();
      gl.deleteProgram(program);
    },
  };
}

// Inverse of the observer-centred WGS84 ellipsoidal LAEA used by compute_cog_viewshed.
// Convert geodetic to authalic latitude, invert the equal-area disk, then recover
// geodetic latitude by monotone inversion of the authalic integral.
export function inverseViewshedProjection(lon, lat) {
  const rad = Math.PI / 180, a = 6378137, f = 1 / 298.257223563;
  const e2 = f * (2 - f), e = Math.sqrt(e2);
  const q = s => (1 - e2) * (s / (1 - e2 * s * s) + Math.atanh(e * s) / e);
  const qp = q(1), rq = a * Math.sqrt(qp / 2);
  const s = Math.sin(lat * rad);
  const sb = Math.max(-1, Math.min(1, q(s) / qp)), cb = Math.sqrt(1 - sb * sb);
  const d = cb ? a * Math.cos(lat * rad) / (Math.sqrt(1 - e2 * s * s) * rq * cb) : 1;
  return (east, north) => {
    const x = east / d, y = north * d, rho = Math.hypot(x, y);
    if (!rho) return [lon, lat];
    const c = 2 * Math.asin(rho / (2 * rq));
    const sinC = Math.sin(c), cosC = Math.cos(c);
    const dl = Math.atan2(x * sinC, rho * cb * cosC - y * sb * sinC);
    const target = qp * (cosC * sb + y * sinC * cb / rho);
    let lo = -1, hi = 1;
    for (let i = 0; i < 52; i++) {
      const mid = (lo + hi) / 2;
      if (q(mid) < target) lo = mid; else hi = mid;
    }
    return [lon + dl / rad, Math.asin((lo + hi) / 2) / rad];
  };
}
