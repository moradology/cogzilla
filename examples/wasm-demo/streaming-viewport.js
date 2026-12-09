import { planRowStrips } from './streaming-gpu.js';

const gridN = 8;
const stride = (gridN + 1) * 4;

function viewBounds(map) {
  const b = map.getBounds();
  const y = lat => (1 - Math.asinh(Math.tan(Math.max(-85.051129, Math.min(85.051129, lat)) * Math.PI / 180)) / Math.PI) / 2;
  const west = (b.getWest() + 180) / 360;
  let east = (b.getEast() + 180) / 360;
  if (east < west) east++;
  return { west, east, north: y(b.getNorth()), south: y(b.getSouth()) };
}

// Cull against the same piecewise-linear surface used for drawing. Cell UV
// bounds also give a conservative last visible scanline on rotated grids.
function visibleCells(mesh, view, visit) {
  for (let y = 0; y < gridN; y++) {
    for (let x = 0; x < gridN; x++) {
      const i = y * stride + 4 * x;
      const corners = [i, i + 4, i + stride, i + stride + 4];
      const ys = corners.map(p => mesh[p + 1]);
      if (Math.max(...ys) < view.north || Math.min(...ys) > view.south) continue;
      const xs = corners.map(p => mesh[p]);
      if (Math.ceil(view.west - Math.max(...xs)) > Math.floor(view.east - Math.min(...xs))) continue;
      visit(x, y);
    }
  }
}

// Clip both mesh triangles to the viewport to find the exact visible V prefix,
// including rotated tiles and source grids whose scanlines run south to north.
function clipPolygon(points, axis, bound, direction) {
  const out = [];
  for (let i = 0; i < points.length; i++) {
    const a = points[(i + points.length - 1) % points.length];
    const b = points[i];
    const da = direction * (a[axis] - bound);
    const db = direction * (b[axis] - bound);
    if ((da < 0) !== (db < 0)) {
      const t = da / (da - db);
      out.push(a.map((v, j) => v + t * (b[j] - v)));
    }
    if (db >= 0) out.push(b);
  }
  return out;
}

function visibleRows(tile, view) {
  let maxV = 0;
  visibleCells(tile.mesh, view, (x, y) => {
    const p = y * stride + x * 4;
    const corners = [p, p + 4, p + stride, p + stride + 4].map(i =>
      [tile.mesh[i], tile.mesh[i + 1], tile.mesh[i + 3]]);
    const xs = corners.map(pt => pt[0]);
    for (let w = Math.ceil(view.west - Math.max(...xs)); w <= Math.floor(view.east - Math.min(...xs)); w++) {
      for (let poly of [[corners[0], corners[1], corners[2]], [corners[1], corners[2], corners[3]]]) {
        poly = clipPolygon(poly, 0, view.west - w, 1);
        poly = clipPolygon(poly, 0, view.east - w, -1);
        poly = clipPolygon(poly, 1, view.north, 1);
        poly = clipPolygon(poly, 1, view.south, -1);
        for (const pt of poly) maxV = Math.max(maxV, pt[2]);
      }
    }
  });
  return Math.min(tile.drawH, Math.ceil(maxV * tile.drawH));
}

export class StreamingViewport {
  constructor(layer, plans) {
    this.layer = layer;
    this.plans = plans;
    this.coarse = plans[0].coarsest_ifd_index;
    this.entries = new Map();
    this.indexBuffer = null;
    this.overview = [];
  }

  dispose() {
    const gl = this.layer._gl;
    for (const entry of this.entries.values()) this.remove(entry);
    if (this.indexBuffer) gl.deleteBuffer(this.indexBuffer);
  }

  remove(entry) {
    const gl = this.layer._gl;
    gl.deleteTexture(entry.tex);
    gl.deleteBuffer(entry.vbo);
    this.entries.delete(entry.key);
  }

  async tile(ifd, tx, ty, signal) {
    const { engine, url } = this.layer;
    const meta = this.plans[0].ifds[ifd];
    signal.throwIfAborted();
    const mesh = await engine.project_tile_mesh(url, ifd, tx, ty, gridN);
    return { ifd, tx, ty, key: `${ifd}/${tx}/${ty}`, mesh,
      width: Math.min(meta.tile_width, meta.width - tx * meta.tile_width),
      drawH: Math.min(meta.tile_height, meta.height - ty * meta.tile_height) };
  }

  async inputs(tile) {
    const { engine, opts, url } = this.layer;
    const groups = await Promise.all([url, ...(opts.extra_urls || [])].map(async (uri, i) => {
      const meta = this.plans[i].ifds[tile.ifd];
      const { data, mask } = await engine.streaming_tile_ranges(uri, tile.ifd, tile.tx, tile.ty);
      const input = (range, compression) => {
        if (!range) throw new Error('Sparse block');
        return { ...range, url: uri, compression };
      };
      const inputs = data.map(r => input(r, meta.compression));
      if (meta.mask_ifd) inputs.push(input(mask, meta.mask_ifd.compression));
      return inputs;
    }));
    return groups.flat();
  }

  async update(signal, startTime) {
    const { layer, coarse } = this;
    const levels = this.plans[0].ifds;
    const base = levels[coarse];
    if (!this.overview.length) {
      const jobs = [];
      if (base.tiles_across * base.tiles_down > layer.maxTextures) throw new Error('Overview exceeds texture budget');
      for (let y = 0; y < base.tiles_down; y++) {
        for (let x = 0; x < base.tiles_across; x++) jobs.push(this.tile(coarse, x, y, signal));
      }
      const overview = await Promise.all(jobs);
      signal.throwIfAborted();
      this.overview = overview;
    }
    let first = null;
    let completed = 0;
    let planned = 0;
    let gets = 0;
    const report = () => {
      const elapsed = performance.now() - startTime;
      layer.onTelemetry?.({ strategy: 'streaming-gpu', gets, ttftMs: first,
        totalMs: Math.round(elapsed), plannedStrips: planned, completedStrips: completed,
        vramTextures: this.entries.size });
    };
    const load = async tiles => {
      const missing = tiles.filter(t => (this.entries.get(t.key)?.loaded ?? 0) < t.needRows);
      const ready = await Promise.all(missing.map(async t => ({ ...t, inputs: await this.inputs(t) })));
      signal.throwIfAborted();
      const strips = planRowStrips(ready, { maxTiles: layer.maxStripWidth });
      planned += strips.length;
      await Promise.all(strips.map(async ({ tiles }) => {
        await layer.engine.streamTile({
          url: layer.url, optsJson: JSON.stringify(layer.opts), ifd: tiles[0].ifd,
          tiles: tiles.map(({ tx, ty, drawH, needRows, inputs }) => ({ tx, ty, drawH, needRows, inputs })),
        }, signal, batch => {
          if (signal.aborted) return;
          this.upload(tiles[batch.tileIndex], batch);
          layer._map.triggerRepaint();
          if (first === null) {
            first = Math.round(performance.now() - startTime);
            report();
          }
        });
        signal.throwIfAborted();
        gets += tiles[0].inputs.length;
        completed++;
        report();
      }));
    };

    await load(this.overview.map(t => ({ ...t, needRows: t.drawH })));
    signal.throwIfAborted();
    const view = viewBounds(layer._map);
    const worldPixels = 512 * 2 ** layer._map.getZoom();
    const cells = [];
    let scale = 0;
    for (const t of this.overview) {
      visibleCells(t.mesh, view, (x, y) => {
        const p = y * stride + x * 4;
        const distance = q => Math.hypot(t.mesh[q] - t.mesh[p], t.mesh[q + 1] - t.mesh[p + 1]);
        scale = Math.max(scale, worldPixels * gridN * distance(p + 4) / t.width,
          worldPixels * gridN * distance(p + stride) / t.drawH);
        cells.push({ t, x, y });
      });
    }
    let level = coarse;
    while (level > 0 && scale * base.width / levels[level].width > 1.5) level--;
    const wanted = new Map();
    const meta = levels[level];
    if (level !== coarse) {
      // Restrict fine mesh queries to the visible cells of the pinned overview.
      for (const { t, x, y } of cells) {
        const col = u => Math.floor((t.tx * base.tile_width + u * t.width / gridN) /
          base.width * meta.width / meta.tile_width);
        const row = v => Math.floor((t.ty * base.tile_height + v * t.drawH / gridN) /
          base.height * meta.height / meta.tile_height);
        for (let ty = row(y); ty <= Math.min(meta.tiles_down - 1, row(y + 1)); ty++) {
          for (let tx = col(x); tx <= Math.min(meta.tiles_across - 1, col(x + 1)); tx++) {
            wanted.set(`${level}/${tx}/${ty}`, { tx, ty });
          }
        }
      }
    }
    const active = await Promise.all([...wanted].map(async ([key, { tx, ty }]) => {
      const tile = this.entries.get(key)?.tile ?? await this.tile(level, tx, ty, signal);
      return { ...tile, needRows: visibleRows(tile, view) };
    }));
    signal.throwIfAborted();
    const visible = active.filter(t => t.needRows > 0);
    const keep = new Set(visible.map(t => t.key));
    for (const entry of this.entries.values()) {
      if (entry.tile.ifd !== coarse && !keep.has(entry.key)) this.remove(entry);
    }
    await load(visible);
    layer._map?.triggerRepaint();
  }

  upload(tile, { startRow, width, rowCount, rgba }) {
    const gl = this.layer._gl;
    let entry = this.entries.get(tile.key);
    if (!entry) {
      const limit = gl.getParameter(gl.MAX_TEXTURE_SIZE);
      if (tile.width > limit || tile.drawH > limit) throw new Error('Tile exceeds GPU texture size');
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, tile.width, tile.drawH);
      const vbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, tile.mesh, gl.STATIC_DRAW);
      const xs = tile.mesh.filter((_, i) => i % 4 === 0);
      entry = { key: tile.key, tex, tile, vbo, loaded: 0, west: Math.min(...xs), east: Math.max(...xs) };
      this.entries.set(tile.key, entry);
    }
    gl.bindTexture(gl.TEXTURE_2D, entry.tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, startRow, width, rowCount, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
    entry.loaded = Math.max(entry.loaded, startRow + rowCount);
  }

  draw(gl, program, pos, uv) {
    const previous = gl.getParameter(gl.ELEMENT_ARRAY_BUFFER_BINDING);
    if (!this.indexBuffer) {
      const indices = [];
      for (let y = 0; y < gridN; y++) {
        for (let x = 0; x < gridN; x++) {
          const a = y * (gridN + 1) + x;
          const b = a + gridN + 1;
          indices.push(a, b, a + 1, a + 1, b, b + 1);
        }
      }
      this.indexBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.indexBuffer);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(indices), gl.STATIC_DRAW);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.indexBuffer);
    const view = viewBounds(this.layer._map);
    const clip = gl.getUniformLocation(program, 'u_loadedV');
    const wrap = gl.getUniformLocation(program, 'u_world');
    let visible = false;
    // Overview entries are inserted first and remain pinned across camera changes.
    for (const entry of this.entries.values()) {
      gl.bindBuffer(gl.ARRAY_BUFFER, entry.vbo);
      gl.vertexAttribPointer(pos, 2, gl.FLOAT, false, 16, 0);
      gl.vertexAttribPointer(uv, 2, gl.FLOAT, false, 16, 8);
      gl.bindTexture(gl.TEXTURE_2D, entry.tex);
      gl.uniform1f(clip, entry.loaded / entry.tile.drawH);
      if (!visible && this.layer._firstDrawStart != null) {
        visibleCells(entry.tile.mesh, view, (_, y) => {
          if (y * entry.tile.drawH / gridN < entry.loaded) visible = true;
        });
      }
      for (let world = Math.ceil(view.west - entry.east); world <= Math.floor(view.east - entry.west); world++) {
        gl.uniform1f(wrap, world);
        gl.drawElements(gl.TRIANGLES, gridN * gridN * 6, gl.UNSIGNED_SHORT, 0);
      }
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, previous);
    return visible;
  }
}
