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

// Interpolate UVs along every clipped triangle edge, including wrapped copies.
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

function clippedCells(mesh, view, visit) {
  visibleCells(mesh, view, (x, y) => {
    const p = y * stride + x * 4;
    const corners = [p, p + 4, p + stride, p + stride + 4].map(i => Array.from(mesh.subarray(i, i + 4)));
    const xs = corners.map(pt => pt[0]);
    for (let w = Math.ceil(view.west - Math.max(...xs)); w <= Math.floor(view.east - Math.min(...xs)); w++) {
      for (let poly of [[corners[0], corners[1], corners[2]], [corners[1], corners[2], corners[3]]]) {
        poly = clipPolygon(poly, 0, view.west - w, 1);
        poly = clipPolygon(poly, 0, view.east - w, -1);
        poly = clipPolygon(poly, 1, view.north, 1);
        poly = clipPolygon(poly, 1, view.south, -1);
        if (!poly.length) continue;
        const us = poly.map(pt => pt[2]), vs = poly.map(pt => pt[3]);
        visit(p, Math.min(...us), Math.max(...us), Math.min(...vs), Math.max(...vs));
      }
    }
  });
}

function visibleRows(tile, view) {
  let start = Infinity, end = 0;
  clippedCells(tile.mesh, view, (_, u0, u1, v0, v1) => {
    if (u0 >= u1 || v0 >= v1) return;
    start = Math.min(start, Math.floor(v0 * tile.drawH));
    end = Math.max(end, Math.ceil(v1 * tile.drawH));
  });
  return { start, end: Math.min(tile.drawH, end) };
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
    this.releaseTarget(gl);
  }

  releaseTarget(gl) {
    if (this.target) {
      gl.deleteFramebuffer(this.target.framebuffer);
      gl.deleteRenderbuffer(this.target.stencil);
      gl.deleteTexture(this.target.color);
      this.target = null;
    }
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
    const groups = await Promise.all([url, ...(opts?.extra_urls || [])].map(async (uri, i) => {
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
        vramTextures: this.entries.size + Number(!!this.target) });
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
      clippedCells(t.mesh, view, (p, u0, u1, v0, v1) => {
        const distance = q => Math.hypot(t.mesh[q] - t.mesh[p], t.mesh[q + 1] - t.mesh[p + 1]);
        scale = Math.max(scale, worldPixels * gridN * distance(p + 4) / t.width,
          worldPixels * gridN * distance(p + stride) / t.drawH);
        cells.push({ t, u0, u1, v0, v1 });
      });
    }
    let level = coarse;
    while (level > 0 && scale * base.width / levels[level].width > 1.5) level--;
    const fineSlots = layer.maxTextures - this.overview.length - 1; // One compositing texture during refinement.
    const visible = [];
    if (level !== coarse && fineSlots > 0) {
      const meta = levels[level];
      const seen = new Set();
      candidates: for (const { t, u0, u1, v0, v1 } of cells) {
        const col = u => (t.tx * base.tile_width + u * t.width) / base.width * meta.width / meta.tile_width;
        const row = v => (t.ty * base.tile_height + v * t.drawH) / base.height * meta.height / meta.tile_height;
        for (let ty = Math.floor(row(v0)); ty < Math.ceil(row(v1)); ty++) {
          for (let tx = Math.floor(col(u0)); tx < Math.ceil(col(u1)); tx++) {
            signal.throwIfAborted();
            const key = `${level}/${tx}/${ty}`;
            if (seen.has(key)) continue;
            seen.add(key);
            const tile = this.entries.get(key)?.tile ?? await this.tile(level, tx, ty, signal);
            signal.throwIfAborted();
            const needRows = visibleRows(tile, view).end;
            if (needRows) visible.push({ ...tile, needRows });
            if (visible.length >= fineSlots) break candidates;
          }
        }
      }
    }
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

  // Clear and write only our private stencil attachment. MapLibre can have live
  // tile IDs in every bit of its stencil buffer even when STENCIL_TEST is off.
  bindTarget(gl, width, height) {
    if (!this.target) {
      this.target = { framebuffer: gl.createFramebuffer(), stencil: gl.createRenderbuffer(),
        color: gl.createTexture() };
    }
    const target = this.target;
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, target.framebuffer);
    if (target.width === width && target.height === height) return;
    gl.bindTexture(gl.TEXTURE_2D, target.color);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.framebufferTexture2D(gl.DRAW_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target.color, 0);
    const previous = gl.getParameter(gl.RENDERBUFFER_BINDING);
    gl.bindRenderbuffer(gl.RENDERBUFFER, target.stencil);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.STENCIL_INDEX8, width, height);
    gl.bindRenderbuffer(gl.RENDERBUFFER, previous);
    gl.framebufferRenderbuffer(gl.DRAW_FRAMEBUFFER, gl.STENCIL_ATTACHMENT, gl.RENDERBUFFER, target.stencil);
    if (gl.checkFramebufferStatus(gl.DRAW_FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      throw new Error('Streaming composite framebuffer is incomplete');
    }
    Object.assign(target, { width, height });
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
    const drawEntry = entry => {
      gl.bindBuffer(gl.ARRAY_BUFFER, entry.vbo);
      gl.vertexAttribPointer(pos, 2, gl.FLOAT, false, 16, 0);
      gl.vertexAttribPointer(uv, 2, gl.FLOAT, false, 16, 8);
      gl.bindTexture(gl.TEXTURE_2D, entry.tex);
      gl.uniform1f(clip, entry.loaded / entry.tile.drawH);
      if (!visible && this.layer._firstDrawStart != null) {
        visible = visibleRows(entry.tile, view).start < entry.loaded;
      }
      for (let world = Math.ceil(view.west - entry.east); world <= Math.floor(view.east - entry.west); world++) {
        gl.uniform1f(wrap, world);
        gl.drawElements(gl.TRIANGLES, gridN * gridN * 6, gl.UNSIGNED_SHORT, 0);
      }
    };
    const entries = [...this.entries.values()];
    const stencilEnabled = gl.isEnabled(gl.STENCIL_TEST);
    const frontMask = stencilEnabled && gl.getParameter(gl.STENCIL_WRITEMASK);
    const backMask = stencilEnabled && gl.getParameter(gl.STENCIL_BACK_WRITEMASK);
    try {
      if (stencilEnabled) gl.stencilMask(0);
      if (entries.some(e => e.tile.ifd !== this.coarse)) {
        this.drawComposite(gl, program, pos, uv, entries, drawEntry);
      } else {
        entries.forEach(drawEntry);
      }
    } finally {
      if (stencilEnabled) {
        gl.stencilMaskSeparate(gl.FRONT, frontMask);
        gl.stencilMaskSeparate(gl.BACK, backMask);
      }
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, previous);
    }
    return visible;
  }

  drawComposite(gl, program, pos, uv, entries, drawEntry) {
    const framebuffer = gl.getParameter(gl.DRAW_FRAMEBUFFER_BINDING);
    const viewport = gl.getParameter(gl.VIEWPORT);
    const stencilTest = gl.isEnabled(gl.STENCIL_TEST);
    const scissor = gl.isEnabled(gl.SCISSOR_TEST);
    const colorMask = gl.getParameter(gl.COLOR_WRITEMASK);
    const faces = ['', 'BACK_'].map(prefix => {
      const get = name => gl.getParameter(gl[`STENCIL_${prefix}${name}`]);
      return { face: prefix ? gl.BACK : gl.FRONT, func: [get('FUNC'), get('REF'), get('VALUE_MASK')],
        mask: get('WRITEMASK'), op: [get('FAIL'), get('PASS_DEPTH_FAIL'), get('PASS_DEPTH_PASS')] };
    });
    try {
      this.bindTarget(gl, viewport[2], viewport[3]);
      gl.viewport(0, 0, viewport[2], viewport[3]);
      gl.disable(gl.SCISSOR_TEST);
      gl.colorMask(true, true, true, true);
      gl.enable(gl.STENCIL_TEST);
      gl.stencilMask(0xff);
      gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
      gl.clearBufferiv(gl.STENCIL, 0, [0]);
      gl.stencilFunc(gl.ALWAYS, 1, 0xff);
      gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
      entries.filter(e => e.tile.ifd !== this.coarse).forEach(drawEntry);
      gl.stencilMask(0);
      gl.stencilFunc(gl.EQUAL, 0, 0xff);
      entries.filter(e => e.tile.ifd === this.coarse).forEach(drawEntry);
    } finally {
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, framebuffer);
      gl.viewport(...viewport);
      gl.colorMask(...colorMask);
      if (scissor) gl.enable(gl.SCISSOR_TEST);
      if (!stencilTest) gl.disable(gl.STENCIL_TEST);
      for (const { face, func, mask, op } of faces) {
        gl.stencilFuncSeparate(face, ...func);
        gl.stencilMaskSeparate(face, mask);
        gl.stencilOpSeparate(face, ...op);
      }
    }

    // The target already contains premultiplied RGBA at the layer opacity.
    gl.bindBuffer(gl.ARRAY_BUFFER, this.layer._vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
      -1, -1, 0, 0, 1, -1, 1, 0, -1, 1, 0, 1, 1, 1, 1, 1,
    ]), gl.STREAM_DRAW);
    gl.vertexAttribPointer(pos, 2, gl.FLOAT, false, 16, 0);
    gl.vertexAttribPointer(uv, 2, gl.FLOAT, false, 16, 8);
    gl.bindTexture(gl.TEXTURE_2D, this.target.color);
    gl.uniform1f(gl.getUniformLocation(program, 'u_loadedV'), 1);
    const composite = gl.getUniformLocation(program, 'u_composite');
    const depthMask = gl.getParameter(gl.DEPTH_WRITEMASK);
    gl.depthMask(false);
    gl.uniform1i(composite, 1);
    try {
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    } finally {
      gl.uniform1i(composite, 0);
      gl.depthMask(depthMask);
    }
  }
}
