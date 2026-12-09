import { StreamingViewport } from './streaming-viewport.js';

/**
 * Stock MapLibre GL JS `CustomLayerInterface` powered by `cogzilla-wasm` (#1932).
 *
 * Zero MapLibre fork required:
 * - Owns the viewport bounds & zoom directly (`map.getBounds()`, `map.getZoom()`).
 * - Pre-coalesces all missing viewport tiles into balanced horizontal `<= maxStripWidth × 1`
 *   strips **PRIOR to sending any HTTP request**, keeping a full viewport inside a single
 *   browser 6-connection HTTP/1.1 S3 wave (zero spiral fragmentation, 0 ms batching wait).
 * - Uploads raw RGBA8 strip buffers from WASM straight into WebGL2 (`gl.texImage2D`),
 *   bypassing both PNG encoding/decoding and `ImageBitmap` copies.
 * - Cancels stale in-flight strips immediately on rapid pan/zoom.
 */

const WORKER_COLORS_RGBA = [
  [0.22, 0.74, 0.97, 0.95], // W0 cyan
  [0.29, 0.87, 0.50, 0.95], // W1 lime
  [0.98, 0.75, 0.14, 0.95], // W2 amber
  [0.96, 0.45, 0.71, 0.95], // W3 magenta
];

function lon2x(lon, z) {
  const n = Math.pow(2, z);
  return Math.max(0, Math.min(n - 1, Math.floor(((lon + 180) / 360) * n)));
}

function lat2y(lat, z) {
  const n = Math.pow(2, z);
  const clamped = Math.max(-85.05112878, Math.min(85.05112878, lat));
  const r = (clamped * Math.PI) / 180;
  return Math.max(
    0,
    Math.min(
      n - 1,
      Math.floor(((1 - Math.log(Math.tan(r) + 1 / Math.cos(r)) / Math.PI) / 2) * n),
    ),
  );
}

/**
 * Pack sorted missing X coordinates on a single row `y` into balanced horizontal strips
 * of width `<= maxStripWidth` (never merging across gaps > 1 tile).
 */
export function planRowStrips(missingXs, maxStripWidth = 4) {
  if (missingXs.length === 0) return [];
  const xs = [...missingXs].sort((a, b) => a - b);

  // 1. Split into contiguous / 1-tile-gap runs
  const runs = [];
  let cur = [xs[0]];
  for (let i = 1; i < xs.length; i++) {
    if (xs[i] - cur[cur.length - 1] <= 2) {
      cur.push(xs[i]);
    } else {
      runs.push(cur);
      cur = [xs[i]];
    }
  }
  runs.push(cur);

  // 2. Balance each run into strips of width <= maxStripWidth (e.g. 5 -> 3+2, 6 -> 3+3, 8 -> 4+4)
  const strips = [];
  for (const run of runs) {
    const startX = run[0];
    const endX = run[run.length - 1];
    const span = endX - startX + 1;
    const chunks = Math.ceil(span / maxStripWidth);
    let x = startX;
    for (let c = 0; c < chunks; c++) {
      const rem = endX - x + 1;
      const remChunks = chunks - c;
      const w = Math.ceil(rem / remChunks);
      strips.push({ minX: x, maxX: x + w - 1 });
      x += w;
    }
  }
  return strips;
}

export class CogzillaStripLayer {
  constructor({
    id = 'cogzilla-strips',
    engine,
    url,
    opts = {},
    strategy = 'strip',
    maxStripWidth = 4,
    maxTextures = 72,
    opacity = 1.0,
    showBorders = true,
    onTelemetry = null,
    onFirstDraw = null,
  }) {
    this.id = id;
    this.type = 'custom';
    this.renderingMode = '2d';

    this.engine = engine;
    this.url = url;
    this.opts = opts;
    this.strategy = strategy;
    this.maxStripWidth = maxStripWidth;
    this.maxTextures = maxTextures;
    this.opacity = opacity;
    this.showBorders = showBorders;
    this.onTelemetry = onTelemetry;
    this.onFirstDraw = onFirstDraw;

    this._map = null;
    this._gl = null;
    this._progTex = null;
    this._progLine = null;
    this._vbo = null;
    this._handle = null;
    this._textures = new Map(); // key: `${z}/${y}/${minX}-${maxX}` -> { tex, z, y, minX, maxX, workerIdx, lastUsed }
    this._coveredTiles = new Set(); // `${z}/${x}/${y}` already rendered into a texture
    this._inflightTiles = new Set(); // `${z}/${x}/${y}` currently in flight
    this._abortCtrl = null;
    this._tick = 0;
    this._moveTimer = null;
    this._gen = 0;
  }

  onAdd(map, gl) {
    this._map = map;
    this._gl = gl;
    this._initShaders(gl);

    this._onMoveStart = () => {
      if (this._streaming) this._cancelInFlight();
      if (this._moveTimer) {
        clearTimeout(this._moveTimer);
        this._moveTimer = null;
      }
    };
    this._onMoveEnd = () => {
      this._scheduleViewport();
    };
    map.on('movestart', this._onMoveStart);
    map.on('moveend', this._onMoveEnd);
    this._onStyleData = () => {
      if (this._streaming) this._scheduleViewport();
    };
    map.on('styledata', this._onStyleData);

    void this._initAndLoad().catch(err => console.warn('CogzillaStripLayer load error:', err));
  }

  onRemove(map, gl) {
    this._gen++;
    map.off('styledata', this._onStyleData);
    if (this._onMoveStart) map.off('movestart', this._onMoveStart);
    if (this._onMoveEnd) map.off('moveend', this._onMoveEnd);
    this._cancelInFlight();
    this._clearTextures(gl);
    if (this._vbo) gl.deleteBuffer(this._vbo);
    if (this._progTex) gl.deleteProgram(this._progTex);
    if (this._progLine) gl.deleteProgram(this._progLine);
    if (this._handle) {
      const h = this._handle;
      this._handle = null;
      void this.engine.dropOptions(h);
    }
    this._map = this._gl = null;
  }

  setShowBorders(show) {
    this.showBorders = !!show;
    this._map?.triggerRepaint();
  }

  async setSource(url, opts = {}) {
    const gen = ++this._gen;
    this.url = url;
    this.opts = opts;
    this._cancelInFlight();
    if (this._gl) this._clearTextures(this._gl);
    if (this._handle) {
      const old = this._handle;
      this._handle = null;
      await this.engine.dropOptions(old);
    }
    if (gen === this._gen && this._gl) await this._initAndLoad();
  }

  async coldReload() {
    const gen = ++this._gen;
    this._cancelInFlight();
    if (this._gl) this._clearTextures(this._gl);
    this._handle = null;
    await this.engine.clearCaches();
    if (gen !== this._gen || !this._gl) return;
    await this._initAndLoad();
  }

  async _initAndLoad() {
    const gen = ++this._gen;
    const start = performance.now();
    this._firstDrawStart = start;
    if (['auto', 'streaming-gpu'].includes(this.strategy) && this.engine.probe_streaming_plan &&
        this._gl?.texStorage2D && this._gl.getParameter(this._gl.STENCIL_BITS) > 0 && !this.url.startsWith('local://')) {
      try {
        const plan = await this.engine.probe_streaming_plan(this.url, JSON.stringify(this.opts));
        if (gen !== this._gen) return;
        if (plan.streamable) {
          const extra = await Promise.all((this.opts?.extra_urls || []).map(url =>
            this.engine.probe_streaming_plan(url, '{}')));
          if (gen !== this._gen) return;
          if (extra.every(p => p.streamable)) {
            this._streaming = new StreamingViewport(this, [plan, ...extra]);
            this._scheduleViewport(start);
            return;
          }
        }
      } catch {
        if (gen !== this._gen) return;
      }
    }
    await this._loadStrips(gen, start);
  }

  async _loadStrips(gen, start) {
    // auto_stretch is a streaming probe hint, outside the render-options schema.
    const { auto_stretch, ...opts } = this.opts || {};
    const handle = await this.engine.compileOptions('cog', JSON.stringify(opts));
    if (gen !== this._gen) {
      await this.engine.dropOptions(handle);
      return;
    }
    this._handle = handle;
    // Ensure byte-range adaptive window is OFF while pre-planned strips are active (no compounding)
    if (typeof this.engine.setAdaptiveCoalesce === 'function') {
      this.engine.setAdaptiveCoalesce(null);
    }
    this._scheduleViewport(start);
  }

  _cancelInFlight() {
    if (this._abortCtrl) {
      this._abortCtrl.abort();
      this._abortCtrl = null;
    }
    this._inflightTiles.clear();
  }

  _clearTextures(gl) {
    this._streaming?.dispose();
    this._streaming = null;
    this._backdrop?.dispose();
    this._backdrop = null;
    for (const entry of this._textures.values()) {
      gl.deleteTexture(entry.tex);
    }
    this._textures.clear();
    this._coveredTiles.clear();
    this._map?.triggerRepaint();
  }

  _evictIfNeeded() {
    if (!this._gl || this._textures.size <= this.maxTextures) return;
    const entries = Array.from(this._textures.entries()).sort((a, b) => a[1].lastUsed - b[1].lastUsed);
    while (this._textures.size > this.maxTextures && entries.length > 0) {
      const [key, entry] = entries.shift();
      this._gl.deleteTexture(entry.tex);
      this._textures.delete(key);
      for (let x = entry.minX; x <= entry.maxX; x++) {
        this._coveredTiles.delete(`${entry.z}/${x}/${entry.y}`);
      }
    }
  }

  _fallbackToStrips(gen, start) {
    this._cancelInFlight();
    // Keep the overview visible until the first replacement strip arrives.
    this._backdrop = this._streaming;
    this._streaming = null;
    for (const entry of this._backdrop.entries.values()) {
      if (entry.tile.ifd !== this._backdrop.coarse) this._backdrop.remove(entry);
    }
    this._backdrop.releaseTarget(this._gl);
    void this._loadStrips(gen, start).catch(err => console.warn('CogzillaStripLayer fallback error:', err));
  }

  _scheduleViewport(start = performance.now()) {
    if (this._streaming) {
      this._cancelInFlight();
      if (this._map.isMoving?.()) return;
      const ac = this._abortCtrl = new AbortController();
      const gen = this._gen;
      void this._streaming.update(ac.signal, start).catch(() => {
        if (ac.signal.aborted || gen !== this._gen) return;
        this._fallbackToStrips(gen, start);
      });
      return;
    }
    if (!this._map || !this._gl || !this._handle) return;
    const b = this._map.getBounds();
    const z = Math.max(0, Math.min(18, Math.floor(this._map.getZoom())));
    const x0 = lon2x(b.getWest(), z);
    const x1 = lon2x(b.getEast(), z);
    const y0 = lat2y(b.getNorth(), z);
    const y1 = lat2y(b.getSouth(), z);

    // Collect missing tiles per row BEFORE sending any network request!
    const plannedStrips = [];
    for (let y = y0; y <= y1; y++) {
      const missingXs = [];
      for (let x = x0; x <= x1; x++) {
        const tk = `${z}/${x}/${y}`;
        if (!this._coveredTiles.has(tk) && !this._inflightTiles.has(tk)) {
          missingXs.push(x);
        }
      }
      for (const s of planRowStrips(missingXs, this.maxStripWidth)) {
        plannedStrips.push({ z, y, minX: s.minX, maxX: s.maxX });
      }
    }

    if (plannedStrips.length === 0) return;

    this._cancelInFlight();
    const ac = new AbortController();
    this._abortCtrl = ac;
    const gen = this._gen;
    const handle = this._handle;
    const url = this.url;

    for (const s of plannedStrips) {
      for (let x = s.minX; x <= s.maxX; x++) {
        this._inflightTiles.add(`${s.z}/${x}/${s.y}`);
      }
    }

    const fBefore = this.engine.fetchStats ? this.engine.fetchStats() : null;
    const t0 = start;
    let ttft = null;
    let completed = 0;

    // Dispatch all pre-coalesced strips in parallel across W0..W3 at t=0!
    Promise.all(
      plannedStrips.map(async (s, idx) => {
        try {
          const res = await this.engine.renderTileStripRgba(
            url,
            s.z,
            s.minX,
            s.maxX,
            s.y,
            handle,
            ac.signal,
            idx,
          );
          if (ac.signal.aborted || gen !== this._gen || !this._gl) return;
          this._backdrop?.dispose();
          this._backdrop = null;
          this._uploadStripTexture(s, res);
          completed += 1;
          const now = performance.now() - t0;
          if (ttft === null) ttft = now;
          this._map?.triggerRepaint();
          this._emitTelemetry(fBefore, t0, ttft, now, plannedStrips.length, completed);
        } catch (err) {
          if (err?.name !== 'AbortError') {
            console.warn('CogzillaStripLayer strip error:', err);
          }
        } finally {
          for (let x = s.minX; x <= s.maxX; x++) {
            this._inflightTiles.delete(`${s.z}/${x}/${s.y}`);
          }
        }
      }),
    );
  }

  _uploadStripTexture(s, res) {
    const gl = this._gl;
    const key = `${s.z}/${s.y}/${s.minX}-${s.maxX}`;
    const existing = this._textures.get(key);
    if (existing) gl.deleteTexture(existing.tex);

    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      res.width,
      res.height,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array(res.buffer),
    );

    this._textures.set(key, {
      tex,
      z: s.z,
      y: s.y,
      minX: s.minX,
      maxX: s.maxX,
      workerIdx: res.workerIdx,
      lastUsed: ++this._tick,
    });
    for (let x = s.minX; x <= s.maxX; x++) {
      this._coveredTiles.add(`${s.z}/${x}/${s.y}`);
    }
    this._evictIfNeeded();
  }

  _emitTelemetry(fBefore, t0, ttft, total, plannedStrips, completedStrips) {
    if (!this.onTelemetry) return;
    const fAfter = this.engine.fetchStats ? this.engine.fetchStats() : null;
    this.onTelemetry({
      strategy: 'strip',
      gets: fAfter && fBefore ? fAfter.originDispatches - fBefore.originDispatches : 0,
      totalOriginGets: fAfter ? fAfter.originDispatches : 0,
      dedup: fAfter ? fAfter.inFlightDedupHits : 0,
      ttftMs: ttft != null ? Math.round(ttft) : null,
      totalMs: Math.round(total),
      plannedStrips,
      completedStrips,
      vramTextures: this._textures.size,
    });
  }

  _initShaders(gl) {
    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        throw new Error(gl.getShaderInfoLog(sh) || 'shader compile failed');
      }
      return sh;
    };
    const link = (vs, fs) => {
      const p = gl.createProgram();
      gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
      gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(p);
      return p;
    };

    this._progTex = link(
      `attribute vec2 a_pos;
       attribute vec2 a_uv;
       uniform float u_world;
       uniform bool u_composite;
       uniform mat4 u_matrix;
       varying highp vec2 v_uv;
       void main() {
         v_uv = a_uv;
         gl_Position = u_composite ? vec4(a_pos, 0.0, 1.0) :
           u_matrix * vec4(a_pos.x + u_world, a_pos.y, 0.0, 1.0);
       }`,
      `precision mediump float;
       uniform sampler2D u_tex;
       uniform float u_opacity;
       uniform bool u_composite;
       uniform highp float u_loadedV;
       varying highp vec2 v_uv;
       void main() {
         if (v_uv.y > u_loadedV) discard;
         vec4 c = texture2D(u_tex, v_uv);
         gl_FragColor = u_composite ? c : vec4(c.rgb * c.a, c.a) * u_opacity;
       }`,
    );

    this._progLine = link(
      `attribute vec2 a_pos;
       uniform mat4 u_matrix;
       void main() {
         gl_Position = u_matrix * vec4(a_pos, 0.0, 1.0);
       }`,
      `precision mediump float;
       uniform vec4 u_color;
       void main() { gl_FragColor = u_color; }`,
    );

    this._vbo = gl.createBuffer();
  }

  _recordFirstDraw() {
    if (this._firstDrawStart == null) return;
    this.onFirstDraw?.(performance.now() - this._firstDrawStart);
    this._firstDrawStart = null;
  }

  render(gl, matrix) {
    const viewport = this._streaming ?? this._backdrop;
    if ((!this._textures.size && !viewport?.entries.size) || !this._progTex) return;
    const curZ = Math.max(0, Math.min(18, Math.floor(this._map.getZoom())));

    // Draw older zoom levels underneath, current zoom on top
    const entries = Array.from(this._textures.values()).sort((a, b) => {
      const aCur = a.z === curZ ? 1 : 0;
      const bCur = b.z === curZ ? 1 : 0;
      return aCur - bCur || a.z - b.z;
    });

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    // Pass 1: Textured strip quads
    gl.useProgram(this._progTex);
    gl.uniformMatrix4fv(gl.getUniformLocation(this._progTex, 'u_matrix'), false, matrix);
    gl.uniform1f(gl.getUniformLocation(this._progTex, 'u_opacity'), this.opacity);
    gl.uniform1i(gl.getUniformLocation(this._progTex, 'u_tex'), 0);
    const locPos = gl.getAttribLocation(this._progTex, 'a_pos');
    const locUv = gl.getAttribLocation(this._progTex, 'a_uv');
    gl.enableVertexAttribArray(locPos);
    gl.enableVertexAttribArray(locUv);
    gl.activeTexture(gl.TEXTURE0);
    if (viewport?.entries.size) {
      try {
        if (viewport.draw(gl, this._progTex, locPos, locUv)) this._recordFirstDraw();
      } catch (error) {
        if (!this._streaming) throw error;
        this._fallbackToStrips(this._gen, this._firstDrawStart ?? performance.now());
      }
      if (!entries.length) return;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, this._vbo);
    gl.vertexAttribPointer(locPos, 2, gl.FLOAT, false, 16, 0);
    gl.vertexAttribPointer(locUv, 2, gl.FLOAT, false, 16, 8);
    gl.uniform1f(gl.getUniformLocation(this._progTex, 'u_loadedV'), 1);
    gl.uniform1f(gl.getUniformLocation(this._progTex, 'u_world'), 0);

    for (const e of entries) {
      const n = Math.pow(2, e.z);
      const x0 = e.minX / n;
      const x1 = (e.maxX + 1) / n;
      const y0 = e.y / n;
      const y1 = (e.y + 1) / n;
      const verts = new Float32Array([
        x0, y0, 0, 0,
        x1, y0, 1, 0,
        x0, y1, 0, 1,
        x1, y1, 1, 1,
      ]);
      gl.bindTexture(gl.TEXTURE_2D, e.tex);
      gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STREAM_DRAW);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      e.lastUsed = ++this._tick;
    }

    this._recordFirstDraw();

    // Pass 2: Optional colored strip outlines for current zoom
    if (this.showBorders && this._progLine) {
      gl.useProgram(this._progLine);
      gl.uniformMatrix4fv(gl.getUniformLocation(this._progLine, 'u_matrix'), false, matrix);
      const lPos = gl.getAttribLocation(this._progLine, 'a_pos');
      gl.disableVertexAttribArray(locUv);
      gl.enableVertexAttribArray(lPos);
      gl.vertexAttribPointer(lPos, 2, gl.FLOAT, false, 0, 0);
      const uCol = gl.getUniformLocation(this._progLine, 'u_color');

      for (const e of entries) {
        if (e.z !== curZ) continue;
        const n = Math.pow(2, e.z);
        const x0 = e.minX / n;
        const x1 = (e.maxX + 1) / n;
        const y0 = e.y / n;
        const y1 = (e.y + 1) / n;
        const col = WORKER_COLORS_RGBA[e.workerIdx % WORKER_COLORS_RGBA.length];
        gl.uniform4fv(uCol, col);
        gl.bufferData(
          gl.ARRAY_BUFFER,
          new Float32Array([x0, y0, x1, y0, x1, y1, x0, y1]),
          gl.STREAM_DRAW,
        );
        gl.drawArrays(gl.LINE_LOOP, 0, 4);
      }
    }
  }
}
