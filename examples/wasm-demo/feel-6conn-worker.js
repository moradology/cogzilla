/**
 * Dedicated side-by-side race worker for `feel-6conn.html` (#1961).
 * Each pane (Left / Right) gets its own isolated WASM instance, SharedFetchPool,
 * and simulated 6-connection HTTP/1.1 transport so both sides race simultaneously
 * without sharing caches or sockets.
 */
import initWasm, * as wasm from './pkg/cogzilla_wasm.js';
import { SharedFetchPool } from './shared-fetch-pool.js';

let wasmReady = false;
const fixtureCache = new Map();
const realFetch = globalThis.fetch.bind(globalThis);

function sleep(ms) {
  return ms > 0 ? new Promise((r) => setTimeout(r, ms)) : Promise.resolve();
}

function makeAbortError() {
  const err = new Error('The operation was aborted.');
  err.name = 'AbortError';
  return err;
}

function createBrowser6ConnTransport({ files, maxConns = 6, rttMs = 80, bwMbps = 25, coldRttMult = 2, bwMode = 'shared', onTick }) {
  let active = 0;
  let warmSockets = 0;
  const waitQueue = [];
  const stats = {
    gets: 0,
    bytesServed: 0,
    active: 0,
    queued: 0,
    maxConcurrent: 0,
  };

  function emit() {
    stats.active = active;
    stats.queued = waitQueue.length;
    onTick?.(stats);
  }

  function acquire(signal) {
    if (signal?.aborted) return Promise.reject(makeAbortError());
    if (active < maxConns) {
      active += 1;
      if (active > stats.maxConcurrent) stats.maxConcurrent = active;
      emit();
      return Promise.resolve();
    }
    return new Promise((resolve, reject) => {
      const entry = { resolve, reject, aborted: false };
      const onAbort = () => {
        entry.aborted = true;
        const idx = waitQueue.indexOf(entry);
        if (idx >= 0) waitQueue.splice(idx, 1);
        emit();
        reject(makeAbortError());
      };
      if (signal) signal.addEventListener('abort', onAbort, { once: true });
      entry.cleanup = () => signal?.removeEventListener('abort', onAbort);
      waitQueue.push(entry);
      emit();
    });
  }

  function release() {
    while (waitQueue.length > 0) {
      const next = waitQueue.shift();
      next.cleanup?.();
      if (!next.aborted) {
        emit();
        next.resolve();
        return;
      }
    }
    active = Math.max(0, active - 1);
    emit();
  }

  async function fetchImpl(input, init = {}) {
    const urlStr = typeof input === 'string' ? input : input.url;
    const u = new URL(urlStr);
    const signal = init.signal;
    const headers = new Headers(init.headers || {});
    const rangeHdr = headers.get('range');

    await acquire(signal);
    let released = false;
    const releaseOnce = () => {
      if (!released) {
        released = true;
        release();
      }
    };

    try {
      let delayMs = rttMs;
      if (warmSockets < maxConns) {
        warmSockets += 1;
        delayMs += rttMs * coldRttMult;
      }
      if (delayMs > 0) {
        await new Promise((resolve, reject) => {
          const t = setTimeout(() => {
            signal?.removeEventListener('abort', onAbort);
            resolve();
          }, delayMs);
          const onAbort = () => {
            clearTimeout(t);
            reject(makeAbortError());
          };
          signal?.addEventListener('abort', onAbort, { once: true });
        });
      }

      stats.gets += 1;
      emit();
      const data = files.get(u.pathname);
      if (!data) {
        releaseOnce();
        return new Response(null, { status: 404 });
      }

      const total = data.byteLength;
      let start = 0;
      let end = total - 1;
      let status = 200;
      const outHdrs = new Headers({
        'accept-ranges': 'bytes',
        etag: '"feel-v1"',
      });

      if (rangeHdr && rangeHdr.startsWith('bytes=')) {
        const spec = rangeHdr.slice(6).trim();
        const [sStr, eStr] = spec.split('-');
        if (sStr === '') {
          const suffix = Math.min(total, Number(eStr));
          start = total - suffix;
          end = total - 1;
        } else {
          start = Number(sStr);
          end = eStr === '' ? total - 1 : Math.min(total - 1, Number(eStr));
        }
        status = 206;
        outHdrs.set('content-range', `bytes ${start}-${end}/${total}`);
      }

      const slice = data.subarray(start, end + 1);
      outHdrs.set('content-length', String(slice.byteLength));

      const bytesPerMs = bwMbps > 0 ? bwMbps * 125 : 0;
      const CHUNK = 16 * 1024;
      let offset = 0;

      const stream = new ReadableStream({
        async pull(controller) {
          if (signal?.aborted) {
            releaseOnce();
            controller.error(makeAbortError());
            return;
          }
          if (offset >= slice.byteLength) {
            releaseOnce();
            controller.close();
            return;
          }
          const endPos = Math.min(slice.byteLength, offset + CHUNK);
          const chunk = slice.subarray(offset, endPos);
          offset = endPos;
          const eff = bytesPerMs > 0 ? (bwMode === 'shared' ? bytesPerMs / Math.max(1, active) : bytesPerMs) : 0;
          if (eff > 0) {
            const chunkMs = chunk.byteLength / eff;
            if (chunkMs >= 0.5) await sleep(chunkMs);
          }
          if (signal?.aborted) {
            releaseOnce();
            controller.error(makeAbortError());
            return;
          }
          stats.bytesServed += chunk.byteLength;
          emit();
          controller.enqueue(new Uint8Array(chunk));
          if (offset >= slice.byteLength) {
            releaseOnce();
            controller.close();
          }
        },
        cancel() {
          releaseOnce();
        },
      });

      return new Response(stream, { status, headers: outHdrs });
    } catch (err) {
      releaseOnce();
      throw err;
    }
  }

  return { fetchImpl, stats };
}

function createLiveInstrumentedFetch({ cacheBust, onTick }) {
  let active = 0;
  const stats = {
    gets: 0,
    bytesServed: 0,
    active: 0,
    queued: 0,
    maxConcurrent: 0,
  };

  function emit() {
    stats.active = Math.min(6, active);
    stats.queued = Math.max(0, active - 6);
    onTick?.(stats);
  }

  async function fetchImpl(input, init = {}) {
    const rawUrl = typeof input === 'string' ? input : input.url;
    const u = new URL(rawUrl);
    if (cacheBust) u.searchParams.set('_cb', cacheBust);

    active += 1;
    stats.gets += 1;
    if (active > stats.maxConcurrent) stats.maxConcurrent = active;
    emit();

    let released = false;
    const releaseOnce = () => {
      if (!released) {
        released = true;
        active = Math.max(0, active - 1);
        emit();
      }
    };

    try {
      const resp = await realFetch(u.toString(), { ...init, cache: 'no-store' });
      if (!resp.body || typeof resp.body.getReader !== 'function') {
        const cl = Number(resp.headers.get('content-length') || 0);
        if (Number.isFinite(cl)) stats.bytesServed += cl;
        releaseOnce();
        return resp;
      }

      const reader = resp.body.getReader();
      const stream = new ReadableStream({
        async pull(controller) {
          try {
            const { done, value } = await reader.read();
            if (done) {
              releaseOnce();
              controller.close();
              return;
            }
            if (value && value.byteLength > 0) {
              stats.bytesServed += value.byteLength;
              emit();
              controller.enqueue(value);
            }
          } catch (err) {
            releaseOnce();
            controller.error(err);
          }
        },
        cancel(reason) {
          releaseOnce();
          return reader.cancel(reason).catch(() => {});
        },
      });

      return new Response(stream, {
        status: resp.status,
        statusText: resp.statusText,
        headers: resp.headers,
      });
    } catch (err) {
      releaseOnce();
      throw err;
    }
  }

  return { fetchImpl, stats };
}

function centerTile(bounds, z) {
  const [minLon, minLat, maxLon, maxLat] = bounds;
  const lon = (minLon + maxLon) / 2;
  const lat = (minLat + maxLat) / 2;
  const n = Math.pow(2, z);
  const x = Math.floor(((lon + 180) / 360) * n);
  const r = (lat * Math.PI) / 180;
  const y = Math.floor(((1 - Math.log(Math.tan(r) + 1 / Math.cos(r)) / Math.PI) / 2) * n);
  return [x, y];
}

function buildTiles(cx, cy, z, gw, gh, order) {
  const x0 = cx - Math.floor(gw / 2);
  const y0 = cy - Math.floor(gh / 2);
  const x1 = x0 + gw - 1;
  const y1 = y0 + gh - 1;
  const tiles = [];
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      tiles.push({ z, x, y, col: x - x0, row: y - y0 });
    }
  }
  if (order === 'spiral') {
    const mx = (x0 + x1) / 2;
    const my = (y0 + y1) / 2;
    tiles.sort((a, b) => Math.hypot(a.x - mx, a.y - my) - Math.hypot(b.x - mx, b.y - my));
  }
  return { x0, x1, y0, y1, tiles };
}

function planBalancedRowStrips(x0, x1, maxW = 4) {
  const width = x1 - x0 + 1;
  const chunks = Math.ceil(width / maxW);
  const out = [];
  let x = x0;
  for (let c = 0; c < chunks; c++) {
    const rem = x1 - x + 1;
    const w = Math.ceil(rem / (chunks - c));
    out.push([x, x + w - 1]);
    x += w;
  }
  return out;
}

async function ensureFixture(pathKey, httpUrl) {
  if (fixtureCache.has(pathKey)) return fixtureCache.get(pathKey);
  const resp = await realFetch(httpUrl);
  if (!resp.ok) throw new Error(`Failed to load fixture ${httpUrl}: ${resp.status}`);
  const buf = new Uint8Array(await resp.arrayBuffer());
  fixtureCache.set(pathKey, buf);
  return buf;
}

const STRATEGIES = {
  S0_base_off: {
    wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
    poolAdaptive: null,
    strips: false,
  },
  S1_wasm_1ms: {
    wasmCoalesce: [true, 1, 32768, 2 * 1024 * 1024],
    poolAdaptive: null,
    strips: false,
  },
  S2_buf_4M: {
    wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
    poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, streaming: false },
    strips: false,
  },
  S2_stream_4M: {
    wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
    poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, targetParallelSpans: 4, minParallelSpanBytes: 256 * 1024, streaming: true, bodyStallMs: 0 },
    strips: false,
  },
  S9_relative_hedge: {
    wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
    poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, targetParallelSpans: 4, minParallelSpanBytes: 256 * 1024, streaming: true, bodyStallMs: 1200, bodyMinBytesPerSec: 150 * 1024, bodyRelativeRatio: 0.35 },
    strips: false,
  },
  S5_strips_stream_4M: {
    wasmCoalesce: [false, 0, 32768, 4 * 1024 * 1024],
    poolAdaptive: { initialMs: 2, extendMs: 2, maxDeadlineMs: 8, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, streaming: true },
    strips: true,
  },
};

self.onmessage = async (ev) => {
  const msg = ev.data;
  if (msg.type !== 'run') return;

  try {
    if (!wasmReady) {
      await initWasm();
      wasmReady = true;
    }

    const { runId, side, dataset, gridW, gridH, order, strategyId, net, originBase } = msg;
    const strat = STRATEGIES[strategyId];
    if (!strat) throw new Error(`Unknown strategy: ${strategyId}`);

    const isLive = dataset.startsWith('live_');
    const files = new Map();
    const ORIGIN = 'https://s3.us-west-2.amazonaws.com';
    let url;
    let opts;
    let z;
    let cx;
    let cy;

    if (dataset === 'live_rainier_dem') {
      url = 'https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/n47w122/USGS_13_n47w122.tif';
      opts = { algorithm: 'hillshade', reproject: 'cubic' };
      z = 11;
      [cx, cy] = centerTile([-121.50, 46.55, -121.50, 46.55], z);
    } else if (dataset === 'live_s2_rgb') {
      url = 'https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/10/T/ET/2024/9/S2B_10TET_20240921_0_L2A/TCI.tif';
      opts = { reproject: 'bilinear' };
      z = 12;
      [cx, cy] = centerTile([-122.35, 47.62, -122.35, 47.62], z);
    } else if (dataset === 'live_s2_ndvi') {
      url = 'https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/10/T/ET/2024/9/S2B_10TET_20240921_0_L2A/B08.tif';
      opts = {
        extra_urls: ['https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/10/T/ET/2024/9/S2B_10TET_20240921_0_L2A/B04.tif'],
        expression: '(b1 - b2) / (b1 + b2)',
        rescale: [-0.2, 0.8],
        colormap_name: 'rdylgn',
        reproject: 'bilinear',
      };
      z = 12;
      [cx, cy] = centerTile([-122.35, 47.62, -122.35, 47.62], z);
    } else if (dataset === 'dem_hillshade') {
      files.set('/dem.tif', await ensureFixture('/dem.tif', `${originBase}/benches/fixtures/mercator_4k_zstd_p3.tif`));
      url = `${ORIGIN}/dem.tif`;
      opts = { algorithm: 'hillshade', reproject: 'cubic' };
    } else if (dataset === 'utm_rgb') {
      files.set('/rgb.tif', await ensureFixture('/rgb.tif', `${originBase}/benches/fixtures/satellite_utm10n_rgb_zstd_p3.tif`));
      url = `${ORIGIN}/rgb.tif`;
      opts = { reproject: 'bilinear' };
    } else if (dataset === 'ndvi_2file') {
      files.set('/b4.tif', await ensureFixture('/b4.tif', `${originBase}/benches/fixtures/landsat_c2_B4.tif`));
      files.set('/b3.tif', await ensureFixture('/b3.tif', `${originBase}/benches/fixtures/landsat_c2_B3.tif`));
      url = `${ORIGIN}/b4.tif`;
      opts = {
        extra_urls: [`${ORIGIN}/b3.tif`],
        expression: '(b1 - b2) / (b1 + b2)',
        rescale: [-0.2, 0.8],
        colormap_name: 'rdylgn',
        reproject: 'bilinear',
      };
    }

    if (!isLive) {
      // Probe metadata at 0ms for local fixtures
      const probeTx = createBrowser6ConnTransport({ files, maxConns: 6, rttMs: 0, bwMbps: 0, coldRttMult: 0 });
      globalThis.fetch = probeTx.fetchImpl;
      const meta = await wasm.open_cog(url);
      z = Math.max(1, (meta.maxzoom ?? meta.max_zoom ?? 12) - 1);
      [cx, cy] = centerTile(meta.bounds, z);
    }

    const { x0, x1, y0, y1, tiles } = buildTiles(cx, cy, z, gridW, gridH, order);

    // Clear caches and install transport (real S3 or simulated 6-conn)
    wasm.clear_caches();
    let lastEmit = 0;
    const onTick = (s) => {
      const now = performance.now();
      if (now - lastEmit >= 35 || s.active === 0) {
        lastEmit = now;
        self.postMessage({
          type: 'stats',
          runId,
          active: s.active,
          queued: s.queued,
          gets: s.gets,
          bytesServed: s.bytesServed,
        });
      }
    };

    const tx = isLive
      ? createLiveInstrumentedFetch({ cacheBust: `${Date.now()}-${runId}-${side}`, onTick })
      : createBrowser6ConnTransport({
          files,
          maxConns: 6,
          rttMs: net.rttMs,
          bwMbps: net.bwMbps,
          coldRttMult: 2,
          bwMode: net.bwMode,
          onTick,
        });

    const pool = new SharedFetchPool({
      baseFetch: tx.fetchImpl,
      maxCacheBytes: 64 * 1024 * 1024,
      preflightGate: isLive,
    });
    pool.setAdaptiveCoalesce(strat.poolAdaptive);
    globalThis.fetch = (input, init) => pool.fetch(input, init);

    wasm.set_range_coalescer_config(...strat.wasmCoalesce);
    wasm.set_range_coalescer_streaming(true);

    const handle = wasm.compile_render_options(JSON.stringify(opts));
    const t0 = performance.now();
    const tileTimes = [];

    self.postMessage({ type: 'started', runId, totalTiles: tiles.length });

    if (strat.strips) {
      const xRanges = planBalancedRowStrips(x0, x1, 4);
      const jobs = [];
      let reqId = 1;
      for (let y = y0; y <= y1; y++) {
        for (const [minX, maxX] of xRanges) {
          const id = reqId++;
          const count = maxX - minX + 1;
          const col0 = minX - x0;
          const row = y - y0;
          jobs.push(
            wasm
              .render_tile_strip_rgba_with_handle_cancelable(id, url, z, minX, maxX, y, handle)
              .then((rgba) => {
                const dt = performance.now() - t0;
                for (let k = 0; k < count; k++) tileTimes.push(dt);
                const copy = new Uint8Array(rgba);
                self.postMessage(
                  { type: 'strip', runId, col0, row, count, width: count * 256, height: 256, rgba: copy.buffer, elapsedMs: dt },
                  [copy.buffer],
                );
              })
              .catch(() => {}),
          );
        }
      }
      await Promise.all(jobs);
    } else {
      let reqId = 1;
      await Promise.all(
        tiles.map(async (t, i) => {
          if (i > 0) await sleep(i * 0.35);
          const id = reqId++;
          try {
            const rgba = await wasm.render_tile_rgba_with_handle_cancelable(id, url, t.z, t.x, t.y, handle);
            const dt = performance.now() - t0;
            tileTimes.push(dt);
            const copy = new Uint8Array(rgba);
            self.postMessage(
              { type: 'tile', runId, col: t.col, row: t.row, rgba: copy.buffer, elapsedMs: dt },
              [copy.buffer],
            );
          } catch {
            // ignore edge out-of-bounds
          }
        }),
      );
    }

    const totalMs = performance.now() - t0;
    wasm.drop_render_options(handle);
    tileTimes.sort((a, b) => a - b);
    const ttftMs = tileTimes.length > 0 ? tileTimes[0] : totalMs;
    const p50Ms = tileTimes.length > 0 ? tileTimes[Math.floor((tileTimes.length - 1) * 0.5)] : totalMs;

    self.postMessage({
      type: 'done',
      runId,
      gets: tx.stats.gets,
      waves: Math.ceil(tx.stats.gets / 6),
      bytesServed: tx.stats.bytesServed,
      ttftMs,
      p50Ms,
      totalMs,
      rendered: tileTimes.length,
    });
  } catch (err) {
    self.postMessage({ type: 'error', runId: msg.runId, message: String(err?.message || err) });
  }
};
