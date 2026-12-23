/**
 * Simulated 6-connection HTTP/1.1 transport and tile-grid helpers shared by the `feel-6conn.html`
 * race worker and the benches/wasm 6-connection benches (#1961).
 */

export function sleep(ms) {
  return ms > 0 ? new Promise((r) => setTimeout(r, ms)) : Promise.resolve();
}

export function makeAbortError() {
  const err = new Error('The operation was aborted.');
  err.name = 'AbortError';
  return err;
}

/**
 * Simulated browser HTTP/1.1 6-connection-per-origin fetch transport with:
 * - Hard 6-slot semaphore (7th concurrent GET queues until one of the 6 finishes)
 * - Cold-socket +2×RTT handshake penalty on the first `maxConns` sockets
 * - 16 KiB chunked ReadableStream streaming at `bwMbps` so streaming 206 slicers
 *   wake early tiles before the tail of a merged span finishes transferring
 *
 * `onTick(stats)` runs whenever the connection, queue or byte counters change. Chunks that would
 * take less than `minSleepMs` are sent without a timer.
 */
export function createBrowser6ConnTransport({ files, maxConns = 6, rttMs, bwMbps, coldRttMult = 2, bwMode, minSleepMs, etag, onTick }) {
  let active = 0;
  let warmSockets = 0;
  const waitQueue = [];
  const stats = {
    gets: 0,
    coldHandshakes: 0,
    bytesServed: 0,
    aborted: 0,
    wastedBytes: 0,
    active: 0,
    queued: 0,
    maxConcurrent: 0,
    queuedWaits: 0,
  };

  function emit() {
    stats.active = active;
    stats.queued = waitQueue.length;
    onTick?.(stats);
  }

  function resetStats({ resetSockets = true } = {}) {
    stats.gets = 0;
    stats.coldHandshakes = 0;
    stats.bytesServed = 0;
    stats.aborted = 0;
    stats.wastedBytes = 0;
    stats.maxConcurrent = 0;
    stats.queuedWaits = 0;
    if (resetSockets) warmSockets = 0;
  }

  function acquire(signal) {
    if (signal?.aborted) return Promise.reject(makeAbortError());
    if (active < maxConns) {
      active += 1;
      if (active > stats.maxConcurrent) stats.maxConcurrent = active;
      emit();
      return Promise.resolve();
    }
    stats.queuedWaits += 1;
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
    const request = typeof input === 'string' ? {} : input;
    const signal = init.signal ?? request.signal;
    const headers = new Headers(init.headers ?? request.headers ?? {});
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
        stats.coldHandshakes += 1;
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
            stats.aborted += 1;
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
        etag,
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

      const bytesPerMs = bwMbps > 0 ? (bwMbps * 125) : 0; // 1 Mbps = 125 bytes/ms
      const CHUNK = 16 * 1024;
      let offset = 0;
      let sent = 0;

      const stream = new ReadableStream({
        async pull(controller) {
          if (signal?.aborted) {
            stats.aborted += 1;
            stats.wastedBytes += sent;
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
          const effectiveBytesPerMs =
            bytesPerMs > 0
              ? bwMode === 'shared'
                ? bytesPerMs / Math.max(1, active)
                : bytesPerMs
              : 0;
          if (effectiveBytesPerMs > 0) {
            const chunkMs = chunk.byteLength / effectiveBytesPerMs;
            if (chunkMs >= minSleepMs) await sleep(chunkMs);
          }
          if (signal?.aborted) {
            stats.aborted += 1;
            stats.wastedBytes += sent;
            releaseOnce();
            controller.error(makeAbortError());
            return;
          }
          sent += chunk.byteLength;
          stats.bytesServed += chunk.byteLength;
          emit();
          controller.enqueue(new Uint8Array(chunk));
          if (offset >= slice.byteLength) {
            releaseOnce();
            controller.close();
          }
        },
        cancel() {
          if (offset < slice.byteLength) {
            stats.aborted += 1;
            stats.wastedBytes += sent;
          }
          releaseOnce();
        },
      });

      return new Response(stream, { status, headers: outHdrs });
    } catch (err) {
      releaseOnce();
      throw err;
    }
  }

  return { fetchImpl, stats, resetStats };
}

export function centerTile(bounds, z) {
  const [minLon, minLat, maxLon, maxLat] = bounds;
  const lon = (minLon + maxLon) / 2;
  const lat = (minLat + maxLat) / 2;
  const n = Math.pow(2, z);
  const x = Math.floor(((lon + 180) / 360) * n);
  const r = (lat * Math.PI) / 180;
  const y = Math.floor(((1 - Math.log(Math.tan(r) + 1 / Math.cos(r)) / Math.PI) / 2) * n);
  return [x, y];
}

export function buildTiles(cx, cy, z, gw, gh, order) {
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

export function planBalancedRowStrips(x0, x1, maxW = 4) {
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
