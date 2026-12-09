// Each tile has one input per physical TIFF plane or mask, in session order.
// All spans in a strip advance independently into the same per-tile sessions.
export function planRowStrips(tiles, { maxGapBytes = 32 * 1024, maxTiles = 4 } = {}) {
  const strips = [];
  let previous;
  let strip;
  for (const tile of [...tiles].sort((a, b) => a.ty - b.ty || a.tx - b.tx)) {
    const full = tile.needRows >= 0.72 * tile.drawH;
    const merge = full && previous && previous.needRows >= 0.72 * previous.drawH &&
      previous.ty === tile.ty && previous.tx + 1 === tile.tx &&
      strip.tiles.length < maxTiles && previous.inputs.length === tile.inputs.length &&
      tile.inputs.every((input, i) => {
        const last = previous.inputs[i];
        const gap = BigInt(input.offset) - BigInt(last.offset) - BigInt(last.byte_count);
        return input.url === last.url && gap >= 0n && gap <= BigInt(maxGapBytes);
      });
    if (!merge) {
      strip = { tiles: [] };
      strips.push(strip);
    }
    strip.tiles.push(tile);
    previous = tile;
  }
  return strips;
}

function nativeDecoder(session, index, emit, stopped, signal, Decoder) {
  const stream = new Decoder('deflate');
  const writer = stream.writable.getWriter();
  const outReader = stream.readable.getReader();
  const cancel = () => outReader.cancel().catch(() => {});
  signal.addEventListener('abort', cancel);
  const drain = (async () => {
    try {
      while (true) {
        const { done, value } = await outReader.read();
        if (!done && !signal.aborted && !stopped()) {
          emit(session.push_raw_decompressed(index, value));
        }
        if (signal.aborted || stopped()) {
          outReader.cancel().catch(() => {});
          break;
        }
        if (done) break;
      }
    } catch (error) {
      cancel();
      throw error;
    }
  })();
  // A failed drain can precede completion of the pending writer.write().
  drain.catch(() => {});
  return {
    async write(bytes) {
      try {
        await writer.write(bytes);
      } catch (error) {
        await drain;
        if (!stopped()) throw error;
      }
    },
    async close(complete) {
      try {
        if (complete && !stopped() && !signal.aborted) await writer.close();
        else cancel();
      } catch (error) {
        await drain;
        if (!stopped()) throw error;
      } finally {
        try {
          await drain;
        } finally {
          signal.removeEventListener('abort', cancel);
          writer.releaseLock();
          outReader.releaseLock();
        }
      }
    },
  };
}

async function readSpan(states, index, outerSignal, fetchRange, Decoder) {
  // A sibling plane can supply the final zipped row while this body is stalled.
  const tail = states.at(-1);
  const ac = new AbortController();
  const abort = () => ac.abort();
  outerSignal.addEventListener('abort', abort);
  tail.onStop.add(abort);
  try {
    await demux(states, index, ac.signal, fetchRange, Decoder);
  } catch (error) {
    if (!tail.stopped() || outerSignal.aborted) throw error;
  } finally {
    abort();
    outerSignal.removeEventListener('abort', abort);
    tail.onStop.delete(abort);
  }
}

async function demux(states, index, signal, fetchRange, Decoder) {
  const first = states[0].tile.inputs[index];
  const last = states.at(-1).tile.inputs[index];
  let cursor = BigInt(first.offset);
  const end = BigInt(last.offset) + BigInt(last.byte_count);
  const response = await fetchRange(first.url, {
    headers: { Range: `bytes=${cursor}-${end - 1n}` }, cache: 'no-store', signal,
  });
  const range = response.headers.get('content-range');
  if (response.status !== 206 || (range && !range.startsWith(`bytes ${cursor}-${end - 1n}/`))) {
    throw new Error('Origin did not honor the streaming byte range');
  }
  const reader = response.body.getReader();
  const cancel = () => reader.cancel().catch(() => {});
  signal.addEventListener('abort', cancel);
  let decoder;
  let t = 0;
  try {
    while (cursor < end) {
      signal.throwIfAborted();
      const { done, value } = await reader.read();
      signal.throwIfAborted();
      if (done) throw new Error('Truncated streaming range');
      const next = cursor + BigInt(value.length);
      while (t < states.length) {
        const state = states[t];
        const input = state.tile.inputs[index];
        const start = BigInt(input.offset);
        const limit = start + BigInt(input.byte_count);
        if (next <= start) break;
        if (!state.stopped()) {
          const bytes = value.subarray(Number(start > cursor ? start - cursor : 0n),
            Number(limit < next ? limit - cursor : next - cursor));
          if (input.compression === 8 && Decoder) {
            decoder ??= nativeDecoder(state.session, index, state.emit, state.stopped, signal, Decoder);
            await decoder.write(bytes);
          } else {
            state.emit(state.session.push_compressed(index, bytes));
          }
        }
        if (state.stopped() && t === states.length - 1) return;
        if (limit > next) break;
        const finished = decoder;
        decoder = null;
        await finished?.close(true);
        t++;
      }
      cursor = next;
    }
  } finally {
    cancel();
    signal.removeEventListener('abort', cancel);
    reader.releaseLock();
    await decoder?.close(false);
  }
}

// Caller reserves one pool connection per input before dispatching a strip.
export async function streamStrip({ tiles, url, ifd, optsJson, id }, mod, signal, onBatch,
  fetchRange = fetch, Decoder = globalThis.DecompressionStream) {
  const ac = new AbortController();
  const states = [];
  const abort = () => {
    if (ac.signal.aborted) return;
    ac.abort();
    for (const state of states) mod.cancel_render(state.renderId);
  };
  signal.addEventListener('abort', abort);
  const reads = [];
  try {
    signal.throwIfAborted();
    for (const [i, tile] of tiles.entries()) {
      const renderId = id + i;
      let loaded = 0;
      const state = { tile, renderId, onStop: new Set(), stopped: () => tile.needRows < tile.drawH && loaded >= tile.needRows,
        emit(batch) {
          if (!batch.row_count || ac.signal.aborted) return;
          loaded = batch.start_row + batch.row_count;
          onBatch({ type: 'row-batch', renderId, startRow: batch.start_row,
            rowCount: batch.row_count, width: batch.width, rgba: batch.rgba, tileIndex: i });
          if (state.stopped()) for (const stop of state.onStop) stop();
        },
      };
      states.push(state);
      state.session = await mod.create_streaming_tile_session(url, ifd, tile.tx, tile.ty, optsJson, renderId);
      signal.throwIfAborted();
    }
    for (let i = 0; i < tiles[0].inputs.length; i++) {
      reads.push(readSpan(states, i, ac.signal, fetchRange, Decoder));
    }
    await Promise.all(reads);
    signal.throwIfAborted();
    for (const state of states) {
      if (!state.stopped()) state.emit(state.session.finish());
    }
  } finally {
    signal.removeEventListener('abort', abort);
    abort();
    await Promise.allSettled(reads);
    for (const state of states) state.session?.free();
  }
}
