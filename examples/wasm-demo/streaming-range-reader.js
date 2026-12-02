/**
 * Streaming `Response.body` (`ReadableStream`) demuxer for coalesced HTTP `206` byte ranges (`#1402`).
 *
 * Instead of waiting for `Response.arrayBuffer()` to buffer an entire 1–2 MiB merged range
 * before decoding begins, `streamMergedRange` consumes chunks from `response.body.getReader()`,
 * copies only bytes belonging to active caller sub-ranges (never buffering unrequested gap bytes),
 * and immediately invokes `onBlockComplete(req, bytes)` as soon as each sub-range finishes
 * arriving — releasing its accumulator buffer immediately.
 *
 * Semantics:
 * - Preserves exact caller-level `(offset, len)` keys compatible with `#1392`.
 * - Handles overlapping, adjacent, unsorted, and gapped sub-ranges.
 * - On truncated responses, already-completed blocks remain valid and delivered; blocks that
 *   depend on missing bytes receive a structured `TruncatedRangeError`.
 * - On cancellation (`AbortSignal` per-block or span-level), canceling a single block drops its
 *   buffer without interrupting other blocks; canceling all remaining blocks calls `reader.cancel()`.
 */

export class TruncatedRangeError extends Error {
  constructor(offset, expectedLen, receivedLen) {
    super(
      `truncated range at offset ${offset}: expected ${expectedLen} bytes, received ${receivedLen}`,
    );
    this.name = 'TruncatedRangeError';
    this.offset = offset;
    this.expectedLen = expectedLen;
    this.receivedLen = receivedLen;
  }
}

function makeAbortError() {
  const err = new Error('The operation was aborted.');
  err.name = 'AbortError';
  return err;
}

/**
 * Consume a `206` merged range `Response` via `ReadableStream`, delivering each completed
 * sub-range `{ id, offset, len, signal? }` as soon as its last byte arrives.
 *
 * @param {Response} response
 * @param {number} spanStart Absolute byte offset of byte 0 of `response.body`
 * @param {Array<{ id: string | number, offset: number, len: number, signal?: AbortSignal }>} subRanges
 * @param {{
 *   onBlockComplete?: (req: any, bytes: Uint8Array, arrivalMs: number) => void,
 *   onBlockError?: (req: any, err: Error) => void,
 *   signal?: AbortSignal,
 * }} [opts]
 * @returns {Promise<{
 *   bytesRead: number,
 *   chunksRead: number,
 *   peakBufferedBytes: number,
 *   completedCount: number,
 *   failedCount: number,
 *   cancelledStream: boolean,
 * }>}
 */
export async function streamMergedRange(response, spanStart, subRanges, opts = {}) {
  const { onBlockComplete, onBlockError, signal: spanSignal } = opts;

  if (!subRanges || subRanges.length === 0) {
    return {
      bytesRead: 0,
      chunksRead: 0,
      peakBufferedBytes: 0,
      completedCount: 0,
      failedCount: 0,
      cancelledStream: false,
    };
  }

  // Fallback when Response.body is unavailable (older environments or synthetic responses)
  if (!response.body || typeof response.body.getReader !== 'function') {
    const full = new Uint8Array(await response.arrayBuffer());
    const now = performance.now();
    let completedCount = 0;
    let failedCount = 0;
    for (const req of subRanges) {
      if (spanSignal?.aborted || req.signal?.aborted) {
        failedCount += 1;
        onBlockError?.(req, makeAbortError());
        continue;
      }
      const relStart = req.offset - spanStart;
      const relEnd = relStart + req.len;
      if (relStart >= 0 && relEnd <= full.byteLength) {
        completedCount += 1;
        onBlockComplete?.(req, full.slice(relStart, relEnd), now);
      } else {
        failedCount += 1;
        const got = Math.max(0, Math.min(full.byteLength, relEnd) - Math.max(0, relStart));
        onBlockError?.(req, new TruncatedRangeError(req.offset, req.len, got));
      }
    }
    return {
      bytesRead: full.byteLength,
      chunksRead: 1,
      peakBufferedBytes: full.byteLength,
      completedCount,
      failedCount,
      cancelledStream: false,
    };
  }

  const reader = response.body.getReader();

  // Build per-sub-range accumulators sorted by start offset
  const slots = subRanges
    .map((req) => ({
      req,
      start: req.offset,
      end: req.offset + req.len,
      buf: null, // lazily allocated when first overlapping byte arrives!
      written: 0,
      done: false,
      cancelled: false,
      cleanupAbort: null,
    }))
    .sort((a, b) => a.start - b.start);

  let activeSlots = slots.length;
  let currentBufferedBytes = 0;
  let peakBufferedBytes = 0;
  let bytesRead = 0;
  let chunksRead = 0;
  let completedCount = 0;
  let failedCount = 0;
  let cancelledStream = false;

  function releaseSlotBuffer(slot) {
    if (slot.buf) {
      currentBufferedBytes -= slot.buf.byteLength;
      slot.buf = null;
    }
  }

  function failSlot(slot, err) {
    if (slot.done) return;
    slot.done = true;
    slot.cancelled = err.name === 'AbortError';
    slot.cleanupAbort?.();
    releaseSlotBuffer(slot);
    activeSlots -= 1;
    failedCount += 1;
    onBlockError?.(slot.req, err);
  }

  function completeSlot(slot) {
    if (slot.done) return;
    slot.done = true;
    slot.cleanupAbort?.();
    const out = slot.buf ?? new Uint8Array(0);
    if (slot.buf) {
      currentBufferedBytes -= slot.buf.byteLength;
      slot.buf = null;
    }
    activeSlots -= 1;
    completedCount += 1;
    onBlockComplete?.(slot.req, out, performance.now());
  }

  async function maybeCancelStream() {
    if (activeSlots <= 0 && !cancelledStream) {
      cancelledStream = true;
      try {
        await reader.cancel();
      } catch {
        // Ignore cancel errors on already-closed readers
      }
    }
  }

  // Wire per-block AbortSignals
  for (const slot of slots) {
    if (slot.req.len === 0) {
      completeSlot(slot);
      continue;
    }
    const sig = slot.req.signal;
    if (sig) {
      if (sig.aborted) {
        failSlot(slot, makeAbortError());
      } else {
        const onAbort = () => {
          failSlot(slot, makeAbortError());
          void maybeCancelStream();
        };
        sig.addEventListener('abort', onAbort, { once: true });
        slot.cleanupAbort = () => sig.removeEventListener('abort', onAbort);
      }
    }
  }

  // Wire span-level AbortSignal
  const onSpanAbort = () => {
    for (const slot of slots) {
      if (!slot.done) failSlot(slot, makeAbortError());
    }
    void maybeCancelStream();
  };
  if (spanSignal) {
    if (spanSignal.aborted) {
      onSpanAbort();
    } else {
      spanSignal.addEventListener('abort', onSpanAbort, { once: true });
    }
  }

  let streamPos = spanStart;

  try {
    while (activeSlots > 0) {
      const { value, done } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;

      chunksRead += 1;
      const chunkStart = streamPos;
      const chunkEnd = streamPos + value.byteLength;
      streamPos = chunkEnd;
      bytesRead += value.byteLength;

      // Track transient chunk + active slot accumulator bytes for honest peak memory accounting
      const withChunk = currentBufferedBytes + value.byteLength;
      if (withChunk > peakBufferedBytes) peakBufferedBytes = withChunk;

      for (const slot of slots) {
        if (slot.done) continue;
        if (slot.start >= chunkEnd) break; // sorted by start -> no later slot can overlap
        if (slot.end <= chunkStart) continue;

        const copyStart = Math.max(slot.start, chunkStart);
        const copyEnd = Math.min(slot.end, chunkEnd);
        const copyLen = copyEnd - copyStart;
        if (copyLen <= 0) continue;

        if (!slot.buf) {
          slot.buf = new Uint8Array(slot.req.len);
          currentBufferedBytes += slot.buf.byteLength;
          const totalWithChunk = currentBufferedBytes + value.byteLength;
          if (totalWithChunk > peakBufferedBytes) peakBufferedBytes = totalWithChunk;
        }

        const srcOffset = copyStart - chunkStart;
        const dstOffset = copyStart - slot.start;
        slot.buf.set(value.subarray(srcOffset, srcOffset + copyLen), dstOffset);
        slot.written += copyLen;

        if (slot.written >= slot.req.len) {
          completeSlot(slot);
        }
      }

      if (activeSlots <= 0) {
        await maybeCancelStream();
        break;
      }
    }
  } catch (err) {
    // Stream read error / abort: fail any remaining incomplete slots cleanly
    const finalErr =
      spanSignal?.aborted || cancelledStream
        ? makeAbortError()
        : err instanceof Error
          ? err
          : new Error(String(err));
    for (const slot of slots) {
      if (!slot.done) failSlot(slot, finalErr);
    }
  } finally {
    spanSignal?.removeEventListener('abort', onSpanAbort);
    for (const slot of slots) {
      slot.cleanupAbort?.();
    }
    reader.releaseLock();
  }

  // Any slot still incomplete after stream EOF was truncated
  for (const slot of slots) {
    if (!slot.done) {
      failSlot(slot, new TruncatedRangeError(slot.req.offset, slot.req.len, slot.written));
    }
  }

  return {
    bytesRead,
    chunksRead,
    peakBufferedBytes,
    completedCount,
    failedCount,
    cancelledStream,
  };
}
