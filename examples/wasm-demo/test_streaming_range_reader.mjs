import test from 'node:test';
import assert from 'node:assert/strict';
import { streamMergedRange, TruncatedRangeError } from './streaming-range-reader.js';

function makeChunkedResponse(fullBytes, chunkSize, { onCancel, truncateAt = null } = {}) {
  const limit = truncateAt === null ? fullBytes.byteLength : Math.min(truncateAt, fullBytes.byteLength);
  let pos = 0;
  const stream = new ReadableStream({
    pull(controller) {
      if (pos >= limit) {
        controller.close();
        return;
      }
      const next = Math.min(pos + chunkSize, limit);
      controller.enqueue(fullBytes.subarray(pos, next));
      pos = next;
    },
    cancel() {
      onCancel?.();
    },
  });
  return new Response(stream, {
    status: 206,
    headers: { 'Content-Range': `bytes 0-${fullBytes.byteLength - 1}/${fullBytes.byteLength}` },
  });
}

test('delivers complete blocks in arrival order with gaps and overlapping ranges', async () => {
  // 1000-byte span at offset 5000
  const span = new Uint8Array(1000);
  for (let i = 0; i < span.length; i++) span[i] = i & 0xff;

  const resp = makeChunkedResponse(span, 100);
  const completed = [];
  const errors = [];

  const subRanges = [
    { id: 'blockC', offset: 5700, len: 200 }, // arrives last (gap 5250..5700 skipped!)
    { id: 'blockA', offset: 5000, len: 200 }, // arrives first
    { id: 'blockB_overlap', offset: 5100, len: 150 }, // overlaps blockA
  ];

  const stats = await streamMergedRange(resp, 5000, subRanges, {
    onBlockComplete: (req, bytes) => completed.push({ id: req.id, bytes }),
    onBlockError: (req, err) => errors.push({ id: req.id, err }),
  });

  assert.equal(errors.length, 0);
  assert.equal(stats.completedCount, 3);
  assert.deepEqual(
    completed.map((c) => c.id),
    ['blockA', 'blockB_overlap', 'blockC'],
  );
  assert.deepEqual(Array.from(completed[0].bytes), Array.from(span.subarray(0, 200)));
  assert.deepEqual(Array.from(completed[1].bytes), Array.from(span.subarray(100, 250)));
  assert.deepEqual(Array.from(completed[2].bytes), Array.from(span.subarray(700, 900)));
  // Peak buffered memory is far smaller than full 1000B span (gap 250..700 never buffered!)
  assert.ok(stats.peakBufferedBytes < 500, `expected peak < 500B, got ${stats.peakBufferedBytes}`);
});

test('truncated response delivers earlier complete blocks and fails incomplete ones cleanly', async () => {
  const span = new Uint8Array(1000);
  for (let i = 0; i < span.length; i++) span[i] = (i * 3) & 0xff;

  // Truncate at 350 bytes: blockA (0..200) completes, blockB (200..400) is truncated, blockC (600..800) missing
  const resp = makeChunkedResponse(span, 100, { truncateAt: 350 });
  const completed = [];
  const errors = [];

  const stats = await streamMergedRange(
    resp,
    1000,
    [
      { id: 'blockA', offset: 1000, len: 200 },
      { id: 'blockB', offset: 1200, len: 200 },
      { id: 'blockC', offset: 1600, len: 200 },
    ],
    {
      onBlockComplete: (req, bytes) => completed.push({ id: req.id, bytes }),
      onBlockError: (req, err) => errors.push({ id: req.id, err }),
    },
  );

  assert.equal(stats.completedCount, 1);
  assert.equal(stats.failedCount, 2);
  assert.equal(completed[0].id, 'blockA');
  assert.deepEqual(Array.from(completed[0].bytes), Array.from(span.subarray(0, 200)));
  assert.ok(errors[0].err instanceof TruncatedRangeError);
  assert.equal(errors[0].err.receivedLen, 150);
  assert.ok(errors[1].err instanceof TruncatedRangeError);
  assert.equal(errors[1].err.receivedLen, 0);
});

test('canceling one block keeps stream alive; canceling all remaining blocks cancels reader', async () => {
  const span = new Uint8Array(1000);
  let readerCancelled = false;
  const resp = makeChunkedResponse(span, 100, {
    onCancel: () => {
      readerCancelled = true;
    },
  });

  const ac1 = new AbortController();
  const ac2 = new AbortController();
  const completed = [];
  const errors = [];

  // Cancel blockB before stream starts; blockA still completes, then stream cancels early!
  ac2.abort();

  const stats = await streamMergedRange(
    resp,
    0,
    [
      { id: 'blockA', offset: 0, len: 200, signal: ac1.signal },
      { id: 'blockB', offset: 700, len: 200, signal: ac2.signal },
    ],
    {
      onBlockComplete: (req, bytes) => completed.push({ id: req.id, len: bytes.byteLength }),
      onBlockError: (req, err) => errors.push({ id: req.id, name: err.name }),
    },
  );

  assert.equal(completed.length, 1);
  assert.equal(completed[0].id, 'blockA');
  assert.equal(errors.length, 1);
  assert.equal(errors[0].name, 'AbortError');
  assert.equal(readerCancelled, true, 'stream must cancel once no active blocks remain');
  assert.equal(stats.cancelledStream, true);
  assert.equal(stats.bytesRead, 200, 'must stop reading after byte 200 instead of reading all 1000B');
});
