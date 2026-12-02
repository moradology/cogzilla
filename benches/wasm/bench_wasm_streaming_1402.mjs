#!/usr/bin/env node
/**
 * Bandwidth-limited empirical benchmark for `#1402`:
 * Compares `Response.arrayBuffer()` (wait for full merged 206 span) against
 * `streamMergedRange()` (`Response.body` `ReadableStream`, delivering complete blocks
 * as they arrive) using identical merged ranges, GETs, and bytes.
 *
 * Usage:
 *   node benches/wasm/bench_wasm_streaming_1402.mjs \
 *     --cog benches/fixtures/mercator_4k_zstd_p3.tif \
 *     --rtt-ms 25
 */

import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { performance } from 'node:perf_hooks';
import { resolve } from 'node:path';
import { streamMergedRange } from '../../examples/wasm-demo/streaming-range-reader.js';

function percentile(values, p) {
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

/**
 * Create a bandwidth-limited HTTP range origin server that streams responses in `chunkBytes`
 * chunks paced at `mbps` megabits/sec after an initial `rttMs` delay.
 */
async function createThrottledOrigin(data, { rttMs = 25, mbps = 10, chunkBytes = 64 * 1024 } = {}) {
  let gets = 0;
  let bytesSent = 0;
  const bytesPerMs = (mbps * 1_000_000) / 8 / 1000;

  const server = createServer(async (req, res) => {
    gets += 1;
    let closed = false;
    req.on('close', () => {
      if (!res.writableEnded) closed = true;
    });
    if (rttMs > 0) await new Promise((r) => setTimeout(r, rttMs));
    if (closed) return;

    const m = /^bytes=(\d+)-(\d+)$/i.exec(String(req.headers.range || '').trim());
    const start = m ? Number(m[1]) : 0;
    const end = m ? Math.min(Number(m[2]), data.length - 1) : data.length - 1;
    const totalLen = end - start + 1;

    res.writeHead(206, {
      'Content-Range': `bytes ${start}-${end}/${data.length}`,
      'Content-Length': String(totalLen),
      'Accept-Ranges': 'bytes',
      ETag: '"stream-v1"',
    });

    const tStart = performance.now();
    let sent = 0;
    while (sent < totalLen && !closed) {
      const nextLen = Math.min(chunkBytes, totalLen - sent);
      const chunk = data.subarray(start + sent, start + sent + nextLen);
      res.write(chunk);
      sent += nextLen;
      bytesSent += nextLen;
      if (sent < totalLen) {
        const expectedElapsed = sent / bytesPerMs;
        const actualElapsed = performance.now() - tStart;
        const waitMs = expectedElapsed - actualElapsed;
        if (waitMs > 0.5) {
          await new Promise((r) => setTimeout(r, waitMs));
        }
      }
    }
    if (!closed) res.end();
  });

  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  return {
    url: `http://127.0.0.1:${port}/scene.tif`,
    reset: () => {
      gets = 0;
      bytesSent = 0;
    },
    stats: () => ({ gets, bytesSent }),
    close: () => new Promise((r) => server.close(r)),
  };
}

const args = process.argv.slice(2);
const getArg = (flag, fallback) => {
  const i = args.indexOf(flag);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
};
const cogPath = resolve(getArg('--cog', 'benches/fixtures/mercator_4k_zstd_p3.tif'));
const rttMs = Number(getArg('--rtt-ms', '25'));

const cogBytes = readFileSync(cogPath);

// Build an identical 2 MiB merged range containing 8 compressed COG blocks (256 KiB each)
const SPAN_START = 64 * 1024;
const BLOCK_COUNT = 8;
const BLOCK_LEN = 256 * 1024;
const SPAN_LEN = BLOCK_COUNT * BLOCK_LEN; // 2.00 MiB
const SPAN_END = SPAN_START + SPAN_LEN - 1;
const subRanges = Array.from({ length: BLOCK_COUNT }, (_, i) => ({
  id: `block_${i}`,
  offset: SPAN_START + i * BLOCK_LEN,
  len: BLOCK_LEN,
}));

const expectedHashes = subRanges.map((r) =>
  createHash('sha256')
    .update(cogBytes.subarray(r.offset, r.offset + r.len))
    .digest('hex')
    .slice(0, 12),
);

const BANDWIDTHS_MBPS = [5, 10, 25, 50];
const results = [];

for (const mbps of BANDWIDTHS_MBPS) {
  const origin = await createThrottledOrigin(cogBytes, { rttMs, mbps, chunkBytes: 64 * 1024 });

  // 1. Baseline: Response.arrayBuffer() (must wait for all 2.00 MiB before slicing block 0..7)
  origin.reset();
  const tBuf0 = performance.now();
  const respBuf = await fetch(origin.url, { headers: { Range: `bytes=${SPAN_START}-${SPAN_END}` } });
  const fullArr = new Uint8Array(await respBuf.arrayBuffer());
  const bufDeliveries = [];
  const bufHashes = [];
  for (const r of subRanges) {
    const slice = fullArr.subarray(r.offset - SPAN_START, r.offset - SPAN_START + r.len);
    bufDeliveries.push(performance.now() - tBuf0);
    bufHashes.push(createHash('sha256').update(slice).digest('hex').slice(0, 12));
  }
  const bufTotalMs = performance.now() - tBuf0;
  const bufOrigin = origin.stats();

  // 2. Streaming: Response.body ReadableStream via streamMergedRange()
  origin.reset();
  const tStr0 = performance.now();
  const respStr = await fetch(origin.url, { headers: { Range: `bytes=${SPAN_START}-${SPAN_END}` } });
  const strDeliveries = [];
  const strHashes = new Array(BLOCK_COUNT);
  const strStats = await streamMergedRange(respStr, SPAN_START, subRanges, {
    onBlockComplete: (req, bytes, arrivalMs) => {
      strDeliveries.push(arrivalMs - tStr0);
      const idx = Number(req.id.split('_')[1]);
      strHashes[idx] = createHash('sha256').update(bytes).digest('hex').slice(0, 12);
    },
  });
  const strTotalMs = performance.now() - tStr0;
  const strOrigin = origin.stats();

  const parityOk =
    expectedHashes.join(',') === bufHashes.join(',') &&
    expectedHashes.join(',') === strHashes.join(',');

  results.push({
    mbps,
    getsEqual: bufOrigin.gets === strOrigin.gets && bufOrigin.gets === 1,
    bytesEqual: bufOrigin.bytesSent === strOrigin.bytesSent && bufOrigin.bytesSent === SPAN_LEN,
    parityOk,
    arrayBuffer: {
      ttfbMs: Number(bufDeliveries[0].toFixed(1)),
      p50Ms: Number(percentile(bufDeliveries, 50).toFixed(1)),
      p95Ms: Number(percentile(bufDeliveries, 95).toFixed(1)),
      totalMs: Number(bufTotalMs.toFixed(1)),
      peakBufferedKiB: Math.round(SPAN_LEN / 1024),
    },
    streaming: {
      ttfbMs: Number(strDeliveries[0].toFixed(1)),
      p50Ms: Number(percentile(strDeliveries, 50).toFixed(1)),
      p95Ms: Number(percentile(strDeliveries, 95).toFixed(1)),
      totalMs: Number(strTotalMs.toFixed(1)),
      peakBufferedKiB: Math.round(strStats.peakBufferedBytes / 1024),
      ttfbDeltaPct: Number((((strDeliveries[0] - bufDeliveries[0]) / bufDeliveries[0]) * 100).toFixed(1)),
      p50DeltaPct: Number(
        (((percentile(strDeliveries, 50) - percentile(bufDeliveries, 50)) / percentile(bufDeliveries, 50)) * 100).toFixed(1),
      ),
      peakMemDeltaPct: Number(
        (((strStats.peakBufferedBytes - SPAN_LEN) / SPAN_LEN) * 100).toFixed(1),
      ),
    },
  });

  await origin.close();
}

console.log(JSON.stringify({ rttMs, spanKiB: SPAN_LEN / 1024, blocks: BLOCK_COUNT, results }, null, 2));
if (results.some((r) => !r.parityOk || !r.getsEqual || !r.bytesEqual)) {
  process.exit(1);
}
