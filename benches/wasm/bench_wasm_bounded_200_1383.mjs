#!/usr/bin/env node
/**
 * Empirical BEFORE vs AFTER benchmark for `#1383`:
 * Reproduces `FetchByteStore` offset-zero (`open_cog`) and suffix (`get_suffix` / Zarr v3 shard)
 * `200 OK` responses when an origin ignores `Range`, both WITH and WITHOUT `Content-Length`,
 * plus small-object compatibility and ordinary `206` regression check.
 *
 * Usage:
 *   node benches/wasm/bench_wasm_bounded_200_1383.mjs \
 *     --before /tmp/cogzilla-wasm-io-pkg \
 *     --after /tmp/cogzilla-wasm-bounded200-pkg \
 *     --large-cog benches/fixtures/mercator_4k_zstd_p3.tif \
 *     --small-cog benches/fixtures/parity_corpus/codec_deflate_p2_u16.tif
 */

import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { performance } from 'node:perf_hooks';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

async function createTestOrigin(files, { ignoreRange = true, sendContentLength = true, chunkBytes = 128 * 1024 } = {}) {
  let bytesServed = 0;
  let gets = 0;
  let abortedStreams = 0;

  const server = createServer(async (req, res) => {
    gets += 1;
    const reqPath = new URL(req.url, 'http://127.0.0.1').pathname;
    const buf = files.get(reqPath);
    if (!buf) {
      res.writeHead(404);
      res.end();
      return;
    }

    const baseHeaders = {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Expose-Headers': 'Content-Range, Content-Length, Accept-Ranges, ETag',
      ETag: '"test-v1"',
    };

    if (!ignoreRange && req.headers.range) {
      const m = /^bytes=(\d+)-(\d*)$/i.exec(String(req.headers.range).trim());
      if (m) {
        const start = Number(m[1]);
        const end = m[2] ? Math.min(Number(m[2]), buf.length - 1) : buf.length - 1;
        const slice = buf.subarray(start, end + 1);
        bytesServed += slice.length;
        res.writeHead(206, {
          ...baseHeaders,
          'Accept-Ranges': 'bytes',
          'Content-Range': `bytes ${start}-${end}/${buf.length}`,
          'Content-Length': String(slice.length),
        });
        res.end(slice);
        return;
      }
    }

    // Ignore Range -> send 200 OK (with or without Content-Length, streamed in chunks so client cancel is observable)
    let closed = false;
    req.on('close', () => {
      if (!res.writableEnded) {
        closed = true;
        abortedStreams += 1;
      }
    });

    const headers = { ...baseHeaders };
    if (sendContentLength) {
      headers['Content-Length'] = String(buf.length);
    }
    res.writeHead(200, headers);

    for (let pos = 0; pos < buf.length && !closed; pos += chunkBytes) {
      const end = Math.min(pos + chunkBytes, buf.length);
      const chunk = buf.subarray(pos, end);
      const ok = res.write(chunk);
      bytesServed += chunk.length;
      if (!ok) {
        await new Promise((r) => res.once('drain', r));
      } else {
        // Yield a tick so client ReadableStream.cancel() propagates cleanly over loopback
        await new Promise((r) => setTimeout(r, 0));
      }
    }
    if (!closed) res.end();
  });

  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    reset: () => {
      bytesServed = 0;
      gets = 0;
      abortedStreams = 0;
    },
    stats: () => ({ gets, bytesServed, abortedStreams }),
    close: () => new Promise((r) => server.close(r)),
  };
}

async function runCase(pkgDir, label, files, { ignoreRange, sendContentLength, path }) {
  const mod = await import(`${pathToFileURL(`${pkgDir}/cogzilla_wasm.js`).href}?case=${label}_${Date.now()}`);
  const exports = await mod.default({ module_or_path: readFileSync(`${pkgDir}/cogzilla_wasm_bg.wasm`) });
  const origin = await createTestOrigin(files, { ignoreRange, sendContentLength });

  const memBefore = exports.memory.buffer.byteLength;
  const t0 = performance.now();
  let outcome = 'ok';
  let errorCode = null;
  try {
    await mod.open_cog(`${origin.baseUrl}${path}`);
  } catch (err) {
    outcome = 'err';
    errorCode = err?.code || err?.message || String(err);
  }
  const elapsedMs = performance.now() - t0;
  // Brief settle for server close event
  await new Promise((r) => setTimeout(r, 20));
  const memAfter = exports.memory.buffer.byteLength;
  const cacheStats = mod.get_cache_stats ? mod.get_cache_stats() : null;
  const originStats = origin.stats();
  await origin.close();

  return {
    outcome,
    errorCode,
    elapsedMs: Number(elapsedMs.toFixed(1)),
    originBytesServedMiB: Number((originStats.bytesServed / (1024 * 1024)).toFixed(2)),
    originAbortedStreams: originStats.abortedStreams,
    wasmMemGrowthMiB: Number(((memAfter - memBefore) / (1024 * 1024)).toFixed(2)),
    wasmReportedBytesKiB: cacheStats
      ? Number((Number(cacheStats.remote_bytes_fetched) / 1024).toFixed(1))
      : null,
  };
}

const args = process.argv.slice(2);
const getArg = (flag, fallback) => {
  const i = args.indexOf(flag);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : fallback;
};

const beforePkg = resolve(getArg('--before', '/tmp/cogzilla-wasm-io-pkg'));
const afterPkg = resolve(getArg('--after', '/tmp/cogzilla-wasm-bounded200-pkg'));
const largeCog = readFileSync(resolve(getArg('--large-cog', 'benches/fixtures/mercator_4k_zstd_p3.tif')));
const smallCog = readFileSync(resolve(getArg('--small-cog', 'benches/fixtures/parity_corpus/codec_deflate_p2_u16.tif')));

const files = new Map([
  ['/large.tif', largeCog],
  ['/small.tif', smallCog],
]);

const scenarios = [
  { name: 'large_54MiB_200_with_CL', path: '/large.tif', ignoreRange: true, sendContentLength: true },
  { name: 'large_54MiB_200_chunked_no_CL', path: '/large.tif', ignoreRange: true, sendContentLength: false },
  { name: 'small_465KiB_200_with_CL', path: '/small.tif', ignoreRange: true, sendContentLength: true },
  { name: 'small_465KiB_200_chunked_no_CL', path: '/small.tif', ignoreRange: true, sendContentLength: false },
  { name: 'large_54MiB_normal_206', path: '/large.tif', ignoreRange: false, sendContentLength: true },
];

const report = [];
for (const s of scenarios) {
  const before = await runCase(beforePkg, `before_${s.name}`, files, s);
  const after = await runCase(afterPkg, `after_${s.name}`, files, s);
  report.push({ scenario: s.name, before, after });
}

console.log(JSON.stringify(report, null, 2));
