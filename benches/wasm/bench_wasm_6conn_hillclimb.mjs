#!/usr/bin/env node
/**
 * Deterministic Browser 6-Connection HTTP/1.1 I/O Hillclimb Harness (#1961).
 *
 * Simulates a strict browser-to-S3 HTTP/1.1 transport (hard 6 connections per origin,
 * cold-socket +2×RTT handshake on first 6 connections, 16 KiB chunked ReadableStream
 * body pacing at configurable Mbps, AbortSignal mid-stream cancellation) driving the
 * real `cogzilla-wasm` binary + `SharedFetchPool`.
 *
 * Usage:
 *   node benches/wasm/bench_wasm_6conn_hillclimb.mjs [--rtts 25,80] [--grids 2x4,4x4,6x4] [--orders spiral,row]
 */

import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { SharedFetchPool } from '../../examples/wasm-demo/shared-fetch-pool.js';
import { buildTiles, centerTile, createBrowser6ConnTransport, planBalancedRowStrips, sleep } from '../../examples/wasm-demo/six-conn-sim.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../..');
const SIM = { maxConns: 6, minSleepMs: 0.4, etag: '"hillclimb-v1"' };

async function main() {
  const pkgDir = path.join(REPO_ROOT, 'examples/wasm-demo/pkg');
  const fixDir = path.join(REPO_ROOT, 'benches/fixtures');
  const mod = await import(pathToFileURL(path.join(pkgDir, 'cogzilla_wasm.js')).href);
  await mod.default({ module_or_path: fs.readFileSync(path.join(pkgDir, 'cogzilla_wasm_bg.wasm')) });

  const files = new Map();
  files.set('/dem.tif', fs.readFileSync(path.join(fixDir, 'mercator_4k_zstd_p3.tif')));
  files.set('/rgb.tif', fs.readFileSync(path.join(fixDir, 'satellite_utm10n_rgb_zstd_p3.tif')));
  files.set('/b4.tif', fs.readFileSync(path.join(fixDir, 'landsat_c2_B4.tif')));
  files.set('/b3.tif', fs.readFileSync(path.join(fixDir, 'landsat_c2_B3.tif')));

  const ORIGIN = 'https://s3.us-west-2.amazonaws.com';
  const datasets = [
    {
      name: 'dem_hillshade',
      url: `${ORIGIN}/dem.tif`,
      opts: { algorithm: 'hillshade', reproject: 'cubic' },
    },
    {
      name: 'utm_rgb',
      url: `${ORIGIN}/rgb.tif`,
      opts: { reproject: 'bilinear' },
    },
    {
      name: 'ndvi_2file',
      url: `${ORIGIN}/b4.tif`,
      opts: {
        extra_urls: [`${ORIGIN}/b3.tif`],
        expression: '(b1 - b2) / (b1 + b2)',
        rescale: [-0.2, 0.8],
        colormap_name: 'rdylgn',
        reproject: 'bilinear',
      },
    },
  ];

  // Probe dataset metadata once (zero-latency transport)
  const probeTx = createBrowser6ConnTransport({ ...SIM, files, rttMs: 0, bwMbps: 0, coldRttMult: 0 });
  globalThis.fetch = probeTx.fetchImpl;
  for (const ds of datasets) {
    const meta = await mod.open_cog(ds.url);
    ds.z = Math.max(1, (meta.maxzoom ?? meta.max_zoom ?? 12) - 1);
    const [cx, cy] = centerTile(meta.bounds, ds.z);
    ds.cx = cx;
    ds.cy = cy;
  }

  const argv = process.argv.slice(2);
  const argVal = (flag, fallback) => {
    const idx = argv.indexOf(flag);
    return idx >= 0 && idx + 1 < argv.length ? argv[idx + 1] : fallback;
  };
  const bwMode = argVal('--bw-mode', 'per_socket');
  const gridFilter = argVal('--grids', '4x4,6x4').split(',');

  const netProfiles = [
    { label: '25ms/100M', rttMs: 25, bwMbps: 100 },
    { label: '80ms/25M', rttMs: 80, bwMbps: 25 },
  ];
  const allGrids = [
    { label: '2x4', w: 2, h: 4 },
    { label: '4x4', w: 4, h: 4 },
    { label: '6x4', w: 6, h: 4 },
  ];
  const grids = allGrids.filter((g) => gridFilter.includes(g.label));
  const strategies = [
    {
      name: 'S0_base_off',
      wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
      poolAdaptive: null,
      strips: false,
    },
    {
      name: 'S2_stream_3M',
      wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
      poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 3 * 1024 * 1024, streaming: true },
      strips: false,
    },
    {
      name: 'S2_stream_4M',
      wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
      poolAdaptive: { initialMs: 3, extendMs: 2, maxDeadlineMs: 12, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, streaming: true },
      strips: false,
    },
    {
      name: 'S3_stream_8M_64k',
      wasmCoalesce: [false, 0, 32768, 2 * 1024 * 1024],
      poolAdaptive: { initialMs: 4, extendMs: 3, maxDeadlineMs: 15, maxGapBytes: 65536, maxSpanBytes: 8 * 1024 * 1024, streaming: true },
      strips: false,
    },
    {
      name: 'S5_strips_stream_4M',
      wasmCoalesce: [false, 0, 32768, 4 * 1024 * 1024],
      poolAdaptive: { initialMs: 2, extendMs: 2, maxDeadlineMs: 8, maxGapBytes: 32768, maxSpanBytes: 4 * 1024 * 1024, streaming: true },
      strips: true,
    },
  ];

  console.log(`# bwMode=${bwMode} grids=${grids.map((g) => g.label).join(',')}`);
  console.log('| net | dataset | grid | order | strategy | ok | gets | waves | ttft_ms | p50_ms | total_ms | egress_kib |');
  console.log('| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');

  for (const net of netProfiles) {
    const tx = createBrowser6ConnTransport({
      ...SIM,
      files,
      rttMs: net.rttMs,
      bwMbps: net.bwMbps,
      coldRttMult: 2,
      bwMode,
    });
    const pool = new SharedFetchPool({
      baseFetch: tx.fetchImpl,
      maxCacheBytes: 32 * 1024 * 1024,
      preflightGate: false,
    });
    globalThis.fetch = (input, init) => pool.fetch(input, init);

    for (const ds of datasets) {
      for (const grid of grids) {
        const orders = grid.label === '4x4' ? ['spiral', 'row'] : ['spiral'];
        for (const order of orders) {
          const { x0, x1, y0, y1, tiles } = buildTiles(ds.cx, ds.cy, ds.z, grid.w, grid.h, order);
          for (const strat of strategies) {
            mod.clear_caches();
            pool.clearCache();
            tx.resetStats({ resetSockets: true });
            mod.set_range_coalescer_config(...strat.wasmCoalesce);
            mod.set_range_coalescer_streaming(true);
            pool.setAdaptiveCoalesce(strat.poolAdaptive);

            const handle = mod.compile_render_options(JSON.stringify(ds.opts));
            const t0 = performance.now();
            const tileTimes = [];

            if (strat.strips) {
              const xRanges = planBalancedRowStrips(x0, x1, 4);
              const jobs = [];
              let reqId = 1;
              for (let y = y0; y <= y1; y++) {
                for (const [minX, maxX] of xRanges) {
                  const id = reqId++;
                  const count = maxX - minX + 1;
                  jobs.push(
                    mod
                      .render_tile_strip_rgba_with_handle_cancelable(id, ds.url, ds.z, minX, maxX, y, handle)
                      .then(() => {
                        const dt = performance.now() - t0;
                        for (let k = 0; k < count; k++) tileTimes.push(dt);
                      })
                      .catch(() => {}),
                  );
                }
              }
              await Promise.all(jobs);
            } else {
              // Simulate realistic browser worker-pool stagger (0.35ms between tiles)
              let reqId = 1;
              await Promise.all(
                tiles.map(async (t, i) => {
                  if (i > 0) await sleep(i * 0.35);
                  const id = reqId++;
                  try {
                    await mod.render_tile_rgba_with_handle_cancelable(id, ds.url, t.z, t.x, t.y, handle);
                    tileTimes.push(performance.now() - t0);
                  } catch {
                    // ignore edge out-of-bounds
                  }
                }),
              );
            }

            const total = performance.now() - t0;
            mod.drop_render_options(handle);
            tileTimes.sort((a, b) => a - b);
            const ttft = tileTimes.length > 0 ? tileTimes[0] : total;
            const p50 = tileTimes.length > 0 ? tileTimes[Math.floor((tileTimes.length - 1) * 0.5)] : total;
            const waves = Math.ceil(tx.stats.gets / 6);
            const kib = tx.stats.bytesServed / 1024;
            console.log(
              `| ${net.label} | ${ds.name} | ${grid.label} | ${order} | ${strat.name} | ${tileTimes.length} | ${tx.stats.gets} | ${waves} | ${ttft.toFixed(0)} | ${p50.toFixed(0)} | ${total.toFixed(0)} | ${kib.toFixed(0)} |`,
            );
          }
        }
      }
    }
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
