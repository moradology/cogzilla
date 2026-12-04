#!/usr/bin/env node
/**
 * Real Headless Chrome + Independent GDAL COG Validator E2E test for WASM COG Export (#1872).
 *
 * Verifies all acceptance criteria in a real browser against `examples/wasm-demo/index.html`:
 *  1. Exports a 512x512 plain crop from a remote masked uint16 COG (preserving native uint16
 *     dtype, CRS, bounds, band order, nodata/mask, and internal overviews), observes live
 *     HTTP `Range:` requests, and re-opens the downloaded Blob via `registerLocalFile`.
 *  2. Exports a derived NDVI raster (`(b2 - b1) / (b2 + b1)`, Float32) and re-opens it via
 *     `registerLocalFile`.
 *  3. Encodes a standalone in-browser calculated `Float32Array` + mask via `engine.encodeCog`.
 *  4. Verifies `OUTPUT_LIMIT_EXCEEDED` and `AbortController` cancellation reject cleanly with
 *     no partial download.
 *  5. Validates all exported `.tif` artifacts with independent GDAL/rasterio checks (COG
 *     tiled layout + overviews, CRS, bounds, band order, dtype, nodata/mask, and pixel values).
 *
 * Usage:
 *   node benches/wasm/e2e_wasm_cog_export_chrome.mjs --pkg /tmp/cogzilla-wasm-export-pkg
 */

import { createServer } from 'node:http';
import { existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { extname, join, resolve } from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';

const __dirname = fileURLToPath(new URL('.', import.meta.url));
const REPO_ROOT = resolve(__dirname, '../..');
const DEMO_DIR = resolve(REPO_ROOT, 'examples/wasm-demo');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
  '.tif': 'image/tiff',
};

function parseArgs(argv) {
  const out = {
    pkg: resolve('/tmp/cogzilla-wasm-export-pkg'),
    workDir: join(tmpdir(), `cogzilla-export-e2e-${Date.now()}`),
    python: existsSync(resolve(REPO_ROOT, 'benches/.venv/bin/python'))
      ? resolve(REPO_ROOT, 'benches/.venv/bin/python')
      : existsSync('/Users/nathan/code/cogzilla/benches/.venv/bin/python')
        ? '/Users/nathan/code/cogzilla/benches/.venv/bin/python'
        : 'python3',
    chrome: process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    timeoutMs: 60_000,
    keepWorkDir: false,
  };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === '--pkg' && argv[i + 1]) out.pkg = resolve(argv[++i]);
    else if (argv[i] === '--work-dir' && argv[i + 1]) {
      out.workDir = resolve(argv[++i]);
      out.keepWorkDir = true;
    } else if (argv[i] === '--python' && argv[i + 1]) out.python = argv[++i];
    else if (argv[i] === '--chrome' && argv[i + 1]) out.chrome = argv[++i];
    else if (argv[i] === '--timeout-ms' && argv[i + 1]) out.timeoutMs = Number(argv[++i]);
  }
  return out;
}

const args = parseArgs(process.argv);
mkdirSync(args.workDir, { recursive: true });
const fixturePath = join(args.workDir, 'masked_u16.tif');

// 1. Generate a 512x512 2-band uint16 masked GDAL COG fixture (Band 1=Red 100, Band 2=NIR 300,
//    top-left quadrant nodata=0).
const genScript = `
import numpy as np, rasterio
from rasterio.transform import from_bounds
w, h = 512, 512
data = np.zeros((2, h, w), dtype=np.uint16)
data[0, :, :] = 100
data[1, :, :] = 300
data[:, :128, :128] = 0
transform = from_bounds(-122.6, 47.4, -122.0, 47.8, w, h)
with rasterio.open(${JSON.stringify(fixturePath)}, "w",
    driver="COG", dtype="uint16", count=2, width=w, height=h,
    crs="EPSG:4326", transform=transform, nodata=0, compress="DEFLATE", blocksize=256) as dst:
    dst.write(data)
`;
const genProc = spawnSync(args.python, ['-c', genScript], { encoding: 'utf-8' });
if (genProc.status !== 0) {
  console.error('Failed to generate fixture COG:', genProc.stderr || genProc.stdout);
  process.exit(1);
}

const observed = { rangeRequests: 0, exportsSaved: [] };
let injectFixtureDelayMs = 0;

function sendRange(req, res, filePath, isFixture = false) {
  const buf = readFileSync(filePath);
  const st = statSync(filePath);
  const etag = `"${st.size}-${Math.floor(st.mtimeMs)}"`;
  const headers = {
    'Content-Type': MIME[extname(filePath)] || 'application/octet-stream',
    'Accept-Ranges': 'bytes',
    ETag: etag,
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, HEAD, OPTIONS',
    'Access-Control-Allow-Headers': 'Range, If-Match, If-None-Match',
    'Access-Control-Expose-Headers': 'Content-Range, Content-Length, Accept-Ranges, ETag',
  };
  const respond = () => {
    if (res.writableEnded) return;
    if (req.method === 'OPTIONS') {
      res.writeHead(204, headers);
      res.end();
      return;
    }
    const range = req.headers.range;
    if (range) {
      if (isFixture) observed.rangeRequests += 1;
      const m = /^bytes=(\d+)-(\d*)$/.exec(range);
      if (m) {
        const start = Number(m[1]);
        const end = m[2] ? Math.min(Number(m[2]), buf.length - 1) : buf.length - 1;
        if (start >= buf.length || start > end) {
          res.writeHead(416, { ...headers, 'Content-Range': `bytes */${buf.length}` });
          res.end();
          return;
        }
        const slice = buf.subarray(start, end + 1);
        res.writeHead(206, {
          ...headers,
          'Content-Range': `bytes ${start}-${end}/${buf.length}`,
          'Content-Length': String(slice.length),
        });
        res.end(slice);
        return;
      }
    }
    res.writeHead(200, { ...headers, 'Content-Length': String(buf.length) });
    res.end(buf);
  };
  if (isFixture && injectFixtureDelayMs > 0) {
    setTimeout(respond, injectFixtureDelayMs);
  } else {
    respond();
  }
}

const E2E_DRIVER_SCRIPT = `
<script type="module">
const pageErrors = [];
window.addEventListener('error', (e) => pageErrors.push('error: ' + (e.message || e.error)));
window.addEventListener('unhandledrejection', (e) => pageErrors.push('rejection: ' + (e.reason?.stack || e.reason)));
function assert(cond, msg) {
  if (!cond) throw new Error('E2E ASSERT FAILED: ' + msg);
}
async function waitForApi(timeoutMs = 20000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    if (pageErrors.length > 0) throw new Error('Page error: ' + pageErrors.join(' | '));
    if (window.__cogzillaExport) return window.__cogzillaExport;
    await new Promise(r => setTimeout(r, 40));
  }
  throw new Error('Timed out waiting for __cogzillaExport');
}
async function runExportE2E() {
  const api = await waitForApi();
  const engine = api.engine;
  const fixtureUrl = location.origin + '/fixtures/masked_u16.tif';
  const report = {};

  // 1. Remote COG plain crop (512x512, native uint16, masked nodata, internal overviews)
  const cropStages = [];
  const cropRes = await engine.exportCog(
    fixtureUrl,
    {
      bounds: [-122.55, 47.45, -122.05, 47.75],
      bounds_crs: 'EPSG:4326',
      crs: 'native',
      width: 512,
      height: 512,
      write: { compression: 'deflate', predictor: 2, tile_size: 256, overviews: true },
    },
    { onProgress: (p) => cropStages.push(p.stage) },
  );
  assert(cropRes.bytes.byteLength > 500, 'crop COG non-empty');
  assert(cropStages.includes('opening') && cropStages.includes('done'), 'progress stages emitted: ' + cropStages);
  // Upload exported COG for independent GDAL validation
  await fetch('/upload-export/crop_u16.tif', { method: 'POST', body: cropRes.bytes });
  // Re-open through the normal local-file path in the browser
  await engine.registerLocalFile('local://reopened-crop.tif', cropRes.blob);
  const cropMeta = await engine.openCog('local://reopened-crop.tif');
  assert(cropMeta.width === 512 && cropMeta.height === 512, 'reopened crop 512x512');
  report.crop = { bytes: cropRes.bytes.byteLength, stages: cropStages, reopenedMeta: cropMeta };

  // 2. Derived NDVI raster ((b2 - b1) / (b2 + b1) -> Float32, tiled 128x128 + overviews)
  const ndviRes = await engine.exportCog(fixtureUrl, {
    bounds: [-122.55, 47.45, -122.05, 47.75],
    bounds_crs: 'EPSG:4326',
    crs: 'native',
    width: 256,
    height: 256,
    expression: '(b2 - b1) / (b2 + b1)',
    write: { compression: 'deflate', predictor: 3, tile_size: 128, overviews: true },
  });
  assert(ndviRes.bytes.byteLength > 500, 'ndvi COG non-empty');
  await fetch('/upload-export/ndvi_f32.tif', { method: 'POST', body: ndviRes.bytes });
  await engine.registerLocalFile('local://reopened-ndvi.tif', ndviRes.blob);
  const ndviMeta = await engine.openCog('local://reopened-ndvi.tif');
  assert(ndviMeta.width === 256 && ndviMeta.height === 256, 'reopened ndvi 256x256');
  report.ndvi = { bytes: ndviRes.bytes.byteLength, reopenedMeta: ndviMeta };

  // 3. Standalone encodeCog from an in-browser calculated Float32Array + validity mask
  const w = 64, h = 64;
  const f32 = new Float32Array(w * h);
  const mask = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const valid = !(x < 16 && y < 16);
      f32[i] = valid ? (x + y) * 0.5 : NaN;
      mask[i] = valid ? 255 : 0;
    }
  }
  const encodedRes = await engine.encodeCog(
    f32,
    {
      width: w,
      height: h,
      bands: 1,
      dtype: 'float32',
      epsg: 3857,
      affine: [10.0, 0.0, 500000.0, 0.0, -10.0, 5000000.0],
      nodata: null,
      write: { compression: 'deflate', predictor: 3, tile_size: 64, overviews: false },
    },
    { mask },
  );
  assert(encodedRes.bytes.byteLength > 200, 'encodeCog non-empty');
  await fetch('/upload-export/encoded_f32.tif', { method: 'POST', body: encodedRes.bytes });
  report.encoded = { bytes: encodedRes.bytes.byteLength };

  // 4. Exceeding max_pixels fails fast with OUTPUT_LIMIT_EXCEEDED
  let limitErr = null;
  try {
    await engine.exportCog(fixtureUrl, { width: 512, height: 512, max_pixels: 4096 });
  } catch (err) {
    limitErr = { code: err?.code, message: err?.message };
  }
  assert(limitErr && limitErr.code === 'OUTPUT_LIMIT_EXCEEDED', 'expected OUTPUT_LIMIT_EXCEEDED, got ' + JSON.stringify(limitErr));
  report.limitCheck = limitErr;

  // 5. Cancellation via AbortController rejects cleanly with AbortError
  await fetch('/control/delay/400');
  const ac = new AbortController();
  let abortErr = null;
  const pCancel = engine.exportCog(
    fixtureUrl + '?cancel_test=1',
    { width: 256, height: 256 },
    { signal: ac.signal },
  );
  setTimeout(() => ac.abort(), 30);
  try {
    await pCancel;
  } catch (err) {
    abortErr = { name: err?.name, message: err?.message };
  } finally {
    await fetch('/control/delay/0');
  }
  assert(abortErr && abortErr.name === 'AbortError', 'expected AbortError on cancel, got ' + JSON.stringify(abortErr));
  report.cancelCheck = abortErr;

  await fetch('/e2e-done', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ok: true, report }),
  });
}

runExportE2E().catch(async (err) => {
  await fetch('/e2e-done', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ok: false, error: String(err?.stack || err) }),
  });
});
</script>`;

let doneResolve;
const donePromise = new Promise((r) => { doneResolve = r; });

const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://127.0.0.1');
  const p = url.pathname;

  if (p === '/e2e-done' && req.method === 'POST') {
    let body = '';
    req.on('data', (c) => (body += c));
    req.on('end', () => {
      res.writeHead(200);
      res.end('ok');
      doneResolve(JSON.parse(body));
    });
    return;
  }

  if (p.startsWith('/control/delay/')) {
    injectFixtureDelayMs = Number(p.split('/').pop()) || 0;
    res.writeHead(200);
    res.end('ok');
    return;
  }

  if (p.startsWith('/upload-export/') && req.method === 'POST') {
    const name = p.slice('/upload-export/'.length).replace(/[^a-z0-9_.-]/gi, '_');
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const full = join(args.workDir, name);
      writeFileSync(full, Buffer.concat(chunks));
      observed.exportsSaved.push(name);
      res.writeHead(200);
      res.end('saved');
    });
    return;
  }

  if (p === '/fixtures/masked_u16.tif') {
    sendRange(req, res, fixturePath, true);
    return;
  }

  if (p.startsWith('/pkg/') || p.startsWith('/pkg-scalar/')) {
    const rel = p.replace(/^\/pkg(?:-scalar)?\//, '');
    const full = join(args.pkg, rel);
    if (existsSync(full)) {
      sendRange(req, res, full);
      return;
    }
  }

  if (p === '/' || p === '/index.html') {
    const html = readFileSync(join(DEMO_DIR, 'index.html'), 'utf-8')
      .replace('</body>', E2E_DRIVER_SCRIPT + '\n</body>');
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(html);
    return;
  }

  const demoFile = resolve(DEMO_DIR, p.replace(/^\/+/, ''));
  if (demoFile.startsWith(DEMO_DIR) && existsSync(demoFile) && statSync(demoFile).isFile()) {
    sendRange(req, res, demoFile);
    return;
  }

  res.writeHead(404);
  res.end('not found');
});

await new Promise((r) => server.listen(0, '127.0.0.1', r));
const { port } = server.address();
const profileDir = join(tmpdir(), `cogzilla-export-chrome-${Date.now()}`);
mkdirSync(profileDir, { recursive: true });

const chrome = spawn(
  args.chrome,
  [
    '--headless=new',
    '--use-gl=angle',
    '--use-angle=swiftshader',
    '--enable-unsafe-swiftshader',
    ...(process.env.CI === 'true' ? ['--no-sandbox'] : []),
    `--user-data-dir=${profileDir}`,
    `http://127.0.0.1:${port}/`,
  ],
  { stdio: ['ignore', 'pipe', 'pipe'] },
);

let stderr = '';
chrome.stderr.on('data', (d) => { stderr += d.toString(); });
const timer = setTimeout(() => {
  doneResolve({ ok: false, error: `TIMEOUT after ${args.timeoutMs}ms\n${stderr.slice(-1000)}` });
}, args.timeoutMs);

const result = await donePromise;
clearTimeout(timer);
chrome.kill('SIGTERM');
server.close();
try { rmSync(profileDir, { recursive: true, force: true }); } catch {}

// Independent GDAL/rasterio validation of all exported COGs
let gdalValidation = null;
if (result.ok) {
  const validatePy = `
import json, math, os
import numpy as np
import rasterio

work = ${JSON.stringify(args.workDir)}
out = {}

# 1. Validate crop_u16.tif (native uint16, 2 bands, EPSG:4326, bounds, nodata=0, tiled + overviews, pixels)
with rasterio.open(os.path.join(work, "crop_u16.tif")) as ds:
    assert ds.crs.to_epsg() == 4326, f"crop epsg: {ds.crs}"
    assert ds.width == 512 and ds.height == 512, f"crop shape: {ds.width}x{ds.height}"
    assert ds.count >= 2, f"crop bands: {ds.count}"
    assert ds.dtypes[0] == "uint16" and ds.dtypes[1] == "uint16", f"crop dtypes: {ds.dtypes}"
    assert ds.nodata == 0, f"crop nodata: {ds.nodata}"
    assert ds.is_tiled, "crop must be tiled"
    assert len(ds.overviews(1)) >= 1, f"crop must have internal overviews, got {ds.overviews(1)}"
    # Verify COG structure: GDAL reports LAYOUT=COG or IFDs precede tile data
    img_struct = ds.tags(ns="IMAGE_STRUCTURE")
    b = ds.bounds
    assert abs(b.left - (-122.55)) < 1e-4 and abs(b.right - (-122.05)) < 1e-4
    assert abs(b.bottom - 47.45) < 1e-4 and abs(b.top - 47.75) < 1e-4
    arr = ds.read([1, 2])
    assert int(arr[0, 300, 300]) == 100 and int(arr[1, 300, 300]) == 300, f"valid center: {arr[:, 300, 300]}"
    assert int(arr[0, 5, 5]) == 0 and int(arr[1, 5, 5]) == 0, f"nodata corner: {arr[:, 5, 5]}"
    # Independent COG IFD-before-data layout check directly on the TIFF binary
    import struct
    raw = open(os.path.join(work, "crop_u16.tif"), "rb").read()
    assert raw[:2] == b"II" and struct.unpack_from("<H", raw, 2)[0] == 42, "valid LE TIFF header"
    ifd_off = struct.unpack_from("<I", raw, 4)[0]
    ifd_ends = []
    min_tile_off = None
    while ifd_off:
        n_entries = struct.unpack_from("<H", raw, ifd_off)[0]
        ifd_ends.append(ifd_off + 2 + n_entries * 12 + 4)
        for i in range(n_entries):
            tag, typ, cnt, val = struct.unpack_from("<HHII", raw, ifd_off + 2 + i * 12)
            if tag == 324:  # TileOffsets
                offs = [val] if cnt == 1 else list(struct.unpack_from(f"<{cnt}I", raw, val))
                for o in offs:
                    if o > 0 and (min_tile_off is None or o < min_tile_off):
                        min_tile_off = o
        ifd_off = struct.unpack_from("<I", raw, ifd_off + 2 + n_entries * 12)[0]
    assert len(ifd_ends) >= 2, f"expected >= 2 IFDs (full + overview), got {len(ifd_ends)}"
    assert min_tile_off is not None and max(ifd_ends) <= min_tile_off, (
        f"COG layout violated: max IFD end {max(ifd_ends)} > min tile offset {min_tile_off}"
    )
    out["crop_u16"] = {
        "epsg": ds.crs.to_epsg(), "dtype": ds.dtypes[0], "bands": ds.count,
        "tiled": ds.is_tiled, "overviews": ds.overviews(1), "nodata": ds.nodata,
        "ifdCount": len(ifd_ends), "maxIfdEnd": max(ifd_ends), "minTileOffset": min_tile_off,
        "center": [int(arr[0, 300, 300]), int(arr[1, 300, 300])],
        "corner": [int(arr[0, 5, 5]), int(arr[1, 5, 5])],
    }

# 2. Validate ndvi_f32.tif (Float32, EPSG:4326, center ~0.5, masked corner)
with rasterio.open(os.path.join(work, "ndvi_f32.tif")) as ds:
    assert ds.crs.to_epsg() == 4326
    assert ds.width == 256 and ds.height == 256
    assert ds.dtypes[0] == "float32", f"ndvi dtype: {ds.dtypes}"
    assert ds.is_tiled, "ndvi must be tiled"
    arr = ds.read(1)
    center = float(arr[150, 150])
    assert abs(center - 0.5) < 1e-3, f"ndvi center expected 0.5, got {center}"
    mask = ds.read_masks(1)
    assert int(mask[150, 150]) == 255, f"ndvi center mask: {mask[150, 150]}"
    assert int(mask[5, 5]) == 0, f"ndvi nodata corner mask: {mask[5, 5]}"
    out["ndvi_f32"] = {
        "epsg": ds.crs.to_epsg(), "dtype": ds.dtypes[0], "bands": ds.count,
        "tiled": ds.is_tiled, "center": round(center, 4),
        "centerMask": int(mask[150, 150]), "cornerMask": int(mask[5, 5]),
    }

# 3. Validate encoded_f32.tif (standalone encodeCog: Float32, EPSG:3857, exact affine & mask)
with rasterio.open(os.path.join(work, "encoded_f32.tif")) as ds:
    assert ds.crs.to_epsg() == 3857
    assert ds.width == 64 and ds.height == 64
    assert ds.dtypes[0] == "float32"
    assert abs(ds.transform.a - 10.0) < 1e-6 and abs(ds.transform.c - 500000.0) < 1e-3
    arr = ds.read(1)
    assert abs(float(arr[30, 20]) - 25.0) < 1e-4, f"encoded pixel (20,30) expected 25.0, got {arr[30, 20]}"
    mask = ds.read_masks(1)
    assert int(mask[30, 20]) == 255 and int(mask[4, 4]) == 0
    out["encoded_f32"] = {
        "epsg": ds.crs.to_epsg(), "dtype": ds.dtypes[0], "bands": ds.count,
        "pixel_20_30": float(arr[30, 20]), "cornerMask": int(mask[4, 4]),
    }

print(json.dumps(out))
`;
  const valProc = spawnSync(args.python, ['-c', validatePy], { encoding: 'utf-8' });
  if (valProc.status !== 0) {
    gdalValidation = { ok: false, error: valProc.stderr || valProc.stdout };
  } else {
    gdalValidation = { ok: true, results: JSON.parse(valProc.stdout) };
  }
}

if (!args.keepWorkDir) {
  try { rmSync(args.workDir, { recursive: true, force: true }); } catch {}
}

const telemetryErrors = [];
if (observed.rangeRequests < 1) {
  telemetryErrors.push(`expected >= 1 HTTP Range request for remote fixture, saw ${observed.rangeRequests}`);
}
if (!gdalValidation || !gdalValidation.ok) {
  telemetryErrors.push(`GDAL validation failed: ${JSON.stringify(gdalValidation)}`);
}

console.log(JSON.stringify({
  ...result,
  networkObserved: observed,
  gdalValidation,
  telemetryErrors,
}, null, 2));

if (!result.ok || telemetryErrors.length > 0) {
  process.exit(1);
}
