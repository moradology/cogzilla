# Serverless Browser Demo (`cogzilla-wasm`)

**Live on GitHub Pages**: https://moradology.github.io/cogzilla/ (auto-deployed from `main` via `.github/workflows/pages.yml`).

Runs `cogzilla`'s TIFF parser, codecs, pure-Rust projections, expression VM, DEM terrain kernels, and SAR speckle filters **100% inside the browser** via WebAssembly (`wasm32-unknown-unknown` + MapLibre GL JS `addProtocol`). Zero backend server required.

## Build & Run

```bash
rustup target add wasm32-unknown-unknown
# Build both +simd128 (pkg/) and portable scalar fallback (pkg-scalar/):
bash scripts/build-wasm.sh dual
# Or a single variant: scripts/build-wasm.sh [simd128|scalar|relaxed-simd|threads]

# Serve static files locally (any static HTTP server works, e.g. GitHub Pages)
python3 -m http.server 8090 --directory examples/wasm-demo
# Open http://localhost:8090/
```

## Use from JavaScript

With a dual build, import `pkg/cogzilla.js` and serve `pkg-scalar` alongside
`pkg`. On the first call, it checks for SIMD and loads the scalar build when
SIMD is unavailable. A single-variant build loads the WASM binary next to it.

```js
import { register_local_file, render_tile } from './pkg/cogzilla.js';

await register_local_file('local://scene.tif', file);
const png = await render_tile('local://scene.tif', z, x, y, '{}');
```

The worker pool uses `cogzilla_wasm.js` to share a precompiled module across workers.

## Capabilities
- **Persistent Web Worker pool** (`worker-pool.js` + `worker.js`): Compiles the `.wasm` module once via `WebAssembly.compileStreaming`, shares it across a pool of module workers (up to 4, zero COOP/COEP headers required), routes tiles with 2×2 super-block spatial affinity `(url, z, x >> 1, y >> 1)` for high per-worker decoded-block cache locality, and transfers rendered PNG `ArrayBuffer`s back via zero-copy `Transferable`s (falling back cleanly to main-thread execution if Workers are unavailable).
- **Direct cloud range reads**: Fetches only the COG header + intersecting TIFF tiles via browser `fetch()` with `Range:` headers (requires CORS-enabled buckets such as Copernicus DEM, Sentinel-2 AWS, Sentinel-1 RTC).
- **Full rendering pipeline in WASM**: RGB, single-band colormaps, cross-COG band math (`ndvi`, custom expressions), DEM algorithms (`hillshade`, `shaded_relief`, `slope`, `aspect`, `tri`, `roughness`, `tpi` with `normalize`/`radius_m`, `contours`, `terrarium` 3D terrain), and SAR speckle filters (`lee`, `gamma_map`).
- **Local GeoTIFF drag-and-drop**: Drop any `.tif` onto the sidebar to inspect it locally via `register_local_cog()` with zero upload.
- **STAC-backed live mosaic discovery** (`stac-catalog.js`): Pick an area (preset or current viewport), date range, collection, asset key, and compositing mode (`first`, `p25`, `median`, `lowest`, `highest`, `mean`, `medoid`). Works out of the box against public CORS-enabled STAC APIs (defaults to Element 84 Earth Search `sentinel-2-l2a`) with zero backend server, and draws the discovered STAC item footprints on the map with hover highlighting.

## STAC Catalog Mosaic Demo

### 1. Public STAC API (Zero Setup)

Open the demo (`?demo=stac`) and select **STAC Catalog Mosaic** in the sidebar. By default it queries **Element 84 Earth Search v1** (`https://earth-search.aws.element84.com/v1`, `sentinel-2-l2a`, `visual` COG asset) over Puget Sound:

- **`first`** (newest scene first) renders the latest Sentinel-2 pass (often cloudy).
- **`p25`** (25th percentile) feeds all matching overlapping scenes into WASM and renders a cloud-free composite directly in the browser via direct S3 HTTP `Range:` requests.

Point the same demo at any public or hosted STAC API via the sidebar inputs or URL query parameters:

```text
http://localhost:8090/?demo=stac&catalog=https://earth-search.aws.element84.com/v1&collection=sentinel-2-l2a&asset=visual&comp=p25
```

### 2. Reproducible Local Seeded Demo (Zero Docker)

Generate 5 overlapping, dated GDAL COGs (`demo-puget-overlap`) and serve a local STAC API (`POST /stac/search`) + HTTP `Range` COG host with no database required:

```bash
# 1. Generate the 5 overlapping COG scenes + items.json (requires rasterio and numpy)
uv run --no-project --python 3.12 --with rasterio --with numpy python examples/wasm-demo/stac-demo/seed_stac_demo.py
# Or if rasterio and numpy are already installed in your Python environment:
# python3 examples/wasm-demo/stac-demo/seed_stac_demo.py

# 2. Serve the WASM demo + /stac/search + /cogs/* (HTTP 206 Range + CORS)
node examples/wasm-demo/stac-demo/serve_stac_demo.mjs --port 8090

# 3. Open the seeded preset in your browser:
#    http://127.0.0.1:8090/?demo=stac&preset=local-seeded
```

In the seeded June overlap (`2026-06-01`..`2026-06-30`), `scene-2026-06-22` (bright white) covers 100% of the three earlier June scenes:
- **`first`** (newest first) renders `scene-2026-06-22` directly.
- **`p25`** passes all 4 overlapping scenes to WASM and renders a clearly distinguishable 25th-percentile composite.
- Narrowing the date range or selecting a different area updates returned scene IDs and rendered output live; rapid filter changes abort in-flight requests and ignore stale responses.

### CORS & Range Requirements

Public or self-hosted STAC catalogs and COG buckets must expose:
- **STAC API responses**: `Access-Control-Allow-Origin` + `Access-Control-Allow-Methods: GET, POST, OPTIONS` + `Access-Control-Allow-Headers: Content-Type`.
- **COG object storage**: `Accept-Ranges: bytes`, `Access-Control-Allow-Origin`, `Access-Control-Allow-Headers: Range`, and `Access-Control-Expose-Headers: ETag, Content-Range, Content-Length`.
