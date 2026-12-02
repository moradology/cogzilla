# Serverless Browser Demo (`cogzilla-wasm`)

**Live on GitHub Pages**: https://moradology.github.io/cogzilla/ (auto-deployed from `main` via `.github/workflows/pages.yml`).

Runs `cogzilla`'s TIFF parser, codecs, pure-Rust projections, expression VM, DEM terrain kernels, and SAR speckle filters **100% inside the browser** via WebAssembly (`wasm32-unknown-unknown` + MapLibre GL JS `addProtocol`). Zero backend server required.

## Build & Run

```bash
rustup target add wasm32-unknown-unknown
cargo build --target wasm32-unknown-unknown --release -p cogzilla-wasm
wasm-bindgen --target web --out-dir examples/wasm-demo/pkg \
  target/wasm32-unknown-unknown/release/cogzilla_wasm.wasm

# Serve static files locally (any static HTTP server works, e.g. GitHub Pages)
python3 -m http.server 8090 --directory examples/wasm-demo
# Open http://localhost:8090/
```

## Capabilities
- **Persistent Web Worker pool** (`worker-pool.js` + `worker.js`): Compiles the `.wasm` module once via `WebAssembly.compileStreaming`, shares it across a pool of module workers (up to 4, zero COOP/COEP headers required), routes tiles with 2×2 super-block spatial affinity `(url, z, x >> 1, y >> 1)` for high per-worker decoded-block cache locality, and transfers rendered PNG `ArrayBuffer`s back via zero-copy `Transferable`s (falling back cleanly to main-thread execution if Workers are unavailable).
- **Direct cloud range reads**: Fetches only the COG header + intersecting TIFF tiles via browser `fetch()` with `Range:` headers (requires CORS-enabled buckets such as Copernicus DEM, Sentinel-2 AWS, Sentinel-1 RTC).
- **Full rendering pipeline in WASM**: RGB, single-band colormaps, cross-COG band math (`ndvi`, custom expressions), DEM algorithms (`hillshade`, `shaded_relief`, `slope`, `aspect`, `tri`, `roughness`, `tpi` with `normalize`/`radius_m`, `contours`, `terrarium` 3D terrain), and SAR speckle filters (`lee`, `gamma_map`).
- **Local GeoTIFF drag-and-drop**: Drop any `.tif` onto the sidebar to inspect it locally via `register_local_cog()` with zero upload.
