# @cogzilla/wasm

Open GeoTIFFs and Zarr stores and render 256 × 256 PNG tiles in a browser or a dedicated module worker. The ESM entry point is safe to import during server-side rendering. Creating a renderer initializes a SIMD-capable WebAssembly engine.

```js
import { createRenderer } from '@cogzilla/wasm';

const renderer = await createRenderer();
try {
  const cog = await renderer.openCog('/data/elevation.tif');
  const png = await cog.renderTile({ z: 0, x: 0, y: 0 }, {
    style: { kind: 'band', band: 1, colormap: 'terrain', rescale: [0, 2500] },
  });
  console.log(cog.metadata.boundsWgs84, png.byteLength);
} finally {
  renderer.dispose();
}
```

COGs accept URL strings, Files, Blobs, Uint8Arrays and ArrayBuffers. Band numbers start at one. Both bounds fields are longitude/latitude degrees in west, south, east, north order. The source CRS is identified by `metadata.epsg`. XYZ coordinates default to WebMercatorQuad. Returned buffers belong to the caller and may be transferred to another thread.

`openBandStack([red, nir])` orders inputs for band math. `openMosaic(urls, { pixelSelection: 'highest' })` composites scenes. Their metadata describes the primary COG. COG constructors accept default styling and tile calls can replace it.

```js
const view = await renderer.openZarr('/data/forecast.zarr', {
  variable: 'temperature_2m', select: { init_time: { by: 'latest' } },
});
console.log(view.metadata.selection.init_time); // { index, label }
const updatedView = await view.refresh();
```

Zarr indices start at zero. Exact and nearest coordinate labels are strings, including 64-bit integer labels. Each view keeps its resolved indices. `refresh()` revalidates metadata even within the freshness TTL and returns a new view with its own selection.

Pass `{ signal: controller.signal }` in the options for an open, `refresh()` or `renderTile()` to cancel that call. A signal used to open a handle has no effect on later calls. Cancellations reject with `AbortError` and code `ABORTED`. Validation and native engine errors are instances of `CogzillaError` with a string `code`.

## MapLibre GL JS

Install `@cogzilla/wasm` and `maplibre-gl`. Copy `examples/maplibre-protocol.js` from the installed package next to your application module. Supply a map container with a height and replace the example TIFF URL with your dataset.

```js
import maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import { addCogLayer } from './maplibre-protocol.js';

const map = new maplibregl.Map({
  container: 'map', style: { version: 8, sources: {}, layers: [] },
  center: [0, 0], zoom: 0,
});
await map.once('load');
const removeCog = await addCogLayer(maplibregl, map, '/data/scene.tif');
// On component teardown, before destroying the map:
function destroy() { removeCog(); map.remove(); }
```

The protocol passes MapLibre's abort signal to the render and returns the PNG ArrayBuffer. Cleanup removes the layer, source and protocol and disposes the renderer. Use a unique scheme when registering additional layers.

## Serving the assets

Serve the package over HTTP(S). The generated glue resolves its companion WASM relative to the module. Vite production builds can rewrite that asset URL, including under a base such as `/maps/`. For a CDN or a separately hosted asset, pass `createRenderer({ wasmUrl: '/maps/assets/cogzilla_wasm_bg.wasm' })` and deploy the matching binary from `pkg/`. Serve it as `application/wasm`. A precompiled WebAssembly.Module is also accepted as `module`.

For a cross-origin COG or Zarr host, allow your app origin, GET, HEAD and OPTIONS. Allow Range and conditional request headers used by your server. Return HTTP 206 for byte ranges with an accurate Content-Range and Content-Length. Expose Content-Range, Accept-Ranges, ETag, Last-Modified and Content-Length via Access-Control-Expose-Headers. Supply a strong ETag for changing objects and configure appropriate cache lifetimes on mutable metadata. Cross-origin WASM also requires CORS.

A renderer can use a shared transport with `const pool = new SharedFetchPool(); const renderer = await createRenderer({ fetch: pool });`. Pass the pool itself: a bound `pool.fetch` works as a transport but does not learn when a renderer invalidates a changed source, so later reads could join its older in-flight fetches. Import SharedFetchPool from the package root or its shared-fetch-pool subpath. Independent subscribers may cancel their own tile request. Disposing a renderer releases its local registrations and compiled options.

The public declarations are handwritten over wasm-bindgen's web exports. [Binding decision #1042](https://github.com/moradology/cogzilla/issues/1042).

## Verifying a checkout

From this package directory, `WASM_SPLIT=0 npm run build:wasm` builds the binary and session bindings using the repository toolchain. `npm test` exercises the facade, transport and compiled WASM. `node scripts/test-browser.mjs` packs and installs the tarball in a temporary app, type-checks the public API and runs the Vite production page and dedicated worker against a second-origin range server. Use `--build-only` to run through the production build.
