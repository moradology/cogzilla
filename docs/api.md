# API

`cogzilla-server` implements the routers of TiTiler 2.4 that do not need Postgres, so MapLibre, Leaflet, OpenLayers and QGIS clients can switch by changing the base URL. The `/cog`, `/stac`, `/colorMaps`, `/algorithms`, and `/tileMatrixSets` routes below are covered by 174 differential HTTP checks against a live TiTiler (`benches/titiler_diff_oracle.py`), all passing on `main`. The titiler-pgstac routes, which do need Postgres, are described under [pgSTAC](#pgstac).

**`/cog/*`** (TiTiler's `TilerFactory`)

- Tiles: `GET /cog/tiles/{tileMatrixSetId}/{z}/{x}/{y}[@{scale}x][.{png|pngraw|webp|jpg|tif|tiff|npy|f32}]`, across all 13 `morecantile` OGC TileMatrixSets (`WebMercatorQuad`, `WorldCRS84Quad`, `WGS1984Quad`, `WorldMercatorWGS84Quad`, `CanadianNAD83_LCC`, `EuropeanETRS89_LAEAQuad`, `NZTM2000Quad`, `UPSArcticWGS84Quad`, `UPSAntarcticWGS84Quad`, `UTM31WGS84Quad`, `GNOSISGlobalGrid`, `CDB1GlobalGrid`, `LINZAntarticaMapTilegrid`). `@1x` is 256 px and `@2x` is 512 px (`@1x`..`@4x` supported).
- Tile parameters: `rescale` (numeric `min,max`, or overview-backed percentile stretch `rescale=auto` = `p2,p98`, `rescale=p<lo>,p<hi>` in `0..=100` including inverted `p98,p2` across `/cog`, `/stac`, and `/zarr` with independent per-band `[p_lo_b, p_hi_b]` on RGB; `400` on multi-scene mosaics), `colormap_name`, `colormap` (JSON discrete or interval, plus automatic TIFF Tag 320 embedded palette support), `expression`, `algorithm` (all 19 TiTiler algorithms + `aspect`, `multidirectional_hillshade`, `shaded_relief`, `curvature`, `tri`, `roughness`, `tpi`, `svf`, `openness`, `shadows`, `lee`, `gamma_map`, `lupton_rgb`, and `pansharpen`, with `algorithm_params` JSON), `resampling` & `reproject` (all 15 GDAL methods), `nodata`, `unscale`, `return_mask`, `color_formula`, `buffer` (fractional float).
  - Built-in zero-buffer `SpectralExpr` presets (case-insensitive `expression=`/`expr=`):
    - 1-band: `db` (`10*log10(power)`, default `rescale=-25,0`)
    - 2-band: `ndvi`, `ndwi`, `mndwi`, `ndmi`, `ndbi`, `gndvi`, `ndre`, `rfdi`, `nbr`, `ndsi`, `nd` (`(b1-b2)/(b1+b2)`), `savi`, `ratio`, `diff` (`-1,1`), `evi2` (`2.5*(b1-b2)/(b1+2.4*b2+1)`, `-0.2,0.8`), `msavi` (`0.5*(2*b1+1-sqrt((2*b1+1)^2-8*(b1-b2)))`, `-0.2,0.8`), `rvi` (`4*b2/(b1+b2)` over `[VV, VH]`, `0,2`), `sar_rgb` (`[VV_dB, VH_dB, VV_dB - VH_dB]` over `[VV, VH]`)
    - 3-band: `evi` (`[NIR, RED, BLUE]`, `-0.2,0.8`)
    - 4-band: `bsi` (`((b1+b2)-(b3+b4))/((b1+b2)+(b3+b4))` over `[SWIR, RED, NIR, BLUE]`, `-1,1`)
  - Highlight-preserving Lupton RGB: `algorithm=lupton_rgb` (aliases `lupton`, `asinh_rgb`, `asinh`) with `algorithm_params={"q": 8.0, "stretch": 0.5, "minimum": 0.0}` (`minimum` accepts a scalar or `[r, g, b]` triple) stretches unclipped linear `f32` channels prior to `uint8` quantization and optional `color_formula` post-processing.
- Metadata & OGC: `GET /conformance`, `/cog/info`, `/cog/info.geojson`, `/cog/bounds`, `/cog/validate`, `/cog/{tms}/tilejson.json`, `/cog/{tms}/WMTSCapabilities.xml`, `/cog/tiles`, `/cog/tiles/{tms}`, `/cog/{tms}/map.html`, `/cog/map`.
- Point and statistics: `GET /cog/point/{lon},{lat}` (with `coord_crs`), `POST /cog/points` (Morton-ordered batch multi-point sampling up to `COGZILLA_MAX_BATCH_POINTS`, supporting `nearest`/`bilinear`/`cubic`, `coord_crs`, `bidx`, and `;`-separated `expression`), `POST /cog/profile` (WGS84 geodesic elevation/spectral transect along `LineString`/`MultiLineString` with `samples=`, `step_m=`, `mode=native`, automatic overview selection, default `bilinear`), `GET|POST /cog/statistics` (POST clips to a GeoJSON `Feature`, `FeatureCollection`, or geometry), `GET /cog/contours` (pure-Rust marching-squares GeoJSON `MultiLineString` isolines over optional `bbox=` or full bounds, plus `GET /cog/tiles/{tms}/{z}/{x}/{y}.geojson?algorithm=contours`).
- Crops: `GET /cog/preview[/{w}x{h}][.{ext}]`, `GET /cog/bbox/{minx},{miny},{maxx},{maxy}[/{w}x{h}][.{ext}]`, `POST /cog/feature[/{w}x{h}][.{ext}]` (supports `?width=`, `?height=`, `?max_size=0` for full native resolution, `?coord_crs=`, `?dst_crs=`, `?crs=`).

**`/stac/*`** (TiTiler's `MultiBaseTilerFactory` with `STACReader`)

- `GET /stac/assets`, `/stac/bounds`, `/stac/info`, `/stac/info.geojson`, `/stac/asset_statistics`, `/stac/tiles`, `/stac/tiles/{tms}`, `/stac/tiles/{tms}/{z}/{x}/{y}[@{scale}x][.{ext}]`, `/stac/{tms}/tilejson.json`, `/stac/{tms}/WMTSCapabilities.xml`, `/stac/{tms}/map.html`, `/stac/map`, `/stac/contours`, `/stac/point/{lon},{lat}`, `/stac/preview[/{w}x{h}][.{ext}]`, `/stac/bbox/...`; `GET|POST /stac/statistics`; `POST /stac/points`; `POST /stac/profile`; `POST /stac/feature[/{w}x{h}][.{ext}]`.
- Supports per-asset `?asset_bidx=name|1,2,3`, mixed-resolution & mixed-CRS multi-asset compositing (e.g. Sentinel-2 10 m + 20 m bands), and `X-Assets` response headers.
- The STAC item can be a local path, an HTTP(S) URL or an `s3://` URI. Its JSON is cached, and assets named with `?assets=red&assets=green&assets=blue` are opened concurrently.
- Expressions can use band positions, `(b1-b2)/(b1+b2)`, or asset names, `(red-green)/(red+green)` or `{asset}_b{k}`.
- **Bi-temporal / multi-epoch `/stac/*` algebra**: pass repeatable `?url=pre_item.json&url=post_item.json` (up to `4` items) and reference epoch-qualified bands `t1_<asset>`, `t2_<asset>`, `t1_b1`, `t2_b1` across `/tiles`, `/bbox`, `/preview`, `/feature`, `/point`, `/points`, `/profile`, `GET|POST /stac/statistics`, and metadata/OGC routes. Cross-CRS / adjacent-UTM items and mixed resolutions align automatically on-the-fly (`X-Assets` reports `t1:<asset>,...`, `ETag`/`TileCache` key on ordered epoch specs, intersection footprint is enforced unless `where(isfinite(...))` / `isnan(...)` handles missing epochs, and `rescale=auto` rejects unaligned cross-grid stacks cleanly via exact per-epoch reprojection).

**`/mosaicjson/*`**, **`/algorithms`**, **`/colorMaps`**, and **`/tileMatrixSets`**

- `GET /mosaicjson/{info,info.geojson,bounds,assets,statistics,point/{lon},{lat},bbox/{bbox}[/{w}x{h}][.{ext}],tiles/{tms}/{z}/{x}/{y}[@scale][.{ext}],{tms}/tilejson.json,{tms}/WMTSCapabilities.xml,{tms}/map.html}` and `POST /mosaicjson/{validate,statistics,points,profile,feature[/{w}x{h}][.{ext}]}`.
- **Dual/multi-window mosaic composite differencing**: pass `datetime_a` / `datetime_b` (up to `datetime_d`, with optional `pixel_selection_a`..`pixel_selection_d` overrides and `expression=t2_b1-t1_b1`) on STAC `FeatureCollection`, JSON catalog, GeoParquet (`/mosaic/tiles`, `/mosaic/{name}/*`, `/mosaicjson/*`), or pgSTAC (`/searches/{id}/*`, `/collections/{id}/*`) routes. Each temporal window composites independently in bounded memory (`MAX_BUFFER / n_epochs`) before evaluating cross-window arithmetic and pixel-footprint intersection/union (`where(isfinite(...))`). Legacy MosaicJSON catalogs without per-scene timestamps fail loud with `400 BadRequest`.
- `GET /algorithms`, `GET /algorithms/{algorithmId}`: TiTiler `AlgorithmFactory` metadata for all 32 supported algorithms (`hillshade`, `multidirectional_hillshade`, `shaded_relief`, `slope`, `aspect`, `curvature`, `tri`, `roughness`, `tpi`, `svf`, `openness`, `shadows`, `contours`, `terrarium`, `terrainrgb`, `lee`, `gamma_map`, `lupton_rgb`, `pansharpen`, `normalizedIndex`, `cast`, `ceil`, `floor`, `min`, `max`, `median`, `mean`, `std`, `var`, `sum`, `grayscale`, `bitonal`).
- `GET /colorMaps`, `GET /colorMaps/{colorMapId}`: all 211 lookup tables match `rio-tiler` bit-for-bit, and `?f=png` returns a 256×20 colorbar.
- `GET /tileMatrixSets`, `GET /tileMatrixSets/{tileMatrixSetId}`: all 13 `morecantile` OGC TileMatrixSet 2.0 JSON definitions.
- `?f=html` on the documents that describe things (`/conformance`, `/tileMatrixSets[/{id}]`, `/colorMaps`, `/algorithms[/{id}]`, and every tileset list and tileset, `.../tiles` and `.../tiles/{tms}`) returns the same document as a page, as TiTiler's templates do: a trail back up the path, a link to the JSON, the document's links (kept as pages where they lead to one), and the rest as tables.

## pgSTAC

With a [pgSTAC database configured](configuration.md#pgstac-database), `cogzilla` serves the search, collection and item routes of titiler-pgstac 3.2. The items behind a tile come from pgSTAC's own `geojsonsearch`, called with the arguments titiler-pgstac passes, or from the [lean lookup](#the-lean-item-lookup), which lists the same items in the same order without the items a picture cannot show. `benches/pgstac_diff_oracle.py` sends 437 requests to both servers on one database and compares status codes, JSON bodies, item lists, WMTS documents, statistics and rendered images. When last run, at v0.5.29 against titiler-pgstac 3.2.2 and pgSTAC 0.10.2, 370 agreed and 8 were known differences, listed below. Agreement on images means the same valid pixels and a PSNR of at least 25 dB; none of the agreeing pairs is identical now that pixels are projected exactly, and they were 25.8 dB and up.

- `POST /searches/register` with a STAC search body (`collections`, `ids`, `bbox`, `intersects`, `datetime`, `query`, `filter`, `sortby`) and optional `metadata`. The returned `id` is pgSTAC's hash, the same one titiler-pgstac returns for the same body.
- `GET /searches/` and `/searches/list`, with `limit`, `offset` and `sortby` (comma-separated, `-` for descending) on `lastused`, `usecount` or any key of the searches' metadata; every other parameter is metadata a search must have (`name=low cloud`), compared as text as in titiler-pgstac. `GET /searches/{id}/info`.
- `GET /searches/{id}/{tms}/tilejson.json` and `/searches/{id}/{tms}/map.html`.
- `GET /searches/{id}/tiles/{tms}/{z}/{x}/{y}[.{png|jpg|webp|npy}]` and `GET /searches/{id}/tiles/{tms}/{z}/{x}/{y}/assets`.
- `GET /searches/{id}/tiles` and `/searches/{id}/tiles/{tms}`: the OGC tileset list and tileset description, with tile limits per zoom computed from the mosaic's bounds.
- `GET /searches/{id}/WMTSCapabilities.xml`: the RESTful WMTS description, for QGIS, ArcGIS and other desktop clients. Each layer in the mosaic's `defaults` is a WMTS layer, and so is the request's own query string when it has `assets`. `tile_format` (png, jpg, jpeg, webp, npy), `use_epsg` and `zooms=WebMercatorQuad::min,max` are taken; with nothing that can make a tile the answer is a `400`.
- `GET /searches/{id}/point/{lon},{lat}?assets=...`: the pixel values of every item under the point, in the search's order, each as `name` (`collection/item`), `values`, `band_names` and `band_descriptions`. `coord_crs` may be `epsg:4326` or `epsg:3857`, `items_limit` and the other search limits apply (up to 100 items by default), and a point no item covers is a `204`. `expression` does band math over `b1..bn`, the stacked bands of the assets in the order given, in double precision; several expressions are separated by `;`. As in titiler-pgstac, asset names are not accepted there.
- `GET /searches/{id}/bbox/{minx},{miny},{maxx},{maxy}.{format}` and `.../{width}x{height}.{format}`, and `POST /searches/{id}/feature[.{format}]` and `/feature/{width}x{height}.{format}` with a GeoJSON feature: one image of the mosaic over a box in WGS84, clipped to the polygon for `feature`. The size follows rio-tiler: `{width}x{height}`, or `width` and `height`, or one of them with the other from the box's shape, or `max_size` as an upper limit, or else the first item's own resolution, that of its finest asset. An image may be at most 4096 pixels on a side. A JPEG has no mask for the polygon: without `rescale` the whole box is written as it was read, and with it everything outside the polygon is black, both as in TiTiler. See [Images](#images) for how they are read.
- `POST /searches/{id}/statistics?assets=...` with a GeoJSON Feature or FeatureCollection: statistics of the mosaic under each feature, added to its properties as `statistics` with the items read as `used_assets`. The numbers are rio-tiler's: every pixel the polygon touches counts, weighted by the share of it under the polygon (`cover_scale`, 10 by default), and `count`, `sum`, `mean`, `std`, the median and the percentiles use those weights. `max_size`, or `width` and `height`, set the size the feature is read at; without them it is read at the first item's own resolution, up to 8,388,608 pixels. `expression` does band math over `b1..bn` as on `point`. `categorical`, `c`, `p`, `histogram_bins` and `histogram_range` are TiTiler's. The pixels are the ones GDAL's nearest-neighbour warp reads: the same grid, the same overview and the same source pixel for each output pixel, so the results equal titiler-pgstac's except for its single-precision sums. A feature with no item under it is a `204`.
- `GET /searches/{id}/bbox/{minx},{miny},{maxx},{maxy}/assets` and `GET /searches/{id}/point/{lon},{lat}/assets`: the items that intersect a box or cover a point, in WGS84, with the same search limits as a tile.
- `GET /collections/{collection_id}/...`: every search route above except `register` and the listing, for the mosaic of one collection. The search is the collection, narrowed by `ids`, `bbox`, `datetime`, `sortby`, `query` and `filter` from the query string. A `filter` is CQL2 text unless `filter-lang=cql2-json` says otherwise (a filter that starts with `{` is read as CQL2 JSON either way and written back as titiler-pgstac's converter writes it), and text is turned into the CQL2 JSON titiler-pgstac's converter gives for it (numbers as floats, timestamps in UTC, WKT as GeoJSON), so both servers register the same search. A filter that does not parse, or is not a predicate, is a `422`. It is registered in pgSTAC under the hash titiler-pgstac derives for the same request, with the same metadata: bounds from the `bbox` parameter or the collection's extent, the asset names from `item_assets`, and the collection's [renders](https://github.com/stac-extensions/render) as `defaults`.
- A mosaic whose metadata has `defaults` gets one extra TileJSON and map link per layer in `info` (and one TileJSON link per layer in the `register` response), with the layer's parameters as the query string. A layer without `assets` gets no link.
- `assets` takes TiTiler's per-asset options after a `|`: `assets=visual|bidx=3,2,1` picks bands of that asset and `assets=red|expression=b1*2` does band math over them. `asset_as_band=true` names each band after its asset and is only for single-band assets. A top-level `expression` is over `b1..bn`, the bands that are left once the options are applied; asset names in it are a `400`, as in TiTiler 2, and a bare `bidx` is passed over. `point` and `statistics` take every combination. Tiles and `bbox`/`feature` images take `bidx` with one or three bands or one expression on a single asset, and `bidx=1` on each of several; other combinations are a `400` there.
- Tile parameters: `assets` (required, up to sixteen per item, each with TiTiler's `|bidx=` and `|expression=` options), `asset_as_band`, `expression` (several results separated by `;`), `rescale`, `colormap_name`, `resampling`, `reproject`, `color_formula`, `return_mask`, `unscale` (single asset), `tilesize` (64 to 2048; 256 or 512 where the renderer draws, see below), `pixel_selection` (`first`, `highest`, `lowest`, `mean`, `median`, `stdev`, `count`, `lastbandlow`, `lastbandhigh`, `iqr`, `medoid`, `quality_high`, `quality_low`, and percentiles `p1`..`p99` / `percentile_1`..`percentile_99`), optional `quality_expr` (band-math scalar score for `quality_high` / `quality_low`), and the search limits `scan_limit`, `items_limit`, `time_limit`, `exitwhenfull` and `skipcovered`.

Responses follow titiler-pgstac: errors are JSON `{"detail": ...}`, a missing `assets` is a `422`, a tile no item covers is a `204`, and a tile with no extension is a JPEG when every pixel is valid and a PNG otherwise. Resampling follows TiTiler on these routes: nearest neighbour by default, with `resampling` applied to sources already in Web Mercator and `reproject` to sources that have to be reprojected.

`/openapi.json` lists all 63 operations titiler-pgstac 3.2 has under `/searches` and `/collections` alongside the shared `/algorithms`, `/algorithms/{algorithmId}`, `/conformance`, `/colorMaps`, and `/tileMatrixSets` routes.

### The lean item lookup

pgSTAC's `geojsonsearch` is most of what a mosaic tile costs: a plpgsql loop that writes each item it keeps to a temporary table and decides what to keep with a growing `ST_Union`. On pgSTAC 0.9 and 0.10 the tile, `bbox`, `feature` and `point` routes list their items another way. They take the search's `WHERE` and `ORDER BY` from pgSTAC, walk the same time chunks in the same order with plain queries that return an id, a footprint and the hrefs asked for (one query for most tiles, and cursors read a page at a time for the ones that go on), and decide what to keep on a grid of sample points: five a side for each output pixel (three or one for larger pictures), one of them on the pixel's centre. An item is kept when its footprint holds a sample no earlier item's did, and the walk ends when every sample is held.

On the reference catalog (46,476 Sentinel-2 items in 60 monthly partitions, pgSTAC 0.10.2), over 279 tiles and three searches (the collection newest first, oldest first, and with `eo:cloud_cover` below 10), timed through the `/assets` route: at zoom 8 and above the lookup has a median of 1.3 to 1.4 ms where `geojsonsearch` has 18 to 24 ms, and at zooms 5 to 7 it has 30 to 57 ms against 1.0 to 1.4 s. A warm tile request at zoom 12 falls from 29 ms to 5 ms. The lists were identical on 236 tiles. On the other 43 the lean list was `geojsonsearch`'s in the same order with items left out, 955 in all, each of which was the first to cover a median of 0.00002 of a pixel and at most half a pixel, in strips too thin to hold a sample; on 12 of those tiles `geojsonsearch` had stopped at its 100-item limit and the lean list went on. `benches/pgstac_lean_check.py` repeats the measurement. On pgSTAC 0.9 the evidence is narrower: the HTTP tests, which compare the two lookups on items made for the purpose in both partition layouts, run against 0.9.11 in CI; no catalog of that size has been compared there.

- The list is `geojsonsearch`'s, in its order, less the items it keeps for an area that falls between sample points. Where `geojsonsearch` stops at its item or time limit before the tile is covered, the lean lookup goes on to items it never reached.
- It reads only. It calls pgSTAC's `search_query` once per search each cache period, not once per tile, so `usecount` no longer counts tiles; `lastused` still moves while a search is in use. The list of time chunks is compiled with the search, once per cache period (`TITILER_PGSTAC_CACHE_TTL`, 300 seconds). Items that arrive in between are read at once, since every chunk is still walked, empty or not; a new partition outside the chunks, which is to say more than a month past the newest, waits for the next compile.
- Whatever it cannot answer goes to `geojsonsearch`: an item kept that lacks an asset asked for (so the error names the item's assets, as before), a footprint that is not made of polygons, lines and points, a request with no sample point in it, a picture larger than 4096 pixels a side or sized by the data's own resolution, and any failure of its own queries.
- The `/assets` routes and `statistics` keep `geojsonsearch`'s list: the first because they are what titiler-pgstac answers, the second because every raster is read on a grid of its own and the numbers are compared digit for digit.
- `item_lookup=lean` or `item_lookup=geojsonsearch` chooses for one request, on any route that lists items. On an `/assets` route `item_lookup=lean` returns what a picture would be given (ids, and the hrefs of any `assets` named), sampled as a 256-pixel tile (`tilesize` changes that) or as a `width` by `height` or `max_size` image of the box; `benches/pgstac_lean_check.py` compares the two lists this way. [`COGZILLA_PGSTAC_LEAN`](configuration.md#pgstac-database) sets the default.

### Pixel selection

On tiles, on `bbox` and `feature` images and on mosaic `statistics`, `pixel_selection` takes `first` (the default), `highest`, `lowest`, `mean`, `median` (`p50` / `percentile_50`), `stdev`, `count`, `lastbandlow`, `lastbandhigh`, `iqr`, `medoid`, `quality_high`, `quality_low`, and arbitrary quantiles `p1`..`p99` / `percentile_1`..`percentile_99` (including `p10`, `p20`, `p25`, `p75`, `p90`), with rio-tiler's arithmetic: each value of each band is decided on its own over the finite valid scenes that have one there (except `medoid`, `quality_high`, and `quality_low`, which select a single scene across all output bands to preserve exact multi-band tuples without cross-date spectral chimeras); percentiles use NumPy Type-7 linear interpolation (`method="linear"`); `mean`, `median`, and percentiles are cast back to the source's type, which for whole numbers drops the fraction (with band math, the type numexpr gives it: whole for sums, products, `%`, `//` and `where`, doubles after a division, a function or a literal with a fraction, and for a comparison true where any scene's is); `medoid` picks the all-band-finite scene minimizing raw squared Euclidean distance to the per-band median vector (earliest scene breaking exact distance ties, preserving exact integer dtypes without truncation); `quality_high` and `quality_low` stream in O(1) memory per pixel using a scalar `?quality_expr=` band-math score over stacked scene bands; `stdev` (population std) and `iqr` (`p75 - p25`, `0.0` when `k = 1`) are dispersion measures and always keep floating-point precision (`Float32` on tile `.npy`/`.f32`, `Float64` on pgSTAC `.npy`); `count` is one band, valid everywhere; `lastbandlow` and `lastbandhigh` take a scene's values where its last band is below or above the one kept, and leave that band out, so they need at least two. On pictures, `rescale`, `colormap_name` and `color_formula` then apply to the result, so `stdev`, `iqr`, and `count` want a `rescale` of their own. Statistics are those of the result, worked out in double precision, and list every item that was read; with `count` they are of one band, described as the first.

Only `first` stops when the picture is full. The others read every item the search lists (on tiles up to eight at a time), and by default that list is still pgSTAC's: with `skipcovered` and `exitwhenfull` left on, it holds only the items that add to the tile, so a method has more than one value to choose from only where items overlap without covering one another. Pass `skipcovered=false&exitwhenfull=false` and an `items_limit` to have every item under the tile or bbox taken into account, as with titiler-pgstac (especially important for `p10`..`p90`, `median`, `medoid`, and `iqr`, which require the multi-date stack). `median`, `p<N>`, `iqr`, and `medoid` hold all the scenes at once and are refused with a `400` beyond 64 MiB on `/mosaic`/`/mosaicjson` routes or 256 MiB on `/searches`/`/collections` routes (while `first`, `highest`, `lowest`, `mean`, `stdev`, `count`, `lastband*`, `quality_high`, and `quality_low` keep O(1) running per-pixel state). When GPU acceleration is enabled and `scenes <= 32`, `median`, `p1`..`p99`, `iqr`, and `medoid` (both single-band and multi-band) are also dispatched on GPU via WebGPU/Metal/Vulkan (`Float32` output) with automatic CPU fallback.

The mean or median of an expression is kept as a fraction; rio-tiler casts it to a whole number when the expression itself gave whole numbers (`b1+b2` on integer data). The rasters these routes were checked on carry no scale or offset, so `unscale` together with a pixel selection is untested beyond doing no harm.

### Tiles from planes

The renderer draws a tile in one pass over the bands of one raster, or over the first band of up to three rasters that lie on one grid. A tile that asks for more is made from planes instead: every asset of every item is read on its own grid onto the tile's, its `bidx` or `expression` applied, the assets stacked in the order given, the request's `expression` worked out over the stack in double precision, and the items put together by the pixel selection. That covers assets on different grids (Sentinel-2's 10 m and 20 m bands together), more than three assets, two assets without band math, options on any asset, expressions with several results, and the last-band methods. Nothing has to be asked for: the route takes this road when the request or the rasters need it.

The bands that come out are encoded as TiTiler encodes them. One band goes through `rescale` and the colour map; three are red, green and blue, each with its own `rescale` when three are given (a range given upside down, `rescale=3000,0`, inverts the ramp, where TiTiler paints every pixel 255); two come out as red and green with the mask for blue, which is what GDAL makes of two bands and a mask, and are refused as JPEG; four or more are refused with TiTiler's own message (TiTiler does send four as a CMYK JPEG; that is refused here too), after the first item and before any other is read. With no format asked for, the mask decides between JPEG and PNG, as on other tiles.

What a request can make the server hold is bounded: an expression is at most 4096 bytes with 16 results and 64 levels of nesting, on these tiles and on `point` and `statistics`; an asset gives a tile at most 32 bands and an item's assets 32 together; and `statistics` are worked out over at most four times the pixel limit in bands times pixels, beyond which `max_size` is asked for.

Warm, the oracle's 21 such tiles took a median of 8 ms. Cold from S3 over a home connection, a tile of six items and three assets each took 2.5 to 5.7 s over six tiles, against 1.5 to 5.0 s for titiler-pgstac on the same tiles: slower in five of the six, by 10 to 70%. Most of that time is the line, not the reading: one such tile was 48 range requests and 58 MB, because a 20 m band is read at full resolution in blocks of 1024 pixels, and it arrived at about 10 MB a second. One raster on its own, cold, took a median of 317 ms here against 866 ms over twelve different granules.

### How pictures are read

Tiles and images with nearest-neighbour resampling, which is the default, are read from the overview GDAL's warp would take for the size asked, each output pixel taking the source pixel its centre falls in. Where that centre falls is the projection's own answer. GDAL draws the positions along a row between a few exact ones, to within an eighth of a source pixel, and so takes the neighbouring pixel for about one output pixel in twenty (4.7% over the tiles and images measured). Here a row is drawn as a curve through three exact positions, not a line through two, checked to within 1/1024 of a pixel, and every position that close to a source pixel's edge is worked out exactly. A row that jumps or leaves the projection where it is checked is not drawn across but worked out column by column. That gives the same picture as projecting every pixel (none of 2.5 million differed) and takes no longer than GDAL's approximation did here: 3 to 6 ms a tile either way, where projecting every pixel takes 9 to 32. No picture is therefore titiler-pgstac's to the last bit any more: against it, PNG tiles of single rasters agree in 94 to 97% of pixels, and the oracle's pictures stand between 26 and 70 dB, 39 dB at the middle. With GDAL's approximation 83 of 101 were identical. Statistics still follow GDAL's approximation, so that their numbers are TiTiler's.

GDAL is followed where it decides what the picture is, and not where it is only inconsistent:

- One band of several is read from the same pixels as all of them. GDAL takes another road for a partial selection and returns other pixels.
- A `feature`'s polygon takes every pixel it touches, as rio-tiler burns it, when the pixels are read with nearest-neighbour resampling: the pixels inside are then titiler-pgstac's, except where an edge runs exactly along a pixel boundary or through pixel corners (a box of round coordinates at a size that divides them), where a row or column can differ. With another resampling, `algorithm` or an alpha band the renderer draws, and it keeps the pixels whose centre is inside. A GeometryCollection of polygons is their union.
- Four bands are refused as JPEG; TiTiler sends them as CMYK.
- The projection along a row is not approximated to an eighth of a pixel as GDAL does: each pixel is the one the projection gives.
- Still as GDAL has it, though it need not be: an overview up to a fifth coarser than asked is preferred to the next finer one.

Warm, a tile costs what it cost through the renderer: 1.2 ms for one band (1.1), 2.2 ms for `visual` (2.4), 4.7 ms for three assets over six items (4.5), where titiler-pgstac takes 33 to 530 ms. The per-pixel work of a mosaic's rasters is done side by side on the pool for heavy work; one raster of a tile is done in place.

The renderer still draws: the other resampling methods, `algorithm`, raw arrays, rasters with an alpha band, and band math only its own engine reads (`ndvi`, `^`, `max(a, b)`). It draws tiles of 256 and 512 pixels only: `tilesize` from 64 to 2048 is taken where the pixels are read as planes, and is a `400` with what is listed here.

### Images

A `bbox` or `feature` image is made from planes as well, whatever it asks for, as long as `resampling` and `reproject` are left at nearest and there is no `algorithm`. Each raster is read the way GDAL's nearest-neighbour warp reads it (the reader `statistics` uses): at the size its own resolution gives for what was asked, from the overview GDAL would take, each pixel from the source pixel its centre falls in, and then brought to the picture's size. That is what rio-tiler does, and the pixels are TiTiler's: of the oracle's 39 PNG images of mosaics, 31 are identical to titiler-pgstac's to the last bit, six differ by a level here and there (band math and colour formulas, 51 dB and up), one is the bilinear case the shared renderer draws (29 dB), and one is two bands under a polygon (28 dB), where the mask is the third band and its edge is not GDAL's cutline: a pixel is inside when its centre is, which agrees for 99.0 to 99.6% of pixels.

Warm, such an image takes about what the shared renderer took and far less than titiler-pgstac: 3 ms against 24 ms at 256 pixels, 18 against 646 at 1024, 51 against 1190 at the data's own 1802 by 901, and 376 ms against 5.4 s for 4096 by 2048.

An image's planes can be large, so more is bounded than on a tile: the first item is read alone and the number read together afterwards follows from what it took; an item's assets may be read into at most 64 million values (bands times pixels) between them; and a pixel selection that would work in more than 512 MB asks for `max_size`.

### Item routes

`/collections/{collection_id}/items/{item_id}/...` is the `/stac` router over an item read from pgSTAC with `get_item` instead of from `url`: `assets`, `info`, `info.geojson`, `statistics`, `asset_statistics`, `tiles/{tms}/{z}/{x}/{y}`, `{tms}/tilejson.json`, `{tms}/map.html`, `point/{lon},{lat}`, `preview`, `bbox/...` and `POST feature` and `statistics`, plus `tiles`, `tiles/{tms}`, `WMTSCapabilities.xml` and `renders`. On top of what `/stac` does, these routes follow titiler-pgstac:

- `assets` is required on every route that reads pixels, also with `expression`, and has to name an asset of the item; `GET .../assets` lists the assets in rio-tiler's default media types.
- An unknown item is a `404`, a tile that does not touch the item is a `404`, and errors are JSON `{"detail": ...}`.
- The item's bounds and zoom range come from its projection metadata (`proj:shape`, `proj:transform`, `proj:epsg` or `proj:code`) by rio-tiler's rule, or from its bbox when it has none. They are used for the tilesets, the TileJSON and `info.geojson`.
- A tile with no extension is a JPEG when every pixel is valid and a PNG otherwise, and `.jpg` is served as `image/jpg`.
- A tile or a `bbox` image whose assets carry band math (`assets=red|expression=b1*2`), or bands of their own on more than one asset (`assets=visual|bidx=1&assets=red|bidx=1`), is drawn by the code that draws a search's, from this one item, and is TiTiler's picture where that code draws it: what the search routes refuse (`buffer`, `unscale` with several assets, `.npy`, `coord_crs`) is refused here too, where titiler-pgstac draws it. `pixel_selection` and the search limits are passed over, as titiler-pgstac passes them over on an item. An item's `preview`, `statistics` and `point` take band math on an asset as well: a point and a preview any combination, the statistics one asset's band math over any of its bands, or band math over `b1` on each of several assets beside plain assets of one band. Several assets are stacked as rio-tiler stacks an item, every band of each (or those its `|bidx=` picks) one after another, on `/stac` and on an item's preview; `bN` is the Nth band of that stack. `POST feature` with either is still a `400`.
- `POST statistics` of a feature is worked out as a search's or a collection's is, over a mosaic of the item alone: coverage-weighted pixels on a grid in `dst_crs`, finer with `cover_scale`, read with `width`, `height` or `max_size`, under band math or an `algorithm`, with no `used_assets`. `pixel_selection` and the search options are passed over.

Known differences from titiler-pgstac on these routes, inherited from the shared `/stac` code:

- `preview`: the picture does not fill `max_size` or the size asked for the way TiTiler's does, so the two images are offset.
- `statistics` and `asset_statistics`: the sample is smaller than `max_size` (115 by 115 where TiTiler reads 128 by 128), so `max`, `minority` and the other sample-sensitive numbers differ, and `statistics` describes a band as `b1` where TiTiler says `visual_b1`.
- A point outside the item is a `404`; titiler-pgstac answers `500`.
- `renders` and `renders/{id}` list the item's STAC renders the way TiTiler does, including its `url=<Item id=...>` in the links, and each render that names assets is a layer in the item's WMTS document. `point` takes `expression` over `b1..bn` like the mosaic routes.

### Not there yet

Each of these is answered with a `400` or `404` rather than a different picture:

- On mosaic `statistics`: `algorithm` other than `normalizedIndex` (which is taken, as rio-tiler's band math of the first two bands in single precision), `normalizedIndex` with `expression`, and `coord_crs` and `dst_crs` other than `epsg:4326`. With `resampling` or `reproject` other than nearest the shared renderer does the reading, and the numbers are then close to TiTiler's rather than equal.
- Chained comparisons (`a < b < c`), exponentiation `^` in `/point` (`/point` uses `**`), and reductions (`sum`, `prod`) in `point` and `statistics` expressions; numexpr's comparisons, `&`, `|`, `~`, `<<`, `>>`, `bit(x, k)`, `in(x, v1..v16)`, bitwise function aliases (`bitand`, `bitor`, `xor`/`bitxor`, `bitnot`, `shl`, `shr`), `//`, `where` and its other functions are read across both `/point`/`/statistics` and image/array renders (where `^` stays exponentiation for TiTiler compatibility), while on planes drawn purely from `/searches` tiles only arithmetic and single-argument functions are read without delegating to the renderer. On the `bbox` and `feature` routes `coord_crs` and `dst_crs` other than `epsg:4326` and `epsg:3857`, the `npy` format and images larger than 4096 pixels on a side.
- With `resampling` or `reproject` other than nearest, a `bbox` or `feature` image is drawn by the shared bbox renderer: close to TiTiler's rather than equal, and at the data's own resolution a pixel is left empty when any band is zero in a source whose nodata is zero, where TiTiler does so only when every band is.
- In WMTS documents, the twelve tile matrix sets other than `WebMercatorQuad`, and the `tif`, `tiff`, `jp2` and `pngraw` tile formats.
- In CQL2 text filters: WKT coordinates written with an exponent, and the handful of malformed geometries and calls titiler-pgstac's converter lets through as function calls (pgSTAC then rejects them with a `500`; here they are a `422`).
- A scan limit reached inside the search's first chunk of time: pgSTAC then asks the next chunk for a negative number of rows and titiler-pgstac answers `500` (`LIMIT must not be negative`), where the lean lookup returns the items it has.
- `coord_crs` other than `epsg:4326` and `epsg:3857` on the `point` and `bbox` routes. (`f=html` and browser `Accept: text/html` negotiation work on `/searches/{id}/tiles[/{tms}]`, `/collections/{id}/tiles[/{tms}]`, and `/collections/{id}/items/{item}/tiles[/{tms}]`.)
- In the tileset list, the twelve tile matrix sets other than `WebMercatorQuad` that titiler-pgstac also lists.
- A tile or image of one or two bands out of a three-band raster reads other pixels than TiTiler, on purpose: GDAL warps a partial band selection in blocks through its overview grid, so that a band on its own is not the band it is in the whole raster (43% of pixels differ on the reference data). Here a band is the same band however it is asked for. `statistics` still follows GDAL there, to give TiTiler's numbers. Bad band indexes and `asset_as_band` on a multi-band asset are a `400` where TiTiler answers `500`.
- On tiles and images made from planes (see above): `algorithm`, raw array formats, and four bands as JPEG, which TiTiler sends as CMYK. Any `pixel_selection` other than `first` with a terrain encoding or a raw array format.
- `buffer` on anything but a tile; bare arrays (`.bin`) of a buffered tile, a box or a feature; `.npy` of a buffered tile, a box or a feature under `algorithm`.
- A posted shape drawn in Web Mercator (`dst_crs=epsg:3857`) with `algorithm`, with band math only the renderer reads, or over a raster with an alpha band: the renderer cuts a shape out of degrees only. A box in Web Mercator with any of these is drawn.
- Tile matrix sets other than `WebMercatorQuad`.

## Notes on TiTiler Compatibility

- **FastAPI-compatible error responses**: invalid parameter values and unsupported options return HTTP `422` (or `400`/`404`) with FastAPI's JSON `{"detail": ...}` schema. Query parameters that neither server defines (cache-busters, tokens) are ignored, as in TiTiler.
- **Resampling**: `resampling` and `reproject` implement all 15 GDAL methods (`nearest`, `bilinear`, `cubic`, `cubic_spline`, `lanczos`, `gauss`, `average`, `mode`, `rms`, `min`, `max`, `med`, `q1`, `q3`, `sum`).
- **GeoTIFF (`.tif`/`.tiff`) output**: styled renders (`rescale`, `colormap_name`, `colormap`, `color_formula`, `hillshade`, `terrarium`, `terrainrgb`, 8-bit RGB) emit 8-bit RGB/RGBA GeoTIFFs; unstyled scientific/float/DEM/expression renders preserve native dtypes across `/cog`, `/stac`, `/mosaicjson`, `/searches`, `/collections`, and `/zarr` (with IEEE Float32 `SampleFormat=3`, `GDAL_NODATA="nan"` for unscaled/derived floats, and `Float64` for dispersion selections). Default unparameterized `.tif` emits uncompressed single-strip Classic GeoTIFFs; optional COG/compression query parameters include `tiff_compression=none|deflate|zlib|zstd`, `tiff_predictor=auto|1|2|3|none|horizontal|floating_point` (defaulting to Predictor 2 for integers and Predictor 3 for floats when compressed), `tiff_tiled=true`, `tiff_tile_size=16..=4096` (multiple of 16), and `tiff_overviews=true` (emitting coarsest-to-finest COG IFDs and automatic BigTIFF upgrade past 4 GiB). HTTP gzip/brotli middleware skips already DEFLATE/ZSTD-compressed TIFFs.
- **Output formats**: `png`, `pngraw`, `jpg`/`jpeg`, `webp`, `tif`/`tiff` (GeoTIFF), `npy` (`application/x-binary`), and raw `f32`. A `.npy` or GeoTIFF of data, on `/cog` and `/stac`, is in the type TiTiler writes: the raster's own, the type that holds every band when several are stacked, float32 once unscaled, and for band math what numexpr makes of it (`int32` for sums and products of whole numbers up to 16 bits, `float64` once anything divides); its mask band (a GeoTIFF's alpha band) is the type's largest number where there is data and its smallest where there is none, and a GeoTIFF of it carries no no-data value. A `.npy` asked with `rescale`, a colour map or a colour formula is the picture's bytes, as TiTiler writes it: `uint8`, one band when it is grey and red, green and blue otherwise, then the mask; its GeoTIFF is still the RGBA picture. With an `algorithm`, the array is in the type TiTiler's algorithm writes: `uint8` for `cast`, `ceil`, `floor`, `bitonal`, `hillshade`, `contours`, `terrarium` and `terrainrgb` (`cast`, `ceil` and `floor` wrap around as numpy's `astype` does, so 300 is 44 and -1 is 255); the bands' type for `min`, `max`, `grayscale`, and `pansharpen` (rounding/clamping resampled floating-point fusion back to the source range when emitting integer `.npy`); `uint64` or `int64` for `sum` of whole numbers; `float64` for `mean`, `std` and `var` (both over the bands as a sample, `ddof=1`) and for `median`, which keeps `float32` bands in `float32`; and `float32` for `normalizedIndex` and `slope`. `cast` with `algorithm_params={"dtype": ...}` (a cogzilla addition: `int8`, `uint16`, `int16`, `uint32`, `int32`, `float32` or `float64`) writes the type named. `cast`, `ceil` and `floor` keep every band, as TiTiler does. JPEG 2000 is not available.
- **Pansharpening (`algorithm=pansharpen`)**: accepts 4 bands (`[R, G, B, PAN]`) or 5 bands (`[R, G, B, NIR, PAN]`) with `algorithm_params={"method": "brovey"|"ihs"|"weighted"|"vey", "weights": [...]}` (strictly positive weights validated at 3 or 4 elements matching MS bands; default `"brovey"` with uniform MS weights). Unsized previews, native GeoTIFFs, and mixed-resolution STAC composites anchor target grid dimensions and CRS to the PAN asset; multispectral bands default to `bilinear` upsampling unless `resampling`/`reproject` is explicitly given, and renders over `512×512` execute in `256`-row horizontal strips.
- **Response headers**: `Server-Timing: total;dur=<ms>`, `ETag` + `304 Not Modified`, and `X-Assets` on `/stac/*`.
- **Statistics & points**: statistics support `bidx`/`indexes`, `asset_bidx`, `algorithm` (`GET /cog/statistics`, `GET|POST /stac/statistics`), custom percentiles (`p`), `histogram_bins`, `histogram_range`, `categorical`, `c`, and `;`-separated `expression`. Point queries support `bidx`/`indexes`, `asset_bidx`, and `;`-separated `expression`. `POST /*/statistics` and `POST /*/feature` both support a single Feature, geometry, or `FeatureCollection` (up to `COGZILLA_MAX_STATISTICS_FEATURES`, default 10,000, on `/statistics` and 64 on `/feature`). Across `GET|POST /{cog,stac,mosaicjson,zarr}/statistics`, external cloud-native FlatGeobuf (`.fgb`) and GeoParquet (`.parquet` / `.geoparquet`, v1.0 & v1.1 WKB; native GeoArrow encodings return `501`) zones can be streamed directly via `?zones_url=` (subject to `COGZILLA_ALLOWED_URL_PREFIXES` and `COGZILLA_MAX_ZONES_BYTES`, using packed Hilbert R-tree / GeoParquet RowGroup `bbox` HTTP Range pruning and optional `?bbox=`/`?bbox_crs=` intersection), with optional `?id_field=`, `?columns=`, `?return_geometry=false`, and chunked `Accept: application/x-ndjson` / `?f=ndjson` streaming.
- **CRS & dimensions**: `coord_crs`, `dst_crs`, and `crs` accept `EPSG:4326`/`CRS84`, `EPSG:3857`, `EPSG:3395`, `EPSG:6933`, `EPSG:8857`, and all 3,260+ supported EPSG codes. `max_size=0` renders at full native resolution (up to 4096 px); `tilesize` accepts 64 to 2048.
- **Expressions**: `expression` supports arithmetic, comparisons (`<`, `<=`, `>`, `>=`, `==`, `!=`), `where(cond, a, b)`, `nan`, bitwise/QA helpers (`&`, `|`, `~`, `<<`, `>>`, `bit(x, k)`, `in(x, v1..v16)`), functions (`sqrt`, `log10`, `ln`, `log2`, `db`, `exp`, `abs`, `ceil`, `floor`, `round`, `min`, `max`, `clip`), and separable `O(1)/px` 2D spatial focal & gradient operators (`focal_max(expr, r)`, `focal_min(expr, r)`, `focal_mean(expr, r)`, `focal_std(expr, r)` for integer literal `r` in `1..=32`, plus `dx(expr)`, `dy(expr)`, `grad(expr)` with cumulative halo `<= 32` px on raster image/tile/bbox/preview/feature routes; rejected with `400` on `/point`, `/points`, `/profile`, and `/statistics`), plus `;`-separated multi-band outputs on `/point`, `/*/statistics`, 3-band RGB visual routes, and `2..=15`-band scientific `.tif`/`.npy`/`.f32` routes.
- **Out-of-bounds tiles**: returns `404` on `/cog/tiles` and `/stac/tiles` (matching TiTiler); `/mosaic` returns a transparent `200` tile.
- **Remote sources & auth**: `http(s)://`, `/vsicurl/http(s)://`, `s3://`, `/vsis3/`, `gs://`, `/vsigs/`, `az://`, `abfs[s]://`, and `/vsiaz/`, with `GDAL_HTTP_BEARER`, `GDAL_HTTP_USERPWD`, `GDAL_HTTP_HEADERS`, and `GDAL_HTTP_HEADER_FILE` (gated on `COGZILLA_ALLOWED_URL_PREFIXES`).
- **Cogzilla extensions**: `GET /cog/tiles/{z}/{x}/{y}` assumes `WebMercatorQuad`, `expr=` aliases `expression=` (including presets), `/tiles/{name}/...` serves pre-registered datasets, and `/mosaic/{tiles,register,{name}/tiles}` serves dynamic/spatially indexed mosaics (including live STAC-API `/search`).

## Coordinate systems

A source file is served only if `cogzilla` can place it correctly. Anything else returns `400` with the reason, rather than a picture in the wrong location.

- **By EPSG code**: `3857`, World Mercator (`3395`), EASE-Grid 2.0 Global (`6933`), Equal Earth (`8857`), and 3,280+ projected codes from PROJ's EPSG database. That is every code that uses a supported method on a supported datum, including WGS84, NAD83 and ETRS89 UTM, Australian MGA, SIRGAS UTM, NZTM2000, SWEREF99, NAD83 state plane (metres and feet), Canada Atlas Lambert, Alaska/Oregon/Michigan/Malaysian Oblique Mercator (`26931`, `6394`, `3375`, `3078`), the Alaska, British Columbia, Australian and CONUS Albers grids, ETRS89 LAEA Europe (`3035`), EASE-Grid 2.0 North, South and Global, UPS and the NSIDC polar grids.
- **Geographic, in degrees**: WGS84 (`4326`), NAD83 (`4269`), ETRS89 (`4258`), GDA94, GDA2020 and 267 other geographic codes on a supported datum.
- **User-defined** (parameters stored in the file, no EPSG code): Transverse Mercator, Hotine Oblique Mercator (Variant A `+no_uoff` & Variant B center-origin, `CT_ObliqueMercator = 3`), Lambert Conformal Conic with one or two standard parallels, Albers Equal Area, polar stereographic with either a latitude of true scale or a scale factor at the pole, Lambert azimuthal equal-area, cylindrical equal-area, Equal Earth, and sinusoidal (including the MODIS sphere). Units may be metres, feet or US survey feet.
- **Datums**: WGS84/GRS80-equivalent datums (within ~2 m) are accepted directly without shifting; older datums with built-in 7-parameter Helmert shifts (OSGB36 `EPSG:27700`/`4277`, Amersfoort `EPSG:28992`/`4289`, CH1903/CH1903+ `EPSG:2056`/`21781`/`4149`/`4150`, NAD27 `EPSG:4267`/`26701`–`26723`, S-JTSK `EPSG:5514`/`5513`/`2065`/`5221`, Kertau `EPSG:3168`, Tananarive `EPSG:29702`) are shifted to/from WGS84 automatically. Other unknown datums are refused rather than silently misplacing pixels. The equal-area world projections are also accepted on a sphere, whose latitude and longitude are taken as WGS84's, as PROJ and GDAL do.
- **Additional projections & CF Zarr grid mappings**: Equirectangular (`EPSG:32662`/`32663`/`4087`, `CT_Equirectangular`), generalized Mercator 1SP/2SP (`EPSG:3832`/`3994`, `CT_Mercator`), Oblique Stereographic (`CT_ObliqueStereographic`, Dutch RD New `EPSG:28992`), Swiss Oblique Mercator (`EPSG:2056` LV95 / `EPSG:21781` LV03), Krovak (`EPSG:5514` East North / `5513` / `2065` / `5221`, CF `krovak`), Geostationary Satellite View (`sweep="x"` GOES-R ABI in `rad` or `m`, `sweep="y"` Himawari/Meteosat, CF `geostationary`), Hotine Oblique Mercator (CF `oblique_mercator`), and Rotated Latitude/Longitude (CF `rotated_latitude_longitude`, including `0..360` `rlon`).
- **Not supported**: Polyconic, and non-Greenwich prime meridians outside supported national grids (Ferro `EPSG:2065`/`5221`, Paris `EPSG:29702`).

The EPSG table is generated from PROJ's database by `benches/gen_epsg_table.py`, and every entry is checked against PROJ to one millimetre at five points in its area of use (`crates/cogzilla-proj/tests/epsg_table.rs`). A further 496 reference points cover wide-area and user-defined cases (`tests/proj_reference.rs`), and `benches/projection_oracle.py` checks 64 coordinate systems end to end through real GeoTIFFs.

## Example requests

```text
# Pre-registered Landsat C2 three-file uint16 RGB
GET /tiles/landsat/12/652/1583.png?rescale=7500,22500

# Pre-registered OPERA RTC-S1 dual-pol SAR false color ([VV_dB, VH_dB, VV_dB - VH_dB])
GET /tiles/sar/12/652/1583.png?expr=sar_rgb

# Landsat NDVI composited from two S3 COGs, as WebP
GET /cog/tiles/WebMercatorQuad/12/652/1583.webp?url=s3://bucket/B5.tif&url=s3://bucket/B4.tif&expr=ndvi&rescale=-0.2,0.8&colormap_name=rdylgn&quality=82

# Single-pol SAR linear power to dB, as raw float32 for WebGL or deck.gl
GET /cog/tiles/WebMercatorQuad/12/652/1583.f32?url=s3://bucket/VV.tif&expr=db

# Spatial O(1)/px SAR speckle filtering (`lee`, `gamma_map`) in linear power before dB/SAR RGB
GET /cog/tiles/WebMercatorQuad/12/652/1583.png?url=s3://bucket/VV.tif&algorithm=lee&algorithm_params=%7B%22window%22%3A7%2C%22looks%22%3A4.0%2C%22to_db%22%3Atrue%7D
GET /stac/bbox/{minx},{miny},{maxx},{maxy}/512x512.png?url=item.json&assets=vv&assets=vh&algorithm=gamma_map&expression=sar_rgb
```

## Live demos on public data

The quickest way in is the landing page at `http://localhost:8080/`, which has these demos as buttons, a field for your own COG URL, and per-tile timings. It loads MapLibre and an OpenStreetMap basemap from the internet.

The same maps as direct links, with a server on `localhost:8080` (public AWS S3 COGs, no credentials needed):

- **Sentinel-2 true color** (northeast Colorado):
  ```text
  http://localhost:8080/cog/WebMercatorQuad/map.html?url=https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/13/T/EE/2024/9/S2A_13TEE_20240929_0_L2A/TCI.tif
  ```
- **Mt. Rainier on-the-fly DEM hillshade, multidirectional hillshade & fused shaded relief** (Copernicus 30m DEM, cubic):
  ```text
  http://localhost:8080/cog/WebMercatorQuad/map.html?url=https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N46_00_W122_00_DEM/Copernicus_DSM_COG_10_N46_00_W122_00_DEM.tif&algorithm=hillshade&azimuth=315&altitude=45&z_factor=1.5&resampling=cubic
  http://localhost:8080/cog/WebMercatorQuad/map.html?url=https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N46_00_W122_00_DEM/Copernicus_DSM_COG_10_N46_00_W122_00_DEM.tif&algorithm=multidirectional_hillshade&altitude=30&z_factor=1.5&resampling=cubic
  http://localhost:8080/cog/WebMercatorQuad/map.html?url=https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N46_00_W122_00_DEM/Copernicus_DSM_COG_10_N46_00_W122_00_DEM.tif&algorithm=shaded_relief&rescale=0,4400&z_factor=1.5&blend_intensity=0.6&multidirectional=true&resampling=cubic
  ```
- **Mt. Rainier slope (`inferno`, 0–60°)**, **aspect (`hsv`, 0–360°)**, **surface curvature (`rdbu_r`, `m⁻¹`)**, and **geomorphometry (`tri`, `roughness`, `tpi`)**:
  ```text
  http://localhost:8080/cog/WebMercatorQuad/map.html?url=https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N46_00_W122_00_DEM/Copernicus_DSM_COG_10_N46_00_W122_00_DEM.tif&algorithm=slope&rescale=0,60&colormap_name=inferno&resampling=cubic
  http://localhost:8080/cog/WebMercatorQuad/map.html?url=https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N46_00_W122_00_DEM/Copernicus_DSM_COG_10_N46_00_W122_00_DEM.tif&algorithm=aspect&colormap_name=hsv&resampling=cubic
  http://localhost:8080/cog/WebMercatorQuad/map.html?url=https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N46_00_W122_00_DEM/Copernicus_DSM_COG_10_N46_00_W122_00_DEM.tif&algorithm=curvature&algorithm_params=%7B%22kind%22:%22profile%22%7D&resampling=cubic
  http://localhost:8080/cog/WebMercatorQuad/map.html?url=https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N46_00_W122_00_DEM/Copernicus_DSM_COG_10_N46_00_W122_00_DEM.tif&algorithm=tri&resampling=cubic
  http://localhost:8080/cog/WebMercatorQuad/map.html?url=https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N46_00_W122_00_DEM/Copernicus_DSM_COG_10_N46_00_W122_00_DEM.tif&algorithm=tpi&algorithm_params=%7B%22radius%22:12%7D&resampling=cubic
  ```
- **3D Terrain tiles** (drop into MapLibre GL JS `raster-dem` or Deck.gl `TerrainLayer` with `terrarium` or `terrainrgb`):
  ```text
  GET http://localhost:8080/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url=https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N46_00_W122_00_DEM/Copernicus_DSM_COG_10_N46_00_W122_00_DEM.tif&algorithm=terrarium
  GET http://localhost:8080/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url=https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N46_00_W122_00_DEM/Copernicus_DSM_COG_10_N46_00_W122_00_DEM.tif&algorithm=terrainrgb
  ```

Or request tiles from any COG reachable over HTTP, S3 (`s3://`), GCS (`gs://`), or Azure Blob (`az://`, `abfs://`):

```text
GET http://localhost:8080/cog/tiles/WebMercatorQuad/{z}/{x}/{y}.png?url=s3://your-bucket/your.tif
```

## Zarr (`/zarr/*`)

Native Zarr v2 and v3 serving (consolidated `.zmetadata` / inline `consolidated_metadata`, v3 `sharding_indexed` ranged reads, pure-Rust Blosc 1.x + BloscLZ/lz4/zstd/zlib/gzip/shuffle/bitshuffle/transpose/big-endian, scientific filter & compressor suite `bitround`/`quantize`/`fixedscaleoffset`/`delta`/`astype`/`pcodec`, CF `grid_mapping` + `spatial_ref` WKT CRS, regular 1-D coordinate affine with `0..360` longitude normalization, CF time decoding, and GeoZarr/OME-Zarr `multiscales`).

### Routes

- **Metadata & introspection:**
  - `GET /zarr/info`, `GET /zarr/info.geojson`, `GET /zarr/bounds`, `GET /zarr/validate`
  - `GET /zarr/dataset/`, `GET /zarr/dataset/keys`, `GET /zarr/dataset/dict`, `GET /zarr/dataset/dimensions`, `GET /zarr/dataset/coordinates/{name}`
- **Tiles, maps & point/bbox/preview:**
  - `GET /zarr/tiles`, `GET /zarr/tiles/{tileMatrixSetId}`, `GET /zarr/tiles/{tileMatrixSetId}/{z}/{x}/{y}[@scale][.{format}]` (all 13 TileMatrixSets + implicit `WebMercatorQuad`)
  - `GET /zarr/{tileMatrixSetId}/tilejson.json`, `GET /zarr/{tileMatrixSetId}/map.html`, `GET /zarr/{tileMatrixSetId}/WMTSCapabilities.xml`
  - `GET /zarr/point/{lon},{lat}`, `POST /zarr/points`, `POST /zarr/profile`, `GET /zarr/preview[/{w}x{h}][.{format}]`, `GET /zarr/bbox/{minx},{miny},{maxx},{maxy}[/{w}x{h}][.{format}]`
- **Statistics, timeseries & features:**
  - `GET /zarr/statistics`, `POST /zarr/statistics` (exact analytical coverage-weighted & ellipsoidal area-weighted zonal stats), `GET /zarr/timeseries/{lon},{lat}`, `POST /zarr/timeseries` (chunk-amortized point & analytical zonal time-series in JSON or streaming `?f=ndjson` / `Accept: application/x-ndjson`), `GET /zarr/contours` (marching-squares GeoJSON isolines + `.geojson` tiles when `algorithm=contours`), `POST /zarr/feature[/{w}x{h}][.{format}]`

### Zarr-specific query parameters

| Parameter | Purpose |
| :--- | :--- |
| `variable` | Select one 2-D, 3-D, or `?sel=`-pinned N-D array in the store (auto-selected when the group has a single data variable). |
| `variables` | Select multiple variables on multi-band routes. |
| `group` | Scope to a nested subgroup path (e.g. `group=0`). |
| `sel` | Repeatable xarray-style coordinate selector: `sel=time=2000-03-01`, `sel=time=nearest::2000-03-15` (`nearest`, `pad`/`ffill`, `backfill`/`bfill`), or inclusive slice ranges `sel=time=2015-01-01..2025-12-31` when paired with `temporal_op` or `/zarr/timeseries`. Out-of-range values return `400` with the available range. |
| `temporal_op` | Stream-reduce a 3-D or `?sel=`-pinned N-D cube across the selected time range in single-pass O(W×H) `f64` memory: `mean`, `std` (`ddof=0`), `min`, `max`, `trend_slope` (per-pixel OLS linear slope), `anomaly` (`last - mean`), `zscore` (`(last - mean) / std`; `n < 2` or zero variance -> `NaN`), harmonic regression (`harmonic_amp`, `harmonic_phase` $\in [-\pi, \pi]$, `deseasonalized_anomaly`; requires CF time metadata), bounded non-parametric slope (`theil_sen`, $T \le 256$), and threshold climate indices (`count_above`, `count_below`, `degree_days`; require explicit finite `?threshold=`). Works across `/zarr/tiles`, `/zarr/bbox`, `/zarr/preview`, `/zarr/point`, `/zarr/statistics`, and `/zarr/feature`. |
| `trend_unit` | Slope / harmonic time denominator for `trend_slope`, `theil_sen`, and harmonic reducers: `year` (calendar-aware `365.2425`/`365`/`366`/`360` days/year; default for CF time axes), `day`, or `step` (default for unitless axes; not valid for harmonic reducers). |
| `threshold` | Explicit finite numeric threshold required by `temporal_op=count_above`, `count_below`, and `degree_days`. |
| `decode_times` | Decode CF time coordinates (`<unit> since <epoch>`, supporting `standard`/`gregorian`/`proleptic_gregorian`/`noleap`/`365_day`/`all_leap`/`366_day`/`360_day`) to ISO-8601 (default `true`). |
| `show_times` | Include decoded time coordinate values on `/zarr/info` (default `false`). |
| `reproject` / `resampling` | Resampling kernel (`nearest`, `bilinear`, `cubic`, `cubic_spline`, `lanczos`, `average`, `mode`, `max`, `min`, `med`). |

Example requests:

```text
GET http://localhost:8080/zarr/dataset/keys?url=/path/to/store.zarr
GET http://localhost:8080/zarr/info?url=/path/to/store.zarr&variable=tas&show_times=true
GET http://localhost:8080/zarr/tiles/WebMercatorQuad/9/81/197.png?url=/path/to/store.zarr&variable=tas&sel=time=nearest::2000-03-01&rescale=250,310&colormap_name=viridis
GET http://localhost:8080/zarr/tiles/WebMercatorQuad/4/3/5.png?url=/path/to/era5.zarr&variable=tas&sel=time=2015-01-01..2025-12-31&temporal_op=trend_slope&trend_unit=year&rescale=-0.5,0.5&colormap_name=rdbu_r
```

## PMTiles (`/pmtiles/*`)

Cloud-native PMTiles v3 raster and terrain archive serving over local files, HTTP/HTTPS range requests, S3 (`s3://`), GCS (`gs://`), and Azure Blob (`az://`, `abfs://`). Archives open via a single speculative 16 KiB range GET covering the 127-byte header, root RLE directory, and JSON metadata, with bounded LRU + singleflight leaf-directory and decoded-tile caches and validator-folded `ETag` / TTL freshness.

### Routes

- **Metadata & discovery:**
  - `GET /pmtiles/info`, `GET /pmtiles/info.geojson`, `GET /pmtiles/bounds`
  - `GET /pmtiles/tilejson.json`, `GET /pmtiles/{tileMatrixSetId}/tilejson.json`
  - `GET /pmtiles/WMTSCapabilities.xml`, `GET /pmtiles/{tileMatrixSetId}/WMTSCapabilities.xml`
  - `GET /pmtiles/map.html`, `GET /pmtiles/{tileMatrixSetId}/map.html`
- **Tiles & point queries:**
  - `GET /pmtiles/tiles/{z}/{x}/{y}[@{scale}x][.{ext}]` and `GET /pmtiles/tiles/{tileMatrixSetId}/{z}/{x}/{y}[@{scale}x][.{ext}]` (`WebMercatorQuad`)
  - `GET /pmtiles/point/{lon},{lat}` (samples Terrain elevation in meters or RGB raster pixel values)

### Behavior & query parameters

| Feature | Behavior |
| :--- | :--- |
| **Zero-decode fast path** | When no `algorithm`, `rescale`, `colormap_name`/`colormap`, `expression`, `color_formula`, `bidx`, `nodata`, `return_mask`, `tilesize`/`@{scale}x` resize, or format conversion is requested (and `tile_compression == none`), raw PNG/JPEG/WebP/AVIF tile bytes are streamed unmodified. |
| **Terrain rendering (`terrarium` / `terrainrgb`)** | Auto-detected from archive metadata (`encoding` / `terrain_encoding` / `format`) or set via `?terrain_encoding=terrarium\|terrainrgb` (alias `encoding`). Decodes tiles into `Float32` elevation (meters) and fetches up to a `3×3` neighbor tile halo for seamless tile-edge `algorithm=hillshade\|slope\|aspect\|contours` and elevation interpolation (`resampling`). |
| **Vector archives (`MVT`)** | Return `501 Not Implemented` (`cogzilla` serves raster and terrain archives only). |
| **Zoom / bounds / holes** | Outside `min_zoom..=max_zoom` or archive bounds returns `404`; interior sparse holes return `204 No Content`. |

Example requests:

```text
GET http://localhost:8080/pmtiles/info?url=s3://bucket/rainier-terrarium.pmtiles
GET http://localhost:8080/pmtiles/tiles/WebMercatorQuad/11/331/722.png?url=s3://bucket/rainier-terrarium.pmtiles&algorithm=hillshade&azimuth=315&altitude=45&z_factor=1.5
GET http://localhost:8080/pmtiles/point/-121.7603,46.8529?url=s3://bucket/rainier-terrarium.pmtiles
```
