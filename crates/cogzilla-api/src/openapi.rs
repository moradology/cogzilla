use std::sync::OnceLock;

use bytes::Bytes;
use serde_json::{Map, Value, json};

#[derive(Clone, Copy)]
enum P<'a> {
    Path(&'a str, &'a str, &'a str),
    Str(&'a str, &'a str),
    ReqStr(&'a str, &'a str),
    ReqNum(&'a str, &'a str),
    Int(&'a str, &'a str),
    Num(&'a str, &'a str),
    Buffer,
    Bool(&'a str, &'a str),
    Arr(&'a str, &'a str, &'a str),
}

impl P<'_> {
    fn to_json(self) -> Value {
        let (name, loc, required, desc, schema) = match self {
            P::Path(n, ty, d) => (n, "path", true, d, json!({ "type": ty })),
            P::Str(n, d) => (n, "query", false, d, json!({ "type": "string" })),
            P::ReqStr(n, d) => (n, "query", true, d, json!({ "type": "string" })),
            P::Int(n, d) => (n, "query", false, d, json!({ "type": "integer" })),
            P::Buffer => (
                "buffer",
                "query",
                false,
                "Tile buffer in pixels per side. Omit for no buffer.",
                json!({"type":"number","exclusiveMinimum":0,"maximum":256,"multipleOf":0.5}),
            ),
            P::Num(n, d) => (n, "query", false, d, json!({ "type": "number" })),
            P::ReqNum(n, d) => (n, "query", true, d, json!({ "type": "number" })),
            P::Bool(n, d) => (n, "query", false, d, json!({ "type": "boolean" })),
            P::Arr(n, ty, d) => (
                n,
                "query",
                false,
                d,
                json!({ "type": "array", "items": { "type": ty } }),
            ),
        };
        json!({ "name": name, "in": loc, "required": required, "description": desc, "schema": schema })
    }
}

fn ps(items: &[P<'_>]) -> Vec<Value> {
    items.iter().copied().map(P::to_json).collect()
}

fn concat(parts: &[&[Value]]) -> Vec<Value> {
    parts.iter().flat_map(|s| s.iter().cloned()).collect()
}

fn std_responses(content_type: &str) -> Value {
    json!({
        "200": { "description": "Successful Response", "content": { content_type: {} } },
        "400": { "description": "Bad Request" },
        "404": { "description": "Not Found" },
        "422": {
            "description": "Validation Error",
            "content": { "application/json": { "schema": { "$ref": "#/components/schemas/HTTPValidationError" } } }
        }
    })
}

fn op(tag: &str, summary: &str, params: Vec<Value>, ct: &str) -> Value {
    json!({ "tags": [tag], "summary": summary, "parameters": params, "responses": std_responses(ct) })
}

fn post_op(tag: &str, summary: &str, params: Vec<Value>, body_ref: &str, ct: &str) -> Value {
    json!({
        "tags": [tag],
        "summary": summary,
        "parameters": params,
        "requestBody": {
            "required": true,
            "content": { "application/json": { "schema": { "$ref": body_ref } } }
        },
        "responses": std_responses(ct)
    })
}

fn get(
    paths: &mut Map<String, Value>,
    path: impl Into<String>,
    tag: &str,
    summary: impl AsRef<str>,
    params: Vec<Value>,
    ct: &str,
) {
    paths.insert(
        path.into(),
        json!({ "get": op(tag, summary.as_ref(), params, ct) }),
    );
}

fn post(
    paths: &mut Map<String, Value>,
    path: impl Into<String>,
    tag: &str,
    summary: impl AsRef<str>,
    params: Vec<Value>,
    body_ref: &str,
    ct: &str,
) {
    paths.insert(
        path.into(),
        json!({ "post": post_op(tag, summary.as_ref(), params, body_ref, ct) }),
    );
}

const GEOJSON_REF: &str = "#/components/schemas/GeoJSONFeature";
const TMS_DESC: &str = "TileMatrixSet identifier";
const PMTILES_TMS_DESC: &str = "TileMatrixSet identifier (WebMercatorQuad)";
const F_JSON_HTML: P<'static> = P::Str("f", "Response format (json or html)");

/// `variables=`: only `/zarr` tiles and bbox read a `(U, V)` pair.
const ZARR_VARIABLES: P<'static> = P::Arr(
    "variables",
    "string",
    "Two (U, V) variable names, repeated or comma-separated, for the vector-field algorithms on /zarr tiles and bbox",
);

fn zarr_extra_params() -> Vec<Value> {
    ps(&[
        P::Str("variable", "Zarr array variable name"),
        P::Str("group", "Zarr group subtree path"),
        P::Arr(
            "sel",
            "string",
            "Repeatable xarray-style coordinate selector (dim=val, dim=method::val, or dim=start..end)",
        ),
        P::Bool(
            "decode_times",
            "Decode CF time coordinates to ISO-8601 (default true)",
        ),
        P::Str(
            "temporal_op",
            "Streaming temporal reducer across selected time slices (mean, std, min, max, trend_slope, anomaly, zscore, harmonic_amp, harmonic_phase, deseasonalized_anomaly, theil_sen, count_above, count_below, degree_days)",
        ),
        P::Str(
            "trend_unit",
            "Time denominator for trend_slope / harmonic reducers (year, day, step)",
        ),
        P::Num(
            "threshold",
            "Explicit finite threshold required by count_above, count_below, and degree_days",
        ),
    ])
}

use crate::http::query::spec::{ParamSurface, return_mask_param};

/// Swap `resampling`, `rescale`, and `return_mask` for the declarations of `surface`.
fn declared(mut params: Vec<Value>, surface: ParamSurface) -> Vec<Value> {
    for p in &mut params {
        match p["name"].as_str() {
            Some("resampling") => *p = surface.resampling_param(),
            Some("rescale") => *p = surface.rescale_param(),
            Some("return_mask") => *p = return_mask_param(),
            _ => {}
        }
    }
    params
}

fn common_band_render_params() -> Vec<Value> {
    declared(
        ps(&[
            P::Arr("bidx", "integer", "1-based band indexes"),
            P::Str("expression", "Band math expression (e.g. (b1-b2)/(b1+b2))"),
            P::Str("nodata", "Override internal nodata value (number or 'nan')"),
            P::Bool("unscale", "Apply dataset internal scale/offset"),
            P::Str("resampling", ""),
            P::Str("reproject", "Warp resampling method"),
            P::Arr("rescale", "string", ""),
            P::Str("color_formula", "rio-color formula (e.g. Gamma RGB 1.5)"),
            P::Str("colormap_name", "Named rio-tiler colormap"),
            P::Str(
                "colormap",
                "JSON-encoded custom discrete or interval colormap",
            ),
            P::Str("colormap_type", "Colormap type (explicit or linear)"),
            P::Str(
                "colormap_space",
                "Interpolation space for linear colormaps (srgb or oklab)",
            ),
            P::Bool("return_mask", ""),
            P::Str(
                "algorithm",
                "Raster or vector algorithm (hillshade, multidirectional_hillshade, shaded_relief, slope, aspect, curvature, tri, roughness, tpi, svf, openness, shadows, contours, isobands, polygonize, terrarium, terrainrgb, normalizedIndex, lee, gamma_map, refined_lee, lupton_rgb, pansharpen, ...; /cog, /stac, /zarr tiles and /zarr/bbox only: divergence, vorticity, shear_strain, wind_png, wind_barbs, quiver)",
            ),
            P::Str("algorithm_params", "JSON-encoded algorithm parameters"),
            P::Str(
                "complex_mode",
                "Complex SAR projection (amplitude, intensity, db, phase, real, imag, coherence)",
            ),
            P::Str(
                "tiff_compression",
                "GeoTIFF compression codec (none, deflate, zlib, zstd)",
            ),
            P::Str(
                "tiff_predictor",
                "TIFF differencing predictor (auto, 1/none, 2/horizontal, 3/floating_point)",
            ),
            P::Bool(
                "tiff_tiled",
                "Emit Cloud-Optimized tiled GeoTIFF (256x256 default tile size)",
            ),
            P::Int(
                "tiff_tile_size",
                "COG tile width/height in pixels (multiple of 16 in 16..=4096; implies tiff_tiled=true)",
            ),
            P::Bool(
                "tiff_overviews",
                "Include 2x downsampled overview IFDs in coarsest-to-finest COG order",
            ),
        ]),
        ParamSurface::Raster,
    )
}

fn stac_asset_params() -> Vec<Value> {
    ps(&[
        P::Arr(
            "assets",
            "string",
            "STAC asset names (optionally with |bidx= or |expression=)",
        ),
        P::Bool(
            "asset_as_band",
            "Treat each asset as a single band in expressions",
        ),
        P::Arr("asset_bidx", "string", "Per-asset band index (asset|bidx)"),
        P::Arr(
            "asset_expression",
            "string",
            "Per-asset band expression (asset|expr)",
        ),
    ])
}

fn ortho_params() -> Vec<Value> {
    ps(&[
        P::Bool(
            "rpc",
            "Use RPC00B sensor model instead of GeoTransform/GCPs when both exist",
        ),
        P::Num(
            "rpc_height",
            "Constant ellipsoidal height in metres for RPC00B orthorectification (overrides RPC HEIGHT_OFF)",
        ),
        P::Str(
            "dem_url",
            "DEM COG/GeoTIFF URL for live per-pixel DEM-assisted RPC00B orthorectification",
        ),
        P::Num(
            "rpc_height_offset",
            "Additive elevation offset in metres applied to sampled DEM or constant height",
        ),
    ])
}

fn stats_params() -> Vec<Value> {
    ps(&[
        P::Bool("categorical", "Return categorical pixel counts"),
        P::Arr("c", "number", "Category values to count"),
        P::Arr("p", "number", "Percentiles to compute (0..100)"),
        P::Str(
            "histogram_bins",
            "Histogram bin count or comma-separated edges",
        ),
        P::Str("histogram_range", "Comma-separated min,max histogram range"),
        P::Int(
            "max_size",
            "Maximum image dimension for statistics sampling",
        ),
        P::Int("width", "Explicit output width"),
        P::Int("height", "Explicit output height"),
        P::Str("dst_crs", "Target CRS for statistics resampling"),
    ])
}

fn tms_tilejson_params() -> Vec<Value> {
    ps(&[
        P::Int("minzoom", "Override minimum zoom level"),
        P::Int("maxzoom", "Override maximum zoom level"),
        P::Str(
            "tile_format",
            "Tile output format (png, jpg, webp, avif, jxl, tif, npy, mvt, pbf, geojson)",
        ),
        P::Int("tile_scale", "Tile scale factor (1..4)"),
        P::Int("tilesize", "Tile pixel dimension"),
        P::Buffer,
        P::Int(
            "padding",
            "Accepted (0..=64) for TiTiler compatibility (no-op; ignored)",
        ),
    ])
}

fn wmts_params() -> Vec<Value> {
    ps(&[
        P::Int("minzoom", "Override minimum zoom level"),
        P::Int("maxzoom", "Override maximum zoom level"),
        P::Arr("zooms", "string", "Per-TMS zoom overrides"),
        P::Str(
            "tile_format",
            "Tile image format (png, jpg, webp, avif, jxl, tif)",
        ),
        P::Int("tile_scale", "Tile scale factor (1..4)"),
        P::Buffer,
        P::Int(
            "padding",
            "Accepted (0..=64) for TiTiler compatibility (no-op; ignored)",
        ),
        P::Bool("use_epsg", "Emit EPSG:<code> instead of OGC URI"),
    ])
}

fn tile_xyz_path(tms_desc: Option<&str>) -> Vec<Value> {
    let mut v = Vec::new();
    if let Some(d) = tms_desc {
        v.push(P::Path("tileMatrixSetId", "string", d).to_json());
    }
    v.extend(ps(&[
        P::Path("z", "integer", "Tile zoom level"),
        P::Path("x", "integer", "Tile column"),
        P::Path("y", "integer", "Tile row"),
    ]));
    v
}

fn bbox_path() -> Vec<Value> {
    ps(&[
        P::Path("minx", "number", "Minimum X"),
        P::Path("miny", "number", "Minimum Y"),
        P::Path("maxx", "number", "Maximum X"),
        P::Path("maxy", "number", "Maximum Y"),
    ])
}

struct TileVariantSpec<'a> {
    base_path: &'a str,
    tag: &'a str,
    verb_label: &'a str,
    path_base: &'a [Value],
    query: &'a [Value],
    fmt_override_desc: &'a str,
    fmt_path_desc: &'a str,
}

fn add_tile_variants(paths: &mut Map<String, Value>, spec: &TileVariantSpec<'_>) {
    let TileVariantSpec {
        base_path,
        tag,
        verb_label,
        path_base,
        query,
        fmt_override_desc,
        fmt_path_desc,
    } = *spec;
    let scale_p = [P::Path("scale", "integer", "Tile scale factor (1..4)").to_json()];
    let fmt_q = [P::Str("format", fmt_override_desc).to_json()];
    let fmt_p = [P::Path("format", "string", fmt_path_desc).to_json()];
    get(
        paths,
        base_path,
        tag,
        format!("{verb_label} tile (auto format)"),
        concat(&[path_base, query, &fmt_q]),
        "image/png",
    );
    get(
        paths,
        format!("{base_path}.{{format}}"),
        tag,
        format!("{verb_label} tile"),
        concat(&[path_base, &fmt_p, query]),
        "image/png",
    );
    get(
        paths,
        format!("{base_path}@{{scale}}x"),
        tag,
        format!("{verb_label} scaled tile (auto format)"),
        concat(&[path_base, &scale_p, query, &fmt_q]),
        "image/png",
    );
    get(
        paths,
        format!("{base_path}@{{scale}}x.{{format}}"),
        tag,
        format!("{verb_label} scaled tile"),
        concat(&[path_base, &scale_p, &fmt_p, query]),
        "image/png",
    );
}

fn add_tilejson_map_wmts(
    paths: &mut Map<String, Value>,
    prefix: &str,
    tag: &str,
    tms_desc: &str,
    wmts_root_suffix: &str,
    tj_q: &[Value],
    wmts_q: &[Value],
) {
    let tms_p = [P::Path("tileMatrixSetId", "string", tms_desc).to_json()];
    get(
        paths,
        format!("{prefix}/{{tileMatrixSetId}}/tilejson.json"),
        tag,
        format!("{tag} TileJSON 3.0"),
        concat(&[&tms_p, tj_q]),
        "application/json",
    );
    get(
        paths,
        format!("{prefix}/tilejson.json"),
        tag,
        format!("{tag} TileJSON 3.0 (WebMercatorQuad)"),
        tj_q.to_vec(),
        "application/json",
    );
    get(
        paths,
        format!("{prefix}/{{tileMatrixSetId}}/map.html"),
        tag,
        format!("{tag} interactive map viewer"),
        concat(&[&tms_p, tj_q]),
        "text/html",
    );
    get(
        paths,
        format!("{prefix}/map.html"),
        tag,
        format!("{tag} interactive map viewer (WebMercatorQuad)"),
        tj_q.to_vec(),
        "text/html",
    );
    get(
        paths,
        format!("{prefix}/WMTSCapabilities.xml"),
        tag,
        format!("{tag} OGC WMTS Capabilities ({wmts_root_suffix})"),
        wmts_q.to_vec(),
        "application/xml",
    );
    get(
        paths,
        format!("{prefix}/{{tileMatrixSetId}}/WMTSCapabilities.xml"),
        tag,
        format!("{tag} OGC WMTS Capabilities"),
        concat(&[&tms_p, wmts_q]),
        "application/xml",
    );
}

/// The WMS protocol parameters every `{prefix}/wms` route takes.
fn wms_params() -> Vec<Value> {
    ps(&[
        P::ReqStr(
            "REQUEST",
            "WMS request type (GetCapabilities, GetMap or GetFeatureInfo)",
        ),
        P::Str("SERVICE", "WMS; required by GetCapabilities"),
        P::Str(
            "VERSION",
            "WMS version (1.3.0 or 1.1.1); required by GetMap and GetFeatureInfo",
        ),
        P::Str(
            "LAYERS",
            "Layers for GetMap (required): the one layer, named in the capabilities",
        ),
        P::Str(
            "STYLES",
            "Styles for GetMap (required); empty for the default style, the only one",
        ),
        P::Str(
            "CRS",
            "CRS for a 1.3.0 GetMap (required): one the layer lists, which are CRS:84, EPSG:4326, EPSG:3857, the dataset's own (COG) and those of the TileMatrixSets; EPSG:4326, EPSG:3035, EPSG:5482 and EPSG:2193 take BBOX northing or latitude first",
        ),
        P::Str(
            "SRS",
            "SRS for a 1.1.1 GetMap (required): one the layer lists, which are EPSG:4326, EPSG:3857, the dataset's own and those of the TileMatrixSets",
        ),
        P::Str(
            "BBOX",
            "Bounding box for GetMap (required): minx,miny,maxx,maxy in the axis order of the CRS; where it lies outside the layer the map is blank",
        ),
        P::Int("WIDTH", "Output image width for GetMap (required; 1..4096)"),
        P::Int(
            "HEIGHT",
            "Output image height for GetMap (required; 1..4096)",
        ),
        P::Str(
            "FORMAT",
            "Output format for GetMap (required: image/png, image/jpeg, image/webp, image/avif, image/jxl, image/tiff); for a 1.3.0 GetCapabilities, text/xml or application/xml",
        ),
        P::Str(
            "TRANSPARENT",
            "TRUE or FALSE (default FALSE): whether pixels without data are transparent, in the formats that can be",
        ),
        P::Str(
            "BGCOLOR",
            "Background of an opaque map as 0xRRGGBB (default 0xFFFFFF)",
        ),
        P::Str(
            "QUERY_LAYERS",
            "Layers for GetFeatureInfo (required): the one layer",
        ),
        P::Str(
            "INFO_FORMAT",
            "Format of a GetFeatureInfo answer: text/html, text/plain, application/json or application/geo+json (required in 1.3.0)",
        ),
        P::Int(
            "I",
            "Pixel column of a 1.3.0 GetFeatureInfo (required; 0..WIDTH-1)",
        ),
        P::Int(
            "J",
            "Pixel row of a 1.3.0 GetFeatureInfo (required; 0..HEIGHT-1)",
        ),
        P::Int(
            "X",
            "Pixel column of a 1.1.1 GetFeatureInfo (required; 0..WIDTH-1)",
        ),
        P::Int(
            "Y",
            "Pixel row of a 1.1.1 GetFeatureInfo (required; 0..HEIGHT-1)",
        ),
        P::Int(
            "FEATURE_COUNT",
            "Accepted for GetFeatureInfo; the layer has one value set per point",
        ),
    ])
}

#[derive(Clone, Copy)]
struct FamilyCaps {
    assets: bool,
    mosaic: bool,
    viewer: bool,
    ogc_maps: bool,
    requires_url: bool,
    catalog_filters: bool,
}

fn add_family_routes(
    paths: &mut Map<String, Value>,
    prefix: &str,
    tag: &str,
    url_desc: &str,
    caps: FamilyCaps,
) {
    let has_name = prefix.contains("{name}");
    let url_p = P::ReqStr("url", url_desc).to_json();
    let name_p = P::Path("name", "string", "Registered mosaic catalog name").to_json();
    let supports_ortho = matches!(prefix, "/cog" | "/stac");
    let render = declared(
        common_band_render_params(),
        if caps.mosaic {
            ParamSurface::NumericRaster
        } else {
            ParamSurface::Raster
        },
    );

    let mut extra = Vec::new();
    if has_name {
        extra.push(name_p.clone());
    }
    if caps.requires_url {
        extra.push(url_p.clone());
    }
    if caps.assets {
        extra.extend(stac_asset_params());
    }
    if supports_ortho {
        extra.extend(ortho_params());
    }
    if caps.catalog_filters {
        extra.extend(ps(&[
            P::Str(
                "datetime",
                "RFC 3339 timestamp or start/end interval filter",
            ),
            P::Str("collections", "Comma-separated STAC collection IDs"),
            P::Str("filter", "CQL2 predicate filter (cql2-text or cql2-json)"),
            P::Str(
                "filter-lang",
                "CQL2 filter language ('cql2-text' or 'cql2-json')",
            ),
            P::Int("scan_limit", "Maximum matching scenes to scan per query"),
            P::Bool(
                "sort_by_datetime",
                "Sort scenes newest-first before compositing",
            ),
        ]));
    }
    if caps.mosaic {
        extra.extend(ps(&[
            P::Str("pixel_selection", "Mosaic pixel selection method (first, highest, lowest, mean, median, stdev, lastbandlow, lastbandhigh, count, iqr, medoid, quality_high, quality_low, p10..p90, p<N>, percentile_<N>)"),
            P::Str("quality_expr", "Scalar band-math quality score expression evaluated per scene for pixel_selection=quality_high or quality_low"),
            P::Str("datetime_a", "Epoch t1 ISO-8601/RFC3339 instant or interval for dual/multi-window mosaic differencing"),
            P::Str("datetime_b", "Epoch t2 ISO-8601/RFC3339 instant or interval for dual/multi-window mosaic differencing"),
            P::Str("datetime_c", "Optional epoch t3 ISO-8601/RFC3339 instant or interval (max 4 windows)"),
            P::Str("datetime_d", "Optional epoch t4 ISO-8601/RFC3339 instant or interval (max 4 windows)"),
            P::Str("pixel_selection_a", "Override pixel_selection for epoch window t1"),
            P::Str("pixel_selection_b", "Override pixel_selection for epoch window t2"),
            P::Str("pixel_selection_c", "Override pixel_selection for epoch window t3"),
            P::Str("pixel_selection_d", "Override pixel_selection for epoch window t4"),
        ]));
    }
    if prefix == "/zarr" {
        extra.extend(zarr_extra_params());
    }
    let extra_render = concat(&[&extra, &render]);

    // Info / Bounds / Viewer
    let crs_bounds = [P::Str("crs", "Target CRS for bounds").to_json()];
    get(
        paths,
        format!("{prefix}/info"),
        tag,
        format!("{tag} metadata"),
        extra.clone(),
        "application/json",
    );
    get(
        paths,
        format!("{prefix}/info.geojson"),
        tag,
        format!("{tag} GeoJSON metadata"),
        concat(&[&extra, &crs_bounds]),
        "application/geo+json",
    );
    let mut bp = Vec::new();
    if has_name {
        bp.push(name_p.clone());
    }
    if caps.requires_url {
        bp.push(url_p);
    }
    if supports_ortho {
        bp.extend(ortho_params());
    }
    bp.extend(crs_bounds);
    get(
        paths,
        format!("{prefix}/bounds"),
        tag,
        format!("{tag} WGS84 bounds"),
        bp,
        "application/json",
    );
    if caps.viewer {
        let vp = if has_name { vec![name_p] } else { vec![] };
        get(
            paths,
            format!("{prefix}/viewer"),
            tag,
            format!("{tag} interactive viewer"),
            vp,
            "text/html",
        );
    }

    // OGC Tilesets
    let tp = concat(&[
        &extra,
        &ps(&[P::Str("crs", "Filter or target CRS"), F_JSON_HTML]),
    ]);
    get(
        paths,
        format!("{prefix}/tiles"),
        tag,
        format!("List {tag} tilesets"),
        tp.clone(),
        "application/json",
    );
    get(
        paths,
        format!("{prefix}/tiles/{{tileMatrixSetId}}"),
        tag,
        format!("{tag} tileset metadata"),
        concat(&[
            &[P::Path("tileMatrixSetId", "string", TMS_DESC).to_json()],
            &tp,
            &ps(&[
                P::Int("minzoom", "Override minimum zoom"),
                P::Int("maxzoom", "Override maximum zoom"),
            ]),
        ]),
        "application/json",
    );

    // Tiles (4 TiTiler variants)
    let mut tile_q = concat(&[
        &extra_render,
        &ps(&[
            P::Int("tilesize", "Tile pixel dimension"),
            P::Buffer,
            P::Int(
                "padding",
                "Accepted (0..=64) for TiTiler compatibility (no-op; ignored)",
            ),
        ]),
    ]);
    let bivariate = if prefix == "/cog" {
        ps(&[P::Str(
            "colormap_2d",
            "Built-in 2D colormap for two-channel images (see /colorMaps2d)",
        )])
    } else {
        Vec::new()
    };
    tile_q.extend_from_slice(&bivariate);
    if prefix == "/cog" {
        tile_q.push(P::Str("vertical_datum", "Refer DEM heights to egm2008, egm96, geoid18 or ellipsoid (from the dataset's VerticalCSTypeGeoKey, else ellipsoidal; in its vertical units and band scale): one url, one elevation band (bidx on multi-band files), no expression; terrarium/terrainrgb .png, raw .tif/.npy tiles and /cog/point only. GEOID18 converts only NAD83(2011)/NAVD88 heights").to_json());
    }
    if prefix == "/zarr" {
        tile_q.push(ZARR_VARIABLES.to_json());
    }
    if matches!(prefix, "/cog" | "/stac" | "/zarr") {
        tile_q.push(P::Str("uv_frame", "Frame of (U, V) for the vector-field algorithms divergence, vorticity, shear_strain, wind_png, wind_barbs, quiver: auto (grid on projected CRSes), earth, or grid").to_json());
    }
    if caps.mosaic {
        tile_q.push(P::Str("output_dtype", "Fixed sample dtype for numeric NPY or GeoTIFF tiles, for example float64. Defaults to the mosaic declaration or per-tile inference.").to_json());
    }
    add_tile_variants(
        paths,
        &TileVariantSpec {
            base_path: &format!("{prefix}/tiles/{{tileMatrixSetId}}/{{z}}/{{x}}/{{y}}"),
            tag,
            verb_label: &format!("Render {tag}"),
            path_base: &tile_xyz_path(Some(TMS_DESC)),
            query: &tile_q,
            fmt_override_desc: "Output image format override (png, jpg, webp, avif, jxl, tif, npy, auto)",
            fmt_path_desc: "Output image format (png, jpg, webp, avif, jxl, tif, npy)",
        },
    );

    // TileJSON, map.html, WMTSCapabilities.xml
    let tj_q = concat(&[&extra_render, &tms_tilejson_params()]);
    let wmts_q = concat(&[&extra_render, &wmts_params()]);
    add_tilejson_map_wmts(paths, prefix, tag, TMS_DESC, "all TMS", &tj_q, &wmts_q);
    let wms_summary =
        format!("{tag} OGC WMS 1.1.1 / 1.3.0 (GetCapabilities, GetMap & GetFeatureInfo)");
    let mut wms_q = concat(&[&extra_render, &wms_params()]);
    if prefix == "/zarr" {
        wms_q.extend(ps(&[
            P::Str("TIME", "One value of the time dimension, as sel=time=<value> (an interval is an InvalidDimensionValue report)"),
            P::Str("ELEVATION", "One value of the vertical dimension, as sel=<elevation_dim>=<value>"),
            P::Str("time_dim", "Dimension TIME selects (default time)"),
            P::Str("elevation_dim", "Dimension ELEVATION selects (default elevation)"),
        ]));
    }
    get(
        paths,
        format!("{prefix}/wms"),
        tag,
        wms_summary,
        wms_q,
        "image/png",
    );
    if matches!(prefix, "/cog" | "/zarr") {
        let mut cov_q = concat(&[
            &extra_render,
            &ps(&[
                P::Str(
                    "subset",
                    "OGC API - Coverages subset: x(min:max),y(min:max) (or Lon/Lat) in CRS84 or subset-crs; on Zarr, another axis such as time(\"2024-01-01\") selects one slice",
                ),
                P::Str(
                    "bbox",
                    "Bounding box minx,miny,maxx,maxy (CRS84 or bbox-crs)",
                ),
                P::Str("subset-crs", "CRS of subset coordinates (default CRS84)"),
                P::Str("bbox-crs", "CRS of bbox coordinates (default CRS84)"),
                P::Str(
                    "f",
                    "Output format: tif (default), png or npy; else from Accept",
                ),
            ]),
        ]);
        cov_q.retain(|p| p["name"] != "format");
        get(
            paths,
            format!("{prefix}/coverage"),
            tag,
            format!("{tag} OGC API - Coverages 2-D coverage (GeoTIFF, PNG or NPY)"),
            cov_q,
            "image/tiff",
        );
    }
    if prefix == "/cog" {
        let url_only = ps(&[P::ReqStr("url", url_desc)]);
        get(
            paths,
            "/cog/coverage/domainset",
            tag,
            "COG OGC API - Coverages domain set (CRS84 grid)",
            url_only.clone(),
            "application/json",
        );
        get(
            paths,
            "/cog/coverage/rangetype",
            tag,
            "COG OGC API - Coverages range type (one field per band)",
            url_only,
            "application/json",
        );
    }

    // Point
    let point_vd = if prefix == "/cog" {
        ps(&[P::Str(
            "vertical_datum",
            "Refer DEM heights to egm2008, egm96, geoid18 or ellipsoid (from the dataset's VerticalCSTypeGeoKey, else ellipsoidal; in its vertical units and band scale): one url, one elevation band (bidx on multi-band files), no expression; terrarium/terrainrgb .png, raw .tif/.npy tiles and /cog/point only. GEOID18 converts only NAD83(2011)/NAVD88 heights",
        )])
    } else {
        Vec::new()
    };
    get(
        paths,
        format!("{prefix}/point/{{lon}},{{lat}}"),
        tag,
        format!("Sample {tag} pixel values at point"),
        concat(&[
            &ps(&[
                P::Path("lon", "number", "Longitude or X coordinate"),
                P::Path("lat", "number", "Latitude or Y coordinate"),
            ]),
            &extra,
            &point_vd,
            &declared(
                ps(&[
                    P::Arr("bidx", "integer", "1-based band indexes"),
                    P::Str("expression", "Band math expression"),
                    P::Str("nodata", "Override nodata value"),
                    P::Bool("unscale", "Apply dataset scale/offset"),
                    P::Str("resampling", ""),
                    P::Str("reproject", "Warp resampling method"),
                    P::Str(
                        "coord_crs",
                        "CRS of lon,lat coordinates (default EPSG:4326)",
                    ),
                ]),
                ParamSurface::Raster,
            ),
        ]),
        "application/json",
    );

    // BBox & Feature crops
    let crop_dims_sized = ps(&[
        P::Str("dst_crs", "Output image CRS"),
        P::Int("max_size", "Maximum output dimension"),
    ]);
    let crop_dims = concat(&[
        &crop_dims_sized,
        &ps(&[
            P::Int("width", "Explicit output width"),
            P::Int("height", "Explicit output height"),
        ]),
    ]);
    let mut bbox_q_base = concat(&[
        &bivariate,
        &extra_render,
        &[P::Str("coord_crs", "CRS of bbox coordinates (default EPSG:4326)").to_json()],
    ]);
    if prefix == "/zarr" {
        bbox_q_base.push(ZARR_VARIABLES.to_json());
        bbox_q_base.push(P::Str("uv_frame", "Frame of (U, V) for the vector-field algorithms: auto (grid on projected CRSes), earth, or grid").to_json());
    }
    let bbox_q = concat(&[&bbox_q_base, &crop_dims]);
    let bbox_q_sized = concat(&[&bbox_q_base, &crop_dims_sized]);
    let bp_xy = bbox_path();
    let fmt_img = [P::Path("format", "string", "Output image format").to_json()];
    get(
        paths,
        format!("{prefix}/bbox/{{minx}},{{miny}},{{maxx}},{{maxy}}.{{format}}"),
        tag,
        format!("Render {tag} bounding-box crop"),
        concat(&[&bp_xy, &fmt_img, &bbox_q]),
        "image/png",
    );
    get(
        paths,
        format!(
            "{prefix}/bbox/{{minx}},{{miny}},{{maxx}},{{maxy}}/{{width}}x{{height}}.{{format}}"
        ),
        tag,
        format!("Render sized {tag} bounding-box crop"),
        concat(&[
            &bp_xy,
            &ps(&[
                P::Path("width", "integer", "Output width"),
                P::Path("height", "integer", "Output height"),
            ]),
            &fmt_img,
            &bbox_q_sized,
        ]),
        "image/png",
    );

    let feat_q_base = concat(&[
        &extra_render,
        &[P::Str("coord_crs", "CRS of incoming GeoJSON geometry").to_json()],
    ]);
    let feat_q = concat(&[&feat_q_base, &crop_dims]);
    let feat_q_sized = concat(&[&feat_q_base, &crop_dims_sized]);
    post(
        paths,
        format!("{prefix}/feature"),
        tag,
        format!("Render {tag} GeoJSON feature crop (auto format)"),
        concat(&[
            &feat_q,
            &[P::Str("format", "Output image format override").to_json()],
        ]),
        GEOJSON_REF,
        "image/png",
    );
    post(
        paths,
        format!("{prefix}/feature.{{format}}"),
        tag,
        format!("Render {tag} GeoJSON feature crop"),
        concat(&[&fmt_img, &feat_q]),
        GEOJSON_REF,
        "image/png",
    );
    post(
        paths,
        format!("{prefix}/feature/{{width}}x{{height}}.{{format}}"),
        tag,
        format!("Render sized {tag} GeoJSON feature crop"),
        concat(&[
            &ps(&[
                P::Path("width", "integer", "Output width"),
                P::Path("height", "integer", "Output height"),
            ]),
            &fmt_img,
            &feat_q_sized,
        ]),
        GEOJSON_REF,
        "image/png",
    );

    // Statistics, Batch Points & Transect Profile
    let mut sp = concat(&[&extra_render, &stats_params()]);
    let (zones_label, sp_extra) = if caps.mosaic {
        (
            "FlatGeobuf",
            ps(&[
                P::Str(
                    "coord_crs",
                    "CRS of incoming GeoJSON or external FlatGeobuf zones geometry (overrides FlatGeobuf header CRS)",
                ),
                P::Bool(
                    "area_weighted",
                    "Weight statistics by exact WGS84 ellipsoidal pixel ground area (default true; pass area_weighted=false for unweighted CRS-plane TiTiler parity)",
                ),
                P::Str(
                    "zones_url",
                    "Cloud-native FlatGeobuf (.fgb) vector zones URL read via HTTP/S3/GCS/Azure/file range requests with R-tree bbox pruning (.parquet returns 501 Not Implemented until GeoParquet lands)",
                ),
                P::Str(
                    "id_field",
                    "Zone property attribute promoted to feature id when reading zones_url (400 if absent from schema)",
                ),
                P::Bool(
                    "return_geometry",
                    "Include feature geometries in GeoJSON FeatureCollection / NDJSON statistics responses (default true; pass false for geometry-free lightweight responses)",
                ),
                P::Str(
                    "f",
                    "Optional response format override ('ndjson' for application/x-ndjson streaming, or use Accept: application/x-ndjson)",
                ),
            ]),
        )
    } else {
        (
            "FlatGeobuf/GeoParquet",
            ps(&[
                P::Str(
                    "coord_crs",
                    "CRS of incoming GeoJSON or external FlatGeobuf/GeoParquet zones geometry (overrides header / 'geo' CRS metadata)",
                ),
                P::Bool(
                    "area_weighted",
                    "Weight statistics by exact WGS84 ellipsoidal pixel ground area (default true; pass area_weighted=false for unweighted CRS-plane TiTiler parity)",
                ),
                P::Str(
                    "zones_url",
                    "Cloud-native FlatGeobuf (.fgb) or GeoParquet (.parquet / .geoparquet) vector zones URL read via HTTP/S3/GCS/Azure/file range requests with R-tree / RowGroup bbox pruning (native GeoArrow geometry encodings return 501 Not Implemented)",
                ),
                P::Str(
                    "id_field",
                    "Zone property attribute promoted to feature id when reading zones_url (400 if absent from schema)",
                ),
                P::Str(
                    "columns",
                    "Comma-separated zone attribute columns to project from zones_url (by default projects flat scalar columns; nested LIST/MAP columns are skipped unless requested)",
                ),
                P::Str(
                    "bbox",
                    "Optional spatial filter bbox (minx,miny,maxx,maxy) intersected with dataset bounds when pruning zones_url",
                ),
                P::Str("bbox_crs", "CRS of optional ?bbox= filter (default WGS84)"),
                P::Bool(
                    "return_geometry",
                    "Include feature geometries in GeoJSON FeatureCollection / NDJSON statistics responses (default true; pass false for geometry-free lightweight responses)",
                ),
                P::Str(
                    "f",
                    "Optional response format override ('ndjson' for application/x-ndjson streaming, or use Accept: application/x-ndjson)",
                ),
            ]),
        )
    };
    sp.extend(sp_extra);
    let post_sp = concat(&[
        &sp,
        &ps(&[
            P::Int(
                "cover_scale",
                "Accepted for TiTiler compatibility (no-op; exact analytical coverage needs no supersampling)",
            ),
            P::Bool(
                "all_touched",
                "Accepted for TiTiler compatibility (no-op; exact analytical sub-pixel coverage already includes every touched pixel without binary overcounting)",
            ),
        ]),
    ]);
    paths.insert(format!("{prefix}/statistics"), json!({
        "get": op(tag, &format!("{tag} raster statistics (supports ?zones_url= {zones_label} & Accept: application/x-ndjson)"), sp, "application/json"),
        "post": post_op(tag, &format!("Polygon-clipped {tag} statistics (GeoJSON body or ?zones_url= {zones_label}; supports Accept: application/x-ndjson)"), post_sp, GEOJSON_REF, "application/geo+json")
    }));

    let pts_expr_desc = if caps.mosaic {
        "Band math expression(s) or spectral preset(s) separated by ';'"
    } else {
        "Band math expression(s) separated by ';'"
    };
    let pts_p = concat(&[
        &extra,
        &ps(&[
            P::Str("bidx", "Comma-separated 1-based band indices"),
            P::Str("expression", pts_expr_desc),
            P::Str(
                "coord_crs",
                "CRS of incoming coordinates (default WGS84; legacy GeoJSON 'crs' also supported)",
            ),
            P::Str("resampling", ""),
            P::Bool("unscale", "Apply TIFF/Zarr scale & offset"),
            P::Str("nodata", "Override nodata sentinel"),
        ]),
    ]);
    post(
        paths,
        format!("{prefix}/points"),
        tag,
        format!(
            "Morton-ordered batch multi-point sampling on {tag} (up to COGZILLA_MAX_BATCH_POINTS coordinates)"
        ),
        declared(pts_p.clone(), ParamSurface::Point),
        GEOJSON_REF,
        "application/json",
    );
    post(
        paths,
        format!("{prefix}/profile"),
        tag,
        format!(
            "Geodesic elevation/band transect profile along LineString or MultiLineString on {tag}"
        ),
        declared(
            concat(&[
                &pts_p,
                &ps(&[
                    P::Int(
                        "samples",
                        "Uniform geodesic sample count (2..=4096, default 256)",
                    ),
                    P::Str(
                        "step_m",
                        "Fixed geodesic sample interval in metres (capped at 10,000 samples; always includes final endpoint)",
                    ),
                    P::Str(
                        "mode",
                        "Set to 'native' to emit exact native grid cell intersections along the transect",
                    ),
                ]),
            ]),
            ParamSurface::Profile,
        ),
        GEOJSON_REF,
        "application/json",
    );

    // Preview + OGC Maps + Contours (COG, STAC & Zarr)
    if !caps.mosaic {
        let prev_q_sized = concat(&[
            &bivariate,
            &extra_render,
            &ps(&[
                P::Int("max_size", "Maximum preview dimension"),
                P::Str("dst_crs", "Target CRS for preview"),
            ]),
        ]);
        let prev_q = concat(&[
            &prev_q_sized,
            &ps(&[
                P::Int("width", "Explicit preview width"),
                P::Int("height", "Explicit preview height"),
            ]),
        ]);
        get(
            paths,
            format!("{prefix}/preview"),
            tag,
            format!("Render {tag} preview (auto format)"),
            concat(&[
                &prev_q,
                &[P::Str("format", "Output image format override").to_json()],
            ]),
            "image/png",
        );
        get(
            paths,
            format!("{prefix}/preview.{{format}}"),
            tag,
            format!("Render {tag} preview"),
            concat(&[&fmt_img, &prev_q]),
            "image/png",
        );
        get(
            paths,
            format!("{prefix}/preview/{{width}}x{{height}}.{{format}}"),
            tag,
            format!("Render sized {tag} preview"),
            concat(&[
                &ps(&[
                    P::Path("width", "integer", "Preview width"),
                    P::Path("height", "integer", "Preview height"),
                ]),
                &fmt_img,
                &prev_q_sized,
            ]),
            "image/png",
        );

        if caps.ogc_maps {
            get(
                paths,
                format!("{prefix}/map"),
                tag,
                format!("{tag} OGC API Maps"),
                concat(&[
                    &extra_render,
                    &ps(&[
                        P::Str("bbox", "Bounding box minx,miny,maxx,maxy"),
                        P::Str("bbox-crs", "CRS of bbox parameter"),
                        P::Str("crs", "Output map CRS"),
                        P::Int("width", "Output image width in pixels"),
                        P::Int("height", "Output image height in pixels"),
                        P::Int("max_size", "Maximum output dimension"),
                        P::Str(
                            "f",
                            "Output image format (png, jpeg, webp, avif, jxl, tif, npy)",
                        ),
                    ]),
                ]),
                "image/png",
            );
        }

        get(
            paths,
            format!("{prefix}/contours"),
            tag,
            format!(
                "Pure-Rust vector contours, filled isobands, or discrete polygonize (GeoJSON or MVT) on {tag}"
            ),
            declared(
                concat(&[
                    &extra_render,
                    &ps(&[
                        P::Str(
                            "bbox",
                            "Optional bounding box `minx,miny,maxx,maxy` (defaults to full dataset bounds)",
                        ),
                        P::Str("coord_crs", "CRS of `bbox` coordinates (default WGS84)"),
                        P::Str(
                            "dst_crs",
                            "Output GeoJSON coordinate CRS (default EPSG:4326 per RFC 7946)",
                        ),
                        P::Str(
                            "format",
                            "Output vector format (geojson, mvt, or pbf; default geojson)",
                        ),
                        P::Int(
                            "max_size",
                            "Maximum grid dimension for vector extraction (default 512)",
                        ),
                        P::Int("width", "Explicit vector sampling grid width (>= 2)"),
                        P::Int("height", "Explicit vector sampling grid height (>= 2)"),
                        P::Str(
                            "increment",
                            "Contour/isoband elevation interval (> 0; supports fractional floats; active levels capped at 256)",
                        ),
                        P::Str(
                            "minz",
                            "Minimum contour/isoband elevation (clamped to dataset range)",
                        ),
                        P::Str(
                            "maxz",
                            "Maximum contour/isoband elevation (clamped to dataset range)",
                        ),
                    ]),
                ]),
                ParamSurface::Vector,
            ),
            "application/geo+json",
        );
    }
}

fn add_mosaic_asset_routes(
    paths: &mut Map<String, Value>,
    prefix: &str,
    tag: &str,
    path_prefix_params: &[Value],
    query_params: &[Value],
) {
    let coord_crs = [P::Str("coord_crs", "CRS of lon,lat coordinates").to_json()];
    let bbox_crs = [P::Str("coord_crs", "CRS of bbox coordinates").to_json()];
    get(
        paths,
        format!("{prefix}/tiles/{{tileMatrixSetId}}/{{z}}/{{x}}/{{y}}/assets"),
        tag,
        "List mosaic assets intersecting a tile",
        concat(&[
            path_prefix_params,
            &tile_xyz_path(Some(TMS_DESC)),
            query_params,
        ]),
        "application/json",
    );
    get(
        paths,
        format!("{prefix}/point/{{lon}},{{lat}}/assets"),
        tag,
        "List mosaic assets intersecting a point",
        concat(&[
            path_prefix_params,
            &ps(&[
                P::Path("lon", "number", "Longitude or X coordinate"),
                P::Path("lat", "number", "Latitude or Y coordinate"),
            ]),
            &coord_crs,
            query_params,
        ]),
        "application/json",
    );
    get(
        paths,
        format!("{prefix}/bbox/{{minx}},{{miny}},{{maxx}},{{maxy}}/assets"),
        tag,
        "List mosaic assets intersecting a bounding box",
        concat(&[path_prefix_params, &bbox_path(), &bbox_crs, query_params]),
        "application/json",
    );
}

fn add_pmtiles_routes(paths: &mut Map<String, Value>) {
    let tag = "PMTiles";
    let base = ps(&[
        P::ReqStr("url", "PMTiles v3 archive path or HTTP/S3/GCS/Azure URL"),
        P::Str(
            "terrain_encoding",
            "Terrain elevation encoding override (terrarium or terrainrgb)",
        ),
    ]);
    let crs_p = [P::Str("crs", "Target CRS for bounds").to_json()];
    get(
        paths,
        "/pmtiles/info",
        tag,
        "PMTiles archive header, metadata & capabilities",
        base.clone(),
        "application/json",
    );
    get(
        paths,
        "/pmtiles/info.geojson",
        tag,
        "PMTiles GeoJSON metadata",
        concat(&[&base, &crs_p]),
        "application/geo+json",
    );
    get(
        paths,
        "/pmtiles/bounds",
        tag,
        "PMTiles bounds",
        concat(&[&base[..1], &crs_p]),
        "application/json",
    );

    let base_render = concat(&[
        &base,
        &declared(common_band_render_params(), ParamSurface::NumericRaster),
    ]);
    let tile_q = concat(&[
        &base_render,
        &[P::Int("tilesize", "Output tile pixel dimension").to_json()],
    ]);
    for (tms_desc, tms_prefix) in [(None, ""), (Some(PMTILES_TMS_DESC), "/{tileMatrixSetId}")] {
        add_tile_variants(
            paths,
            &TileVariantSpec {
                base_path: &format!("/pmtiles/tiles{tms_prefix}/{{z}}/{{x}}/{{y}}"),
                tag,
                verb_label: "Serve or dynamically render PMTiles",
                path_base: &tile_xyz_path(tms_desc),
                query: &tile_q,
                fmt_override_desc: "Output tile format override (png, jpg, webp, avif, jxl, tif, npy, mvt, pbf)",
                fmt_path_desc: "Output tile format (png, jpg, webp, avif, jxl, tif, npy, mvt, pbf)",
            },
        );
    }

    let tj_q = concat(&[&base_render, &tms_tilejson_params()]);
    let wmts_q = concat(&[&base_render, &wmts_params()]);
    add_tilejson_map_wmts(
        paths,
        "/pmtiles",
        tag,
        PMTILES_TMS_DESC,
        "WebMercatorQuad",
        &tj_q,
        &wmts_q,
    );

    get(
        paths,
        "/pmtiles/point/{lon},{lat}",
        tag,
        "Sample elevation or raster pixel values at lon,lat from PMTiles",
        concat(&[
            &ps(&[
                P::Path("lon", "number", "Longitude or X coordinate"),
                P::Path("lat", "number", "Latitude or Y coordinate"),
            ]),
            &base,
            &ps(&[
                P::Int(
                    "z",
                    "Tile zoom level override (defaults to archive max_zoom)",
                ),
                P::Arr("bidx", "integer", "1-based band indexes"),
                P::Str("expression", "Band math expression"),
                P::Str("nodata", "Override nodata value"),
                P::Str(
                    "coord_crs",
                    "CRS of lon,lat coordinates (default EPSG:4326)",
                ),
            ]),
        ]),
        "application/json",
    );
}

/// The pgSTAC routes (`/searches`, `/collections/{collection_id}` and its items) as OpenAPI
/// path items: a path parameter for every `{template}` segment, the query parameters
/// titiler-pgstac documents for the route, which the handlers read, and the same responses
/// as every other family.
#[cfg(feature = "pgstac")]
pub(crate) fn pgstac_paths() -> Value {
    let pool = concat(&[
        &common_band_render_params(),
        &stac_asset_params(),
        &stats_params(),
        &tms_tilejson_params(),
        &wmts_params(),
        &ps(&[
            P::Int(
                "scan_limit",
                "Maximum number of items pgSTAC scans for one geometry (default 10000)",
            ),
            P::Int(
                "items_limit",
                "Maximum number of items returned for one geometry (default 100)",
            ),
            P::Int(
                "time_limit",
                "Maximum seconds pgSTAC spends on one geometry (default 5)",
            ),
            P::Bool(
                "exitwhenfull",
                "Stop scanning once the geometry is fully covered (default true)",
            ),
            P::Bool(
                "skipcovered",
                "Skip items fully covered by earlier ones (default true)",
            ),
            P::Str(
                "pixel_selection",
                "Mosaic pixel selection method (first, highest, lowest, mean, median, stdev, lastbandlow, lastbandhigh, count)",
            ),
            P::Str(
                "output_dtype",
                "Fixed sample dtype for numeric NPY or GeoTIFF tiles, for example float64. Defaults to the registered search declaration or per-tile inference.",
            ),
            P::Str("ids", "Comma-separated item IDs"),
            P::Str("bbox", "Bounding box filter minx,miny,maxx,maxy"),
            P::Str(
                "datetime",
                "RFC 3339 timestamp or start/end interval filter",
            ),
            P::Str("query", "JSON-encoded STAC API query extension filter"),
            P::Str("sortby", "Sort fields, each with an optional + or - prefix"),
            P::Str("filter", "CQL2 predicate filter (cql2-text or cql2-json)"),
            P::Str(
                "filter-lang",
                "CQL2 filter language ('cql2-text' or 'cql2-json')",
            ),
            P::Int("limit", "Maximum number of searches returned"),
            P::Int("offset", "Number of searches skipped"),
            P::Str(
                "coord_crs",
                "CRS of the input coordinates (default EPSG:4326)",
            ),
            P::Int(
                "cover_scale",
                "Accepted for TiTiler compatibility (no-op; exact analytical coverage needs no supersampling)",
            ),
            P::Str("format", "Output image format override"),
            P::Str("crs", "Filter or target CRS"),
            F_JSON_HTML,
        ]),
    ]);
    let pick = |names: &[&str]| -> Vec<Value> {
        names
            .iter()
            .map(|name| {
                pool.iter()
                    .find(|p| p["name"] == *name)
                    .unwrap_or_else(|| panic!("no pgSTAC parameter {name}"))
                    .clone()
            })
            .collect()
    };
    // Where the handlers answer 422 `missing` without `assets`, as titiler-pgstac does.
    let required_assets = {
        let mut param = pick(&["assets"]).remove(0);
        param["required"] = json!(true);
        param
    };
    const LIMITS: &[&str] = &[
        "scan_limit",
        "items_limit",
        "time_limit",
        "exitwhenfull",
        "skipcovered",
    ];
    const FILTERS: &[&str] = &[
        "ids",
        "bbox",
        "datetime",
        "query",
        "sortby",
        "filter",
        "filter-lang",
    ];
    const LAYER: &[&str] = &[
        "expression",
        "asset_as_band",
        "nodata",
        "unscale",
        "resampling",
        "reproject",
    ];
    const RENDER: &[&str] = &[
        "algorithm",
        "algorithm_params",
        "colormap_name",
        "colormap",
        "rescale",
        "color_formula",
        "return_mask",
    ];
    const STATS: &[&str] = &["categorical", "c", "p", "histogram_bins", "histogram_range"];
    const TILEJSON: &[&str] = &["tilesize", "tile_format", "minzoom", "maxzoom"];

    let mut paths = Map::new();
    for (path, method, summary) in crate::pgstac_http::item_meta::OPENAPI_ROUTES {
        let (tag, tail) = if let Some(tail) =
            path.strip_prefix("/collections/{collection_id}/items/{item_id}/")
        {
            ("pgSTAC Items", tail)
        } else if let Some(tail) = path.strip_prefix("/collections/{collection_id}/") {
            ("pgSTAC Collections", tail)
        } else {
            (
                "pgSTAC Searches",
                path.strip_prefix("/searches/{search_id}/").unwrap_or(path),
            )
        };
        let (item, collection) = (tag == "pgSTAC Items", tag == "pgSTAC Collections");
        let in_path = |name: &str| path.contains(&format!("{{{name}}}"));
        let mut params: Vec<Value> = path
            .split('{')
            .skip(1)
            .filter_map(|rest| rest.split_once('}'))
            .map(|(name, _)| {
                let (ty, desc) = match name {
                    "search_id" => ("string", "Registered pgSTAC search hash"),
                    "collection_id" => ("string", "STAC collection ID"),
                    "item_id" => ("string", "STAC item ID"),
                    "render_id" => ("string", "Render identifier"),
                    "tileMatrixSetId" => ("string", TMS_DESC),
                    "z" => ("integer", "Tile zoom level"),
                    "x" => ("integer", "Tile column"),
                    "y" => ("integer", "Tile row"),
                    "minx" => ("number", "Minimum X"),
                    "miny" => ("number", "Minimum Y"),
                    "maxx" => ("number", "Maximum X"),
                    "maxy" => ("number", "Maximum Y"),
                    "lon" => ("number", "Longitude or X coordinate"),
                    "lat" => ("number", "Latitude or Y coordinate"),
                    "width" => ("integer", "Output width"),
                    "height" => ("integer", "Output height"),
                    "format" => ("string", "Output image format"),
                    other => panic!("pgSTAC path parameter {other} in {path} is not described"),
                };
                P::Path(name, ty, desc).to_json()
            })
            .collect();

        // Which items a mosaic route draws from: a collection's routes take the item
        // filters, and the routes that read items take pgSTAC's scan limits.
        let source = |limits: bool| -> Vec<&'static str> {
            let mut names = Vec::new();
            if collection {
                names.extend(FILTERS);
            }
            if limits && !item {
                names.extend(LIMITS);
            }
            names
        };
        let size = |names: &mut Vec<&'static str>| {
            names.push("max_size");
            if !in_path("width") {
                names.extend(["height", "width"]);
            }
        };
        let selection: &[&'static str] = if item { &[] } else { &["pixel_selection"] };
        let (mut names, mut assets, mut content_type): (Vec<&'static str>, Option<bool>, &str) =
            (Vec::new(), None, "application/json");
        let image = |names: &mut Vec<&'static str>| {
            if !in_path("format") {
                names.push("format")
            }
        };
        match tail {
            "/searches/" | "/searches/list" => names.extend(["limit", "offset", "sortby"]),
            "/searches/register" | "assets" | "renders" | "renders/{render_id}" => {}
            "info" | "info.geojson" => {
                names.extend(source(false));
                if item {
                    assets = Some(true);
                }
                if tail == "info.geojson" {
                    names.push("crs");
                    content_type = "application/geo+json";
                }
            }
            "tiles" => {
                names.push("f");
                names.extend(source(false));
                names.push("crs");
            }
            "tiles/{tileMatrixSetId}" => {
                names.extend(["minzoom", "maxzoom", "f"]);
                names.extend(source(false));
            }
            "WMTSCapabilities.xml" => {
                names.extend(["tile_format", "use_epsg"]);
                names.extend(source(false));
                names.extend(["zooms", "buffer", "padding"]);
                names.extend(LAYER);
                names.extend(RENDER);
                (assets, content_type) = (Some(false), "application/xml");
            }
            "{tileMatrixSetId}/tilejson.json" | "{tileMatrixSetId}/map.html" => {
                names.extend(TILEJSON);
                names.extend(source(true));
                names.extend(LAYER);
                names.extend(selection);
                names.extend(["buffer", "padding"]);
                names.extend(RENDER);
                assets = Some(true);
                if tail.ends_with("map.html") {
                    content_type = "text/html";
                }
            }
            "asset_statistics" => {
                names.extend(["nodata", "unscale", "resampling", "reproject"]);
                size(&mut names);
                names.extend(STATS);
                assets = Some(true);
            }
            "statistics" => {
                names.extend(source(true));
                if method == "post" {
                    names.extend(["coord_crs", "dst_crs"]);
                }
                names.extend(LAYER);
                names.extend(selection);
                size(&mut names);
                if method == "post" {
                    names.push("cover_scale");
                    content_type = "application/geo+json";
                }
                names.extend(["algorithm", "algorithm_params"]);
                names.extend(STATS);
                assets = Some(true);
            }
            _ if tail.ends_with("/assets") => {
                if tail.starts_with("point/") || tail.starts_with("bbox/") {
                    names.push("coord_crs");
                }
                names.extend(source(true));
            }
            _ if tail.starts_with("point/") => {
                names.extend(source(true));
                names.push("coord_crs");
                names.extend(LAYER);
                assets = Some(true);
            }
            _ if tail.starts_with("tiles/") => {
                image(&mut names);
                names.push("tilesize");
                names.extend(source(true));
                names.extend(LAYER);
                names.extend(selection);
                names.extend(["buffer", "padding"]);
                names.extend(RENDER);
                if !item {
                    names.push("output_dtype");
                }
                (assets, content_type) = (Some(true), "image/png");
            }
            _ if tail.starts_with("bbox/")
                || tail.starts_with("feature")
                || tail.starts_with("preview") =>
            {
                image(&mut names);
                names.extend(source(true));
                if !tail.starts_with("preview") {
                    names.push("coord_crs");
                }
                names.push("dst_crs");
                names.extend(LAYER);
                names.extend(selection);
                size(&mut names);
                names.extend(RENDER);
                (assets, content_type) = (Some(true), "image/png");
            }
            "wms" => {
                names.extend(source(true));
                names.extend(LAYER);
                names.extend(selection);
                names.extend(RENDER);
                params.extend(wms_params());
                params.extend(ps(&[P::Str(
                    "TIME",
                    "Item datetime instant or interval, as datetime=",
                )]));
                (assets, content_type) = (Some(true), "image/png");
            }
            other => panic!("pgSTAC route {path} ({other}) has no documented parameters"),
        }
        match assets {
            Some(true) => params.push(required_assets.clone()),
            Some(false) => params.extend(pick(&["assets"])),
            None => {}
        }
        let item_picture = content_type == "image/png";
        let surface = if item
            && !item_picture
            && tail != "WMTSCapabilities.xml"
            && !tail.starts_with("point/")
            && !(tail == "statistics" && method == "post")
        {
            ParamSurface::PgItem
        } else if matches!(
            tail,
            "WMTSCapabilities.xml"
                | "{tileMatrixSetId}/tilejson.json"
                | "{tileMatrixSetId}/map.html"
        ) {
            ParamSurface::PgRenderCheck
        } else {
            ParamSurface::PgStac
        };
        params.extend(declared(pick(&names), surface));
        let operation = match method {
            "get" => op(tag, summary, params, content_type),
            "post" if path == "/searches/register" => {
                let mut operation = post_op(tag, summary, params, GEOJSON_REF, content_type);
                operation["requestBody"]["content"]["application/json"]["schema"] = json!({
                    "type": "object",
                    "description": "STAC API search with optional metadata. Set metadata.cogzilla.output_dtype to declare the dtype of numeric mosaic tiles."
                });
                operation
            }
            "post" => post_op(tag, summary, params, GEOJSON_REF, content_type),
            other => panic!("pgSTAC route {path} has method {other}"),
        };
        let entry = paths.entry(path.to_string()).or_insert_with(|| json!({}));
        entry[method] = operation;
    }
    Value::Object(paths)
}

pub fn build_openapi_spec() -> Value {
    let mut paths = Map::new();

    // Core / Meta / Discovery
    for (path, tag, summary, has_f, ct) in [
        ("/", "Meta", "Landing page", true, "application/json"),
        (
            "/conformance",
            "Meta",
            "OGC API conformance classes",
            true,
            "application/json",
        ),
        (
            "/healthz",
            "Meta",
            "Health check",
            false,
            "application/json",
        ),
        (
            "/api",
            "Meta",
            "OpenAPI 3.1 specification",
            false,
            "application/vnd.oai.openapi+json",
        ),
        (
            "/openapi.json",
            "Meta",
            "OpenAPI 3.1 specification",
            false,
            "application/json",
        ),
        (
            "/api.html",
            "Meta",
            "Swagger UI documentation",
            false,
            "text/html",
        ),
        (
            "/docs",
            "Meta",
            "Swagger UI documentation",
            false,
            "text/html",
        ),
        (
            "/algorithms",
            "Algorithms",
            "List available raster algorithms",
            true,
            "application/json",
        ),
        (
            "/colorMaps",
            "ColorMaps",
            &format!(
                "List all {} rio-tiler colormaps",
                cogzilla_tiler::COLORMAP_CATALOG_NAMES.len()
            ),
            true,
            "application/json",
        ),
        (
            "/colorMaps2d",
            "ColorMaps",
            "List built-in 2D (bivariate) colormaps",
            false,
            "application/json",
        ),
        (
            "/tileMatrixSets",
            "OGC Tiles",
            "List supported OGC TileMatrixSets",
            true,
            "application/json",
        ),
    ] {
        get(
            &mut paths,
            path,
            tag,
            summary,
            if has_f { ps(&[F_JSON_HTML]) } else { vec![] },
            ct,
        );
    }
    get(
        &mut paths,
        "/algorithms/{algorithmId}",
        "Algorithms",
        "Get algorithm metadata and parameters",
        ps(&[
            P::Path("algorithmId", "string", "Algorithm identifier"),
            F_JSON_HTML,
        ]),
        "application/json",
    );
    get(
        &mut paths,
        "/colorMaps/{colorMapId}",
        "ColorMaps",
        "Get colormap RGBA LUT or colorbar image",
        ps(&[
            P::Path("colorMapId", "string", "Colormap identifier"),
            P::Str("f", "Response format (json, png, jpg, webp, avif, jxl)"),
            P::Str("format", "Alias for f"),
            P::Str(
                "orientation",
                "Colorbar orientation (horizontal or vertical)",
            ),
            P::Int("width", "Colorbar width"),
            P::Int("height", "Colorbar height"),
        ]),
        "application/json",
    );
    get(
        &mut paths,
        "/colorMaps2d/{colorMap2dId}.png",
        "ColorMaps",
        "2D colormap legend image (x rightward, y upward)",
        ps(&[
            P::Path("colorMap2dId", "string", "2D colormap identifier"),
            P::Int("width", "Legend size in pixels (square, default 256)"),
        ]),
        "image/png",
    );
    get(
        &mut paths,
        "/tileMatrixSets/{tileMatrixSetId}",
        "OGC Tiles",
        "Get OGC TileMatrixSet 2.0 definition",
        ps(&[P::Path("tileMatrixSetId", "string", TMS_DESC), F_JSON_HTML]),
        "application/json",
    );

    // COG family + COG-specific routes
    let cog_tag = "Cloud Optimized GeoTIFF";
    add_family_routes(
        &mut paths,
        "/cog",
        cog_tag,
        "Dataset URL",
        FamilyCaps {
            assets: false,
            mosaic: false,
            viewer: true,
            ogc_maps: true,
            requires_url: true,
            catalog_filters: false,
        },
    );
    get(
        &mut paths,
        "/cog/validate",
        cog_tag,
        "Validate COG structure and layout",
        ps(&[
            P::ReqStr("url", "Dataset URL"),
            P::Bool("strict", "Treat warnings as validation errors"),
        ]),
        "application/json",
    );
    get(
        &mut paths,
        "/cog/tiles/{tileMatrixSetId}/{z}/{x}/{y}.terrain",
        cog_tag,
        "Cesium Quantized-Mesh 1.0 terrain tile (Martini RTIN; WorldCRS84Quad only; 204 when all nodata)",
        ps(&[
            P::Path(
                "tileMatrixSetId",
                "string",
                "TileMatrixSet (WorldCRS84Quad)",
            ),
            P::Path("z", "integer", "Zoom"),
            P::Path("x", "integer", "Column"),
            P::Path("y", "integer", "Row"),
            P::ReqStr("url", "Dataset URL"),
            P::Str(
                "scheme",
                "Row addressing: xyz (default, north origin) or tms (south origin)",
            ),
            P::Num(
                "mesh_error",
                "Maximum mesh error in metres (default 1.0; 0 = full lattice)",
            ),
            P::Int(
                "grid_size",
                "Elevation lattice size per side: 17, 33, 65 (default), 129 or 257",
            ),
            P::Arr("bidx", "integer", "Elevation band"),
            P::Str("expression", "Scalar elevation expression"),
            P::Num("nodata", "Nodata override"),
            P::Bool("unscale", "Apply band scale/offset"),
        ]),
        "application/vnd.quantized-mesh",
    );
    paths["/cog/tiles/{tileMatrixSetId}/{z}/{x}/{y}.terrain"]["get"]["responses"]["204"] =
        json!({ "description": "No Content (tile outside the data or all nodata)" });
    get(
        &mut paths,
        "/cog/layer.json",
        cog_tag,
        "Cesium quantized-mesh terrain layer.json",
        ps(&[
            P::ReqStr("url", "Dataset URL"),
            P::Int("maxzoom", "Override maximum zoom"),
        ]),
        "application/json",
    );
    let viewshed_q = [
        P::ReqStr("url", "DEM dataset URL"),
        P::ReqNum("lon", "Observer longitude in degrees"),
        P::ReqNum("lat", "Observer latitude in degrees"),
        P::Num(
            "radius",
            "Viewshed radius in metres, at most 200000 (required; alias max_distance)",
        ),
        P::Num("max_distance", "Alias for radius"),
        P::Num(
            "observer_height",
            "Eye height above ground in metres (default 1.7)",
        ),
        P::Num(
            "target_height",
            "Target height above ground in metres (default 0)",
        ),
        P::Num(
            "refraction",
            "Atmospheric refraction coefficient (default 0.13)",
        ),
        P::Int("width", "Output width, 2..=1024 (default 256)"),
        P::Int("height", "Output height, 2..=1024 (default 256)"),
    ];
    let viewshed_desc = "Geodesic R2 viewshed around an observer on an observer-centred LAEA grid: PNG mask (visible green), uint8 npy (0 occluded, 1 visible, 255 nodata), or EPSG:4326 GeoTIFF";
    get(
        &mut paths,
        "/cog/viewshed",
        cog_tag,
        viewshed_desc,
        ps(&viewshed_q),
        "image/png",
    );
    get(
        &mut paths,
        "/cog/viewshed.{format}",
        cog_tag,
        viewshed_desc,
        concat(&[
            &ps(&[P::Path("format", "string", "Output format (png, npy, tif)")]),
            &ps(&viewshed_q),
        ]),
        "image/png",
    );
    paths["/cog/viewshed.{format}"]["get"]["responses"]["200"]["content"] =
        json!({ "image/png": {}, "application/x-binary": {}, "image/tiff": {} });
    get(
        &mut paths,
        "/cog/stac",
        cog_tag,
        "Generate STAC 1.1.0 Item for COG",
        ps(&[
            P::ReqStr("url", "Dataset URL"),
            P::Str("id", "STAC Item ID"),
            P::Str("collection", "STAC Collection ID"),
            P::Str("collection_url", "STAC Collection link URL"),
            P::Str("datetime", "RFC3339 datetime"),
            P::Str("asset_name", "Asset key name (default 'data')"),
            P::Str("asset_href", "Override asset href"),
            P::Str("asset_media_type", "Asset media type or 'auto'"),
            P::Arr("asset_roles", "string", "Asset roles"),
            P::Bool("with_proj", "Include proj extension properties"),
            P::Bool("with_raster", "Include raster extension band stats"),
            P::Bool("with_eo", "Include eo extension properties"),
            P::Arr("extensions", "string", "Additional STAC extension URIs"),
            P::Int("geometry_densify", "Boundary densification points per edge"),
            P::Int("geometry_precision", "Coordinate decimal precision"),
            P::Int("max_size", "Maximum size for raster statistics"),
        ]),
        "application/geo+json",
    );

    // STAC family + STAC-specific routes
    let stac_tag = "SpatioTemporal Asset Catalog";
    add_family_routes(
        &mut paths,
        "/stac",
        stac_tag,
        "STAC Item URL (repeatable up to 4 items for multi-epoch t1_/t2_ algebra)",
        FamilyCaps {
            assets: true,
            mosaic: false,
            viewer: true,
            ogc_maps: true,
            requires_url: true,
            catalog_filters: false,
        },
    );
    let stac_url = [P::ReqStr("url", "STAC Item URL").to_json()];
    get(
        &mut paths,
        "/stac/assets",
        stac_tag,
        "List STAC Item raster assets",
        stac_url.to_vec(),
        "application/json",
    );
    get(
        &mut paths,
        "/stac/asset_statistics",
        stac_tag,
        "Per-asset STAC statistics",
        concat(&[
            &stac_url,
            &stac_asset_params(),
            &common_band_render_params(),
            &stats_params(),
        ]),
        "application/json",
    );
    get(
        &mut paths,
        "/stac/renders",
        stac_tag,
        "List STAC Item render definitions",
        stac_url.to_vec(),
        "application/json",
    );
    get(
        &mut paths,
        "/stac/renders/{render_id}",
        stac_tag,
        "Get a STAC Item render definition",
        concat(&[
            &[P::Path("render_id", "string", "Render identifier").to_json()],
            &stac_url,
        ]),
        "application/json",
    );

    // MosaicJSON family + MosaicJSON-specific routes
    add_family_routes(
        &mut paths,
        "/mosaicjson",
        "MosaicJSON",
        "MosaicJSON document URL",
        FamilyCaps {
            assets: false,
            mosaic: true,
            viewer: true,
            ogc_maps: false,
            requires_url: true,
            catalog_filters: false,
        },
    );
    let mj_url = [P::ReqStr("url", "MosaicJSON document URL").to_json()];
    get(
        &mut paths,
        "/mosaicjson/",
        "MosaicJSON",
        "Read MosaicJSON document",
        mj_url.to_vec(),
        "application/json",
    );
    post(
        &mut paths,
        "/mosaicjson/validate",
        "MosaicJSON",
        "Validate a MosaicJSON document",
        vec![],
        "#/components/schemas/MosaicJSON",
        "application/json",
    );
    add_mosaic_asset_routes(&mut paths, "/mosaicjson", "MosaicJSON", &[], &mj_url);

    // Registered Mosaic / STAC-GeoParquet Catalog family (/mosaic/register + /mosaic/{name}/*)
    let mc_tag = "Mosaic Catalog";
    post(
        &mut paths,
        "/mosaic/register",
        mc_tag,
        "Register a MosaicJSON, STAC FeatureCollection, STAC API search, or single/partitioned/Hive/Iceberg STAC-GeoParquet catalog",
        vec![],
        GEOJSON_REF,
        "application/json",
    );
    add_family_routes(
        &mut paths,
        "/mosaic/{name}",
        mc_tag,
        "Catalog name",
        FamilyCaps {
            assets: true,
            mosaic: true,
            viewer: true,
            ogc_maps: false,
            requires_url: false,
            catalog_filters: true,
        },
    );
    let mc_name = [P::Path("name", "string", "Registered mosaic catalog name").to_json()];
    let mc_filters = ps(&[
        P::Str("datetime", "RFC 3339 timestamp or interval"),
        P::Str("collections", "Comma-separated collection IDs"),
        P::Str("filter", "CQL2 predicate filter"),
        P::Str("filter-lang", "CQL2 filter language"),
    ]);
    get(
        &mut paths,
        "/mosaic/{name}/assets",
        mc_tag,
        "List intersecting catalog scene assets",
        concat(&[
            &mc_name,
            &ps(&[
                P::Str("bbox", "Optional bounding box minx,miny,maxx,maxy"),
                P::Str("coord_crs", "CRS of bbox coordinates"),
            ]),
            &mc_filters,
        ]),
        "application/json",
    );
    add_mosaic_asset_routes(&mut paths, "/mosaic/{name}", mc_tag, &mc_name, &mc_filters);

    // Zarr family + Zarr-specific introspection & validation routes
    add_family_routes(
        &mut paths,
        "/zarr",
        "Zarr",
        "Zarr store URL",
        FamilyCaps {
            assets: false,
            mosaic: false,
            viewer: false,
            ogc_maps: false,
            requires_url: true,
            catalog_filters: false,
        },
    );
    let zarr_ug = ps(&[
        P::ReqStr("url", "Zarr store URL"),
        P::Str("group", "Group subtree path"),
    ]);
    get(
        &mut paths,
        "/zarr/validate",
        "Zarr",
        "Validate Zarr v2/v3 structure, codecs, sharding, regularity and CRS",
        ps(&[
            P::ReqStr("url", "Zarr store URL"),
            P::Str("variable", "Variable name"),
            P::Str("group", "Group subtree path"),
        ]),
        "application/json",
    );
    for (suffix, summary) in [
        ("/", "List data variables in a Zarr store or group"),
        ("/keys", "List data variable keys in a Zarr store or group"),
        (
            "/dict",
            "Return xarray-style dataset dictionary (dims, attrs, coords, data_vars)",
        ),
        (
            "/dimensions",
            "Return dimension names and sizes for a Zarr store or group",
        ),
    ] {
        get(
            &mut paths,
            format!("/zarr/dataset{suffix}"),
            "Zarr",
            summary,
            zarr_ug.clone(),
            "application/json",
        );
    }
    get(
        &mut paths,
        "/zarr/dataset/coordinates/{name}",
        "Zarr",
        "Return 1-D coordinate array values (with optional CF time decoding)",
        concat(&[
            &[P::Path("name", "string", "Coordinate array name").to_json()],
            &zarr_ug,
            &[P::Bool(
                "decode_times",
                "Decode CF time coordinates to ISO-8601 (default true)",
            )
            .to_json()],
        ]),
        "application/json",
    );

    let ts_base = ps(&[
        P::ReqStr("url", "Zarr store URL"),
        P::Str("variable", "Zarr array variable name"),
        P::Str("group", "Group subtree path"),
        P::Arr(
            "sel",
            "string",
            "Repeatable xarray-style selector (including sel=time=start..end and non-time dimension pinning)",
        ),
        P::Bool(
            "decode_times",
            "Decode CF time coordinates to ISO-8601 (default true)",
        ),
        P::Str("coord_crs", "CRS of input coordinates (e.g. EPSG:3857)"),
        P::Str("resampling", ""),
        P::Str("nodata", "Override internal nodata value"),
        P::Bool("unscale", "Apply dataset internal scale/offset"),
        P::Str("f", "Response format (json or ndjson)"),
    ]);
    get(
        &mut paths,
        "/zarr/timeseries/{lon},{lat}",
        "Zarr",
        "Chunk-amortized point time-series extraction (JSON or streaming ?f=ndjson)",
        concat(&[
            &ps(&[
                P::Path("lon", "number", "Point X / longitude coordinate"),
                P::Path("lat", "number", "Point Y / latitude coordinate"),
            ]),
            &declared(ts_base.clone(), ParamSurface::Point),
        ]),
        "application/json",
    );
    post(
        &mut paths,
        "/zarr/timeseries",
        "Zarr",
        "Chunk-amortized batch point or analytical zonal time-series extraction (JSON or streaming ?f=ndjson)",
        concat(&[
            &declared(ts_base, ParamSurface::ZarrTimeseriesPost),
            &ps(&[
                P::Bool(
                    "area_weighted",
                    "Weight zonal statistics by WGS84 ellipsoidal pixel area (default true)",
                ),
                P::Bool(
                    "return_geometry",
                    "Include GeoJSON geometry in zonal JSON response (default true)",
                ),
            ]),
        ]),
        GEOJSON_REF,
        "application/json",
    );

    // PMTiles family (/pmtiles/*)
    add_pmtiles_routes(&mut paths);

    json!({
        "openapi": "3.1.0",
        "info": {
            "title": "cogzilla",
            "version": env!("CARGO_PKG_VERSION"),
            "description": "Zero-GDAL Rust + SIMD drop-in TiTiler COG, STAC, MosaicJSON, Zarr & PMTiles tile server"
        },
        "paths": Value::Object(paths),
        "components": {
            "schemas": {
                "HTTPValidationError": {
                    "type": "object",
                    "properties": { "detail": { "type": "array", "items": { "$ref": "#/components/schemas/ValidationError" } } }
                },
                "ValidationError": {
                    "type": "object",
                    "required": ["loc", "msg", "type"],
                    "properties": {
                        "loc": { "type": "array", "items": { "anyOf": [{ "type": "string" }, { "type": "integer" }] } },
                        "msg": { "type": "string" },
                        "type": { "type": "string" }
                    }
                },
                "GeoJSONFeature": { "type": "object", "description": "GeoJSON Feature, FeatureCollection, or Geometry" },
                "MosaicJSON": {
                    "type": "object",
                    "required": ["mosaicjson", "minzoom", "maxzoom", "tiles"],
                    "properties": {
                        "mosaicjson": { "type": "string" }, "minzoom": { "type": "integer" },
                        "maxzoom": { "type": "integer" }, "quadkey_zoom": { "type": "integer" },
                        "bounds": { "type": "array", "items": { "type": "number" } }, "tiles": { "type": "object" }
                    }
                }
            }
        }
    })
}

pub fn openapi_json_bytes() -> Bytes {
    static CACHED: OnceLock<Bytes> = OnceLock::new();
    CACHED
        .get_or_init(|| Bytes::from(build_openapi_spec().to_string()))
        .clone()
}

#[cfg(test)]
mod tests;
