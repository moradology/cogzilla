//! Native MosaicJSON / `SceneCatalog` / GeoParquet resolution, antimeridian-aware scene queries,
//! catalog registration, and mosaic point querying.

use std::collections::HashSet;
use std::sync::Arc;

use cogzilla_catalog::catalog::{
    CatalogQuery, CatalogScene, SceneCatalog, load_catalog_json_str_for_uri,
};
use cogzilla_catalog::geoparquet::{GeoparquetCatalog, GeoparquetOptions, is_geoparquet_catalog_uri};
use cogzilla_catalog::MosaicJsonCatalog;
use cogzilla_io::{ByteStore, IoError};
use cogzilla_proj::mercator::lonlat_deg_to_mercator;
use cogzilla_catalog::coverage::SampleGrid;
use serde_json::{Value, json};

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::mosaic::render_ops::open_scene_cogs;
use crate::ortho::OrthoOptions;
use crate::stac::server_helpers::apply_point_filters;
use crate::stac::server_ops::query_cog_point_json;

const MAX_CATALOG_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Unified resolved mosaic backend: either a MosaicJSON document or any [`SceneCatalog`].
#[derive(Clone)]
pub enum ResolvedMosaic {
    MosaicJson(Arc<MosaicJsonCatalog>),
    Catalog { catalog: Arc<dyn SceneCatalog> },
}

impl std::fmt::Debug for ResolvedMosaic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MosaicJson(mj) => f.debug_tuple("MosaicJson").field(mj).finish(),
            Self::Catalog { catalog } => f
                .debug_struct("Catalog")
                .field("bounds_wgs84", &catalog.bounds_wgs84())
                .field("minzoom", &catalog.minzoom())
                .field("maxzoom", &catalog.maxzoom())
                .finish_non_exhaustive(),
        }
    }
}

impl ResolvedMosaic {
    pub fn as_catalog(&self) -> Arc<dyn SceneCatalog> {
        match self {
            Self::MosaicJson(mj) => mj.clone() as Arc<dyn SceneCatalog>,
            Self::Catalog { catalog } => Arc::clone(catalog),
        }
    }

    pub fn bounds_wgs84(&self) -> Option<[f64; 4]> {
        match self {
            Self::MosaicJson(mj) => Some(mj.bounds),
            Self::Catalog { catalog } => catalog.bounds_wgs84(),
        }
    }

    pub fn effective_bounds_wgs84(&self) -> [f64; 4] {
        self.bounds_wgs84().unwrap_or([-180.0, -90.0, 180.0, 90.0])
    }

    pub fn minzoom(&self) -> u8 {
        match self {
            Self::MosaicJson(mj) => mj.minzoom,
            Self::Catalog { catalog } => catalog.minzoom(),
        }
    }

    pub fn maxzoom(&self) -> u8 {
        match self {
            Self::MosaicJson(mj) => mj.maxzoom,
            Self::Catalog { catalog } => catalog.maxzoom(),
        }
    }

    pub fn doc_version(&self) -> &str {
        match self {
            Self::MosaicJson(mj) => &mj.doc_version,
            Self::Catalog { catalog } => catalog.doc_version(),
        }
    }

    pub fn info_json(&self) -> Value {
        match self {
            Self::MosaicJson(mj) => mj.info_json(),
            Self::Catalog { catalog } => catalog.info_json(),
        }
    }

    pub fn supports_named_assets(&self) -> bool {
        match self {
            Self::MosaicJson(_) => false,
            Self::Catalog { catalog } => catalog.supports_named_assets(),
        }
    }
}

/// Request-scoped catalog filter parameters decoupled from HTTP query parsing.
#[derive(Debug, Clone, Default)]
pub struct CatalogFilterParams {
    pub assets: Vec<String>,
    pub datetime: Option<String>,
    pub collections: Vec<String>,
    pub filter: Option<String>,
    pub filter_lang: Option<String>,
    pub scan_limit: Option<usize>,
    pub sort_by_datetime: Option<bool>,
    /// Whether spatial coverage pruning / early exit is permitted (only safe for `Selection::First`).
    pub allow_coverage_pruning: bool,
}

impl CatalogFilterParams {
    pub fn to_catalog_query(&self, bbox_3857: [f64; 4], grid: Option<SampleGrid>) -> CatalogQuery {
        CatalogQuery {
            bbox_3857,
            wgs84_bbox: None,
            grid: self.allow_coverage_pruning.then_some(grid).flatten(),
            assets: self.assets.clone(),
            datetime: self.datetime.clone(),
            collections: self.collections.clone(),
            filter: self.filter.clone(),
            filter_lang: self.filter_lang.clone(),
            scan_limit: self.scan_limit,
            sort_by_datetime: self.sort_by_datetime,
            allow_coverage_pruning: self.allow_coverage_pruning && grid.is_some(),
        }
    }

    pub fn to_catalog_query_with_wgs84(
        &self,
        bbox_3857: [f64; 4],
        wgs84_bbox: [f64; 4],
        grid: Option<SampleGrid>,
    ) -> CatalogQuery {
        let mut q = self.to_catalog_query(bbox_3857, grid);
        q.wgs84_bbox = Some(wgs84_bbox);
        q
    }
}

pub fn flatten_grouped_hrefs(grouped: &[Vec<String>]) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for scene in grouped {
        for href in scene {
            if seen.insert(href.clone()) {
                out.push(href.clone());
            }
        }
    }
    out
}

pub async fn query_scenes_wgs84(
    mosaic: &ResolvedMosaic,
    wgs_bbox: [f64; 4],
    params: &CatalogFilterParams,
    grid: Option<SampleGrid>,
) -> Result<(Vec<CatalogScene>, Vec<Vec<String>>), TilerError> {
    let catalog = mosaic.as_catalog();
    let allow_flat_fallback = !mosaic.supports_named_assets();
    let [w, s, e, n] = wgs_bbox;
    let (s_min, n_max) = (s.min(n), s.max(n));

    let mut scenes = if e > 180.0 || w > e || w < -180.0 {
        let (w1, e2) = if e > 180.0 || w > e {
            let e_wrapped = if e > 180.0 { e - 360.0 } else { e };
            (w.clamp(-180.0, 180.0), e_wrapped.clamp(-180.0, 180.0))
        } else {
            ((w + 360.0).clamp(-180.0, 180.0), e.clamp(-180.0, 180.0))
        };
        let (mx0, my0) = lonlat_deg_to_mercator(w1, s_min);
        let (mx1, my1) = lonlat_deg_to_mercator(180.0, n_max);
        let q1 = params.to_catalog_query_with_wgs84(
            [mx0.min(mx1), my0.min(my1), mx0.max(mx1), my0.max(my1)],
            [w1, s_min, 180.0, n_max],
            grid,
        );
        let mut out = catalog
            .query_scenes_3857_async(&q1)
            .await
            .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;

        let (wx0, wy0) = lonlat_deg_to_mercator(-180.0, s_min);
        let (wx1, wy1) = lonlat_deg_to_mercator(e2, n_max);
        let q2 = params.to_catalog_query_with_wgs84(
            [wx0.min(wx1), wy0.min(wy1), wx0.max(wx1), wy0.max(wy1)],
            [-180.0, s_min, e2, n_max],
            grid,
        );
        for sc in catalog
            .query_scenes_3857_async(&q2)
            .await
            .map_err(crate::mosaic::engine::catalog_err_to_tiler)?
        {
            if !out.contains(&sc) {
                out.push(sc);
            }
        }
        out
    } else {
        let w_clamped = w.clamp(-180.0, 180.0);
        let e_clamped = e.clamp(-180.0, 180.0);
        let (mx0, my0) = lonlat_deg_to_mercator(w_clamped, s_min);
        let (mx1, my1) = lonlat_deg_to_mercator(e_clamped, n_max);
        let q = params.to_catalog_query_with_wgs84(
            [mx0.min(mx1), my0.min(my1), mx0.max(mx1), my0.max(my1)],
            [w_clamped.min(e_clamped), s_min, w_clamped.max(e_clamped), n_max],
            grid,
        );
        catalog
            .query_scenes_3857_async(&q)
            .await
            .map_err(crate::mosaic::engine::catalog_err_to_tiler)?
    };

    let mut grouped = Vec::with_capacity(scenes.len());
    scenes.retain(|sc| {
        if let Some(hrefs) = sc.resolve_hrefs(&params.assets, allow_flat_fallback)
            && !hrefs.is_empty()
        {
            grouped.push(hrefs);
            true
        } else {
            false
        }
    });
    Ok((scenes, grouped))
}

pub async fn query_scenes_3857(
    mosaic: &ResolvedMosaic,
    bbox_3857: [f64; 4],
    params: &CatalogFilterParams,
    grid: Option<SampleGrid>,
) -> Result<(Vec<CatalogScene>, Vec<Vec<String>>), TilerError> {
    let catalog = mosaic.as_catalog();
    let allow_flat_fallback = !mosaic.supports_named_assets();
    let q = params.to_catalog_query(bbox_3857, grid);
    let mut scenes = catalog
        .query_scenes_3857_async(&q)
        .await
        .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;
    let mut grouped = Vec::with_capacity(scenes.len());
    scenes.retain(|sc| {
        if let Some(hrefs) = sc.resolve_hrefs(&params.assets, allow_flat_fallback)
            && !hrefs.is_empty()
        {
            grouped.push(hrefs);
            true
        } else {
            false
        }
    });
    Ok((scenes, grouped))
}

pub fn parse_string_list_json(v: &Value) -> Vec<String> {
    match v {
        Value::Array(arr) => arr
            .iter()
            .filter_map(|x| x.as_str().map(str::trim))
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
        Value::String(s) => s
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

pub fn geoparquet_opts_from_json(spec: &Value) -> GeoparquetOptions {
    let mut opts = GeoparquetOptions::default();
    if let Some(v) = spec.get("assets") {
        opts.assets = parse_string_list_json(v);
    }
    if let Some(v) = spec.get("collections") {
        opts.collections = parse_string_list_json(v);
    }
    if let Some(n) = spec.get("scan_limit").and_then(|v| v.as_u64()) {
        opts.scan_limit = n as usize;
    }
    if let Some(b) = spec.get("sort_by_datetime").and_then(|v| v.as_bool()) {
        opts.sort_by_datetime = b;
    }
    opts
}

/// Maximum number of cached [`GeoparquetCatalog`] entries retained per [`BoundedGeoparquetCache`].
pub const MAX_GEOPARQUET_CACHE_ENTRIES: usize = 64;

/// Bounded concurrent LRU cache of opened [`GeoparquetCatalog`] handles and their freshness
/// validators.
///
/// Held per [`crate::CatalogCaches`] (and standalone callers) so distinct
/// [`TilerContext`] instances are completely isolated, clearing the cache clears validators
/// atomically, and inserts at capacity evict only the least-recently-used entry.
pub type BoundedGeoparquetCache<S = cogzilla_io::CogStore> =
    crate::context::BoundedValidatedCache<GeoparquetCatalog<S>, MAX_GEOPARQUET_CACHE_ENTRIES>;

fn geoparquet_cache_key(url: &str, opts: &GeoparquetOptions) -> String {
    if opts.assets.is_empty()
        && opts.collections.is_empty()
        && opts.scan_limit == GeoparquetOptions::default().scan_limit
        && !opts.sort_by_datetime
    {
        url.to_string()
    } else {
        format!(
            "{url}|a={}|c={}|l={}|s={}",
            opts.assets.join(","),
            opts.collections.join(","),
            opts.scan_limit,
            opts.sort_by_datetime
        )
    }
}

/// Open a GeoParquet catalog and seed `cache` with its freshness validator, returning the
/// underlying [`cogzilla_catalog::CatalogError`] directly on failure (for startup boot errors).
pub async fn open_and_cache_geoparquet_catalog<S: ByteStore>(
    cache: &BoundedGeoparquetCache<S>,
    store: &Arc<S>,
    url: &str,
    opts: GeoparquetOptions,
) -> Result<Arc<GeoparquetCatalog<S>>, cogzilla_catalog::CatalogError> {
    let key = geoparquet_cache_key(url, &opts);
    let pre_stamp = crate::context::local_file_stamp(url);
    let cat = GeoparquetCatalog::open(Arc::clone(store), url, opts).await?;
    let validator = crate::context::CacheValidator::from_pre_stamp(pre_stamp);
    cache.insert_with_validator(key, Arc::clone(&cat), validator);
    Ok(cat)
}

pub async fn resolve_geoparquet_catalog_cached<S: ByteStore>(
    cache: &BoundedGeoparquetCache<S>,
    store: &Arc<S>,
    url: &str,
    opts: GeoparquetOptions,
) -> Result<Arc<GeoparquetCatalog<S>>, TilerError> {
    let key = geoparquet_cache_key(url, &opts);
    if let Some((cached, validator)) = cache.get_with_validator(&key) {
        if validator.is_some_and(|v| v.is_fresh(url)) {
            return Ok(cached);
        }
        cache.remove(&key);
    }
    open_and_cache_geoparquet_catalog(cache, store, url, opts)
        .await
        .map_err(crate::mosaic::engine::catalog_err_to_tiler)
}

/// Extract `(geoparquet_url, GeoparquetOptions)` from a `/mosaic/register` JSON spec when it
/// registers a GeoParquet catalog (and not an inline `catalog` or `stac_api_url`).
pub fn extract_geoparquet_register_spec(spec: &Value) -> Option<(String, GeoparquetOptions)> {
    if spec.get("catalog").is_some()
        || spec.get("stac_api_url").and_then(|v| v.as_str()).is_some()
    {
        return None;
    }
    let gp_url = spec
        .get("geoparquet_url")
        .and_then(|v| v.as_str())
        .or_else(|| {
            spec.get("url")
                .and_then(|v| v.as_str())
                .filter(|u| is_geoparquet_catalog_uri(u))
        })?;
    Some((gp_url.to_string(), geoparquet_opts_from_json(spec)))
}

/// Resolve a `SceneCatalog` from a JSON registration body (`catalog`, `stac_api_url`, or `geoparquet_url`).
pub async fn resolve_catalog_from_register_spec<S: CogBlockStore>(
    store: &Arc<S>,
    spec: &Value,
) -> Result<Arc<dyn SceneCatalog>, TilerError> {
    let catalog = if let Some(cat_val) = spec.get("catalog") {
        load_catalog_json_str_for_uri(&cat_val.to_string(), "")
            .map_err(crate::mosaic::engine::catalog_err_to_tiler)?
    } else if let Some(search_url) = spec.get("stac_api_url").and_then(|v| v.as_str()) {
        cogzilla_io::check_uri_allowed(search_url)?;
        let mut search_body = serde_json::Map::new();
        for k in ["collections", "bbox", "datetime", "limit", "query", "filter"] {
            if let Some(v) = spec.get(k) {
                search_body.insert(k.to_string(), v.clone());
            }
        }
        let body_bytes = store
            .post_json_capped(
                search_url,
                &Value::Object(search_body).to_string(),
                MAX_CATALOG_BODY_BYTES,
            )
            .await
            .map_err(|io_err| match io_err {
                e if e.is_fatal() => TilerError::Io(e),
                IoError::HttpStatus { status, .. } => {
                    TilerError::BadRequest(format!("STAC API search returned HTTP {status}"))
                }
                other => TilerError::BadRequest(format!("STAC API search failed: {other}")),
            })?;
        load_catalog_json_str_for_uri(&String::from_utf8_lossy(&body_bytes), search_url)
            .map_err(crate::mosaic::engine::catalog_err_to_tiler)?
    } else if let Some(gp_url) = spec
        .get("geoparquet_url")
        .and_then(|v| v.as_str())
        .or_else(|| {
            spec.get("url")
                .and_then(|v| v.as_str())
                .filter(|u| is_geoparquet_catalog_uri(u))
        })
    {
        let opts = geoparquet_opts_from_json(spec);
        let cat = GeoparquetCatalog::open(Arc::clone(store), gp_url, opts)
            .await
            .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;
        cat as Arc<dyn SceneCatalog>
    } else {
        return Err(TilerError::BadRequest(
            "expected 'catalog', 'stac_api_url', or 'geoparquet_url' in mosaic registration spec"
                .into(),
        ));
    };
    if catalog.is_empty() {
        return Err(TilerError::BadRequest("catalog contains no scenes".into()));
    }
    Ok(catalog)
}

/// Resolve a `SceneCatalog` directly from a URI (GeoParquet, plain JSON, or gzipped JSON).
pub async fn resolve_catalog_from_uri<S: ByteStore>(
    cache: &BoundedGeoparquetCache<S>,
    store: &Arc<S>,
    uri: &str,
    geoparquet_opts: GeoparquetOptions,
) -> Result<Arc<dyn SceneCatalog>, TilerError> {
    cogzilla_io::check_uri_allowed(uri)?;
    if is_geoparquet_catalog_uri(uri) {
        let cat = resolve_geoparquet_catalog_cached(cache, store, uri, geoparquet_opts).await?;
        return Ok(cat as Arc<dyn SceneCatalog>);
    }
    let bytes = store.get_bytes_capped(uri, MAX_CATALOG_BODY_BYTES).await?;
    let decoded_buf: Vec<u8>;
    let json_bytes: &[u8] = if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        decoded_buf = cogzilla_codec::decompress_gzip_limited(&bytes, MAX_CATALOG_BODY_BYTES)
            .map_err(|e| TilerError::BadRequest(format!("invalid gzipped catalog: {e}")))?;
        &decoded_buf
    } else {
        &bytes
    };
    load_catalog_json_str_for_uri(&String::from_utf8_lossy(json_bytes), uri)
        .map_err(crate::mosaic::engine::catalog_err_to_tiler)
}

/// Parameters for [`query_mosaic_point_native`].
pub struct MosaicPointQueryParams<'a> {
    pub mosaic: &'a ResolvedMosaic,
    pub params: &'a CatalogFilterParams,
    pub xy: (f64, f64),
    pub lonlat: (f64, f64),
    pub mercator: (f64, f64),
    pub expr_raw: Option<&'a str>,
    pub bidx: &'a [u16],
    pub unscale: bool,
    pub nodata: Option<f64>,
}

impl std::fmt::Debug for MosaicPointQueryParams<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MosaicPointQueryParams")
            .field("xy", &self.xy)
            .field("lonlat", &self.lonlat)
            .field("mercator", &self.mercator)
            .field("expr_raw", &self.expr_raw)
            .field("bidx", &self.bidx)
            .field("unscale", &self.unscale)
            .field("nodata", &self.nodata)
            .finish_non_exhaustive()
    }
}

/// Query a point against a [`ResolvedMosaic`] across up to 16 overlapping scenes.
pub async fn query_mosaic_point_native<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    p: &MosaicPointQueryParams<'_>,
) -> Result<Value, TilerError> {
    let MosaicPointQueryParams {
        mosaic,
        params,
        xy: (x, y),
        lonlat: (lon, lat),
        mercator: (mx, my),
        expr_raw,
        bidx,
        unscale,
        nodata,
    } = *p;
    let mut point_params = params.clone();
    point_params.allow_coverage_pruning = false;
    let catalog = mosaic.as_catalog();
    let allow_flat_fallback = !mosaic.supports_named_assets();
    let q = point_params.to_catalog_query_with_wgs84(
        [mx, my, mx, my],
        [lon, lat, lon, lat],
        None,
    );
    let mut scenes = catalog
        .query_scenes_3857_async(&q)
        .await
        .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;
    let mut grouped = Vec::with_capacity(scenes.len());
    scenes.retain(|sc| {
        if let Some(hrefs) = sc.resolve_hrefs(&point_params.assets, allow_flat_fallback)
            && !hrefs.is_empty()
        {
            grouped.push(hrefs);
            true
        } else {
            false
        }
    });
    let mut assets_out = Vec::new();
    let mut opened_any = false;
    let mut last_open_err: Option<TilerError> = None;
    let default_ortho = OrthoOptions::default();

    for (scene_meta, scene_hrefs) in scenes.into_iter().zip(grouped).take(16) {
        let cogs = match open_scene_cogs(&ctx.store, &scene_hrefs, nodata).await {
            Ok(c) => {
                opened_any = true;
                c
            }
            Err(e) if e.is_fatal() => return Err(e),
            Err(e) => {
                last_open_err = Some(e);
                continue;
            }
        };
        let mut pt = if cogs.len() == 1 {
            match query_cog_point_json(ctx, &cogs[0], lon, lat, unscale, None, &default_ortho).await {
                Ok(p) => p,
                Err(TilerError::NotFound(_)) => continue,
                Err(e) => return Err(e),
            }
        } else {
            let mut combined_vals = Vec::with_capacity(cogs.len());
            let mut combined_names = Vec::with_capacity(cogs.len());
            let mut combined_descs = Vec::with_capacity(cogs.len());
            let mut out_of_bounds = false;
            for (bi, cog) in cogs.iter().enumerate() {
                match query_cog_point_json(ctx, cog, lon, lat, unscale, None, &default_ortho).await {
                    Ok(p) => {
                        let val = p["values"]
                            .as_array()
                            .and_then(|a| a.first())
                            .cloned()
                            .unwrap_or(Value::Null);
                        combined_vals.push(val);
                        combined_names.push(format!("b{}", bi + 1));
                        let desc = params
                            .assets
                            .get(bi)
                            .cloned()
                            .unwrap_or_else(|| format!("b{}", bi + 1));
                        combined_descs.push(Value::String(desc));
                    }
                    Err(TilerError::NotFound(_)) => {
                        out_of_bounds = true;
                        break;
                    }
                    Err(e) => return Err(e),
                }
            }
            if out_of_bounds {
                continue;
            }
            json!({
                "values": combined_vals,
                "band_names": combined_names,
                "band_descriptions": combined_descs,
            })
        };
        apply_point_filters(&mut pt, expr_raw, bidx)?;
        let vals = pt["values"].clone();
        let names = pt["band_names"].clone();
        let descs = pt.get("band_descriptions").cloned().unwrap_or_else(|| names.clone());
        let default_name = if cogs.len() == 1 {
            scene_hrefs[0].clone()
        } else {
            scene_hrefs.join(",")
        };
        assets_out.push(json!({
            "name": scene_meta.id.unwrap_or(default_name),
            "values": vals,
            "band_names": names,
            "band_descriptions": descs,
        }));
    }
    if assets_out.is_empty() {
        if !opened_any
            && let Some(err) = last_open_err
        {
            return Err(err);
        }
        return Err(TilerError::NoContent);
    }
    Ok(json!({ "coordinates": [x, y], "assets": assets_out }))
}

/// Validate a `/mosaic/register` catalog name.
pub fn validate_catalog_name(spec: &Value) -> Result<String, TilerError> {
    spec.get("name")
        .and_then(|v| v.as_str())
        .filter(|s| {
            !s.is_empty()
                && *s != "tiles"
                && *s != "register"
                && !s.contains('/')
                && !s.contains('?')
                && !s.contains('#')
                && !s.chars().any(|c| c.is_whitespace())
        })
        .map(str::to_string)
        .ok_or_else(|| TilerError::BadRequest("missing valid 'name' for mosaic catalog".into()))
}

/// Build GeoJSON Feature for `/{prefix}/info.geojson`.
pub fn build_mosaic_info_geojson(bounds: [f64; 4], props: Value) -> Value {
    let [w, s, e, n] = bounds;
    json!({
        "type": "Feature",
        "bbox": bounds,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]
        },
        "properties": props
    })
}

/// Encode an empty mosaic tile payload for non-auto formats (PNG/JPEG/WebP/RawF32/Npy).
pub fn empty_mosaic_tile_bytes(
    fmt: cogzilla_kernel::OutputFormat,
    out_dim: u32,
    nb: usize,
    return_mask: bool,
) -> bytes::Bytes {
    if fmt == cogzilla_kernel::OutputFormat::Npy {
        let raw = cogzilla_kernel::empty_tile_bytes(out_dim, cogzilla_kernel::OutputFormat::RawF32, nb);
        cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(raw, nb, out_dim, out_dim, return_mask)
    } else if fmt == cogzilla_kernel::OutputFormat::NpyF64 {
        let vals = vec![f64::NAN; nb * (out_dim as usize) * (out_dim as usize)];
        cogzilla_kernel::encode_npy_typed_f64(
            &vals,
            nb,
            out_dim as usize,
            out_dim as usize,
            cogzilla_raster::SampleType::Float64,
            None,
            return_mask,
        )
    } else {
        cogzilla_kernel::empty_tile_bytes(out_dim, fmt, nb)
    }
}

/// Check if a subroute under `/mosaicjson/*` or `/mosaic/*` supports multi-window temporal differencing.
pub fn is_temporal_mosaic_subroute(is_get: bool, is_post: bool, sub: &[&str], valid_tile: bool) -> bool {
    if is_get {
        match sub {
            ["point", _] | ["bbox", _] | ["bbox", _, _] | ["statistics"] => true,
            ["tiles", _, _, _, _] | ["tiles", _, _, _] => valid_tile,
            _ => false,
        }
    } else if is_post {
        match sub {
            ["points"] | ["profile"] | ["statistics"] | ["feature", _] => true,
            [s] if *s == "feature" || s.starts_with("feature.") => true,
            _ => false,
        }
    } else {
        false
    }
}

/// Resolve output `(dst_crs, dst_epsg, out_bbox, out_w, out_h)` for a mosaic `/bbox` request.
#[allow(clippy::too_many_arguments)]
pub fn resolve_mosaic_bbox_grid(
    bbox: [f64; 4],
    wgs_bbox: [f64; 4],
    resolved_dst_crs: Option<(cogzilla_proj::CrsModel, u16)>,
    coord_crs_epsg: Option<u16>,
    coord_crs_3857: bool,
    explicit_dims: Option<(u32, u32)>,
    max_size: u32,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<(cogzilla_proj::CrsModel, u16, [f64; 4], u32, u32), TilerError> {
    let (dst_crs, dst_epsg) = resolved_dst_crs.unwrap_or(if coord_crs_3857 {
        (cogzilla_proj::CrsModel::Epsg3857, 3857)
    } else {
        (cogzilla_proj::CrsModel::Geographic, 4326)
    });
    let out_bbox = if coord_crs_epsg == Some(dst_epsg) {
        bbox
    } else {
        crate::stac::server_helpers::reproject_wgs84_bounds(wgs_bbox, &dst_crs)?
    };
    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
        let (dw, dh) = crate::stac::server_helpers::aspect_preserving_dims(out_bbox, max_size);
        crate::stac::server_helpers::resolve_query_dims(dw, dh, width, height)
    });
    Ok((dst_crs, dst_epsg, out_bbox, out_w, out_h))
}

/// Resolve output `(dst_crs, dst_epsg, out_bbox, out_w, out_h)` for a mosaic `/feature` request.
#[allow(clippy::too_many_arguments)]
pub fn resolve_mosaic_feature_grid(
    mask: &cogzilla_zonal::PolygonMask,
    bbox: [f64; 4],
    resolved_dst_crs: Option<(cogzilla_proj::CrsModel, u16)>,
    coord_crs_epsg: Option<u16>,
    explicit_dims: Option<(u32, u32)>,
    max_size: u32,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<(cogzilla_proj::CrsModel, u16, [f64; 4], u32, u32), TilerError> {
    let (dst_crs, dst_epsg) =
        resolved_dst_crs.unwrap_or((cogzilla_proj::CrsModel::Geographic, 4326));
    let out_bbox = if coord_crs_epsg == Some(dst_epsg) {
        mask.raw_bbox
    } else if let Some(b) = mask.bbox_in_crs(&dst_crs) {
        b
    } else {
        crate::stac::server_helpers::reproject_wgs84_bounds(bbox, &dst_crs)?
    };
    let (out_w, out_h) = explicit_dims.unwrap_or_else(|| {
        let (dw, dh) = crate::stac::server_helpers::aspect_preserving_dims(out_bbox, max_size);
        crate::stac::server_helpers::resolve_query_dims(dw, dh, width, height)
    });
    Ok((dst_crs, dst_epsg, out_bbox, out_w, out_h))
}

/// Query flattened scene asset hrefs intersecting a TMS tile `(z, x, y)`.
#[allow(clippy::too_many_arguments)]
pub async fn query_mosaic_tile_assets(
    mosaic: &ResolvedMosaic,
    tms: &str,
    z: u8,
    x: u32,
    y: u32,
    buffer: f32,
    tile_size: u32,
    params: &CatalogFilterParams,
) -> Result<Vec<String>, TilerError> {
    if z > 30 {
        return Err(TilerError::NotFound(format!(
            "invalid zoom level z={z} (expected 0..=30)"
        )));
    }
    let mut list_params = params.clone();
    list_params.allow_coverage_pruning = false;
    let (_, grouped) = if tms == "WebMercatorQuad" {
        let max_xy = 1u64 << (z as u32);
        if (x as u64) >= max_xy || (y as u64) >= max_xy {
            return Err(TilerError::NotFound(format!(
                "tile coordinate ({x}, {y}) out of range for WebMercatorQuad z={z} (expected x, y < {max_xy})"
            )));
        }
        let b = crate::geo::web_mercator_buffered_3857_bbox(z, x, y, buffer, tile_size);
        query_scenes_3857(mosaic, b, &list_params, None).await?
    } else {
        let tms_def = cogzilla_tms::lookup_tms(tms)
            .ok_or_else(|| TilerError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
        let tb = tms_def.tile_bounds(z, x, y, buffer, tile_size).ok_or_else(|| {
            TilerError::NotFound(format!(
                "tile coordinate ({z}/{x}/{y}) out of range for TileMatrixSet '{tms}'"
            ))
        })?;
        let wgs = crate::geo::bbox_to_wgs84(tb, Some(&tms_def.crs_model()?))?;
        query_scenes_wgs84(mosaic, wgs, &list_params, None).await?
    };
    Ok(flatten_grouped_hrefs(&grouped))
}

/// Validate a MosaicJSON tile miss when `empty_as_200` is false: returns `404` outside mosaic
/// bounds or `204 No Content` inside mosaic bounds.
pub fn empty_mosaic_tile_error(
    mosaic: &ResolvedMosaic,
    tms: &str,
    z: u8,
    x: u32,
    y: u32,
    tile_wgs: [f64; 4],
) -> TilerError {
    let mb = mosaic.effective_bounds_wgs84();
    if !crate::stac::server_helpers::wgs84_boxes_intersect(tile_wgs, mb) {
        return TilerError::NotFound(format!(
            "Tile {tms}/{z}/{x}/{y} is outside mosaic bounds [{:.6}, {:.6}, {:.6}, {:.6}]",
            mb[0], mb[1], mb[2], mb[3]
        ));
    }
    TilerError::NoContent
}

/// Build `/mosaic*/bounds` JSON response: the bounds and the CRS they are in, which is WGS84
/// unless `bounds_crs` (a CRS and its EPSG code) asks for a reprojection.
pub fn build_mosaic_bounds_json(
    mosaic: &ResolvedMosaic,
    bounds_crs: Option<(&cogzilla_proj::CrsModel, u16)>,
) -> Result<Value, TilerError> {
    let bounds_opt = match mosaic.bounds_wgs84() {
        Some(b) => Some(match bounds_crs {
            Some((dst, _)) => crate::stac::server_helpers::reproject_wgs84_bounds(b, dst)?,
            None => b,
        }),
        None => None,
    };
    let crs = format!("http://www.opengis.net/def/crs/EPSG/0/{}", bounds_crs.map_or(4326, |(_, epsg)| epsg));
    Ok(match mosaic {
        ResolvedMosaic::MosaicJson(_) => json!({ "bounds": bounds_opt, "crs": crs }),
        ResolvedMosaic::Catalog { catalog } => json!({ "bounds": bounds_opt, "crs": crs, "scenes": catalog.len() }),
    })
}

/// Query flattened scene asset hrefs intersecting a point `(lon, lat)`.
pub async fn query_mosaic_point_assets(
    mosaic: &ResolvedMosaic,
    lon: f64,
    lat: f64,
    params: &CatalogFilterParams,
) -> Result<Vec<String>, TilerError> {
    let (mx, my) = cogzilla_proj::CrsModel::Epsg3857.from_lonlat_deg(lon, lat);
    let mut list_params = params.clone();
    list_params.allow_coverage_pruning = false;
    let catalog = mosaic.as_catalog();
    let allow_flat_fallback = !mosaic.supports_named_assets();
    let q = list_params.to_catalog_query_with_wgs84(
        [mx - 1e-6, my - 1e-6, mx + 1e-6, my + 1e-6],
        [lon, lat, lon, lat],
        None,
    );
    let scenes = catalog
        .query_scenes_3857_async(&q)
        .await
        .map_err(crate::mosaic::engine::catalog_err_to_tiler)?;
    let grouped: Vec<Vec<String>> = scenes
        .into_iter()
        .filter_map(|sc| {
            sc.resolve_hrefs(&list_params.assets, allow_flat_fallback)
                .filter(|hrefs| !hrefs.is_empty())
        })
        .collect();
    Ok(flatten_grouped_hrefs(&grouped))
}

/// Validate a POST `/mosaicjson/validate` body and return its parsed raw JSON.
pub fn validate_mosaicjson_bytes(body: &[u8]) -> Result<Value, TilerError> {
    let text = std::str::from_utf8(body)
        .map_err(|e| TilerError::BadRequest(format!("invalid UTF-8 body: {e}")))?;
    let mj = cogzilla_catalog::MosaicJsonCatalog::from_json_str(text)?;
    Ok(mj.raw_json)
}

/// Validate zoom and `?url=` count for dynamic `/mosaic/tiles/{z}/{x}/{y}`.
pub fn validate_dynamic_mosaic_tile_urls(z: u8, urls: &[String]) -> Result<(), TilerError> {
    if z > 30 {
        return Err(TilerError::BadRequest(format!(
            "invalid zoom level z={z} (expected 0..=30)"
        )));
    }
    if urls.is_empty() {
        return Err(TilerError::BadRequest(
            "missing required 'url' parameter(s) for mosaic tiles".into(),
        ));
    }
    if urls.len() > 16 {
        return Err(TilerError::BadRequest(format!(
            "too many 'url' parameters ({}; max 16)",
            urls.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_parquet::compact::{CompactType, CompactWriter};
    use cogzilla_parquet::{PARQUET_MAGIC, PhysicalType, Repetition};

    fn build_minimal_stac_geoparquet(bbox: [f64; 4]) -> Vec<u8> {
        let mut pfile = Vec::from(*PARQUET_MAGIC);
        let mut fmd = CompactWriter::new();
        let mut fl = 0;
        fmd.write_i32_field(&mut fl, 1, 2);
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 11);
        let write_group = |w: &mut CompactWriter, name: &str, rep: Repetition, kids: i32| {
            let mut l = 0;
            w.write_i32_field(&mut l, 3, rep as i32);
            w.write_str_field(&mut l, 4, name);
            w.write_i32_field(&mut l, 5, kids);
            w.write_stop();
        };
        let write_leaf = |w: &mut CompactWriter, name: &str, pt: PhysicalType, rep: Repetition| {
            let mut l = 0;
            w.write_i32_field(&mut l, 1, pt as i32);
            w.write_i32_field(&mut l, 3, rep as i32);
            w.write_str_field(&mut l, 4, name);
            w.write_stop();
        };
        write_group(&mut fmd, "schema", Repetition::Required, 2);
        write_group(&mut fmd, "bbox", Repetition::Required, 4);
        write_leaf(&mut fmd, "xmin", PhysicalType::Double, Repetition::Required);
        write_leaf(&mut fmd, "ymin", PhysicalType::Double, Repetition::Required);
        write_leaf(&mut fmd, "xmax", PhysicalType::Double, Repetition::Required);
        write_leaf(&mut fmd, "ymax", PhysicalType::Double, Repetition::Required);
        write_group(&mut fmd, "assets", Repetition::Optional, 1);
        write_group(&mut fmd, "key_value", Repetition::Repeated, 2);
        write_leaf(&mut fmd, "key", PhysicalType::ByteArray, Repetition::Required);
        write_group(&mut fmd, "value", Repetition::Optional, 1);
        write_leaf(&mut fmd, "href", PhysicalType::ByteArray, Repetition::Required);

        fmd.write_i64_field(&mut fl, 3, 0);
        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 0);

        let geo_json = json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "geometry_types": ["Polygon"],
                    "crs": { "id": { "authority": "OGC", "code": "CRS84" }, "name": "WGS 84 (CRS84)" },
                    "bbox": bbox
                }
            }
        });
        fmd.write_field_hdr(&mut fl, 5, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 1);
        let mut kl = 0;
        fmd.write_str_field(&mut kl, 1, "geo");
        fmd.write_str_field(&mut kl, 2, &geo_json.to_string());
        fmd.write_stop();
        fmd.write_stop();

        pfile.extend_from_slice(&fmd.buf);
        pfile.extend_from_slice(&(fmd.buf.len() as u32).to_le_bytes());
        pfile.extend_from_slice(PARQUET_MAGIC);
        pfile
    }

    #[tokio::test]
    async fn bounded_geoparquet_cache_evicts_lru_without_clear_all_storm() {
        let store = Arc::new(cogzilla_io::MemoryByteStore::new());
        let cache: BoundedGeoparquetCache<cogzilla_io::MemoryByteStore> =
            BoundedGeoparquetCache::default();

        for i in 0..=MAX_GEOPARQUET_CACHE_ENTRIES {
            let uri = format!("https://example.com/catalogs/cat-{i}.parquet");
            let blob = build_minimal_stac_geoparquet([i as f64, 0.0, (i + 1) as f64, 1.0]);
            store.insert(&uri, blob);
        }

        // Fill cache to exact capacity (64).
        for i in 0..MAX_GEOPARQUET_CACHE_ENTRIES {
            let uri = format!("https://example.com/catalogs/cat-{i}.parquet");
            resolve_geoparquet_catalog_cached(&cache, &store, &uri, GeoparquetOptions::default())
                .await
                .unwrap();
        }
        assert_eq!(cache.len(), MAX_GEOPARQUET_CACHE_ENTRIES);

        // Touch entry 0 so entry 1 becomes least-recently-used.
        let key0 = "https://example.com/catalogs/cat-0.parquet";
        let key1 = "https://example.com/catalogs/cat-1.parquet";
        let hit0 =
            resolve_geoparquet_catalog_cached(&cache, &store, key0, GeoparquetOptions::default())
                .await
                .unwrap();
        assert_eq!(hit0.bounds_wgs84(), Some([0.0, 0.0, 1.0, 1.0]));

        // Insert 65th catalog: only entry 1 should be evicted, leaving all other 63 + new warm.
        let key_new = format!(
            "https://example.com/catalogs/cat-{MAX_GEOPARQUET_CACHE_ENTRIES}.parquet"
        );
        resolve_geoparquet_catalog_cached(&cache, &store, &key_new, GeoparquetOptions::default())
            .await
            .unwrap();

        assert_eq!(cache.len(), MAX_GEOPARQUET_CACHE_ENTRIES);
        assert!(cache.contains_key(key0), "recently accessed catalog must stay cached");
        assert!(cache.has_validator(key0));
        assert!(!cache.contains_key(key1), "LRU catalog must be evicted");
        assert!(!cache.has_validator(key1), "evicted catalog validator must be removed");
        assert!(cache.contains_key(&key_new), "newly inserted catalog must be cached");
        assert!(cache.has_validator(&key_new));
        for i in 2..MAX_GEOPARQUET_CACHE_ENTRIES {
            let k = format!("https://example.com/catalogs/cat-{i}.parquet");
            assert!(cache.contains_key(&k), "warm catalog {k} must not be cleared");
        }
    }

    #[tokio::test]
    async fn geoparquet_cache_and_validators_are_isolated_per_tiler_context_and_cleared_together() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "cogzilla-gp-iso-{}-{nanos}.parquet",
            std::process::id()
        ));
        let uri = path.to_str().unwrap();
        std::fs::write(&path, build_minimal_stac_geoparquet([1.0, 2.0, 3.0, 4.0])).unwrap();

        let store_a = Arc::new(cogzilla_io::CogStore::new(1024 * 1024));
        let store_b = Arc::new(cogzilla_io::CogStore::new(1024 * 1024));
        let ctx_a = TilerContext::from_cog_store((*store_a).clone());
        let ctx_b = TilerContext::from_cog_store((*store_b).clone());

        let cat_a = resolve_geoparquet_catalog_cached(
            &ctx_a.catalog_caches.geoparquet_cache,
            &store_a,
            uri,
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        let cat_b = resolve_geoparquet_catalog_cached(
            &ctx_b.catalog_caches.geoparquet_cache,
            &store_b,
            uri,
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();

        assert!(!Arc::ptr_eq(&cat_a, &cat_b));
        assert_eq!(cat_a.bounds_wgs84(), Some([1.0, 2.0, 3.0, 4.0]));
        assert_eq!(cat_b.bounds_wgs84(), Some([1.0, 2.0, 3.0, 4.0]));
        assert!(ctx_a.catalog_caches.geoparquet_cache.has_validator(uri));
        assert!(ctx_b.catalog_caches.geoparquet_cache.has_validator(uri));

        // Clearing ctx_a must clear its geoparquet cache + validator without affecting ctx_b.
        ctx_a.catalog_caches.clear();
        assert!(ctx_a.catalog_caches.geoparquet_cache.is_empty());
        assert!(!ctx_a.catalog_caches.geoparquet_cache.has_validator(uri));
        assert_eq!(ctx_b.catalog_caches.geoparquet_cache.len(), 1);
        assert!(ctx_b.catalog_caches.geoparquet_cache.has_validator(uri));

        // Modifying the local file on disk must invalidate ctx_b's cached entry via its validator.
        std::fs::write(
            &path,
            build_minimal_stac_geoparquet([10.0, 20.0, 30.0, 40.0]),
        )
        .unwrap();
        let cat_b_updated = resolve_geoparquet_catalog_cached(
            &ctx_b.catalog_caches.geoparquet_cache,
            &store_b,
            uri,
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(cat_b_updated.bounds_wgs84(), Some([10.0, 20.0, 30.0, 40.0]));
    }

    #[tokio::test]
    async fn local_hive_directory_validator_revalidates_on_partition_replace_and_add() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "cogzilla-hive-reval-{}-{nanos}",
            std::process::id()
        ));
        let part1_dir = root.join("part=1");
        std::fs::create_dir_all(&part1_dir).unwrap();
        let p1_path = part1_dir.join("p1.parquet");
        std::fs::write(&p1_path, build_minimal_stac_geoparquet([1.0, 2.0, 3.0, 4.0])).unwrap();

        let dir_uri = format!("{}/", root.to_str().unwrap());
        let store = Arc::new(cogzilla_io::CogStore::new(1024 * 1024));
        let cache: BoundedGeoparquetCache = BoundedGeoparquetCache::default();

        // First open: 1 partition.
        let cat1 = resolve_geoparquet_catalog_cached(
            &cache,
            &store,
            &dir_uri,
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(cat1.partition_count(), 1);

        // Unchanged directory must hit the cache.
        let cat1_again = resolve_geoparquet_catalog_cached(
            &cache,
            &store,
            &dir_uri,
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        assert!(Arc::ptr_eq(&cat1, &cat1_again));

        // Replace part=1/p1.parquet in place (via rename to guarantee inode/mtime change) ->
        // directory validator must detect the change and reopen a fresh GeoparquetCatalog.
        let p1_tmp = part1_dir.join("p1.parquet.tmp");
        std::fs::write(&p1_tmp, build_minimal_stac_geoparquet([10.0, 10.0, 15.0, 15.0])).unwrap();
        std::fs::rename(&p1_tmp, &p1_path).unwrap();

        let cat2 = resolve_geoparquet_catalog_cached(
            &cache,
            &store,
            &dir_uri,
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        assert!(!Arc::ptr_eq(&cat1, &cat2));
        assert_ne!(cat1.cache_generation(), cat2.cache_generation());
        assert_eq!(cat2.partition_count(), 1);

        // Add part=2/p2.parquet: must invalidate and discover the new partition immediately.
        let part2_dir = root.join("part=2");
        std::fs::create_dir_all(&part2_dir).unwrap();
        std::fs::write(
            part2_dir.join("p2.parquet"),
            build_minimal_stac_geoparquet([20.0, 20.0, 25.0, 25.0]),
        )
        .unwrap();

        let cat3 = resolve_geoparquet_catalog_cached(
            &cache,
            &store,
            &dir_uri,
            GeoparquetOptions::default(),
        )
        .await
        .unwrap();
        assert!(!Arc::ptr_eq(&cat2, &cat3));
        assert_ne!(cat2.cache_generation(), cat3.cache_generation());
        assert_eq!(cat3.partition_count(), 2);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn geoparquet_polar_and_dateline_geographic_queries_1884() {
        use std::collections::BTreeMap;

        struct Wgs84Catalog(Vec<([f64; 4], &'static str)>);

        impl SceneCatalog for Wgs84Catalog {
            fn query_bbox_3857(&self, _: f64, _: f64, _: f64, _: f64) -> Vec<String> {
                Vec::new()
            }

            fn query_scenes_3857_async<'a>(
                &'a self,
                q: &'a CatalogQuery,
            ) -> std::pin::Pin<
                Box<
                    dyn std::future::Future<
                            Output = Result<Vec<CatalogScene>, cogzilla_catalog::CatalogError>,
                        > + Send
                        + 'a,
                >,
            > {
                Box::pin(async move {
                    let q_wgs = q
                        .wgs84_bbox
                        .expect("geographic query must populate CatalogQuery::wgs84_bbox");
                    let out = self
                        .0
                        .iter()
                        .filter(|(bb, _)| {
                            bb[0] <= q_wgs[2]
                                && bb[2] >= q_wgs[0]
                                && bb[1] <= q_wgs[3]
                                && bb[3] >= q_wgs[1]
                        })
                        .map(|(bb, href)| {
                            let mut assets = BTreeMap::new();
                            assets.insert("visual".to_string(), (*href).to_string());
                            CatalogScene {
                                id: None,
                                collection: None,
                                bbox_wgs84: Some(*bb),
                                assets,
                            }
                        })
                        .collect();
                    Ok(out)
                })
            }

            fn supports_named_assets(&self) -> bool {
                true
            }

            fn len(&self) -> usize {
                self.0.len()
            }
        }

        let cat = Arc::new(Wgs84Catalog(vec![
            ([-20.0, 86.0, 20.0, 88.0], "https://example.com/north_polar.tif"),
            ([-20.0, -88.0, 20.0, -86.0], "https://example.com/south_polar.tif"),
            ([-10.0, 40.0, 10.0, 45.0], "https://example.com/mid_lat.tif"),
            ([172.0, 86.0, 179.0, 88.0], "https://example.com/dateline_east_polar.tif"),
            ([-179.0, 86.0, -172.0, 88.0], "https://example.com/dateline_west_polar.tif"),
        ]));
        let mosaic = ResolvedMosaic::Catalog {
            catalog: cat as Arc<dyn SceneCatalog>,
        };
        let params = CatalogFilterParams {
            assets: vec!["visual".into()],
            ..Default::default()
        };

        // North polar bbox & point
        let (_, north_grouped) = query_scenes_wgs84(&mosaic, [-10.0, 86.5, 10.0, 87.5], &params, None)
            .await
            .unwrap();
        assert_eq!(
            flatten_grouped_hrefs(&north_grouped),
            vec!["https://example.com/north_polar.tif"]
        );
        assert_eq!(
            query_mosaic_point_assets(&mosaic, 0.0, 87.0, &params)
                .await
                .unwrap(),
            vec!["https://example.com/north_polar.tif"]
        );

        // South polar bbox & point
        let (_, south_grouped) = query_scenes_wgs84(&mosaic, [-10.0, -87.5, 10.0, -86.5], &params, None)
            .await
            .unwrap();
        assert_eq!(
            flatten_grouped_hrefs(&south_grouped),
            vec!["https://example.com/south_polar.tif"]
        );
        assert_eq!(
            query_mosaic_point_assets(&mosaic, 0.0, -87.0, &params)
                .await
                .unwrap(),
            vec!["https://example.com/south_polar.tif"]
        );

        // Ordinary mid-latitude geographic control
        let (_, mid_grouped) = query_scenes_wgs84(&mosaic, [-5.0, 41.0, 5.0, 44.0], &params, None)
            .await
            .unwrap();
        assert_eq!(
            flatten_grouped_hrefs(&mid_grouped),
            vec!["https://example.com/mid_lat.tif"]
        );

        // Dateline-crossing polar bbox (e > 180, w > e, and w < -180 forms)
        for dl_bbox in [
            [170.0, 86.5, 190.0, 87.5],
            [170.0, 86.5, -170.0, 87.5],
            [-190.0, 86.5, -170.0, 87.5],
        ] {
            let (_, dl_grouped) = query_scenes_wgs84(&mosaic, dl_bbox, &params, None)
                .await
                .unwrap();
            let hrefs = flatten_grouped_hrefs(&dl_grouped);
            assert_eq!(
                hrefs,
                vec![
                    "https://example.com/dateline_east_polar.tif",
                    "https://example.com/dateline_west_polar.tif",
                ],
                "dateline bbox {dl_bbox:?}"
            );
        }

        // Non-intersecting polar point & bbox return empty
        let (_, miss_grouped) = query_scenes_wgs84(&mosaic, [50.0, 86.5, 60.0, 87.5], &params, None)
            .await
            .unwrap();
        assert!(miss_grouped.is_empty());
        assert!(
            query_mosaic_point_assets(&mosaic, 50.0, 87.0, &params)
                .await
                .unwrap()
                .is_empty()
        );

        // Polar TileMatrixSets (`WGS1984Quad` and `UPSArcticWGS84Quad`) find the north polar scene
        let wgs_tile_assets =
            query_mosaic_tile_assets(&mosaic, "WGS1984Quad", 0, 0, 0, 0.0, 256, &params)
                .await
                .unwrap();
        assert!(
            wgs_tile_assets.contains(&"https://example.com/north_polar.tif".to_string()),
            "WGS1984Quad/0/0/0 should include north polar scene, got {wgs_tile_assets:?}"
        );
        let ups_tile_assets =
            query_mosaic_tile_assets(&mosaic, "UPSArcticWGS84Quad", 0, 0, 0, 0.0, 256, &params)
                .await
                .unwrap();
        assert!(
            ups_tile_assets.contains(&"https://example.com/north_polar.tif".to_string()),
            "UPSArcticWGS84Quad/0/0/0 should include north polar scene, got {ups_tile_assets:?}"
        );
    }
}
