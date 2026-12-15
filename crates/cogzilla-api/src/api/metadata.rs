//! HTTP metadata document builders (WMTS 1.0.0, TileJSON 3.0.0, and Zarr OGC Tilesets).

use cogzilla_tiler::OpenedCog;
use cogzilla_tiler::ZarrGeo;
use cogzilla_tiler::ortho::{OrthoOptions, cog_tms_zoom_range_with_ortho, resolve_cog_rpc};
use cogzilla_tiler::zarr::zoom_range_for_zarr_geo;
use cogzilla_tiler::{ALL_TMS, TmsDef};
use cogzilla_tiler::{CogBlockStore, TilerContext, TilerError};
use serde_json::{Value, json};

use super::normalize_http_origin;
use super::ogc_docs::{
    CRS84_URI, OgcTilesetSpec, build_ogc_tileset_doc, build_ogc_tilesets_list_doc,
    tile_matrix_limits_json,
};
pub use super::ogc_docs::{
    TileJsonSpec, WmtsCapabilitiesSpec, WmtsLayerSpec, build_tilejson_3,
    build_wmts_capabilities_xml, wmts_media_type,
};
use super::parsing::{filter_tile_template_query, parse_u32_like, percent_decode, query_key};

/// Shared parameters for building an OGC WMTS 1.0.0 `WMTSCapabilities.xml` document.
#[derive(Debug, Clone, Copy)]
pub struct WmtsParams<'a> {
    pub host: &'a str,
    pub family: &'a str,
    pub title: &'a str,
    pub bounds: [f64; 4],
    pub tile_format: &'a str,
    pub tile_scale: u32,
    pub tile_query: &'a str,
    pub capabilities_query: &'a str,
    pub use_epsg: bool,
    /// Optional `<ows:Identifier>` override for single-layer capabilities (defaults to `"cogeo"`).
    pub layer_identifier: Option<&'a str>,
}

/// Build an OGC WMTS 1.0.0 `WMTSCapabilities.xml` document for `/cog`, `/stac`, or `/mosaicjson`
/// advertising a single TileMatrixSet.
pub fn build_wmts_capabilities(
    tms: &str,
    minzoom: u8,
    maxzoom: u8,
    params: &WmtsParams<'_>,
) -> String {
    build_wmts_capabilities_multi(&[(tms, minzoom, maxzoom)], Some(tms), params)
}

fn query_suffix(raw: &str) -> String {
    if raw.is_empty() {
        String::new()
    } else {
        format!("?{raw}")
    }
}

/// Build an OGC WMTS 1.0.0 `WMTSCapabilities.xml` document advertising one or more TileMatrixSets.
/// When `explicit_tms` is `None` (root `/{family}/WMTSCapabilities.xml`), advertises a `<Layer>`
/// and `<TileMatrixSet>` for every entry in `tms_entries` (all 13 supported TMSs).
pub fn build_wmts_capabilities_multi(
    tms_entries: &[(&str, u8, u8)],
    explicit_tms: Option<&str>,
    params: &WmtsParams<'_>,
) -> String {
    let WmtsParams {
        host,
        family,
        title,
        bounds,
        tile_format,
        tile_scale,
        tile_query,
        capabilities_query,
        use_epsg,
        layer_identifier,
    } = *params;
    let single_layer_id = layer_identifier.unwrap_or("cogeo");
    let origin = normalize_http_origin(host);
    let scale_str = if tile_scale > 1 {
        format!("@{tile_scale}x")
    } else {
        String::new()
    };
    let media_type = wmts_media_type(tile_format);
    let q_tile = query_suffix(tile_query);
    let q_cap = query_suffix(capabilities_query);
    let capabilities_url = if let Some(tms) = explicit_tms {
        format!("{origin}/{family}/{tms}/WMTSCapabilities.xml{q_cap}")
    } else {
        format!("{origin}/{family}/WMTSCapabilities.xml{q_cap}")
    };
    let tile_base = if let Some(tms) = explicit_tms {
        format!("{origin}/{family}/tiles/{tms}")
    } else {
        format!("{origin}/{family}/tiles")
    };
    let multi = explicit_tms.is_none() && tms_entries.len() > 1;

    let layer_titles: Vec<String> = tms_entries
        .iter()
        .map(|&(tms, _, _)| {
            if multi {
                format!("{title}_{tms}")
            } else {
                title.to_string()
            }
        })
        .collect();
    let layers: Vec<WmtsLayerSpec<'_>> = tms_entries
        .iter()
        .zip(&layer_titles)
        .map(|(&(tms, minzoom, maxzoom), layer_title)| WmtsLayerSpec {
            title: layer_title.as_str(),
            identifier: if multi { tms } else { single_layer_id },
            style_id: "default",
            style_title: None,
            bounds,
            tms_id: tms,
            minzoom,
            maxzoom,
            media_type,
            tile_template: format!(
                "{origin}/{family}/tiles/{tms}/{{TileMatrix}}/{{TileCol}}/{{TileRow}}{scale_str}.{tile_format}{q_tile}"
            ),
        })
        .collect();

    // Match tile rendering: an @Nx path scale wins, otherwise the last
    // explicit size in the forwarded query sets the absolute pixel width.
    let tile_size = if tile_scale > 1 {
        None
    } else {
        tile_query.split('&').rev().find_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            let multiplier = match query_key(key).as_ref() {
                "tile_size" | "tilesize" | "size" => 1,
                "scale" => 256,
                _ => return None,
            };
            parse_u32_like(&percent_decode(value))?
                .checked_mul(multiplier)
                .filter(|&n| n > 0)
        })
    };
    super::ogc_docs::build_wmts_xml_with_size(
        &WmtsCapabilitiesSpec {
            service_title: title,
            capabilities_url: &capabilities_url,
            tile_base_url: &tile_base,
            tile_scale,
            use_epsg,
            layers: &layers,
        },
        tile_size,
    )
}

/// TiTiler-compatible TileJSON 3.0.0 (`/cog/{tms}/tilejson.json`) honouring RPC orthorectification.
pub fn build_tilejson_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    host: &str,
    tms: &str,
    raw_query: &str,
    ortho: &OrthoOptions,
) -> Result<Value, TilerError> {
    Ok(build_tilejson_3(cog_tilejson_spec(
        engine, cog, host, tms, raw_query, ortho,
    )?))
}

pub(crate) fn cog_tilejson_spec<'a, S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &'a OpenedCog,
    host: &str,
    tms: &str,
    raw_query: &str,
    ortho: &OrthoOptions,
) -> Result<TileJsonSpec<'a>, TilerError> {
    let _ = engine.get_or_build_crs_arc(cog)?;
    let full = cog.index.full_res();
    let bounds = if let Some(resolved) = resolve_cog_rpc(cog, ortho)? {
        resolved
            .model
            .wgs84_bounds(full.width, full.height, resolved.base_height)
            .to_unwrapped_bounds()
            .to_array()
    } else {
        engine.cached_wgs84_bounds(cog)?
    };
    let (minzoom, maxzoom) = cog_tms_zoom_range_with_ortho(engine, cog, tms, ortho)?;
    let origin = normalize_http_origin(host);
    let qs = query_suffix(raw_query);
    let tile_url = format!("{origin}/cog/tiles/{tms}/{{z}}/{{x}}/{{y}}{qs}");
    let count = full.samples_per_pixel as usize;
    let band_descriptions: Vec<_> = (0..count)
        .map(|i| {
            let bname = format!("b{}", i + 1);
            let desc = cog
                .index
                .band_descriptions
                .get(i)
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| bname.clone());
            json!([bname, desc])
        })
        .collect();
    Ok(TileJsonSpec {
        name: Some(&cog.uri),
        version: "1.0.0",
        tiles: vec![tile_url],
        minzoom: i64::from(minzoom),
        maxzoom: i64::from(maxzoom),
        bounds,
        center: None,
        extras: vec![
            ("raster_layers", json!({})),
            ("band_descriptions", Value::Array(band_descriptions)),
            ("data_type", json!(full.sample_type.numpy_name())),
        ],
    })
}

/// Parameters for [`build_stac_zarr_tilejson`].
#[derive(Debug, Clone, Copy)]
pub struct StacZarrTileJsonParams<'a> {
    pub item_id: &'a str,
    pub host: &'a str,
    pub stac_prefix: &'a str,
    pub tms: &'a str,
    pub raw_query: &'a str,
    pub minz: u8,
    pub maxz: u8,
    pub wgs: [f64; 4],
}

/// Build a TileJSON 3.0.0 document for a Zarr asset served under a STAC route prefix.
pub fn build_stac_zarr_tilejson(params: &StacZarrTileJsonParams<'_>) -> Value {
    build_tilejson_3(stac_zarr_tilejson_spec(params))
}

pub(crate) fn stac_zarr_tilejson_spec<'a>(params: &StacZarrTileJsonParams<'a>) -> TileJsonSpec<'a> {
    let StacZarrTileJsonParams {
        item_id,
        host,
        stac_prefix,
        tms,
        raw_query,
        minz,
        maxz,
        wgs,
    } = *params;
    let origin = normalize_http_origin(host);
    let qs = query_suffix(raw_query);
    TileJsonSpec {
        name: Some(item_id),
        version: "1.0.0",
        tiles: vec![format!(
            "{origin}/{stac_prefix}/tiles/{tms}/{{z}}/{{x}}/{{y}}{qs}"
        )],
        minzoom: i64::from(minz),
        maxzoom: i64::from(maxz),
        bounds: wgs,
        center: None,
        extras: Vec::new(),
    }
}

fn build_zarr_tileset_entry(
    tms: &TmsDef,
    origin: &str,
    wgs84: [f64; 4],
    qs: &str,
    limits: Option<Vec<Value>>,
) -> Value {
    build_ogc_tileset_doc(OgcTilesetSpec {
        title: format!("Zarr tileset ({})", tms.id),
        crs: tms.crs_uri,
        bounds: wgs84,
        bbox_crs: CRS84_URI,
        id: Some(tms.id),
        tile_matrix_set_id: Some(tms.id),
        tile_matrix_set_uri: tms.uri.map(str::to_owned),
        access_constraints: Some("unclassified"),
        limits,
        links: vec![
            json!({ "href": format!("{origin}/zarr/tiles/{}{qs}", tms.id), "rel": "self", "type": "application/json" }),
            json!({ "href": format!("{origin}/zarr/tiles/{}/{{z}}/{{x}}/{{y}}{qs}", tms.id), "rel": "item", "templated": true }),
        ],
    })
}

/// Build the OGC Tilesets list JSON for `/zarr/tiles`.
pub fn build_zarr_tileset_list_json(geo: &ZarrGeo, host: &str, raw_query: &str) -> Value {
    let origin = normalize_http_origin(host);
    let wgs84 = geo.wgs84_bounds();
    let qs = query_suffix(raw_query);
    build_ogc_tilesets_list_doc(
        ALL_TMS
            .iter()
            .map(|tms| build_zarr_tileset_entry(tms, &origin, wgs84, &qs, None)),
    )
}

/// Build an OGC Tileset JSON document for `/zarr/tiles/{tms}`.
pub fn build_zarr_tileset_json(tms: &TmsDef, geo: &ZarrGeo, host: &str, raw_query: &str) -> Value {
    build_zarr_tileset_json_with_zoom(tms, geo, host, raw_query, None, None)
}

pub(crate) fn build_zarr_tileset_json_with_zoom(
    tms: &TmsDef,
    geo: &ZarrGeo,
    host: &str,
    raw_query: &str,
    minzoom_override: Option<u8>,
    maxzoom_override: Option<u8>,
) -> Value {
    let origin = normalize_http_origin(host);
    let wgs84 = geo.wgs84_bounds();
    let (def_min, def_max) = zoom_range_for_zarr_geo(tms, geo);
    let minz = minzoom_override.unwrap_or(def_min);
    let maxz = maxzoom_override.unwrap_or(def_max).max(minz);
    let limits: Vec<Value> = (minz..=maxz)
        .filter_map(|z| tms.matrix(z))
        .map(|m| tile_matrix_limits_json(m, wgs84))
        .collect();
    let qs = query_suffix(raw_query);
    build_zarr_tileset_entry(tms, &origin, wgs84, &qs, Some(limits))
}

/// Build a TileJSON 3.0 document for `/zarr/{tms}/tilejson.json`.
pub fn build_zarr_tilejson(
    tms: &TmsDef,
    geo: &ZarrGeo,
    var_name: &str,
    host: &str,
    raw_query: &str,
) -> Value {
    let origin = normalize_http_origin(host);
    let wgs84 = geo.wgs84_bounds();
    let (minz, maxz) = zoom_range_for_zarr_geo(tms, geo);
    let qs = query_suffix(raw_query);
    let tile_url = format!("{origin}/zarr/tiles/{}/{{z}}/{{x}}/{{y}}{qs}", tms.id);
    build_tilejson_3(TileJsonSpec {
        name: Some(var_name),
        version: "1.0.0",
        tiles: vec![tile_url],
        minzoom: i64::from(minz),
        maxzoom: i64::from(maxz),
        bounds: wgs84,
        center: None,
        extras: Vec::new(),
    })
}

/// Options for [`build_zarr_wmts_xml`].
#[derive(Debug, Clone, Copy)]
pub struct ZarrWmtsOptions<'a> {
    pub host: &'a str,
    pub raw_query: &'a str,
    pub tile_format: &'a str,
    pub tile_scale: u32,
    pub use_epsg: bool,
}

/// Build a WMTS 1.0.0 Capabilities XML document for `/zarr/{tms}/WMTSCapabilities.xml`.
pub fn build_zarr_wmts_xml(
    tms: &TmsDef,
    geo: &ZarrGeo,
    var_name: &str,
    opts: &ZarrWmtsOptions<'_>,
) -> String {
    build_zarr_wmts_xml_with_zoom(tms, geo, var_name, opts, None, None)
}

pub(crate) fn build_zarr_wmts_xml_with_zoom(
    tms: &TmsDef,
    geo: &ZarrGeo,
    var_name: &str,
    opts: &ZarrWmtsOptions<'_>,
    minzoom_override: Option<u8>,
    maxzoom_override: Option<u8>,
) -> String {
    let (def_min, def_max) = zoom_range_for_zarr_geo(tms, geo);
    let minz = minzoom_override.unwrap_or(def_min);
    let maxz = maxzoom_override.unwrap_or(def_max).max(minz);
    let tile_q = filter_tile_template_query(opts.raw_query);
    build_wmts_capabilities(
        tms.id,
        minz,
        maxz,
        &WmtsParams {
            host: opts.host,
            family: "zarr",
            title: var_name,
            bounds: geo.wgs84_bounds(),
            tile_format: if opts.tile_format.is_empty() {
                "png"
            } else {
                opts.tile_format
            },
            tile_scale: opts.tile_scale.clamp(1, 4),
            tile_query: &tile_q,
            capabilities_query: opts.raw_query,
            use_epsg: opts.use_epsg,
            layer_identifier: Some(var_name),
        },
    )
}

#[cfg(test)]
mod tests;
