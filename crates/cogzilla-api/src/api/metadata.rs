//! HTTP metadata document builders (WMTS 1.0.0, TileJSON 3.0.0, and Zarr OGC Tilesets).

use cogzilla_tiler::deps::io::OpenedCog;
use cogzilla_tiler::deps::tms::{
    ALL_TMS, TileJsonSpec, TmsDef, WmtsCapabilitiesSpec, WmtsLayerSpec, build_tilejson_3,
    build_wmts_capabilities_xml, wmts_media_type,
};
use cogzilla_tiler::deps::zarr::ZarrGeo;
use cogzilla_tiler::ortho::{OrthoOptions, cog_tms_zoom_range_with_ortho, resolve_cog_rpc};
use cogzilla_tiler::zarr::zoom_range_for_zarr_geo;
use cogzilla_tiler::{CogBlockStore, TilerContext, TilerError};
use serde_json::{Value, json};

use super::normalize_http_origin;
use super::parsing::filter_tile_template_query;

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
    } = *params;
    let origin = normalize_http_origin(host);
    let scale_str = if tile_scale > 1 {
        format!("@{tile_scale}x")
    } else {
        String::new()
    };
    let media_type = wmts_media_type(tile_format);
    let q_tile = if tile_query.is_empty() {
        String::new()
    } else {
        format!("?{tile_query}")
    };
    let q_cap = if capabilities_query.is_empty() {
        String::new()
    } else {
        format!("?{capabilities_query}")
    };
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
            identifier: if multi { tms } else { "cogeo" },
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

    build_wmts_capabilities_xml(&WmtsCapabilitiesSpec {
        service_title: title,
        capabilities_url: &capabilities_url,
        tile_base_url: &tile_base,
        tile_scale,
        use_epsg,
        layers: &layers,
    })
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
    let _ = engine.get_or_build_crs_arc(cog)?;
    let full = cog.index.full_res();
    let bounds = if let Some(resolved) = resolve_cog_rpc(cog, ortho)? {
        resolved
            .model
            .wgs84_bounds(full.width, full.height, resolved.base_height)
    } else {
        engine.cached_wgs84_bounds(cog)?
    };
    let (minzoom, maxzoom) = cog_tms_zoom_range_with_ortho(engine, cog, tms, ortho)?;
    let origin = normalize_http_origin(host);
    let tile_url = if raw_query.is_empty() {
        format!("{origin}/cog/tiles/{tms}/{{z}}/{{x}}/{{y}}")
    } else {
        format!("{origin}/cog/tiles/{tms}/{{z}}/{{x}}/{{y}}?{raw_query}")
    };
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
    let mut tj = build_tilejson_3(&TileJsonSpec {
        name: Some(&cog.uri),
        version: "1.0.0",
        tiles: vec![tile_url],
        minzoom: i64::from(minzoom),
        maxzoom: i64::from(maxzoom),
        bounds,
    });
    if let Some(obj) = tj.as_object_mut() {
        obj.insert("raster_layers".into(), json!({}));
        obj.insert("band_descriptions".into(), json!(band_descriptions));
        obj.insert("data_type".into(), json!(full.sample_type.numpy_name()));
    }
    Ok(tj)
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
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    build_tilejson_3(&TileJsonSpec {
        name: Some(item_id),
        version: "1.0.0",
        tiles: vec![format!("{origin}/{stac_prefix}/tiles/{tms}/{{z}}/{{x}}/{{y}}{qs}")],
        minzoom: i64::from(minz),
        maxzoom: i64::from(maxz),
        bounds: wgs,
    })
}

/// Build the OGC Tilesets list JSON for `/zarr/tiles`.
pub fn build_zarr_tileset_list_json(geo: &ZarrGeo, host: &str, raw_query: &str) -> Value {
    let origin = normalize_http_origin(host);
    let wgs84 = geo.wgs84_bounds();
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let tilesets: Vec<Value> = ALL_TMS
        .iter()
        .map(|tms| {
            json!({
                "title": format!("Zarr tileset ({})", tms.id),
                "dataType": "map",
                "crs": tms.crs_uri,
                "tileMatrixSetURI": format!("http://www.opengis.net/def/tilematrixset/OGC/1.0/{}", tms.id),
                "boundingBox": {
                    "lowerLeft": [wgs84[0], wgs84[1]],
                    "upperRight": [wgs84[2], wgs84[3]],
                    "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
                },
                "links": [
                    {
                        "href": format!("{origin}/zarr/tiles/{}{qs}", tms.id),
                        "rel": "self",
                        "type": "application/json",
                    },
                    {
                        "href": format!("{origin}/zarr/tiles/{}/{{z}}/{{x}}/{{y}}{qs}", tms.id),
                        "rel": "item",
                        "templated": true,
                    },
                ],
            })
        })
        .collect();
    json!({ "tilesets": tilesets })
}

/// Build an OGC Tileset JSON document for `/zarr/tiles/{tms}`.
pub fn build_zarr_tileset_json(
    tms: &TmsDef,
    geo: &ZarrGeo,
    host: &str,
    raw_query: &str,
) -> Value {
    let origin = normalize_http_origin(host);
    let wgs84 = geo.wgs84_bounds();
    let (minz, maxz) = zoom_range_for_zarr_geo(tms, geo);
    let limits: Vec<Value> = (minz..=maxz)
        .filter_map(|z| {
            let m = tms.matrix(z)?;
            let (min_col, max_col, min_row, max_row) = tms.tile_limits_for_wgs84_bounds(m, wgs84);
            Some(json!({
                "tileMatrix": m.id,
                "minTileRow": min_row,
                "maxTileRow": max_row,
                "minTileCol": min_col,
                "maxTileCol": max_col,
            }))
        })
        .collect();
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    json!({
        "title": format!("Zarr tileset ({})", tms.id),
        "dataType": "map",
        "crs": tms.crs_uri,
        "tileMatrixSetURI": format!("http://www.opengis.net/def/tilematrixset/OGC/1.0/{}", tms.id),
        "tileMatrixSetLimits": limits,
        "boundingBox": {
            "lowerLeft": [wgs84[0], wgs84[1]],
            "upperRight": [wgs84[2], wgs84[3]],
            "crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
        },
        "links": [
            {
                "href": format!("{origin}/zarr/tiles/{}{qs}", tms.id),
                "rel": "self",
                "type": "application/json",
            },
            {
                "href": format!("{origin}/zarr/tiles/{}/{{z}}/{{x}}/{{y}}{qs}", tms.id),
                "rel": "item",
                "templated": true,
            },
        ],
    })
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
    let qs = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let tile_url = format!("{origin}/zarr/tiles/{}/{{z}}/{{x}}/{{y}}{qs}", tms.id);
    build_tilejson_3(&TileJsonSpec {
        name: Some(var_name),
        version: "1.0.0",
        tiles: vec![tile_url],
        minzoom: i64::from(minz),
        maxzoom: i64::from(maxz),
        bounds: wgs84,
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
    let ZarrWmtsOptions {
        host,
        raw_query,
        tile_format,
        tile_scale,
        use_epsg,
    } = *opts;
    let origin = normalize_http_origin(host);
    let wgs84 = geo.wgs84_bounds();
    let (minz, maxz) = zoom_range_for_zarr_geo(tms, geo);
    let eff_fmt = if tile_format.is_empty() {
        "png"
    } else {
        tile_format
    };
    let scale = tile_scale.clamp(1, 4);
    let scale_str = if scale > 1 {
        format!("@{scale}x")
    } else {
        String::new()
    };
    let tile_q = filter_tile_template_query(raw_query);
    let q_tile = if tile_q.is_empty() {
        String::new()
    } else {
        format!("?{tile_q}")
    };
    let q_cap = if raw_query.is_empty() {
        String::new()
    } else {
        format!("?{raw_query}")
    };
    let capabilities_url = format!("{origin}/zarr/{}/WMTSCapabilities.xml{q_cap}", tms.id);
    let tile_base_url = format!("{origin}/zarr/tiles/{}", tms.id);
    let tile_template = format!(
        "{origin}/zarr/tiles/{}/{{TileMatrix}}/{{TileCol}}/{{TileRow}}{scale_str}.{eff_fmt}{q_tile}",
        tms.id
    );
    let layer = WmtsLayerSpec {
        title: var_name,
        identifier: var_name,
        style_id: "default",
        style_title: None,
        bounds: wgs84,
        tms_id: tms.id,
        minzoom: minz,
        maxzoom: maxz,
        media_type: wmts_media_type(eff_fmt),
        tile_template,
    };
    build_wmts_capabilities_xml(&WmtsCapabilitiesSpec {
        service_title: var_name,
        capabilities_url: &capabilities_url,
        tile_base_url: &tile_base_url,
        tile_scale: scale,
        use_epsg,
        layers: &[layer],
    })
}
