//! Pure (wasm32-clean) STAC rendering, tile routing, and GeoJSON feature-stats helpers.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::OutputFormat;
use cogzilla_proj::CrsModel;
use serde_json::{Value, json};

use crate::cog::{BandRequest, TileRequest};
use crate::error::TilerError;
use crate::multi_cog::cogs_share_base_grid;
use crate::stac::item::{AssetFormat, StacItem};
use crate::stac::server_helpers::reproject_wgs84_bounds;

/// Collect Zarr asset hrefs from one or more STAC items.
pub fn collect_zarr_asset_urls<'a>(items: impl Iterator<Item = &'a StacItem>) -> Vec<String> {
    items
        .flat_map(|item| {
            item.assets
                .values()
                .filter(|a| a.format == AssetFormat::Zarr)
                .map(|a| a.href.clone())
        })
        .collect()
}

/// Decide whether a pure-COG STAC tile request must use the general bbox/CRS renderer instead of
/// the fast WebMercator multi-COG tile path.
#[allow(clippy::too_many_arguments)]
pub fn needs_general_stac_tile(
    tms: &str,
    has_slot_bands: bool,
    buffer: f32,
    has_nodata: bool,
    has_custom_colormap: bool,
    return_mask: bool,
    has_color_formula: bool,
    has_embedded_palette: bool,
    treq: &TileRequest,
    cogs: &[Arc<OpenedCog>],
) -> bool {
    tms != "WebMercatorQuad"
        || has_slot_bands
        || buffer > 0.0
        || has_nodata
        || has_custom_colormap
        || (!return_mask
            && (matches!(treq.format, OutputFormat::Npy | OutputFormat::NpyF64)
                || cogs
                    .iter()
                    .any(|c| cogzilla_io::ifd_has_alpha_or_mask(c.index.full_res()))))
        || (has_color_formula
            && !matches!(
                treq.bands,
                BandRequest::Rgb { .. }
                    | BandRequest::SarRgb { .. }
                    | BandRequest::LuptonRgb { .. }
                    | BandRequest::CustomExprRgb { .. }
                    | BandRequest::Terrain { .. }
                    | BandRequest::Pansharpen { .. }
            ))
        || matches!(
            treq.bands,
            BandRequest::CustomExprRgb { .. }
                | BandRequest::CustomExprMulti { .. }
                | BandRequest::MultiBand { .. }
                | BandRequest::Pansharpen { .. }
        )
        || (treq.tile_size != 256 && treq.tile_size != 512)
        || has_embedded_palette
        || !cogs_share_base_grid(cogs)
}

/// Select `(dst_crs, out_bbox, epsg)` for a `/bbox` request.
pub fn select_bbox_target(
    bbox: [f64; 4],
    wgs_bbox: [f64; 4],
    resolved_dst_crs: Option<(CrsModel, u16)>,
    explicit_dst_crs: Option<(CrsModel, u16)>,
    coord_crs_epsg: Option<u16>,
    coord_crs_3857: bool,
) -> Result<(CrsModel, [f64; 4], u16), TilerError> {
    if let Some((c, e)) = resolved_dst_crs
        .filter(|(_, e)| *e != 4326 && *e != 3857)
        .or(explicit_dst_crs)
    {
        let b = if coord_crs_epsg == Some(e) {
            bbox
        } else {
            reproject_wgs84_bounds(wgs_bbox, &c)?
        };
        Ok((c, b, e))
    } else if coord_crs_3857 {
        Ok((CrsModel::Epsg3857, bbox, 3857u16))
    } else {
        Ok((CrsModel::Geographic, wgs_bbox, 4326u16))
    }
}

/// Attach computed `statistics` onto a GeoJSON Feature or wrap a bare Geometry in a Feature.
pub fn attach_feature_statistics(mut geojson: Value, stats: Value) -> Value {
    if geojson.get("type").and_then(|v| v.as_str()) == Some("Feature") {
        if let Some(props) = geojson.get_mut("properties").and_then(|v| v.as_object_mut()) {
            props.insert("statistics".into(), stats);
        } else if let Some(obj) = geojson.as_object_mut() {
            obj.insert("properties".into(), json!({"statistics": stats}));
        }
        geojson
    } else {
        json!({
            "type": "Feature",
            "geometry": geojson,
            "properties": { "statistics": stats },
        })
    }
}

/// Select the primary grid asset index for pansharpen or default asset 0.
pub fn target_grid_asset_index(asset_count: usize, bands: &BandRequest) -> usize {
    if let BandRequest::Pansharpen {
        bands_1based,
        band_count,
        ..
    } = bands
        && asset_count > 1
    {
        let last_idx = usize::from(*band_count).saturating_sub(1).min(4);
        return usize::from(bands_1based[last_idx].saturating_sub(1)).min(asset_count - 1);
    }
    0
}

/// Resolve the evaluation CRS, bbox, and dimensions for multi-epoch GET statistics.
pub fn select_multi_epoch_stats_grid(
    eval_wgs: [f64; 4],
    dst_crs: Option<&CrsModel>,
    prim_crs: CrsModel,
    prim_epsg: Option<u16>,
    max_size: u32,
    req_w: Option<u32>,
    req_h: Option<u32>,
) -> Result<(CrsModel, [f64; 4], u32, u32), TilerError> {
    let eval_crs = if let Some(dst) = dst_crs {
        dst.clone()
    } else if prim_epsg.is_some() && !matches!(prim_crs, CrsModel::Geographic) {
        prim_crs
    } else {
        CrsModel::Geographic
    };
    let eval_bbox = reproject_wgs84_bounds(eval_wgs, &eval_crs)?;
    let (def_w, def_h) = crate::stac::server_helpers::aspect_preserving_dims(eval_bbox, max_size);
    let (out_w, out_h) = crate::stac::server_helpers::resolve_query_dims(def_w, def_h, req_w, req_h);
    Ok((eval_crs, eval_bbox, out_w, out_h))
}

/// Compute aspect-preserving scaled preview dimensions from native `(full_w, full_h)`.
pub fn preview_scaled_dims(
    full_w: u32,
    full_h: u32,
    max_size: u32,
    req_w: Option<u32>,
    req_h: Option<u32>,
) -> (u32, u32) {
    let scale = (max_size as f64) / (full_w.max(full_h) as f64);
    crate::stac::server_helpers::resolve_query_dims(
        ((full_w as f64 * scale.min(1.0)).ceil() as u32).max(1),
        ((full_h as f64 * scale.min(1.0)).ceil() as u32).max(1),
        req_w,
        req_h,
    )
}

/// Build the `/stac/renders` collection JSON payload with self link.
pub fn build_renders_collection_json(
    host: &str,
    forwarded_prefix: &str,
    encoded_url: &str,
    renders_map: serde_json::Map<String, Value>,
) -> Value {
    let suffix = if !forwarded_prefix.is_empty() && !host.ends_with(forwarded_prefix) {
        forwarded_prefix
    } else {
        ""
    };
    let origin = if host.starts_with("http://") || host.starts_with("https://") {
        format!("{host}{suffix}")
    } else {
        format!("http://{host}{suffix}")
    };
    json!({
        "renders": Value::Object(renders_map),
        "links": [{
            "rel": "self",
            "type": "application/json",
            "href": format!("{origin}/stac/renders?url={encoded_url}"),
        }],
    })
}

/// Return the HTTP `Allow` header value for a known `/stac/*` sub-route invoked with an
/// unsupported method, or `None` if the sub-route is unknown (`404 Not Found`).
pub fn stac_allowed_methods(sub: &[&str]) -> Option<&'static str> {
    match sub {
        ["statistics"] => Some("GET, POST, HEAD"),
        [f] if *f == "feature" || f.starts_with("feature.") => Some("POST"),
        ["feature", _] | ["points"] | ["profile"] => Some("POST"),
        ["info"]
        | ["info.geojson"]
        | ["bounds"]
        | ["assets"]
        | ["asset_statistics"]
        | ["tiles"]
        | ["tiles", ..]
        | ["contours"]
        | ["point", _]
        | ["preview", ..]
        | ["bbox", ..]
        | ["map"]
        | ["viewer"]
        | ["renders"]
        | ["renders", _]
        | ["tilejson.json"]
        | [_, "tilejson.json"]
        | ["map.html"]
        | [_, "map.html"]
        | ["WMTSCapabilities.xml"]
        | [_, "WMTSCapabilities.xml"] => Some("GET, HEAD"),
        _ => None,
    }
}
