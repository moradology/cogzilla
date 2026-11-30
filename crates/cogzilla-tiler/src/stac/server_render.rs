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
