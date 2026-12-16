//! Pure (wasm32-clean) STAC rendering and GeoJSON feature-stats helpers.

use cogzilla_proj::CrsModel;
use cogzilla_tms::GeoBox;
use serde_json::{Value, json};

use crate::error::TilerError;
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

/// Select `(dst_crs, out_bbox, epsg)` for a `/bbox` request.
pub fn select_bbox_target(
    bbox: [f64; 4],
    wgs_bbox: [f64; 4],
    resolved_dst_crs: Option<(CrsModel, u16)>,
    explicit_dst_crs: Option<(CrsModel, u16)>,
    coord_crs_epsg: Option<u16>,
    coord_crs_3857: bool,
) -> Result<(CrsModel, [f64; 4], u16), TilerError> {
    select_bbox_target_with_coord_crs(
        bbox,
        wgs_bbox,
        None,
        resolved_dst_crs,
        explicit_dst_crs,
        coord_crs_epsg,
        coord_crs_3857,
    )
}

/// Select `(dst_crs, out_bbox, epsg)` for a `/bbox` request, projecting directly from
/// `coord_crs` to `dst_crs` via [`cogzilla_proj::transform_extent_direct`] whenever `coord_crs`
/// is a projected CRS so no implicit WGS84 round-trip occurs (#3306).
pub fn select_bbox_target_with_coord_crs(
    bbox: [f64; 4],
    wgs_bbox: [f64; 4],
    coord_crs: Option<&CrsModel>,
    resolved_dst_crs: Option<(CrsModel, u16)>,
    explicit_dst_crs: Option<(CrsModel, u16)>,
    coord_crs_epsg: Option<u16>,
    coord_crs_3857: bool,
) -> Result<(CrsModel, [f64; 4], u16), TilerError> {
    if let Some((c, e)) = resolved_dst_crs
        .filter(|(_, e)| *e != 4326 && *e != 3857)
        .or(explicit_dst_crs)
    {
        let b = if coord_crs_epsg == Some(e) || coord_crs.is_some_and(|src| src == &c) {
            bbox
        } else if let Some(src) = coord_crs.filter(|src| !src.is_wgs84_degrees()) {
            cogzilla_proj::transform_extent_direct(
                cogzilla_raster::Bounds::from_array(bbox),
                src,
                &c,
            )
            .map(cogzilla_raster::Bounds::to_array)
            .ok_or_else(|| {
                TilerError::BadRequest("bbox could not be projected to target CRS".into())
            })?
        } else {
            reproject_wgs84_bounds(wgs_bbox, &c)?
        };
        Ok((c, b, e))
    } else if coord_crs_3857 {
        Ok((CrsModel::WEB_MERCATOR, bbox, 3857u16))
    } else {
        Ok((CrsModel::WGS84, wgs_bbox, 4326u16))
    }
}

/// Attach computed `statistics` onto a GeoJSON Feature or wrap a bare Geometry in a Feature.
pub fn attach_feature_statistics(mut geojson: Value, stats: Value) -> Value {
    if geojson.get("type").and_then(|v| v.as_str()) == Some("Feature") {
        if let Some(props) = geojson
            .get_mut("properties")
            .and_then(|v| v.as_object_mut())
        {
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

/// Single-asset fallback for native previews and the pansharpen target.
pub use crate::bbox::mixed_grid::target_grid_asset_index;

/// Size a window on the combined grid before applying query overrides or the cap.
pub fn shared_grid_window_dims(
    grid: &GeoBox,
    dst_crs: &CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
    max_size: u32,
    width: Option<u32>,
    height: Option<u32>,
) -> (u32, u32) {
    let (w, h) = crate::geo::grid_bbox_dims_in_crs_f64(
        &grid.affine,
        (grid.width, grid.height),
        true,
        &grid.crs,
        dst_crs,
        wgs_bbox,
        dst_bbox,
    );
    if width.is_some() || height.is_some() {
        crate::plan::dims::resolve_query_dims_f64(w, h, width, height)
    } else {
        preview_scaled_dims(
            w.round_ties_even() as u32,
            h.round_ties_even() as u32,
            max_size,
            None,
            None,
        )
    }
}

/// Keep the exact native footprint unless the caller requests a different CRS.
#[cfg(feature = "zonal")]
pub(super) fn scaled_preview_grid(
    native: GeoBox,
    dst: Option<&CrsModel>,
    max_size: u32,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<GeoBox, TilerError> {
    if let Some(dst) = dst.filter(|dst| **dst != native.crs) {
        let wgs = native.bounds_wgs84();
        let bbox = if !native.crs.is_wgs84_degrees() {
            cogzilla_proj::transform_extent_direct(
                cogzilla_raster::Bounds::from_array(native.bounds()),
                &native.crs,
                dst,
            )
            .map(cogzilla_raster::Bounds::to_array)
            .ok_or_else(|| {
                TilerError::BadRequest("bounds could not be projected to target CRS".into())
            })?
        } else {
            reproject_wgs84_bounds(wgs, dst)?
        };
        let (w, h) = shared_grid_window_dims(&native, dst, wgs, bbox, max_size, width, height);
        return Ok(GeoBox::from_bbox(bbox, dst.clone(), w, h)?);
    }
    let (w, h) = preview_scaled_dims(native.width, native.height, max_size, width, height);
    if (w, h) == (native.width, native.height) {
        return Ok(native);
    }
    Ok(GeoBox::from_bbox(native.bounds(), native.crs, w, h)?)
}

/// Fallback for multi-epoch statistics without a common native grid.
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
    } else if prim_epsg.is_some() && !matches!(prim_crs, CrsModel::WGS84) {
        prim_crs
    } else {
        CrsModel::WGS84
    };
    let eval_bbox = reproject_wgs84_bounds(eval_wgs, &eval_crs)?;
    let (out_w, out_h) = crate::plan::dims::bbox_aspect_dims(eval_bbox, max_size, req_w, req_h);
    Ok((eval_crs, eval_bbox, out_w, out_h))
}

pub use crate::plan::dims::preview_dims as preview_scaled_dims;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_bbox_target_with_coord_crs_avoids_wgs84_round_trip_3306() {
        let src = CrsModel::from_epsg(32610).expect("EPSG:32610");
        let dst = CrsModel::from_epsg(32611).expect("EPSG:32611");
        let bbox = [500_000.0, 4_100_000.0, 510_000.0, 4_110_000.0];
        // Deliberately pass a bogus WGS84 bbox to prove select_bbox_target_with_coord_crs
        // projects directly from `coord_crs` without round-tripping through `wgs_bbox`.
        let bogus_wgs = [0.0, 0.0, 1.0, 1.0];
        let (out_crs, out_bbox, epsg) = select_bbox_target_with_coord_crs(
            bbox,
            bogus_wgs,
            Some(&src),
            Some((dst.clone(), 32611)),
            Some((dst.clone(), 32611)),
            Some(32610),
            false,
        )
        .expect("direct projected transform");
        assert_eq!(out_crs, dst);
        assert_eq!(epsg, 32611);
        let expected = cogzilla_proj::transform_extent_direct(
            cogzilla_raster::Bounds::from_array(bbox),
            &src,
            &dst,
        )
        .unwrap()
        .to_array();
        for (a, b) in out_bbox.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "got {out_bbox:?}, expected {expected:?}");
        }
    }
}
