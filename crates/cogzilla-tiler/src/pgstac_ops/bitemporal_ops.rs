//! Multi-window temporal mosaic compositing (raster & point) for pgSTAC routes.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_kernel::pixel_selection::Selection;
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_zonal::PolygonMask;
use serde_json::Value;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::mosaic::bitemporal::{
    PointWindowAcc, TemporalComposite, TemporalRasterSpec, TemporalRasterWindow, WindowByteLimits,
    composite_temporal_raster_core, eval_temporal_window_point,
};
use crate::mosaic::fold::SceneErrorTracker;
use crate::ortho::OrthoOptions;
use crate::plan::RenderStyle;
use crate::point_batch::{CogPointSampleOptions, sample_cog_points_at_ifd_with_ortho};
use crate::stac::EpochFootprintMode;

use super::warp_math::{AssetSpec, MAX_HELD_BYTES, MAX_WORKING_BYTES, asset_bands};

/// Pre-resolved scenes for one temporal window (`t1`..`t4`).
#[derive(Debug)]
pub struct TemporalWindowScenes {
    pub selection: Selection,
    /// `(item_name, asset_hrefs)` in search order.
    pub scenes: Vec<(String, Vec<String>)>,
}

/// Parameters for [`composite_windows_raster`].
#[derive(Debug)]
pub struct TemporalRasterParams<'a> {
    pub assets: &'a [AssetSpec],
    pub asset_names: &'a [String],
    pub bidx: &'a [u16],
    pub expr_raw: &'a str,
    pub resampling: ResampleMode,
    pub reproject: ResampleMode,
    pub quality_expr: Option<&'a str>,
    pub nodata: Option<f64>,
    pub unscale: bool,
    pub bbox: [f64; 4],
    pub dst_crs: &'a CrsModel,
    pub dst_epsg: u16,
    pub out_w: u32,
    pub out_h: u32,
    pub poly_mask: Option<&'a PolygonMask>,
    pub max_scenes_per_tile: usize,
}

/// Composite each temporal window over `bbox` in `dst_crs` and evaluate `expr_raw` across epochs.
pub async fn composite_windows_raster<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    windows: &[TemporalWindowScenes],
    p: &TemporalRasterParams<'_>,
    apply_unscale: impl Fn(&mut RenderStyle, &[Arc<OpenedCog>]),
    reads_whole: impl Fn(&RenderStyle, SampleType) -> bool,
) -> Result<TemporalComposite, TilerError> {
    let n_epochs = windows.len().max(1);
    let limits = WindowByteLimits {
        working: if !tiler.working_mem_configured {
            MAX_WORKING_BYTES / n_epochs
        } else {
            usize::MAX
        },
        held: MAX_HELD_BYTES / n_epochs,
    };
    let core_windows: Vec<TemporalRasterWindow<'_>> = windows
        .iter()
        .map(|win| TemporalRasterWindow {
            selection: win.selection,
            scenes: win
                .scenes
                .iter()
                .take(p.max_scenes_per_tile)
                .map(|(label, hrefs)| (label.as_str(), hrefs.as_slice()))
                .collect(),
        })
        .collect();
    let spec = TemporalRasterSpec {
        tolerate_asset_failure: true,
        expr_raw: p.expr_raw,
        quality_expr: p.quality_expr,
        bidx: p.bidx,
        assets: Some(p.assets),
        asset_names: Some(p.asset_names),
        nodata: p.nodata,
        unscale: p.unscale,
        bbox: p.bbox,
        dst_crs: p.dst_crs,
        out_w: p.out_w,
        out_h: p.out_h,
        poly_mask: p.poly_mask,
        limits,
        empty_err: || TilerError::Empty,
    };
    composite_temporal_raster_core(
        tiler,
        &core_windows,
        &spec,
        |cog| {
            let same_crs = cog.index.geo_keys.projected_cs_type == Some(p.dst_epsg)
                || (p.dst_epsg == 4326 && cog.index.geo_keys.projected_cs_type.is_none());
            if same_crs { p.resampling } else { p.reproject }
        },
        apply_unscale,
        reads_whole,
    )
    .await
}

/// Point-composited temporal window result: `(values, band_names, orig_parts, used_assets)`.
pub type CompositeWindowsPointResult = (Vec<Value>, Vec<String>, Vec<String>, Vec<String>);

/// Composite each temporal window at `(lon, lat)` and evaluate `expr_raw` across epochs.
#[allow(clippy::too_many_arguments)]
pub async fn composite_windows_point<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    windows: &[TemporalWindowScenes],
    assets: &[AssetSpec],
    asset_names: &[String],
    asset_as_band: bool,
    expr_raw: &str,
    quality_expr: Option<&str>,
    nodata: Option<f64>,
    unscale: bool,
    lon: f64,
    lat: f64,
    mode: EpochFootprintMode,
    max_scenes_per_tile: usize,
) -> Result<CompositeWindowsPointResult, TilerError> {
    crate::mosaic::bitemporal::validate_window_quality_expr(
        windows.iter().map(|w| w.selection),
        quality_expr,
    )?;
    let Some(norm_lon) = cogzilla_proj::normalize_geographic_lon(lon) else {
        return Err(TilerError::Empty);
    };
    let ortho = OrthoOptions::default();
    let mut per_win_vals: Vec<Option<Vec<f64>>> = Vec::with_capacity(windows.len());
    let mut used_assets = Vec::new();

    let probe = crate::work::current_cancel_probe();
    for (w_idx, win) in windows.iter().enumerate() {
        let mut tracker = SceneErrorTracker::default();
        let mut acc = PointWindowAcc::new(win.selection, quality_expr);
        'scene: for (item_label, hrefs) in win.scenes.iter().take(max_scenes_per_tile) {
            probe.check()?;
            if assets.is_empty() || hrefs.len() != assets.len() {
                continue;
            }
            let mut scene_vals = Vec::new();
            let mut integer = !unscale;
            let mut absent = 0.0;
            for (spec, href) in assets.iter().zip(hrefs) {
                let cog = match tiler
                    .open_cog(href)
                    .await
                    .map(|c| tiler.with_nodata(&c, nodata))
                {
                    Ok(c) => c,
                    Err(err) => {
                        tracker.record_open_error(std::slice::from_ref(href), err, true, false)?;
                        continue 'scene;
                    }
                };
                integer &= cog.index.full_res().sample_type.storable_range().is_some();
                absent = crate::mosaic::fold::scene_absent_f64(nodata, &cog);
                let sampled = sample_cog_points_at_ifd_with_ortho(
                    tiler,
                    &cog,
                    &[(norm_lon, lat)],
                    &CogPointSampleOptions {
                        ifd_idx: 0,
                        selected_bands_1based: None,
                        resample: ResampleMode::Nearest,
                        unscale,
                        nodata_override: nodata,
                        max_blocks: 0,
                        ortho: &ortho,
                    },
                )
                .await;
                let sampled = match sampled {
                    Ok(s) if s.blocks_fetched > 0 => s,
                    Ok(_) => continue 'scene,
                    Err(e) => {
                        tracker.record_render_error(e, std::slice::from_ref(href), false)?;
                        continue 'scene;
                    }
                };
                let bands: Vec<f64> = sampled
                    .values_as_json_rows()
                    .into_iter()
                    .next()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|v| v.as_f64().unwrap_or(f64::NAN))
                    .collect();
                let (aplan, _) = asset_bands(spec, bands.len(), asset_as_band)?;
                aplan.pixel(&bands, &mut scene_vals);
            }
            probe.check()?;
            tracker.rendered_any = true;
            if acc
                .push(&scene_vals, integer, absent)?
                .record(&mut used_assets, w_idx, item_label)
            {
                break;
            }
        }
        tracker.check_temporal_window()?;
        per_win_vals.push(acc.finish());
    }

    let (out_vals, names, descs) =
        eval_temporal_window_point(per_win_vals, expr_raw, Some(asset_names), mode)?;
    Ok((out_vals, names, descs, used_assets))
}

pub use crate::encode::encode_raw_f32_or_npy;
pub use crate::mosaic::bitemporal::compute_temporal_feature_stats;

/// One temporal window's contribution to the tile cache signature: the normalised datetime key,
/// the pixel-selection name, and every scene as `(item_name, ordered resolved asset hrefs)`.
pub type TemporalWindowSig = (String, String, Vec<(String, Vec<String>)>);

/// Structural cache key for one resolved pgSTAC scene within a temporal window.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TemporalSceneKey {
    pub item_name: String,
    pub asset_hrefs: Box<[String]>,
}

/// Structural cache key for one pgSTAC temporal window (`t1`..`t4`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PgTemporalWindowKey {
    pub datetime_key: String,
    pub selection: String,
    pub scenes: Box<[TemporalSceneKey]>,
}

/// Structural cache key for a list of pgSTAC temporal windows.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PgTemporalWindowsKey {
    pub windows: Box<[PgTemporalWindowKey]>,
}

impl PgTemporalWindowsKey {
    /// Construct a structural key from [`TemporalWindowSig`] entries.
    pub fn from_sigs(entries: &[TemporalWindowSig]) -> Self {
        let windows = entries
            .iter()
            .map(|(dt_key, sel_name, scenes)| PgTemporalWindowKey {
                datetime_key: dt_key.clone(),
                selection: sel_name.clone(),
                scenes: scenes
                    .iter()
                    .map(|(name, hrefs)| TemporalSceneKey {
                        item_name: name.clone(),
                        asset_hrefs: hrefs.clone().into_boxed_slice(),
                    })
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self { windows }
    }

    /// Encode this structural key into an injective, length-prefixed string.
    ///
    /// Every variable-length field is length-prefixed (`{len}:{value}`) and every list carries its
    /// count, so no two distinct [`PgTemporalWindowsKey`] values can encode to the same string
    /// whatever characters the IDs or URLs contain.
    pub fn encode_canonical(&self) -> String {
        use std::fmt::Write as _;
        fn field(out: &mut String, s: &str) {
            let _ = write!(out, "{}:{s}", s.len());
        }
        let mut out = String::new();
        for (i, win) in self.windows.iter().enumerate() {
            let _ = write!(out, "t{}(dt=", i + 1);
            field(&mut out, &win.datetime_key);
            out.push_str(",ps=");
            field(&mut out, &win.selection);
            let _ = write!(out, ",scenes={}[", win.scenes.len());
            for scene in &win.scenes {
                out.push('(');
                field(&mut out, &scene.item_name);
                let _ = write!(out, ",hrefs={}[", scene.asset_hrefs.len());
                for h in &scene.asset_hrefs {
                    field(&mut out, h);
                }
                out.push_str("])");
            }
            out.push_str("]);");
        }
        out
    }
}

/// Build the per-window cache signature for temporal mosaic tiles.
///
/// The signature covers each scene's ordered resolved asset hrefs, not just its item name, so an
/// item whose asset moves to another URL gets a new key. Delegates to
/// [`PgTemporalWindowsKey::encode_canonical`].
pub fn temporal_window_cache_sig(entries: &[TemporalWindowSig]) -> String {
    PgTemporalWindowsKey::from_sigs(entries).encode_canonical()
}

/// Resolve output dimensions for a temporal bbox/feature composite from the first COG's resolution
/// (falling back to `fallback_dims` when no COG can be opened).
pub async fn resolve_temporal_part_dims<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    first_cog: Option<&str>,
    size: super::warp_math::PartSize,
    out_bbox: [f64; 4],
    dst_crs: &CrsModel,
    fallback_dims: impl FnOnce() -> (u32, u32),
) -> (u32, u32) {
    if let Some(u) = first_cog
        && let Ok(cog) = tiler.open_cog(u).await
    {
        let crs = tiler.get_or_build_crs(&cog).unwrap_or(CrsModel::WGS84);
        let res = super::warp_math::warped_resolution_crs(&crs, &cog, dst_crs).unwrap_or(1.0);
        let (w, h) = super::warp_math::part_dims(size, out_bbox, res);
        return (w.clamp(1, 4096) as u32, h.clamp(1, 4096) as u32);
    }
    fallback_dims()
}

/// Resolved tile geometry, buffered bbox, and destination CRS for a temporal tile request.
#[derive(Debug)]
pub struct TemporalTileGeom {
    pub z: u8,
    pub x: u32,
    pub y: u32,
    pub geom: Value,
    pub buf_bbox: [f64; 4],
    pub dst_crs: CrsModel,
}

/// Resolve tile geometry, buffered bounds, and CRS for either `WebMercatorQuad` or any other TMS.
/// Returns `Ok(None)` when the tile is out of bounds (HTTP 204).
pub fn resolve_temporal_tile_geom(
    tms_def: &'static cogzilla_tms::TmsDef,
    zs: &str,
    xs: &str,
    y: u32,
    buffer: f32,
    side: u32,
    buffered_3857: impl FnOnce(u8, u32, u32, f32, u32) -> [f64; 4],
) -> Result<Option<TemporalTileGeom>, Result<&'static str, TilerError>> {
    if tms_def.id == "WebMercatorQuad" {
        let z = zs.parse::<u32>().map_err(|_| Ok("z"))?;
        let x = xs.parse::<u32>().map_err(|_| Ok("x"))?;
        if z > 30 || (x as u64) >= (1u64 << z) || (y as u64) >= (1u64 << z) {
            return Ok(None);
        }
        let coord = cogzilla_proj::TileCoord::new(z as u8, x, y);
        let buf_bbox = if buffer > 0.0 {
            buffered_3857(coord.z, coord.x, coord.y, buffer, side)
        } else {
            let [w, s, e, n] = cogzilla_proj::tile_bounds_3857(coord).to_array();
            [w, s, e, n]
        };
        Ok(Some(TemporalTileGeom {
            z: coord.z,
            x: coord.x,
            y: coord.y,
            geom: super::tms_ops::tile_polygon_wgs84(coord),
            buf_bbox,
            dst_crs: CrsModel::WEB_MERCATOR,
        }))
    } else {
        let Some((matrix, x, y)) =
            super::tms_ops::parse_tms_tile_addr(tms_def, zs, xs, y).map_err(Ok)?
        else {
            return Ok(None);
        };
        let Some(geom) = super::tms_ops::tms_tile_polygon_wgs84(tms_def, matrix, x, y) else {
            return Ok(None);
        };
        let Some(buf_bbox) = tms_def.tile_bounds_for_matrix(matrix, x, y, buffer, side) else {
            return Ok(None);
        };
        let dst_crs = tms_def.crs_model().map_err(|e| Err(TilerError::from(e)))?;
        Ok(Some(TemporalTileGeom {
            z: 0,
            x,
            y,
            geom,
            buf_bbox,
            dst_crs,
        }))
    }
}

#[cfg(test)]
mod tests;
