//! Unscale folding, native-resolution bbox dimension calculation, and CRS-aware resampling resolution.

use cogzilla_kernel::ResampleMode;

use crate::BandRequest;
use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::geo::{native_bbox_dims_in_crs, native_bbox_dims_in_crs_f64};
use crate::ortho::OrthoOptions;
pub use crate::stac::server_helpers::aspect_preserving_dims;

use super::format::StacAssetLike;
use super::parsing::{resolve_query_dims, resolve_query_dims_f64};

/// Fold GDAL `scale`/`offset` into rescale bounds when `?unscale=true` (zero per-pixel cost!).
pub fn apply_unscale_cogs<A: StacAssetLike>(
    bands: &mut BandRequest,
    cogs: &[A],
    slot_bands: Option<&[u16]>,
) {
    if cogs.is_empty() {
        return;
    }
    let adj = |b1: u16, mn: f32, mx: f32| -> (f32, f32) {
        let i = b1.saturating_sub(1) as usize;
        let (sc, off) = if cogs.len() > 1 {
            let slot = i.min(cogs.len() - 1);
            let c = &cogs[slot];
            let band = slot_bands
                .and_then(|s| s.get(slot))
                .map_or(0, |b| usize::from(b.saturating_sub(1)));
            c.asset_scale_offset(band)
        } else {
            cogs[0].asset_scale_offset(i)
        };
        if (sc - 1.0).abs() < 1e-9 && off.abs() < 1e-9 || sc.abs() < 1e-12 {
            (mn, mx)
        } else {
            ((mn - off) / sc, (mx - off) / sc)
        }
    };
    match bands {
        BandRequest::Single {
            band_1based,
            rescale,
            ..
        } => {
            *rescale = adj(*band_1based, rescale.0, rescale.1);
        }
        BandRequest::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => {
            for k in 0..3 {
                let (mn, mx) = adj(bands_1based[k], rescale_min[k], rescale_max[k]);
                rescale_min[k] = mn;
                rescale_max[k] = mx;
            }
        }
        _ => {}
    }
}

/// Compute native-resolution `(width, height)` for `dst_bbox` capped at `max_dim`,
/// matching TiTiler / GDAL `WarpedVRT` without upsampling past native pixel resolution.
pub fn capped_native_bbox_dims<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cog: &cogzilla_io::OpenedCog,
    dst_crs: &cogzilla_proj::CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
    max_dim: u32,
) -> (u32, u32) {
    let cap = max_dim.clamp(1, 4096);
    let Ok(crs) = tiler.get_or_build_crs(cog) else {
        return aspect_preserving_dims(dst_bbox, cap);
    };
    let (nat_w, nat_h) =
        native_bbox_dims_in_crs(cog.index.full_res(), &crs, dst_crs, wgs_bbox, dst_bbox);
    if nat_w.max(nat_h) <= cap {
        (nat_w.max(1), nat_h.max(1))
    } else if nat_w >= nat_h {
        let h = ((nat_h as f64 / nat_w as f64) * cap as f64)
            .ceil()
            .clamp(1.0, cap as f64) as u32;
        (cap, h)
    } else {
        let w = ((nat_w as f64 / nat_h as f64) * cap as f64)
            .ceil()
            .clamp(1.0, cap as f64) as u32;
        (w, cap)
    }
}

/// Resolve output `(width, height)` for a `/bbox`, `/feature`, or `/preview?dst_crs=` request.
#[allow(clippy::too_many_arguments)]
pub fn resolve_bbox_query_dims<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cog: &cogzilla_io::OpenedCog,
    dst_crs: &cogzilla_proj::CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
    max_dim: u32,
    q_w: Option<u32>,
    q_h: Option<u32>,
) -> (u32, u32) {
    resolve_bbox_query_dims_with_ortho(
        tiler,
        cog,
        dst_crs,
        wgs_bbox,
        dst_bbox,
        max_dim,
        q_w,
        q_h,
        &OrthoOptions::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn resolve_bbox_query_dims_with_ortho<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cog: &cogzilla_io::OpenedCog,
    dst_crs: &cogzilla_proj::CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
    max_dim: u32,
    q_w: Option<u32>,
    q_h: Option<u32>,
    ortho: &OrthoOptions,
) -> (u32, u32) {
    if let Ok(Some(resolved)) = crate::ortho::resolve_cog_rpc(cog, ortho) {
        let cap = max_dim.clamp(1, 4096);
        let (rx0, ry0) = resolved.model.nominal_deg_per_px();
        let [w, s, mut e, n] = wgs_bbox;
        if e < w {
            e += 360.0;
        }
        let nat_w_f = ((e - w).abs() / rx0.max(1e-12)).max(1.0);
        let nat_h_f = ((n - s).abs() / ry0.max(1e-12)).max(1.0);
        return match (q_w, q_h) {
            (Some(w), Some(h)) => (w.clamp(1, 4096), h.clamp(1, 4096)),
            (None, None) => {
                let max_d = nat_w_f.max(nat_h_f);
                if max_d <= cap as f64 {
                    (
                        nat_w_f.round().clamp(1.0, cap as f64) as u32,
                        nat_h_f.round().clamp(1.0, cap as f64) as u32,
                    )
                } else if nat_w_f >= nat_h_f {
                    (
                        cap,
                        ((nat_h_f / nat_w_f) * cap as f64)
                            .ceil()
                            .clamp(1.0, cap as f64) as u32,
                    )
                } else {
                    (
                        ((nat_w_f / nat_h_f) * cap as f64)
                            .ceil()
                            .clamp(1.0, cap as f64) as u32,
                        cap,
                    )
                }
            }
            _ => resolve_query_dims_f64(nat_w_f, nat_h_f, q_w, q_h),
        };
    }
    match (q_w, q_h) {
        (Some(w), Some(h)) => (w.clamp(1, 4096), h.clamp(1, 4096)),
        (None, None) => capped_native_bbox_dims(tiler, cog, dst_crs, wgs_bbox, dst_bbox, max_dim),
        (q_w, q_h) => {
            if let Ok(crs) = tiler.get_or_build_crs(cog) {
                let (nat_w, nat_h) = native_bbox_dims_in_crs_f64(
                    cog.index.full_res(),
                    &crs,
                    dst_crs,
                    wgs_bbox,
                    dst_bbox,
                );
                if nat_w.is_finite() && nat_h.is_finite() && nat_w > 0.0 && nat_h > 0.0 {
                    return resolve_query_dims_f64(nat_w, nat_h, q_w, q_h);
                }
            }
            let (def_w, def_h) =
                capped_native_bbox_dims(tiler, cog, dst_crs, wgs_bbox, dst_bbox, max_dim);
            resolve_query_dims(def_w, def_h, q_w, q_h)
        }
    }
}

/// Match TiTiler / rio-tiler resampling semantics: when the source CRS matches the target CRS,
/// `resampling` applies; when reprojecting across CRSes, `reproject` applies.
pub fn resolve_resample<S: CogBlockStore>(
    tiler: Option<&TilerContext<S>>,
    resample: ResampleMode,
    reproject: ResampleMode,
    source_cog: Option<&cogzilla_io::OpenedCog>,
    target_epsg: u16,
) -> ResampleMode {
    let Some(cog) = source_cog else {
        return resample;
    };
    let gk = &cog.index.geo_keys;
    let is_projected = gk.model_type == Some(1)
        || gk.projected_cs_type.is_some()
        || gk.proj_coord_trans.is_some();
    if (target_epsg != 32767 && gk.projected_cs_type == Some(target_epsg))
        || (!is_projected && gk.geographic_type == Some(target_epsg))
    {
        return resample;
    }
    let crs_res = if let Some(t) = tiler {
        t.get_or_build_crs(cog).ok()
    } else {
        cogzilla_proj::CrsModel::from_geo_keys(gk).ok()
    };
    let same_crs = match crs_res {
        Some(cogzilla_proj::CrsModel::Epsg3857) => target_epsg == 3857,
        Some(ref c) if c.is_wgs84_degrees() => cogzilla_proj::CrsModel::from_epsg(target_epsg)
            .is_ok_and(|t| t.is_wgs84_degrees()),
        _ => false,
    };
    if same_crs { resample } else { reproject }
}
