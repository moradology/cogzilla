//! DEM fast-path (all-COG) and mixed COG/Zarr plane-based DEM algorithm evaluation.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::CustomColormap;
use cogzilla_proj::CrsModel;
use cogzilla_raster::DemAlgorithm;

use crate::bbox::core::{BboxRenderRequest, render_same_grid_bbox_with_ortho};
use crate::bbox::grid::cogs_share_base_grid;
use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::plan::RenderStyle;

use super::{apply_bool_mask_nan, slot_band_at};

/// When all assets are COGs and `req.style` is `RenderStyle::Dem`, delegate directly to
/// [`render_same_grid_bbox_with_ortho`] after validating and remapping band indices.
pub(crate) async fn try_render_all_cog_dem<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    asset_bands: Option<&[u16]>,
) -> Result<Option<Bytes>, TilerError> {
    let RenderStyle::Dem {
        band_1based,
        algorithm,
        rescale,
        colormap,
        math,
    } = req.style
    else {
        return Ok(None);
    };

    let max_b = cogs.len() as u16;
    let slot_band = |slot: u16| slot_band_at(asset_bands, slot);
    let wanted: Vec<u16> = math
        .as_ref()
        .map_or_else(|| vec![*band_1based], |prog| prog.used_bands.clone());
    for &b in &wanted {
        if b == 0 || b > max_b {
            return Err(TilerError::BadRequest(format!(
                "band {b} out of range (dataset has {max_b} assets)"
            )));
        }
    }
    let (read_cogs, single_dem) = match math {
        None => (
            vec![cogs[(*band_1based - 1) as usize].clone()],
            RenderStyle::Dem {
                band_1based: slot_band(*band_1based),
                algorithm: *algorithm,
                rescale: *rescale,
                colormap: *colormap,
                math: None,
            },
        ),
        Some(prog) => {
            let first = &cogs[(wanted[0] - 1) as usize];
            let mut remapped = prog.clone();
            let read_cogs = if wanted
                .iter()
                .all(|&b| Arc::ptr_eq(&cogs[(b - 1) as usize], first))
            {
                remapped.used_bands = wanted.iter().map(|&b| slot_band(b)).collect();
                vec![first.clone()]
            } else if wanted.iter().all(|&b| slot_band(b) == 1) {
                let mut read: Vec<Arc<OpenedCog>> = Vec::new();
                remapped.used_bands = wanted
                    .iter()
                    .map(|&b| {
                        let cog = &cogs[(b - 1) as usize];
                        let at = read
                            .iter()
                            .position(|c| Arc::ptr_eq(c, cog))
                            .unwrap_or_else(|| {
                                read.push(cog.clone());
                                read.len() - 1
                            });
                        (at + 1) as u16
                    })
                    .collect();
                if !cogs_share_base_grid(&read) {
                    return Err(TilerError::BadRequest(
                        "a terrain algorithm over band math reads assets on one grid".into(),
                    ));
                }
                read
            } else {
                return Err(TilerError::BadRequest(
                    "a terrain algorithm over band math reads the bands of one asset, or the first band of several"
                        .into(),
                ));
            };
            (
                read_cogs,
                RenderStyle::Dem {
                    band_1based: 1,
                    algorithm: *algorithm,
                    rescale: *rescale,
                    colormap: *colormap,
                    math: Some(remapped),
                },
            )
        }
    };
    let dem_req = BboxRenderRequest {
        style: &single_dem,
        ..*req
    };
    let bytes = Box::pin(render_same_grid_bbox_with_ortho(ctx, &read_cogs, &dem_req)).await?;
    Ok(Some(bytes))
}

pub(super) struct DemPlaneParams<'a> {
    pub dem_halo: Option<(DemAlgorithm, usize)>,
    pub dem_poly_keep: Option<&'a [bool]>,
    pub eff_bbox: [f64; 4],
    pub eff_crs: &'a CrsModel,
    pub w: usize,
    pub h: usize,
    pub custom_lut: Option<&'a CustomColormap>,
}

/// Evaluate DEM algorithms directly over halo-padded sampled planes (used when Zarr assets
/// participate in `RenderStyle::Dem`).
pub(super) fn eval_dem_planes<'a>(
    bands: &RenderStyle,
    get_plane: &dyn Fn(u16) -> &'a [f32],
    params: &DemPlaneParams<'_>,
) -> (Option<Vec<f32>>, Option<Vec<u8>>) {
    let DemPlaneParams {
        dem_halo,
        dem_poly_keep,
        eff_bbox,
        eff_crs,
        w,
        h,
        custom_lut,
    } = *params;
    let RenderStyle::Dem {
        band_1based,
        algorithm,
        rescale,
        colormap,
        math,
    } = bands
    else {
        return (None, None);
    };

    let (resolved, halo) =
        dem_halo.unwrap_or((*algorithm, algorithm.halo_pixels().max(1) as usize));
    let rw = w + 2 * halo;
    let rh = h + 2 * halo;
    let base: Vec<f32> = match math {
        Some(prog) => {
            let inputs: Vec<&[f32]> = prog.used_bands.iter().map(|&b| get_plane(b)).collect();
            let mut vals = vec![0.0f32; inputs.len()];
            (0..rw * rh)
                .map(|i| {
                    for (v, p) in vals.iter_mut().zip(&inputs) {
                        *v = p[i];
                    }
                    if vals.iter().any(|v| v.is_nan()) {
                        f32::NAN
                    } else {
                        cogzilla_kernel::band_math_nan_to_num(prog.eval(&vals))
                    }
                })
                .collect()
        }
        None => get_plane(*band_1based).to_vec(),
    };

    let mut dx = ((eff_bbox[2] - eff_bbox[0]) / (w.max(1) as f64))
        .abs()
        .max(1e-12);
    let mut dy = ((eff_bbox[3] - eff_bbox[1]) / (h.max(1) as f64))
        .abs()
        .max(1e-12);
    if resolved.uses_ground_meters() {
        if eff_crs.is_geographic() {
            let (mx, my) = cogzilla_proj::Ellipsoid::WGS84
                .meters_per_degree(0.5 * (eff_bbox[1] + eff_bbox[3]));
            dx = (dx * mx).max(1e-6);
            dy = (dy * my).max(1e-6);
        } else if matches!(eff_crs, CrsModel::Epsg3857) {
            let c = cogzilla_proj::mercator_cos_lat(0.5 * (eff_bbox[1] + eff_bbox[3]));
            dx = (dx * c).max(1e-6);
            dy = (dy * c).max(1e-6);
        }
    }

    if resolved.is_colorized_rgba() {
        let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
        let lut_rgb = &colormap.lut().rgb;
        let mut rgba_out = vec![0u8; w * h * 4];
        let sr_style = cogzilla_kernel::ShadedReliefStyle {
            min_val: rescale.0,
            inv_range: inv,
            lut_rgb,
            custom: custom_lut,
            alg: resolved,
        };
        if resolved.uses_horizon_lighting() {
            let all_fin = base.iter().all(|v| v.is_finite());
            let h_rgba = cogzilla_kernel::eval_shaded_relief_horizon_plane(
                &base,
                cogzilla_kernel::HorizonPlaneGrid {
                    w,
                    h,
                    halo,
                    dx_m: dx as f32,
                    dy_m: dy as f32,
                },
                sr_style,
                all_fin,
            );
            for (idx, px) in h_rgba.into_iter().enumerate() {
                if dem_poly_keep.is_some_and(|k| !k[idx]) {
                    continue;
                }
                rgba_out[idx * 4..idx * 4 + 4].copy_from_slice(&px);
            }
        } else {
            for row in 0..h {
                let r0 = (row + halo - 1) * rw;
                let r1 = (row + halo) * rw;
                let r2 = (row + halo + 1) * rw;
                for col in 0..w {
                    let idx = row * w + col;
                    if dem_poly_keep.is_some_and(|k| !k[idx]) {
                        continue;
                    }
                    let cx = col + halo;
                    let px = cogzilla_kernel::eval_shaded_relief_pixel(
                        [
                            base[r0 + cx],
                            base[r1 + cx - 1],
                            base[r1 + cx],
                            base[r1 + cx + 1],
                            base[r2 + cx],
                        ],
                        sr_style,
                    );
                    rgba_out[idx * 4..idx * 4 + 4].copy_from_slice(&px);
                }
            }
        }
        (None, Some(rgba_out))
    } else if resolved.is_horizon() {
        let mut out = cogzilla_kernel::eval_horizon_plane(
            &base, w, h, halo, dx as f32, dy as f32, resolved,
        );
        if let Some(keep) = dem_poly_keep {
            apply_bool_mask_nan(&mut out, keep);
        }
        (Some(out), None)
    } else if let DemAlgorithm::Tpi {
        radius, normalize, ..
    } = resolved
        && radius > 1
    {
        let mut out = cogzilla_kernel::eval_tpi_windowed(&base, w, h, halo);
        if normalize {
            let inv_r = (1.0 / ((radius as f64) * (0.5 * (dx + dy)).max(1e-9))) as f32;
            for v in &mut out {
                *v *= inv_r;
            }
        }
        if let Some(keep) = dem_poly_keep {
            apply_bool_mask_nan(&mut out, keep);
        }
        (Some(out), None)
    } else {
        let inv_dx = (1.0 / dx) as f32;
        let inv_dy = (1.0 / dy) as f32;
        let mut out = vec![f32::NAN; w * h];
        for row in 0..h {
            let r0 = (row + halo - 1) * rw;
            let r1 = (row + halo) * rw;
            let r2 = (row + halo + 1) * rw;
            for col in 0..w {
                let idx = row * w + col;
                if dem_poly_keep.is_some_and(|k| !k[idx]) {
                    continue;
                }
                let stencil =
                    cogzilla_kernel::DemStencil3x3::from_ring(&base, r0, r1, r2, col + halo);
                out[idx] = cogzilla_kernel::eval_dem_stencil(stencil, inv_dx, inv_dy, resolved);
            }
        }
        (Some(out), None)
    }
}
