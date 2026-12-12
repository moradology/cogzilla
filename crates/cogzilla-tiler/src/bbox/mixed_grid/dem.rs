//! DEM fast-path (all-COG) and mixed COG/Zarr plane-based DEM algorithm evaluation.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::CustomColormapLookup;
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
            if wanted.is_empty() {
                return Err(TilerError::BadRequest(
                    "a terrain algorithm's expression must read a band".into(),
                ));
            } else {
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
    pub custom_lut: Option<&'a CustomColormapLookup>,
}

/// Output of evaluating a DEM algorithm over halo-padded planes.
#[derive(Debug, PartialEq)]
pub(super) enum DemOutput {
    None,
    Scalar(Vec<f32>),
    ShadedRgba(Vec<u8>),
}

/// Evaluate DEM algorithms directly over halo-padded sampled planes (used when Zarr assets
/// participate in `RenderStyle::Dem`).
pub(super) fn eval_dem_planes<'a>(
    bands: &RenderStyle,
    get_plane: &dyn Fn(u16) -> &'a [f32],
    params: &DemPlaneParams<'_>,
) -> DemOutput {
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
        return DemOutput::None;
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

    let dem_grid =
        crate::algorithms::ResolvedDemGrid::from_bbox(resolved, eff_bbox, eff_crs, w, h);
    let grid = cogzilla_kernel::DemPlaneGrid {
        w,
        h,
        halo,
        dx_m: dem_grid.dx_m,
        dy_m: dem_grid.dy_m,
    };
    if resolved.is_colorized_rgba() {
        let inv = 255.0 / cogzilla_kernel::safe_rescale_denom(rescale.0, rescale.1);
        let lut_rgb = &colormap.lut().rgb();
        let sr_style = cogzilla_kernel::ShadedReliefStyle {
            min_val: rescale.0,
            inv_range: inv,
            lut_rgb,
            custom: custom_lut,
            alg: resolved,
        };
        let mut rgba_out = cogzilla_kernel::eval_shaded_relief_plane_rgba(&base, grid, sr_style);
        if let Some(keep) = dem_poly_keep {
            for (idx, &k) in keep.iter().enumerate() {
                if !k {
                    rgba_out[idx * 4..idx * 4 + 4].fill(0);
                }
            }
        }
        DemOutput::ShadedRgba(rgba_out)
    } else {
        let mut out = cogzilla_kernel::eval_dem_scalar_plane(&base, grid, resolved);
        if let Some(keep) = dem_poly_keep {
            apply_bool_mask_nan(&mut out, keep);
        }
        DemOutput::Scalar(out)
    }
}

#[cfg(test)]
mod tests;
