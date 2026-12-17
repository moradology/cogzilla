//! Private post-sampling / post-composite evaluation IR (`EvalPlan` / `PostOp`) shared across
//! materialized-plane renderers (`mixed_grid`, `mosaic/reader`, and subsequent Phase 7 routes;
//! #3364).

use cogzilla_codec::AlignedF32Slab;
use cogzilla_kernel::{DemAlgorithm, LuptonParams, SpectralExpr};

/// Pointwise scalar operation shared across Zarr and pgSTAC algorithm evaluators (#3365, #3366).
#[cfg(any(
    feature = "zarr",
    all(feature = "mosaic", feature = "zonal", not(target_arch = "wasm32"))
))]
#[derive(Debug, Clone, Copy)]
pub(crate) enum PointOp {
    Cast(cogzilla_raster::SampleType),
    #[cfg(all(feature = "mosaic", feature = "zonal", not(target_arch = "wasm32")))]
    WrapCast,
    WrapCeil,
    WrapFloor,
    #[cfg(feature = "zarr")]
    Bitonal32(f32),
    #[cfg(all(feature = "mosaic", feature = "zonal", not(target_arch = "wasm32")))]
    Bitonal64(f64),
}

/// Evaluate a [`PointOp`] over a scalar `f32` plane, preserving non-finite values as `f32::NAN`.
#[cfg(feature = "zarr")]
#[inline(never)]
pub(crate) fn eval_point_op_f32(src: &[f32], op: PointOp) -> Vec<f32> {
    let mut out = vec![f32::NAN; src.len()];
    for (dst, &v) in out.iter_mut().zip(src) {
        if v.is_finite() {
            *dst = match op {
                PointOp::Cast(target) => {
                    crate::array_type::astype_exact_f64(target, f64::from(v)) as f32
                }
                #[cfg(all(feature = "mosaic", feature = "zonal", not(target_arch = "wasm32")))]
                PointOp::WrapCast => crate::algorithm_math::wrap_u8_f32(v),
                PointOp::WrapCeil => crate::algorithm_math::wrap_u8_f32(v.ceil()),
                PointOp::WrapFloor => crate::algorithm_math::wrap_u8_f32(v.floor()),
                PointOp::Bitonal32(threshold) => crate::algorithm_math::bitonal_f32(v, threshold),
                #[cfg(all(feature = "mosaic", feature = "zonal", not(target_arch = "wasm32")))]
                PointOp::Bitonal64(threshold) => {
                    crate::algorithm_math::bitonal_f32(v, threshold as f32)
                }
            };
        }
    }
    out
}

/// Evaluate a [`PointOp`] over a scalar `f64` plane (pgSTAC statistics domain; #3366).
#[cfg(all(feature = "mosaic", feature = "zonal", not(target_arch = "wasm32")))]
pub(crate) fn eval_point_op_f64(src: &[f64], op: PointOp) -> Vec<f64> {
    src.iter()
        .map(|&v| match op {
            PointOp::Cast(target) => crate::array_type::astype_exact_f64(target, v),
            PointOp::WrapCast => crate::algorithm_math::wrap_u8_f64(v),
            PointOp::WrapCeil => crate::algorithm_math::wrap_u8_f64(v.ceil()),
            PointOp::WrapFloor => crate::algorithm_math::wrap_u8_f64(v.floor()),
            PointOp::Bitonal64(threshold) => crate::algorithm_math::bitonal_f64(v, threshold),
            #[cfg(feature = "zarr")]
            PointOp::Bitonal32(threshold) => {
                crate::algorithm_math::bitonal_f64(v, f64::from(threshold))
            }
        })
        .collect()
}

/// Cross-band statistical reduction over `f64` planes (pgSTAC statistics domain; #3366).
#[cfg(all(feature = "mosaic", feature = "zonal", not(target_arch = "wasm32")))]
#[derive(Debug, Clone, Copy)]
pub(crate) enum BandReduceOp {
    Min,
    Max,
    Sum,
    Mean,
    Median,
    Std,
    Var,
}

#[cfg(all(feature = "mosaic", feature = "zonal", not(target_arch = "wasm32")))]
impl BandReduceOp {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Min => "min",
            Self::Max => "max",
            Self::Sum => "sum",
            Self::Mean => "mean",
            Self::Median => "median",
            Self::Std => "std",
            Self::Var => "var",
        }
    }

    pub(crate) fn eval_f64(self, bands: &[Vec<f64>]) -> Vec<f64> {
        let n = bands.len();
        let len = bands.first().map_or(0, Vec::len);
        let mut values = Vec::with_capacity(n);
        (0..len)
            .map(|i| {
                values.clear();
                values.extend(bands.iter().map(|b| b[i]).filter(|v| !v.is_nan()));
                if values.is_empty() {
                    return f64::NAN;
                }
                match self {
                    Self::Min => values.iter().copied().fold(f64::INFINITY, f64::min),
                    Self::Max => values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    Self::Sum => values.iter().sum(),
                    Self::Mean => values.iter().sum::<f64>() / values.len() as f64,
                    Self::Median => {
                        values.sort_by(f64::total_cmp);
                        let m = values.len() / 2;
                        if values.len() % 2 == 1 {
                            values[m]
                        } else {
                            (values[m - 1] + values[m]) / 2.0
                        }
                    }
                    Self::Std | Self::Var => {
                        if values.len() < 2 {
                            return f64::NAN;
                        }
                        let mean = values.iter().sum::<f64>() / values.len() as f64;
                        let var = values.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>()
                            / (values.len() - 1) as f64;
                        if matches!(self, Self::Std) {
                            var.sqrt()
                        } else {
                            var
                        }
                    }
                }
            })
            .collect()
    }
}

/// Pending post-sampling / post-composite mathematical operation over materialized `f32` planes.
#[derive(Debug, Clone, Copy)]
pub(crate) enum PostOp<'a> {
    /// Pass input planes through unchanged.
    #[allow(dead_code)]
    Values,
    /// Single-band spectral index (`NDVI`, `NDWI`, `NBR`, ...) over the first `nb` input planes.
    Spectral {
        expr: &'a SpectralExpr,
        /// `true` requires `v.is_finite()` (MosaicReader); `false` skips only `v.is_nan()`
        /// (mixed-grid parity).
        require_finite: bool,
    },
    /// Dual-polarization SAR linear power `[vv, vh]` -> `[vv_db, vh_db, vv_db - vh_db]`.
    SarFromPower {
        /// When `true`, write `NaN` unless both `vv_db` and `vh_db` are finite (MosaicReader);
        /// when `false`, write raw `[vv, vh, vv - vh]` (mixed-grid parity).
        require_finite: bool,
    },
    /// Three-band Lupton asinh RGB stretch.
    Lupton(&'a LuptonParams),
    /// Single-band elevation -> 3-band terrain-encoded RGB (`Terrarium` / `TerrainRgb`).
    Terrain(DemAlgorithm),
}

/// Evaluate a [`SpectralExpr`] into `dst` (length `npix`), writing `f32::NAN` where masked or
/// where any required input band is invalid.
pub(crate) fn eval_spectral_plane_f32(
    planes: &[&[f32]],
    expr: &SpectralExpr,
    alpha: Option<&[u8]>,
    require_finite: bool,
    dst: &mut [f32],
) {
    let npix = dst.len();
    let nb = expr.required_bands().min(planes.len());
    for p in &planes[..nb] {
        debug_assert!(p.len() >= npix);
    }
    if let Some(m) = alpha {
        debug_assert!(m.len() >= npix);
    }
    let mut vals = [0.0f32; 4];
    for (i, out_v) in dst.iter_mut().enumerate() {
        if let Some(m) = alpha
            && m[i] == 0
        {
            *out_v = f32::NAN;
            continue;
        }
        let mut ok = true;
        for j in 0..nb {
            let v = planes[j][i];
            let valid = if require_finite {
                v.is_finite()
            } else {
                !v.is_nan()
            };
            if !valid {
                ok = false;
                break;
            }
            vals[j] = v;
        }
        *out_v = if ok {
            expr.eval_slice(&vals[..nb])
        } else {
            f32::NAN
        };
    }
}

/// Evaluate dual-pol SAR linear power `(p0, p1)` into three `f32` planes `[vv_db, vh_db, vv - vh]`.
pub(crate) fn eval_sar_db_planes_f32(
    p0: &[f32],
    p1: &[f32],
    alpha: Option<&[u8]>,
    require_finite: bool,
    dst_r: &mut [f32],
    dst_g: &mut [f32],
    dst_b: &mut [f32],
) {
    let npix = dst_r.len();
    debug_assert_eq!(dst_g.len(), npix);
    debug_assert_eq!(dst_b.len(), npix);
    debug_assert!(p0.len() >= npix && p1.len() >= npix);
    if let Some(m) = alpha {
        debug_assert!(m.len() >= npix);
    }
    for i in 0..npix {
        if let Some(m) = alpha
            && m[i] == 0
        {
            dst_r[i] = f32::NAN;
            dst_g[i] = f32::NAN;
            dst_b[i] = f32::NAN;
            continue;
        }
        let vv = cogzilla_kernel::fast_db_from_power(p0[i]);
        let vh = cogzilla_kernel::fast_db_from_power(p1[i]);
        if !require_finite || (vv.is_finite() && vh.is_finite()) {
            dst_r[i] = vv;
            dst_g[i] = vh;
            dst_b[i] = vv - vh;
        } else {
            dst_r[i] = f32::NAN;
            dst_g[i] = f32::NAN;
            dst_b[i] = f32::NAN;
        }
    }
}

fn eval_three_band_op(
    op: PostOp<'_>,
    planes: &[&[f32]],
    alpha: Option<&[u8]>,
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
) {
    match op {
        PostOp::SarFromPower { require_finite } => {
            eval_sar_db_planes_f32(planes[0], planes[1], alpha, require_finite, r, g, b);
        }
        PostOp::Lupton(params) => {
            crate::encode::eval_lupton_planes_f32(
                [planes[0], planes[1], planes[2]],
                params,
                alpha,
                r,
                g,
                b,
            );
        }
        PostOp::Terrain(algorithm) => {
            crate::encode::eval_terrain_planes_f32(planes[0], algorithm, alpha, r, g, b);
        }
        PostOp::Values | PostOp::Spectral { .. } => {}
    }
}

/// Evaluate a [`PostOp`] directly into a newly allocated contiguous `(C, H, W)` [`AlignedF32Slab`],
/// returning `(slab, output_bands)` without intermediate `Vec<Vec<f32>>` allocations (#3364).
#[inline(never)]
pub(crate) fn eval_post_op_to_slab(
    op: PostOp<'_>,
    planes: &[&[f32]],
    npix: usize,
) -> (AlignedF32Slab, usize) {
    match op {
        PostOp::Values => {
            let count = planes.len().max(1);
            let mut slab = AlignedF32Slab::new_uninit(count * npix);
            let dst = slab.as_mut_slice();
            for (c, p) in planes.iter().enumerate() {
                dst[c * npix..(c + 1) * npix].copy_from_slice(&p[..npix]);
            }
            (slab, count)
        }
        PostOp::Spectral {
            expr,
            require_finite,
        } => {
            let mut slab = AlignedF32Slab::new_uninit(npix);
            eval_spectral_plane_f32(planes, expr, None, require_finite, slab.as_mut_slice());
            (slab, 1)
        }
        PostOp::SarFromPower { .. } | PostOp::Lupton(_) | PostOp::Terrain(_) => {
            let mut slab = AlignedF32Slab::new_uninit(3 * npix);
            let (r, rest) = slab.as_mut_slice().split_at_mut(npix);
            let (g, b) = rest.split_at_mut(npix);
            eval_three_band_op(op, planes, None, r, g, b);
            (slab, 3)
        }
    }
}

/// Evaluate a [`PostOp`] into owned per-band `Vec<f32>` planes (used by `MosaicReader` when
/// writing numeric/GeoTIFF outputs or pre-deriving spectral/SAR planes; #3364).
#[cfg(feature = "mosaic")]
#[inline(never)]
pub(crate) fn eval_post_op_to_vecs(
    op: PostOp<'_>,
    planes: &[&[f32]],
    alpha: Option<&[u8]>,
    npix: usize,
) -> Option<Vec<Vec<f32>>> {
    match op {
        PostOp::Values => None,
        PostOp::Spectral {
            expr,
            require_finite,
        } => {
            let mut out = vec![0.0f32; npix];
            eval_spectral_plane_f32(planes, expr, alpha, require_finite, &mut out);
            Some(vec![out])
        }
        PostOp::SarFromPower { .. } if planes.len() < 2 => None,
        PostOp::Lupton(_) if planes.len() < 3 => None,
        PostOp::SarFromPower { .. } | PostOp::Lupton(_) | PostOp::Terrain(_) => {
            let mut r = vec![0.0f32; npix];
            let mut g = vec![0.0f32; npix];
            let mut b = vec![0.0f32; npix];
            eval_three_band_op(op, planes, alpha, &mut r, &mut g, &mut b);
            Some(vec![r, g, b])
        }
    }
}
