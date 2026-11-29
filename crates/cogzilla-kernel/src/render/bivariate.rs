//! 2D bivariate colormap CPU scanline rendering kernels.

use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_proj::CoordPlan;

use crate::bivariate_colormap::BivariateColormapLut;
use crate::expr_vm::{ExprProgram, Op};
use crate::source::BandSource;

use super::expr::BandRowSampler;
use super::{
    OutputFormat, ResampleMode, empty_tile_bytes, encode_rgba_tile, for_each_pixel_in_row,
    safe_rescale_denom,
};

/// Style parameters for 2D bivariate rendering (`?colormap_2d=`).
#[derive(Debug, Clone, Copy)]
pub struct BivariateStyle {
    pub rescale_min: [f32; 2],
    pub rescale_max: [f32; 2],
    pub resample: ResampleMode,
    pub format: OutputFormat,
}

/// Evaluate a single `(x, y)` pair against a 256x256 bivariate LUT with strict joint validity
/// (`!x.is_finite() || !y.is_finite()` emits transparent `[0, 0, 0, 0]`).
#[inline(always)]
pub fn bivariate_pixel(
    x: f32,
    y: f32,
    rescale_min: [f32; 2],
    inv_range: [f32; 2],
    lut: &BivariateColormapLut,
) -> [u8; 4] {
    if !x.is_finite() || !y.is_finite() {
        return [0, 0, 0, 0];
    }
    let xi = ((x - rescale_min[0]) * inv_range[0]).clamp(0.0, 255.0) as usize;
    let yi = ((y - rescale_min[1]) * inv_range[1]).clamp(0.0, 255.0) as usize;
    lut.rgba_u32[yi * 256 + xi].to_le_bytes()
}

/// Paint two pre-sampled `f32` channel planes `(x_plane, y_plane)` into an RGBA8 buffer
/// using `lut` with strict joint `is_finite()` masking. Returns `true` iff every pixel is
/// opaque (`alpha == 255`).
pub fn render_bivariate_planes_rgba(
    x_plane: &[f32],
    y_plane: &[f32],
    rescale_min: [f32; 2],
    rescale_max: [f32; 2],
    lut: &BivariateColormapLut,
    out_rgba: &mut [u8],
) -> bool {
    let npix = x_plane.len().min(y_plane.len()).min(out_rgba.len() / 4);
    let inv = [
        255.0 / safe_rescale_denom(rescale_min[0], rescale_max[0]),
        255.0 / safe_rescale_denom(rescale_min[1], rescale_max[1]),
    ];
    let mut all_valid = true;
    for i in 0..npix {
        let px = bivariate_pixel(x_plane[i], y_plane[i], rescale_min, inv, lut);
        all_valid &= px[3] == 255;
        let off = i * 4;
        out_rgba[off..off + 4].copy_from_slice(&px);
    }
    all_valid && lut.all_opaque
}

/// Render 2 rescaled `BandSource` channels through a 256x256 `BivariateColormapLut`.
pub fn render_bivariate_bands<const N: usize>(
    plan: &CoordPlan<N>,
    srcs: &[BandSource<'_>; 2],
    style: &BivariateStyle,
    lut: &BivariateColormapLut,
) -> Bytes {
    if srcs[0].all_nodata || srcs[1].all_nodata {
        return empty_tile_bytes(N as u32, style.format, 2);
    }
    let sampler = BandRowSampler::new(plan, srcs, style.resample);
    let mut band_rows = [[0.0f32; N]; 2];
    render_bivariate_rows(plan, style, lut, |py| {
        sampler.sample_row(py, &mut band_rows);
        (band_rows[0], band_rows[1])
    })
}

/// Render 2 semicolon-separated `ExprProgram` channels through a 256x256 `BivariateColormapLut`.
/// `unique_bands` lists the 1-based band indices corresponding to `srcs`.
pub fn render_bivariate_expr<const N: usize>(
    plan: &CoordPlan<N>,
    unique_bands: &[u16],
    srcs: &[BandSource<'_>],
    progs: &[ExprProgram; 2],
    style: &BivariateStyle,
    lut: &BivariateColormapLut,
    ifd_dims: (u32, u32),
) -> Bytes {
    let uses_where =
        progs[0].ops.contains(&Op::Where) || progs[1].ops.contains(&Op::Where);
    if !srcs.is_empty() && !uses_where && srcs.iter().any(|s| s.all_nodata) {
        return empty_tile_bytes(N as u32, style.format, 2);
    }
    let nb = srcs.len().min(16);
    let mask_oob = !plan.all_in_bounds() && (nb == 0 || uses_where);
    let sampler = BandRowSampler::new(plan, &srcs[..nb], style.resample);
    let slot_maps: [Vec<usize>; 2] = std::array::from_fn(|k| {
        progs[k]
            .used_bands
            .iter()
            .filter_map(|&b| unique_bands[..nb].iter().position(|&u| u == b))
            .collect()
    });
    let mut all_band_rows = vec![[0.0f32; N]; nb];
    let mut prog_rows0 = vec![[0.0f32; N]; slot_maps[0].len()];
    let mut prog_rows1 = vec![[0.0f32; N]; slot_maps[1].len()];
    let mut expr_scratch: Vec<[f32; N]> = Vec::new();
    let mut out_x = [0.0f32; N];
    let mut out_y = [0.0f32; N];

    render_bivariate_rows(plan, style, lut, |py| {
        sampler.sample_row(py, &mut all_band_rows);
        for (dst, &src_idx) in prog_rows0.iter_mut().zip(&slot_maps[0]) {
            *dst = all_band_rows[src_idx];
        }
        for (dst, &src_idx) in prog_rows1.iter_mut().zip(&slot_maps[1]) {
            *dst = all_band_rows[src_idx];
        }
        progs[0].eval_row_with_scratch::<N>(&prog_rows0, &mut expr_scratch, &mut out_x);
        progs[1].eval_row_with_scratch::<N>(&prog_rows1, &mut expr_scratch, &mut out_y);
        if mask_oob {
            for_each_pixel_in_row(plan, py, |px, u, v| {
                if !BandSource::dims_contain_sample(ifd_dims.0 as i32, ifd_dims.1 as i32, u, v) {
                    out_x[px] = f32::NAN;
                    out_y[px] = f32::NAN;
                }
            });
        }
        (out_x, out_y)
    })
}

fn render_bivariate_rows<const N: usize, F>(
    _plan: &CoordPlan<N>,
    style: &BivariateStyle,
    lut: &BivariateColormapLut,
    mut eval_row: F,
) -> Bytes
where
    F: FnMut(usize) -> ([f32; N], [f32; N]),
{
    match style.format {
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            let plane_bytes = N * N * 4;
            let mut out = BytesMut::with_capacity(plane_bytes * 2);
            let mut y_plane = Vec::with_capacity(plane_bytes);
            for py in 0..N {
                let (rx, ry) = eval_row(py);
                for &vx in &rx {
                    out.put_slice(&vx.to_le_bytes());
                }
                for &vy in &ry {
                    y_plane.extend_from_slice(&vy.to_le_bytes());
                }
            }
            out.put_slice(&y_plane);
            out.freeze()
        }
        OutputFormat::Png | OutputFormat::Webp { .. } | OutputFormat::Jpeg { .. } | OutputFormat::RawRgba => {
            let inv = [
                255.0 / safe_rescale_denom(style.rescale_min[0], style.rescale_max[0]),
                255.0 / safe_rescale_denom(style.rescale_min[1], style.rescale_max[1]),
            ];
            let mut rgba = vec![0u8; N * N * 4];
            let mut all_valid = true;
            for py in 0..N {
                let (rx, ry) = eval_row(py);
                let row_off = py * N * 4;
                for px in 0..N {
                    let c = bivariate_pixel(rx[px], ry[px], style.rescale_min, inv, lut);
                    all_valid &= c[3] == 255;
                    let off = row_off + px * 4;
                    rgba[off..off + 4].copy_from_slice(&c);
                }
            }
            encode_rgba_tile(&rgba, N as u32, all_valid && lut.all_opaque, style.format)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bivariate_colormap::{BivariateColormap, BivariateColormapName};
    use crate::colormap::ColormapSpace;
    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};

    fn make_plan_4x4() -> CoordPlan<4> {
        let mut u = [0.0f32; 4];
        let mut v = [0.0f32; 4];
        for i in 0..4 {
            u[i] = i as f32;
            v[i] = i as f32;
        }
        CoordPlan::Separable1D {
            u: Box::new(u),
            v: Box::new(v),
            src_min_col: 0,
            src_max_col: 3,
            src_min_row: 0,
            src_max_row: 3,
            all_in_bounds: true,
        }
    }

    fn band_from_slice(w: u32, h: u32, vals: &[f32]) -> DecodedBand {
        let mut slab = AlignedF32Slab::filled(vals.len(), 0.0);
        slab.as_mut_slice().copy_from_slice(vals);
        let no_nodata = vals.iter().all(|v| v.is_finite());
        DecodedBand {
            width: w,
            height: h,
            data: BandData::F32(slab),
            stats: BlockStats {
                all_nodata: false,
                no_nodata,
                min: 0.0,
                max: 3.0,
            },
        }
    }

    #[test]
    fn bivariate_joint_nodata_and_truecolor_png_type() {
        let json = r##"[["#0000ff","#00ff00"],["#ff0000","#ffffff"]]"##;
        let lut = BivariateColormap::from_json_str(json, ColormapSpace::Srgb).unwrap();
        let plan = make_plan_4x4();

        // Clean 4x4 grid with no NaNs -> true-color RGB PNG (color_type = 2, never PLTE = 3).
        let vals_x: Vec<f32> = (0..16).map(|i| (i % 4) as f32).collect();
        let vals_y: Vec<f32> = (0..16).map(|i| (i / 4) as f32).collect();
        let bx = band_from_slice(4, 4, &vals_x);
        let by = band_from_slice(4, 4, &vals_y);
        let b_refs_x = [Some(&bx)];
        let b_refs_y = [Some(&by)];
        let srcs = [
            BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &b_refs_x),
            BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &b_refs_y),
        ];
        let style = BivariateStyle {
            rescale_min: [0.0, 0.0],
            rescale_max: [3.0, 3.0],
            resample: ResampleMode::Nearest,
            format: OutputFormat::Png,
        };
        let png = render_bivariate_bands(&plan, &srcs, &style, &lut);
        // PNG IHDR color_type is at byte offset 25.
        assert_eq!(png[25], 2, "opaque bivariate PNG must use color_type=2 (RGB8)");

        // Partial NaN on only X at (0, 0) and only Y at (3, 3) -> strict joint masking -> RGBA8 (color_type=6).
        let mut vals_x_nan = vals_x.clone();
        let mut vals_y_nan = vals_y.clone();
        vals_x_nan[0] = f32::NAN;
        vals_y_nan[15] = f32::NAN;
        let bx_nan = band_from_slice(4, 4, &vals_x_nan);
        let by_nan = band_from_slice(4, 4, &vals_y_nan);
        let rx_nan = [Some(&bx_nan)];
        let ry_nan = [Some(&by_nan)];
        let srcs_nan = [
            BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &rx_nan),
            BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &ry_nan),
        ];
        let png_nan = render_bivariate_bands(&plan, &srcs_nan, &style, &lut);
        assert_eq!(png_nan[25], 6, "nodata bivariate PNG must use color_type=6 (RGBA8)");

        let mut raw_style = style;
        raw_style.format = OutputFormat::RawRgba;
        let rgba = render_bivariate_bands(&plan, &srcs_nan, &raw_style, &lut);
        assert_eq!(&rgba[0..4], &[0, 0, 0, 0], "X=NaN must mask pixel even when Y is valid");
        assert_eq!(&rgba[15 * 4..15 * 4 + 4], &[0, 0, 0, 0], "Y=NaN must mask pixel even when X is valid");
        assert_eq!(&rgba[3 * 4..3 * 4 + 4], &[0, 255, 0, 255]); // (x=3, y=0) -> #00ff00

        // VSUP preset emits RGBA8 (color_type = 6) with 0 < alpha < 255 even when all pixels are valid.
        let vsup = BivariateColormapName::ValueUncertainty.lut();
        let png_vsup = render_bivariate_bands(&plan, &srcs, &style, vsup);
        assert_eq!(png_vsup[25], 6, "VSUP translucent PNG must use color_type=6 (RGBA8)");
        let rgba_vsup = render_bivariate_bands(&plan, &srcs, &raw_style, vsup);
        let last_alpha = rgba_vsup[15 * 4 + 3];
        assert!(last_alpha > 0 && last_alpha < 255, "VSUP high-Y alpha={last_alpha}");
    }

    #[test]
    fn bivariate_expr_evaluates_two_programs() {
        let json = r##"[["#000000","#00ff00"],["#ff0000","#ffffff"]]"##;
        let lut = BivariateColormap::from_json_str(json, ColormapSpace::Srgb).unwrap();
        let plan = make_plan_4x4();
        let b1_vals: Vec<f32> = (0..16).map(|i| (i % 4) as f32).collect();
        let b2_vals: Vec<f32> = (0..16).map(|i| (i / 4) as f32).collect();
        let b1 = band_from_slice(4, 4, &b1_vals);
        let b2 = band_from_slice(4, 4, &b2_vals);
        let r1 = [Some(&b1)];
        let r2 = [Some(&b2)];
        let srcs = [
            BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &r1),
            BandSource::new(4, 4, 4, 4, 0, 0, 1, 1, &r2),
        ];
        let p0 = ExprProgram::compile("b1").unwrap();
        let p1 = ExprProgram::compile("b2").unwrap();
        let style = BivariateStyle {
            rescale_min: [0.0, 0.0],
            rescale_max: [3.0, 3.0],
            resample: ResampleMode::Nearest,
            format: OutputFormat::RawRgba,
        };
        let rgba = render_bivariate_expr(&plan, &[1, 2], &srcs, &[p0, p1], &style, &lut, (4, 4));
        assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
        assert_eq!(&rgba[3 * 4..3 * 4 + 4], &[0, 255, 0, 255]);
        assert_eq!(&rgba[12 * 4..12 * 4 + 4], &[255, 0, 0, 255]);
        assert_eq!(&rgba[15 * 4..15 * 4 + 4], &[255, 255, 255, 255]);
    }
}
