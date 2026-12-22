//! Terrain elevation RGB encodings (Terrarium, Terrain-RGB, Contours) and DEM derivative
//! rendering (Hillshade, Slope, Aspect) with 1-pixel seamless boundary padding.

use bytes::Bytes;
use cogzilla_proj::CoordPlan;

use crate::colormap::CustomColormapLookup;
use crate::png_fast::{
    encode_filtered_png_from_scratch, encode_indexed_png_from_scratch, filter_sub_rgb_row,
    filter_sub_rgba_row, filter_sub_u8_row, prepare_png_scratch,
};
use crate::source::BandSource;

#[cfg(not(target_arch = "wasm32"))]
use super::sample_bilinear;
#[cfg(target_arch = "wasm32")]
use super::sample_bilinear_outlined as sample_bilinear;
use super::single_band::{
    encode_opaque_filtered_png_from_scratch, encode_opaque_u8_index_rows,
    encode_single_band_rows_with_scratch,
};
use super::{
    OutputFormat, ResampleMode, SCRATCH, SingleBandStyle, WidenedSampler,
    bilinear_row_flat_dispatch, build_plte_nodata, coord_plan_scale, empty_tile_bytes,
    encode_rgba_tile, fast_floor_i32, fill_uv_row, for_each_pixel_in_row, plan_widened_scale,
    sample_cubic, sample_general_unwidened, sample_kernel_widened, sample_nearest,
};

pub use cogzilla_raster::dem::{CurvatureKind, DemAlgorithm, OpennessKind};
pub use cogzilla_raster::safe_rescale_denom;

/// Full 3x3 elevation stencil centred on `c` in row-major North-to-South, West-to-East order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemStencil3x3 {
    pub nw: f32,
    pub n: f32,
    pub ne: f32,
    pub w: f32,
    pub c: f32,
    pub e: f32,
    pub sw: f32,
    pub s: f32,
    pub se: f32,
}

impl DemStencil3x3 {
    /// Construct a stencil from all 9 entries in row-major `(nw..se)` order.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub const fn new(
        nw: f32,
        n: f32,
        ne: f32,
        w: f32,
        c: f32,
        e: f32,
        sw: f32,
        s: f32,
        se: f32,
    ) -> Self {
        Self {
            nw,
            n,
            ne,
            w,
            c,
            e,
            sw,
            s,
            se,
        }
    }

    /// Construct a 5-tap cross stencil (`nw = ne = sw = se = NAN`) for algorithms that
    /// only read the cardinal neighbours (`Hillshade`, `Slope`, `Aspect`, `Contours`).
    #[inline(always)]
    pub const fn cross(n: f32, w: f32, c: f32, e: f32, s: f32) -> Self {
        Self {
            nw: f32::NAN,
            n,
            ne: f32::NAN,
            w,
            c,
            e,
            sw: f32::NAN,
            s,
            se: f32::NAN,
        }
    }

    /// Read a 3x3 stencil centred at column `c` from three consecutive padded rows.
    #[inline(always)]
    pub fn from_rows(r0: &[f32], r1: &[f32], r2: &[f32], c: usize) -> Self {
        Self {
            nw: r0[c - 1],
            n: r0[c],
            ne: r0[c + 1],
            w: r1[c - 1],
            c: r1[c],
            e: r1[c + 1],
            sw: r2[c - 1],
            s: r2[c],
            se: r2[c + 1],
        }
    }

    /// Read a 3x3 stencil centred at column `c` from a padded ring buffer using row byte-offsets
    /// `r0`, `r1`, `r2` (`(py)*pad`, `(py+1)*pad`, `(py+2)*pad`).
    #[inline(always)]
    pub fn from_ring(ring: &[f32], r0: usize, r1: usize, r2: usize, c: usize) -> Self {
        Self::from_rows(&ring[r0..], &ring[r1..], &ring[r2..], c)
    }
}

#[inline(always)]
pub fn encode_terrain_pixel(algorithm: DemAlgorithm, elev_m: impl Into<f64>) -> [u8; 3] {
    let elev_m = elev_m.into();
    match algorithm {
        DemAlgorithm::Terrarium { .. } => encode_terrarium_rgb(elev_m),
        DemAlgorithm::TerrainRgb { .. } => encode_terrain_rgb(elev_m),
        DemAlgorithm::TerrainRgbCustom { spec, .. } => spec.encode_pixel(elev_m),
        DemAlgorithm::Contours {
            increment,
            thickness,
            minz,
            maxz,
        } => encode_contours_rgb(elev_m as f32, increment, thickness, minz, maxz),
        DemAlgorithm::Hillshade { .. }
        | DemAlgorithm::MultidirectionalHillshade { .. }
        | DemAlgorithm::ShadedRelief { .. }
        | DemAlgorithm::Slope { .. }
        | DemAlgorithm::Aspect
        | DemAlgorithm::Curvature { .. }
        | DemAlgorithm::Tri { .. }
        | DemAlgorithm::Roughness { .. }
        | DemAlgorithm::Tpi { .. }
        | DemAlgorithm::Svf { .. }
        | DemAlgorithm::Openness { .. }
        | DemAlgorithm::Shadows { .. } => [0, 0, 0],
    }
}

/// Canonical `f64` contour-line + terrain-ramp RGB encoder shared across COG/Zarr (`f32`)
/// and pgSTAC (`f64`) pipelines (#3316).
#[inline(always)]
pub fn encode_contours_rgb_f64(
    data: f64,
    increment: f64,
    thickness: f64,
    minz: f64,
    maxz: f64,
) -> [u8; 3] {
    if increment > 0.0 && thickness > 0.0 && data.rem_euclid(increment) < thickness {
        return [0, 0, 0];
    }
    let denom = if (maxz - minz).abs() < 1e-12 {
        1.0
    } else {
        maxz - minz
    };
    let idx = (((data - minz) / denom) * 254.0 + 1.0).clamp(1.0, 255.0) as u8;
    let lut = crate::colormap::ColormapName::Terrain.lut();
    lut.rgb_table()[idx as usize]
}

#[inline(always)]
pub fn encode_contours_rgb(
    elev_m: f32,
    increment: f32,
    thickness: u32,
    minz: f32,
    maxz: f32,
) -> [u8; 3] {
    encode_contours_rgb_f64(
        f64::from(elev_m),
        f64::from(increment),
        f64::from(thickness),
        f64::from(minz),
        f64::from(maxz),
    )
}

#[inline(always)]
pub fn encode_terrarium_rgb(elev_m: impl Into<f64>) -> [u8; 3] {
    crate::TerrariumSpec::DEFAULT.encode_pixel(elev_m.into())
}

#[inline(always)]
pub fn encode_terrain_rgb(elev_m: impl Into<f64>) -> [u8; 3] {
    crate::TerrainRgbSpec::DEFAULT.encode_pixel(elev_m.into())
}

/// What a terrain encoding writes for a sample with no elevation, as `[r, g, b, a]`.
///
/// `Terrarium` and `TerrainRgb` write the encoding of [`DemAlgorithm::nodata_height`] at full
/// alpha when one was asked for, as TiTiler does. Otherwise, and for every other algorithm, the
/// pixel is transparent black: masked.
#[inline]
pub fn terrain_missing_rgba(algorithm: DemAlgorithm) -> [u8; 4] {
    match algorithm.nodata_height().filter(|h| h.is_finite()) {
        Some(height) => {
            let [r, g, b] = encode_terrain_pixel(algorithm, height);
            [r, g, b, 255]
        }
        None => [0, 0, 0, 0],
    }
}

/// [`terrain_missing_rgba`] for an output of three `f32` planes: the encoded
/// [`DemAlgorithm::nodata_height`] when one was asked for, otherwise `NaN` (masked).
#[inline]
pub fn terrain_missing_planes(algorithm: DemAlgorithm) -> [f32; 3] {
    match terrain_missing_rgba(algorithm) {
        [r, g, b, 255] => [f32::from(r), f32::from(g), f32::from(b)],
        _ => [f32::NAN; 3],
    }
}

/// A terrain tile in which no sample has an elevation and a `nodata_height` was asked for: every
/// pixel is `missing`. The last one made is kept per thread, since a DEM's empty tiles all share
/// one answer.
fn missing_terrain_tile(n: usize, missing: [u8; 4], format: OutputFormat) -> Bytes {
    type CachedMissingTerrainTile = (usize, [u8; 4], OutputFormat, Bytes);
    thread_local! {
        static LAST: std::cell::RefCell<Option<CachedMissingTerrainTile>> =
            const { std::cell::RefCell::new(None) };
    }
    LAST.with(|cell| {
        let mut last = cell.borrow_mut();
        if let Some((ln, lm, lf, bytes)) = last.as_ref()
            && (*ln, *lm, *lf) == (n, missing, format)
        {
            return bytes.clone();
        }
        let bytes = encode_rgba_tile(&missing.repeat(n * n), n as u32, true, format);
        // Only retain normal-sized tiles in thread-local cache so oversized exports still
        // render without pinning multi-MiB buffers per worker thread (#1686).
        if bytes.len() <= super::MAX_TLS_IMG_BYTES {
            *last = Some((n, missing, format, bytes.clone()));
        }
        bytes
    })
}

fn fill_planar_rgb_bytes<const B: usize>(
    header: Option<&[u8]>,
    n_px: usize,
    missing: [u8; 4],
    encode: impl Fn(u8) -> [u8; B],
) -> Bytes {
    let mut buf = Vec::with_capacity(header.map_or(0, <[u8]>::len) + 3 * n_px * B);
    if let Some(hdr) = header {
        buf.extend_from_slice(hdr);
    }
    for ch in [missing[0], missing[1], missing[2]] {
        let b = encode(ch);
        for _ in 0..n_px {
            buf.extend_from_slice(&b);
        }
    }
    Bytes::from(buf)
}

/// Encode a `tile_size × tile_size` terrain tile filled uniformly with `missing` (`[r, g, b, 255]`
/// from [`terrain_missing_rgba`]) in any [`OutputFormat`].
pub fn empty_terrain_tile_bytes(tile_size: u32, missing: [u8; 4], format: OutputFormat) -> Bytes {
    if missing[3] == 0 {
        return empty_tile_bytes(tile_size, format, 3);
    }
    let n = tile_size as usize;
    match format {
        OutputFormat::Png
        | OutputFormat::Webp { .. }
        | OutputFormat::Avif { .. }
        | OutputFormat::Jxl { .. }
        | OutputFormat::Jpeg { .. }
        | OutputFormat::RawRgba => missing_terrain_tile(n, missing, format),
        OutputFormat::RawF32 | OutputFormat::Npy => {
            let hdr = matches!(format, OutputFormat::Npy)
                .then(|| crate::encode_npy_f32_header(3, tile_size, tile_size));
            fill_planar_rgb_bytes(hdr.as_deref(), n * n, missing, |ch| {
                f32::from(ch).to_le_bytes()
            })
        }
        OutputFormat::RawF64 | OutputFormat::NpyF64 => {
            let hdr = matches!(format, OutputFormat::NpyF64)
                .then(|| crate::encode_npy_header("<f8", &[3, n, n]));
            fill_planar_rgb_bytes(hdr.as_deref(), n * n, missing, |ch| {
                f64::from(ch).to_le_bytes()
            })
        }
    }
}

#[cfg(target_arch = "wasm32")]
struct DemRowSampler<'a, 'src> {
    src: &'a BandSource<'src>,
    mode: ResampleMode,
    clean: bool,
    scale: (f32, f32),
    wide: Option<&'a WidenedSampler>,
}

#[cfg(target_arch = "wasm32")]
impl DemRowSampler<'_, '_> {
    #[inline(never)]
    fn sample_terrain_row<const N: usize>(
        &self,
        plan: &CoordPlan<N>,
        py: usize,
        row: &mut [f32; N],
    ) -> usize {
        let mut us = [0.0; N];
        let mut vs = [0.0; N];
        let mut len = 0;
        for_each_pixel_in_row(plan, py, |px, u, v| {
            us[px] = u;
            vs[px] = v;
            len = px + 1;
        });
        self.sample_row(false, &us[..len], &vs[..len], &mut row[..len]);
        len
    }

    // Select the interior sampler once per row. V8 can tier up each direct-call
    // loop independently of the encoder and lighting algorithms.
    #[inline(never)]
    fn sample_row(&self, complex: bool, u: &[f32], v: &[f32], out: &mut [f32]) {
        #[inline(never)]
        fn fill(u: &[f32], v: &[f32], out: &mut [f32], sample: impl Fn(f32, f32) -> f32) {
            for ((dst, &u), &v) in out.iter_mut().zip(u).zip(v) {
                *dst = sample(u, v);
            }
        }

        let Self {
            src,
            mode,
            clean,
            scale: (sx, sy),
            wide,
        } = *self;
        if complex {
            fill(u, v, out, |u, v| {
                super::complex::sample_complex_general_scaled(
                    src,
                    u,
                    v,
                    sx,
                    sy,
                    mode,
                    cogzilla_raster::ComplexMode::Intensity,
                )
            });
            return;
        }
        match (mode, clean, wide) {
            (
                ResampleMode::Bilinear
                | ResampleMode::Cubic
                | ResampleMode::CubicSpline
                | ResampleMode::Lanczos,
                _,
                Some(wide),
            ) => fill(u, v, out, |u, v| wide.sample(src, u, v)),
            (ResampleMode::Bilinear, true, _) => {
                fill(u, v, out, |u, v| sample_bilinear::<true>(src, u, v))
            }
            (ResampleMode::Bilinear, false, _) => {
                fill(u, v, out, |u, v| sample_bilinear::<false>(src, u, v))
            }
            (ResampleMode::Nearest, true, _) => {
                fill(u, v, out, |u, v| sample_nearest::<true>(src, u, v))
            }
            (ResampleMode::Nearest, false, _) => {
                fill(u, v, out, |u, v| sample_nearest::<false>(src, u, v))
            }
            (ResampleMode::Cubic, _, _) => fill(u, v, out, |u, v| sample_cubic(src, u, v)),
            (other, _, _) => fill(u, v, out, |u, v| {
                sample_general_unwidened(src, u, v, sx, sy, other)
            }),
        }
    }
}

/// Render a single-band DEM directly into a Terrarium or Mapbox Terrain-RGB tile.
///
/// A sample with no elevation is written as [`terrain_missing_rgba`] (image formats) or
/// [`terrain_missing_planes`] (raw `f32` planes).
pub fn render_terrain_tile<const N: usize>(
    plan: &CoordPlan<N>,
    src: &BandSource<'_>,
    algorithm: DemAlgorithm,
    resample: ResampleMode,
    format: OutputFormat,
) -> Bytes {
    debug_assert_eq!(src.origin(), plan.origin());
    let missing = terrain_missing_rgba(algorithm);
    if src.all_nodata() {
        return empty_terrain_tile_bytes(N as u32, missing, format);
    }
    let missing_planes = terrain_missing_planes(algorithm);
    let clean = super::clean_sampler(plan, resample)(src);
    let opaque = clean && src.all_finite();

    let precise = algorithm.is_terrain_rgb_encoding() && src.has_f64_samples();
    let (scale_x, scale_y) = coord_plan_scale(plan);
    let widen = resample != ResampleMode::Nearest && plan_widened_scale(plan, resample).is_some();
    let wide = widen.then(|| WidenedSampler::new(resample, scale_x, scale_y));

    #[cfg(not(target_arch = "wasm32"))]
    let sample_px = |u: f32, v: f32| -> f32 {
        match (resample, clean) {
            (
                ResampleMode::Bilinear
                | ResampleMode::Cubic
                | ResampleMode::CubicSpline
                | ResampleMode::Lanczos,
                _,
            ) if widen => wide.as_ref().map_or(f32::NAN, |w| w.sample(src, u, v)),
            (ResampleMode::Bilinear, true) => sample_bilinear::<true>(src, u, v),
            (ResampleMode::Bilinear, false) => sample_bilinear::<false>(src, u, v),
            (ResampleMode::Nearest, true) => sample_nearest::<true>(src, u, v),
            (ResampleMode::Nearest, false) => sample_nearest::<false>(src, u, v),
            (ResampleMode::Cubic, _) => sample_cubic(src, u, v),
            (other, _) => sample_general_unwidened(src, u, v, scale_x, scale_y, other),
        }
    };

    #[cfg(target_arch = "wasm32")]
    let sampler = DemRowSampler {
        src,
        mode: resample,
        clean,
        scale: (scale_x, scale_y),
        wide: wide.as_ref(),
    };

    // Native fuses sampling and encoding. Wasm shares its sampling loops with the DEM halo.
    macro_rules! terrain_row {
        ($py:expr, |$px:ident, $elev:ident| $encode:block) => {{
            if precise {
                // CoordPlan offsets are local, while the f64 sampler takes absolute pixels.
                let origin = plan.origin();
                for_each_pixel_in_row(plan, $py, |$px, u, v| {
                    let $elev = super::sample_f64_scaled(
                        src,
                        f64::from(origin.col) + f64::from(u),
                        f64::from(origin.row) + f64::from(v),
                        scale_x.into(),
                        scale_y.into(),
                        resample,
                    );
                    $encode
                });
            } else {
                #[cfg(not(target_arch = "wasm32"))]
                for_each_pixel_in_row(plan, $py, |$px, u, v| {
                    let $elev = sample_px(u, v);
                    $encode
                });
                #[cfg(target_arch = "wasm32")]
                {
                    let mut row = [0.0; N];
                    let len = sampler.sample_terrain_row(plan, $py, &mut row);
                    for ($px, &$elev) in row[..len].iter().enumerate() {
                        $encode
                    }
                }
            }
        }};
    }

    match format {
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64 => {
            super::rgb::encode_plane_rows::<N, 3, f32>(format, |py, write| {
                terrain_row!(py, |px, elev| {
                    write(px, terrain_sample_f32(algorithm, elev, 255, missing_planes));
                });
            })
        }
        OutputFormat::Png
        | OutputFormat::Webp { .. }
        | OutputFormat::Avif { .. }
        | OutputFormat::Jxl { .. }
        | OutputFormat::Jpeg { .. }
            if opaque =>
        {
            SCRATCH.with(|cell| {
                let mut guard = cell.borrow_mut();
                let sc = &mut *guard;
                let flat_dem = if matches!(format, OutputFormat::Png)
                    && resample == ResampleMode::Bilinear
                    && !widen
                {
                    src.single_block_flat()
                } else {
                    None
                };
                if flat_dem.is_some() && sc.f32_row.len() < N {
                    sc.f32_row.resize(N, 0.0);
                }
                let frow = &mut sc.f32_row;
                super::rgb::encode_packed_rgb_rows_with_scratch::<N, false>(
                    format,
                    &mut sc.img_buf,
                    &mut sc.row_buf,
                    |py, row_rgb| {
                        if let (
                            CoordPlan::Separable1D { u, v, .. },
                            Some((slice, bc, br, stride)),
                        ) = (plan, flat_dem)
                        {
                            let (y0_raw, fy) = fast_floor_i32(v[py] - br as f32);
                            let max_y = ((slice.len() / stride) as i32 - 2).max(0);
                            let y0 = y0_raw.clamp(0, max_y) as usize;
                            let r0_off = y0 * stride;
                            let r1_off = r0_off + stride;
                            let frow = &mut frow[..N];
                            bilinear_row_flat_dispatch::<N>(
                                u,
                                bc,
                                &slice[r0_off..r0_off + stride],
                                &slice[r1_off..r1_off + stride],
                                fy,
                                frow,
                            );
                            for px in 0..N {
                                let [r, g, b] = encode_terrain_pixel(algorithm, frow[px]);
                                let off = px * 3;
                                row_rgb[off] = r;
                                row_rgb[off + 1] = g;
                                row_rgb[off + 2] = b;
                            }
                        } else {
                            terrain_row!(py, |px, elev| {
                                let [r, g, b] = encode_terrain_pixel(algorithm, elev);
                                let off = px * 3;
                                row_rgb[off] = r;
                                row_rgb[off + 1] = g;
                                row_rgb[off + 2] = b;
                            });
                        }
                    },
                )
            })
        }
        OutputFormat::Png
        | OutputFormat::Webp { .. }
        | OutputFormat::Avif { .. }
        | OutputFormat::Jxl { .. }
        | OutputFormat::Jpeg { .. }
        | OutputFormat::RawRgba => {
            super::rgb::encode_packed_rgb_rows::<N, true>(format, |py, row_rgba| {
                if opaque {
                    terrain_row!(py, |px, elev| {
                        let [r, g, b] = encode_terrain_pixel(algorithm, elev);
                        let off = px * 4;
                        row_rgba[off] = r;
                        row_rgba[off + 1] = g;
                        row_rgba[off + 2] = b;
                        row_rgba[off + 3] = 255;
                    });
                } else {
                    terrain_row!(py, |px, elev| {
                        let off = px * 4;
                        row_rgba[off..off + 4]
                            .copy_from_slice(&terrain_sample_rgba(algorithm, elev, 255, missing));
                    });
                }
            })
        }
    }
}

/// numpy's gradient along one axis at a pixel `c` between `lo` and `hi`, in elevation per
/// pixel: the centred difference over two pixels, or the one-sided difference over one where
/// a neighbour is missing, as numpy takes it on an array's edge.
#[inline(always)]
pub fn dem_gradient(lo: f32, c: f32, hi: f32) -> f32 {
    match (!lo.is_finite(), !hi.is_finite()) {
        (false, false) => 0.5 * (hi - lo),
        (true, false) => hi - c,
        (false, true) => c - lo,
        (true, true) => 0.0,
    }
}

#[inline(always)]
fn multidir_weighted_p(nx: f32, ny: f32, r_sq: f32) -> f32 {
    if r_sq <= 1e-24 {
        return 0.0;
    }
    const S2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let inv_r_sq = 1.0 / r_sq;
    let p0 = -S2 * (nx + ny); // 225°
    let p1 = -nx; // 270°
    let p2 = S2 * (ny - nx); // 315°
    let p3 = ny; // 360°
    let w0 = 1.0 - p0 * p0 * inv_r_sq;
    let w1 = 1.0 - p1 * p1 * inv_r_sq;
    let w2 = 1.0 - p2 * p2 * inv_r_sq;
    let w3 = 1.0 - p3 * p3 * inv_r_sq;
    0.5 * (w0 * p0 + w1 * p1 + w2 * p2 + w3 * p3)
}

#[inline(always)]
fn hillshade_sun_vector(azimuth_deg: f32, altitude_deg: f32) -> (f32, f32, f32) {
    let az = azimuth_deg.to_radians();
    let alt = altitude_deg.to_radians();
    let cos_alt = alt.cos();
    (az.sin() * cos_alt, az.cos() * cos_alt, alt.sin())
}

/// Continuous Lambertian dot product `dot in [-1, 1]` plus the flat-ground dot `sin(alt)`.
#[inline(always)]
pub(super) fn hillshade_dot_from_grad(
    gx: f32,
    gy: f32,
    azimuth_deg: f32,
    altitude_deg: f32,
    z_factor: f32,
    multidirectional: bool,
) -> (f32, f32) {
    let nx = -z_factor * gx;
    let ny = z_factor * gy;
    let r_sq = nx * nx + ny * ny;
    let (numerator, sin_alt) = if multidirectional {
        let alt = altitude_deg.to_radians();
        let sin_alt = alt.sin();
        (
            multidir_weighted_p(nx, ny, r_sq) * alt.cos() + sin_alt,
            sin_alt,
        )
    } else {
        let (sun_e, sun_n, sin_alt) = hillshade_sun_vector(azimuth_deg, altitude_deg);
        (nx * sun_e + ny * sun_n + sin_alt, sin_alt)
    };
    let dot = numerator / (r_sq + 1.0).sqrt();
    (dot, sin_alt)
}

use crate::oklab::LightnessPlan;

/// Relighting plan for an sRGB triple: its OKLab lightness plus the chroma needed to rebuild
/// the colour at a new lightness ([`LightnessPlan::with_lightness`]).
#[inline(always)]
pub(super) fn srgb_to_oklab_plan(rgb: [u8; 3]) -> LightnessPlan {
    LightnessPlan::new(rgb)
}

/// Exact linear -> sRGB byte encode (the slow path `cmaps` takes near rounding ties).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn linear_to_srgb_ch_exact(c: f32) -> u8 {
    let s = 1.055 * c.powf(1.0 / 2.4) - 0.055;
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Perceptually modulate an sRGB triple's OKLab lightness `L` around flat-ground illumination
/// `flat_dot = sin(alt)`, with smooth linear-sRGB radial gamut preservation.
#[inline(always)]
pub fn oklab_modulate_rgb(rgb: [u8; 3], dot: f32, flat_dot: f32, blend_intensity: f32) -> [u8; 3] {
    let blend = blend_intensity.clamp(0.0, 1.0);
    if blend <= 0.0 {
        return rgb;
    }
    let plan = srgb_to_oklab_plan(rgb);
    let l_ok = plan.lightness();
    let delta = dot - flat_dot;
    let rel = if delta >= 0.0 {
        delta / (1.0 - flat_dot).max(1e-4)
    } else {
        delta / (1.0 + flat_dot).max(1e-4)
    }
    .clamp(-1.0, 1.0);
    let l_new = if rel >= 0.0 {
        l_ok + (1.0 - l_ok) * rel * blend * 0.65
    } else {
        l_ok * (1.0 + rel * blend * 0.85)
    }
    .clamp(0.0, 1.0);
    plan.with_lightness(l_new)
}

/// Evaluate one fused hypsometric shaded-relief pixel from a 5-tap neighborhood and colormap.
/// Color ramp, rescale range, and DEM algorithm parameters for shaded relief evaluation.
#[derive(Debug, Clone, Copy)]
pub struct ShadedReliefStyle<'a> {
    /// Elevation ramp retaining both LUT endpoints.
    pub ramp: cogzilla_raster::RescaleSpec,
    /// 256-entry RGB colormap lookup table.
    pub lut_rgb: &'a [[u8; 3]; 256],
    /// Optional custom discrete/continuous colormap override.
    pub custom: Option<&'a CustomColormapLookup>,
    /// Shaded-relief DEM algorithm configuration.
    pub alg: DemAlgorithm,
}

/// Precomputed 256-entry OKLab colormap table (`[l_ok, dl, dm, ds]`, 4 KiB) + hoisted hillshade
/// constants so tile-wide `ShadedRelief` avoids 196k per-pixel `cbrt` + trig calls per 256×256 tile.
#[allow(clippy::excessive_precision)]
struct ShadedReliefFastPlan {
    /// Per colormap index: the entry's OKLab relighting plan.
    oklab: [LightnessPlan; 256],
    /// Per colormap index: `[l_ok, dl, dm, ds]` for the wasm SIMD path.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    lms: [[f32; 4]; 256],
    z_factor: f32,
    sin_alt: f32,
    cos_alt: f32,
    sun_e: f32,
    sun_n: f32,
    multidirectional: bool,
    inv_pos: f32,
    inv_neg: f32,
    blend_pos: f32,
    blend_neg: f32,
}

impl ShadedReliefFastPlan {
    fn build(
        lut_rgb: &[[u8; 3]; 256],
        azimuth_deg: f32,
        altitude_deg: f32,
        z_factor: f32,
        blend: f32,
        multidirectional: bool,
    ) -> Self {
        let oklab = std::array::from_fn(|i| srgb_to_oklab_plan(lut_rgb[i]));
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let lms = std::array::from_fn(|i| {
            let [dl, dm, ds] = oklab[i].lms_offsets();
            [oklab[i].lightness(), dl, dm, ds]
        });
        let alt = altitude_deg.to_radians();
        let (sin_alt, cos_alt) = (alt.sin(), alt.cos());
        let az = azimuth_deg.to_radians();
        Self {
            oklab,
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            lms,
            z_factor,
            sin_alt,
            cos_alt,
            sun_e: az.sin() * cos_alt,
            sun_n: az.cos() * cos_alt,
            multidirectional,
            inv_pos: 1.0 / (1.0 - sin_alt).max(1e-4),
            inv_neg: 1.0 / (1.0 + sin_alt).max(1e-4),
            blend_pos: blend * 0.65,
            blend_neg: blend * 0.85,
        }
    }

    #[inline(always)]
    fn eval_pixel(&self, idx: usize, gx: f32, gy: f32) -> [u8; 4] {
        let nx = -self.z_factor * gx;
        let ny = self.z_factor * gy;
        let r_sq = nx * nx + ny * ny;
        let dot = if self.multidirectional {
            (multidir_weighted_p(nx, ny, r_sq) * self.cos_alt + self.sin_alt) / (r_sq + 1.0).sqrt()
        } else {
            (nx * self.sun_e + ny * self.sun_n + self.sin_alt) / (r_sq + 1.0).sqrt()
        };

        let delta = dot - self.sin_alt;
        let rel = if delta >= 0.0 {
            delta * self.inv_pos
        } else {
            delta * self.inv_neg
        }
        .clamp(-1.0, 1.0);

        let plan = &self.oklab[idx];
        let l_ok = plan.lightness();
        let l_new = if rel >= 0.0 {
            l_ok + (1.0 - l_ok) * rel * self.blend_pos
        } else {
            l_ok * (1.0 + rel * self.blend_neg)
        }
        .clamp(0.0, 1.0);
        let [r, g, b] = plan.with_lightness(l_new);
        [r, g, b, 255]
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[allow(clippy::excessive_precision)]
    #[target_feature(enable = "simd128")]
    unsafe fn linear_to_srgb_4x_wasm(v: core::arch::wasm32::v128) -> [u8; 4] {
        use core::arch::wasm32::*;
        let zero = f32x4_splat(0.0);
        let one = f32x4_splat(1.0);
        let c = f32x4_pmin(f32x4_pmax(v, zero), one);
        let t = f32x4_sqrt(f32x4_sqrt(c));
        let p = f32x4_add(
            f32x4_mul(
                f32x4_add(
                    f32x4_mul(
                        f32x4_add(
                            f32x4_mul(
                                f32x4_add(
                                    f32x4_mul(
                                        f32x4_add(
                                            f32x4_mul(f32x4_splat(-16.134_857_177_7), t),
                                            f32x4_splat(69.987_907_409_7),
                                        ),
                                        t,
                                    ),
                                    f32x4_splat(-142.735_229_492_2),
                                ),
                                t,
                            ),
                            f32x4_splat(317.617_462_158_2),
                        ),
                        t,
                    ),
                    f32x4_splat(41.968_143_463_1),
                ),
                t,
            ),
            f32x4_splat(-15.704_491_615_3),
        );
        let half = f32x4_splat(0.5);
        let a = f32x4_add(p, half);
        let lin = f32x4_add(f32x4_mul(c, f32x4_splat(12.92 * 255.0)), half);
        let is_toe = f32x4_le(c, f32x4_splat(0.0031308));
        let out_f = f32x4_pmin(
            f32x4_pmax(v128_bitselect(lin, a, is_toe), zero),
            f32x4_splat(255.0),
        );
        let u = u32x4_trunc_sat_f32x4(out_f);
        let mut res = [
            u32x4_extract_lane::<0>(u) as u8,
            u32x4_extract_lane::<1>(u) as u8,
            u32x4_extract_lane::<2>(u) as u8,
            u32x4_extract_lane::<3>(u) as u8,
        ];
        let diff = f32x4_abs(f32x4_sub(a, f32x4_nearest(a)));
        let need_exact = v128_andnot(f32x4_le(diff, f32x4_splat(1.0 / 256.0)), is_toe);
        if v128_any_true(need_exact) {
            let mask = i32x4_bitmask(need_exact);
            if (mask & 1) != 0 {
                res[0] = linear_to_srgb_ch_exact(f32x4_extract_lane::<0>(c));
            }
            if (mask & 2) != 0 {
                res[1] = linear_to_srgb_ch_exact(f32x4_extract_lane::<1>(c));
            }
            if (mask & 4) != 0 {
                res[2] = linear_to_srgb_ch_exact(f32x4_extract_lane::<2>(c));
            }
            if (mask & 8) != 0 {
                res[3] = linear_to_srgb_ch_exact(f32x4_extract_lane::<3>(c));
            }
        }
        res
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[allow(clippy::excessive_precision, clippy::too_many_arguments)]
    #[target_feature(enable = "simd128")]
    unsafe fn eval_row_wasm(
        &self,
        row_n: &[f32],
        row_c: &[f32],
        row_s: &[f32],
        halo: usize,
        px_start: usize,
        px_end: usize,
        ramp: cogzilla_raster::RescaleSpec,
        dst_row: &mut [u8],
    ) -> bool {
        use core::arch::wasm32::*;
        let v_zero = f32x4_splat(0.0);
        let v_one = f32x4_splat(1.0);
        let v_neg_one = f32x4_splat(-1.0);
        let v_half = f32x4_splat(0.5);
        let v_zf = f32x4_splat(self.z_factor);
        let v_neg_zf = f32x4_splat(-self.z_factor);
        let v_sin_alt = f32x4_splat(self.sin_alt);
        let v_cos_alt = f32x4_splat(self.cos_alt);
        let v_sun_e = f32x4_splat(self.sun_e);
        let v_sun_n = f32x4_splat(self.sun_n);
        let v_inv_pos = f32x4_splat(self.inv_pos);
        let v_inv_neg = f32x4_splat(self.inv_neg);
        let v_blend_pos = f32x4_splat(self.blend_pos);
        let v_blend_neg = f32x4_splat(self.blend_neg);
        let v_eps = f32x4_splat(1e-6);

        let v_inf = f32x4_splat(f32::INFINITY);
        let mut any_transparent = false;

        let mut px = px_start;
        while px + 4 <= px_end {
            let c = px + halo;
            // SAFETY: Caller ensures `row_n`, `row_c`, `row_s` have length `>= px_end + 2 * halo`
            // with `halo >= 1`, so `c - 1..c + 5` is strictly in bounds.
            let vn = unsafe { v128_load(row_n.as_ptr().add(c).cast()) };
            // SAFETY: The four-lane loop leaves one halo pixel on each side of this row.
            let vw = unsafe { v128_load(row_c.as_ptr().add(c - 1).cast()) };
            // SAFETY: The four-lane loop leaves one halo pixel on each side of this row.
            let vc = unsafe { v128_load(row_c.as_ptr().add(c).cast()) };
            // SAFETY: The four-lane loop leaves one halo pixel on each side of this row.
            let ve = unsafe { v128_load(row_c.as_ptr().add(c + 1).cast()) };
            // SAFETY: The four-lane loop leaves one halo pixel on each side of this row.
            let vs = unsafe { v128_load(row_s.as_ptr().add(c).cast()) };

            let fin_n = f32x4_lt(f32x4_abs(vn), v_inf);
            let fin_w = f32x4_lt(f32x4_abs(vw), v_inf);
            let fin_c = f32x4_lt(f32x4_abs(vc), v_inf);
            let fin_e = f32x4_lt(f32x4_abs(ve), v_inf);
            let fin_s = f32x4_lt(f32x4_abs(vs), v_inf);
            let all_fin = v128_and(
                v128_and(v128_and(fin_n, fin_w), v128_and(fin_c, fin_e)),
                fin_s,
            );
            if !i32x4_all_true(all_fin) {
                for k in 0..4 {
                    let ck = c + k;
                    let z_c = row_c[ck];
                    let dst = &mut dst_row[(px + k) * 4..(px + k) * 4 + 4];
                    if z_c.is_finite() {
                        let idx = ramp.apply_u8(z_c) as usize;
                        let gx = dem_gradient(row_c[ck - 1], z_c, row_c[ck + 1]);
                        let gy = dem_gradient(row_n[ck], z_c, row_s[ck]);
                        dst.copy_from_slice(&self.eval_pixel(idx, gx, gy));
                    } else {
                        any_transparent = true;
                        dst.copy_from_slice(&[0, 0, 0, 0]);
                    }
                }
                px += 4;
                continue;
            }

            // SAFETY: simd128 is enabled for this entire row kernel.
            let idxs = u32x4_trunc_sat_f32x4(unsafe { crate::simd_f32::rescale(vc, ramp) });
            let i0 = u32x4_extract_lane::<0>(idxs) as usize;
            let i1 = u32x4_extract_lane::<1>(idxs) as usize;
            let i2 = u32x4_extract_lane::<2>(idxs) as usize;
            let i3 = u32x4_extract_lane::<3>(idxs) as usize;

            let e0 = self.lms[i0];
            let e1 = self.lms[i1];
            let e2 = self.lms[i2];
            let e3 = self.lms[i3];
            let v_lok = f32x4(e0[0], e1[0], e2[0], e3[0]);
            let v_dl = f32x4(e0[1], e1[1], e2[1], e3[1]);
            let v_dm = f32x4(e0[2], e1[2], e2[2], e3[2]);
            let v_ds = f32x4(e0[3], e1[3], e2[3], e3[3]);

            let gx = f32x4_mul(v_half, f32x4_sub(ve, vw));
            let gy = f32x4_mul(v_half, f32x4_sub(vs, vn));
            let nx = f32x4_mul(v_neg_zf, gx);
            let ny = f32x4_mul(v_zf, gy);
            let r_sq = f32x4_add(f32x4_mul(nx, nx), f32x4_mul(ny, ny));
            let norm = f32x4_sqrt(f32x4_add(r_sq, v_one));

            let dot = if self.multidirectional {
                let s2 = f32x4_splat(std::f32::consts::FRAC_1_SQRT_2);
                let safe_r_sq = f32x4_pmax(r_sq, f32x4_splat(1e-24));
                let inv_r_sq = f32x4_div(v_one, safe_r_sq);
                let p0 = f32x4_mul(f32x4_neg(s2), f32x4_add(nx, ny));
                let p1 = f32x4_neg(nx);
                let p2 = f32x4_mul(s2, f32x4_sub(ny, nx));
                let p3 = ny;
                let w0 = f32x4_sub(v_one, f32x4_mul(f32x4_mul(p0, p0), inv_r_sq));
                let w1 = f32x4_sub(v_one, f32x4_mul(f32x4_mul(p1, p1), inv_r_sq));
                let w2 = f32x4_sub(v_one, f32x4_mul(f32x4_mul(p2, p2), inv_r_sq));
                let w3 = f32x4_sub(v_one, f32x4_mul(f32x4_mul(p3, p3), inv_r_sq));
                let wp_raw = f32x4_mul(
                    v_half,
                    f32x4_add(
                        f32x4_add(f32x4_mul(w0, p0), f32x4_mul(w1, p1)),
                        f32x4_add(f32x4_mul(w2, p2), f32x4_mul(w3, p3)),
                    ),
                );
                let wp = v128_bitselect(wp_raw, v_zero, f32x4_gt(r_sq, f32x4_splat(1e-24)));
                f32x4_div(f32x4_add(f32x4_mul(wp, v_cos_alt), v_sin_alt), norm)
            } else {
                let num = f32x4_add(
                    f32x4_add(f32x4_mul(nx, v_sun_e), f32x4_mul(ny, v_sun_n)),
                    v_sin_alt,
                );
                f32x4_div(num, norm)
            };

            let delta = f32x4_sub(dot, v_sin_alt);
            let delta_ge0 = f32x4_ge(delta, v_zero);
            let rel_raw = f32x4_mul(delta, v128_bitselect(v_inv_pos, v_inv_neg, delta_ge0));
            let rel = f32x4_pmin(f32x4_pmax(rel_raw, v_neg_one), v_one);

            let l_pos = f32x4_add(
                v_lok,
                f32x4_mul(f32x4_mul(f32x4_sub(v_one, v_lok), rel), v_blend_pos),
            );
            let l_neg = f32x4_mul(v_lok, f32x4_add(v_one, f32x4_mul(rel, v_blend_neg)));
            let l_new = f32x4_pmin(
                f32x4_pmax(v128_bitselect(l_pos, l_neg, f32x4_ge(rel, v_zero)), v_zero),
                v_one,
            );

            let l_p = f32x4_add(l_new, v_dl);
            let m_p = f32x4_add(l_new, v_dm);
            let s_p = f32x4_add(l_new, v_ds);

            let l3 = f32x4_mul(f32x4_mul(l_p, l_p), l_p);
            let m3 = f32x4_mul(f32x4_mul(m_p, m_p), m_p);
            let s3 = f32x4_mul(f32x4_mul(s_p, s_p), s_p);

            let mut or = f32x4_add(
                f32x4_add(
                    f32x4_mul(f32x4_splat(4.0767416621), l3),
                    f32x4_mul(f32x4_splat(-3.3077115913), m3),
                ),
                f32x4_mul(f32x4_splat(0.2309699292), s3),
            );
            let mut og = f32x4_add(
                f32x4_add(
                    f32x4_mul(f32x4_splat(-1.2684380046), l3),
                    f32x4_mul(f32x4_splat(2.6097574011), m3),
                ),
                f32x4_mul(f32x4_splat(-0.3413193965), s3),
            );
            let mut ob = f32x4_add(
                f32x4_add(
                    f32x4_mul(f32x4_splat(-0.0041960863), l3),
                    f32x4_mul(f32x4_splat(-0.7034186147), m3),
                ),
                f32x4_mul(f32x4_splat(1.7076147010), s3),
            );

            let g_gray = f32x4_pmin(
                f32x4_pmax(f32x4_mul(f32x4_mul(l_new, l_new), l_new), v_zero),
                v_one,
            );
            let c_min = f32x4_pmin(f32x4_pmin(or, og), ob);
            let c_max = f32x4_pmax(f32x4_pmax(or, og), ob);
            let t_lo = f32x4_div(g_gray, f32x4_pmax(f32x4_sub(g_gray, c_min), v_eps));
            let t_hi = f32x4_div(
                f32x4_sub(v_one, g_gray),
                f32x4_pmax(f32x4_sub(c_max, g_gray), v_eps),
            );
            let mut t = v128_bitselect(f32x4_pmin(v_one, t_lo), v_one, f32x4_lt(c_min, v_zero));
            t = v128_bitselect(f32x4_pmin(t, t_hi), t, f32x4_gt(c_max, v_one));
            if v128_any_true(f32x4_lt(t, v_one)) {
                let t = f32x4_pmax(t, v_zero);
                or = f32x4_add(g_gray, f32x4_mul(t, f32x4_sub(or, g_gray)));
                og = f32x4_add(g_gray, f32x4_mul(t, f32x4_sub(og, g_gray)));
                ob = f32x4_add(g_gray, f32x4_mul(t, f32x4_sub(ob, g_gray)));
            }

            // SAFETY: This SIMD-only path supplies one full vector for the channel.
            let rs = unsafe { Self::linear_to_srgb_4x_wasm(or) };
            // SAFETY: This SIMD-only path supplies one full vector for the channel.
            let gs = unsafe { Self::linear_to_srgb_4x_wasm(og) };
            // SAFETY: This SIMD-only path supplies one full vector for the channel.
            let bs = unsafe { Self::linear_to_srgb_4x_wasm(ob) };
            let out = &mut dst_row[px * 4..px * 4 + 16];
            out[0] = rs[0];
            out[1] = gs[0];
            out[2] = bs[0];
            out[3] = 255;
            out[4] = rs[1];
            out[5] = gs[1];
            out[6] = bs[1];
            out[7] = 255;
            out[8] = rs[2];
            out[9] = gs[2];
            out[10] = bs[2];
            out[11] = 255;
            out[12] = rs[3];
            out[13] = gs[3];
            out[14] = bs[3];
            out[15] = 255;
            px += 4;
        }
        while px < px_end {
            let c = px + halo;
            let z_c = row_c[c];
            let dst = &mut dst_row[px * 4..px * 4 + 4];
            if z_c.is_finite() {
                let idx = ramp.apply_u8(z_c) as usize;
                let gx = dem_gradient(row_c[c - 1], z_c, row_c[c + 1]);
                let gy = dem_gradient(row_n[c], z_c, row_s[c]);
                dst.copy_from_slice(&self.eval_pixel(idx, gx, gy));
            } else {
                any_transparent = true;
                dst.copy_from_slice(&[0, 0, 0, 0]);
            }
            px += 1;
        }
        any_transparent
    }
}

/// Evaluate a single Shaded Relief pixel (hypsometric tint modulated in OKLab by
/// single- or multi-directional hillshade illumination) from its 5-tap cardinal cross `[n, w, z_c, e, s]`.
#[inline(always)]
pub fn eval_shaded_relief_pixel(cross: [f32; 5], style: ShadedReliefStyle<'_>) -> [u8; 4] {
    let [n, w, z_c, e, s] = cross;
    let ShadedReliefStyle {
        ramp,
        lut_rgb,
        custom,
        alg,
    } = style;
    if !z_c.is_finite() {
        return [0, 0, 0, 0];
    }
    let DemAlgorithm::ShadedRelief {
        azimuth_deg,
        altitude_deg,
        z_factor,
        blend_intensity,
        multidirectional,
        ..
    } = alg
    else {
        return [0, 0, 0, 0];
    };
    let [r, g, b, a] = if let Some(cmap) = custom {
        cmap.color(z_c, ramp.min(), ramp.max())
    } else {
        let idx = ramp.apply_u8(z_c) as usize;
        let [cr, cg, cb] = lut_rgb[idx];
        [cr, cg, cb, 255]
    };
    if a == 0 {
        return [0, 0, 0, 0];
    }
    let gx = dem_gradient(w, z_c, e);
    let gy = dem_gradient(n, z_c, s);
    let (dot, flat_dot) = hillshade_dot_from_grad(
        gx,
        gy,
        azimuth_deg,
        altitude_deg,
        z_factor,
        multidirectional,
    );
    let [mr, mg, mb] = oklab_modulate_rgb([r, g, b], dot, flat_dot, blend_intensity);
    [mr, mg, mb, a]
}

/// Evaluate a DEM algorithm at the pixel `c` of a 3x3 stencil, with inverse pixel sizes
/// East-West (`inv_dx`) and North-South (`inv_dy`) in the grid's own units (or ground metres for
/// [`DemAlgorithm::Curvature`]). Hillshade, as TiTiler's, takes the gradient per pixel and ignores
/// them.
#[inline(always)]
pub fn eval_dem_stencil(
    stencil: DemStencil3x3,
    inv_dx: f32,
    inv_dy: f32,
    alg: DemAlgorithm,
) -> f32 {
    let DemStencil3x3 {
        nw,
        n,
        ne,
        w,
        c: z_c,
        e,
        sw,
        s,
        se,
    } = stencil;
    if !z_c.is_finite() {
        return f32::NAN;
    }
    // Per pixel, East-going and South-going.
    let gx = dem_gradient(w, z_c, e);
    let gy = dem_gradient(n, z_c, s);

    match alg {
        // Plain hillshade keeps an arm of its own with a literal `multidirectional = false`: in
        // the shared arm, the runtime flag cost hillshade over DEMs with nodata 5-15% (#2061).
        DemAlgorithm::Hillshade {
            azimuth_deg,
            altitude_deg,
            z_factor,
        } => {
            let (dot, _) =
                hillshade_dot_from_grad(gx, gy, azimuth_deg, altitude_deg, z_factor, false);
            cogzilla_raster::Rounding::Truncate.apply_f32((dot * 127.5 + 127.5).clamp(0.0, 255.0))
        }
        DemAlgorithm::MultidirectionalHillshade {
            altitude_deg,
            z_factor,
        }
        | DemAlgorithm::ShadedRelief {
            altitude_deg,
            z_factor,
            ..
        } => {
            let (az, multi) = match alg {
                DemAlgorithm::ShadedRelief {
                    azimuth_deg,
                    multidirectional,
                    ..
                } => (azimuth_deg, multidirectional),
                _ => (0.0, true),
            };
            let (dot, _) = hillshade_dot_from_grad(gx, gy, az, altitude_deg, z_factor, multi);
            cogzilla_raster::Rounding::Truncate.apply_f32((dot * 127.5 + 127.5).clamp(0.0, 255.0))
        }
        DemAlgorithm::Slope { z_factor } => {
            let dz_dx = gx * inv_dx;
            let dz_dy = gy * inv_dy;
            let grad = (dz_dx * dz_dx + dz_dy * dz_dy).sqrt() * z_factor;
            rastermath::math::fast_atan_f32(grad).to_degrees()
        }
        DemAlgorithm::Aspect => {
            let dz_dx = gx * inv_dx;
            let dz_dy = gy * inv_dy;
            if dz_dx.abs() < 1e-12 && dz_dy.abs() < 1e-12 {
                return f32::NAN;
            }
            // Downhill vector in (East, North) is (-dz_dx, +dz_dy)
            let bearing = rastermath::math::fast_atan2_f32(-dz_dx, dz_dy).to_degrees();
            // Adding 360 to a tiny negative angle can round to 360 in f32.
            let wrapped = bearing.rem_euclid(360.0);
            if wrapped >= 360.0 { 0.0 } else { wrapped }
        }
        DemAlgorithm::Curvature { kind, z_factor } => {
            let zf = z_factor as f64;
            let idx = inv_dx as f64;
            let idy = inv_dy as f64;
            // East (+x) and North (+y) slopes; `gy` is South-going.
            let p = zf * (gx as f64) * idx;
            let q = -zf * (gy as f64) * idy;
            let z_c64 = z_c as f64;
            let z_xx = if w.is_finite() && e.is_finite() {
                zf * (((e as f64) - z_c64) + ((w as f64) - z_c64)) * idx * idx
            } else {
                0.0
            };
            let z_yy = if n.is_finite() && s.is_finite() {
                zf * (((n as f64) - z_c64) + ((s as f64) - z_c64)) * idy * idy
            } else {
                0.0
            };
            let z_xy = if nw.is_finite() && ne.is_finite() && sw.is_finite() && se.is_finite() {
                zf * 0.25 * (((ne as f64) - (nw as f64)) - ((se as f64) - (sw as f64))) * idx * idy
            } else {
                0.0
            };
            if !z_xx.is_finite()
                || !z_yy.is_finite()
                || !z_xy.is_finite()
                || !p.is_finite()
                || !q.is_finite()
            {
                return f32::NAN;
            }
            let s2 = p * p + q * q;
            let w1 = 1.0 + s2;
            let val = match kind {
                CurvatureKind::Mean => {
                    ((1.0 + q * q) * z_xx - 2.0 * p * q * z_xy + (1.0 + p * p) * z_yy)
                        / (2.0 * w1 * w1.sqrt())
                }
                CurvatureKind::Profile => {
                    if s2 < 1e-18 {
                        0.0
                    } else {
                        (p * p * z_xx + 2.0 * p * q * z_xy + q * q * z_yy) / (s2 * w1 * w1.sqrt())
                    }
                }
                CurvatureKind::Planform => {
                    if s2 < 1e-18 {
                        0.0
                    } else {
                        (q * q * z_xx - 2.0 * p * q * z_xy + p * p * z_yy) / (s2 * s2.sqrt())
                    }
                }
                CurvatureKind::Tangential => {
                    if s2 < 1e-18 {
                        0.0
                    } else {
                        (q * q * z_xx - 2.0 * p * q * z_xy + p * p * z_yy) / (s2 * w1.sqrt())
                    }
                }
                CurvatureKind::Gaussian => (z_xx * z_yy - z_xy * z_xy) / (w1 * w1),
            };
            val as f32
        }
        DemAlgorithm::Tri { normalize } => {
            // Riley (1999) / gdaldem TRI: sqrt(sum_{i=1..8} (z_i - z_c)^2); scales by 8 / cnt on partial coastline windows.
            let z0 = z_c as f64;
            let mut sum_sq = 0.0_f64;
            let mut cnt = 0u32;
            for v in [nw, n, ne, w, e, sw, s, se] {
                if v.is_finite() {
                    let d = (v as f64) - z0;
                    sum_sq += d * d;
                    cnt += 1;
                }
            }
            if cnt == 0 {
                0.0
            } else {
                let raw = if cnt == 8 {
                    sum_sq.sqrt()
                } else {
                    (sum_sq * (8.0 / cnt as f64)).sqrt()
                };
                let scale = if normalize {
                    0.5 * (inv_dx + inv_dy) as f64
                } else {
                    1.0
                };
                (raw * scale) as f32
            }
        }
        DemAlgorithm::Roughness { normalize } => {
            // GDALRoughnessAlg: max - min over all finite cells in the 3x3 window (including z_c).
            let mut lo = z_c;
            let mut hi = z_c;
            for v in [nw, n, ne, w, e, sw, s, se] {
                if v.is_finite() {
                    if v < lo {
                        lo = v;
                    }
                    if v > hi {
                        hi = v;
                    }
                }
            }
            let raw = hi - lo;
            if normalize {
                raw * (0.5 * (inv_dx + inv_dy))
            } else {
                raw
            }
        }
        DemAlgorithm::Tpi { normalize, .. } => {
            // GDALTPIAlg: z_c - mean(8 neighbors), excluding z_c and non-finite neighbors.
            let mut sum = 0.0_f64;
            let mut cnt = 0u32;
            for v in [nw, n, ne, w, e, sw, s, se] {
                if v.is_finite() {
                    sum += v as f64;
                    cnt += 1;
                }
            }
            if cnt == 0 {
                0.0
            } else {
                let raw = (z_c as f64) - sum / (cnt as f64);
                if normalize {
                    let mean_size = 0.5 * (f64::from(inv_dx).recip() + f64::from(inv_dy).recip());
                    (raw / mean_size.max(1e-9)) as f32
                } else {
                    raw as f32
                }
            }
        }
        DemAlgorithm::Contours {
            increment,
            thickness,
            minz,
            maxz,
        } => {
            // A missing neighbour reads as the pixel itself, so no line is drawn toward it.
            let fill = |v: f32| if v.is_nan() { z_c } else { v };
            let (n, s, e, w) = (fill(n), fill(s), fill(e), fill(w));
            let inc = increment.max(1e-4);
            let in_range = z_c >= minz && z_c <= maxz;
            let level = (z_c / inc).floor();
            let is_line = if in_range {
                if thickness >= 2 {
                    (n / inc).floor() != level
                        || (s / inc).floor() != level
                        || (e / inc).floor() != level
                        || (w / inc).floor() != level
                } else {
                    (n / inc).floor() != level || (e / inc).floor() != level
                }
            } else {
                false
            };
            if is_line {
                0.0
            } else {
                (((z_c - minz) / safe_rescale_denom(minz, maxz)) * 255.0).clamp(1.0, 255.0)
            }
        }
        DemAlgorithm::Terrarium { .. }
        | DemAlgorithm::TerrainRgb { .. }
        | DemAlgorithm::TerrainRgbCustom { .. }
        | DemAlgorithm::Svf { .. }
        | DemAlgorithm::Openness { .. }
        | DemAlgorithm::Shadows { .. } => z_c,
    }
}

/// SIMD hillshade row evaluator for clean (`no_nodata`) DEM tiles: TiTiler's shading from
/// numpy's centred gradient per pixel, 4 pixels/iter on ARM64 NEON or 8 pixels/iter on x86-64
/// AVX2, from contiguous loads of `row0`, `row1`, `row2` (`N + 2` floats each, the rows above,
/// at and below), writing rescaled `u8` indices. Clean tiles hold no NaN (block statistics
/// count NaN as nodata), so no neighbour is missing.
#[derive(Debug, Clone, Copy)]
pub(super) struct HillshadeRowParams {
    pub(super) azimuth_deg: f32,
    pub(super) altitude_deg: f32,
    pub(super) z_factor: f32,
    pub(super) ramp: cogzilla_raster::RescaleSpec,
}

#[inline(always)]
pub(super) fn eval_hillshade_row_clean<const N: usize>(
    rows: [&[f32]; 3],
    params: HillshadeRowParams,
    out_idx: &mut [u8],
) {
    let [row0, row1, row2] = rows;
    assert!(
        row0.len() >= N + 2 && row1.len() >= N + 2 && row2.len() >= N + 2 && out_idx.len() >= N,
        "short hillshade row or output"
    );
    let HillshadeRowParams {
        azimuth_deg,
        altitude_deg,
        z_factor,
        ramp,
    } = params;
    let start_px = {
        #[cfg(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        {
            #[cfg(target_arch = "x86_64")]
            let use_simd =
                std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
            #[cfg(not(target_arch = "x86_64"))]
            let use_simd = true;
            if use_simd {
                let (sun_e, sun_n, sun_u) = hillshade_sun_vector(azimuth_deg, altitude_deg);
                // The centred difference halves the step across two pixels.
                let (neg_z_scale, pos_z_scale) = (-0.5 * z_factor, 0.5 * z_factor);
                // SAFETY: SIMD availability verified above; `row0..row2` have `>= N + 2` elements
                // and `out_idx.len() >= N`.
                unsafe {
                    eval_hillshade_row_clean_simd::<N>(
                        row0.as_ptr(),
                        row1.as_ptr(),
                        row2.as_ptr(),
                        neg_z_scale,
                        pos_z_scale,
                        sun_e,
                        sun_n,
                        sun_u,
                        ramp,
                        out_idx,
                    )
                }
            } else {
                0
            }
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            0
        }
    };

    for px in start_px..N {
        let c = px + 1;
        let val = eval_dem_stencil(
            DemStencil3x3::cross(row0[c], row1[c - 1], row1[c], row1[c + 1], row2[c]),
            1.0,
            1.0,
            DemAlgorithm::Hillshade {
                azimuth_deg,
                altitude_deg,
                z_factor,
            },
        );
        out_idx[px] = ramp.apply_u8(val);
    }
}

// SAFETY: Caller checks target SIMD (+AVX2/FMA on x86_64) and guarantees 3x3 stencil rows
// (`r0`, `r1`, `r2`) have `>= N + 2` elements and `out_idx.len() >= N`.
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    target_arch = "x86_64",
    target_feature(enable = "avx2", enable = "fma")
)]
unsafe fn eval_hillshade_row_clean_simd<const N: usize>(
    r0: *const f32,
    r1: *const f32,
    r2: *const f32,
    neg_z_scale: f32,
    pos_z_scale: f32,
    sun_e: f32,
    sun_n: f32,
    sun_u: f32,
    ramp: cogzilla_raster::RescaleSpec,
    out_idx: &mut [u8],
) -> usize {
    use crate::simd_f32::ops;
    // SAFETY: The caller enables SIMD and supplies three N+2 rows and N output bytes. Only full vectors run.
    unsafe {
        let v_one = ops::splat(1.0);
        let v_zero = ops::splat(0.0);
        let v_255 = ops::splat(255.0);
        let v_half_255 = ops::splat(127.5);
        let v_neg_zs = ops::splat(neg_z_scale);
        let v_pos_zs = ops::splat(pos_z_scale);
        let v_se = ops::splat(sun_e);
        let v_sn = ops::splat(sun_n);
        let v_su = ops::splat(sun_u);

        let out_ptr = out_idx.as_mut_ptr();
        let mut px = 0usize;
        while px + ops::LANES <= N {
            let n = ops::load(r0.add(px + 1));
            let w = ops::load(r1.add(px));
            let e = ops::load(r1.add(px + 2));
            let s = ops::load(r2.add(px + 1));

            let nx = ops::mul(ops::sub(e, w), v_neg_zs);
            let ny = ops::mul(ops::sub(s, n), v_pos_zs);

            let len_sq = ops::fma(ny, ny, ops::fma(nx, nx, v_one));
            let num = ops::fma(ny, v_sn, ops::fma(nx, v_se, v_su));
            let dot = ops::div(num, ops::sqrt(len_sq));
            // MAXPS can discard NaNs, and a reversed ramp maps zero to 255.
            // Only NaNs fail this ordered comparison with themselves.
            let ordered = ops::ge(dot, dot);
            let hs_raw = ops::min(
                ops::max(ops::fma(dot, v_half_255, v_half_255), v_zero),
                v_255,
            );
            let hs = ops::hillshade_round(hs_raw);
            let scaled = ops::select(ordered, crate::simd_f32::rescale(hs, ramp), v_zero);
            ops::store_u8_narrow(out_ptr.add(px), scaled);
            px += ops::LANES;
        }
        px
    }
}

/// Sample `plan` over `[0..N x 0..N]` plus a `halo`-pixel extrapolated collar on every side into
/// `elev` (`(N + 2*halo)^2`), returning whether the interior and the whole
/// plane are known to be finite.
pub(super) fn sample_halo_plane_into<const N: usize>(
    plan: &CoordPlan<N>,
    src: &BandSource<'_>,
    resample: ResampleMode,
    halo: usize,
    elev: &mut [f32],
) -> (bool, bool) {
    let clean = super::clean_sampler(plan, resample)(src);
    let (scale_x, scale_y) = coord_plan_scale(plan);
    let widen = resample != ResampleMode::Nearest && plan_widened_scale(plan, resample).is_some();
    let wide = widen.then(|| WidenedSampler::new(resample, scale_x, scale_y));

    #[cfg(target_arch = "wasm32")]
    let sampler = DemRowSampler {
        src,
        mode: resample,
        clean,
        scale: (scale_x, scale_y),
        wide: wide.as_ref(),
    };
    #[cfg(not(target_arch = "wasm32"))]
    let sample_px = |u: f32, v: f32| -> f32 {
        if src.is_complex() {
            return super::complex::sample_complex_general_scaled(
                src,
                u,
                v,
                scale_x,
                scale_y,
                resample,
                cogzilla_raster::ComplexMode::Intensity,
            );
        }
        match (resample, clean) {
            (
                ResampleMode::Bilinear
                | ResampleMode::Cubic
                | ResampleMode::CubicSpline
                | ResampleMode::Lanczos,
                _,
            ) if widen => wide.as_ref().map_or(f32::NAN, |w| w.sample(src, u, v)),
            (ResampleMode::Bilinear, true) => sample_bilinear::<true>(src, u, v),
            (ResampleMode::Bilinear, false) => sample_bilinear::<false>(src, u, v),
            (ResampleMode::Nearest, true) => sample_nearest::<true>(src, u, v),
            (ResampleMode::Nearest, false) => sample_nearest::<false>(src, u, v),
            (ResampleMode::Cubic, _) => sample_cubic(src, u, v),
            (other, _) => sample_general_unwidened(src, u, v, scale_x, scale_y, other),
        }
    };
    let sample_border = |u: f32, v: f32| -> f32 {
        if src.is_complex() {
            return super::complex::sample_complex_general_scaled(
                src,
                u,
                v,
                scale_x,
                scale_y,
                resample,
                cogzilla_raster::ComplexMode::Intensity,
            );
        }
        match resample {
            ResampleMode::Bilinear
            | ResampleMode::Cubic
            | ResampleMode::CubicSpline
            | ResampleMode::Lanczos
                if widen =>
            {
                sample_kernel_widened(src, u, v, scale_x, scale_y, resample)
            }
            ResampleMode::Bilinear => sample_bilinear::<false>(src, u, v),
            ResampleMode::Nearest => sample_nearest::<false>(src, u, v),
            ResampleMode::Cubic => sample_cubic(src, u, v),
            other => sample_general_unwidened(src, u, v, scale_x, scale_y, other),
        }
    };

    let pad = N + 2 * halo;
    let mut u_first = [0.0f32; N];
    let mut v_first = [0.0f32; N];
    let mut u_second = [0.0f32; N];
    let mut v_second = [0.0f32; N];
    let mut u_prev = [0.0f32; N];
    let mut v_prev = [0.0f32; N];
    let mut u_row = [0.0f32; N];
    let mut v_row = [0.0f32; N];

    let flat_dem = if resample == ResampleMode::Bilinear && clean && !widen {
        src.single_block_flat()
    } else {
        None
    };

    for py in 0..N {
        fill_uv_row(plan, py, &mut u_row, &mut v_row);
        if py == 0 {
            u_first = u_row;
            v_first = v_row;
        } else if py == 1 {
            u_second = u_row;
            v_second = v_row;
        }
        let row_off = (py + halo) * pad;
        if let (CoordPlan::Separable1D { u, v, .. }, Some((slice, bc, br, stride))) =
            (plan, flat_dem)
        {
            let (y0_raw, fy) = fast_floor_i32(v[py] - br as f32);
            let max_y = ((slice.len() / stride) as i32 - 2).max(0);
            let y0 = y0_raw.clamp(0, max_y) as usize;
            let r0_off = y0 * stride;
            let r1_off = r0_off + stride;
            bilinear_row_flat_dispatch::<N>(
                u,
                bc,
                &slice[r0_off..r0_off + stride],
                &slice[r1_off..r1_off + stride],
                fy,
                &mut elev[row_off + halo..row_off + halo + N],
            );
        } else {
            #[cfg(target_arch = "wasm32")]
            sampler.sample_row(
                src.is_complex(),
                &u_row,
                &v_row,
                &mut elev[row_off + halo..row_off + halo + N],
            );
            #[cfg(not(target_arch = "wasm32"))]
            for px in 0..N {
                elev[row_off + halo + px] = sample_px(u_row[px], v_row[px]);
            }
        }
        // Left/right `halo`-px extrapolated border using the exact same sub-pixel interpolation.
        let (du_l, dv_l) = if N >= 2 {
            (u_row[1] - u_row[0], v_row[1] - v_row[0])
        } else {
            (0.0, 0.0)
        };
        let (du_r, dv_r) = if N >= 2 {
            (u_row[N - 1] - u_row[N - 2], v_row[N - 1] - v_row[N - 2])
        } else {
            (0.0, 0.0)
        };
        for k in 1..=halo {
            let kf = k as f32;
            elev[row_off + halo - k] = sample_border(u_row[0] - kf * du_l, v_row[0] - kf * dv_l);
            elev[row_off + halo + N - 1 + k] =
                sample_border(u_row[N - 1] + kf * du_r, v_row[N - 1] + kf * dv_r);
        }
        if py + 1 < N {
            u_prev = u_row;
            v_prev = v_row;
        }
    }

    if N < 2 {
        u_second = u_first;
        v_second = v_first;
        u_prev = u_row;
        v_prev = v_row;
    }

    let pad_uv = |u_a: &[f32; N], v_a: &[f32; N], col: usize| -> (f32, f32) {
        if col < halo {
            let kf = (halo - col) as f32;
            let (du, dv) = if N >= 2 {
                (u_a[1] - u_a[0], v_a[1] - v_a[0])
            } else {
                (0.0, 0.0)
            };
            (u_a[0] - kf * du, v_a[0] - kf * dv)
        } else if col < halo + N {
            (u_a[col - halo], v_a[col - halo])
        } else {
            let kf = (col - (halo + N - 1)) as f32;
            let (du, dv) = if N >= 2 {
                (u_a[N - 1] - u_a[N - 2], v_a[N - 1] - v_a[N - 2])
            } else {
                (0.0, 0.0)
            };
            (u_a[N - 1] + kf * du, v_a[N - 1] + kf * dv)
        }
    };
    for col in 0..pad {
        let (ut0, vt0) = pad_uv(&u_first, &v_first, col);
        let (ut1, vt1) = pad_uv(&u_second, &v_second, col);
        let (ub0, vb0) = pad_uv(&u_prev, &v_prev, col);
        let (ub1, vb1) = pad_uv(&u_row, &v_row, col);
        for k in 1..=halo {
            let kf = k as f32;
            elev[(halo - k) * pad + col] =
                sample_border(ut0 - kf * (ut1 - ut0), vt0 - kf * (vt1 - vt0));
            elev[(halo + N - 1 + k) * pad + col] =
                sample_border(ub1 + kf * (ub1 - ub0), vb1 + kf * (vb1 - vb0));
        }
    }

    let interior_finite = clean && src.all_finite();
    let mut halo_clean = interior_finite;
    if halo_clean && halo > 0 {
        'check: for ry in 0..pad {
            let row_off = ry * pad;
            let is_top_or_bot = ry < halo || ry >= halo + N;
            if is_top_or_bot {
                for rx in 0..pad {
                    if !elev[row_off + rx].is_finite() {
                        halo_clean = false;
                        break 'check;
                    }
                }
            } else {
                for rx in 0..halo {
                    if !elev[row_off + rx].is_finite() || !elev[row_off + halo + N + rx].is_finite()
                    {
                        halo_clean = false;
                        break 'check;
                    }
                }
            }
        }
    }
    (interior_finite, halo_clean)
}

/// Multi-scale Topographic Position Index `z_c - mean(window \ {z_c})` over an
/// `(h + 2*halo) x (w + 2*halo)` padded elevation plane (`halo >= 1`) in `O(w * h)` total work
/// using a subtraction-free Gil-Werman two-way block scan in `f64` (`O(halo * w)` scratch).
/// Non-finite neighbours (`NaN`, `±Inf`) are ignored; valid pixels with zero valid neighbours return `0.0`.
pub fn eval_tpi_windowed(elev: &[f32], w: usize, h: usize, halo: usize) -> Vec<f32> {
    let Some(nout) = w.checked_mul(h) else {
        return Vec::new();
    };
    if nout == 0 {
        return Vec::new();
    }
    let mut out = vec![f32::NAN; nout];
    let Some((rw, rh, needed)) = super::checked_halo_dims(w, h, halo) else {
        return out;
    };
    if elev.len() < needed {
        return out;
    }
    if halo == 0 {
        for (dst, &z) in out.iter_mut().zip(&elev[..nout]) {
            *dst = if z.is_finite() { 0.0 } else { f32::NAN };
        }
        return out;
    }
    let Some(k) = halo.checked_mul(2).and_then(|v| v.checked_add(1)) else {
        return out;
    };

    let mut h_ls = vec![0.0_f64; rw];
    let mut h_lc = vec![0_u32; rw];
    let mut h_rs = vec![0.0_f64; rw];
    let mut h_rc = vec![0_u32; rw];
    let mut cur_s = vec![0.0_f64; w];
    let mut cur_c = vec![0_u32; w];
    let mut v_right_s = vec![0.0_f64; k * w];
    let mut v_right_c = vec![0_u32; k * w];
    let mut v_left_s = vec![0.0_f64; w];
    let mut v_left_c = vec![0_u32; w];

    let horiz_row = |ry: usize,
                     out_s: &mut [f64],
                     out_c: &mut [u32],
                     h_ls: &mut [f64],
                     h_lc: &mut [u32],
                     h_rs: &mut [f64],
                     h_rc: &mut [u32]| {
        let row = &elev[ry * rw..(ry + 1) * rw];
        let mut bs = 0usize;
        while bs < rw {
            let be = (bs + k).min(rw);
            let mut acc_s = 0.0_f64;
            let mut acc_c = 0_u32;
            for i in bs..be {
                let v = row[i];
                if v.is_finite() {
                    acc_s += v as f64;
                    acc_c += 1;
                }
                h_ls[i] = acc_s;
                h_lc[i] = acc_c;
            }
            let mut acc_rs = 0.0_f64;
            let mut acc_rc = 0_u32;
            for i in (bs..be).rev() {
                let v = row[i];
                if v.is_finite() {
                    acc_rs += v as f64;
                    acc_rc += 1;
                }
                h_rs[i] = acc_rs;
                h_rc[i] = acc_rc;
            }
            bs = be;
        }
        for px in 0..w {
            if px.is_multiple_of(k) {
                out_s[px] = h_rs[px];
                out_c[px] = h_rc[px];
            } else {
                let hi = px + k - 1;
                out_s[px] = h_rs[px] + h_ls[hi];
                out_c[px] = h_rc[px] + h_lc[hi];
            }
        }
    };

    let mut blk_start = 0usize;
    while blk_start < h {
        let blk_end = (blk_start + k).min(rh);
        let blk_len = blk_end - blk_start;
        for off in 0..blk_len {
            let s_off = off * w;
            horiz_row(
                blk_start + off,
                &mut v_right_s[s_off..s_off + w],
                &mut v_right_c[s_off..s_off + w],
                &mut h_ls,
                &mut h_lc,
                &mut h_rs,
                &mut h_rc,
            );
        }
        for off in (0..blk_len.saturating_sub(1)).rev() {
            let dst_off = off * w;
            let src_off = (off + 1) * w;
            for px in 0..w {
                v_right_s[dst_off + px] += v_right_s[src_off + px];
                v_right_c[dst_off + px] += v_right_c[src_off + px];
            }
        }
        v_left_s.fill(0.0);
        v_left_c.fill(0);

        let py_end = (blk_start + k).min(h);
        for py in blk_start..py_end {
            let off = py - blk_start;
            if off > 0 {
                let enter_ry = blk_start + k + (off - 1);
                horiz_row(
                    enter_ry, &mut cur_s, &mut cur_c, &mut h_ls, &mut h_lc, &mut h_rs, &mut h_rc,
                );
                for px in 0..w {
                    v_left_s[px] += cur_s[px];
                    v_left_c[px] += cur_c[px];
                }
            }
            let r_off = off * w;
            let center_row = (py + halo) * rw + halo;
            let out_row = py * w;
            for px in 0..w {
                let z_c = elev[center_row + px];
                if !z_c.is_finite() {
                    out[out_row + px] = f32::NAN;
                } else {
                    let tot_s = v_right_s[r_off + px] + v_left_s[px];
                    let tot_c = v_right_c[r_off + px] + v_left_c[px];
                    let nb_c = tot_c.saturating_sub(1);
                    out[out_row + px] = if nb_c == 0 {
                        0.0
                    } else {
                        ((z_c as f64) - (tot_s - (z_c as f64)) / (nb_c as f64)) as f32
                    };
                }
            }
        }
        blk_start += k;
    }
    out
}

/// Grid geometry for evaluating a padded `(w + 2*halo) x (h + 2*halo)` DEM elevation plane.
#[derive(Debug, Clone, Copy)]
pub struct DemPlaneGrid {
    pub w: usize,
    pub h: usize,
    pub halo: usize,
    pub dx_m: f32,
    pub dy_m: f32,
}

/// Evaluate any scalar [`DemAlgorithm`] (horizon, windowed TPI + optional normalization, or 3x3
/// stencil) over a padded `(w + 2*halo) x (h + 2*halo)` elevation plane.
///
/// Uses unchecked ring indexing when `grid.halo >= 1` and treats out-of-bounds neighbors as `NaN`
/// when `grid.halo == 0` (automatically re-padding with `NaN` as needed for windowed TPI
/// `radius > 1` while preserving up to `min(halo, radius)` existing border rings).
pub fn eval_dem_scalar_plane(padded: &[f32], grid: DemPlaneGrid, alg: DemAlgorithm) -> Vec<f32> {
    let DemPlaneGrid {
        w,
        h,
        halo,
        dx_m,
        dy_m,
    } = grid;
    let mean_dxy = 0.5 * (f64::from(dx_m) + f64::from(dy_m));
    let resolved = alg.resolve_for_pixel_size(mean_dxy);
    if resolved.is_horizon() {
        return super::horizon::eval_horizon_plane(padded, w, h, halo, dx_m, dy_m, resolved);
    }
    if let DemAlgorithm::Tpi {
        radius, normalize, ..
    } = resolved
        && radius > 1
    {
        let r = usize::from(radius);
        let mut out = if halo == r {
            eval_tpi_windowed(padded, w, h, r)
        } else {
            let rw = w + 2 * halo;
            let (pad_w, pad_h) = (w + 2 * r, h + 2 * r);
            let mut re_padded = vec![f32::NAN; pad_w * pad_h];
            let k = halo.min(r);
            let copy_w = w + 2 * k;
            let copy_h = h + 2 * k;
            let src_off = halo - k;
            let dst_off = r - k;
            for row in 0..copy_h {
                let s = (row + src_off) * rw + src_off;
                let d = (row + dst_off) * pad_w + dst_off;
                re_padded[d..d + copy_w].copy_from_slice(&padded[s..s + copy_w]);
            }
            eval_tpi_windowed(&re_padded, w, h, r)
        };
        if normalize {
            let inv_r = (1.0 / (f64::from(radius) * mean_dxy.max(1e-9))) as f32;
            for v in &mut out {
                *v *= inv_r;
            }
        }
        return out;
    }
    let (inv_dx, inv_dy) = (1.0 / dx_m, 1.0 / dy_m);
    let rw = w + 2 * halo;
    let rh = h + 2 * halo;
    let mut out = vec![f32::NAN; w * h];
    if halo >= 1 {
        for row in 0..h {
            let r0 = (row + halo - 1) * rw;
            let r1 = (row + halo) * rw;
            let r2 = (row + halo + 1) * rw;
            for col in 0..w {
                let stencil = DemStencil3x3::from_ring(padded, r0, r1, r2, col + halo);
                out[row * w + col] = eval_dem_stencil(stencil, inv_dx, inv_dy, resolved);
            }
        }
    } else {
        let at = |r: usize, c: usize, ok: bool| -> f32 {
            if ok { padded[r * rw + c] } else { f32::NAN }
        };
        for row in 0..h {
            let rm = row.saturating_sub(1);
            let rp = (row + 1).min(rh.saturating_sub(1));
            for col in 0..w {
                let cm = col.saturating_sub(1);
                let cp = (col + 1).min(rw.saturating_sub(1));
                let stencil = DemStencil3x3::new(
                    at(rm, cm, row > 0 && col > 0),
                    at(rm, col, row > 0),
                    at(rm, cp, row > 0 && col + 1 < rw),
                    at(row, cm, col > 0),
                    padded[row * rw + col],
                    at(row, cp, col + 1 < rw),
                    at(rp, cm, row + 1 < rh && col > 0),
                    at(rp, col, row + 1 < rh),
                    at(rp, cp, row + 1 < rh && col + 1 < rw),
                );
                out[row * w + col] = eval_dem_stencil(stencil, inv_dx, inv_dy, resolved);
            }
        }
    }
    out
}

/// Evaluate [`DemAlgorithm::ShadedRelief`] (both horizon-lit and 5-neighbor cross stencil) into
/// a packed `grid.w * grid.h * 4` RGBA byte slice, returning `true` when every written pixel is
/// fully opaque (`alpha == 255`).
fn eval_shaded_relief_into(
    padded: &[f32],
    grid: DemPlaneGrid,
    style: ShadedReliefStyle<'_>,
    halo_clean: bool,
    rgba: &mut [u8],
) -> bool {
    let DemPlaneGrid {
        w,
        h,
        halo,
        dx_m,
        dy_m,
    } = grid;
    let rw = w + 2 * halo;
    let rh = h + 2 * halo;
    let mut all_opaque = true;

    if style.alg.uses_horizon_lighting() {
        let all_fin = halo_clean || padded.iter().all(|v| v.is_finite());
        let h_rgba = super::horizon::eval_shaded_relief_horizon_plane(
            padded,
            super::horizon::HorizonPlaneGrid {
                w,
                h,
                halo,
                dx_m,
                dy_m,
            },
            style,
            all_fin,
        );
        for (dst, px_rgba) in rgba.chunks_exact_mut(4).zip(&h_rgba) {
            if px_rgba[3] < 255 {
                all_opaque = false;
            }
            dst.copy_from_slice(px_rgba);
        }
        return all_opaque;
    }

    if halo >= 1
        && style.custom.is_none()
        && let DemAlgorithm::ShadedRelief {
            azimuth_deg,
            altitude_deg,
            z_factor,
            blend_intensity,
            multidirectional,
            ..
        } = style.alg
    {
        let blend = blend_intensity.clamp(0.0, 1.0);
        if blend <= 0.0 {
            let lut_rgb = style.lut_rgb;
            let ramp = style.ramp;
            for py in 0..h {
                let r1 = (py + halo) * rw;
                let row_off = py * w * 4;
                for px in 0..w {
                    let z_c = padded[r1 + px + halo];
                    let dst = &mut rgba[row_off + px * 4..row_off + px * 4 + 4];
                    if halo_clean || z_c.is_finite() {
                        let [r, g, b] = lut_rgb[ramp.apply_u8(z_c) as usize];
                        dst.copy_from_slice(&[r, g, b, 255]);
                    } else {
                        all_opaque = false;
                        dst.copy_from_slice(&[0, 0, 0, 0]);
                    }
                }
            }
            return all_opaque;
        }
        let fast = ShadedReliefFastPlan::build(
            style.lut_rgb,
            azimuth_deg,
            altitude_deg,
            z_factor,
            blend,
            multidirectional,
        );
        let ramp = style.ramp;
        for py in 0..h {
            let r0 = (py + halo - 1) * rw;
            let r1 = (py + halo) * rw;
            let r2 = (py + halo + 1) * rw;
            let row_off = py * w * 4;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                // SAFETY: `simd128` enabled; `padded` rows have length `rw = w + 2*halo`,
                // `halo >= 1`, and `rgba[row_off..row_off + w * 4]` has length `w * 4`.
                let row_has_transparent = unsafe {
                    fast.eval_row_wasm(
                        &padded[r0..r0 + rw],
                        &padded[r1..r1 + rw],
                        &padded[r2..r2 + rw],
                        halo,
                        0,
                        w,
                        ramp,
                        &mut rgba[row_off..row_off + w * 4],
                    )
                };
                if row_has_transparent {
                    all_opaque = false;
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            for px in 0..w {
                let c = px + halo;
                let z_c = padded[r1 + c];
                let dst = &mut rgba[row_off + px * 4..row_off + px * 4 + 4];
                if halo_clean {
                    let idx = ramp.apply_u8(z_c) as usize;
                    let gx = 0.5 * (padded[r1 + c + 1] - padded[r1 + c - 1]);
                    let gy = 0.5 * (padded[r2 + c] - padded[r0 + c]);
                    dst.copy_from_slice(&fast.eval_pixel(idx, gx, gy));
                } else if z_c.is_finite() {
                    let idx = ramp.apply_u8(z_c) as usize;
                    let gx = dem_gradient(padded[r1 + c - 1], z_c, padded[r1 + c + 1]);
                    let gy = dem_gradient(padded[r0 + c], z_c, padded[r2 + c]);
                    dst.copy_from_slice(&fast.eval_pixel(idx, gx, gy));
                } else {
                    all_opaque = false;
                    dst.copy_from_slice(&[0, 0, 0, 0]);
                }
            }
        }
        return all_opaque;
    }

    for row in 0..h {
        let row_off = row * w * 4;
        for col in 0..w {
            let stencil = if halo >= 1 {
                let r0 = (row + halo - 1) * rw;
                let r1 = (row + halo) * rw;
                let r2 = (row + halo + 1) * rw;
                let c = col + halo;
                [
                    padded[r0 + c],
                    padded[r1 + c - 1],
                    padded[r1 + c],
                    padded[r1 + c + 1],
                    padded[r2 + c],
                ]
            } else {
                let rm = row.saturating_sub(1);
                let rp = (row + 1).min(rh.saturating_sub(1));
                let cm = col.saturating_sub(1);
                let cp = (col + 1).min(rw.saturating_sub(1));
                let n = if row > 0 {
                    padded[rm * rw + col]
                } else {
                    f32::NAN
                };
                let s = if row + 1 < rh {
                    padded[rp * rw + col]
                } else {
                    f32::NAN
                };
                let west = if col > 0 {
                    padded[row * rw + cm]
                } else {
                    f32::NAN
                };
                let east = if col + 1 < rw {
                    padded[row * rw + cp]
                } else {
                    f32::NAN
                };
                [n, west, padded[row * rw + col], east, s]
            };
            let px_rgba = eval_shaded_relief_pixel(stencil, style);
            if px_rgba[3] < 255 {
                all_opaque = false;
            }
            rgba[row_off + col * 4..row_off + col * 4 + 4].copy_from_slice(&px_rgba);
        }
    }
    all_opaque
}

/// Evaluate [`DemAlgorithm::ShadedRelief`] (both horizon-lit and 5-neighbor cross stencil) over a
/// padded `(w + 2*halo) x (h + 2*halo)` elevation plane into `w * h` RGBA pixels.
pub fn eval_shaded_relief_plane(
    padded: &[f32],
    grid: DemPlaneGrid,
    style: ShadedReliefStyle<'_>,
) -> Vec<[u8; 4]> {
    let mut out = vec![[0u8; 4]; grid.w * grid.h];
    eval_shaded_relief_into(padded, grid, style, false, out.as_flattened_mut());
    out
}

/// Evaluate [`DemAlgorithm::ShadedRelief`] into a packed `w * h * 4` RGBA byte buffer.
pub fn eval_shaded_relief_plane_rgba(
    padded: &[f32],
    grid: DemPlaneGrid,
    style: ShadedReliefStyle<'_>,
) -> Vec<u8> {
    let mut out = vec![0u8; grid.w * grid.h * 4];
    eval_shaded_relief_into(padded, grid, style, false, &mut out);
    out
}

/// Encode one elevation sample as `[r, g, b, a]` for Terrain-RGB / Terrarium / Contours,
/// returning `missing` when `alpha == 0` or `elevation` is non-finite.
#[inline(always)]
pub fn terrain_sample_rgba(
    alg: DemAlgorithm,
    elevation: impl Into<f64>,
    alpha: u8,
    missing: [u8; 4],
) -> [u8; 4] {
    let elevation = elevation.into();
    if alpha != 0 && elevation.is_finite() {
        let [r, g, b] = encode_terrain_pixel(alg, elevation);
        [r, g, b, alpha]
    } else {
        missing
    }
}

/// Encode one elevation sample as three `f32` channel values for Terrain-RGB / Terrarium /
/// Contours, returning `missing` when `alpha == 0` or `elevation` is non-finite.
#[inline(always)]
pub fn terrain_sample_f32(
    alg: DemAlgorithm,
    elevation: impl Into<f64>,
    alpha: u8,
    missing: [f32; 3],
) -> [f32; 3] {
    let elevation = elevation.into();
    if alpha != 0 && elevation.is_finite() {
        encode_terrain_pixel(alg, elevation).map(f32::from)
    } else {
        missing
    }
}

/// Encode a scalar elevation plane into an existing packed `plane.len() * 4` RGBA byte buffer.
///
/// When `alpha` is `Some`, each pixel preserves its input alpha and `alpha == 0` is treated as
/// missing; when `None`, valid pixels are written with alpha `255`. Missing pixels are written
/// verbatim as `missing`.
pub fn write_terrain_plane_rgba(
    dst: &mut [u8],
    plane: &[impl Copy + Into<f64>],
    alpha: Option<&[u8]>,
    alg: DemAlgorithm,
    missing: [u8; 4],
) {
    assert_eq!(
        dst.len(),
        plane.len() * 4,
        "write_terrain_plane_rgba: dst len {} != plane.len() * 4 ({})",
        dst.len(),
        plane.len() * 4,
    );
    if let Some(a) = alpha {
        assert_eq!(
            a.len(),
            plane.len(),
            "write_terrain_plane_rgba: alpha len {} != plane len {}",
            a.len(),
            plane.len(),
        );
        for ((out, &val), &al) in dst.chunks_exact_mut(4).zip(plane).zip(a) {
            out.copy_from_slice(&terrain_sample_rgba(alg, val, al, missing));
        }
    } else {
        for (out, &val) in dst.chunks_exact_mut(4).zip(plane) {
            out.copy_from_slice(&terrain_sample_rgba(alg, val, 255, missing));
        }
    }
}

/// Encode a scalar elevation plane into a packed `plane.len() * 4` Terrain-RGB / Terrarium RGBA
/// byte buffer, applying [`terrain_missing_rgba`] for non-finite samples when configured.
pub fn encode_terrain_plane_rgba(plane: &[impl Copy + Into<f64>], alg: DemAlgorithm) -> Vec<u8> {
    let mut rgba = vec![0u8; plane.len() * 4];
    write_terrain_plane_rgba(&mut rgba, plane, None, alg, terrain_missing_rgba(alg));
    rgba
}

#[inline(always)]
fn encode_dem_plane<const N: usize, F>(
    style: &SingleBandStyle,
    clean: bool,
    alg: DemAlgorithm,
    img_buf: &mut Vec<u8>,
    row_buf: &mut Vec<u8>,
    eval_px: F,
) -> Bytes
where
    F: Fn(usize, usize) -> f32,
{
    let is_opaque_dem = clean && !matches!(alg, DemAlgorithm::Aspect);
    let is_gray = matches!(style.colormap, crate::colormap::ColormapName::Grayscale);

    if !matches!(style.format, OutputFormat::Png) || (is_gray && !is_opaque_dem) {
        return encode_single_band_rows_with_scratch::<N, false>(
            style,
            img_buf,
            row_buf,
            |py, row_f32| {
                for px in 0..N {
                    row_f32[px] = eval_px(px, py);
                }
            },
        );
    }

    let ramp = cogzilla_raster::RescaleSpec::new(style.rescale_min, style.rescale_max);
    let lut = style.colormap.lut();
    let stride = 1 + N;
    let total = N * stride;
    prepare_png_scratch(img_buf, total);
    if row_buf.len() < N {
        row_buf.resize(N, 0);
    }

    let pal = build_plte_nodata(lut);
    let mut has_nodata = false;
    for py in 0..N {
        let row_idx = &mut row_buf[..N];
        for px in 0..N {
            let val = eval_px(px, py);
            if !val.is_finite() {
                has_nodata = true;
                row_idx[px] = 0;
            } else if is_opaque_dem {
                row_idx[px] = ramp.apply_u8(val);
            } else {
                row_idx[px] = pal.index(ramp.apply_u8(val));
            }
        }
        filter_sub_u8_row(row_idx, &mut img_buf[py * stride..(py + 1) * stride]);
    }
    if !has_nodata && is_opaque_dem {
        encode_opaque_filtered_png_from_scratch(N as u32, N as u32, style.colormap, img_buf, total)
    } else if is_opaque_dem && has_nodata {
        encode_single_band_rows_with_scratch::<N, false>(style, img_buf, row_buf, |py, row_f32| {
            for px in 0..N {
                row_f32[px] = eval_px(px, py);
            }
        })
    } else {
        let trns = has_nodata.then_some(&[0u8][..]);
        encode_indexed_png_from_scratch(N as u32, N as u32, pal.plte(), trns, img_buf, total)
    }
}

/// Render an on-the-fly DEM derivative tile (`Hillshade`, `Slope`, `Aspect`, `Curvature`,
/// `Tri`, `Roughness`, or multi-scale `Tpi`) over an `(N + 2*halo)` padded elevation buffer
/// for seamless tile boundaries. `pixel_size` is the tile's pixel size in its CRS units.
pub fn render_dem_algorithm<const N: usize>(
    plan: &CoordPlan<N>,
    src: &BandSource<'_>,
    alg: DemAlgorithm,
    pixel_size: f32,
    style: &SingleBandStyle,
) -> Bytes {
    debug_assert_eq!(src.origin(), plan.origin());
    if src.all_nodata() {
        let bands = if matches!(alg, DemAlgorithm::ShadedRelief { .. }) {
            3
        } else {
            1
        };
        return empty_tile_bytes(N as u32, style.format, bands);
    }
    let alg = alg.resolve_for_pixel_size(pixel_size as f64);
    let halo = alg.halo_pixels().max(1) as usize;
    let pad = N + 2 * halo;
    SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let sc = &mut *guard;
        if sc.dem_elev.len() < pad * pad {
            sc.dem_elev.resize(pad * pad, 0.0);
        }
        let (clean, halo_clean) = {
            let elev = &mut sc.dem_elev[..pad * pad];
            sample_halo_plane_into::<N>(plan, src, style.resample, halo, elev)
        };
        let elev = &sc.dem_elev[..pad * pad];

        if matches!(alg, DemAlgorithm::ShadedRelief { .. }) {
            let ramp = cogzilla_raster::RescaleSpec::new(style.rescale_min, style.rescale_max);
            let lut = style.colormap.lut();
            let sr_style = ShadedReliefStyle {
                ramp,
                lut_rgb: lut.rgb_table(),
                custom: None,
                alg,
            };
            let grid = DemPlaneGrid {
                w: N,
                h: N,
                halo,
                dx_m: pixel_size,
                dy_m: pixel_size,
            };
            return match style.format {
                OutputFormat::RawF32
                | OutputFormat::RawF64
                | OutputFormat::Npy
                | OutputFormat::NpyF64 => {
                    let horizon_rgba = alg.uses_horizon_lighting().then(|| {
                        super::horizon::eval_shaded_relief_horizon_plane(
                            elev,
                            super::horizon::HorizonPlaneGrid {
                                w: N,
                                h: N,
                                halo,
                                dx_m: pixel_size,
                                dy_m: pixel_size,
                            },
                            sr_style,
                            halo_clean,
                        )
                    });
                    super::rgb::encode_sampled_planes(plan, style.format, |px, py, _, _| {
                        let [r, g, b, a] = if let Some(ref rgba) = horizon_rgba {
                            rgba[py * N + px]
                        } else {
                            let c = (py + halo) * pad + px + halo;
                            eval_shaded_relief_pixel(
                                [
                                    elev[c - pad],
                                    elev[c - 1],
                                    elev[c],
                                    elev[c + 1],
                                    elev[c + pad],
                                ],
                                sr_style,
                            )
                        };
                        if a == 0 {
                            [f32::NAN; 3]
                        } else {
                            [r, g, b].map(f32::from)
                        }
                    })
                }
                OutputFormat::Png => {
                    let filtered_rgba_total = N * (N * 4 + 1);
                    prepare_png_scratch(&mut sc.img_buf, filtered_rgba_total);
                    let sr_opaque = eval_shaded_relief_into(
                        elev,
                        grid,
                        sr_style,
                        halo_clean,
                        &mut sc.img_buf[..N * N * 4],
                    );
                    let all_opaque = clean && sr_opaque;
                    if all_opaque {
                        let row_len = N * 3 + 1;
                        let total = N * row_len;
                        if sc.row_buf.len() < N * 3 {
                            sc.row_buf.resize(N * 3, 0);
                        }
                        let row_buf = &mut sc.row_buf[..N * 3];
                        for y in 0..N {
                            let src_off = y * N * 4;
                            for x in 0..N {
                                row_buf[x * 3] = sc.img_buf[src_off + x * 4];
                                row_buf[x * 3 + 1] = sc.img_buf[src_off + x * 4 + 1];
                                row_buf[x * 3 + 2] = sc.img_buf[src_off + x * 4 + 2];
                            }
                            // Safe forward in-place: `(y + 1) * (3*N + 1) <= (y + 1) * 4*N` for `N >= 1`.
                            filter_sub_rgb_row(
                                row_buf,
                                &mut sc.img_buf[y * row_len..(y + 1) * row_len],
                            );
                        }
                        encode_filtered_png_from_scratch(
                            N as u32,
                            N as u32,
                            2,
                            &mut sc.img_buf,
                            total,
                        )
                    } else {
                        let row_len = N * 4 + 1;
                        if sc.row_buf.len() < N * 4 {
                            sc.row_buf.resize(N * 4, 0);
                        }
                        let row_buf = &mut sc.row_buf[..N * 4];
                        for y in (0..N).rev() {
                            row_buf.copy_from_slice(&sc.img_buf[y * N * 4..(y + 1) * N * 4]);
                            // Safe reverse in-place: `y * (4*N + 1) >= y * 4*N`.
                            filter_sub_rgba_row(
                                row_buf,
                                &mut sc.img_buf[y * row_len..(y + 1) * row_len],
                            );
                        }
                        encode_filtered_png_from_scratch(
                            N as u32,
                            N as u32,
                            6,
                            &mut sc.img_buf,
                            filtered_rgba_total,
                        )
                    }
                }
                _ => {
                    let total = N * N * 4;
                    if sc.img_buf.len() < total {
                        sc.img_buf.resize(total, 0);
                    }
                    let rgba = &mut sc.img_buf[..total];
                    let sr_opaque = eval_shaded_relief_into(elev, grid, sr_style, halo_clean, rgba);
                    let all_opaque = clean && sr_opaque;
                    encode_rgba_tile(rgba, N as u32, all_opaque, style.format)
                }
            };
        }

        if halo == 1
            && halo_clean
            && style.format == OutputFormat::Png
            && let DemAlgorithm::Hillshade {
                azimuth_deg,
                altitude_deg,
                z_factor,
            } = alg
        {
            let ramp = cogzilla_raster::RescaleSpec::new(style.rescale_min, style.rescale_max);
            let params = HillshadeRowParams {
                azimuth_deg,
                altitude_deg,
                z_factor,
                ramp,
            };
            return encode_opaque_u8_index_rows::<N>(
                style,
                &mut sc.img_buf,
                &mut sc.row_buf,
                |py, row_idx| {
                    let r0 = py * pad;
                    let r1 = (py + 1) * pad;
                    let r2 = (py + 2) * pad;
                    eval_hillshade_row_clean::<N>(
                        [
                            &elev[r0..r0 + pad],
                            &elev[r1..r1 + pad],
                            &elev[r2..r2 + pad],
                        ],
                        params,
                        row_idx,
                    );
                },
            );
        }

        if alg.is_horizon() {
            let plane = super::horizon::eval_horizon_plane_with_clean(
                &sc.dem_elev[..pad * pad],
                N,
                N,
                halo,
                pixel_size,
                pixel_size,
                alg,
                halo_clean,
            );
            encode_dem_plane::<N, _>(
                style,
                clean,
                alg,
                &mut sc.img_buf,
                &mut sc.row_buf,
                |px, py| plane[py * N + px],
            )
        } else if let DemAlgorithm::Tpi {
            radius, normalize, ..
        } = alg
            && radius > 1
        {
            let mut plane = eval_tpi_windowed(&sc.dem_elev[..pad * pad], N, N, halo);
            if normalize {
                let inv_r = 1.0 / ((radius as f32) * pixel_size.max(1e-9));
                for v in &mut plane {
                    *v *= inv_r;
                }
            }
            encode_dem_plane::<N, _>(
                style,
                clean,
                alg,
                &mut sc.img_buf,
                &mut sc.row_buf,
                |px, py| plane[py * N + px],
            )
        } else {
            let inv_dx = 1.0 / pixel_size.max(1e-9);
            let elev_ro = &sc.dem_elev[..pad * pad];
            encode_dem_plane::<N, _>(
                style,
                clean,
                alg,
                &mut sc.img_buf,
                &mut sc.row_buf,
                |px, py| {
                    let r0 = py * pad;
                    let r1 = (py + 1) * pad;
                    let r2 = (py + 2) * pad;
                    eval_dem_stencil(
                        DemStencil3x3::from_ring(elev_ro, r0, r1, r2, px + 1),
                        inv_dx,
                        inv_dx,
                        alg,
                    )
                },
            )
        }
    })
}

#[cfg(test)]
mod oklab_lut_tests;

#[cfg(test)]
mod dem_plane_tests;

#[cfg(test)]
mod shaded_relief_simd_tests {
    use super::*;

    #[cfg_attr(not(target_arch = "wasm32"), test)]
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    fn shaded_relief_wasm_simd128_matches_scalar() {
        let mut lut_rgb = [[0u8; 3]; 256];
        for (i, rgb) in lut_rgb.iter_mut().enumerate() {
            let v = i as u8;
            *rgb = [v, v.wrapping_mul(3), 255u8.wrapping_sub(v)];
        }
        let ramp = cogzilla_raster::RescaleSpec::new(0.0, 1000.0);
        let halo = 1usize;

        for multidirectional in [false, true] {
            let fast =
                ShadedReliefFastPlan::build(&lut_rgb, 315.0, 45.0, 2.0, 0.7, multidirectional);
            for w in [1usize, 3, 4, 5, 11, 16, 17] {
                let h = 4usize;
                let rw = w + 2 * halo;
                let rh = h + 2 * halo;
                let mut padded = vec![0.0f32; rw * rh];
                for y in 0..rh {
                    for x in 0..rw {
                        let xf = x as f32;
                        let yf = y as f32;
                        padded[y * rw + x] = 300.0
                            + 180.0 * (xf * 0.45).sin()
                            + 140.0 * (yf * 0.6).cos()
                            + xf * 12.0;
                    }
                }
                // Also exercise NaN center and NaN neighbor edge handling.
                if w >= 5 {
                    padded[(halo + 1) * rw + halo + 2] = f32::NAN;
                    padded[(halo + 2) * rw + halo + 4] = f32::NAN;
                }

                let mut scalar_rgba = vec![0u8; w * h * 4];
                let mut scalar_all_opaque = true;
                for py in 0..h {
                    let r0 = (py + halo - 1) * rw;
                    let r1 = (py + halo) * rw;
                    let r2 = (py + halo + 1) * rw;
                    let row_off = py * w * 4;
                    for px in 0..w {
                        let c = px + halo;
                        let z_c = padded[r1 + c];
                        let dst = &mut scalar_rgba[row_off + px * 4..row_off + px * 4 + 4];
                        if z_c.is_finite() {
                            let idx = ramp.apply_u8(z_c) as usize;
                            let gx = dem_gradient(padded[r1 + c - 1], z_c, padded[r1 + c + 1]);
                            let gy = dem_gradient(padded[r0 + c], z_c, padded[r2 + c]);
                            dst.copy_from_slice(&fast.eval_pixel(idx, gx, gy));
                        } else {
                            scalar_all_opaque = false;
                            dst.copy_from_slice(&[0, 0, 0, 0]);
                        }
                    }
                }

                let mut got_rgba = vec![0u8; w * h * 4];
                let got_all_opaque = eval_shaded_relief_into(
                    &padded,
                    DemPlaneGrid {
                        w,
                        h,
                        halo,
                        dx_m: 1.0,
                        dy_m: 1.0,
                    },
                    ShadedReliefStyle {
                        lut_rgb: &lut_rgb,
                        ramp,
                        custom: None,
                        alg: DemAlgorithm::ShadedRelief {
                            azimuth_deg: 315.0,
                            altitude_deg: 45.0,
                            z_factor: 2.0,
                            blend_intensity: 0.7,
                            multidirectional,
                            cast_shadows: false,
                            ambient_svf: 0.0,
                            shadow_radius: 0,
                            penumbra_deg: 0.0,
                        },
                    },
                    false,
                    &mut got_rgba,
                );
                assert_eq!(
                    got_all_opaque, scalar_all_opaque,
                    "opacity flag mismatch multidir={multidirectional} w={w}"
                );
                for (i, (&g, &s)) in got_rgba.iter().zip(scalar_rgba.iter()).enumerate() {
                    let diff = g.abs_diff(s);
                    assert!(
                        diff <= 1,
                        "pixel byte {i} mismatch multidir={multidirectional} w={w}: got={g}, scalar={s}"
                    );
                }
            }
        }
    }
}
