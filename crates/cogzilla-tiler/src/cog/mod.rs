//! Core COG tile request types, band selection, and tile rendering helpers.

mod context;
mod passthrough;
mod render;
#[cfg(test)]
mod tests;

use bytes::Bytes;
use cogzilla_kernel::{
    ColormapName, ComplexMode, DemAlgorithm, ExprProgram, LuptonParams, OutputFormat,
    PansharpenParams, ResampleMode, SpeckleAlgorithm, SpectralExpr,
};
use cogzilla_proj::{CoordPlan, TileCoord};

pub(crate) use crate::context::TilerContext;
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use crate::engine_stats::EngineStats;
#[cfg(not(feature = "server-compat"))]
pub(crate) use crate::engine_stats::EngineStats;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use compat::block_in_place_if_multithread;
#[cfg(not(feature = "server-compat"))]
pub(crate) use compat::block_in_place_if_multithread;

/// Band selection and styling specification for COG tile rendering.
#[derive(Debug, Clone)]
pub enum BandRequest {
    Single {
        band_1based: u16,
        rescale: (f32, f32),
        colormap: ColormapName,
    },
    Rgb {
        bands_1based: [u16; 3],
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    },
    Spectral {
        expr: SpectralExpr,
        bands_1based: [u16; 4],
        rescale: (f32, f32),
        colormap: ColormapName,
    },
    SarRgb {
        bands_1based: [u16; 2],
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    },
    LuptonRgb {
        bands_1based: [u16; 3],
        params: LuptonParams,
    },
    CustomExpr {
        prog: ExprProgram,
        rescale: (f32, f32),
        colormap: ColormapName,
    },
    CustomExprRgb {
        progs: [ExprProgram; 3],
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    },
    Terrain {
        band_1based: u16,
        algorithm: DemAlgorithm,
        /// Band math in place of `band_1based`, as for [`BandRequest::Dem`].
        math: Option<ExprProgram>,
    },
    Dem {
        band_1based: u16,
        algorithm: DemAlgorithm,
        rescale: (f32, f32),
        colormap: ColormapName,
        /// Band math the algorithm reads in place of `band_1based`: an expression's first
        /// output, as rio-tiler gives a terrain algorithm the expression's results.
        math: Option<ExprProgram>,
    },
    /// Arbitrary N-band custom expression stack (one [`ExprProgram`] per output band,
    /// laid out in band-major `(C, H, W)` order).
    CustomExprMulti {
        progs: Vec<ExprProgram>,
    },
    /// Multi-resolution pansharpening over `[R, G, B, PAN]` (`4` bands) or `[R, G, B, NIR, PAN]` (`5` bands).
    Pansharpen {
        bands_1based: [u16; 5],
        band_count: u8,
        params: PansharpenParams,
        ms_resample: ResampleMode,
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
    },
    /// Arbitrary N-band 1-based band selection laid out in band-major `(C, H, W)` order.
    MultiBand {
        bands_1based: Vec<u16>,
    },
    /// Spatial window SAR speckle filter (`lee`, `refined_lee`, `gamma_map`) optionally composed with `SpectralExpr`.
    Speckle {
        bands_1based: Vec<u16>,
        algorithm: SpeckleAlgorithm,
        post: Option<SpectralExpr>,
        rescale_min: [f32; 3],
        rescale_max: [f32; 3],
        colormap: ColormapName,
    },
    /// Native complex SAR (`CInt16`/`CInt32`/`CFloat32`/`CFloat64`) projection with Cartesian `(re, im)` interpolation.
    Complex {
        band_1based: u16,
        mode: ComplexMode,
        rescale: (f32, f32),
        colormap: ColormapName,
    },
    /// Two-band interferometric complex SAR coherence `|∑ z1·conj(z2)| / √(∑|z1|²·∑|z2|²)`.
    ComplexCoherence {
        bands_1based: [u16; 2],
        window: u8,
        rescale: (f32, f32),
        colormap: ColormapName,
    },
}

impl BandRequest {
    /// Output band count of this request (`3` for RGB/Terrain/SarRgb, `N` for multi-band, `1` otherwise).
    pub fn output_bands(&self) -> usize {
        match self {
            Self::Rgb { .. }
            | Self::SarRgb { .. }
            | Self::LuptonRgb { .. }
            | Self::Pansharpen { .. }
            | Self::Terrain { .. }
            | Self::CustomExprRgb { .. } => 3,
            Self::Dem { algorithm, .. } => algorithm.output_channels(),
            Self::MultiBand { bands_1based } => bands_1based.len().max(1),
            Self::CustomExprMulti { progs } => progs.len().max(1),
            Self::Speckle {
                post, bands_1based, ..
            } => {
                if matches!(post, Some(SpectralExpr::SarRgb)) {
                    3
                } else if post.is_some() {
                    1
                } else {
                    bands_1based.len().max(1)
                }
            }
            _ => 1,
        }
    }

    /// Extra destination pixels around each side needed for spatial neighbourhood stencils
    /// (`Dem`, `Speckle`, `ComplexCoherence`, or `CustomExpr*` with focal/gradient operators).
    pub fn halo_out_px(&self) -> usize {
        match self {
            Self::Dem { algorithm, math, .. } | Self::Terrain { algorithm, math, .. } => {
                algorithm.halo_pixels() as usize + math.as_ref().map_or(0, ExprProgram::halo_pixels)
            }
            Self::Speckle { algorithm, .. } => algorithm.halo_pixels(),
            Self::ComplexCoherence { window, .. } => (*window as usize) / 2,
            Self::CustomExpr { prog, .. } => prog.halo_pixels(),
            Self::CustomExprRgb { progs, .. } => {
                progs.iter().map(ExprProgram::halo_pixels).max().unwrap_or(0)
            }
            Self::CustomExprMulti { progs } => {
                progs.iter().map(ExprProgram::halo_pixels).max().unwrap_or(0)
            }
            _ => 0,
        }
    }

    /// Extra destination pixels around each side after resolving world-space DEM parameters
    /// (such as `Tpi { radius_m: Some(_) }`) against `pixel_size_m`.
    pub fn halo_out_px_for_pixel_size(&self, pixel_size_m: f64) -> usize {
        match self {
            Self::Dem { algorithm, math, .. } | Self::Terrain { algorithm, math, .. } => {
                algorithm.halo_pixels_for_pixel_size(pixel_size_m) as usize
                    + math.as_ref().map_or(0, ExprProgram::halo_pixels)
            }
            _ => self.halo_out_px(),
        }
    }
}

/// Parameters for rendering a single Web Mercator XYZ tile from an opened COG.
#[derive(Debug, Clone)]
pub struct TileRequest {
    pub tile: TileCoord,
    /// Output tile edge length in pixels. `256` is supported on all targets; `512` is supported
    /// on native targets only (compiled out on `wasm32`).
    pub tile_size: u32,
    pub bands: BandRequest,
    pub resample: ResampleMode,
    pub format: OutputFormat,
    pub unscale: bool,
}

/// Zero-copy internal XYZ tile dispatch parameters operating directly on [`crate::plan::RenderStyle`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct TileDispatch<'a> {
    pub tile: TileCoord,
    pub tile_size: u32,
    pub style: &'a crate::plan::RenderStyle,
    pub resample: ResampleMode,
    pub format: OutputFormat,
    pub unscale: bool,
}

/// Returns `true` when band unscaling (applying TIFF scale and offset) must be applied per-sample
/// rather than folded into `Single`/`Rgb` rescale bounds: raw float output (`.npy`/`.f32`/`.f64`),
/// DEM algorithms, terrain encodings, spectral indices, SAR dB, and custom band-math expressions.
#[inline]
pub fn needs_source_unscale(bands: &BandRequest, format: OutputFormat) -> bool {
    matches!(
        format,
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::Npy | OutputFormat::NpyF64
    ) || !matches!(bands, BandRequest::Single { .. } | BandRequest::Rgb { .. })
}

/// Whether `bands` draws one value per pixel under the grayscale map: a grey picture.
pub fn draws_one_grey_band(bands: &BandRequest) -> bool {
    match bands {
        BandRequest::Single { colormap: ColormapName::Grayscale, .. }
        | BandRequest::Complex { colormap: ColormapName::Grayscale, .. }
        | BandRequest::ComplexCoherence { colormap: ColormapName::Grayscale, .. }
        | BandRequest::Spectral { colormap: ColormapName::Grayscale, .. }
        | BandRequest::CustomExpr { colormap: ColormapName::Grayscale, .. }
        | BandRequest::Dem { colormap: ColormapName::Grayscale, .. } => true,
        BandRequest::Speckle {
            post,
            bands_1based,
            colormap: ColormapName::Grayscale,
            ..
        } => !matches!(post, Some(SpectralExpr::SarRgb)) && (post.is_some() || bands_1based.len() == 1),
        _ => false,
    }
}

/// Wrap raw band-major little-endian `f32` tile bytes into the requested float output format.
///
/// Expects `raw_f32` to contain `bands * tile_size * tile_size * 4` bytes in `(C, H, W)` layout.
/// - [`OutputFormat::Npy`] wraps the `f32` planes in a NumPy `.npy` array with an appended
///   validity mask plane (`bands + 1` planes total).
/// - [`OutputFormat::RawF64`] widens each `f32` sample to little-endian `f64`.
/// - [`OutputFormat::NpyF64`] widens to `f64` and encodes a NumPy `.npy` array with an appended
///   validity mask plane (`bands + 1` planes total).
/// - [`OutputFormat::RawF32`] and all other variants return `raw_f32` unchanged.
pub fn format_float_tile(raw_f32: Bytes, bands: usize, tile_size: u32, fmt: OutputFormat) -> Bytes {
    match fmt {
        OutputFormat::Npy => cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
            raw_f32,
            bands,
            tile_size,
            tile_size,
            true,
        ),
        OutputFormat::RawF64 => {
            let mut out = bytes::BytesMut::with_capacity(raw_f32.len() * 2);
            for chunk in raw_f32.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.freeze()
        }
        OutputFormat::NpyF64 => {
            let vals: Vec<f64> = raw_f32
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
                .collect();
            cogzilla_kernel::encode_npy_typed_f64(
                &vals,
                bands,
                tile_size as usize,
                tile_size as usize,
                cogzilla_raster::SampleType::Float64,
                None,
                true,
            )
        }
        _ => raw_f32,
    }
}

#[cfg_attr(not(feature = "server-compat"), allow(unreachable_pub))]
mod compat {
    /// Run a synchronous CPU-heavy closure via `tokio::task::block_in_place` when `should_offload` is
    /// true and we are on a multi-threaded Tokio worker thread. Falls back to inline execution inside
    /// a `tokio::task::LocalSet`, non-worker threads, `wasm32`, or `!native-io`.
    #[inline]
    pub fn block_in_place_if_multithread<R>(should_offload: bool, f: impl FnOnce() -> R) -> R {
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        {
            if should_offload
                && tokio::runtime::Handle::try_current()
                    .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
            {
                let mut f = Some(f);
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    tokio::task::block_in_place(|| f.take().map(|func| func()))
                }));
                match res {
                    Ok(Some(val)) => return val,
                    Ok(None) => unreachable!("closure taken once inside block_in_place"),
                    Err(payload) => {
                        if let Some(func) = f.take() {
                            // `tokio::task::block_in_place` panicked before invoking `f`
                            // (for example inside a `LocalSet` or `Handle::enter` on a non-worker
                            // thread). Fall back to running `f` inline.
                            return func();
                        }
                        std::panic::resume_unwind(payload);
                    }
                }
            }
        }
        #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
        let _ = should_offload;
        f()
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) fn default_cpu_render_permits() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

/// Run a synchronous CPU tile render gated by `sem` on native multi-threaded Tokio runtimes.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[inline]
pub(crate) async fn run_cpu_render_with_semaphore<R>(
    sem: &tokio::sync::Semaphore,
    n: usize,
    resample: ResampleMode,
    f: impl FnOnce() -> R,
) -> R {
    let heavy = n > 256 || !matches!(resample, ResampleMode::Nearest | ResampleMode::Bilinear);
    if !heavy {
        return f();
    }
    run_heavy_cpu_render_with_semaphore(sem, f).await
}

/// Unconditionally gate and offload a potentially heavy synchronous CPU render (such as
/// `expr_vm` tile evaluation) off Tokio async worker threads so unbounded per-pixel work
/// at `256x256` cannot starve health checks or fast warm tiles.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[inline]
pub(crate) async fn run_heavy_cpu_render_with_semaphore<R>(
    sem: &tokio::sync::Semaphore,
    f: impl FnOnce() -> R,
) -> R {
    // Invariant: `cpu_render_sem` is never closed; fail loudly rather than silently running
    // heavy synchronous renders ungated if that invariant is ever broken.
    #[allow(clippy::expect_used)]
    let _permit = sem
        .acquire()
        .await
        .expect("heavy CPU render semaphore is never closed");
    block_in_place_if_multithread(true, f)
}

/// Resampling kernel support margin `(lo, hi)` in source pixels relative to
/// `[floor(min), floor(max)]`.
pub fn resample_fetch_margin(resample: ResampleMode, halo_out_px: usize) -> (i32, i32) {
    let (lo, hi) = match resample {
        ResampleMode::Nearest => (0, 0),
        ResampleMode::Bilinear => (0, 1),
        ResampleMode::Cubic | ResampleMode::CubicSpline | ResampleMode::Gauss => (1, 2),
        ResampleMode::Lanczos => (2, 3),
        // Footprint modes (Average/Mode/Rms/Min/Max/Med/Q1/Q3/Sum) use exact footprint bounds in
        // `render_bbox_impl` and `tile_fetch_range_for_plan`.
        _ => (1, 2),
    };
    if halo_out_px > 0 {
        let extra = (halo_out_px as i32) + 1;
        (lo + extra, hi + extra)
    } else {
        (lo, hi)
    }
}

/// Compute the inclusive source tile range `(tx0, tx1, ty0, ty1)` required to sample `plan`
/// under `resample` (using `coord_plan_scale` for footprint modes, widened kernels, and
/// multi-pixel `halo_out_px` extrapolation across internal COG block boundaries).
pub(crate) fn tile_fetch_range_for_plan<const N: usize>(
    plan: &CoordPlan<N>,
    resample: ResampleMode,
    halo_out_px: usize,
    ifd: &cogzilla_tiff::IfdMeta,
) -> (u32, u32, u32, u32) {
    let is_footprint = matches!(
        resample,
        ResampleMode::Average
            | ResampleMode::Mode
            | ResampleMode::Rms
            | ResampleMode::Min
            | ResampleMode::Max
            | ResampleMode::Med
            | ResampleMode::Q1
            | ResampleMode::Q3
            | ResampleMode::Sum
    );
    let (sx, sy) = if is_footprint || resample != ResampleMode::Nearest || halo_out_px > 0 {
        cogzilla_kernel::coord_plan_scale(plan)
    } else {
        (1.0, 1.0)
    };
    let widened = if is_footprint || resample == ResampleMode::Nearest {
        None
    } else {
        cogzilla_kernel::kernel_widens(resample, sx, sy).then_some((sx, sy))
    };
    let (pad_lo_x, pad_hi_x, pad_lo_y, pad_hi_y) = if is_footprint {
        let hx = (0.5 * sx).ceil().max(1.0) as i32;
        let hy = (0.5 * sy).ceil().max(1.0) as i32;
        if halo_out_px > 0 {
            let ex = ((halo_out_px as f32) * sx.max(1.0)).ceil() as i32 + 1;
            let ey = ((halo_out_px as f32) * sy.max(1.0)).ceil() as i32 + 1;
            (hx + ex, hx + ex + 1, hy + ey, hy + ey + 1)
        } else {
            (hx, hx + 1, hy, hy + 1)
        }
    } else if let Some((sx, sy)) = widened {
        // GDAL-style widened kernel: the support grows to `radius * scale` source pixels.
        let hx = cogzilla_kernel::widened_kernel_radius(resample, sx).ceil().max(1.0) as i32;
        let hy = cogzilla_kernel::widened_kernel_radius(resample, sy).ceil().max(1.0) as i32;
        if halo_out_px > 0 {
            let ex = ((halo_out_px as f32) * sx.max(1.0)).ceil() as i32 + 1;
            let ey = ((halo_out_px as f32) * sy.max(1.0)).ceil() as i32 + 1;
            (hx + ex, hx + ex + 1, hy + ey, hy + ey + 1)
        } else {
            (hx, hx + 1, hy, hy + 1)
        }
    } else if halo_out_px > 1 {
        let (lo, hi) = resample_fetch_margin(resample, 0);
        let (sx, sy) = cogzilla_kernel::coord_plan_scale(plan);
        let ex = ((halo_out_px as f32) * sx.max(1.0)).ceil() as i32 + 1;
        let ey = ((halo_out_px as f32) * sy.max(1.0)).ceil() as i32 + 1;
        (lo + ex, hi + ex, lo + ey, hi + ey)
    } else {
        let (lo, hi) = resample_fetch_margin(resample, halo_out_px);
        (lo, hi, lo, hi)
    };
    if pad_lo_x > 0 || pad_hi_x > 1 || pad_lo_y > 0 || pad_hi_y > 1 {
        // CoordPlan::src_pixel_bounds() is the exact bilinear footprint [floor(min), floor(max)+1].
        let extra_lo_x = pad_lo_x;
        let extra_hi_x = (pad_hi_x - 1).max(0);
        let extra_lo_y = pad_lo_y;
        let extra_hi_y = (pad_hi_y - 1).max(0);
        let (c0, c1, r0, r1) = plan.src_pixel_bounds();
        let d_tx0 = (c0.saturating_sub(extra_lo_x).max(0) as u32) / ifd.tile_width;
        let d_tx1 = ((c1.saturating_add(extra_hi_x).max(0) as u32) / ifd.tile_width)
            .min(ifd.tiles_across.saturating_sub(1));
        let d_ty0 = (r0.saturating_sub(extra_lo_y).max(0) as u32) / ifd.tile_height;
        let d_ty1 = ((r1.saturating_add(extra_hi_y).max(0) as u32) / ifd.tile_height)
            .min(ifd.tiles_down.saturating_sub(1));
        (d_tx0, d_tx1, d_ty0, d_ty1)
    } else {
        plan.src_tile_range(ifd.tile_width, ifd.tile_height, ifd.tiles_across, ifd.tiles_down)
    }
}
