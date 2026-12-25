//! Core COG tile request types, band selection, and tile rendering helpers.

mod context;
mod passthrough;
mod render;
#[cfg(test)]
mod tests;

use bytes::Bytes;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::{CoordPlan, TileCoord};

pub(crate) use crate::context::TilerContext;
#[doc(hidden)]
pub use crate::engine_stats::EngineStats;
pub(crate) use render::TileSourceKind;

pub(crate) fn visual_rgb_format(format: OutputFormat) -> bool {
    matches!(
        format,
        OutputFormat::Png
            | OutputFormat::Webp { .. }
            | OutputFormat::Jpeg { .. }
            | OutputFormat::RawRgba
            | OutputFormat::Avif { .. }
            | OutputFormat::Jxl {
                intent: cogzilla_kernel::JxlIntent::Visual,
                ..
            }
    )
}

/// How the alpha band of a file reaches the outputs of a style, given what block decoding hid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AlphaUse {
    /// Source alpha applies to visual outputs (PNG/WebP/Avif/Jxl/RawRgba/MosaicRgb/straight RGB).
    pub in_images: bool,
    /// Every selected band is governed by alpha (no independent extra band or alpha-only read),
    /// so NPY array masks can carry continuous alpha without overriding valid extra bands.
    pub in_arrays: bool,
    /// Block decoding left samples intact under zero alpha (either because nodata replaces alpha
    /// for numeric validity, or because the style reads an independent extra band); visual images
    /// therefore draw binary alpha too so pixel opacity is independent of neighboring pixels and
    /// block boundaries.
    pub draw_binary: bool,
}

impl AlphaUse {
    pub(crate) fn new(
        cog: &cogzilla_io::OpenedCog,
        ifd: &cogzilla_tiff::IfdMeta,
        style: &crate::plan::RenderStyle,
    ) -> Self {
        if ifd.alpha_channel().is_none() || ifd.has_usable_mask_ifd() {
            return Self {
                in_images: false,
                in_arrays: false,
                draw_binary: false,
            };
        }
        if cog.index.tile_nodata().replaces_alpha(ifd.sample_type) {
            // Effective nodata supersedes alpha for numeric validity (/point, /statistics, .npy),
            // matching GDAL (#3330). Visual image outputs consistently render the ExtraSamples
            // opacity channel (both binary and intermediate translucency, #3213/#3216), so output
            // opacity never depends on whether a neighboring pixel in the block is translucent.
            return Self {
                in_images: true,
                in_arrays: false,
                draw_binary: true,
            };
        }
        let masked = ifd.alpha_masked_bands();
        let alpha = ifd.alpha_channel().map(|(index, _)| index);
        let (mut hidden, mut kept) = (false, false);
        let Ok(()) = style.try_visit_source_bands(|b| {
            let band = usize::from(b.saturating_sub(1));
            if masked.contains(&band) {
                hidden = true;
            } else if alpha != Some(band) {
                kept = true;
            }
            Ok::<(), std::convert::Infallible>(())
        });
        Self {
            in_images: true,
            in_arrays: hidden && !kept,
            draw_binary: kept,
        }
    }
}

/// Candidate only. The fetched alpha blocks must also contain intermediate opacity.
pub(crate) fn straight_rgb_alpha(
    ifd: &cogzilla_tiff::IfdMeta,
    style: &crate::plan::RenderStyle,
    mode: ResampleMode,
    format: OutputFormat,
) -> Option<u16> {
    if mode == ResampleMode::Nearest || !visual_rgb_format(format) {
        return None;
    }
    let crate::plan::RenderStyle::Rgb { bands_1based, .. } = style else {
        return None;
    };
    let (index, cogzilla_codec::AlphaKind::Unassociated) = ifd.alpha_channel()? else {
        return None;
    };
    let band = index as u16 + 1;
    (!bands_1based.contains(&band)).then_some(band)
}

/// Parameters for rendering a single Web Mercator XYZ tile from an opened COG.
#[derive(Debug, Clone)]
pub struct TileRequest {
    pub tile: TileCoord,
    /// Output tile edge length in pixels. `256` is supported on all targets; `512` is supported
    /// on native targets only (compiled out on `wasm32`).
    pub tile_size: u32,
    pub bands: crate::plan::RenderStyle,
    pub resample: ResampleMode,
    pub format: OutputFormat,
    pub unscale: bool,
}

impl TileRequest {
    /// Borrow this request as a [`TileDispatch`] rendering with `style`.
    #[inline]
    pub(crate) fn dispatch<'a>(&self, style: &'a crate::plan::RenderStyle) -> TileDispatch<'a> {
        TileDispatch {
            tile: self.tile,
            tile_size: self.tile_size,
            style,
            resample: self.resample,
            format: self.format,
            unscale: self.unscale,
        }
    }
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
            raw_f32, bands, tile_size, tile_size, true,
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

/// Run a synchronous CPU-heavy closure via `tokio::task::block_in_place` when `should_offload` is
/// true and we are on a multi-threaded Tokio worker thread. Falls back to inline execution inside
/// a `tokio::task::LocalSet`, non-worker threads, `wasm32`, or `!native-io`.
#[doc(hidden)]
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
    resample.fetch_margin(1.0, false, halo_out_px)
}

/// Compute the inclusive source tile range `(tx0, tx1, ty0, ty1)` required to sample `plan`
/// under `resample` (using `plan_fetch_scale` for footprint modes, widened kernels, and
/// multi-pixel `halo_out_px` extrapolation across internal COG block boundaries).
pub(crate) fn tile_fetch_range_for_plan<const N: usize>(
    plan: &CoordPlan<N>,
    resample: ResampleMode,
    halo_out_px: usize,
    ifd: &cogzilla_tiff::IfdMeta,
) -> Option<(u32, u32, u32, u32)> {
    if ifd.tile_width == 0 || ifd.tile_height == 0 || ifd.tiles_across == 0 || ifd.tiles_down == 0 {
        return None;
    }
    let (sx, sy) = if resample != ResampleMode::Nearest || halo_out_px > 0 {
        cogzilla_kernel::plan_fetch_scale(plan, resample)
    } else {
        (1.0, 1.0)
    };
    let widened = cogzilla_kernel::kernel_widens(resample, sx, sy);
    let (pad_lo_x, pad_hi_x) = resample.fetch_margin(sx.into(), widened, halo_out_px);
    let (pad_lo_y, pad_hi_y) = resample.fetch_margin(sy.into(), widened, halo_out_px);
    if pad_lo_x > 0 || pad_hi_x > 1 || pad_lo_y > 0 || pad_hi_y > 1 {
        // CoordPlan::src_pixel_bounds() is the exact bilinear footprint [floor(min), floor(max)+1].
        let extra_lo_x = pad_lo_x;
        let extra_hi_x = (pad_hi_x - 1).max(0);
        let extra_lo_y = pad_lo_y;
        let extra_hi_y = (pad_hi_y - 1).max(0);
        let (c0, c1, r0, r1) = plan.src_pixel_bounds();
        if c1 < 0 || r1 < 0 || c0 > c1 || r0 > r1 {
            return None;
        }
        let d_tx0 = (c0.saturating_sub(extra_lo_x).max(0) as u32) / ifd.tile_width;
        let d_tx1 =
            ((c1.saturating_add(extra_hi_x) as u32) / ifd.tile_width).min(ifd.tiles_across - 1);
        let d_ty0 = (r0.saturating_sub(extra_lo_y).max(0) as u32) / ifd.tile_height;
        let d_ty1 =
            ((r1.saturating_add(extra_hi_y) as u32) / ifd.tile_height).min(ifd.tiles_down - 1);
        (d_tx0 <= d_tx1 && d_ty0 <= d_ty1).then_some((d_tx0, d_tx1, d_ty0, d_ty1))
    } else {
        plan.src_tile_range(
            ifd.tile_width,
            ifd.tile_height,
            ifd.tiles_across,
            ifd.tiles_down,
        )
    }
}
