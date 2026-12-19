//! GPU mosaic compositing and temporal Zarr cube reduction.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_gpu::{
    GpuOp, GpuPixelOutput, GpuPixelSelection, MosaicCompositeResult as GpuMosaicResult,
    MosaicOutput, MosaicUpload, pack_rgb_lut,
};
use cogzilla_kernel::OutputFormat;

use super::*;

impl GpuBackend {
    pub(super) fn mosaic_policy_op(method: GpuPixelSelection, num_scenes: usize) -> GpuOp {
        match method {
            GpuPixelSelection::Median
            | GpuPixelSelection::Percentile(_)
            | GpuPixelSelection::Iqr
            | GpuPixelSelection::Medoid
                if num_scenes >= 6 =>
            {
                GpuOp::MosaicOrderHeavy
            }
            GpuPixelSelection::Median
            | GpuPixelSelection::Percentile(_)
            | GpuPixelSelection::Iqr
            | GpuPixelSelection::Medoid
            | GpuPixelSelection::Stdev => GpuOp::MosaicOrder,
            _ => GpuOp::MosaicSimple,
        }
    }

    /// Unified GPU-accelerated multi-scene mosaic pixel-selection compositing (`First`, `Highest`,
    /// `Lowest`, `Mean`, `Median`, `Stdev`, `Count`, `Percentile`, `Iqr`, `Medoid`) over `2..=32` aligned `f32` scenes.
    ///
    /// Collapses the single-band `f32`, multi-band `f32`, fused single-band styled (PNG `IndexedU8`
    /// / GPU JPEG FDCT / WebP / RawRgba), and fused 3-band RGB styled paths behind one dispatch
    /// gate and one `(input, output)` match table.
    pub fn try_composite_mosaic(
        &self,
        req: &MosaicCompositeRequest<'_>,
    ) -> Option<MosaicCompositeResult> {
        self.try_composite_mosaic_inner(req)
    }

    fn try_composite_mosaic_inner(
        &self,
        req: &MosaicCompositeRequest<'_>,
    ) -> Option<MosaicCompositeResult> {
        // CPU-only methods (`LastBand*`, `Quality*`) have no GPU shader mode.
        let method = self.supported(GpuPixelSelection::from_selection(req.method))?;
        // Admission: health + `in_flight` accounting held for the whole composite.
        let ticket = self.admit()?;
        let (width, height) = (req.width, req.height);
        if width == 0 || height == 0 {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        }
        let Some(pixels) = (width as usize).checked_mul(height as usize) else {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return None;
        };
        let jpeg_readback = || {
            let mcu_w = (width as usize).div_ceil(16);
            let mcu_h = (height as usize).div_ceil(16);
            mcu_w.saturating_mul(mcu_h).saturating_mul(192 * 4)
        };

        enum MosaicDispatchPlan<'a> {
            SingleF32(&'a [&'a [f32]]),
            BandsF32(&'a [Vec<&'a [f32]>]),
            SingleStyled(
                &'a [&'a [f32]],
                (f32, f32),
                ColormapName,
                OutputFormat,
                bool,
                GpuPixelOutput,
            ),
            RgbStyled(
                &'a [&'a [&'a [f32]]; 3],
                [f32; 3],
                [f32; 3],
                OutputFormat,
                bool,
            ),
        }

        // 1. Validate shape + hard caps (`2..=32` scenes) and build the dispatch plan once
        //    before `decide_gpu` so `PolicyOverride::Always` cannot dispatch invalid inputs.
        let Some((num_scenes, dst_pixels, upload_bytes, readback_bytes, batch_size, plan)) =
            (match (&req.input, &req.output) {
                (MosaicCompositeInput::Single(planes), MosaicCompositeOutput::F32)
                    if GpuEligibility::mosaic_scenes(planes.len()).is_ok() =>
                {
                    Some((
                        planes.len(),
                        pixels,
                        planes.len().saturating_mul(pixels).saturating_mul(4),
                        pixels.saturating_mul(4),
                        1,
                        MosaicDispatchPlan::SingleF32(planes),
                    ))
                }
                (MosaicCompositeInput::Bands(band_planes), MosaicCompositeOutput::F32)
                    if !band_planes.is_empty()
                        && GpuEligibility::mosaic_scenes(band_planes[0].len()).is_ok()
                        && band_planes
                            .iter()
                            .all(|bp| bp.len() == band_planes[0].len()) =>
                {
                    let (nb, ns) = (band_planes.len(), band_planes[0].len());
                    Some((
                        ns,
                        pixels.saturating_mul(nb),
                        nb.saturating_mul(ns)
                            .saturating_mul(pixels)
                            .saturating_mul(4),
                        nb.saturating_mul(pixels).saturating_mul(4),
                        nb,
                        MosaicDispatchPlan::BandsF32(band_planes),
                    ))
                }
                (
                    MosaicCompositeInput::Single(planes),
                    MosaicCompositeOutput::Styled {
                        rescale,
                        colormap,
                        format,
                        return_mask,
                    },
                ) if GpuEligibility::mosaic_scenes(planes.len()).is_ok() => {
                    let out_kind = styled_pixel_output_for_lut(
                        *format,
                        *return_mask,
                        false,
                        colormap.lut().rgb_table(),
                    );
                    out_kind.map(|out_kind| {
                        let rb = match (format, out_kind) {
                            (OutputFormat::Jpeg { .. }, _) => jpeg_readback(),
                            (_, GpuPixelOutput::IndexedU8) => pixels,
                            (_, GpuPixelOutput::Rgba8) => pixels.saturating_mul(4),
                        };
                        (
                            planes.len(),
                            pixels,
                            planes.len().saturating_mul(pixels).saturating_mul(4),
                            rb,
                            1,
                            MosaicDispatchPlan::SingleStyled(
                                planes,
                                *rescale,
                                *colormap,
                                *format,
                                *return_mask,
                                out_kind,
                            ),
                        )
                    })
                }
                (
                    MosaicCompositeInput::Rgb(rgb_planes),
                    MosaicCompositeOutput::RgbStyled {
                        rescale_min,
                        rescale_max,
                        format,
                        return_mask,
                    },
                ) if GpuEligibility::mosaic_scenes(rgb_planes[0].len()).is_ok()
                    && rgb_planes[1].len() == rgb_planes[0].len()
                    && rgb_planes[2].len() == rgb_planes[0].len()
                    && matches!(
                        format,
                        OutputFormat::Png
                            | OutputFormat::Webp { .. }
                            | OutputFormat::Avif { .. }
                            | OutputFormat::Jxl { .. }
                            | OutputFormat::Jpeg { .. }
                            | OutputFormat::RawRgba
                    ) =>
                {
                    let ns = rgb_planes[0].len();
                    let rb = match format {
                        OutputFormat::Jpeg { .. } => jpeg_readback(),
                        _ => pixels.saturating_mul(4),
                    };
                    Some((
                        ns,
                        pixels.saturating_mul(3),
                        3usize
                            .saturating_mul(ns)
                            .saturating_mul(pixels)
                            .saturating_mul(4),
                        rb,
                        3,
                        MosaicDispatchPlan::RgbStyled(
                            rgb_planes,
                            *rescale_min,
                            *rescale_max,
                            *format,
                            *return_mask,
                        ),
                    ))
                }
                _ => None,
            })
        else {
            self.record_fallback(GpuFallbackReason::Unsupported);
            return None;
        };

        self.require(GpuEligibility::mosaic(method, &req.input))?;

        if !self.decide_at_load(
            ticket.active(),
            GateRequest {
                op: Self::mosaic_policy_op(method, num_scenes),
                dst_pixels,
                upload_bytes,
                readback_bytes,
                batch_size,
            },
        ) {
            return None;
        }
        let encode_rgba = |raw: Vec<u8>, format: OutputFormat, return_mask: bool| {
            if format == OutputFormat::RawRgba {
                Bytes::from(raw)
            } else {
                crate::encode::encode_rgba_output(
                    width as usize,
                    height as usize,
                    &raw,
                    format,
                    return_mask,
                )
            }
        };

        // 2. Dispatch exhaustively through `GpuMosaicCompositor::composite`.
        match plan {
            MosaicDispatchPlan::SingleF32(planes) => {
                let mut mosaic_guard = self.lock_or_fallback(&self.mosaic)?;
                match self.map_gpu_result(mosaic_guard.composite(
                    MosaicUpload::Direct {
                        planes,
                        width,
                        height,
                    },
                    method,
                    MosaicOutput::F32,
                ))? {
                    GpuMosaicResult::F32(v) => Some(MosaicCompositeResult::F32(v)),
                    _ => None,
                }
            }
            MosaicDispatchPlan::BandsF32(bands) => {
                let mut mosaic_guard = self.lock_or_fallback(&self.mosaic)?;
                match self.map_gpu_result(mosaic_guard.composite(
                    MosaicUpload::DirectBands {
                        bands,
                        width,
                        height,
                    },
                    method,
                    MosaicOutput::F32Bands,
                ))? {
                    GpuMosaicResult::F32Bands(v) => Some(MosaicCompositeResult::F32Bands(v)),
                    _ => None,
                }
            }
            MosaicDispatchPlan::SingleStyled(
                planes,
                rescale,
                colormap,
                format,
                return_mask,
                out_kind,
            ) => {
                let lut = colormap.lut();
                let lut_u32 = pack_rgb_lut(lut.rgb_table());
                let mut mosaic_guard = self.lock_or_fallback(&self.mosaic)?;
                let upload = MosaicUpload::Direct {
                    planes,
                    width,
                    height,
                };
                if let OutputFormat::Jpeg { quality } = format
                    && let Ok(mut jpeg_guard) = self.jpeg.lock()
                    && let Ok(GpuMosaicResult::Bytes(jpg)) = mosaic_guard.composite(
                        upload,
                        method,
                        MosaicOutput::StyledJpeg {
                            lut: &lut_u32,
                            jpeg: &mut jpeg_guard,
                            quality,
                            rescale,
                        },
                    )
                {
                    return Some(MosaicCompositeResult::Bytes(Bytes::from(jpg)));
                }
                let GpuMosaicResult::Bytes(raw) = self.map_gpu_result(mosaic_guard.composite(
                    MosaicUpload::Direct {
                        planes,
                        width,
                        height,
                    },
                    method,
                    MosaicOutput::Styled {
                        lut: &lut_u32,
                        out: out_kind,
                        rescale,
                    },
                ))?
                else {
                    return None;
                };
                drop(mosaic_guard);
                let bytes = match out_kind {
                    GpuPixelOutput::IndexedU8 => {
                        encode_indexed_u8_png(&raw, width, height, lut.rgb_table())
                    }
                    GpuPixelOutput::Rgba8 => encode_rgba(raw, format, return_mask),
                };
                Some(MosaicCompositeResult::Bytes(bytes))
            }
            MosaicDispatchPlan::RgbStyled(
                planes,
                rescale_min,
                rescale_max,
                format,
                return_mask,
            ) => {
                let mut mosaic_guard = self.lock_or_fallback(&self.mosaic)?;
                if let OutputFormat::Jpeg { quality } = format
                    && let Ok(mut jpeg_guard) = self.jpeg.lock()
                    && let Ok(GpuMosaicResult::Bytes(jpg)) = mosaic_guard.composite(
                        MosaicUpload::DirectRgb {
                            planes,
                            width,
                            height,
                        },
                        method,
                        MosaicOutput::RgbStyledJpeg {
                            jpeg: &mut jpeg_guard,
                            quality,
                            rescale_min,
                            rescale_max,
                        },
                    )
                {
                    return Some(MosaicCompositeResult::Bytes(Bytes::from(jpg)));
                }
                let GpuMosaicResult::Bytes(rgba) = self.map_gpu_result(mosaic_guard.composite(
                    MosaicUpload::DirectRgb {
                        planes,
                        width,
                        height,
                    },
                    method,
                    MosaicOutput::RgbStyled {
                        rescale_min,
                        rescale_max,
                    },
                ))?
                else {
                    return None;
                };
                drop(mosaic_guard);
                Some(MosaicCompositeResult::Bytes(encode_rgba(
                    rgba,
                    format,
                    return_mask,
                )))
            }
        }
    }

    /// Return this backend as a [`cogzilla_zarr::TemporalCubeGpu`] hook for streaming Zarr
    /// 3D temporal reductions.
    #[cfg(feature = "zarr")]
    #[inline(always)]
    pub fn temporal_cube_gpu(&self) -> Option<&dyn cogzilla_zarr::TemporalCubeGpu> {
        Some(self)
    }
}

#[cfg(feature = "zarr")]
struct ServerTemporalGpuSession {
    reducer: Arc<Mutex<GpuTemporalReducer>>,
    grid: GpuTemporalGrid,
}

#[cfg(feature = "zarr")]
impl cogzilla_zarr::TemporalGpuSession for ServerTemporalGpuSession {
    fn push_slot_batch(
        &mut self,
        batch: cogzilla_zarr::TemporalGpuSlotBatch<'_>,
    ) -> Result<(), String> {
        let mut guard = self
            .reducer
            .lock()
            .map_err(|_| "temporal GPU mutex poisoned".to_string())?;
        guard
            .push_grid_batch(
                &self.grid,
                cogzilla_gpu::TemporalSlotBatch {
                    state_base: batch.state_base,
                    state_row_stride: batch.state_row_stride,
                    width: batch.vw,
                    height: batch.vh,
                    slices_f32: batch.slices_f32,
                    t_vals: batch.t_vals,
                    is_last: batch.is_last,
                    merge: batch.merge,
                },
            )
            .map_err(|e| e.to_string())
    }

    fn finish_grid(
        self: Box<Self>,
        op: cogzilla_zarr::TemporalOp,
        tw: u32,
    ) -> Result<Vec<f32>, String> {
        let Self { reducer, grid } = *self;
        let submitted = {
            let mut guard = reducer
                .lock()
                .map_err(|_| "temporal GPU mutex poisoned".to_string())?;
            guard
                .submit_finish_grid(grid, op, tw)
                .map_err(|e| e.to_string())?
        };
        match submitted {
            None => Ok(Vec::new()),
            Some(pending) => pending.readback().map_err(|e| e.to_string()),
        }
    }
}

#[cfg(feature = "zarr")]
impl cogzilla_zarr::TemporalCubeGpu for GpuBackend {
    fn supports_slices(
        &self,
        op: cogzilla_zarr::TemporalOp,
        slices: &[cogzilla_zarr::TemporalSlice],
    ) -> bool {
        self.require(GpuEligibility::temporal(op, slices)).is_some()
    }

    fn should_use_gpu(
        &self,
        op: cogzilla_zarr::TemporalOp,
        num_slices: usize,
        slot_count: usize,
        tw: usize,
        th: usize,
    ) -> bool {
        // Probe only: no ticket is held, so this op counts as the next arrival (`in_flight + 1`).
        if !self.ctx.is_healthy() {
            self.record_fallback(GpuFallbackReason::Unhealthy);
            return false;
        }
        if !op.supports_gpu() {
            self.record_fallback(GpuFallbackReason::UnsupportedSpec);
            return false;
        }
        let Some(slot_plane) = tw.checked_mul(th) else {
            return false;
        };
        let Some(total_pixels) = slot_count.checked_mul(slot_plane) else {
            return false;
        };
        let Some(total_samples) = total_pixels.checked_mul(num_slices) else {
            return false;
        };
        if total_samples == 0 {
            return false;
        }
        let Some(guard) = self.lock_or_fallback(&self.temporal) else {
            return false;
        };
        let Ok(tw_u32) = u32::try_from(tw) else {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return false;
        };
        if !guard.can_finalize_grid(total_pixels, tw_u32) {
            self.record_fallback(GpuFallbackReason::InvalidDimensions);
            return false;
        }
        drop(guard);
        self.decide_for_next_arrival(GateRequest {
            op: GpuOp::TemporalWelford,
            dst_pixels: total_samples,
            upload_bytes: total_samples.saturating_mul(4),
            readback_bytes: total_pixels.saturating_mul(4),
            batch_size: 1,
        })
    }

    fn start_session(
        &self,
        total_state_elems: usize,
    ) -> Result<Box<dyn cogzilla_zarr::TemporalGpuSession>, String> {
        let guard = self
            .temporal
            .lock()
            .map_err(|_| "temporal GPU mutex poisoned".to_string())?;
        let grid = guard
            .create_grid(total_state_elems)
            .map_err(|e| e.to_string())?;
        Ok(Box::new(ServerTemporalGpuSession {
            reducer: Arc::clone(&self.temporal),
            grid,
        }))
    }
}
