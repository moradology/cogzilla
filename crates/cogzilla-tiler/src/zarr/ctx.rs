//! Borrowed Zarr execution contexts ([`ZarrVarCtx`] and [`ZarrExecCtx`]) for internal
//! window reads, rendering, point sampling, and statistics dispatch (#2150).

use std::fmt;
use std::sync::atomic::Ordering;

use cogzilla_zarr::{
    SelectedVariable, TemporalCubeGpu, ZarrCaps, ZarrError, ZarrStore, ZarrWindowBlocks,
};

use crate::engine_stats::EngineStats;
use crate::gpu::GpuBackend;

use super::cache::{ZarrCaches, ZarrSourceRevision};
use super::selection::{ZarrBandSelection, effective_zarr_nodata};

#[derive(Debug)]
pub(crate) struct AdmittedWindow {
    blocks: ZarrWindowBlocks,
    _lease: cogzilla_raster::WorkingMemoryLease,
}

impl std::ops::Deref for AdmittedWindow {
    type Target = ZarrWindowBlocks;
    fn deref(&self) -> &Self::Target {
        &self.blocks
    }
}

/// Borrowed variable-read context bundling the Zarr store, per-context caches, and selected
/// variable metadata.
///
/// Implements [`Copy`] and [`Clone`] manually without requiring `Z: Copy` or `Z: Clone`.
pub(crate) struct ZarrVarCtx<'a, Z: ZarrStore> {
    pub store: &'a Z,
    pub caches: &'a ZarrCaches,
    pub sel_var: &'a SelectedVariable<'a>,
}

impl<Z: ZarrStore> Clone for ZarrVarCtx<'_, Z> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Z: ZarrStore> Copy for ZarrVarCtx<'_, Z> {}

impl<Z: ZarrStore> fmt::Debug for ZarrVarCtx<'_, Z> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZarrVarCtx")
            .field("var", &self.sel_var.name)
            .field("store_prefix", &self.sel_var.store_prefix)
            .finish_non_exhaustive()
    }
}

impl<'a, Z: ZarrStore> ZarrVarCtx<'a, Z> {
    #[inline]
    pub(crate) fn new(
        store: &'a Z,
        caches: &'a ZarrCaches,
        sel_var: &'a SelectedVariable<'a>,
    ) -> Self {
        Self {
            store,
            caches,
            sel_var,
        }
    }

    /// Read a 2-D spatial window `(x0, y0, x1, y1)` for a single or temporal band selection and
    /// record decoded/cached chunk metrics in [`ZarrCaches`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn read_window(
        self,
        selection: &ZarrBandSelection,
        (x0, y0, x1, y1): (u32, u32, u32, u32),
        max_concurrency: usize,
        caps: &ZarrCaps,
        nodata: Option<f64>,
        unscale: bool,
        gpu: Option<&dyn TemporalCubeGpu>,
    ) -> Result<AdmittedWindow, ZarrError> {
        let probe = crate::work::current_cancel_probe();
        probe.check()?;
        let meta = self.sel_var.meta;
        let window = cogzilla_zarr::ChunkWindow::from_pixel_window_dims(
            meta,
            &self.sel_var.dims,
            x0,
            y0,
            x1,
            y1,
        )?;
        window.check_caps(meta, caps)?;
        let sample_bytes = match selection {
            ZarrBandSelection::Temporal(_) => 8,
            ZarrBandSelection::Single(_) if meta.dtype.is_complex() => {
                if matches!(
                    meta.dtype,
                    cogzilla_raster::SampleType::CInt32 | cogzilla_raster::SampleType::CFloat64
                ) {
                    16
                } else {
                    8
                }
            }
            ZarrBandSelection::Single(_) if meta.dtype.needs_f64() => 8,
            ZarrBandSelection::Single(_) => 4,
        };
        let budget = &self.caches.working_mem;
        let bytes = cogzilla_raster::checked_working_bytes(&[
            window.chunk_count(),
            window.tile_w as usize,
            window.tile_h as usize,
            sample_bytes,
        ])
        .ok_or_else(|| budget.reject_too_large(u64::MAX))?;
        let mut lease = budget.try_acquire(bytes)?;
        let wb = match selection {
            ZarrBandSelection::Single(pinned) => {
                cogzilla_zarr::ChunkWindowRequest::new(
                    &self.sel_var.store_prefix,
                    self.sel_var.meta,
                    x0,
                    y0,
                    x1,
                    y1,
                )
                .with_slices(&self.sel_var.dims, pinned)
                .with_concurrency(max_concurrency)
                .with_caps(*caps)
                .with_nodata_override(effective_zarr_nodata(self.sel_var.meta.dtype, nodata))
                .read_chunk_window_with_probe(self.store, &probe)
                .await?
            }
            ZarrBandSelection::Temporal(plan) => {
                cogzilla_zarr::TemporalWindowRequest::from_ranges(
                    &self.sel_var.store_prefix,
                    self.sel_var.meta,
                    &self.sel_var.dims,
                    plan.op,
                    &plan.slices,
                    x0..x1,
                    y0..y1,
                )
                .with_time_axis(plan.time_axis)
                .with_pinned(&plan.pinned)
                .with_params(plan.params)
                .with_concurrency(max_concurrency)
                .with_caps(*caps)
                .with_nodata_override(effective_zarr_nodata(self.sel_var.meta.dtype, nodata))
                .with_unscale(unscale)
                .read_temporal_window_with_gpu_and_probe(self.store, gpu, &probe)
                .await?
            }
        };
        lease.shrink_to(
            wb.blocks
                .iter()
                .flatten()
                .map(|b| b.data.byte_len() as u64)
                .sum(),
        );
        self.caches.record_window_metrics(&wb);
        Ok(AdmittedWindow {
            blocks: wb,
            _lease: lease,
        })
    }
}

/// Borrowed execution context for Zarr operations that also consume GPU dispatch, engine stats,
/// and store identity (`store_url` + `revision`) for slab caching.
///
/// Implements [`Copy`] and [`Clone`] manually without requiring `Z: Copy` or `Z: Clone`.
pub(crate) struct ZarrExecCtx<'a, Z: ZarrStore> {
    pub var: ZarrVarCtx<'a, Z>,
    pub gpu: Option<&'a GpuBackend>,
    pub stats: Option<&'a EngineStats>,
    pub store_url: &'a str,
    pub revision: &'a ZarrSourceRevision,
}

impl<Z: ZarrStore> Clone for ZarrExecCtx<'_, Z> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Z: ZarrStore> Copy for ZarrExecCtx<'_, Z> {}

impl<Z: ZarrStore> fmt::Debug for ZarrExecCtx<'_, Z> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZarrExecCtx")
            .field("var", &self.var)
            .field("store_url", &self.store_url)
            .field("has_gpu", &self.gpu.is_some())
            .finish_non_exhaustive()
    }
}

impl<'a, Z: ZarrStore> ZarrExecCtx<'a, Z> {
    #[inline]
    pub(crate) fn new(
        var: ZarrVarCtx<'a, Z>,
        gpu: Option<&'a GpuBackend>,
        stats: Option<&'a EngineStats>,
        store_url: &'a str,
        revision: &'a ZarrSourceRevision,
    ) -> Self {
        Self {
            var,
            gpu,
            stats,
            store_url,
            revision,
        }
    }

    #[inline]
    pub(crate) fn temporal_gpu(&self) -> Option<&'a dyn TemporalCubeGpu> {
        self.gpu.and_then(GpuBackend::temporal_cube_gpu)
    }

    #[inline]
    pub(crate) fn record_gpu_dispatch(&self) {
        if let Some(st) = self.stats {
            st.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Read a 2-D spatial window using this execution context's temporal GPU backend (if any).
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn read_window(
        self,
        selection: &ZarrBandSelection,
        rect: (u32, u32, u32, u32),
        max_concurrency: usize,
        caps: &ZarrCaps,
        nodata: Option<f64>,
        unscale: bool,
    ) -> Result<AdmittedWindow, ZarrError> {
        self.var
            .read_window(
                selection,
                rect,
                max_concurrency,
                caps,
                nodata,
                unscale,
                self.temporal_gpu(),
            )
            .await
    }
}

#[cfg(test)]
mod tests;
