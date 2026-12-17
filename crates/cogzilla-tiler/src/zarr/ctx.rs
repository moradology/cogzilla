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
use super::selection::ZarrBandSelection;

#[derive(Debug)]
pub(super) struct AdmittedWindow {
    blocks: ZarrWindowBlocks,
    _lease: cogzilla_rt::WorkingMemoryLease,
}

impl std::ops::Deref for AdmittedWindow {
    type Target = ZarrWindowBlocks;
    fn deref(&self) -> &Self::Target {
        &self.blocks
    }
}

/// One contiguous window, or the high and low column strips of a periodic
/// window. Both working-memory leases live through the last sample.
pub(super) struct GridBlocks {
    first: AdmittedWindow,
    second: Option<AdmittedWindow>,
    topology: cogzilla_raster::AxisTopology,
    apply_scale: bool,
}

impl GridBlocks {
    pub(super) fn block_refs(&self) -> Vec<Option<&cogzilla_codec::DecodedBand>> {
        let Some(second) = &self.second else {
            return self.first.block_refs();
        };
        let (high, low) = (&*self.first, &**second);
        let mut refs = Vec::with_capacity(high.blocks.len() + low.blocks.len());
        for (a, b) in high
            .blocks
            .chunks_exact(high.window.grid_w as usize)
            .zip(low.blocks.chunks_exact(low.window.grid_w as usize))
        {
            refs.extend(a.iter().chain(b).map(Option::as_deref));
        }
        refs
    }

    pub(super) fn source<'a>(
        &'a self,
        refs: &'a [Option<&'a cogzilla_codec::DecodedBand>],
    ) -> cogzilla_kernel::BandSource<'a> {
        let w = &self.first.window;
        let columns = w.grid_w + self.second.as_ref().map_or(0, |b| b.window.grid_w);
        let mut src = cogzilla_kernel::BandSource::new(
            w.ifd_w, w.ifd_h, w.tile_w, w.tile_h, w.tx0, w.ty0, columns, w.grid_h, refs,
        )
        .with_x_topology(self.topology);
        if self.apply_scale
            && let Some((scale, offset)) = self.first.scale_offset
        {
            src = src.with_scale_offset_f64(scale, offset);
        }
        src
    }
}

/// Borrowed variable-read context bundling the Zarr store, per-context caches, and selected
/// variable metadata.
///
/// Implements [`Copy`] and [`Clone`] manually without requiring `Z: Copy` or `Z: Clone`.
pub(crate) struct ZarrVarCtx<'a, Z: ZarrStore> {
    pub(super) store: &'a Z,
    pub(super) caches: &'a ZarrCaches,
    pub(super) sel_var: &'a SelectedVariable<'a>,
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

    pub(super) async fn read_grid(
        self,
        selection: &ZarrBandSelection,
        grid: &super::grid_coords::BuiltZarrRectCoords,
        caps: &ZarrCaps,
        nodata: Option<f64>,
        unscale: bool,
        gpu: Option<&dyn TemporalCubeGpu>,
    ) -> Result<GridBlocks, ZarrError> {
        self.read_grid_scalar(
            selection,
            grid,
            caps,
            nodata.map(cogzilla_raster::ScalarValue::F64),
            unscale,
            gpu,
        )
        .await
    }

    pub(super) async fn read_grid_scalar(
        self,
        selection: &ZarrBandSelection,
        grid: &super::grid_coords::BuiltZarrRectCoords,
        caps: &ZarrCaps,
        nodata: Option<cogzilla_raster::ScalarValue>,
        unscale: bool,
        gpu: Option<&dyn TemporalCubeGpu>,
    ) -> Result<GridBlocks, ZarrError> {
        let read = |x0, x1| {
            self.read_window_scalar(
                selection,
                (x0, grid.wy0, x1, grid.wy1),
                16,
                caps,
                nodata,
                unscale,
                gpu,
            )
        };
        let mut split = None;
        if let Some(gap) = &grid.skip_columns {
            let meta = self.sel_var.meta;
            let dims = &self.sel_var.dims;
            let chunks = |x0, x1| {
                cogzilla_zarr::ChunkWindow::from_pixel_window_dims(
                    meta, dims, x0, grid.wy0, x1, grid.wy1,
                )
            };
            let low = chunks(0, gap.start)?;
            let mut high = chunks(gap.end, grid.wx1)?;
            // If both strips touch the same chunks, issue a single normal read.
            if low.grid_w < high.tx0 {
                high.grid_w += low.grid_w;
                let time_chunks = match selection {
                    ZarrBandSelection::Single(_) => 1,
                    ZarrBandSelection::Temporal(plan) => {
                        cogzilla_zarr::TemporalChunkPlan::new_scalar(
                            meta,
                            dims,
                            plan.time_axis,
                            &plan.pinned,
                            &plan.slices,
                            nodata,
                            unscale,
                        )?
                        .num_time_chunks()
                    }
                };
                high.check_caps_for_time_chunks(meta, caps, time_chunks)?;
                split = Some(gap);
            }
        }
        let (first, second) = match split {
            Some(gap) => (
                read(gap.end, grid.wx1).await?,
                Some(read(0, gap.start).await?),
            ),
            None => (read(grid.wx0, grid.wx1).await?, None),
        };
        Ok(GridBlocks {
            first,
            second,
            topology: grid.x_topology,
            apply_scale: selection.is_temporal() || unscale,
        })
    }

    /// The ordinary window decodes wide integer bands into floating point.
    /// Use the exact reader for raw point output, under the same chunk limits.
    pub(super) async fn read_integer_point(
        self,
        pinned: &[(usize, u64)],
        col: i32,
        row: i32,
        caps: &ZarrCaps,
        nodata: Option<f64>,
    ) -> Result<Option<serde_json::Number>, ZarrError> {
        self.read_integer_point_scalar(
            pinned,
            col,
            row,
            caps,
            nodata.map(cogzilla_raster::ScalarValue::F64),
        )
        .await
    }

    pub(super) async fn read_integer_point_scalar(
        self,
        pinned: &[(usize, u64)],
        col: i32,
        row: i32,
        caps: &ZarrCaps,
        nodata: Option<cogzilla_raster::ScalarValue>,
    ) -> Result<Option<serde_json::Number>, ZarrError> {
        let var = self.sel_var;
        let (x, y) = (col as u32, row as u32);
        let window = cogzilla_zarr::ChunkWindow::from_pixel_window_dims(
            var.meta,
            &var.dims,
            x,
            y,
            x + 1,
            y + 1,
        )?;
        window.check_caps(var.meta, caps)?;
        let budget = &self.caches.working_mem;
        let bytes = cogzilla_rt::checked_working_bytes(&[
            window.tile_w as usize,
            window.tile_h as usize,
            8,
        ])
        .ok_or_else(|| budget.reject_too_large(u64::MAX))?;
        let _lease = budget.try_acquire(bytes)?;
        let win =
            cogzilla_zarr::ChunkWindowRequest::new(&var.store_prefix, var.meta, x, y, x + 1, y + 1)
                .with_slices(&var.dims, pinned)
                .with_concurrency(1)
                .with_caps(*caps)
                .with_nodata_scalar(nodata)
                .read_chunk_window_exact_int64_with_probe(
                    self.store,
                    None,
                    &crate::work::current_cancel_probe(),
                )
                .await?;
        self.caches.record_exact_int64_window_metrics(&win);
        Ok(win
            .sample_i64_checked(col, row)
            .map(Into::into)
            .or_else(|| win.sample_u64_checked(col, row).map(Into::into)))
    }

    /// Read a 2-D spatial window `(x0, y0, x1, y1)` for a single or temporal band selection and
    /// record decoded/cached chunk metrics in [`ZarrCaches`].
    #[cfg(any(feature = "zonal", test))]
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn read_window(
        self,
        selection: &ZarrBandSelection,
        rect: (u32, u32, u32, u32),
        max_concurrency: usize,
        caps: &ZarrCaps,
        nodata: Option<f64>,
        unscale: bool,
        gpu: Option<&dyn TemporalCubeGpu>,
    ) -> Result<AdmittedWindow, ZarrError> {
        self.read_window_scalar(
            selection,
            rect,
            max_concurrency,
            caps,
            nodata.map(cogzilla_raster::ScalarValue::F64),
            unscale,
            gpu,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn read_window_scalar(
        self,
        selection: &ZarrBandSelection,
        (x0, y0, x1, y1): (u32, u32, u32, u32),
        max_concurrency: usize,
        caps: &ZarrCaps,
        nodata: Option<cogzilla_raster::ScalarValue>,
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
        let budget = &self.caches.working_mem;
        let mut lease = budget.try_acquire(0)?;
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
                .with_nodata_scalar(super::selection::effective_zarr_nodata_scalar(
                    self.sel_var.meta.dtype,
                    nodata,
                ))
                .with_unscale(unscale)
                .read_chunk_window_with_lease(self.store, &probe, &mut lease)
                .await?
            }
            ZarrBandSelection::Temporal(plan) => {
                let bpp =
                    cogzilla_zarr::temporal_accumulator_bytes_per_pixel(plan.op, plan.slices.len());
                let bytes = cogzilla_rt::checked_working_bytes(&[
                    window.chunk_count(),
                    window.tile_w as usize,
                    window.tile_h as usize,
                    bpp,
                ])
                .ok_or_else(|| budget.reject_too_large(u64::MAX))?;
                lease.try_grow_to(bytes)?;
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
                .with_nodata_scalar(super::selection::effective_zarr_nodata_scalar(
                    self.sel_var.meta.dtype,
                    nodata,
                ))
                .with_unscale(unscale)
                .read_temporal_window_with_gpu_and_probe(self.store, gpu, &probe)
                .await?
            }
        };
        if selection.is_temporal() {
            lease.shrink_to(
                wb.blocks
                    .iter()
                    .flatten()
                    .map(|b| b.data.byte_len() as u64)
                    .sum(),
            );
        }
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
    pub(super) var: ZarrVarCtx<'a, Z>,
    pub(super) gpu: Option<&'a GpuBackend>,
    pub(super) stats: Option<&'a EngineStats>,
    pub(super) store_url: &'a str,
    pub(super) revision: &'a ZarrSourceRevision,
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
    pub(super) fn temporal_gpu(&self) -> Option<&'a dyn TemporalCubeGpu> {
        self.gpu.and_then(GpuBackend::temporal_cube_gpu)
    }

    #[inline]
    pub(super) fn record_gpu_dispatch(&self) {
        if let Some(st) = self.stats {
            st.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Read a 2-D spatial window using this execution context's temporal GPU backend (if any).
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn read_window_scalar(
        self,
        selection: &ZarrBandSelection,
        rect: (u32, u32, u32, u32),
        max_concurrency: usize,
        caps: &ZarrCaps,
        nodata: Option<cogzilla_raster::ScalarValue>,
        unscale: bool,
    ) -> Result<AdmittedWindow, ZarrError> {
        self.var
            .read_window_scalar(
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
