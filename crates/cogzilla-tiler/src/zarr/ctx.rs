//! Borrowed Zarr execution contexts ([`ZarrVarCtx`] and [`ZarrExecCtx`]) for internal
//! window reads, rendering, point sampling, and statistics dispatch (#2150).

use std::fmt;
use std::sync::atomic::Ordering;

use cogzilla_zarr::{
    SelectedVariable, TemporalCubeGpu, ZarrCaps, ZarrError, ZarrStore, ZarrWindowBlocks,
};

use crate::engine_stats::EngineStats;
use crate::gpu::GpuBackend;

use super::cache::ZarrCaches;
use super::selection::{ZarrBandSelection, effective_zarr_nodata};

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

    /// Rebind the selected variable (e.g. after switching to another multiscale level) using a
    /// shorter reborrow lifetime `'b` without re-packing `store` or `caches`.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn with_var<'b>(&'b self, sel_var: &'b SelectedVariable<'b>) -> ZarrVarCtx<'b, Z> {
        ZarrVarCtx {
            store: self.store,
            caches: self.caches,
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
    ) -> Result<ZarrWindowBlocks, ZarrError> {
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
                .read_chunk_window(self.store)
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
                .read_temporal_window_with_gpu(self.store, gpu)
                .await?
            }
        };
        self.caches.record_window_metrics(&wb);
        Ok(wb)
    }
}

/// Borrowed execution context for Zarr operations that also consume GPU dispatch, engine stats,
/// and store identity (`store_url` + `validator`) for slab caching.
///
/// Implements [`Copy`] and [`Clone`] manually without requiring `Z: Copy` or `Z: Clone`.
pub(crate) struct ZarrExecCtx<'a, Z: ZarrStore> {
    pub var: ZarrVarCtx<'a, Z>,
    pub gpu: Option<&'a GpuBackend>,
    pub stats: Option<&'a EngineStats>,
    pub store_url: &'a str,
    pub validator: &'a str,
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
        validator: &'a str,
    ) -> Self {
        Self {
            var,
            gpu,
            stats,
            store_url,
            validator,
        }
    }

    /// Rebind the selected variable (e.g. after switching to another multiscale level) using a
    /// shorter reborrow lifetime `'b` without re-packing store, caches, GPU, stats, URL, or
    /// validator.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn with_var<'b>(&'b self, sel_var: &'b SelectedVariable<'b>) -> ZarrExecCtx<'b, Z> {
        ZarrExecCtx {
            var: self.var.with_var(sel_var),
            gpu: self.gpu,
            stats: self.stats,
            store_url: self.store_url,
            validator: self.validator,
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
    ) -> Result<ZarrWindowBlocks, ZarrError> {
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
mod tests {
    use super::*;
    use cogzilla_zarr::{ArrangedDims, ArrayMeta, BoxFuture};

    /// Non-`Copy`, non-`Clone` `ZarrStore` to prove `ZarrVarCtx` / `ZarrExecCtx` are `Copy`
    /// without imposing `Z: Copy` or `Z: Clone` bounds.
    struct NonCopyStore;

    impl ZarrStore for NonCopyStore {
        fn get<'a>(&'a self, _key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
            Box::pin(async { Ok(None) })
        }
    }

    fn dummy_meta() -> ArrayMeta {
        ArrayMeta::from_v3(
            br#"{
                "zarr_format": 3,
                "node_type": "array",
                "shape": [4, 4],
                "data_type": "float32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": "NaN",
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
            }"#,
        )
        .unwrap()
    }

    fn dummy_sel<'a>(name: &str, prefix: &str, meta: &'a ArrayMeta) -> SelectedVariable<'a> {
        SelectedVariable {
            name: name.to_string(),
            store_prefix: prefix.to_string(),
            meta,
            dims: ArrangedDims {
                rank: 2,
                x_axis: 1,
                y_axis: 0,
                x_name: Some("x".to_string()),
                y_name: Some("y".to_string()),
                non_spatial: Vec::new(),
            },
            valid_min: None,
            valid_max: None,
        }
    }

    #[test]
    fn ctx_is_copy_for_non_copy_store_and_supports_shorter_reborrow_with_var() {
        let store = NonCopyStore;
        let caches = ZarrCaches::new();
        let meta_lvl0 = dummy_meta();
        let sel_lvl0 = dummy_sel("temp", "0/temp", &meta_lvl0);

        let var_ctx = ZarrVarCtx::new(&store, &caches, &sel_lvl0);
        let var_copy = var_ctx;
        let exec_ctx = ZarrExecCtx::new(var_copy, None, None, "file:///x.zarr", "icechunk:abc");
        let exec_copy = exec_ctx;
        assert!(format!("{var_copy:?}").contains("ZarrVarCtx"));
        assert!(format!("{exec_copy:?}").contains("ZarrExecCtx"));
        assert_eq!(exec_copy.var.sel_var.store_prefix, "0/temp");

        // Shorter-lived replacement multiscale level
        {
            let meta_lvl1 = dummy_meta();
            let sel_lvl1 = dummy_sel("temp", "1/temp", &meta_lvl1);
            let rebound = exec_copy.with_var(&sel_lvl1);
            assert_eq!(rebound.var.sel_var.store_prefix, "1/temp");
            assert_eq!(rebound.store_url, "file:///x.zarr");
            assert_eq!(rebound.validator, "icechunk:abc");
        }
        // Original context remains valid after shorter reborrow ends
        assert_eq!(exec_ctx.var.sel_var.store_prefix, "0/temp");
    }
}
