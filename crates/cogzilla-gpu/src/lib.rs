//! `wgpu`-based GPU compute acceleration for Cogzilla raster rendering and analytics.
//!
//! `cogzilla-gpu` is the optional native hardware-acceleration crate backing Metal, Vulkan, and
//! DX12 compute pipelines across the workspace. Callers that want automatic CPU fallback can pair
//! this crate with a higher-level rendering pipeline, while direct library consumers can drive GPU
//! compute pipelines explicitly via the types below.
//!
//! ## Core Types
//!
//! - [`GpuContext`] & [`GpuAdapterInfo`] — shared `wgpu` device, queue, and selected adapter
//!   metadata (backend, device type, driver info, unified-memory flag, and
//!   [`GpuAdapterInfo::is_software`]). Created via [`GpuContext::new`], which blocks on
//!   adapter/device selection and honors `COGZILLA_GPU_INDEX` unless overridden in [`GpuOptions`].
//! - **Software-adapter opt-in**: hardware GPU adapters are preferred by default and CPU/software
//!   rasterizers (such as Mesa Lavapipe / llvmpipe) are excluded unless explicitly enabled via
//!   [`GpuOptions::allow_software`] or by setting `COGZILLA_ALLOW_SOFTWARE_GPU` to a truthy value
//!   (`1`, `true`, `yes`).
//! - [`GpuCoalescer`] — heterogeneous command-buffer micro-batcher that amortizes GPU submission
//!   overhead across concurrent single-band, RGB/SAR/pansharpening, band-math ([`expr`]), DEM
//!   terrain, and speckle-filtering jobs (complemented by [`GpuTileBatcher`] for homogeneous 3D
//!   batches).
//! - [`DispatchPolicy`] & [`PolicyOverride`] — startup-calibrated CPU-vs-GPU cost model that
//!   decides whether a given [`DispatchRequest`] is faster on GPU or CPU, with process-wide
//!   override via `COGZILLA_GPU_POLICY` (`auto` / `always` / `never`).
//!
//! ## Modules
//!
//! - **Tile rendering & resampling** ([`coalesce`], [`batch`], [`resample`], [`colormap`],
//!   [`expr`]): micro-batched and 3D-batched resampling, colormaps, band-math expressions, DEM
//!   derivatives, and SAR speckle filtering.
//! - **Compositing & reductions** ([`mosaic`], [`stats`], [`weighted_stats`], [`temporal`]):
//!   multi-scene mosaic compositing, 3-stage histogram/percentile statistics, polygon-weighted
//!   zonal statistics, and temporal stack reductions.
//! - **VRAM residency & encoding** ([`context`], [`cache`], [`policy`], [`jpeg`]): shared device
//!   lifecycle, LRU GPU slab caches, dispatch heuristics, and fused VRAM-to-DCT JPEG encoding.
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Initialize a `wgpu` device, adapter info, & software opt-in | [`GpuContext`], [`GpuContext::new`], [`GpuOptions`], [`GpuAdapterInfo`], [`gpu_required_by_env`] |
//! | Decide CPU vs. GPU dispatch via startup calibration | [`DispatchPolicy`], [`PolicyOverride`], [`DispatchRequest`], [`DispatchDecision`], [`GpuOp`], [`GpuProfile`], [`GPU_POLICY_ENV`] |
//! | Micro-batch heterogeneous render, expression, DEM, & speckle jobs | [`GpuCoalescer`], [`CoalescedJob`], [`CoalescedOutput`], [`OwnedCoordPlan`], [`CoalescerStats`], [`CoalescerTelemetrySnapshot`] |
//! | Dispatch homogeneous 3D tile batches | [`GpuTileBatcher`], [`BatchRenderOptions`], [`TileCoordSlice`] |
//! | Manage VRAM-resident single-band & multi-band slab caches | [`GpuSlab`], [`GpuMultiBandSlab`], [`GpuSlabCache`], [`GpuMultiBandCache`], [`SlabKey`], [`MultiBandSlabKey`], [`GpuCacheStats`] |
//! | Configure colormaps, band-math bytecode, color formulas, & speckle | [`GpuColormapMode`], [`GpuPixelOutput`], [`pack_rgb_lut`], [`GpuInstr`], [`GpuColorFormula`], [`GpuSpecklePost`] |
//! | Composite multi-scene mosaics on GPU | [`GpuMosaicCompositor`], [`GpuPixelSelection`], [`GpuSceneStack`], [`MosaicUpload`], [`MosaicCompositeResult`] |
//! | Run GPU band statistics, weighted zonal stats, & temporal reductions | [`GpuStatsReducer`], [`GpuBandStats`], [`GpuWeightedStatsReducer`], [`GpuWeightedBandStats`], [`WeightedStatsRequest`], [`GpuTemporalReducer`], [`GpuTemporalGrid`] |
//! | Encode VRAM tiles directly to JPEG DCT & Huffman streams | [`GpuJpegEncoder`], [`JpegDctPipeline`], [`JpegReadbackTicket`], [`huffman_encode_coeffs`] |
//! | Classify GPU initialization and execution errors | [`GpuError`], [`ErrorKind`] |
//!
//! ## Feature Gates & Platform Support
//!
//! This crate has no optional Cargo features of its own — compiling `cogzilla-gpu` always enables
//! the full `wgpu` Metal / Vulkan / DX12 compute backend (native targets only; not compiled for
//! `wasm32`). Downstream workspace crates gate it behind their own `gpu` Cargo feature (disabled by
//! default) so CPU-only and WebAssembly builds never pull in `wgpu` or GPU drivers.
//!
//! # Example
//!
//! ```
//! use cogzilla_gpu::{GPU_POLICY_ENV, GpuOptions, PolicyOverride};
//!
//! let policy = PolicyOverride::from_lookup(&|key| {
//!     (key == GPU_POLICY_ENV).then(|| "auto".to_string())
//! });
//! assert_eq!(policy, PolicyOverride::Auto);
//!
//! let opts = GpuOptions::default();
//! assert!(opts.adapter_index.is_none());
//! ```
//!
//! Initializing a live GPU device when hardware is available:
//!
//! ```no_run
//! use cogzilla_gpu::{GpuContext, GpuOptions};
//!
//! let ctx = GpuContext::new(GpuOptions::default())?;
//! println!("GPU adapter: {}", ctx.info.name);
//! # Ok::<(), cogzilla_gpu::GpuError>(())
//! ```

#![forbid(unsafe_code)]
#![warn(missing_debug_implementations, unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

pub mod batch;
pub mod cache;
pub mod coalesce;
pub mod colormap;
pub mod context;
pub mod expr;
pub mod jpeg;
pub mod mosaic;
pub mod policy;
pub mod resample;
pub mod shaders;
pub mod stats;
pub mod temporal;
pub mod weighted_stats;
pub(crate) mod wgpu_util;

#[cfg(test)]
mod layout_reflection_tests;
#[cfg(test)]
mod wire_modes;

pub use batch::{BatchRenderOptions, GpuTileBatcher, TileCoordSlice};
pub use cache::{GpuCacheStats, GpuMultiBandCache, GpuSlabCache, MultiBandSlabKey, SlabKey};
pub use coalesce::{
    COALESCER_BATCH_SIZE_BOUNDS, COALESCER_QUEUE_WAIT_US_BOUNDS, COALESCER_READBACK_US_BOUNDS,
    CoalescedJob, CoalescedOutput, CoalescedPostPass, CoalescedSubmission,
    CoalescerRejectionReason, CoalescerStats, CoalescerTelemetrySnapshot, GpuCoalescer,
    GpuSpecklePost, MAX_GPU_WIDENED_SCALE, OwnedCoordPlan, ReadbackFailureReason, StagingEvent,
};
pub use colormap::{GpuColormapMode, GpuPixelOutput, pack_rgb_lut};
pub use context::{GpuAdapterInfo, GpuContext, GpuError, GpuOptions, gpu_required_by_env};
pub use expr::{GpuColorFormula, GpuInstr, GpuMultiBandSlab};
pub use jpeg::{GpuJpegEncoder, JpegDctPipeline, JpegReadbackTicket, huffman_encode_coeffs};
pub use mosaic::{
    GpuMosaicCompositor, GpuPixelSelection, GpuSceneStack, MosaicCompositeResult, MosaicOutput,
    MosaicUpload,
};
pub use policy::{
    DispatchDecision, DispatchPolicy, DispatchReason, DispatchRequest, GPU_POLICY_ENV, GpuDemAlg,
    GpuOp, GpuProfile, PolicyOverride,
};
pub use resample::GpuSlab;
pub use stats::{GpuBandStats, GpuStatsReducer, StatsPipeline, decode_stats_readback};
pub use cogzilla_raster::{
    CurvatureKind, DecodeMask, DemAlgorithm, PansharpenMethod, PansharpenParams, SpeckleAlgorithm,
    TemporalOp,
};
pub use temporal::{GpuTemporalGrid, GpuTemporalReducer, TemporalSlotBatch};
pub use weighted_stats::{GpuWeightedBandStats, GpuWeightedStatsReducer, WeightedStatsRequest};

/// High-level cause classification for [`GpuError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Malformed or invalid caller input (e.g. zero, mismatched, or overflowing dimensions).
    InvalidInput,
    /// Requested GPU adapter or resource was not found.
    NotFound,
    /// Coordinate or index falls outside the valid range.
    OutOfBounds,
    /// Access refused by policy or authorization.
    Forbidden,
    /// GPU mode, shader operation, or algorithm is not supported.
    Unsupported,
    /// Request or allocation exceeded a configured limit.
    LimitExceeded,
    /// Remote origin or upstream service failed.
    Upstream,
    /// Request or operation timed out.
    Timeout,
    /// Input data is structurally corrupt or truncated.
    Corrupt,
    /// Underlying I/O failure.
    Io,
    /// Unexpected internal GPU device, driver, or readback failure.
    Internal,
}

impl GpuError {
    /// Classify this error into a high-level [`ErrorKind`] cause.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::NoAdapter { .. } => ErrorKind::NotFound,
            Self::InvalidDimensions(_) => ErrorKind::InvalidInput,
            Self::Unsupported(_) => ErrorKind::Unsupported,
            Self::RequestDevice(_)
            | Self::BufferMap(_)
            | Self::DeviceLost(_)
            | Self::DeviceError(_) => ErrorKind::Internal,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn gpu_error_kind_classifies_every_variant() {
        assert_eq!(
            GpuError::NoAdapter {
                requested_index: None,
            }
            .kind(),
            ErrorKind::NotFound
        );
        assert_eq!(
            GpuError::NoAdapter {
                requested_index: Some(2),
            }
            .kind(),
            ErrorKind::NotFound
        );
        assert_eq!(
            GpuError::InvalidDimensions("zero dst dims".into()).kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            GpuError::Unsupported("unsupported DEM algorithm".into()).kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            GpuError::BufferMap("channel dropped".into()).kind(),
            ErrorKind::Internal
        );
        assert_eq!(
            GpuError::DeviceLost("device destroyed".into()).kind(),
            ErrorKind::Internal
        );
        assert_eq!(
            GpuError::DeviceError("validation error".into()).kind(),
            ErrorKind::Internal
        );

        // Verify all 11 uniform workspace ErrorKind variants exist and are distinct.
        let all_kinds = HashSet::from([
            ErrorKind::InvalidInput,
            ErrorKind::NotFound,
            ErrorKind::OutOfBounds,
            ErrorKind::Forbidden,
            ErrorKind::Unsupported,
            ErrorKind::LimitExceeded,
            ErrorKind::Upstream,
            ErrorKind::Timeout,
            ErrorKind::Corrupt,
            ErrorKind::Io,
            ErrorKind::Internal,
        ]);
        assert_eq!(all_kinds.len(), 11);
    }
}
