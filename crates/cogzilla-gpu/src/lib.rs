//! `wgpu`-based GPU compute acceleration for Cogzilla raster rendering and analytics.
//!
//! Provides a hardware-accelerated Metal / Vulkan / DX12 compute backend covering:
//! - **Tile rendering & resampling** ([`coalesce`], [`batch`], [`resample`], [`colormap`]):
//!   heterogeneous command-buffer micro-batching (`GpuCoalescer`) and 3D homogeneous tile
//!   batching (`GpuTileBatcher`) across single-band colormaps, RGB/SAR/pansharpening,
//!   band-math expressions ([`expr`]), DEM terrain derivatives, and SAR speckle filtering.
//! - **Compositing & reductions** ([`mosaic`], [`stats`], [`weighted_stats`], [`temporal`]):
//!   multi-scene mosaic compositing, 3-stage histogram/percentile statistics, polygon-weighted
//!   zonal statistics, and temporal stack reductions.
//! - **VRAM residency & dispatch policy** ([`context`], [`cache`], [`policy`], [`jpeg`]):
//!   shared `wgpu` device/queue management, LRU GPU slab caches, CPU/GPU dispatch heuristics,
//!   and fused VRAM-to-DCT JPEG encoding.

#![forbid(unsafe_code)]
#![warn(missing_debug_implementations)]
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

pub use batch::{GpuTileBatcher, TileCoordSlice};
pub use cache::{GpuCacheStats, GpuMultiBandCache, GpuSlabCache, MultiBandSlabKey, SlabKey};
pub use coalesce::{
    CoalescedJob, CoalescedOutput, CoalescerStats, GpuCoalescer, GpuSpecklePost, OwnedCoordPlan,
};
pub use colormap::{GpuColormapMode, GpuPixelOutput, pack_rgb_lut};
pub use context::{GpuAdapterInfo, GpuContext, GpuError, GpuOptions};
pub use expr::{GpuColorFormula, GpuInstr, GpuMultiBandSlab};
pub use jpeg::{GpuJpegEncoder, huffman_encode_coeffs};
pub use mosaic::{
    GpuMosaicCompositor, GpuPixelSelection, GpuSceneStack, MosaicCompositeResult, MosaicOutput,
    MosaicUpload,
};
pub use policy::{
    DispatchDecision, DispatchPolicy, DispatchReason, DispatchRequest, GPU_POLICY_ENV, GpuOp,
    GpuProfile, PolicyOverride,
};
pub use resample::GpuSlab;
pub use stats::{GpuBandStats, GpuStatsReducer, decode_stats_readback};
pub use cogzilla_raster::{
    CurvatureKind, DemAlgorithm, PansharpenMethod, PansharpenParams, SpeckleAlgorithm, TemporalOp,
};
pub use temporal::{GpuTemporalGrid, GpuTemporalReducer};
pub use weighted_stats::{GpuWeightedBandStats, GpuWeightedStatsReducer};
