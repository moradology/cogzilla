//! Capability-gated execution path and zero-allocation execution receipt (SM-3).
//!
//! [`ExecutionReceipt`] is minted where work actually succeeds:
//! - Zero-decode JPEG/WebP copy mints [`PathChoice::ZeroDecodePassthrough`].
//! - Bounds-miss or sparse-tile synthesis mints [`PathChoice::SynthesizedEmpty`] (never
//!   disguised as passthrough or CPU rendering).
//! - A GPU attempt that declines and falls back to CPU records both
//!   [`PathChoice::FusedCpu`] and [`GpuDecision::Declined`].
//!
//! Fits in 2 bytes (`Copy`, zero heap allocation) so the XYZ hot path pays nothing.

use crate::plan::RenderPath;

/// Concrete execution path that produced a tile or raster output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PathChoice {
    /// Raw compressed source bytes streamed through without decoding or re-encoding.
    ZeroDecodePassthrough,
    /// Empty output synthesized without decoding or running pixel kernels (out-of-bounds or
    /// sparse empty internal block).
    SynthesizedEmpty,
    /// Fused single-pass SIMD/CPU kernel.
    FusedCpu,
    /// GPU compute shader pipeline.
    Gpu,
    /// General multi-stage / fallback pipeline.
    Generic,
}

/// Outcome of GPU dispatch eligibility / execution for a single request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuDecision {
    /// GPU backend was not present or not eligible for this request.
    NotAttempted,
    /// GPU backend executed and produced the output.
    Succeeded,
    /// GPU backend was attempted, declined this job, and execution fell back to CPU.
    Declined,
}

/// Zero-allocation receipt recording what actually ran to produce an output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExecutionReceipt {
    /// Execution path that actually produced the bytes.
    pub path: PathChoice,
    /// Whether GPU execution was skipped, succeeded, or declined before CPU fallback.
    pub gpu: GpuDecision,
}

impl ExecutionReceipt {
    /// Receipt for a true zero-decode compressed block copy.
    #[inline]
    pub const fn passthrough() -> Self {
        Self {
            path: PathChoice::ZeroDecodePassthrough,
            gpu: GpuDecision::NotAttempted,
        }
    }

    /// Receipt for a synthesized empty tile (out-of-bounds or sparse empty block).
    #[inline]
    pub const fn synthesized_empty() -> Self {
        Self {
            path: PathChoice::SynthesizedEmpty,
            gpu: GpuDecision::NotAttempted,
        }
    }

    /// Receipt for a GPU-rendered output.
    #[inline]
    pub const fn gpu() -> Self {
        Self {
            path: PathChoice::Gpu,
            gpu: GpuDecision::Succeeded,
        }
    }

    /// Receipt for a fused CPU render, recording whether GPU was attempted and declined first.
    #[inline]
    pub const fn fused_cpu(gpu: GpuDecision) -> Self {
        Self {
            path: PathChoice::FusedCpu,
            gpu,
        }
    }

    /// Receipt for a generic multi-stage render.
    #[inline]
    pub const fn generic(gpu: GpuDecision) -> Self {
        Self {
            path: PathChoice::Generic,
            gpu,
        }
    }

    /// Project this receipt onto the public 4-variant [`RenderPath`] enum for source compatibility.
    #[inline]
    pub const fn to_render_path(self) -> RenderPath {
        match self.path {
            PathChoice::ZeroDecodePassthrough => RenderPath::Passthrough,
            PathChoice::SynthesizedEmpty | PathChoice::FusedCpu => RenderPath::FusedCpu,
            PathChoice::Gpu => RenderPath::Gpu,
            PathChoice::Generic => RenderPath::Generic,
        }
    }

    /// Construct a best-effort receipt from a legacy [`RenderPath`].
    #[inline]
    pub const fn from_render_path(path: RenderPath) -> Self {
        match path {
            RenderPath::Passthrough => Self::passthrough(),
            RenderPath::FusedCpu => Self::fused_cpu(GpuDecision::NotAttempted),
            RenderPath::Gpu => Self::gpu(),
            RenderPath::Generic => Self::generic(GpuDecision::NotAttempted),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ExecutionReceipt, GpuDecision, PathChoice};
    use crate::plan::RenderPath;

    #[test]
    fn receipt_is_compact_and_projects_honestly() {
        assert!(std::mem::size_of::<ExecutionReceipt>() <= 2);

        let pt = ExecutionReceipt::passthrough();
        assert_eq!(pt.path, PathChoice::ZeroDecodePassthrough);
        assert_eq!(pt.to_render_path(), RenderPath::Passthrough);

        let empty = ExecutionReceipt::synthesized_empty();
        assert_eq!(empty.path, PathChoice::SynthesizedEmpty);
        assert_eq!(empty.to_render_path(), RenderPath::FusedCpu);

        let gpu = ExecutionReceipt::gpu();
        assert_eq!(gpu.path, PathChoice::Gpu);
        assert_eq!(gpu.gpu, GpuDecision::Succeeded);
        assert_eq!(gpu.to_render_path(), RenderPath::Gpu);

        let fallback = ExecutionReceipt::fused_cpu(GpuDecision::Declined);
        assert_eq!(fallback.path, PathChoice::FusedCpu);
        assert_eq!(fallback.gpu, GpuDecision::Declined);
        assert_eq!(fallback.to_render_path(), RenderPath::FusedCpu);
    }
}
