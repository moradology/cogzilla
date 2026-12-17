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

impl PathChoice {
    pub const ALL: [Self; 5] = [
        Self::ZeroDecodePassthrough,
        Self::SynthesizedEmpty,
        Self::FusedCpu,
        Self::Gpu,
        Self::Generic,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::ZeroDecodePassthrough => 0,
            Self::SynthesizedEmpty => 1,
            Self::FusedCpu => 2,
            Self::Gpu => 3,
            Self::Generic => 4,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ZeroDecodePassthrough => "passthrough",
            Self::SynthesizedEmpty => "synthesized_empty",
            Self::FusedCpu => "fused_cpu",
            Self::Gpu => "gpu",
            Self::Generic => "generic",
        }
    }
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

impl GpuDecision {
    pub const ALL: [Self; 3] = [Self::NotAttempted, Self::Succeeded, Self::Declined];

    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::NotAttempted => 0,
            Self::Succeeded => 1,
            Self::Declined => 2,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotAttempted => "not_attempted",
            Self::Succeeded => "succeeded",
            Self::Declined => "declined",
        }
    }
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
mod tests;
