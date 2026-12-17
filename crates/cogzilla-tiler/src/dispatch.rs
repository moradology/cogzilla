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
}

/// Zero-allocation 2-byte bitset summarizing [`ExecutionReceipt`]s across multi-scene mosaics,
/// distinguishing homogeneous, mixed, synthesized-empty, and passthrough composites without
/// per-scene heap allocations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MosaicReceiptSummary {
    paths: u8,
    gpu_decisions: u8,
}

impl MosaicReceiptSummary {
    /// Record one scene's [`ExecutionReceipt`] into the summary bitset.
    #[inline]
    pub fn record(&mut self, receipt: ExecutionReceipt) {
        self.paths |= 1u8 << receipt.path.index();
        self.gpu_decisions |= 1u8 << receipt.gpu.index();
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.paths == 0
    }

    /// Returns `true` when every recorded scene took the exact same execution path.
    #[inline]
    pub const fn is_homogeneous(self) -> bool {
        self.paths.count_ones() == 1
    }

    /// Returns `true` when scenes took two or more distinct execution paths.
    #[inline]
    pub const fn is_mixed(self) -> bool {
        self.paths.count_ones() > 1
    }

    /// Collapse the summary into a single representative [`ExecutionReceipt`]:
    /// empty -> `SynthesizedEmpty`, homogeneous -> that path, mixed -> `Generic` with GPU outcome
    /// reflecting whether any scene succeeded or declined on GPU.
    pub const fn to_receipt(self) -> ExecutionReceipt {
        if self.paths == 0 {
            return ExecutionReceipt::synthesized_empty();
        }
        let gpu = if (self.gpu_decisions & (1u8 << GpuDecision::Succeeded.index())) != 0 {
            GpuDecision::Succeeded
        } else if (self.gpu_decisions & (1u8 << GpuDecision::Declined.index())) != 0 {
            GpuDecision::Declined
        } else {
            GpuDecision::NotAttempted
        };
        if self.paths.count_ones() == 1 {
            let path = if (self.paths & (1u8 << PathChoice::ZeroDecodePassthrough.index())) != 0 {
                PathChoice::ZeroDecodePassthrough
            } else if (self.paths & (1u8 << PathChoice::SynthesizedEmpty.index())) != 0 {
                PathChoice::SynthesizedEmpty
            } else if (self.paths & (1u8 << PathChoice::FusedCpu.index())) != 0 {
                PathChoice::FusedCpu
            } else if (self.paths & (1u8 << PathChoice::Gpu.index())) != 0 {
                PathChoice::Gpu
            } else {
                PathChoice::Generic
            };
            ExecutionReceipt { path, gpu }
        } else {
            ExecutionReceipt::generic(gpu)
        }
    }
}

impl ExecutionReceipt {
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
}

#[cfg(test)]
mod tests;
