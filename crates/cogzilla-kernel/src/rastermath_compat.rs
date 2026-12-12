//! The [`rastermath`] surface the kernel and its dependents use, under the kernel's historical
//! module paths (`expr_ast`, `expr_vm`, `expr_focal`).

/// Expression dialects and the band-count ceiling.
pub mod expr_ast {
    pub use rastermath::{ExprDialect, MAX_EXPR_BANDS};
}

/// Focal / spatial window operators.
pub mod expr_focal {
    pub use rastermath::{Gradient, Radius, SpatialOp, WindowStat};
}

/// Compiled tile-rendering programs, their errors, and the stable GPU wire IR.
pub mod expr_vm {
    /// Near-zero denominator guard: tile rendering maps `|denom| < DIV_EPSILON` to `NaN`
    /// (`rastermath::Program::DIV_EPSILON`).
    pub const DIV_EPSILON: f32 = rastermath::Program::DIV_EPSILON;
    pub use rastermath::wire::{self, GPU_MAX_BANDS, GPU_MAX_OPS, Op};
    pub use rastermath::{
        Arithmetic, Backend, Band, CompileError, CompileErrorKind, CompileOptions, EvalError,
        GpuUnsupported, Limit, OpBudget, PointwiseProgram, Precision, Program, RowScratch,
        SpatialProgram,
    };
}
