#![allow(unused_imports, unreachable_pub)]

//! Re-exports of the external [`rastermath`] crate under the kernel's historical module paths
//! (`expr_ast`, `expr_vm`, `expr_focal`, `expr_ops`, `point_expr`).

/// Band-math expression parser and AST.
pub mod expr_ast {
    pub use rastermath::ast::*;
}

/// Focal / spatial window operators.
pub mod expr_focal {
    pub use rastermath::focal::*;
}

/// Pilot-op registry shared by the CPU VM and the WGSL GPU backend.
pub mod expr_ops {
    pub use rastermath::ops::*;
}

/// SIMD bytecode VM and stable GPU wire IR.
pub mod expr_vm {
    pub use rastermath::math_fast::DIV_EPSILON;
    pub use rastermath::vm::ir::*;
    pub use rastermath::vm::*;
}

/// Scalar point-expression evaluator (pgSTAC / pixel-selection scoring).
pub mod point_expr {
    pub use rastermath::point::*;
}
