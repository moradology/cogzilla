//! Scalar fast-math helpers: re-exported from [`rastermath::math_fast`].

/// Near-zero denominator guard shared with `rastermath` and `common_expr_vm.wgsl`: tile
/// rendering maps `|denom| < DIV_EPSILON` to `NaN` (transparent/nodata pixel).
pub(crate) const DIV_EPSILON: f32 = rastermath::Program::DIV_EPSILON;

pub use rastermath::math_fast::fast_db_from_power;
pub(crate) use rastermath::math_fast::{fast_atan_f32, fast_atan2_f32};
