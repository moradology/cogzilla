//! Pixel painting (rescaling, colormaps, and color formulas) and internal render-style resolution.

pub mod paint;

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub mod resolve;
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) mod resolve;

pub use paint::{Paint, formula_levels, rescale_byte};
