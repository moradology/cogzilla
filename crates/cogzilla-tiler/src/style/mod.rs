//! Pixel painting (rescaling, colormaps, and color formulas) and internal render-style resolution.

pub mod paint;

#[doc(hidden)]
pub mod resolve;

pub use paint::{Paint, formula_levels, rescale_byte};
