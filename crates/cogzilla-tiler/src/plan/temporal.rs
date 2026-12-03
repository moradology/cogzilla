//! Temporal window specification shared across STAC and mosaic differencing paths.

pub use cogzilla_catalog::catalog::DatetimeRange;
use cogzilla_kernel::pixel_selection::Selection;

/// Per-window parsed temporal range and pixel selection method.
#[derive(Debug, Clone)]
pub struct TemporalWindow {
    pub datetime: String,
    pub range: DatetimeRange,
    pub selection: Selection,
}
