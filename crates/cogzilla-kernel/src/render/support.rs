//! Source-cell support in pixel-center coordinates.

use super::{ResampleMode, widened_kernel_radius};

enum Support {
    Nearest,
    Convolution(u8),
    Gauss,
    Footprint,
}

impl ResampleMode {
    fn support(self) -> Support {
        match self {
            Self::Nearest => Support::Nearest,
            Self::Bilinear => Support::Convolution(1),
            Self::Cubic | Self::CubicSpline => Support::Convolution(2),
            Self::Lanczos => Support::Convolution(3),
            Self::Gauss => Support::Gauss,
            Self::Average
            | Self::Mode
            | Self::Rms
            | Self::Min
            | Self::Max
            | Self::Med
            | Self::Q1
            | Self::Q3
            | Self::Sum => Support::Footprint,
        }
    }

    /// Whether this mode reduces the source cells overlapped by a destination pixel.
    pub fn is_footprint(self) -> bool {
        matches!(self.support(), Support::Footprint)
    }

    /// Fixed convolution radius in source pixels, or zero for other mode families.
    pub fn convolution_radius(self) -> u8 {
        match self.support() {
            Support::Convolution(r) => r,
            _ => 0,
        }
    }

    /// Conservative low/high padding around floored centers. `scale` is in source pixels
    /// per output pixel, `halo` is in output pixels, and `widened` selects the widened executor.
    pub fn fetch_margin(self, scale: f64, widened: bool, halo: usize) -> (i32, i32) {
        let (lo, hi) = match self.support() {
            Support::Nearest => (0, 1),
            Support::Gauss => (1, 2),
            Support::Convolution(_) if widened => {
                let r = widened_kernel_radius(self, scale as f32).ceil() as i32;
                (r, r + 1)
            }
            Support::Convolution(r) => (i32::from(r) - 1, i32::from(r)),
            Support::Footprint => {
                let r = (scale.abs().max(1e-6) * 0.5).ceil() as i32;
                (r, r.saturating_add(1))
            }
        };
        let extra = halo_padding(halo, scale);
        (lo.saturating_add(extra), hi.saturating_add(extra))
    }

    /// Inclusive, raster-clipped fetch bounds for an interval of centers along one axis.
    pub fn fetch_bounds(
        self,
        min: f64,
        max: f64,
        scale: f64,
        widened: bool,
        halo: usize,
        size: u32,
    ) -> (u32, u32) {
        let dim = i32::try_from(size).unwrap_or(i32::MAX);
        let (lo, hi) = match self.support() {
            Support::Nearest => (super::nearest_index_f64(min), super::nearest_index_f64(max)),
            Support::Footprint => (
                footprint_cells(min, scale, dim).start,
                footprint_cells(max, scale, dim).end - 1,
            ),
            _ => {
                let (lo, hi) = self.fetch_margin(scale, widened, 0);
                (
                    (min.floor() as i32).saturating_sub(lo),
                    (max.floor() as i32).saturating_add(hi),
                )
            }
        };
        let extra = halo_padding(halo, scale);
        let last = (dim - 1).max(0);
        (
            lo.saturating_sub(extra).clamp(0, last) as u32,
            hi.saturating_add(extra).clamp(0, last) as u32,
        )
    }
}

fn halo_padding(halo: usize, scale: f64) -> i32 {
    if halo == 0 {
        0
    } else {
        ((halo as f64 * scale.max(1.0)).ceil() as i32).saturating_add(1)
    }
}

/// Raster-clipped half-open range of cells overlapped by an axis-aligned footprint.
pub fn footprint_cells(center: f64, scale: f64, size: i32) -> std::ops::Range<i32> {
    FootprintAxis::clipped(center, scale, size).cells()
}

/// Axis-aligned source footprint `[lo, hi]` with sliver-free integer cell admission (#3089).
///
/// Snaps `lo` upward / `hi` downward when an endpoint overshoots an integer pixel boundary
/// by less than `(span * 1e-6).min(1e-5)` (e.g., `f32` coordinate rounding like `1.0000000149`),
/// preventing mathematically zero-overlap neighbor cells from leaking into `average`, `mode`,
/// `max`, `min`, `rms`, `sum`, `med`, `q1`, and `q3`.
#[derive(Debug, Clone)]
pub struct FootprintAxis {
    lo: f64,
    hi: f64,
    cells: std::ops::Range<i32>,
}

impl FootprintAxis {
    /// Construct a footprint from explicit `[lo, hi]` source-pixel bounds.
    #[inline]
    pub fn from_bounds(lo: f64, hi: f64) -> Self {
        let (lo, hi, cells) = axis_bounds(lo, hi);
        Self { lo, hi, cells }
    }

    /// Construct a raster-clipped footprint for a destination pixel centered at `center` with
    /// source-pixel width `scale` inside `0..size`.
    #[inline]
    pub fn clipped(center: f64, scale: f64, size: i32) -> Self {
        let edge = center + 0.5;
        let half = 0.5 * scale.abs().max(1e-6);
        let limit = f64::from(size.max(0));
        Self::from_bounds(
            (edge - half).clamp(0.0, limit),
            (edge + half).clamp(0.0, limit),
        )
    }

    /// Construct a periodic horizontal footprint bounded to one full wrap of `width` cells.
    #[inline]
    pub fn periodic(center: f64, scale: f64, width: i32) -> Self {
        let edge = center + 0.5;
        let half = 0.5 * scale.abs().max(1e-6).min(f64::from(width.max(0)));
        Self::from_bounds(edge - half, edge + half)
    }

    /// Lower source-pixel edge.
    #[inline]
    pub const fn lo(&self) -> f64 {
        self.lo
    }

    /// Upper source-pixel edge.
    #[inline]
    pub const fn hi(&self) -> f64 {
        self.hi
    }

    /// Admitted half-open integer cell range.
    #[inline]
    pub fn cells(&self) -> std::ops::Range<i32> {
        self.cells.clone()
    }

    /// Positive overlap length of integer source cell `cell` (`[cell, cell + 1]`) with `[lo, hi]`.
    #[inline]
    pub fn overlap(&self, cell: i32) -> f64 {
        let c = f64::from(cell);
        (self.hi.min(c + 1.0) - self.lo.max(c)).max(0.0)
    }
}

pub(super) type AxisBounds = (f64, f64, std::ops::Range<i32>);

#[inline]
pub(super) fn footprint_axis(center: f64, scale: f64, size: i32) -> AxisBounds {
    let f = FootprintAxis::clipped(center, scale, size);
    (f.lo, f.hi, f.cells)
}

#[inline]
pub(super) fn axis_bounds(lo: f64, hi: f64) -> AxisBounds {
    let span = (hi - lo).max(0.0);
    let mag = lo.abs().max(hi.abs());
    let eps = (span * 1e-6)
        .max(mag * 1.5e-7)
        .min(1e-4)
        .min(span * 0.25);
    let start = {
        let f = lo.floor();
        if (f + 1.0) - lo <= eps && f + 1.0 < hi - eps {
            (f as i32).saturating_add(1)
        } else {
            f as i32
        }
    };
    let end = {
        let c = hi.ceil();
        if hi - (c - 1.0) <= eps && c - 1.0 > lo + eps {
            (c as i32).saturating_sub(1)
        } else {
            c as i32
        }
    };
    (lo, hi, start..end.max(start))
}

/// Keep the horizontal footprint continuous across the seam. The checked
/// reader wraps each contributing tap. Bound work to one complete turn.
pub(super) fn horizontal_footprint(
    src: &super::BandSource<'_>,
    center: f64,
    scale: f64,
) -> AxisBounds {
    if !src.periodic_x() {
        return footprint_axis(center, scale, src.ifd_w());
    }
    let f = FootprintAxis::periodic(center, scale, src.ifd_w());
    (f.lo, f.hi, f.cells)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footprint_axis_snaps_f32_boundary_slivers_3089() {
        // #3089 reproducer: 2x1 raster upsampled to 6x1, pixel 2 has f32 center=1/3, scale=1/3.
        let center = f64::from((2.5_f64 / 3.0 - 0.5) as f32);
        let scale = f64::from((1.0_f64 / 3.0) as f32);
        let fp = FootprintAxis::clipped(center, scale, 2);
        assert_eq!(
            fp.cells(),
            0..1,
            "sliver overshoot past 1.0 must not admit cell 1 (#3089)"
        );

        // Large-coordinate f32 ULP overshoot: center = f32(16 + 1/3), scale = f32(1/3) -> hi = 17.00000064
        let big_center = f64::from((16.0_f64 + 1.0 / 3.0) as f32);
        let big_fp = FootprintAxis::clipped(big_center, scale, 32);
        assert_eq!(
            big_fp.cells(),
            16..17,
            "magnitude-scaled sliver overshoot past 17.0 must not admit cell 17 (#3089)"
        );

        // Exact 2x upsampling stays 0..1.
        assert_eq!(FootprintAxis::clipped(0.25, 0.5, 2).cells(), 0..1);
        // Genuine symmetric overlap across 1.0 still admits both cells 0 and 1.
        assert_eq!(FootprintAxis::clipped(0.5, 0.5, 2).cells(), 0..2);
        // Tiny genuinely straddling footprint centered at 1.0 still admits both cells 0 and 1.
        let tiny = FootprintAxis::from_bounds(0.9999999, 1.0000001);
        assert_eq!(tiny.cells(), 0..2);
    }
}
