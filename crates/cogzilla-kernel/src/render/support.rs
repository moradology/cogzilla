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
    footprint_axis(center, scale, size).2
}

pub(super) type AxisBounds = (f64, f64, std::ops::Range<i32>);

#[inline]
pub(super) fn footprint_axis(center: f64, scale: f64, size: i32) -> AxisBounds {
    let edge = center + 0.5;
    let half = 0.5 * scale.abs().max(1e-6);
    let limit = f64::from(size.max(0));
    axis_bounds(
        (edge - half).clamp(0.0, limit),
        (edge + half).clamp(0.0, limit),
    )
}

pub(super) fn axis_bounds(lo: f64, hi: f64) -> AxisBounds {
    (lo, hi, lo.floor() as i32..hi.ceil() as i32)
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
    let edge = center + 0.5;
    let half = 0.5 * scale.abs().max(1e-6).min(f64::from(src.ifd_w()));
    axis_bounds(edge - half, edge + half)
}
