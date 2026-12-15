//! Checked sizes and offsets for tightly packed, band-major raster buffers.
#![deny(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use crate::PixelWindow;
use std::ops::Range;

/// A nonempty, unpacked raster with contiguous rows within each band.
/// Sizes fit a single Rust byte slice. Callers still enforce their own memory caps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RasterLayout {
    width: usize,
    height: usize,
    bands: usize,
    sample_bytes: usize,
    pixel_count: usize,
    row_bytes: usize,
    plane_bytes: usize,
    total_bytes: usize,
}

impl RasterLayout {
    /// Reject zero, negative, unrepresentable, or overflowing dimensions.
    pub fn try_new(
        width: impl TryInto<usize>,
        height: impl TryInto<usize>,
        bands: impl TryInto<usize>,
        sample_bytes: impl TryInto<usize>,
    ) -> Option<Self> {
        let width = width.try_into().ok()?;
        let height = height.try_into().ok()?;
        let bands = bands.try_into().ok()?;
        let sample_bytes = sample_bytes.try_into().ok()?;
        let pixel_count = width.checked_mul(height)?;
        let row_bytes = width.checked_mul(sample_bytes)?;
        let plane_bytes = row_bytes.checked_mul(height)?;
        let total_bytes = plane_bytes.checked_mul(bands)?;
        if total_bytes == 0 || isize::try_from(total_bytes).is_err() {
            return None;
        }
        Some(Self {
            width,
            height,
            bands,
            sample_bytes,
            pixel_count,
            row_bytes,
            plane_bytes,
            total_bytes,
        })
    }

    pub const fn width(self) -> usize {
        self.width
    }
    pub const fn height(self) -> usize {
        self.height
    }
    pub const fn bands(self) -> usize {
        self.bands
    }
    pub const fn sample_bytes(self) -> usize {
        self.sample_bytes
    }
    /// Number of spatial pixels, independent of the band count.
    pub const fn pixel_count(self) -> usize {
        self.pixel_count
    }
    /// Bytes in one row of one band.
    pub const fn row_bytes(self) -> usize {
        self.row_bytes
    }
    pub const fn plane_bytes(self) -> usize {
        self.plane_bytes
    }
    pub const fn total_bytes(self) -> usize {
        self.total_bytes
    }

    /// Byte range of one zero-based band.
    pub fn plane_span(self, band: usize) -> Option<Range<usize>> {
        if band >= self.bands {
            return None;
        }
        // The full product was checked at construction.
        let start = band * self.plane_bytes;
        Some(start..start + self.plane_bytes)
    }

    /// Byte range for one row relative to a fully contained window.
    /// Adjacent window rows may have gaps in the source.
    pub fn window_row_span(
        self,
        band: usize,
        window: &PixelWindow,
        row: usize,
    ) -> Option<Range<usize>> {
        if usize::try_from(window.col_end()).ok()? > self.width
            || usize::try_from(window.row_end()).ok()? > self.height
            || row >= usize::try_from(window.height()).ok()?
        {
            return None;
        }
        let y = usize::try_from(window.row_start()).ok()?.checked_add(row)?;
        let offset = self.plane_span(band)?.start + y * self.row_bytes;
        let start = offset + usize::try_from(window.col_start()).ok()? * self.sample_bytes;
        let end = offset + usize::try_from(window.col_end()).ok()? * self.sample_bytes;
        Some(start..end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_and_unaddressable_sizes() {
        for zero in 0..4 {
            let mut dims = [1; 4];
            dims[zero] = 0;
            let [w, h, b, s] = dims;
            assert!(RasterLayout::try_new(w, h, b, s).is_none());
        }
        assert!(RasterLayout::try_new(-1, 1, 1, 1).is_none());
        assert!(RasterLayout::try_new(u128::MAX, 1, 1, 1).is_none());
        let max = usize::MAX;
        for [w, h, b, s] in [
            [max, 2, 1, 1],
            [max, 1, 1, 2],
            [max / 2, 2, 1, 2],
            [1, 2, max, 1],
            [max, 1, 1, 1],
        ] {
            assert!(RasterLayout::try_new(w, h, b, s).is_none());
        }
        assert!(RasterLayout::try_new(isize::MAX, 1, 1, 1).is_some());
    }

    #[test]
    fn planar_window_spans_are_bounded_and_strided() {
        let l = RasterLayout::try_new(5u64, 4u32, 3u16, 2usize).unwrap();
        assert_eq!(
            (l.width(), l.height(), l.bands(), l.sample_bytes()),
            (5, 4, 3, 2)
        );
        assert_eq!(
            (
                l.pixel_count(),
                l.row_bytes(),
                l.plane_bytes(),
                l.total_bytes()
            ),
            (20, 10, 40, 120)
        );
        assert_eq!(l.plane_span(2), Some(80..120));
        assert_eq!(l.plane_span(usize::MAX), None);
        let w = PixelWindow::new(2..5, 2..4).unwrap();
        assert_eq!(l.window_row_span(2, &w, 0), Some(104..110));
        assert_eq!(l.window_row_span(2, &w, 1), Some(114..120));
        assert_eq!(l.window_row_span(2, &w, 2), None);
        assert_eq!(l.window_row_span(2, &w, usize::MAX), None);
        assert_eq!(l.window_row_span(3, &w, 0), None);
        for outside in [PixelWindow::new(0..6, 0..1), PixelWindow::new(0..1, 0..5)] {
            assert_eq!(l.window_row_span(0, &outside.unwrap(), 0), None);
        }
    }
}
