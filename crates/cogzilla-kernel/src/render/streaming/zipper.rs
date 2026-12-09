//! Synchronize independently arriving planar streams on one output row grid.

use super::{ScanlineError, check_dimensions};
use std::collections::VecDeque;

/// Input rows already have the output width. Half-height streams cover the same
/// vertical extent as the output, with samples at pixel centers.
/// Callers must select Native or Nearest2x for validity masks. The zipper
/// receives untyped planes and cannot identify mask streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerticalSampling {
    /// One input row per output row.
    Native,
    /// Repeat each half-height input row twice. Suitable for masks.
    Nearest2x,
    /// Interpolate half-height data at pixel centers. Requires at least half the tap weight to be valid.
    Bilinear2x,
}

impl VerticalSampling {
    fn height(self, height: usize) -> usize {
        match self {
            Self::Native => height,
            _ => height / 2,
        }
    }

    /// Number of output rows available after receiving this native prefix.
    fn available(self, received: usize, height: usize) -> usize {
        match self {
            Self::Native => received,
            Self::Nearest2x => received * 2,
            Self::Bilinear2x if received == height / 2 => height,
            Self::Bilinear2x => (received * 2).saturating_sub(1),
        }
    }

    fn taps(self, y: usize, height: usize) -> (usize, usize, f32) {
        let i = y / 2;
        match self {
            Self::Native => (y, y, 0.0),
            Self::Nearest2x => (i, i, 0.0),
            Self::Bilinear2x if y.is_multiple_of(2) => (i.saturating_sub(1), i, 0.75),
            Self::Bilinear2x => (i, (i + 1).min(height / 2 - 1), 0.25),
        }
    }
}

#[derive(Debug)]
struct Stream {
    sampling: VerticalSampling,
    received: usize,
    rows: VecDeque<Vec<f32>>,
}

/// Synchronized output. Each plane contains `rows * width` samples, in
/// constructor stream order (a mask IFD is an ordinary plane here).
#[derive(Debug)]
pub struct ZippedRowBatch {
    /// Zero-based output index of the first synchronized row.
    pub start_row: usize,
    /// Number of synchronized rows in each plane.
    pub rows: usize,
    /// Row-major output planes in constructor order.
    pub bands: Vec<Vec<f32>>,
}

/// Synchronizes independent band streams with bounded lookahead.
#[derive(Debug)]
pub struct RowZipper {
    width: usize,
    height: usize,
    streams: Vec<Stream>,
    emitted: usize,
    max_skew_rows: usize,
}

impl RowZipper {
    fn minimum_skew(height: usize, sampling: &[VerticalSampling]) -> usize {
        let half = sampling
            .iter()
            .filter(|&&s| s != VerticalSampling::Native)
            .count();
        let bilinear = sampling
            .iter()
            .filter(|&&s| s == VerticalSampling::Bilinear2x)
            .count();
        // The last bilinear input unlocks three rows (including the clamped edge).
        // Two such streams must bridge that entire gap; a native peer can meet
        // a single doubled stream halfway through its jump.
        if sampling.len() == 1 {
            0
        } else if height > 2 && bilinear >= 2 {
            3
        } else if half >= 2 || (height > 2 && bilinear > 0) {
            2
        } else {
            1
        }
    }

    /// Budget queued f32 samples across all streams, allowing at least the skew
    /// required to advance one row at a time on the supplied grids.
    pub fn with_byte_budget(
        width: usize,
        height: usize,
        sampling: &[VerticalSampling],
        bytes: usize,
    ) -> Result<Self, ScanlineError> {
        let row_bytes = width
            .saturating_mul(sampling.len())
            .saturating_mul(size_of::<f32>());
        let rows = bytes.checked_div(row_bytes).ok_or(ScanlineError::Layout)?;
        Self::new(
            width,
            height,
            sampling,
            rows.min(height).max(Self::minimum_skew(height, sampling)),
        )
    }

    /// Limit skew in ready-to-emit output rows. Bilinear interpolation also
    /// retains its two native taps. Doubled streams require an even height.
    /// Streams carry no band or mask identifiers. Callers must select
    /// [`VerticalSampling::Native`] or [`VerticalSampling::Nearest2x`] for masks.
    pub fn new(
        width: usize,
        height: usize,
        sampling: &[VerticalSampling],
        max_skew_rows: usize,
    ) -> Result<Self, ScanlineError> {
        check_dimensions(width, height)?;
        if sampling.is_empty()
            || (!height.is_multiple_of(2)
                && sampling.iter().any(|s| *s != VerticalSampling::Native))
        {
            return Err(ScanlineError::Layout);
        }
        if max_skew_rows < Self::minimum_skew(height, sampling) {
            return Err(ScanlineError::Skew);
        }
        let streams = sampling
            .iter()
            .map(|&sampling| Stream {
                sampling,
                received: 0,
                rows: VecDeque::new(),
            })
            .collect();
        Ok(Self {
            width,
            height,
            streams,
            emitted: 0,
            max_skew_rows,
        })
    }

    /// Validate a prospective push before allocating its converted samples.
    /// Returns the end of the synchronized output prefix.
    pub fn ready_after_push(&self, stream: usize, count: usize) -> Result<usize, ScanlineError> {
        let s = self.streams.get(stream).ok_or(ScanlineError::Layout)?;
        if count > s.sampling.height(self.height) - s.received {
            return Err(ScanlineError::Layout);
        }
        let mut ready = self.height;
        let mut furthest = 0;
        for (i, s) in self.streams.iter().enumerate() {
            let end = s.received + if i == stream { count } else { 0 };
            let available = s.sampling.available(end, self.height);
            ready = ready.min(available);
            furthest = furthest.max(available);
        }
        if furthest - ready > self.max_skew_rows {
            return Err(ScanlineError::Skew);
        }

        Ok(ready)
    }

    /// Append consecutive native rows. A skew error consumes no input, so
    /// the caller may advance another stream or retry with a shorter slice.
    pub fn push(
        &mut self,
        stream: usize,
        samples: &[f32],
    ) -> Result<ZippedRowBatch, ScanlineError> {
        if !samples.len().is_multiple_of(self.width) {
            return Err(ScanlineError::Layout);
        }
        let count = samples.len() / self.width;
        let ready = self.ready_after_push(stream, count)?;
        let rows = ready - self.emitted;
        let mut batch = ZippedRowBatch {
            start_row: self.emitted,
            rows,
            bands: (0..self.streams.len())
                .map(|_| Vec::with_capacity(rows * self.width))
                .collect(),
        };
        // Read this push directly while zipping. Copy only the suffix still
        // needed on the next call, even if a large batch catches a stream up.
        for (i, (s, band)) in self.streams.iter_mut().zip(&mut batch.bands).enumerate() {
            let first = s.received - s.rows.len();
            let row = |j: usize| -> &[f32] {
                if j < s.received {
                    &s.rows[j - first]
                } else {
                    let off = (j - s.received) * self.width;
                    &samples[off..off + self.width]
                }
            };
            for y in self.emitted..ready {
                let (lo, hi, t) = s.sampling.taps(y, self.height);
                if lo == hi {
                    band.extend_from_slice(row(lo));
                } else {
                    band.extend(row(lo).iter().zip(row(hi)).map(|(&a, &b)| {
                        if a.is_nan() || b.is_nan() {
                            if t >= 0.5 { b } else { a }
                        } else {
                            a * (1.0 - t) + b * t
                        }
                    }));
                }
            }
            let keep = if ready == self.height {
                s.sampling.height(self.height)
            } else {
                s.sampling.taps(ready, self.height).0
            };
            s.rows.drain(..(keep - first).min(s.rows.len()));
            if i == stream {
                let skip = keep.saturating_sub(s.received);
                s.rows.extend(
                    samples
                        .chunks_exact(self.width)
                        .skip(skip)
                        .map(<[f32]>::to_vec),
                );
                s.received += count;
            }
        }
        self.emitted = ready;
        Ok(batch)
    }

    /// Validate that all input rows arrived. Every ready row is emitted by [`Self::push`].
    pub fn finish(&self) -> Result<(), ScanlineError> {
        if self.emitted == self.height {
            Ok(())
        } else {
            Err(ScanlineError::Incomplete)
        }
    }
}
