//! Pixel-grid polygon, line, and point burning with sub-cell coverage counting
//! (GDAL all-touched rule on a `scale` x `scale` sub-grid).
//!
//! Coverage counts produced by [`shape_cover_counts`] can be normalized by `scale * scale`
//! and passed to [`cogzilla_zonal::compute_weighted_step_band_stats`] for rio-tiler-style
//! coverage-weighted zonal statistics.

/// A ring in pixel coordinates: `x` to the right, `y` down, one unit per pixel.
pub type Ring = Vec<(f64, f64)>;

/// A shape on a pixel grid: its polygons (each an outer ring, then its holes), its lines
/// and its points.
#[derive(Debug, Default)]
pub struct GridShape {
    /// Polygons, each represented as `[outer_ring, hole_1, ...]`.
    pub polygons: Vec<Vec<Ring>>,
    /// Polylines in pixel coordinates.
    pub lines: Vec<Ring>,
    /// Point locations in pixel coordinates.
    pub points: Vec<(f64, f64)>,
}

#[cfg(test)]
fn cover_counts(
    polygons: &[Vec<Ring>],
    width: usize,
    height: usize,
    scale: usize,
) -> Result<Vec<u32>, String> {
    shape_cover_counts(&GridShape { polygons: polygons.to_vec(), ..Default::default() }, width, height, scale)
}

/// For every pixel of a `width` x `height` grid, how many of its `scale` x `scale`
/// sub-cells the shape touches.
pub fn shape_cover_counts(
    shape: &GridShape,
    width: usize,
    height: usize,
    scale: usize,
) -> Result<Vec<u32>, String> {
    let polygons = &shape.polygons;
    let scale = scale.max(1);
    match (scale as u64).checked_mul(scale as u64) {
        Some(sq) if sq <= u32::MAX as u64 => {}
        _ => return Err("cover_scale squared exceeds u32::MAX".to_string()),
    }
    let fw = width
        .checked_mul(scale)
        .ok_or_else(|| "grid width * cover_scale overflows usize".to_string())?;
    let fh = height
        .checked_mul(scale)
        .ok_or_else(|| "grid height * cover_scale overflows usize".to_string())?;
    let n_pixels = width
        .checked_mul(height)
        .ok_or_else(|| "grid width * height overflows usize".to_string())?;
    let mut counts = Vec::new();
    counts
        .try_reserve_exact(n_pixels)
        .map_err(|e| format!("failed to allocate cover counts buffer for {n_pixels} pixels: {e}"))?;
    counts.resize(n_pixels, 0);
    if fw == 0 || fh == 0 {
        return Ok(counts);
    }
    let too_much = || {
        "the polygon has too many vertices for this size and cover_scale; simplify it, or lower cover_scale".to_string()
    };
    let segments: u64 = polygons.iter().flatten().map(|ring| ring.len() as u64).sum::<u64>()
        + shape.lines.iter().map(|line| line.len() as u64).sum::<u64>();
    if segments.saturating_mul(fh as u64) > MAX_ROW_CHECKS {
        return Err(too_much());
    }
    let s = scale as f64;
    let fine: Vec<Vec<Ring>> = polygons
        .iter()
        .map(|rings| {
            rings
                .iter()
                .map(|ring| {
                    let mut ring: Ring = ring.iter().map(|&(x, y)| (x * s, y * s)).collect();
                    if ring.len() > 1 && ring.first() != ring.last() {
                        ring.push(ring[0]);
                    }
                    ring
                })
                .filter(|ring| ring.len() >= 2)
                .collect()
        })
        .collect();
    let fine_lines: Vec<Ring> = shape
        .lines
        .iter()
        .map(|line| line.iter().map(|&(x, y)| (x * s, y * s)).collect())
        .collect();

    let mut burned = shape.points.len() as u64;
    for ring in fine.iter().flatten().chain(&fine_lines) {
        for pair in ring.windows(2) {
            let across = pair[0].0.clamp(0.0, fw as f64) - pair[1].0.clamp(0.0, fw as f64);
            let down = pair[0].1.clamp(0.0, fh as f64) - pair[1].1.clamp(0.0, fh as f64);
            let cells = across.abs() + 2.0 * down.abs() + 2.0;
            burned = burned.saturating_add(if cells.is_finite() { cells as u64 } else { 0 });
        }
    }
    if burned > MAX_EDGE_CELLS {
        return Err(too_much());
    }

    let mut edge_cells: Vec<(u32, u32)> = Vec::new();
    for ring in fine.iter().flatten().chain(&fine_lines) {
        for pair in ring.windows(2) {
            cogzilla_zonal::visit_segment_cells(
                (0..fw, 0..fh),
                pair[0],
                pair[1],
                cogzilla_zonal::SegmentBoundary::AllTouched,
                |col, row, _, _| edge_cells.push((row as u32, col as u32)),
            );
        }
    }
    for &(x, y) in &shape.points {
        let (col, row) = ((x * s).floor(), (y * s).floor());
        if (0.0..fw as f64).contains(&col) && (0.0..fh as f64).contains(&row) {
            edge_cells.push((row as u32, col as u32));
        }
    }
    edge_cells.sort_unstable();
    edge_cells.dedup();

    let mut next_edge = 0usize;
    let mut crossings: Vec<i64> = Vec::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for row in 0..fh {
        let dy = row as f64 + 0.5;
        spans.clear();
        for rings in &fine {
            crossings.clear();
            for ring in rings {
                for pair in ring.windows(2) {
                    let ((mut x1, mut y1), (mut x2, mut y2)) = (pair[0], pair[1]);
                    if (y1 < dy && y2 < dy) || (y1 > dy && y2 > dy) || y1 == y2 {
                        continue;
                    }
                    if y1 > y2 {
                        std::mem::swap(&mut x1, &mut x2);
                        std::mem::swap(&mut y1, &mut y2);
                    }
                    if dy < y2 && dy >= y1 {
                        let x = (dy - y1) * (x2 - x1) / (y2 - y1) + x1;
                        crossings.push((x + 0.5).floor() as i64);
                    }
                }
            }
            crossings.sort_unstable();
            for pair in crossings.chunks_exact(2) {
                let (a, b) = (pair[0].max(0), (pair[1] - 1).min(fw as i64 - 1));
                if a <= b {
                    spans.push((a as usize, b as usize));
                }
            }
        }
        if fine.len() > 1 {
            spans.sort_unstable();
            let mut kept = 0;
            for i in 1..spans.len() {
                if spans[i].0 <= spans[kept].1 {
                    spans[kept].1 = spans[kept].1.max(spans[i].1);
                } else {
                    kept += 1;
                    spans[kept] = spans[i];
                }
            }
            spans.truncate((kept + 1).min(spans.len()));
        }
        let out_row = (row / scale) * width;
        for &(a, b) in &spans {
            let (first, last) = (a / scale, b / scale);
            if first == last {
                counts[out_row + first] += (b - a + 1) as u32;
                continue;
            }
            counts[out_row + first] += (first * scale + scale - a) as u32;
            counts[out_row + last] += (b - last * scale + 1) as u32;
            for count in &mut counts[out_row + first + 1..out_row + last] {
                *count += scale as u32;
            }
        }
        while next_edge < edge_cells.len() && edge_cells[next_edge].0 as usize == row {
            let x = edge_cells[next_edge].1 as usize;
            let at = spans.partition_point(|&(_, b)| b < x);
            if spans.get(at).is_none_or(|&(a, _)| x < a) {
                counts[out_row + x / scale] += 1;
            }
            next_edge += 1;
        }
    }
    Ok(counts)
}

const MAX_EDGE_CELLS: u64 = 16_000_000;
const MAX_ROW_CHECKS: u64 = 1_000_000_000;

#[cfg_attr(not(feature = "server-compat"), allow(unused_imports, dead_code, unreachable_pub))]
mod compat {
    use serde_json::Value;

    /// The bins of a histogram: numpy's `bins` argument.
    #[derive(Debug, Clone, PartialEq)]
    pub enum Bins {
        Count(usize),
        Edges(Vec<f64>),
    }

    impl Default for Bins {
        fn default() -> Self {
            Self::Count(10)
        }
    }

    /// TiTiler's statistics and histogram options.
    #[derive(Debug, Clone)]
    pub struct StatsOptions {
        pub categorical: bool,
        pub categories: Vec<f64>,
        pub percentiles: Vec<i64>,
        pub bins: Bins,
        pub range: Option<(f64, f64)>,
    }

    impl Default for StatsOptions {
        fn default() -> Self {
            Self {
                categorical: false,
                categories: Vec::new(),
                percentiles: vec![2, 98],
                bins: Bins::Count(10),
                range: None,
            }
        }
    }

    impl StatsOptions {
        /// Convert into the canonical [`cogzilla_zonal::StatsOptions`].
        pub fn to_zonal_options(&self) -> cogzilla_zonal::StatsOptions {
            let (histogram_bins, histogram_edges) = match &self.bins {
                Bins::Count(n) => (*n, None),
                Bins::Edges(e) => (10, Some(e.clone())),
            };
            cogzilla_zonal::StatsOptions {
                categorical: self.categorical,
                categories: (!self.categories.is_empty()).then(|| self.categories.clone()),
                percentiles: self.percentiles.iter().map(|&p| p as f64).collect(),
                histogram_bins,
                histogram_edges,
                histogram_range: self.range,
                ..cogzilla_zonal::StatsOptions::default()
            }
        }
    }

    /// Compute rio-tiler-parity coverage-weighted band statistics via
    /// [`cogzilla_zonal::compute_weighted_step_band_stats`].
    pub fn band_statistics(
        values: &[f64],
        coverage: &[f32],
        description: &str,
        opts: &StatsOptions,
    ) -> Value {
        cogzilla_zonal::compute_weighted_step_band_stats(
            values,
            coverage,
            description,
            &opts.to_zonal_options(),
        )
        .to_json()
    }
}

#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub use compat::{Bins, StatsOptions, band_statistics};
#[cfg(not(feature = "server-compat"))]
#[allow(unused_imports, dead_code, unreachable_pub)]
pub(crate) use compat::{Bins, StatsOptions, band_statistics};

#[cfg(test)]
mod tests;
