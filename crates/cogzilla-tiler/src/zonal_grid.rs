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
            burn_line(pair[0], pair[1], fw as i64, fh as i64, &mut edge_cells);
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

fn burn_line(from: (f64, f64), to: (f64, f64), width: i64, height: i64, out: &mut Vec<(u32, u32)>) {
    let ((mut x, mut y), (mut x_end, mut y_end)) = (from, to);
    let (w, h) = (width as f64, height as f64);
    if (y < 0.0 && y_end < 0.0)
        || (y > h && y_end > h)
        || (x < 0.0 && x_end < 0.0)
        || (x > w && x_end > w)
    {
        return;
    }
    if x > x_end {
        std::mem::swap(&mut x, &mut x_end);
        std::mem::swap(&mut y, &mut y_end);
    }
    if x.floor() == x_end.floor() {
        if y_end < y {
            std::mem::swap(&mut y, &mut y_end);
        }
        let col = x_end.floor() as i64;
        if col < 0 || col >= width {
            return;
        }
        let (first, last) = ((y.floor() as i64).max(0), (y_end.floor() as i64).min(height - 1));
        out.extend((first..=last).map(|row| (row as u32, col as u32)));
        return;
    }
    if y.floor() == y_end.floor() {
        let row = y.floor() as i64;
        if row < 0 || row >= height {
            return;
        }
        let (first, last) = ((x.floor() as i64).max(0), (x_end.floor() as i64).min(width - 1));
        out.extend((first..=last).map(|col| (row as u32, col as u32)));
        return;
    }
    let slope = (y_end - y) / (x_end - x);
    if x_end > w {
        y_end -= (x_end - w) * slope;
        x_end = w;
    }
    if x < 0.0 {
        y += (0.0 - x) * slope;
        x = 0.0;
    }
    if y_end > y {
        if y < 0.0 {
            x += (0.0 - y) / slope;
            y = 0.0;
        }
        if y_end >= h {
            x_end += (y_end - h) / slope;
        }
    } else {
        if y >= h {
            x += (h - y) / slope;
            y = h;
        }
        if y_end < 0.0 {
            x_end -= y_end / slope;
        }
    }
    let mut budget = 4 * (width + height) + 64;
    while x >= 0.0 && x < x_end && budget > 0 {
        budget -= 1;
        let (col, row) = (x.floor() as i64, y.floor() as i64);
        if row >= 0 && row < height && col < width {
            out.push((row as u32, col as u32));
        }
        let mut step_x = (x + 1.0).floor() - x;
        let mut step_y = step_x * slope;
        if (y + step_y).floor() as i64 == row {
            // The next column, same row.
        } else if slope < 0.0 {
            step_y = (row as f64 - y).min(-0.000_000_001);
            step_x = step_y / slope;
        } else {
            step_y = ((row + 1) as f64 - y).max(0.000_000_001);
            step_x = step_y / slope;
        }
        x += step_x;
        y += step_y;
    }
}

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
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn grid(counts: &[u32], width: usize) -> Vec<String> {
        counts
            .chunks(width)
            .map(|row| row.iter().map(|c| if *c > 0 { '#' } else { '.' }).collect())
            .collect()
    }

    #[test]
    fn all_touched_takes_centres_and_edges() {
        let square = vec![vec![(1.2, 1.2), (3.6, 1.2), (3.6, 3.6), (1.2, 3.6), (1.2, 1.2)]];
        let mask = cover_counts(std::slice::from_ref(&square), 5, 5, 1).unwrap();
        assert_eq!(grid(&mask, 5), [".....", ".###.", ".###.", ".###.", "....."]);

        let sliver = vec![vec![(0.1, 0.1), (3.9, 2.2), (3.9, 2.3), (0.1, 0.2), (0.1, 0.1)]];
        let mask = cover_counts(std::slice::from_ref(&sliver), 4, 3, 1).unwrap();
        assert_eq!(grid(&mask, 4), ["##..", ".###", "...#"]);

        let holed = vec![
            vec![(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0)],
            vec![(1.6, 1.6), (4.4, 1.6), (4.4, 4.4), (1.6, 4.4), (1.6, 1.6)],
        ];
        let mask = cover_counts(std::slice::from_ref(&holed), 6, 6, 1).unwrap();
        assert_eq!(
            grid(&mask, 6),
            ["######", "######", "##..##", "##..##", "######", "######"]
        );
    }

    #[test]
    fn coverage_is_the_share_of_sub_cells() {
        let ring = vec![vec![(0.0, 0.0), (1.1, 0.0), (1.1, 1.0), (0.0, 1.0), (0.0, 0.0)]];
        let counts = cover_counts(std::slice::from_ref(&ring), 2, 1, 10).unwrap();
        assert_eq!(counts[0], 100);
        assert_eq!(counts[1], 20);
        let huge = vec![vec![(-1.0e9, -1.0e9), (2.0e9, -1.0e9), (0.0, 2.0e9), (-1.0e9, -1.0e9)]];
        assert_eq!(cover_counts(std::slice::from_ref(&huge), 2, 1, 10).unwrap(), [100, 100]);
        let far = vec![vec![(10.0, 10.0), (12.0, 10.0), (12.0, 12.0), (10.0, 10.0)]];
        assert!(cover_counts(std::slice::from_ref(&far), 2, 1, 10).unwrap().iter().all(|c| *c == 0));
        let comb: Vec<Ring> = (0..4096)
            .map(|i| vec![(0.0, i as f64), (64.0, i as f64), (64.0, i as f64 + 0.5), (0.0, i as f64)])
            .collect();
        assert!(cover_counts(std::slice::from_ref(&comb), 64, 64, 1).is_ok());
        assert!(cover_counts(std::slice::from_ref(&comb), 64, 64, 1000).is_err());
    }

    #[test]
    fn statistics_follow_rio_tiler() {
        let values: Vec<f64> = vec![1.0, 2.0, 2.0, 3.0, f64::NAN, 5.0, 6.0, 7.0, f64::NAN, 10.0];
        let coverage = vec![1f32; 10];
        let s = band_statistics(&values, &coverage, "red_b1", &StatsOptions::default());
        assert_eq!(s["min"], 1.0);
        assert_eq!(s["max"], 10.0);
        assert_eq!(s["mean"], 4.5);
        assert_eq!(s["count"], 8.0);
        assert_eq!(s["sum"], 36.0);
        assert_eq!(s["median"], 3.0);
        assert_eq!(s["majority"], 2.0);
        assert_eq!(s["minority"], 1.0);
        assert_eq!(s["unique"], 7.0);
        assert_eq!(s["valid_pixels"], 8.0);
        assert_eq!(s["masked_pixels"], 2.0);
        assert_eq!(s["valid_percent"], 80.0);
        assert_eq!(s["description"], "red_b1");
        assert_eq!(s["percentile_2"], 1.0);
        assert_eq!(s["percentile_98"], 10.0);
        assert_eq!(s["histogram"][0], json!([1, 2, 1, 0, 1, 1, 1, 0, 0, 1]));
        assert_eq!(s["histogram"][1][1], 1.9);
        assert_eq!(s["histogram"][1][10], 10.0);
        let std = s["std"].as_f64().unwrap();
        assert!((std - 8.25f64.sqrt()).abs() < 1e-12, "{std}");

        let s = band_statistics(&[1.0, 3.0], &[0.25, 0.75], "x", &StatsOptions::default());
        assert_eq!(s["mean"], 2.5);
        assert_eq!(s["count"], 1.0);
        assert_eq!(s["median"], 3.0);

        let opts = StatsOptions { categorical: true, categories: vec![2.0, 4.0], ..Default::default() };
        let s = band_statistics(&values, &coverage, "x", &opts);
        assert_eq!(s["histogram"], json!([[2, 0], [2, 4]]));
        let opts = StatsOptions { bins: Bins::Edges(vec![0.0, 2.0, 10.0]), ..Default::default() };
        assert_eq!(band_statistics(&values, &coverage, "x", &opts)["histogram"][0], json!([1, 7]));
        let opts = StatsOptions {
            bins: Bins::Count(2),
            range: Some((0.0, 4.0)),
            percentiles: vec![50],
            ..Default::default()
        };
        let s = band_statistics(&values, &coverage, "x", &opts);
        assert_eq!(s["histogram"], json!([[1, 3], [0.0, 2.0, 4.0]]));
        assert_eq!(s["percentile_50"], 3.0);
        assert!(s.get("percentile_2").is_none());

        let s = band_statistics(&[f64::NAN], &[1.0], "x", &StatsOptions::default());
        assert_eq!(s["min"], Value::Null);
        assert_eq!(s["valid_pixels"], 0.0);
        assert_eq!(s["histogram"][0], json!([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
    }

    #[test]
    fn short_lines_crossing_a_grid_edge_burn_both_cells() {
        for (a, b, w, h) in [((0.998, 0.5), (1.002, 0.5), 2, 1), ((0.5, 0.998), (0.5, 1.002), 1, 2)] {
            let shape = GridShape { lines: vec![vec![a, b]], ..Default::default() };
            assert_eq!(shape_cover_counts(&shape, w, h, 1).unwrap(), [1, 1]);
        }
    }

    #[test]
    fn lines_and_points_burn_the_cells_they_touch() {
        let shape = GridShape {
            polygons: vec![vec![vec![(3.2, 0.2), (4.8, 0.2), (4.8, 1.8), (3.2, 1.8), (3.2, 0.2)]]],
            lines: vec![vec![(0.2, 0.5), (2.8, 0.5)], vec![(3.5, 0.5), (4.5, 1.5)]],
            points: vec![(0.5, 2.5)],
        };
        let mask = shape_cover_counts(&shape, 5, 3, 1).unwrap();
        assert_eq!(grid(&mask, 5), ["#####", "...##", "#...."]);
        assert!(mask.iter().all(|c| *c <= 1));
        let counts = shape_cover_counts(
            &GridShape {
                lines: vec![vec![(0.0, 0.5), (1.95, 0.5)]],
                points: vec![(2.5, 0.5)],
                ..Default::default()
            },
            3,
            1,
            10,
        )
        .unwrap();
        assert_eq!(counts, [10, 10, 1]);
    }

    #[test]
    fn polygons_that_overlap_are_counted_once() {
        let square = |x: f64| vec![(x, 0.0), (x + 2.0, 0.0), (x + 2.0, 2.0), (x, 2.0), (x, 0.0)];
        let both = [vec![square(0.5)], vec![square(1.5)]];
        let counts = cover_counts(&both, 5, 2, 2).unwrap();
        assert_eq!(counts, [2, 4, 4, 4, 0, 2, 4, 4, 4, 0]);
        let one = [vec![square(0.5), square(1.5)]];
        assert_ne!(cover_counts(&one, 5, 2, 2).unwrap(), counts);
    }

    #[test]
    fn rejects_cover_scale_whose_square_overflows_u32() {
        let shape = GridShape::default();
        assert!(shape_cover_counts(&shape, 1, 1, 65_536).is_err());
    }
}
