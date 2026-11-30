//! TMS zoom-level and raster edge-bounds helpers shared by `crs` and `rpc`.

pub(crate) const CELL0_MERC: f64 = 156_543.033_928_040_97;
pub(crate) const MAX_Z_MERC: u8 = 24;
pub(crate) const CELL0_CRS84: f64 = 180.0 / 256.0;
pub(crate) const MAX_Z_CRS84: u8 = 23;

/// Bounding-box accumulator for sampling raster edges and polylines in a target CRS.
///
/// Tracks the accumulated `[min_x, min_y, max_x, max_y]` extent, whether every sampled
/// point projected to finite coordinates (`all_ok`), and whether consecutive finite samples
/// along any edge jumped by more than `jump_threshold` in `x` (`crosses_seam`, e.g. `180.0`
/// for geographic degrees or `ORIGIN_SHIFT` for Web Mercator metres).
#[derive(Debug, Clone, Copy)]
pub struct EdgeBoundsAcc {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
    pub all_ok: bool,
    pub crosses_seam: bool,
    jump_threshold: f64,
}

impl EdgeBoundsAcc {
    #[inline]
    pub fn new(jump_threshold: f64) -> Self {
        Self {
            min_x: f64::INFINITY,
            min_y: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            max_y: f64::NEG_INFINITY,
            all_ok: true,
            crosses_seam: false,
            jump_threshold,
        }
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min_x.is_finite()
            && self.min_y.is_finite()
            && self.max_x.is_finite()
            && self.max_y.is_finite()
    }

    #[inline]
    pub fn bounds(&self) -> [f64; 4] {
        [self.min_x, self.min_y, self.max_x, self.max_y]
    }

    /// Accumulate a single projected point without seam-jump tracking.
    #[inline]
    pub fn push_point(&mut self, pt: Option<(f64, f64)>) {
        if let Some((x, y)) = pt
            && x.is_finite()
            && y.is_finite()
        {
            self.min_x = self.min_x.min(x);
            self.max_x = self.max_x.max(x);
            self.min_y = self.min_y.min(y);
            self.max_y = self.max_y.max(y);
        } else {
            self.all_ok = false;
        }
    }

    /// Walk a sequence of `(col, row)` points, resetting seam-jump tracking at the start of the
    /// sequence and flagging `crosses_seam` whenever consecutive finite `x` samples jump by more
    /// than `jump_threshold`.
    #[inline]
    pub fn walk_polyline<I, F>(&mut self, pts: I, mut project: F)
    where
        I: IntoIterator<Item = (f64, f64)>,
        F: FnMut(f64, f64) -> Option<(f64, f64)>,
    {
        let mut prev_x: Option<f64> = None;
        for (col, row) in pts {
            if let Some((x, y)) = project(col, row)
                && x.is_finite()
                && y.is_finite()
            {
                if let Some(px) = prev_x
                    && (x - px).abs() > self.jump_threshold
                {
                    self.crosses_seam = true;
                }
                prev_x = Some(x);
                self.min_x = self.min_x.min(x);
                self.max_x = self.max_x.max(x);
                self.min_y = self.min_y.min(y);
                self.max_y = self.max_y.max(y);
            } else {
                self.all_ok = false;
            }
        }
    }

    /// Walk all four edges of `[0..width] × [0..height]` with `steps` segments per edge.
    pub fn walk_edges<F>(&mut self, width: f64, height: f64, steps: usize, mut project: F)
    where
        F: FnMut(f64, f64) -> Option<(f64, f64)>,
    {
        let denom = steps.max(1) as f64;
        for edge in 0..4 {
            self.walk_polyline(
                (0..=steps).map(|i| {
                    let t = (i as f64) / denom;
                    match edge {
                        0 => (t * width, 0.0),
                        1 => (t * width, height),
                        2 => (0.0, t * height),
                        _ => (width, t * height),
                    }
                }),
                &mut project,
            );
        }
    }
}

/// Walk all four edges of a `[0..width] × [0..height]` raster with `steps` segments per edge,
/// projecting each sample via `project` and flagging `x` jumps exceeding `jump_threshold`.
pub fn walk_edge_bounds<F>(
    width: f64,
    height: f64,
    steps: usize,
    jump_threshold: f64,
    project: F,
) -> EdgeBoundsAcc
where
    F: FnMut(f64, f64) -> Option<(f64, f64)>,
{
    let mut acc = EdgeBoundsAcc::new(jump_threshold);
    acc.walk_edges(width, height, steps, project);
    acc
}

/// Compute `(res, warp_w, warp_h)` from an edge-walk accumulator and diagonal corners `(ul, lr)`.
/// Returns `None` if edge sampling failed, crossed a seam, or produced a degenerate diagonal.
#[inline]
pub(crate) fn warped_diagonal_res(
    acc: &EdgeBoundsAcc,
    ul: Option<(f64, f64)>,
    lr: Option<(f64, f64)>,
    wf: f64,
    hf: f64,
    half_world: f64,
    min_diag: f64,
) -> Option<(f64, f64, f64)> {
    if !acc.all_ok || acc.crosses_seam {
        return None;
    }
    let ((ux, uy), (lx, ly)) = (ul?, lr?);
    let diag = (lx - ux).hypot(ly - uy);
    if (lx - ux).abs() >= half_world || diag <= min_diag {
        return None;
    }
    let res = diag / wf.hypot(hf);
    let ww = ((acc.max_x - acc.min_x) / res + 0.5).floor().max(1.0);
    let wh = ((acc.max_y - acc.min_y) / res + 0.5).floor().max(1.0);
    Some((res, ww, wh))
}

/// Compute `(minzoom, maxzoom)` from a target resolution and warped dimensions.
#[inline]
pub(crate) fn zoom_range_from_res(
    res: f64,
    warp_w: f64,
    warp_h: f64,
    cell0: f64,
    max_z: u8,
) -> (u8, u8) {
    let ov_level = max_overview_level(warp_w, warp_h, 256.0);
    let maxzoom = zoom_for_res(res, cell0, max_z);
    let minzoom = zoom_for_res(res * f64::from(1u32 << ov_level), cell0, max_z).min(maxzoom);
    (minzoom, maxzoom)
}

/// Maximum virtual overview level whose smallest dimension stays above `minsize` pixels,
/// matching `rio_tiler.io.base.get_maximum_overview_level`.
#[inline]
pub(crate) fn max_overview_level(width: f64, height: f64, minsize: f64) -> u32 {
    let mut level = 0u32;
    while level < 30 && (width.min(height) / f64::from(1u32 << level)).floor() > minsize {
        level += 1;
    }
    level
}

/// Closest TMS zoom level for a target pixel resolution `res` in TMS units, matching
/// GDAL's COG driver and `morecantile.TileMatrixSet.zoom_for_res(..., zoom_level_strategy="auto")`.
#[inline]
pub(crate) fn zoom_for_res(res: f64, cell0: f64, max_z: u8) -> u8 {
    if !res.is_finite() || res <= 0.0 {
        return max_z;
    }
    let cell = |z: u8| cell0 / (1u64 << z) as f64;
    let mut zoom = 0u8;
    for z in 0..=max_z {
        zoom = z;
        let cz = cell(z);
        if res > cz || (res - cz).abs() / cz <= 1e-8 {
            break;
        }
    }
    let cz = cell(zoom);
    if zoom > 0 && (res - cz).abs() / cz > 1e-8 && (cell(zoom - 1) / res) < (res / cz) {
        zoom -= 1;
    }
    zoom
}
