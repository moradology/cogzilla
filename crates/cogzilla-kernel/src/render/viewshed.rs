//! R2 perimeter-ray viewshed over a square-cell elevation grid (#793).
//!
//! Rays run from the observer to every half-cell step along the grid perimeter, plus one along each
//! of the four axis directions. Each ray keeps a running maximum elevation slope (the local
//! horizon); the ray passing closest to a cell centre decides that cell: visible when its target
//! slope reaches the horizon built so far. Earth curvature and refraction lower every sample by
//! `s^2 * (1 - k) / (2 R)`.

/// Output value for a cell the observer cannot see.
pub const VIEWSHED_OCCLUDED: u8 = 0;
/// Output value for a visible cell.
pub const VIEWSHED_VISIBLE: u8 = 1;
/// Output value for nodata cells and cells beyond `max_distance_m`.
pub const VIEWSHED_NODATA: u8 = 255;

/// Viewshed inputs. Pixel coordinates put the centre of cell `(col, row)` at `(col, row)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewshedParams {
    pub observer_col: f32,
    pub observer_row: f32,
    /// Eye height above the ground (or above `observer_elevation_override`).
    pub observer_height_m: f32,
    /// Height above the ground of the target seen at every cell.
    pub target_height_m: f32,
    /// Cells whose centre lies farther than this ground distance are nodata.
    pub max_distance_m: f64,
    /// Ground size of one (square) cell.
    pub cell_size_m: f64,
    /// Earth radius for the curvature drop, e.g. `Ellipsoid::WGS84.gaussian_radius(lat)`.
    pub earth_radius_m: f64,
    /// Atmospheric refraction coefficient (`0.13` is the usual default; `1.0` disables curvature).
    pub refraction_k: f64,
    /// Ground elevation at the observer; required when the observer cell is nodata.
    pub observer_elevation_override: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ViewshedError {
    #[error("viewshed grid {width}x{height} does not match {len} elevation samples")]
    GridSize {
        width: usize,
        height: usize,
        len: usize,
    },
    #[error("observer pixel ({col}, {row}) lies outside the elevation grid")]
    ObserverOutside { col: f32, row: f32 },
    #[error("observer elevation is nodata; pass an explicit observer elevation")]
    ObserverNodata,
    #[error("invalid viewshed parameter: {0}")]
    InvalidParam(&'static str),
}

/// Elevation at a fractional pixel position: bilinear when all four neighbours are finite,
/// otherwise the nearest cell (NaN when that is nodata too).
fn sample(dem: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
    let (x0, y0) = (x.floor().max(0.0) as usize, y.floor().max(0.0) as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
    let q = [
        dem[y0 * w + x0],
        dem[y0 * w + x1],
        dem[y1 * w + x0],
        dem[y1 * w + x1],
    ];
    if q.iter().all(|v| v.is_finite()) {
        let top = q[0] + (q[1] - q[0]) * fx;
        let bot = q[2] + (q[3] - q[2]) * fx;
        top + (bot - top) * fy
    } else {
        let (cx, cy) = (
            (x.round() as usize).min(w - 1),
            (y.round() as usize).min(h - 1),
        );
        dem[cy * w + cx]
    }
}

/// Ground elevation at the fractional observer position: bilinear over the cells around it when
/// they are all finite, otherwise the nearest finite one; `None` when every one is nodata. Only
/// cells with a non-zero bilinear weight count, so an observer on a cell centre uses that cell.
fn observer_ground(dem: &[f32], w: usize, h: usize, x: f64, y: f64) -> Option<f32> {
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (fx, fy) = (x - x0 as f64, y - y0 as f64);
    let x1 = if fx > 0.0 { (x0 + 1).min(w - 1) } else { x0 };
    let y1 = if fy > 0.0 { (y0 + 1).min(h - 1) } else { y0 };
    let corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)];
    let z = corners.map(|(c, r)| f64::from(dem[r * w + c]));
    if z.iter().all(|v| v.is_finite()) {
        let top = z[0] + (z[1] - z[0]) * fx;
        let bot = z[2] + (z[3] - z[2]) * fx;
        return Some((top + (bot - top) * fy) as f32);
    }
    corners
        .iter()
        .zip(z)
        .filter(|(_, v)| v.is_finite())
        .min_by(|((ac, ar), _), ((bc, br), _)| {
            let d = |c: usize, r: usize| (c as f64 - x).hypot(r as f64 - y);
            d(*ac, *ar).total_cmp(&d(*bc, *br))
        })
        .map(|(_, v)| v as f32)
}

/// Run the R2 viewshed over a row-major `width * height` elevation grid (NaN = nodata).
///
/// Returns one byte per cell: [`VIEWSHED_VISIBLE`], [`VIEWSHED_OCCLUDED`], or
/// [`VIEWSHED_NODATA`] for nodata cells and cells beyond `max_distance_m`. Nodata cells are
/// transparent: they neither raise the horizon nor hide what lies behind them.
pub fn compute_viewshed(
    dem: &[f32],
    width: usize,
    height: usize,
    p: &ViewshedParams,
) -> Result<Vec<u8>, ViewshedError> {
    run_viewshed(dem, width, height, p, None)
}

/// [`compute_viewshed`], optionally recording for every cell the perimeter target of the ray that
/// decided it (for tests).
fn run_viewshed(
    dem: &[f32],
    width: usize,
    height: usize,
    p: &ViewshedParams,
    mut owner: Option<&mut Vec<(f64, f64)>>,
) -> Result<Vec<u8>, ViewshedError> {
    if width == 0 || height == 0 || dem.len() != width * height {
        return Err(ViewshedError::GridSize {
            width,
            height,
            len: dem.len(),
        });
    }
    if !(p.cell_size_m.is_finite() && p.cell_size_m > 0.0) {
        return Err(ViewshedError::InvalidParam("cell_size_m must be > 0"));
    }
    if !(p.earth_radius_m.is_finite() && p.earth_radius_m > 0.0 && p.refraction_k.is_finite()) {
        return Err(ViewshedError::InvalidParam(
            "earth radius and refraction must be finite",
        ));
    }
    if !(p.max_distance_m >= 0.0
        && p.observer_height_m.is_finite()
        && p.target_height_m.is_finite())
    {
        return Err(ViewshedError::InvalidParam(
            "heights and max distance must be finite",
        ));
    }
    let (ox, oy) = (f64::from(p.observer_col), f64::from(p.observer_row));
    let (oc, or) = (ox.round(), oy.round());
    if !(oc >= 0.0 && or >= 0.0 && oc < width as f64 && or < height as f64) {
        return Err(ViewshedError::ObserverOutside {
            col: p.observer_col,
            row: p.observer_row,
        });
    }
    // The observer may sit between cell centres (e.g. the middle of an even grid): interpolate
    // rather than read the rounded cell, which would bias the eye height on slopes.
    let ground = match p.observer_elevation_override {
        Some(z) if z.is_finite() => z,
        Some(_) => {
            return Err(ViewshedError::InvalidParam(
                "observer elevation must be finite",
            ));
        }
        None => observer_ground(dem, width, height, ox.max(0.0), oy.max(0.0))
            .ok_or(ViewshedError::ObserverNodata)?,
    };
    let eye = f64::from(ground) + f64::from(p.observer_height_m);
    let cell = p.cell_size_m;
    let max_d = p.max_distance_m;
    let curv = (1.0 - p.refraction_k) / (2.0 * p.earth_radius_m);
    let slope = |z: f64, s: f64| (z - s * s * curv - eye) / s;

    let mut out: Vec<u8> = (0..width * height)
        .map(|i| {
            let (dx, dy) = ((i % width) as f64 - ox, (i / width) as f64 - oy);
            // Compare in cell-size units. Multiplying a rounded cell size back by
            // the pixel radius can overshoot even in f64 (e.g. 1000 / 7.5 * 7.5).
            let distance_px = dx.hypot(dy);
            if !dem[i].is_finite() || (distance_px > 0.0 && cell > max_d / distance_px) {
                VIEWSHED_NODATA
            } else {
                VIEWSHED_OCCLUDED
            }
        })
        .collect();
    let obs_idx = or as usize * width + oc as usize;
    if out[obs_idx] != VIEWSHED_NODATA {
        out[obs_idx] = VIEWSHED_VISIBLE;
    }
    let mut closest = vec![f64::INFINITY; width * height];
    if let Some(o) = owner.as_deref_mut() {
        *o = vec![(f64::NAN, f64::NAN); width * height];
    }

    // March one ray towards `(tx, ty)` over its `(x, y, ground distance)` samples, which must be
    // ordered by increasing distance from the observer.
    let mut march = |(tx, ty): (f64, f64), samples: &mut dyn Iterator<Item = (f64, f64, f64)>| {
        let (rx, ry) = (tx - ox, ty - oy);
        let ray_len = rx.hypot(ry);
        let mut horizon = f64::NEG_INFINITY;
        for (x, y, s) in samples {
            if s > max_d + cell {
                break;
            }
            // The ray passing closest to a cell centre decides it: test that centre against the
            // horizon built so far.
            let (cx, cy) = (x.round() as usize, y.round() as usize);
            let idx = cy * width + cx;
            let miss = ((cx as f64 - ox) * ry - (cy as f64 - oy) * rx).abs() / ray_len;
            if out[idx] != VIEWSHED_NODATA && miss < closest[idx] {
                closest[idx] = miss;
                if let Some(o) = owner.as_deref_mut() {
                    o[idx] = (tx, ty);
                }
                let sc = (cx as f64 - ox).hypot(cy as f64 - oy) * cell;
                let target = f64::from(dem[idx]) + f64::from(p.target_height_m);
                if sc > 0.0 {
                    out[idx] = if slope(target, sc) >= horizon - 1e-12 {
                        VIEWSHED_VISIBLE
                    } else {
                        VIEWSHED_OCCLUDED
                    };
                }
            }
            let z = sample(dem, width, height, x, y);
            if z.is_finite() {
                horizon = horizon.max(slope(f64::from(z), s));
            }
        }
    };

    let (wl, hl) = ((width - 1) as f64, (height - 1) as f64);

    // The four axis-aligned rays are sampled at every whole cell coordinate they cross, where the
    // profile along the ray has its breakpoints. Equal steps from a fractional observer would land
    // between those coordinates and step over ridge peaks. The fixed coordinate is clamped to the
    // grid for an observer in the outer half of an edge cell.
    let (x, y) = (ox.max(0.0), oy.max(0.0));
    let along_x = |xi: usize| (xi as f64, y, (xi as f64 - ox).abs() * cell);
    let along_y = |yi: usize| (x, yi as f64, (yi as f64 - oy).abs() * cell);
    // The first whole coordinate after the observer, and the end of those before it.
    let after = |v: f64| (v.floor() + 1.0).max(0.0) as usize;
    let before = |v: f64, len: usize| (v.ceil().max(0.0) as usize).min(len);
    march((wl, oy), &mut (after(ox)..width).map(along_x));
    march((0.0, oy), &mut (0..before(ox, width)).rev().map(along_x));
    march((ox, hl), &mut (after(oy)..height).map(along_y));
    march((ox, 0.0), &mut (0..before(oy, height)).rev().map(along_y));

    // All other rays end every half cell along the perimeter, so the closest ray passes within a
    // quarter cell of every centre. Rays are ranked per cell by the exact perpendicular distance
    // from the cell centre to the ray line, not by the distance to the discrete step sample.
    let perimeter = (0..=2 * (width - 1))
        .flat_map(|c| [(c as f64 / 2.0, 0.0), (c as f64 / 2.0, hl)])
        .chain((1..2 * (height - 1)).flat_map(|r| [(0.0, r as f64 / 2.0), (wl, r as f64 / 2.0)]));
    for (tx, ty) in perimeter {
        let (rx, ry) = (tx - ox, ty - oy);
        if rx == 0.0 || ry == 0.0 {
            continue;
        }
        let n = rx.abs().max(ry.abs()).ceil() as usize;
        let ray_len = rx.hypot(ry);
        march(
            (tx, ty),
            &mut (1..=n).map(|i| {
                let t = i as f64 / n as f64;
                (ox + rx * t, oy + ry * t, ray_len * t * cell)
            }),
        );
    }
    Ok(out)
}

#[cfg(test)]
#[path = "viewshed/tests.rs"]
mod tests;
