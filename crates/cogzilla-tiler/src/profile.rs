//! Geodesic transect discretization and overview/multiscale resolution selection.
//!
//! Pairs with the sparse Morton block-grouped coordinate sampler in `point_batch` and
//! exact WGS84 ellipsoidal geodesic direct/inverse math in `cogzilla_proj::geodesic`.

use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_proj::{
    CrsModel, geodesic_direct, geodesic_inverse, normalize_geographic_lon, unwrap_lon_near,
};
use cogzilla_raster::Affine2D;
#[cfg(feature = "zarr")]
use cogzilla_zarr::{MultiscaleLevel, MultiscalePyramid, ZarrGeo, ZarrHierarchy};

use crate::error::TilerError;

use super::point_batch::normalize_batch_coords;

pub const DEFAULT_PROFILE_SAMPLES: usize = 256;
pub const MIN_PROFILE_SAMPLES: usize = 2;
pub const MAX_PROFILE_SAMPLES_PARAM: usize = 4_096;
pub const MAX_PROFILE_OUTPUT_SAMPLES: usize = 10_000;
pub const MAX_PROFILE_INPUT_VERTICES: usize = 10_000;

/// Requested transect sampling strategy for `POST /*/profile`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProfileSampling {
    FixedSamples(usize),
    StepMeters(f64),
    NativeGrid,
}

impl Default for ProfileSampling {
    fn default() -> Self {
        Self::FixedSamples(DEFAULT_PROFILE_SAMPLES)
    }
}

/// Validated query options controlling `POST /*/profile`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfileParams {
    pub sampling: ProfileSampling,
    pub resample: ResampleMode,
}

impl Default for ProfileParams {
    fn default() -> Self {
        Self {
            sampling: ProfileSampling::default(),
            resample: ResampleMode::Bilinear,
        }
    }
}

/// Discretized WGS84 transect ready for batch raster sampling.
#[derive(Debug, Clone)]
pub struct DiscretizedProfile {
    pub length_m: f64,
    pub distances_m: Vec<f64>,
    pub lonlat_pts: Vec<(f64, f64)>,
    pub part_breaks: Option<Vec<usize>>,
}

impl DiscretizedProfile {
    /// Average ground spacing `ds_m` between adjacent samples, used to select COG overviews
    /// or Zarr multiscale levels without fetching unnecessary full-resolution blocks.
    pub fn avg_step_m(&self) -> f64 {
        if self.lonlat_pts.len() > 1 && self.length_m > 0.0 {
            self.length_m / ((self.lonlat_pts.len() - 1) as f64)
        } else {
            0.0
        }
    }
}

/// Normalize every line vertex into WGS84 `(lon, lat)` honoring `coord_crs`.
pub fn normalize_profile_parts(
    parts: &[Vec<[f64; 2]>],
    coord_crs: Option<&CrsModel>,
) -> Result<Vec<Vec<(f64, f64)>>, TilerError> {
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let norm = normalize_batch_coords(part, coord_crs, MAX_PROFILE_INPUT_VERTICES)?;
        out.push(norm);
    }
    Ok(out)
}

struct SegInfo {
    lon1: f64,
    lat1: f64,
    azi1_deg: f64,
    len_m: f64,
    cum_start: f64,
    cum_end: f64,
}

struct PartGeom {
    segs: Vec<SegInfo>,
    last_pt: (f64, f64),
    length_m: f64,
}

fn build_part_geom(verts: &[(f64, f64)]) -> PartGeom {
    let mut segs = Vec::with_capacity(verts.len().saturating_sub(1));
    let mut cum = 0.0;
    for w in verts.windows(2) {
        let (lon1, lat1) = w[0];
        let (lon2, lat2) = w[1];
        let inv = geodesic_inverse(lon1, lat1, lon2, lat2);
        let seg_len = if inv.distance_m.is_finite() {
            inv.distance_m.max(0.0)
        } else {
            0.0
        };
        segs.push(SegInfo {
            lon1,
            lat1,
            azi1_deg: inv.azi1_deg,
            len_m: seg_len,
            cum_start: cum,
            cum_end: cum + seg_len,
        });
        cum += seg_len;
    }
    PartGeom {
        segs,
        last_pt: *verts.last().unwrap_or(&(0.0, 0.0)),
        length_m: cum,
    }
}

fn sample_part_at_dist(part: &PartGeom, dist_m: f64) -> (f64, f64) {
    if part.segs.is_empty() || part.length_m <= 0.0 || dist_m >= part.length_m - 1e-9 {
        return part.last_pt;
    }
    let s = dist_m.max(0.0);
    // Binary search the segment containing s.
    let idx = part
        .segs
        .partition_point(|seg| seg.cum_end < s)
        .min(part.segs.len() - 1);
    let seg = &part.segs[idx];
    let local_s = (s - seg.cum_start).clamp(0.0, seg.len_m);
    if local_s <= 1e-12 {
        return (seg.lon1, seg.lat1);
    }
    let dir = geodesic_direct(seg.lon1, seg.lat1, seg.azi1_deg, local_s);
    (dir.lon_deg, dir.lat_deg)
}

/// Discretize normalized WGS84 polyline parts by `samples=` or `step_m=` using exact WGS84
/// ellipsoidal geodesic direct/inverse arcs.
pub fn discretize_geodesic_profile(
    parts_lonlat: &[Vec<(f64, f64)>],
    is_multi: bool,
    sampling: &ProfileSampling,
    max_output_samples: usize,
) -> Result<DiscretizedProfile, TilerError> {
    let part_geoms: Vec<PartGeom> = parts_lonlat.iter().map(|v| build_part_geom(v)).collect();
    let total_length_m: f64 = part_geoms.iter().map(|p| p.length_m).sum();
    if total_length_m <= 0.0 {
        return Err(TilerError::BadRequest(
            "profile transect has zero geodesic length".into(),
        ));
    }

    let mut distances_m = Vec::new();
    let mut lonlat_pts = Vec::new();
    let mut part_breaks = Vec::new();

    match *sampling {
        ProfileSampling::FixedSamples(n) => {
            if n > max_output_samples {
                return Err(TilerError::BadRequest(format!(
                    "requested sample count {n} exceeds limit ({max_output_samples})"
                )));
            }
            if part_geoms.len() == 1 || n < 2 * part_geoms.len() {
                // Global proportional walk along cumulative geodesic distance.
                let mut part_offsets = Vec::with_capacity(part_geoms.len());
                let mut acc = 0.0;
                for pg in &part_geoms {
                    part_offsets.push((acc, acc + pg.length_m));
                    acc += pg.length_m;
                }
                let mut last_part = usize::MAX;
                for i in 0..n {
                    let s = if i + 1 == n {
                        total_length_m
                    } else {
                        total_length_m * (i as f64) / ((n - 1) as f64)
                    };
                    let p_idx = part_offsets
                        .partition_point(|&(_, end)| end < s)
                        .min(part_geoms.len() - 1);
                    if is_multi && p_idx != last_part {
                        part_breaks.push(lonlat_pts.len());
                        last_part = p_idx;
                    }
                    let local_s = (s - part_offsets[p_idx].0).clamp(0.0, part_geoms[p_idx].length_m);
                    distances_m.push(s);
                    lonlat_pts.push(sample_part_at_dist(&part_geoms[p_idx], local_s));
                }
            } else {
                // Distribute n samples across parts proportionally (`>= 2` endpoints per part)
                // so disconnected MultiLineString parts never miss their exact endpoints.
                let mut counts = vec![2usize; part_geoms.len()];
                let remaining = n - 2 * part_geoms.len();
                let mut assigned = 0usize;
                for (i, pg) in part_geoms.iter().enumerate() {
                    let extra = if i + 1 == part_geoms.len() {
                        remaining.saturating_sub(assigned)
                    } else {
                        ((remaining as f64) * (pg.length_m / total_length_m)).round() as usize
                    }
                    .min(remaining.saturating_sub(assigned));
                    counts[i] += extra;
                    assigned += extra;
                }

                let mut cum_offset = 0.0;
                for (p_idx, (pg, &k)) in part_geoms.iter().zip(counts.iter()).enumerate() {
                    if is_multi {
                        part_breaks.push(lonlat_pts.len());
                    }
                    let _ = p_idx;
                    for i in 0..k {
                        let local_s = if i + 1 == k {
                            pg.length_m
                        } else {
                            pg.length_m * (i as f64) / ((k - 1) as f64)
                        };
                        distances_m.push(cum_offset + local_s);
                        lonlat_pts.push(sample_part_at_dist(pg, local_s));
                    }
                    cum_offset += pg.length_m;
                }
            }
        }
        ProfileSampling::StepMeters(step_m) => {
            if !step_m.is_finite() || step_m <= 0.0 {
                return Err(TilerError::BadRequest(format!(
                    "step_m must be finite and > 0 (got {step_m})"
                )));
            }
            // Check upper-bound sample count BEFORE allocating!
            let mut est_samples = 0usize;
            for pg in &part_geoms {
                let steps = (pg.length_m / step_m).ceil();
                if !steps.is_finite() || steps > (max_output_samples as f64) {
                    return Err(TilerError::BadRequest(format!(
                        "step_m={step_m} along {:.1}m transect exceeds sample cap ({max_output_samples})",
                        total_length_m
                    )));
                }
                est_samples = est_samples.saturating_add((steps as usize).saturating_add(2));
            }
            if est_samples > max_output_samples.saturating_add(part_geoms.len()) {
                return Err(TilerError::BadRequest(format!(
                    "step_m={step_m} along {:.1}m transect produces > {max_output_samples} samples",
                    total_length_m
                )));
            }

            let mut cum_offset = 0.0;
            for pg in &part_geoms {
                if is_multi {
                    part_breaks.push(lonlat_pts.len());
                }
                let mut local_s = 0.0;
                while local_s < pg.length_m - 1e-6 {
                    if lonlat_pts.len() >= max_output_samples {
                        return Err(TilerError::BadRequest(format!(
                            "step_m={step_m} exceeds maximum profile samples ({max_output_samples})"
                        )));
                    }
                    distances_m.push(cum_offset + local_s);
                    lonlat_pts.push(sample_part_at_dist(pg, local_s));
                    local_s += step_m;
                }
                // Always append the exact terminal endpoint (`distances_m.last() == total_length_m`).
                if lonlat_pts.len() >= max_output_samples {
                    return Err(TilerError::BadRequest(format!(
                        "step_m={step_m} exceeds maximum profile samples ({max_output_samples})"
                    )));
                }
                distances_m.push(cum_offset + pg.length_m);
                lonlat_pts.push(sample_part_at_dist(pg, pg.length_m));
                cum_offset += pg.length_m;
            }
        }
        ProfileSampling::NativeGrid => {
            return Err(TilerError::BadRequest(
                "internal error: native grid sampling requires raster grid".into(),
            ));
        }
    }

    Ok(DiscretizedProfile {
        length_m: total_length_m,
        distances_m,
        lonlat_pts,
        part_breaks: is_multi.then_some(part_breaks),
    })
}

struct ActiveNativeCellRun {
    interior_m: f64,
    col: i64,
    row: i64,
    start_m: f64,
    end_m: f64,
}

/// Discretize polyline parts strictly along intersected native pixel cells (`mode=native`).
pub fn discretize_native_profile(
    parts_lonlat: &[Vec<(f64, f64)>],
    is_multi: bool,
    crs: &CrsModel,
    p2c: &Affine2D,
    img_w: u32,
    img_h: u32,
    max_output_samples: usize,
) -> Result<DiscretizedProfile, TilerError> {
    let p2c_inv = p2c.invert().ok_or_else(|| {
        TilerError::BadRequest("raster geotransform is singular for mode=native".into())
    })?;
    let (cx_crs, cy_crs) = p2c.forward(img_w as f64 * 0.5, img_h as f64 * 0.5);
    let (center_lon, _) = crs.to_lonlat_deg(cx_crs, cy_crs);
    let ref_lon = if center_lon.is_finite() {
        center_lon
    } else {
        0.0
    };
    let is_geo_wrapped = crs.is_wgs84_degrees();
    let periodic_cols =
        is_geo_wrapped && p2c.d == 0.0 && (p2c.a.abs() * f64::from(img_w) - 360.0).abs() < 1e-8;

    let mut total_length_m = 0.0;
    let mut distances_m = Vec::new();
    let mut lonlat_pts = Vec::new();
    let mut part_breaks = Vec::new();
    let mut t_breaks: Vec<f64> = Vec::with_capacity(128);
    let max_candidate_cells = max_output_samples.saturating_mul(2).max(16);
    let mut candidate_cells: usize = 0;
    let w_i = img_w as i64;
    let h_i = img_h as i64;

    let to_pixel = |lon, lat, ref_lon| {
        let lon = if is_geo_wrapped { unwrap_lon_near(lon, ref_lon) } else { lon };
        let (sx, sy) = crs.from_lonlat_deg(lon, lat);
        let (x, y) = p2c_inv.forward(sx, sy);
        [x, y]
    };
    let cell_of = |[x, y]: [f64; 2]| {
        let col = x.floor() as i64;
        (if periodic_cols { col.rem_euclid(w_i) } else { col }, y.floor() as i64)
    };
    let cell_at = |lon, lat| cell_of(to_pixel(lon, lat, ref_lon));

    for part in parts_lonlat {
        if is_multi {
            part_breaks.push(lonlat_pts.len());
        }
        let mut active_run: Option<ActiveNativeCellRun> = None;
        let geom = build_part_geom(part);
        let part_offset = total_length_m;
        let mut flush = |run: ActiveNativeCellRun| -> Result<(), TilerError> {
            if lonlat_pts.len() >= max_output_samples {
                return Err(TilerError::BadRequest(format!(
                    "mode=native transect intersects > {max_output_samples} native cells; shorten transect or specify samples=/step_m="
                )));
            }
            let mut mid = 0.5 * (run.start_m + run.end_m);
            let (mut lon, mut lat) = sample_part_at_dist(&geom, mid);
            // A transect can touch the next cell at its midpoint and immediately double back.
            if cell_at(lon, lat) != (run.col, run.row) {
                mid = run.interior_m;
                (lon, lat) = sample_part_at_dist(&geom, mid);
            }
            if let Some(lon) = normalize_geographic_lon(lon) {
                distances_m.push(part_offset + mid);
                lonlat_pts.push((lon, lat));
            }
            Ok(())
        };
        for (seg, info) in part.windows(2).zip(&geom.segs) {
            let ref_lon = unwrap_lon_near(seg[0].0, ref_lon);
            let at = |t: f64| {
                let pt = geodesic_direct(info.lon1, info.lat1, info.azi1_deg, t * info.len_m);
                to_pixel(pt.lon_deg, pt.lat_deg, ref_lon)
            };
            let cap_error = || {
                TilerError::BadRequest(format!(
                    "mode=native transect exceeds candidate-cell cap ({max_candidate_cells} for limit {max_output_samples}); shorten transect or specify samples=/step_m="
                ))
            };
            let mut pieces = vec![(
                0.0,
                to_pixel(seg[0].0, seg[0].1, ref_lon),
                1.0,
                to_pixel(seg[1].0, seg[1].1, ref_lon),
            )];
            while let Some((ta, a, tb, b)) = pieces.pop() {
                let tm = 0.5 * (ta + tb);
                let m = at(tm);
                if a.iter().chain(&b).chain(&m).any(|v| !v.is_finite()) || info.len_m == 0.0 {
                    candidate_cells += 1;
                    if candidate_cells > max_candidate_cells {
                        return Err(cap_error());
                    }
                    if info.len_m > 0.0
                        && let Some(run) = active_run.take()
                    {
                        flush(run)?;
                    }
                    continue;
                }
                // A projected geodesic can turn back across a grid line between its endpoints.
                if tb - ta > 1e-10
                    && (0..2).any(|axis| {
                        m[axis].floor() < a[axis].min(b[axis]).floor()
                            || m[axis].floor() > a[axis].max(b[axis]).floor()
                    })
                {
                    pieces.push((tm, m, tb, b));
                    pieces.push((ta, a, tm, m));
                    continue;
                }
                t_breaks.clear();
                t_breaks.extend([ta, tb]);
                for (axis, size) in [(0, w_i), (1, h_i)] {
                    let mut lo = a[axis].min(b[axis]).floor() as i64;
                    let mut hi = a[axis].max(b[axis]).ceil() as i64;
                    if axis != 0 || !periodic_cols {
                        lo = lo.max(0);
                        hi = hi.min(size);
                    }
                    if i128::from(hi) - i128::from(lo)
                        > max_candidate_cells.saturating_sub(candidate_cells) as i128 + 2
                    {
                        return Err(cap_error());
                    }
                    for edge in lo..=hi {
                        let edge = edge as f64;
                        if edge <= a[axis].min(b[axis]) || edge >= a[axis].max(b[axis]) {
                            continue;
                        }
                        let mut low = ta;
                        let mut high = tb;
                        let mut t = ta + (tb - ta) * ((edge - a[axis]) / (b[axis] - a[axis]));
                        // Refine the chord estimate in geodesic distance. It is already exact on a linear axis.
                        for _ in 0..42 {
                            let delta = at(t)[axis] - edge;
                            if delta.abs() < 1e-9 {
                                break;
                            }
                            if (delta < 0.0) == (b[axis] > a[axis]) {
                                low = t;
                            } else {
                                high = t;
                            }
                            t = 0.5 * (low + high);
                        }
                        t_breaks.push(t);
                    }
                }
                t_breaks.sort_unstable_by(f64::total_cmp);
                for pair in t_breaks.windows(2) {
                    let (start, end) = (pair[0], pair[1]);
                    if end - start <= 1e-12 {
                        continue;
                    }
                    candidate_cells += 1;
                    if candidate_cells > max_candidate_cells {
                        return Err(cap_error());
                    }
                    let mid = 0.5 * (start + end);
                    let (col, row) = cell_of(at(mid));
                    let end_m = info.cum_start + end * info.len_m;
                    if let Some(run) = &mut active_run
                        && run.col == col
                        && run.row == row
                    {
                        run.end_m = end_m;
                        continue;
                    }
                    if let Some(run) = active_run.take() {
                        flush(run)?;
                    }
                    if (0..w_i).contains(&col) && (0..h_i).contains(&row) {
                        active_run = Some(ActiveNativeCellRun {
                            col,
                            row,
                            start_m: info.cum_start + start * info.len_m,
                            end_m,
                            interior_m: info.cum_start + mid * info.len_m,
                        });
                    }
                }
            }
            total_length_m += info.len_m;
        }
        if let Some(run) = active_run.take() {
            flush(run)?;
        }
    }

    if total_length_m <= 0.0 {
        return Err(TilerError::BadRequest(
            "profile transect has zero geodesic length".into(),
        ));
    }

    Ok(DiscretizedProfile {
        length_m: total_length_m,
        distances_m,
        lonlat_pts,
        part_breaks: is_multi.then_some(part_breaks),
    })
}

/// Discretize polyline parts along intersected native pixel cells (`mode=native`) for any
/// [`ZarrGeo`] grid (`Regular`, `Rectilinear1D`, or `Curvilinear2D`).
#[cfg(feature = "zarr")]
pub fn discretize_native_profile_zarr(
    parts_lonlat: &[Vec<(f64, f64)>],
    is_multi: bool,
    geo: &ZarrGeo,
    img_w: u32,
    img_h: u32,
    max_output_samples: usize,
) -> Result<DiscretizedProfile, TilerError> {
    if let Some(aff) = geo.regular_affine() {
        return discretize_native_profile(
            parts_lonlat,
            is_multi,
            &geo.crs.model,
            aff,
            img_w,
            img_h,
            max_output_samples,
        );
    }
    let cell_m = geo.estimate_ground_m_per_px().max(1.0);
    let max_candidate_steps = max_output_samples.saturating_mul(8).max(64);
    let mut candidate_steps: usize = 0;
    let mut total_length_m = 0.0;
    let mut distances_m = Vec::new();
    let mut lonlat_pts = Vec::new();
    let mut part_breaks = Vec::new();
    let w_i = img_w as i64;
    let h_i = img_h as i64;

    let sample_at = |lon0: f64, lat0: f64, azi1: f64, d: f64| -> (f64, f64, Option<(i64, i64)>) {
        let (lon, lat) = if d <= 0.0 {
            (lon0, lat0)
        } else {
            let p = cogzilla_proj::geodesic_direct(lon0, lat0, azi1, d);
            (p.lon_deg, p.lat_deg)
        };
        let cell = geo.lonlat_to_pixel(lon, lat).and_then(|(c, r)| {
            let ci = c.floor() as i64;
            let ri = r.floor() as i64;
            (ci >= 0 && ci < w_i && ri >= 0 && ri < h_i).then_some((ci, ri))
        });
        (lon, lat, cell)
    };

    for part in parts_lonlat {
        if is_multi {
            part_breaks.push(lonlat_pts.len());
        }
        let mut last_cell: Option<(i64, i64)> = None;
        for seg in part.windows(2) {
            let (lon0, lat0) = seg[0];
            let (lon1, lat1) = seg[1];
            let inv = geodesic_inverse(lon0, lat0, lon1, lat1);
            let seg_len = if inv.distance_m.is_finite() {
                inv.distance_m.max(0.0)
            } else {
                0.0
            };
            if seg_len > 0.0 {
                let target_step = (cell_m * 0.25).max(1.0);
                let remaining = max_candidate_steps.saturating_sub(candidate_steps);
                let raw_steps = (seg_len / target_step).ceil();
                if !raw_steps.is_finite() || raw_steps > (remaining as f64) {
                    return Err(TilerError::BadRequest(format!(
                        "mode=native transect exceeds candidate-cell cap ({max_candidate_steps} steps for limit {max_output_samples}); shorten transect or specify samples=/step_m="
                    )));
                }
                let n_steps = (raw_steps as usize).max(4);
                if n_steps > remaining {
                    return Err(TilerError::BadRequest(format!(
                        "mode=native transect exceeds candidate-cell cap ({max_candidate_steps} steps for limit {max_output_samples}); shorten transect or specify samples=/step_m="
                    )));
                }
                candidate_steps = candidate_steps.saturating_add(n_steps);
                let step = seg_len / (n_steps as f64);
                for k in 0..n_steps {
                    let d_mid = (k as f64 + 0.5) * step;
                    let (lon, lat, cell_opt) = sample_at(lon0, lat0, inv.azi1_deg, d_mid);
                    if let Some(cell) = cell_opt
                        && last_cell != Some(cell)
                    {
                        if lonlat_pts.len() >= max_output_samples {
                            return Err(TilerError::BadRequest(format!(
                                "mode=native transect intersects > {max_output_samples} native cells; shorten transect or specify samples=/step_m="
                            )));
                        }
                        if let Some(nlon) = normalize_geographic_lon(lon)
                            && lat.is_finite()
                        {
                            last_cell = Some(cell);
                            distances_m.push(total_length_m + d_mid);
                            lonlat_pts.push((nlon, lat));
                        }
                    }
                }
            } else {
                candidate_steps = candidate_steps.saturating_add(1);
                if candidate_steps > max_candidate_steps {
                    return Err(TilerError::BadRequest(format!(
                        "mode=native transect exceeds candidate-cell cap ({max_candidate_steps} steps for limit {max_output_samples}); shorten transect or specify samples=/step_m="
                    )));
                }
            }
            total_length_m += seg_len;
        }
    }

    if total_length_m <= 0.0 {
        return Err(TilerError::BadRequest(
            "profile transect has zero geodesic length".into(),
        ));
    }

    Ok(DiscretizedProfile {
        length_m: total_length_m,
        distances_m,
        lonlat_pts,
        part_breaks: is_multi.then_some(part_breaks),
    })
}

/// Estimate nominal ground metres per full-res pixel at raster center.
pub fn estimate_ground_m_per_px(crs: &CrsModel, p2c: &Affine2D, width: u32, height: u32) -> f64 {
    let cx = (width as f64) * 0.5;
    let cy = (height as f64) * 0.5;
    crs.ground_resolution_m(
        p2c.forward(cx, cy),
        p2c.forward(cx + 1.0, cy),
        p2c.forward(cx, cy + 1.0),
    )
}

/// Choose the coarsest COG overview IFD whose ground resolution stays `<= ds_m` (without aliasing).
pub fn select_cog_profile_ifd(cog: &OpenedCog, crs: &CrsModel, ds_m: f64) -> usize {
    if ds_m <= 0.0 || cog.index.ifds.len() <= 1 {
        return 0;
    }
    let ifd0 = cog.index.full_res();
    let base_m = estimate_ground_m_per_px(crs, &ifd0.pixel_to_crs, ifd0.width, ifd0.height);
    if base_m <= 0.0 {
        return 0;
    }
    let req_downsample = ds_m / base_m;
    if req_downsample <= 1.0 {
        return 0;
    }
    let (rx0, ry0) = ifd0.pixel_resolution();
    cog.index
        .select_ifd(rx0 * req_downsample, ry0 * req_downsample)
}

/// Inputs for [`select_zarr_profile_level`].
#[cfg(feature = "zarr")]
#[derive(Debug)]
pub struct ZarrProfileLevelRequest<'a> {
    /// Opened Zarr hierarchy containing candidate multiscale levels.
    pub hierarchy: &'a ZarrHierarchy,
    /// Optional explicit group path within the hierarchy.
    pub group_path: Option<&'a str>,
    /// Optional explicit variable name to resolve within the group.
    pub variable: Option<&'a str>,
    /// Store prefix of the full-resolution base array.
    pub base_array_prefix: &'a str,
    /// Georeferencing of the full-resolution base array.
    pub base_geo: &'a ZarrGeo,
    /// Target profile sampling interval in metres.
    pub ds_m: f64,
}

/// Choose the coarsest Zarr multiscale level whose ground resolution stays `<= ds_m`.
#[cfg(feature = "zarr")]
pub fn select_zarr_profile_level(req: &ZarrProfileLevelRequest<'_>) -> Option<MultiscaleLevel> {
    if req.ds_m <= 0.0 {
        return None;
    }
    let grp = req.hierarchy.group(req.group_path).ok()?;
    let ms = MultiscalePyramid::discover(req.hierarchy, &grp, req.variable)
        .ok()
        .flatten()?;
    let base_m = req.base_geo.estimate_ground_m_per_px();
    if base_m <= 0.0 {
        return None;
    }
    let req_downsample = req.ds_m / base_m;
    if req_downsample <= 1.0 {
        return None;
    }
    let lvl = ms.select_for_downsample(req_downsample);
    let clean = lvl.store_prefix.trim_matches('/');
    if clean.is_empty() || clean == req.base_array_prefix.trim_matches('/') {
        None
    } else {
        Some(lvl.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_m_always_appends_exact_terminal_endpoint() {
        let part = vec![(0.0, 0.0), (0.01, 0.0)]; // ~1113.19 m along equator
        let prof = discretize_geodesic_profile(
            &[part],
            false,
            &ProfileSampling::StepMeters(400.0),
            MAX_PROFILE_OUTPUT_SAMPLES,
        )
        .unwrap();
        // Should emit 0, 400, 800, 1113.1949...
        assert_eq!(prof.distances_m.len(), 4);
        assert_eq!(prof.distances_m[0], 0.0);
        assert_eq!(prof.distances_m[1], 400.0);
        assert_eq!(prof.distances_m[2], 800.0);
        assert!((prof.distances_m[3] - prof.length_m).abs() < 1e-9);
        assert!((prof.lonlat_pts.last().unwrap().0 - 0.01).abs() < 1e-12);
    }

    #[test]
    fn fixed_samples_follows_curved_geodesic_over_long_arc() {
        // Seattle (-122.3321, 47.6062) -> Chicago (-87.6298, 41.8781)
        let part = vec![(-122.3321, 47.6062), (-87.6298, 41.8781)];
        let prof = discretize_geodesic_profile(
            &[part],
            false,
            &ProfileSampling::FixedSamples(3),
            MAX_PROFILE_OUTPUT_SAMPLES,
        )
        .unwrap();
        assert_eq!(prof.lonlat_pts.len(), 3);
        let mid_lat = prof.lonlat_pts[1].1;
        let linear_mid_lat = 0.5 * (47.6062 + 41.8781);
        assert!(mid_lat > linear_mid_lat + 1.2, "mid_lat={mid_lat}");
        assert!((prof.distances_m[1] - prof.length_m * 0.5).abs() < 1e-6);
    }

    #[test]
    fn native_cog_profile_caps_off_raster_candidate_cells() {
        // 100_000 x 100_000 EPSG:4326 raster covering [0..10, 0..10] deg.
        let p2c = Affine2D {
            a: 0.0001,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -0.0001,
            f: 10.0,
        };
        let crs = CrsModel::Geographic;

        // 1. Single off-raster segment spanning 100k X columns at lat = -1.0 (outside Y bounds).
        let long_off_raster = vec![(0.0, -1.0), (10.0, -1.0)];
        let err = discretize_native_profile(
            &[long_off_raster],
            false,
            &crs,
            &p2c,
            100_000,
            100_000,
            128,
        )
        .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(_)),
            "expected BadRequest for huge off-raster COG segment, got {err:?}"
        );

        // 2. 10,000-vertex zigzag off-raster transect crossing 100 columns per segment.
        let mut zigzag = Vec::with_capacity(MAX_PROFILE_INPUT_VERTICES);
        for i in 0..MAX_PROFILE_INPUT_VERTICES {
            let lon = if i % 2 == 0 { 0.0 } else { 0.01 }; // 100 columns at 0.0001 deg/px
            zigzag.push((lon, -2.0));
        }
        let err_zig = discretize_native_profile(
            &[zigzag],
            false,
            &crs,
            &p2c,
            100_000,
            100_000,
            256,
        )
        .unwrap_err();
        assert!(
            matches!(err_zig, TilerError::BadRequest(_)),
            "expected BadRequest for off-raster 10k-vertex COG transect, got {err_zig:?}"
        );
    }

    #[cfg(feature = "zarr")]
    #[test]
    fn native_zarr_rectilinear_profile_caps_off_raster_steps() {
        // Non-uniformly spaced 1D axes -> Rectilinear1D ZarrGeo covering [0..1, 0..1] deg.
        let x_axis = cogzilla_zarr::RectilinearAxis::from_centers(
            "lon",
            &[0.0, 0.05, 0.15, 0.35, 0.65, 1.0],
        )
        .unwrap();
        let y_axis = cogzilla_zarr::RectilinearAxis::from_centers(
            "lat",
            &[0.0, 0.1, 0.25, 0.5, 0.8, 1.0],
        )
        .unwrap();
        let bounds = [x_axis.min_val, y_axis.min_val, x_axis.max_val, y_axis.max_val];
        let geo = ZarrGeo {
            crs: cogzilla_zarr::ZarrCrs {
                model: CrsModel::Geographic,
                epsg: Some(4326),
                description: "EPSG:4326".into(),
            },
            grid: cogzilla_zarr::ZarrGrid::Rectilinear1D(cogzilla_zarr::RectilinearGrid {
                x: x_axis,
                y: y_axis,
            }),
            width: 6,
            height: 6,
            bounds,
            x_dim: "lon".into(),
            y_dim: "lat".into(),
            lon_0_360: false,
            lon_wrap_shift: 0,
        };
        assert!(geo.regular_affine().is_none(), "expected Rectilinear1D grid");

        // 1. Single long off-raster segment far outside [0..1, 0..1].
        let long_off = vec![(10.0, 10.0), (50.0, 10.0)];
        let err = discretize_native_profile_zarr(&[long_off], false, &geo, 6, 6, 32).unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(_)),
            "expected BadRequest for long off-raster Zarr segment, got {err:?}"
        );

        // 2. 10,000-vertex off-raster zigzag transect (must reject in O(cap) time).
        let mut zigzag = Vec::with_capacity(MAX_PROFILE_INPUT_VERTICES);
        for i in 0..MAX_PROFILE_INPUT_VERTICES {
            let lon = if i % 2 == 0 { 20.0 } else { 20.5 };
            zigzag.push((lon, 20.0));
        }
        let err_zig =
            discretize_native_profile_zarr(&[zigzag], false, &geo, 6, 6, 64).unwrap_err();
        assert!(
            matches!(err_zig, TilerError::BadRequest(_)),
            "expected BadRequest for 10k-vertex off-raster Zarr transect, got {err_zig:?}"
        );
    }

    fn four_by_one_grid() -> (CrsModel, Affine2D, [u8; 4]) {
        // 4 x 1 EPSG:4326 raster covering [0, 0, 4, 1] with cell values [10, 20, 30, 40].
        let p2c = Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 1.0,
        };
        (CrsModel::Geographic, p2c, [10, 20, 30, 40])
    }

    fn sample_nearest_4x1(p2c: &Affine2D, samples: &[u8; 4], pts: &[(f64, f64)]) -> Vec<u8> {
        let inv = p2c.invert().unwrap();
        pts.iter()
            .map(|&(lon, lat)| {
                let (px, py) = inv.forward(lon, lat);
                let col = px.floor() as usize;
                let row = py.floor() as usize;
                assert_eq!(row, 0, "expected row 0 for ({lon}, {lat}), got {row}");
                samples[col]
            })
            .collect()
    }

    #[test]
    fn native_midpoint_tracks_ellipsoidal_distance_in_projected_cell() {
        let grid = Affine2D { a: 20e6, b: 0., c: -1e6, d: 0., e: -20e6, f: 18e6 };
        let p = discretize_native_profile(
            &[vec![(0., 0.), (0., 80.)]],
            false,
            &CrsModel::Epsg3857,
            &grid,
            1,
            1,
            4,
        )
        .unwrap();
        assert_eq!(p.lonlat_pts.len(), 1);
        let (lon, lat) = p.lonlat_pts[0];
        assert!((lat - 40.117448).abs() < 1e-6);
        assert!((geodesic_inverse(0., 0., lon, lat).distance_m - p.distances_m[0]).abs() < 1e-5);
        let grid = Affine2D { e: -4e6, f: 16e6, ..grid };
        let p = discretize_native_profile(
            &[vec![(0., 0.), (0., 80.)]],
            false,
            &CrsModel::Epsg3857,
            &grid,
            1,
            4,
            8,
        )
        .unwrap();
        let rows: Vec<_> = p
            .lonlat_pts
            .iter()
            .map(|&(lon, lat)| {
                let (_, y) = CrsModel::Epsg3857.from_lonlat_deg(lon, lat);
                ((grid.f - y) / -grid.e).floor() as i32
            })
            .collect();
        assert_eq!(rows, [3, 2, 1, 0]);
    }

    #[test]
    fn native_periodic_grid_visits_both_sides_of_seam() {
        let grid = Affine2D { a: 1., b: 0., c: -180., d: 0., e: -1., f: 0.5 };
        for (start, end, columns) in [(179.5, -179.5, [359, 0]), (-179.5, 179.5, [0, 359])] {
            let p = discretize_native_profile(
                &[vec![(start, 0.), (end, 0.)]],
                false,
                &CrsModel::Geographic,
                &grid,
                360,
                1,
                4,
            )
            .unwrap();
            assert_eq!(p.lonlat_pts.iter().map(|p| (p.0 + 180.).floor() as i32).collect::<Vec<_>>(), columns);
            assert_eq!(p.distances_m.len(), 2);
            assert!(p.distances_m[0] < p.distances_m[1]);
        }
    }

    #[test]
    fn native_profile_merges_collinear_vertices_inside_cell_1242() {
        let (crs, mut p2c, raster) = four_by_one_grid();
        p2c.f = 0.5; // Collinear geodesic segments on the equator.

        let base = discretize_native_profile(
            &[vec![(0.2, 0.0), (2.8, 0.0)]],
            false,
            &crs,
            &p2c,
            4,
            1,
            MAX_PROFILE_OUTPUT_SAMPLES,
        )
        .unwrap();
        assert_eq!(sample_nearest_4x1(&p2c, &raster, &base.lonlat_pts), vec![10, 20, 30]);
        assert!((base.lonlat_pts[0].0 - 0.6).abs() < 1e-9);
        assert!((base.lonlat_pts[1].0 - 1.5).abs() < 1e-9);
        assert!((base.lonlat_pts[2].0 - 2.4).abs() < 1e-9);

        // Single intermediate collinear vertex inside cell 0.
        let with_one = discretize_native_profile(
            &[vec![(0.2, 0.0), (0.6, 0.0), (2.8, 0.0)]],
            false,
            &crs,
            &p2c,
            4,
            1,
            MAX_PROFILE_OUTPUT_SAMPLES,
        )
        .unwrap();
        assert_eq!(sample_nearest_4x1(&p2c, &raster, &with_one.lonlat_pts), vec![10, 20, 30]);
        assert_eq!(with_one.lonlat_pts.len(), base.lonlat_pts.len());
        for i in 0..base.lonlat_pts.len() {
            assert!(
                (with_one.lonlat_pts[i].0 - base.lonlat_pts[i].0).abs() < 1e-9,
                "lon mismatch at {i}: {} vs {}",
                with_one.lonlat_pts[i].0,
                base.lonlat_pts[i].0
            );
            assert!(
                (with_one.lonlat_pts[i].1 - base.lonlat_pts[i].1).abs() < 1e-9,
                "lat mismatch at {i}"
            );
            assert!(
                (with_one.distances_m[i] - base.distances_m[i]).abs() < 0.1,
                "distance mismatch at {i}: {} vs {}",
                with_one.distances_m[i],
                base.distances_m[i]
            );
        }

        // Multiple intermediate collinear vertices inside cell 0.
        let with_many = discretize_native_profile(
            &[vec![
                (0.2, 0.0),
                (0.4, 0.0),
                (0.6, 0.0),
                (0.8, 0.0),
                (2.8, 0.0),
            ]],
            false,
            &crs,
            &p2c,
            4,
            1,
            MAX_PROFILE_OUTPUT_SAMPLES,
        )
        .unwrap();
        assert_eq!(sample_nearest_4x1(&p2c, &raster, &with_many.lonlat_pts), vec![10, 20, 30]);
        assert_eq!(with_many.lonlat_pts.len(), 3);
        for i in 0..3 {
            assert!((with_many.lonlat_pts[i].0 - base.lonlat_pts[i].0).abs() < 1e-9);
            assert!(
                (with_many.distances_m[i] - base.distances_m[i]).abs() < 0.1,
                "distance mismatch at {i}: {} vs {}",
                with_many.distances_m[i],
                base.distances_m[i]
            );
        }

        // Vertex landing exactly on the cell 0 / cell 1 boundary.
        let on_boundary = discretize_native_profile(
            &[vec![(0.2, 0.0), (1.0, 0.0), (2.8, 0.0)]],
            false,
            &crs,
            &p2c,
            4,
            1,
            MAX_PROFILE_OUTPUT_SAMPLES,
        )
        .unwrap();
        assert_eq!(sample_nearest_4x1(&p2c, &raster, &on_boundary.lonlat_pts), vec![10, 20, 30]);
        assert_eq!(on_boundary.lonlat_pts.len(), 3);
        for i in 0..3 {
            assert!((on_boundary.lonlat_pts[i].0 - base.lonlat_pts[i].0).abs() < 1e-9);
            assert!(
                (on_boundary.distances_m[i] - base.distances_m[i]).abs() < 0.1,
                "distance mismatch at {i}: {} vs {}",
                on_boundary.distances_m[i],
                base.distances_m[i]
            );
        }
    }

    #[test]
    fn native_profile_preserves_cell_reentry_and_multilinestring_parts_1242() {
        let (crs, p2c, raster) = four_by_one_grid();

        // 1. Path leaves cell 0 -> enters cell 1 -> returns to cell 0: must emit [10, 20, 10].
        let uturn = discretize_native_profile(
            &[vec![(0.2, 0.5), (1.5, 0.5), (0.2, 0.5)]],
            false,
            &crs,
            &p2c,
            4,
            1,
            MAX_PROFILE_OUTPUT_SAMPLES,
        )
        .unwrap();
        assert_eq!(sample_nearest_4x1(&p2c, &raster, &uturn.lonlat_pts), vec![10, 20, 10]);
        assert!(uturn.distances_m[0] < uturn.distances_m[1]);
        assert!(uturn.distances_m[1] < uturn.distances_m[2]);
        assert!(uturn.distances_m[2] < uturn.length_m);

        let touch = discretize_native_profile(
            &[vec![(0.2, 0.5), (1.0, 0.5), (0.2, 0.5)]],
            false,
            &crs,
            &p2c,
            4,
            1,
            MAX_PROFILE_OUTPUT_SAMPLES,
        )
        .unwrap();
        assert_eq!(sample_nearest_4x1(&p2c, &raster, &touch.lonlat_pts), vec![10]);

        // 2. Disconnected MultiLineString parts both touching cell 0: must NOT merge across parts.
        let multi = discretize_native_profile(
            &[
                vec![(0.2, 0.5), (0.8, 0.5)],
                vec![(0.3, 0.5), (1.6, 0.5)],
            ],
            true,
            &crs,
            &p2c,
            4,
            1,
            MAX_PROFILE_OUTPUT_SAMPLES,
        )
        .unwrap();
        assert_eq!(sample_nearest_4x1(&p2c, &raster, &multi.lonlat_pts), vec![10, 10, 20]);
        assert_eq!(multi.part_breaks, Some(vec![0, 1]));
        assert!(multi.distances_m[0] < multi.distances_m[1]);
        assert!(multi.distances_m[1] < multi.distances_m[2]);

        // 3. Path leaves raster bounds from cell 0 and re-enters cell 0: must emit [10, 10].
        let leave_and_reenter = discretize_native_profile(
            &[vec![(0.2, 0.5), (-0.5, 0.5), (0.2, 0.5)]],
            false,
            &crs,
            &p2c,
            4,
            1,
            MAX_PROFILE_OUTPUT_SAMPLES,
        )
        .unwrap();
        assert_eq!(
            sample_nearest_4x1(&p2c, &raster, &leave_and_reenter.lonlat_pts),
            vec![10, 10]
        );
        assert!(leave_and_reenter.distances_m[0] < leave_and_reenter.distances_m[1]);
    }

    #[test]
    fn discretize_step_meters_handles_usize_max_output_cap_without_overflow() {
        let prof = discretize_geodesic_profile(
            &[vec![(0.0, 0.0), (0.01, 0.0)]],
            false,
            &ProfileSampling::StepMeters(500.0),
            usize::MAX,
        )
        .unwrap();
        assert!(prof.lonlat_pts.len() >= 2);
    }
}
