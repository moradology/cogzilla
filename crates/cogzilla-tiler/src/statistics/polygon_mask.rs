//! Per-tile polygon mask construction and fast-reject probing.

use cogzilla_zonal::PolygonMask;

/// Zero-allocation 4×3 probe fast-reject before allocating per-tile polygon grids/masks.
/// Cuts OOB/small-polygon tile rejection from ~1,089 projections + heap Vecs down to 12 projections,
/// while sampling thirds in X so odd-width global 0..360 tiles never miss the Western Hemisphere.
pub(super) fn tile_probe_outside_polygon(
    ifd: &cogzilla_tiff::IfdMeta,
    crs: &cogzilla_proj::CrsModel,
    pm: &PolygonMask,
    tx: u32,
    ty: u32,
    x_max: usize,
    y_max: usize,
) -> bool {
    let base_col = (tx * ifd.tile_width) as usize;
    let base_row = (ty * ifd.tile_height) as usize;
    let cols = [0usize, x_max / 3, (2 * x_max) / 3, x_max];
    let rows = [0usize, y_max / 2, y_max];
    let mut p_min_lon = f64::INFINITY;
    let mut p_max_lon = f64::NEG_INFINITY;
    let mut p_min_lat = f64::INFINITY;
    let mut p_max_lat = f64::NEG_INFINITY;
    let mut non_finite = false;
    let mut probe_antimeridian = false;
    for &ry in &rows {
        let row_f = (base_row + ry) as f64;
        let mut prev_lon: Option<f64> = None;
        for &cx in &cols {
            let col_f = (base_col + cx) as f64;
            let (sx, sy) = ifd.pixel_to_crs.forward(col_f, row_f);
            let (lon, lat) = crs.to_lonlat_deg(sx, sy);
            if !lon.is_finite() || !lat.is_finite() {
                non_finite = true;
                break;
            }
            if let Some(pl) = prev_lon
                && (lon - pl).abs() > 180.0
            {
                probe_antimeridian = true;
            }
            prev_lon = Some(lon);
            p_min_lon = p_min_lon.min(lon);
            p_max_lon = p_max_lon.max(lon);
            p_min_lat = p_min_lat.min(lat);
            p_max_lat = p_max_lat.max(lat);
        }
        if non_finite {
            break;
        }
    }
    if !non_finite && p_min_lat > -85.0 && p_max_lat < 85.0 {
        let lon_span = p_max_lon - p_min_lon;
        let lat_span = p_max_lat - p_min_lat;
        let lat_pad = (lat_span * 0.15).max(1e-4);
        if p_max_lat + lat_pad < pm.bbox[1] || p_min_lat - lat_pad > pm.bbox[3] {
            return true;
        }
        if !probe_antimeridian && lon_span < 120.0 {
            let lon_pad = (lon_span * 0.15).max(1e-4);
            if p_max_lon + lon_pad < pm.bbox[0] || p_min_lon - lon_pad > pm.bbox[2] {
                return true;
            }
        }
    }
    false
}

/// Build a 1-byte/px polygon mask for a single source tile using a coarse 16-px inverse CRS grid.
/// Returns `(mask_bits, count_inside)` or `None` if the tile's lon/lat bounds do not intersect `pm.bbox`.
pub(super) fn build_tile_polygon_mask(
    ifd: &cogzilla_tiff::IfdMeta,
    crs: &cogzilla_proj::CrsModel,
    pm: &PolygonMask,
    tx: u32,
    ty: u32,
    x_max: usize,
    y_max: usize,
) -> Option<(Vec<u8>, usize)> {
    const STEP: usize = 16;
    let base_col = (tx * ifd.tile_width) as usize;
    let base_row = (ty * ifd.tile_height) as usize;

    if tile_probe_outside_polygon(ifd, crs, pm, tx, ty, x_max, y_max) {
        return None;
    }

    let gw = x_max.div_ceil(STEP) + 1;
    let gh = y_max.div_ceil(STEP) + 1;

    let mut grid_lon = vec![0.0f64; gw * gh];
    let mut grid_lat = vec![0.0f64; gw * gh];
    let mut t_min_lon = f64::INFINITY;
    let mut t_max_lon = f64::NEG_INFINITY;
    let mut t_min_lat = f64::INFINITY;
    let mut t_max_lat = f64::NEG_INFINITY;
    let mut has_non_finite = false;
    let mut crosses_antimeridian = false;

    for gy in 0..gh {
        let row_f = (base_row + (gy * STEP).min(y_max)) as f64;
        for gx in 0..gw {
            let col_f = (base_col + (gx * STEP).min(x_max)) as f64;
            let (sx, sy) = ifd.pixel_to_crs.forward(col_f, row_f);
            let (lon, lat) = crs.to_lonlat_deg(sx, sy);
            grid_lon[gy * gw + gx] = lon;
            grid_lat[gy * gw + gx] = lat;
            if !lon.is_finite() || !lat.is_finite() {
                has_non_finite = true;
                continue;
            }
            if gx > 0 {
                let prev = grid_lon[gy * gw + gx - 1];
                if prev.is_finite() && (lon - prev).abs() > 180.0 {
                    crosses_antimeridian = true;
                }
            }
            if gy > 0 {
                let above = grid_lon[(gy - 1) * gw + gx];
                if above.is_finite() && (lon - above).abs() > 180.0 {
                    crosses_antimeridian = true;
                }
            }
            t_min_lon = t_min_lon.min(lon);
            t_max_lon = t_max_lon.max(lon);
            t_min_lat = t_min_lat.min(lat);
            t_max_lat = t_max_lat.max(lat);
        }
    }
    if t_max_lon - t_min_lon > 180.0 {
        crosses_antimeridian = true;
    }

    // Fast tile-level reject against polygon bbox (skip lon reject across antimeridian jumps).
    if !has_non_finite {
        if t_max_lat < pm.bbox[1] || t_min_lat > pm.bbox[3] {
            return None;
        }
        if !crosses_antimeridian && (t_max_lon < pm.bbox[0] || t_min_lon > pm.bbox[2]) {
            return None;
        }
    }

    let mut bits = vec![0u8; x_max * y_max];
    let mut inside_count = 0usize;

    for gy in 0..(gh - 1) {
        let y0 = gy * STEP;
        let y1 = ((gy + 1) * STEP).min(y_max);
        if y0 >= y1 {
            continue;
        }
        let inv_dy = 1.0 / ((y1 - y0) as f64);
        for gx in 0..(gw - 1) {
            let x0 = gx * STEP;
            let x1 = ((gx + 1) * STEP).min(x_max);
            if x0 >= x1 {
                continue;
            }
            let i00 = gy * gw + gx;
            let lo00 = grid_lon[i00];
            let lo10 = grid_lon[i00 + 1];
            let lo01 = grid_lon[i00 + gw];
            let lo11 = grid_lon[i00 + gw + 1];
            let la00 = grid_lat[i00];
            let la10 = grid_lat[i00 + 1];
            let la01 = grid_lat[i00 + gw];
            let la11 = grid_lat[i00 + gw + 1];

            let all_finite = lo00.is_finite()
                && lo10.is_finite()
                && lo01.is_finite()
                && lo11.is_finite()
                && la00.is_finite()
                && la10.is_finite()
                && la01.is_finite()
                && la11.is_finite();
            let c_min_lo = lo00.min(lo10).min(lo01).min(lo11);
            let c_max_lo = lo00.max(lo10).max(lo01).max(lo11);
            let c_min_la = la00.min(la10).min(la01).min(la11);
            let c_max_la = la00.max(la10).max(la01).max(la11);
            // Fall back to exact per-pixel projection on Sinusoidal/LAEA boundary cells (non-finite
            // corners) or antimeridian/polar cells where linear longitude interpolation wraps across 0°.
            if !all_finite || (c_max_lo - c_min_lo) > 180.0 {
                let base_x = (tx * ifd.tile_width) as f64;
                let base_y = (ty * ifd.tile_height) as f64;
                for ly in y0..y1 {
                    let row_off = ly * x_max;
                    let py = base_y + ly as f64 + 0.5;
                    for lx in x0..x1 {
                        let px = base_x + lx as f64 + 0.5;
                        let (sx, sy) = ifd.pixel_to_crs.forward(px, py);
                        let (lon, lat) = crs.to_lonlat_deg(sx, sy);
                        if lon.is_finite() && lat.is_finite() && pm.contains(lon, lat) {
                            bits[row_off + lx] = 1;
                            inside_count += 1;
                        }
                    }
                }
                continue;
            }
            // Cell-level reject against polygon bbox
            if c_max_lo < pm.bbox[0]
                || c_min_lo > pm.bbox[2]
                || c_max_la < pm.bbox[1]
                || c_min_la > pm.bbox[3]
            {
                continue;
            }

            let inv_dx = 1.0 / ((x1 - x0) as f64);
            for ly in y0..y1 {
                let ty_f = (ly as f64 + 0.5 - y0 as f64) * inv_dy;
                let lo_l = lo00 + (lo01 - lo00) * ty_f;
                let lo_r = lo10 + (lo11 - lo10) * ty_f;
                let la_l = la00 + (la01 - la00) * ty_f;
                let la_r = la10 + (la11 - la10) * ty_f;
                let dlo = (lo_r - lo_l) * inv_dx;
                let dla = (la_r - la_l) * inv_dx;
                let mut lon = lo_l + 0.5 * dlo;
                let mut lat = la_l + 0.5 * dla;
                let row_off = ly * x_max;
                for lx in x0..x1 {
                    if pm.contains(lon, lat) {
                        bits[row_off + lx] = 1;
                        inside_count += 1;
                    }
                    lon += dlo;
                    lat += dla;
                }
            }
        }
    }

    if inside_count == 0 {
        None
    } else {
        Some((bits, inside_count))
    }
}

pub(super) struct StridedTileMaskParams<'a> {
    pub(super) ifd: &'a cogzilla_tiff::IfdMeta,
    pub(super) crs: &'a cogzilla_proj::CrsModel,
    pub(super) pm: &'a PolygonMask,
    pub(super) tx: u32,
    pub(super) ty: u32,
    pub(super) x_max: usize,
    pub(super) y_max: usize,
    pub(super) lx0: usize,
    pub(super) ly0: usize,
    pub(super) step: usize,
}

/// Build a compact polygon mask on the strided sample grid `(lx0..x_max).step_by(step)` ×
/// `(ly0..y_max).step_by(step)` for overview-less IFDs exceeding `max_size`.
pub(super) fn build_tile_polygon_mask_strided(
    p: &StridedTileMaskParams<'_>,
) -> Option<(Vec<u8>, usize)> {
    let StridedTileMaskParams {
        ifd,
        crs,
        pm,
        tx,
        ty,
        x_max,
        y_max,
        lx0,
        ly0,
        step,
    } = *p;
    if tile_probe_outside_polygon(ifd, crs, pm, tx, ty, x_max, y_max) {
        return None;
    }
    let nx = (x_max - lx0).div_ceil(step);
    let ny = (y_max - ly0).div_ceil(step);
    let base_x = (tx * ifd.tile_width) as f64;
    let base_y = (ty * ifd.tile_height) as f64;
    let mut bits = vec![0u8; nx * ny];
    let mut inside_count = 0usize;
    let mut idx = 0usize;
    let mut ly = ly0;
    while ly < y_max {
        let py = base_y + ly as f64 + 0.5;
        let mut lx = lx0;
        while lx < x_max {
            let px = base_x + lx as f64 + 0.5;
            let (sx, sy) = ifd.pixel_to_crs.forward(px, py);
            let (lon, lat) = crs.to_lonlat_deg(sx, sy);
            if lon.is_finite() && lat.is_finite() && pm.contains(lon, lat) {
                bits[idx] = 1;
                inside_count += 1;
            }
            idx += 1;
            lx += step;
        }
        ly += step;
    }
    if inside_count == 0 {
        None
    } else {
        Some((bits, inside_count))
    }
}
