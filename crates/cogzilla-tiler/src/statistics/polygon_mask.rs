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

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_codec::{BlockLayout, Compression, PlanarConfig, Predictor};
    use cogzilla_proj::{CrsModel, Ellipsoid, Sinusoidal};
    use cogzilla_raster::{Affine2D, SampleType};
    use cogzilla_tiff::{ByteOrder, IfdMeta};

    fn make_ifd(
        width: u32,
        height: u32,
        tile_width: u32,
        tile_height: u32,
        pixel_to_crs: Affine2D,
    ) -> IfdMeta {
        let tiles_across = width.div_ceil(tile_width);
        let tiles_down = height.div_ceil(tile_height);
        let n_entries = (tiles_across as usize) * (tiles_down as usize);
        let layout = BlockLayout {
            tile_width,
            tile_height,
            sample_type: SampleType::Float32,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 1,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            is_stripped: false,
            ycbcr: Default::default(),
        };
        let crs_to_pixel = pixel_to_crs
            .invert()
            .unwrap_or_else(|| Affine2D::from_gdal([0.0, 1.0, 0.0, 0.0, 0.0, 1.0]));
        IfdMeta {
            width,
            height,
            tile_width,
            tile_height,
            tiles_across,
            tiles_down,
            sample_type: SampleType::Float32,
            samples_per_pixel: 1,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            photometric: 1,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            layout,
            pixel_to_crs,
            crs_to_pixel,
            gcp_poly: None,
            tile_offsets: vec![0u64; n_entries].into_boxed_slice(),
            tile_byte_counts: vec![1u32; n_entries].into_boxed_slice(),
        }
    }

    fn geo_ifd(
        origin: (f64, f64),
        step: (f64, f64),
        dims: (u32, u32),
        tile_dims: (u32, u32),
    ) -> IfdMeta {
        let affine = Affine2D::from_gdal([origin.0, step.0, 0.0, origin.1, 0.0, step.1]);
        make_ifd(dims.0, dims.1, tile_dims.0, tile_dims.1, affine)
    }

    fn rect_mask(min_lon: f64, min_lat: f64, max_lon: f64, max_lat: f64) -> PolygonMask {
        let gj = serde_json::json!({
            "type": "Polygon",
            "coordinates": [[
                [min_lon, min_lat],
                [max_lon, min_lat],
                [max_lon, max_lat],
                [min_lon, max_lat],
                [min_lon, min_lat],
            ]]
        });
        PolygonMask::from_geojson(&gj).expect("valid rect polygon").0
    }

    /// Reference exact per-pixel mask for verifying fast/interpolated paths.
    fn exact_tile_mask(
        ifd: &IfdMeta,
        crs: &CrsModel,
        pm: &PolygonMask,
        tx: u32,
        ty: u32,
        x_max: usize,
        y_max: usize,
    ) -> (Vec<u8>, usize) {
        let base_x = (tx * ifd.tile_width) as f64;
        let base_y = (ty * ifd.tile_height) as f64;
        let mut bits = vec![0u8; x_max * y_max];
        let mut count = 0usize;
        for ly in 0..y_max {
            let py = base_y + ly as f64 + 0.5;
            for lx in 0..x_max {
                let px = base_x + lx as f64 + 0.5;
                let (sx, sy) = ifd.pixel_to_crs.forward(px, py);
                let (lon, lat) = crs.to_lonlat_deg(sx, sy);
                if lon.is_finite() && lat.is_finite() && pm.contains(lon, lat) {
                    bits[ly * x_max + lx] = 1;
                    count += 1;
                }
            }
        }
        (bits, count)
    }

    // -------------------------------------------------------------------------
    // tile_probe_outside_polygon tests
    // -------------------------------------------------------------------------

    #[test]
    fn probe_rejects_disjoint_cardinal_directions() {
        // Tile covers lon [0, 10], lat [0, 10] (north-up: lat0 = 10, dlat = -1).
        let ifd = geo_ifd((0.0, 10.0), (1.0, -1.0), (10, 10), (10, 10));
        let crs = CrsModel::Geographic;

        // 15% pad on 10° span is 1.5°; place polygons well beyond that in each direction.
        let north = rect_mask(2.0, 15.0, 8.0, 20.0);
        let south = rect_mask(2.0, -10.0, 8.0, -5.0);
        let east = rect_mask(15.0, 2.0, 20.0, 8.0);
        let west = rect_mask(-10.0, 2.0, -5.0, 8.0);

        assert!(tile_probe_outside_polygon(&ifd, &crs, &north, 0, 0, 10, 10));
        assert!(tile_probe_outside_polygon(&ifd, &crs, &south, 0, 0, 10, 10));
        assert!(tile_probe_outside_polygon(&ifd, &crs, &east, 0, 0, 10, 10));
        assert!(tile_probe_outside_polygon(&ifd, &crs, &west, 0, 0, 10, 10));
    }

    #[test]
    fn probe_accepts_overlapping_and_within_pad() {
        // Tile covers lon [0, 10], lat [0, 10]; pad = 1.5°.
        let ifd = geo_ifd((0.0, 10.0), (1.0, -1.0), (10, 10), (10, 10));
        let crs = CrsModel::Geographic;

        let overlapping = rect_mask(4.0, 4.0, 6.0, 6.0);
        assert!(!tile_probe_outside_polygon(
            &ifd,
            &crs,
            &overlapping,
            0,
            0,
            10,
            10
        ));

        // Disjoint by 0.5° (< 1.5° pad) in lat and lon: probe must stay conservative (false).
        let near_north = rect_mask(2.0, 10.5, 8.0, 14.0);
        let near_east = rect_mask(10.5, 2.0, 14.0, 8.0);
        assert!(!tile_probe_outside_polygon(
            &ifd,
            &crs,
            &near_north,
            0,
            0,
            10,
            10
        ));
        assert!(!tile_probe_outside_polygon(
            &ifd,
            &crs,
            &near_east,
            0,
            0,
            10,
            10
        ));

        // Tiny tile (span = 1e-6°) exercises the 1e-4 minimum pad floor.
        let tiny_ifd = geo_ifd((0.0, 1e-6), (1e-7, -1e-7), (10, 10), (10, 10));
        let within_min_pad = rect_mask(5e-5, 0.0, 2e-4, 1e-5);
        let beyond_min_pad = rect_mask(5e-4, 0.0, 1e-3, 1e-5);
        assert!(!tile_probe_outside_polygon(
            &tiny_ifd,
            &crs,
            &within_min_pad,
            0,
            0,
            10,
            10
        ));
        assert!(tile_probe_outside_polygon(
            &tiny_ifd,
            &crs,
            &beyond_min_pad,
            0,
            0,
            10,
            10
        ));
    }

    #[test]
    fn probe_polar_guard_disables_rejection() {
        let crs = CrsModel::Geographic;
        // North polar tile reaching lat 88° (>= 85°).
        let north_pole_ifd = geo_ifd((0.0, 88.0), (1.0, -1.0), (10, 8), (10, 8));
        let equatorial_pm = rect_mask(0.0, -10.0, 10.0, 10.0);
        assert!(!tile_probe_outside_polygon(
            &north_pole_ifd,
            &crs,
            &equatorial_pm,
            0,
            0,
            10,
            8
        ));

        // South polar tile reaching lat -88° (<= -85°).
        let south_pole_ifd = geo_ifd((0.0, -80.0), (1.0, -1.0), (10, 8), (10, 8));
        assert!(!tile_probe_outside_polygon(
            &south_pole_ifd,
            &crs,
            &equatorial_pm,
            0,
            0,
            10,
            8
        ));
    }

    #[test]
    fn probe_wide_lon_span_skips_lon_reject_but_keeps_lat_reject() {
        // Tile spans 140° of longitude (-10..130), lat [0, 10].
        let ifd = geo_ifd((-10.0, 10.0), (14.0, -1.0), (10, 10), (10, 10));
        let crs = CrsModel::Geographic;

        // Disjoint in longitude, overlapping in latitude -> lon reject skipped (lon_span >= 120).
        let lon_disjoint = rect_mask(160.0, 2.0, 170.0, 8.0);
        assert!(!tile_probe_outside_polygon(
            &ifd,
            &crs,
            &lon_disjoint,
            0,
            0,
            10,
            10
        ));

        // Disjoint in latitude -> still rejected by lat check.
        let lat_disjoint = rect_mask(0.0, 40.0, 10.0, 50.0);
        assert!(tile_probe_outside_polygon(
            &ifd,
            &crs,
            &lat_disjoint,
            0,
            0,
            10,
            10
        ));
    }

    #[test]
    fn probe_antimeridian_jump_skips_lon_reject_but_keeps_lat_reject() {
        // UTM zone 60N (central meridian 177°E): easting straddling 180° -> -179°.
        let crs = CrsModel::from_epsg(32660).expect("UTM 60N");
        let (x_west, y_north) = crs.from_lonlat_deg(179.5, 1.0);
        let (x_east, y_south) = crs.from_lonlat_deg(-179.5, 0.0);
        let dx = (x_east - x_west) / 16.0;
        let dy = (y_south - y_north) / 16.0;
        let ifd = make_ifd(
            16,
            16,
            16,
            16,
            Affine2D::from_gdal([x_west, dx, 0.0, y_north, 0.0, dy]),
        );

        // Disjoint in longitude (e.g. lon 0..10), overlapping in latitude (0.2..0.8):
        // probe_antimeridian suppresses lon rejection -> returns false.
        let lon_disjoint = rect_mask(0.0, 0.2, 10.0, 0.8);
        assert!(!tile_probe_outside_polygon(
            &ifd,
            &crs,
            &lon_disjoint,
            0,
            0,
            16,
            16
        ));

        // Disjoint in latitude (20..30): lat check still rejects -> returns true.
        let lat_disjoint = rect_mask(179.0, 20.0, 180.0, 30.0);
        assert!(tile_probe_outside_polygon(
            &ifd,
            &crs,
            &lat_disjoint,
            0,
            0,
            16,
            16
        ));
    }

    #[test]
    fn probe_non_finite_projection_is_conservative() {
        let crs = CrsModel::Sinusoidal(Sinusoidal::new(Ellipsoid::WGS84, 0.0, 0.0, 0.0));
        // At lat 60°, half-width of sinusoidal lobe is ~10_000 km; place tile straddling x = 15_000 km
        // so corners fall outside the lobe and yield NaN.
        let (_, y60) = crs.from_lonlat_deg(0.0, 60.0);
        let ifd = make_ifd(
            16,
            16,
            16,
            16,
            Affine2D::from_gdal([8_000_000.0, 500_000.0, 0.0, y60, 0.0, -50_000.0]),
        );
        let far_pm = rect_mask(-100.0, -40.0, -90.0, -30.0);
        assert!(!tile_probe_outside_polygon(
            &ifd, &crs, &far_pm, 0, 0, 16, 16
        ));
    }

    #[test]
    fn probe_respects_nonzero_tile_indices() {
        // 4×4 tiles of 16×16 px, 0.5°/px -> each tile spans 8°×8°.
        // Tile (tx=2, ty=1) covers lon [16, 24], lat [16, 24] (lat0=32 -> row 16..32 => lat 24..16).
        let ifd = geo_ifd((0.0, 32.0), (0.5, -0.5), (64, 64), (16, 16));
        let crs = CrsModel::Geographic;
        let pm = rect_mask(18.0, 18.0, 22.0, 22.0);

        assert!(!tile_probe_outside_polygon(&ifd, &crs, &pm, 2, 1, 16, 16));
        assert!(tile_probe_outside_polygon(&ifd, &crs, &pm, 0, 0, 16, 16));
        assert!(tile_probe_outside_polygon(&ifd, &crs, &pm, 3, 3, 16, 16));
    }

    // -------------------------------------------------------------------------
    // build_tile_polygon_mask tests
    // -------------------------------------------------------------------------

    #[test]
    fn build_mask_full_tile_coverage() {
        let ifd = geo_ifd((0.0, 32.0), (1.0, -1.0), (32, 32), (32, 32));
        let crs = CrsModel::Geographic;
        let pm = rect_mask(-5.0, -5.0, 40.0, 40.0);

        let (bits, count) =
            build_tile_polygon_mask(&ifd, &crs, &pm, 0, 0, 32, 32).expect("tile covered");
        assert_eq!(bits.len(), 32 * 32);
        assert_eq!(count, 32 * 32);
        assert!(bits.iter().all(|&b| b == 1));
    }

    #[test]
    fn build_mask_partial_rect_exact_pixels_and_row_major_layout() {
        // 32×32 geographic tile: lon = lx + 0.5, lat = 32 - (ly + 0.5) = 31.5 - ly.
        let ifd = geo_ifd((0.0, 32.0), (1.0, -1.0), (32, 32), (32, 32));
        let crs = CrsModel::Geographic;
        // lon in [5, 15] -> lx in 5..15 (10 cols)
        // lat in [10, 20] -> 31.5 - ly in [10, 20] -> ly in 12..22 (10 rows)
        let pm = rect_mask(5.0, 10.0, 15.0, 20.0);

        let (bits, count) =
            build_tile_polygon_mask(&ifd, &crs, &pm, 0, 0, 32, 32).expect("partial overlap");
        assert_eq!(bits.len(), 32 * 32);
        assert_eq!(count, 100);
        for ly in 0..32 {
            for lx in 0..32 {
                let expected = u8::from((5..15).contains(&lx) && (12..22).contains(&ly));
                assert_eq!(
                    bits[ly * 32 + lx],
                    expected,
                    "mismatch at (lx={lx}, ly={ly})"
                );
            }
        }
    }

    #[test]
    fn build_mask_non_multiple_of_step_dimensions() {
        let crs = CrsModel::Geographic;
        let pm = rect_mask(2.0, 3.0, 18.0, 14.0);

        // Larger than STEP=16 and not divisible by 16.
        let ifd = geo_ifd((0.0, 19.0), (1.0, -1.0), (25, 19), (25, 19));
        let (bits, count) =
            build_tile_polygon_mask(&ifd, &crs, &pm, 0, 0, 25, 19).expect("25x19 mask");
        let (exp_bits, exp_count) = exact_tile_mask(&ifd, &crs, &pm, 0, 0, 25, 19);
        assert_eq!(bits.len(), 25 * 19);
        assert_eq!(count, exp_count);
        assert_eq!(bits, exp_bits);

        // Smaller than STEP=16.
        let small_ifd = geo_ifd((0.0, 10.0), (1.0, -1.0), (7, 5), (7, 5));
        let (s_bits, s_count) =
            build_tile_polygon_mask(&small_ifd, &crs, &pm, 0, 0, 7, 5).expect("7x5 mask");
        let (s_exp_bits, s_exp_count) = exact_tile_mask(&small_ifd, &crs, &pm, 0, 0, 7, 5);
        assert_eq!(s_bits.len(), 35);
        assert_eq!(s_count, s_exp_count);
        assert_eq!(s_bits, s_exp_bits);
    }

    #[test]
    fn build_mask_zero_dimensions_and_empty_polygon_return_none() {
        let ifd = geo_ifd((0.0, 16.0), (1.0, -1.0), (16, 16), (16, 16));
        let crs = CrsModel::Geographic;
        let pm = rect_mask(0.0, 0.0, 16.0, 16.0);

        assert!(build_tile_polygon_mask(&ifd, &crs, &pm, 0, 0, 0, 16).is_none());
        assert!(build_tile_polygon_mask(&ifd, &crs, &pm, 0, 0, 16, 0).is_none());

        let empty = PolygonMask::empty();
        assert!(build_tile_polygon_mask(&ifd, &crs, &empty, 0, 0, 16, 16).is_none());
    }

    #[test]
    fn build_mask_within_probe_pad_rejected_by_coarse_grid() {
        // Tile covers lon [0, 10], lat [0, 10].
        // Polygon at lon [10.5, 15.0], lat [2.0, 8.0] is within the 1.5° probe pad,
        // so tile_probe_outside_polygon returns false, but coarse grid rejects it.
        let ifd = geo_ifd((0.0, 10.0), (1.0, -1.0), (10, 10), (10, 10));
        let crs = CrsModel::Geographic;
        let pm = rect_mask(10.5, 2.0, 15.0, 8.0);

        assert!(!tile_probe_outside_polygon(&ifd, &crs, &pm, 0, 0, 10, 10));
        assert!(build_tile_polygon_mask(&ifd, &crs, &pm, 0, 0, 10, 10).is_none());
    }

    #[test]
    fn build_mask_bbox_overlap_but_zero_pixels_inside_returns_none() {
        // 16×16 tile covering lon [0, 16], lat [0, 16].
        // Tiny polygon strictly between pixel centers (pixel centers are at *.5):
        // lon [2.1, 2.4], lat [2.1, 2.4] contains no pixel center.
        let ifd = geo_ifd((0.0, 16.0), (1.0, -1.0), (16, 16), (16, 16));
        let crs = CrsModel::Geographic;
        let tiny_pm = rect_mask(2.1, 2.1, 2.4, 2.4);
        assert!(build_tile_polygon_mask(&ifd, &crs, &tiny_pm, 0, 0, 16, 16).is_none());

        // Concave L-shaped polygon whose bbox covers the tile [0..10, 0..10],
        // while the polygon itself only occupies the far L-arms outside [0..10, 0..10].
        let l_gj = serde_json::json!({
            "type": "Polygon",
            "coordinates": [[
                [-5.0, 12.0],
                [15.0, 12.0],
                [15.0, -5.0],
                [12.0, -5.0],
                [12.0, 10.5],
                [-5.0, 10.5],
                [-5.0, 12.0],
            ]]
        });
        let l_pm = PolygonMask::from_geojson(&l_gj).expect("valid L polygon").0;
        let small_tile = geo_ifd((0.0, 10.0), (1.0, -1.0), (10, 10), (10, 10));
        assert!(build_tile_polygon_mask(&small_tile, &crs, &l_pm, 0, 0, 10, 10).is_none());
    }

    #[test]
    fn build_mask_polygon_with_hole_excludes_interior() {
        let ifd = geo_ifd((0.0, 32.0), (1.0, -1.0), (32, 32), (32, 32));
        let crs = CrsModel::Geographic;
        let donut_gj = serde_json::json!({
            "type": "Polygon",
            "coordinates": [
                [[2.0, 2.0], [30.0, 2.0], [30.0, 30.0], [2.0, 30.0], [2.0, 2.0]],
                [[10.0, 10.0], [22.0, 10.0], [22.0, 22.0], [10.0, 22.0], [10.0, 10.0]]
            ]
        });
        let pm = PolygonMask::from_geojson(&donut_gj).expect("valid donut").0;

        let (bits, count) =
            build_tile_polygon_mask(&ifd, &crs, &pm, 0, 0, 32, 32).expect("donut mask");
        let (exp_bits, exp_count) = exact_tile_mask(&ifd, &crs, &pm, 0, 0, 32, 32);
        assert_eq!(count, 28 * 28 - 12 * 12);
        assert_eq!(count, exp_count);
        assert_eq!(bits, exp_bits);
    }

    #[test]
    fn build_mask_multipolygon_marks_disjoint_parts() {
        // 48×48 tile spans 3×3 coarse cells of 16 px; place two squares in opposite corners
        // so intermediate coarse cells exercise the cell-level bbox reject.
        let ifd = geo_ifd((0.0, 48.0), (1.0, -1.0), (48, 48), (48, 48));
        let crs = CrsModel::Geographic;
        let mp_gj = serde_json::json!({
            "type": "MultiPolygon",
            "coordinates": [
                [[[1.0, 1.0], [5.0, 1.0], [5.0, 5.0], [1.0, 5.0], [1.0, 1.0]]],
                [[[40.0, 40.0], [46.0, 40.0], [46.0, 46.0], [40.0, 46.0], [40.0, 40.0]]]
            ]
        });
        let pm = PolygonMask::from_geojson(&mp_gj).expect("valid multipolygon").0;

        let (bits, count) =
            build_tile_polygon_mask(&ifd, &crs, &pm, 0, 0, 48, 48).expect("multipolygon mask");
        let (exp_bits, exp_count) = exact_tile_mask(&ifd, &crs, &pm, 0, 0, 48, 48);
        assert_eq!(count, 4 * 4 + 6 * 6);
        assert_eq!(count, exp_count);
        assert_eq!(bits, exp_bits);
    }

    #[test]
    fn build_mask_nonzero_tile_indices() {
        // 64×64 image with 16×16 tiles, 1°/px; tile (2, 1) covers lon [32, 48], lat [32, 48]
        // (lat0 = 64 -> rows 16..32 => lat 48..32).
        let ifd = geo_ifd((0.0, 64.0), (1.0, -1.0), (64, 64), (16, 16));
        let crs = CrsModel::Geographic;
        let pm = rect_mask(35.0, 36.0, 45.0, 44.0);

        let (bits, count) =
            build_tile_polygon_mask(&ifd, &crs, &pm, 2, 1, 16, 16).expect("tile (2,1) mask");
        let (exp_bits, exp_count) = exact_tile_mask(&ifd, &crs, &pm, 2, 1, 16, 16);
        assert_eq!(count, 10 * 8);
        assert_eq!(count, exp_count);
        assert_eq!(bits, exp_bits);

        // Adjacent tile (1, 1) is disjoint.
        assert!(build_tile_polygon_mask(&ifd, &crs, &pm, 1, 1, 16, 16).is_none());
    }

    #[test]
    fn build_mask_projected_crs_epsg3857_and_utm() {
        // Web Mercator (EPSG:3857) around San Francisco.
        let merc = CrsModel::Epsg3857;
        let (mx0, my_top) = merc.from_lonlat_deg(-122.5, 37.85);
        let (mx1, my_bot) = merc.from_lonlat_deg(-122.3, 37.70);
        let merc_ifd = make_ifd(
            32,
            32,
            32,
            32,
            Affine2D::from_gdal([
                mx0,
                (mx1 - mx0) / 32.0,
                0.0,
                my_top,
                0.0,
                (my_bot - my_top) / 32.0,
            ]),
        );
        let sf_pm = rect_mask(-122.45, 37.74, -122.35, 37.81);
        let (m_bits, m_count) =
            build_tile_polygon_mask(&merc_ifd, &merc, &sf_pm, 0, 0, 32, 32).expect("3857 mask");
        let (m_exp_bits, m_exp_count) = exact_tile_mask(&merc_ifd, &merc, &sf_pm, 0, 0, 32, 32);
        assert!(m_count > 0);
        assert_eq!(m_count, m_exp_count);
        assert_eq!(m_bits, m_exp_bits);

        // WGS84 / UTM Zone 10N (EPSG:32610) over the same region.
        let utm = CrsModel::from_epsg(32610).expect("UTM 10N");
        let (ux0, uy_top) = utm.from_lonlat_deg(-122.5, 37.85);
        let (ux1, uy_bot) = utm.from_lonlat_deg(-122.3, 37.70);
        let utm_ifd = make_ifd(
            32,
            32,
            32,
            32,
            Affine2D::from_gdal([
                ux0,
                (ux1 - ux0) / 32.0,
                0.0,
                uy_top,
                0.0,
                (uy_bot - uy_top) / 32.0,
            ]),
        );
        let (u_bits, u_count) =
            build_tile_polygon_mask(&utm_ifd, &utm, &sf_pm, 0, 0, 32, 32).expect("UTM mask");
        let (u_exp_bits, u_exp_count) = exact_tile_mask(&utm_ifd, &utm, &sf_pm, 0, 0, 32, 32);
        assert!(u_count > 0);
        assert_eq!(u_count, u_exp_count);
        assert_eq!(u_bits, u_exp_bits);
    }

    #[test]
    fn build_mask_sinusoidal_non_finite_corner_fallback() {
        // Sinusoidal projection straddling the eastern lobe boundary at lat ~60°.
        let crs = CrsModel::Sinusoidal(Sinusoidal::new(Ellipsoid::WGS84, 0.0, 0.0, 0.0));
        let (x_in, y_top) = crs.from_lonlat_deg(165.0, 62.0);
        let (x_edge, y_bot) = crs.from_lonlat_deg(179.0, 58.0);
        // Extend past the eastern boundary so right-side corners are NaN.
        let x_out = x_edge + (x_edge - x_in);
        let ifd = make_ifd(
            24,
            24,
            24,
            24,
            Affine2D::from_gdal([
                x_in,
                (x_out - x_in) / 24.0,
                0.0,
                y_top,
                0.0,
                (y_bot - y_top) / 24.0,
            ]),
        );
        let pm = rect_mask(168.0, 58.5, 179.5, 61.5);

        let (bits, count) =
            build_tile_polygon_mask(&ifd, &crs, &pm, 0, 0, 24, 24).expect("sinusoidal mask");
        let (exp_bits, exp_count) = exact_tile_mask(&ifd, &crs, &pm, 0, 0, 24, 24);
        assert!(count > 0);
        assert!(count < 24 * 24);
        assert_eq!(count, exp_count);
        assert_eq!(bits, exp_bits);
    }

    #[test]
    fn build_mask_antimeridian_cell_exact_fallback() {
        // UTM zone 60N tile straddling ±180° longitude; cells crossing the antimeridian have
        // (c_max_lo - c_min_lo) > 180° and fall back to exact per-pixel projection.
        let crs = CrsModel::from_epsg(32660).expect("UTM 60N");
        let (x_west, y_north) = crs.from_lonlat_deg(179.5, 1.0);
        let (x_east, y_south) = crs.from_lonlat_deg(-179.5, 0.0);
        let ifd = make_ifd(
            24,
            24,
            24,
            24,
            Affine2D::from_gdal([
                x_west,
                (x_east - x_west) / 24.0,
                0.0,
                y_north,
                0.0,
                (y_south - y_north) / 24.0,
            ]),
        );

        // MultiPolygon with one part on the +179.6..+179.95 side and one on -179.95..-179.6.
        let mp_gj = serde_json::json!({
            "type": "MultiPolygon",
            "coordinates": [
                [[[179.6, 0.2], [179.95, 0.2], [179.95, 0.8], [179.6, 0.8], [179.6, 0.2]]],
                [[[-179.95, 0.2], [-179.6, 0.2], [-179.6, 0.8], [-179.95, 0.8], [-179.95, 0.2]]]
            ]
        });
        let pm = PolygonMask::from_geojson(&mp_gj).expect("antimeridian multipolygon").0;

        let (bits, count) =
            build_tile_polygon_mask(&ifd, &crs, &pm, 0, 0, 24, 24).expect("antimeridian mask");
        let (exp_bits, exp_count) = exact_tile_mask(&ifd, &crs, &pm, 0, 0, 24, 24);
        assert!(count > 0);
        assert_eq!(count, exp_count);
        assert_eq!(bits, exp_bits);
    }

    #[test]
    fn build_mask_polar_stereographic_high_latitude() {
        // EPSG:3413 (NSIDC Polar Stereographic North) centered over the North Pole.
        // A 16×16 tile (single coarse cell) around the pole spans > 180° in longitude across its
        // corners, exercising both the probe polar guard (p_max_lat >= 85°) and the cell-level
        // exact per-pixel fallback ((c_max_lo - c_min_lo) > 180°).
        let crs = CrsModel::from_epsg(3413).expect("EPSG:3413");
        let half = 200_000.0;
        let ifd = make_ifd(
            16,
            16,
            16,
            16,
            Affine2D::from_gdal([
                -half,
                (2.0 * half) / 16.0,
                0.0,
                half,
                0.0,
                -(2.0 * half) / 16.0,
            ]),
        );
        let pm = rect_mask(-60.0, 87.0, 60.0, 89.8);

        assert!(!tile_probe_outside_polygon(&ifd, &crs, &pm, 0, 0, 16, 16));
        let (bits, count) =
            build_tile_polygon_mask(&ifd, &crs, &pm, 0, 0, 16, 16).expect("polar mask");
        let (exp_bits, exp_count) = exact_tile_mask(&ifd, &crs, &pm, 0, 0, 16, 16);
        assert!(count > 0);
        assert_eq!(count, exp_count);
        assert_eq!(bits, exp_bits);

        // An equatorial polygon bypasses the probe polar guard (probe returns false)
        // and is cleanly rejected by the coarse-grid latitude check.
        let eq_pm = rect_mask(-10.0, -5.0, 10.0, 5.0);
        assert!(!tile_probe_outside_polygon(
            &ifd, &crs, &eq_pm, 0, 0, 16, 16
        ));
        assert!(build_tile_polygon_mask(&ifd, &crs, &eq_pm, 0, 0, 16, 16).is_none());
    }

    // -------------------------------------------------------------------------
    // build_tile_polygon_mask_strided tests
    // -------------------------------------------------------------------------

    #[test]
    fn strided_step_one_matches_full_mask() {
        let ifd = geo_ifd((0.0, 24.0), (1.0, -1.0), (32, 24), (32, 24));
        let crs = CrsModel::Geographic;
        let donut_gj = serde_json::json!({
            "type": "Polygon",
            "coordinates": [
                [[2.0, 2.0], [28.0, 2.0], [28.0, 22.0], [2.0, 22.0], [2.0, 2.0]],
                [[10.0, 8.0], [20.0, 8.0], [20.0, 16.0], [10.0, 16.0], [10.0, 8.0]]
            ]
        });
        let pm = PolygonMask::from_geojson(&donut_gj).expect("valid donut").0;

        let full = build_tile_polygon_mask(&ifd, &crs, &pm, 0, 0, 32, 24).expect("full");
        let strided = build_tile_polygon_mask_strided(&StridedTileMaskParams {
            ifd: &ifd,
            crs: &crs,
            pm: &pm,
            tx: 0,
            ty: 0,
            x_max: 32,
            y_max: 24,
            lx0: 0,
            ly0: 0,
            step: 1,
        })
        .expect("strided");

        assert_eq!(strided, full);
    }

    #[test]
    fn strided_step_and_offsets_exact_sampling() {
        let ifd = geo_ifd((0.0, 20.0), (1.0, -1.0), (20, 17), (20, 17));
        let crs = CrsModel::Geographic;
        let pm = rect_mask(3.0, 4.0, 16.0, 15.0);

        let params = StridedTileMaskParams {
            ifd: &ifd,
            crs: &crs,
            pm: &pm,
            tx: 0,
            ty: 0,
            x_max: 20,
            y_max: 17,
            lx0: 1,
            ly0: 2,
            step: 3,
        };
        let (bits, count) = build_tile_polygon_mask_strided(&params).expect("strided mask");

        // nx = (20 - 1).div_ceil(3) = 7 (lx = 1, 4, 7, 10, 13, 16, 19)
        // ny = (17 - 2).div_ceil(3) = 5 (ly = 2, 5, 8, 11, 14)
        assert_eq!(bits.len(), 7 * 5);

        let mut expected = Vec::with_capacity(35);
        let mut exp_count = 0usize;
        for ly in (2..17).step_by(3) {
            let lat = 20.0 - (ly as f64 + 0.5);
            for lx in (1..20).step_by(3) {
                let lon = lx as f64 + 0.5;
                let inside = u8::from(pm.contains(lon, lat));
                expected.push(inside);
                exp_count += inside as usize;
            }
        }
        assert_eq!(count, exp_count);
        assert_eq!(bits, expected);
    }

    #[test]
    fn strided_small_polygon_between_samples_returns_none() {
        // 1×1 pixel polygon covering only pixel (lx=1, ly=1) -> lon [1, 2], lat [14, 15].
        let ifd = geo_ifd((0.0, 16.0), (1.0, -1.0), (16, 16), (16, 16));
        let crs = CrsModel::Geographic;
        let pm = rect_mask(1.0, 14.0, 2.0, 15.0);

        // Full mask finds that single pixel.
        let (_, full_count) =
            build_tile_polygon_mask(&ifd, &crs, &pm, 0, 0, 16, 16).expect("full hits (1,1)");
        assert_eq!(full_count, 1);

        // Strided mask with step=4 starting at (0, 0) samples 0, 4, 8, 12 -> misses (1, 1).
        let strided = build_tile_polygon_mask_strided(&StridedTileMaskParams {
            ifd: &ifd,
            crs: &crs,
            pm: &pm,
            tx: 0,
            ty: 0,
            x_max: 16,
            y_max: 16,
            lx0: 0,
            ly0: 0,
            step: 4,
        });
        assert!(strided.is_none());
    }

    #[test]
    fn strided_disjoint_tile_and_empty_ranges_return_none() {
        let ifd = geo_ifd((0.0, 16.0), (1.0, -1.0), (16, 16), (16, 16));
        let crs = CrsModel::Geographic;

        let disjoint_pm = rect_mask(50.0, 50.0, 60.0, 60.0);
        assert!(
            build_tile_polygon_mask_strided(&StridedTileMaskParams {
                ifd: &ifd,
                crs: &crs,
                pm: &disjoint_pm,
                tx: 0,
                ty: 0,
                x_max: 16,
                y_max: 16,
                lx0: 0,
                ly0: 0,
                step: 2,
            })
            .is_none()
        );

        let overlapping_pm = rect_mask(0.0, 0.0, 16.0, 16.0);
        // lx0 == x_max -> nx == 0 -> None without panic.
        assert!(
            build_tile_polygon_mask_strided(&StridedTileMaskParams {
                ifd: &ifd,
                crs: &crs,
                pm: &overlapping_pm,
                tx: 0,
                ty: 0,
                x_max: 16,
                y_max: 16,
                lx0: 16,
                ly0: 0,
                step: 2,
            })
            .is_none()
        );
        // ly0 == y_max -> ny == 0 -> None without panic.
        assert!(
            build_tile_polygon_mask_strided(&StridedTileMaskParams {
                ifd: &ifd,
                crs: &crs,
                pm: &overlapping_pm,
                tx: 0,
                ty: 0,
                x_max: 16,
                y_max: 16,
                lx0: 0,
                ly0: 16,
                step: 2,
            })
            .is_none()
        );
    }

    #[test]
    fn strided_nonzero_tile_indices_and_projected_crs() {
        let merc = CrsModel::Epsg3857;
        let (mx0, my_top) = merc.from_lonlat_deg(-122.6, 37.9);
        let (mx1, my_bot) = merc.from_lonlat_deg(-122.2, 37.6);
        // 4×4 tiles of 16×16 px.
        let ifd = make_ifd(
            64,
            64,
            16,
            16,
            Affine2D::from_gdal([
                mx0,
                (mx1 - mx0) / 64.0,
                0.0,
                my_top,
                0.0,
                (my_bot - my_top) / 64.0,
            ]),
        );
        let pm = rect_mask(-122.52, 37.66, -122.38, 37.82);

        let params = StridedTileMaskParams {
            ifd: &ifd,
            crs: &merc,
            pm: &pm,
            tx: 1,
            ty: 2,
            x_max: 16,
            y_max: 16,
            lx0: 1,
            ly0: 0,
            step: 2,
        };
        let (bits, count) = build_tile_polygon_mask_strided(&params).expect("strided 3857");
        assert_eq!(bits.len(), 8 * 8);

        let (full_bits, _) = exact_tile_mask(&ifd, &merc, &pm, 1, 2, 16, 16);
        let mut exp_count = 0usize;
        let mut idx = 0usize;
        for ly in (0..16).step_by(2) {
            for lx in (1..16).step_by(2) {
                let exp = full_bits[ly * 16 + lx];
                assert_eq!(bits[idx], exp, "mismatch at (lx={lx}, ly={ly})");
                exp_count += exp as usize;
                idx += 1;
            }
        }
        assert!(count > 0);
        assert_eq!(count, exp_count);
    }

    #[test]
    fn strided_sinusoidal_skips_non_finite_samples() {
        let crs = CrsModel::Sinusoidal(Sinusoidal::new(Ellipsoid::WGS84, 0.0, 0.0, 0.0));
        let (x_in, y_top) = crs.from_lonlat_deg(165.0, 62.0);
        let (x_edge, y_bot) = crs.from_lonlat_deg(179.0, 58.0);
        let x_out = x_edge + (x_edge - x_in);
        let ifd = make_ifd(
            24,
            24,
            24,
            24,
            Affine2D::from_gdal([
                x_in,
                (x_out - x_in) / 24.0,
                0.0,
                y_top,
                0.0,
                (y_bot - y_top) / 24.0,
            ]),
        );
        let pm = rect_mask(168.0, 58.5, 179.5, 61.5);

        let (bits, count) = build_tile_polygon_mask_strided(&StridedTileMaskParams {
            ifd: &ifd,
            crs: &crs,
            pm: &pm,
            tx: 0,
            ty: 0,
            x_max: 24,
            y_max: 24,
            lx0: 0,
            ly0: 0,
            step: 2,
        })
        .expect("strided sinusoidal");

        let (full_bits, _) = exact_tile_mask(&ifd, &crs, &pm, 0, 0, 24, 24);
        assert_eq!(bits.len(), 12 * 12);
        let mut exp_count = 0usize;
        let mut idx = 0usize;
        for ly in (0..24).step_by(2) {
            for lx in (0..24).step_by(2) {
                let exp = full_bits[ly * 24 + lx];
                assert_eq!(bits[idx], exp);
                exp_count += exp as usize;
                idx += 1;
            }
        }
        assert!(count > 0);
        assert!(count < 12 * 12);
        assert_eq!(count, exp_count);
    }
}
