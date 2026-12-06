use super::*;
use cogzilla_tiff::IfdMeta;

fn sq(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<Vec<(f64, f64)>> {
    vec![vec![(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]]
}

#[test]
fn dda_stops_at_floor_cell_of_terminal_corner_in_both_directions() {
    for (a, b) in [((0.5, 3.5), (2.0, 2.0)), ((2.0, 2.0), (0.5, 3.5))] {
        let mut cells = Vec::new();
        TouchedRasterizer::new(RasterWindow::full(5, 5), TouchedPolicy::Burn, |x, y| {
            cells.push((x, y));
        })
        .segment(a, b);
        cells.sort_unstable();
        assert_eq!(cells, [(0, 3), (1, 2), (2, 2)]);
    }
}

#[test]
fn far_line_endpoints_preserve_whole_pixel_lengths() {
    let a = (0.0, 0.5);
    let b = (2.0_f64.powi(50), 0.5);
    for line in [vec![a, b], vec![b, a]] {
        assert_eq!(rasterize_exact_coverage(&[], &[line], &[], 0, 0, 4, 1), [1.0; 4]);
    }
}

#[test]
fn clipping_keeps_exact_diagonal_on_grid_corners() {
    let line = vec![(-2.0, -2.0), (2.5, 2.5)];
    let cov = rasterize_exact_coverage(&[], &[line], &[], 0, 0, 2, 2);
    assert_eq!(cov, [2.0_f64.sqrt(), 0.0, 0.0, 2.0_f64.sqrt()]);
}

#[test]
fn short_crossing_emits_ordered_spans_in_offset_window() {
    let a = (10.0_f64.next_down(), 7.5);
    let b = (10.0_f64.next_up(), 7.5);
    let edge = (10.0, 7.5);
    for (from, to, first, last) in [(a, b, 9, 10), (b, a, 10, 9)] {
        let mut spans = Vec::new();
        visit_segment_cells(
            (9..11, 7..8),
            from,
            to,
            SegmentBoundary::PositiveLength,
            |col, row, entry, exit| spans.push((col, row, entry, exit)),
        );
        assert_eq!(spans, [(first, 7, from, edge), (last, 7, edge, to)]);
    }
}

#[test]
fn translated_unit_cell_keeps_its_orientation_and_coverage() {
    for origin in [0, 100_000_000] {
        let a = origin as f64;
        let poly = sq(a, a, a + 1.0, a + 1.0);
        assert_eq!(ring_area_px(&poly[0]), 1.0);
        assert_eq!(rasterize_exact_coverage(&[poly], &[], &[], origin, origin, 1, 1), [1.0]);
    }
}

#[test]
fn rotated_ifd_longitude_wrap_reaches_bottom_row() {
    let ifd = test_ifd(2, 2, Affine2D::from_gdal([178.0, 0.1, 2.0, 2.0, 0.0, -1.0]));
    let pm = mask_from_geom("Point", serde_json::json!([-178.95, 0.5]));
    let window = project_mask_to_ifd(&pm, &CrsModel::Geographic, &ifd, true, false, 1).unwrap();
    let (x, y) = window.pts_px[0];
    assert!((x - 0.5).abs() < 1e-10 && (y - 1.5).abs() < 1e-10);
    assert_eq!((window.c0, window.c1, window.r0, window.r1), (0, 2, 1, 2));
}

#[test]
fn union_area_counts_overlap_once_inside_the_window() {
    let polys = vec![sq(1.0, 1.0, 6.0, 6.0), sq(4.0, 4.0, 9.0, 9.0)];
    let cov = rasterize_exact_coverage(&polys, &[], &[], 0, 0, 10, 10);
    let parts = polygon_total_area_px(&polys);
    assert_eq!(parts, 50.0);
    let union = polygon_union_area_px(&polys, parts, None, Some(&cov), 0, 0, 10, 10);
    assert!((union - 46.0).abs() < 1e-9, "{union}");
    // Without the window coverage it rasterizes the extent itself and agrees.
    let union = polygon_union_area_px(&polys, parts, None, None, 0, 0, 10, 10);
    assert!((union - 46.0).abs() < 1e-9, "{union}");
}

#[test]
fn union_area_counts_overlap_once_outside_the_window() {
    // Two identical 20x10 parts over a 10x10 window: the union is 200, not 400 or 300.
    let polys = vec![sq(0.0, 0.0, 20.0, 10.0), sq(0.0, 0.0, 20.0, 10.0)];
    let cov = rasterize_exact_coverage(&polys, &[], &[], 0, 0, 10, 10);
    let union =
        polygon_union_area_px(&polys, polygon_total_area_px(&polys), None, Some(&cov), 0, 0, 10, 10);
    assert!((union - 200.0).abs() < 1e-9, "{union}");
}

#[test]
fn bounded_union_burn_matches_full_grid_at_fractional_edges() {
    for (w, h) in [(311, 257), (35001, 2)] {
        let polys = vec![
            vec![vec![(0.25, 0.5), (w as f64 - 0.75, 1.25), (3.75, h as f64)]],
            sq(1.25, 0.25, w as f64 - 1.5, 1.75),
        ];
        let full = rasterize_exact_coverage(&polys, &[], &[], 0, 0, w, h);
        let expected: f64 = full.iter().sum();
        assert!((sum_union_coverage(&polys, w, h) - expected).abs() < 1e-9);
    }
}

#[test]
fn union_area_on_a_coarsened_extent() {
    // 6000x3000 extent exceeds the 2048² grid, so it is measured on 3x3-pixel cells; edges
    // on multiples of 3 keep the cells whole and the result exact.
    let polys = vec![sq(0.0, 0.0, 3000.0, 3000.0), sq(1500.0, 0.0, 6000.0, 3000.0)];
    let union = polygon_union_area_px(&polys, polygon_total_area_px(&polys), None, None, 0, 0, 10, 10);
    assert!((union - 6000.0 * 3000.0).abs() < 1e-3, "{union}");
}

#[test]
fn union_area_single_part_uses_the_parts_area() {
    let one = vec![sq(0.0, 0.0, 30.0, 10.0)];
    assert_eq!(polygon_union_area_px(&one, 300.0, None, None, 0, 0, 10, 10), 300.0);
    assert_eq!(polygon_union_area_px(&[], 300.0, None, None, 0, 0, 10, 10), 300.0);
}

#[test]
fn union_area_grid_stays_bounded_for_extreme_aspect_ratios() {
    // A 1e9 x 1 extent: the square-root scale alone would leave a 62.5M-cell grid. The strip is
    // thinner than one coarse cell, so the overlap is below clamped-coverage precision and the
    // result only has to stay within one part's area and the parts' sum.
    let polys = vec![sq(0.0, 0.0, 1e9, 1.0), sq(0.0, 0.5, 1e9, 1.0)];
    let union = polygon_union_area_px(&polys, 1.5e9, None, None, 0, 0, 10, 10);
    assert!((1e9 - 1.0..=1.5e9 + 1.0).contains(&union), "{union}");
}

#[test]
fn union_area_folds_parts_a_turn_apart_on_a_periodic_grid() {
    // One pixel per degree: a turn is 360 columns.
    let p = Some(360.0);
    // [-20, -10] and [340, 350] are the same ground: 100 px, not 200.
    let same = vec![sq(-20.0, 10.0, -10.0, 20.0), sq(340.0, 10.0, 350.0, 20.0)];
    let union = polygon_union_area_px(&same, 200.0, p, None, 0, 0, 360, 30);
    assert!((union - 100.0).abs() < 1e-9, "{union}");
    // [-10, 10] and [350, 355] overlap on [-10, -5]: 200 px.
    let straddle = vec![sq(-10.0, 10.0, 10.0, 20.0), sq(350.0, 10.0, 355.0, 20.0)];
    let union = polygon_union_area_px(&straddle, 250.0, p, None, 0, 0, 360, 30);
    assert!((union - 200.0).abs() < 1e-9, "{union}");
    // Disjoint parts more than a turn apart in total extent stay disjoint: 200 px.
    let apart = vec![sq(-20.0, 10.0, -10.0, 20.0), sq(300.0, 10.0, 310.0, 20.0)];
    let union = polygon_union_area_px(&apart, 200.0, p, None, 0, 0, 360, 30);
    assert!((union - 200.0).abs() < 1e-9, "{union}");
    // Without a period the parts are measured as written.
    let union = polygon_union_area_px(&same, 200.0, None, None, 0, 0, 360, 30);
    assert!((union - 200.0).abs() < 1e-9, "{union}");
    // A fractional period is not folded.
    let union = polygon_union_area_px(&same, 200.0, Some(359.5), None, 0, 0, 360, 30);
    assert!((union - 200.0).abs() < 1e-9, "{union}");
}

#[test]
fn union_area_folds_on_a_coarsened_turn() {
    // 0.01° pixels: a turn is 36,000 columns and the 36,000 x 200 grid is coarsened by a
    // divisor of 36,000. Parts [-20, -10]° and [340, 350]° are the same ground.
    let p = Some(36_000.0);
    let same = vec![sq(-2000.0, 0.0, -1000.0, 200.0), sq(34_000.0, 0.0, 35_000.0, 200.0)];
    let union = polygon_union_area_px(&same, 400_000.0, p, None, 0, 0, 36_000, 200);
    assert!((union - 200_000.0).abs() < 1e-3, "{union}");
}

#[test]
fn one_column_turn_folds_a_tall_extent() {
    let height = 2.0 * UNION_AREA_MAX_CELLS;
    let polys = vec![sq(0.0, 0.0, 1.0, height), sq(1.0, 0.0, 2.0, height)];
    let union = polygon_union_area_px(&polys, 2.0 * height, Some(1.0), None, 0, 0, 1, 1);
    assert_eq!(union, height);
}

#[test]
fn union_area_bounds_copies_for_a_multi_turn_part() {
    let polys = vec![sq(0.0, 0.0, 1e12, 1.0), sq(0.0, 1.0, 1.0, 2.0)];
    let union = polygon_union_area_px(&polys, 1e12 + 1.0, Some(1.0), None, 0, 0, 1, 1);
    assert_eq!(union, 2.0);
}

#[test]
fn lon_period_px_needs_a_geographic_unrotated_grid() {
    let aff = |a: f64, b: f64| Affine2D { a, b, c: 0.0, d: 0.0, e: -1.0, f: 0.0 };
    assert_eq!(lon_period_px(&aff(0.5, 0.0), true), Some(720.0));
    assert_eq!(lon_period_px(&aff(-0.5, 0.0), true), Some(720.0));
    assert_eq!(lon_period_px(&aff(0.5, 0.0), false), None);
    assert_eq!(lon_period_px(&aff(0.5, 0.1), true), None);
}

#[test]
fn planar_parts_keep_one_unshifted_copy_per_part() {
    let a = sq(-10.0, 0.0, 10.0, 10.0);
    let a360 = sq(350.0, 0.0, 370.0, 10.0);
    let w360 = sq(340.0, 0.0, 350.0, 10.0);
    let mut planar = PlanarParts::new(3, None);
    // Straddling part: shifts [0, 360]; the unshifted copy is reused.
    planar.add(&[0.0, 360.0], &[a.clone(), a360.clone()], |_| unreachable!());
    // Same part again: an identical copy, so the union counts it once.
    planar.add(&[0.0, 360.0], &[a.clone(), a360], |_| unreachable!());
    // Part only reachable shifted: projected again without the shift.
    planar.add(&[360.0], &[w360], |s| {
        assert_eq!(s, 0.0);
        sq(-20.0, 0.0, -10.0, 10.0)
    });
    assert_eq!(planar.polys_px.len(), 3);
    assert!(!planar.coverage_matches());
    let union = polygon_union_area_px(&planar.polys_px, 500.0, None, None, 0, 0, 10, 10);
    assert!((union - 300.0).abs() < 1e-9, "{union}");

    let mut single = PlanarParts::new(1, None);
    single.add(&[0.0], &[a], |_| unreachable!());
    assert!(single.polys_px.is_empty());
    assert!(single.coverage_matches());
}

#[test]
fn planar_parts_align_mixed_periodic_longitude_frames() {
    // On a 0..360° raster, [-20,-10]x[10,20] (shifted +360 -> [340,350]x[10,20]) and
    // [340,350]x[10,20] (unshifted) represent the exact same footprint. Their union must be
    // 100 px², not 200 px².
    let footprint = sq(340.0, 10.0, 350.0, 20.0);
    let mut planar = PlanarParts::new(2, None);
    planar.add(&[360.0], std::slice::from_ref(&footprint), |_| sq(-20.0, 10.0, -10.0, 20.0));
    planar.add(&[0.0], &[footprint], |_| unreachable!());
    assert_eq!(planar.polys_px.len(), 2);
    let union = polygon_union_area_px(&planar.polys_px, 200.0, None, None, 340, 10, 350, 20);
    assert!((union - 100.0).abs() < 1e-9, "expected 100.0, got {union}");
}

fn test_ifd(width: u32, height: u32, p2c: Affine2D) -> IfdMeta {
    cogzilla_tiff::fixture::IfdMetaBuilder::new(width, height)
        .pixel_to_crs(p2c)
        .build()
}

#[test]
fn ring_lon_shifts_matches_cog_grids() {
    // 0..360 geographic raster (1° pixels)
    let p2c_0_360 = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1.0,
        f: 90.0,
    };
    let ifd_0_360 = test_ifd(360, 180, p2c_0_360);

    let west_ring = [(-120.0, 30.0), (-110.0, 30.0), (-110.0, 40.0), (-120.0, 40.0), (-120.0, 30.0)];
    assert_eq!(ring_lon_shifts(&west_ring, (0.0, 360.0)), vec![360.0]);
    assert_eq!(geo_ring_lon_shifts(&west_ring, &ifd_0_360, true), vec![360.0]);

    let prime_meridian_ring = [(-10.0, 10.0), (10.0, 10.0), (10.0, 20.0), (-10.0, 20.0), (-10.0, 10.0)];
    assert_eq!(ring_lon_shifts(&prime_meridian_ring, (0.0, 360.0)), vec![0.0, 360.0]);
    assert_eq!(geo_ring_lon_shifts(&prime_meridian_ring, &ifd_0_360, true), vec![0.0, 360.0]);

    // Projected CRS (EPSG:3857) always returns [0.0]
    let p2c_merc = Affine2D {
        a: 1000.0,
        b: 0.0,
        c: -100_000.0,
        d: 0.0,
        e: -1000.0,
        f: 100_000.0,
    };
    let ifd_merc = test_ifd(200, 200, p2c_merc);
    assert_eq!(geo_ring_lon_shifts(&west_ring, &ifd_merc, false), vec![0.0]);
}

#[test]
fn densify_ring_lonlat_with_matches_cog_grids() {
    // 1. Projected Web Mercator grid (densify_lonlat = true)
    let p2c_merc = Affine2D {
        a: 1000.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1000.0,
        f: 6_000_000.0,
    };
    let c2p_merc = p2c_merc.invert().unwrap();
    let ring_merc = [(0.5, 45.0), (1.0, 45.0), (1.0, 45.5), (0.5, 45.5), (0.5, 45.0)];
    let cog_pts = densify_ring_lonlat_to_pixel(
        &ring_merc,
        &RingToPixelOpts {
            crs: &CrsModel::Epsg3857,
            crs_to_pixel: &c2p_merc,
            gcp_poly: None,
            is_geo_dataset: false,
            densify_lonlat: true,
            lon_shift_deg: 0.0,
            total_vertices_hint: ring_merc.len(),
        },
    );
    let closure_pts = densify_ring_lonlat_with(&ring_merc, true, ring_merc.len(), |lon, lat| {
        let (sx, sy) = CrsModel::Epsg3857.from_lonlat_deg(lon, lat);
        Some(c2p_merc.forward(sx, sy))
    });
    assert!(cog_pts.len() > ring_merc.len(), "projected ring should be densified");
    assert_eq!(cog_pts, closure_pts);

    // 2. Returning None from project_lonlat emits (NaN, NaN)
    let out_none = densify_ring_lonlat_with(&[(0.0, 0.0), (1.0, 0.0)], false, 2, |lon, _| {
        if lon > 0.5 { None } else { Some((1.0 + 1e-9, 2.0 - 1e-9)) }
    });
    assert_eq!(out_none[0], (1.0, 2.0));
    assert!(out_none[1].0.is_nan() && out_none[1].1.is_nan());
}

#[test]
fn rasterize_all_touched_empty_oob_hole_and_bitset_parity() {
    let geo = CrsModel::Geographic;
    let bbox = [0.0, 0.0, 10.0, 10.0];

    // 1. Empty mask & zero dimensions
    let empty = PolygonMask::empty();
    assert_eq!(empty.rasterize_all_touched(4, 4, bbox, &geo), vec![false; 16]);
    assert_eq!(empty.rasterize_all_touched_bits(4, 4, bbox, &geo).1, 0);
    assert!(empty.rasterize_all_touched(0, 4, bbox, &geo).is_empty());
    assert!(empty.rasterize_all_touched(4, 0, bbox, &geo).is_empty());

    // 2. Out-of-bounds polygon leaves mask all false
    let (oob, _) = PolygonMask::from_geojson(&serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[20.0, 20.0], [25.0, 20.0], [25.0, 25.0], [20.0, 25.0], [20.0, 20.0]]]
    }))
    .unwrap();
    assert!(oob.rasterize_all_touched(10, 10, bbox, &geo).iter().all(|&b| !b));
    assert_eq!(oob.rasterize_all_touched_bits(10, 10, bbox, &geo).1, 0);

    // 3. Multi-ring polygon with hole: hole center is false, bitset matches bool mask bit-for-bit
    let (donut, _) = PolygonMask::from_geojson(&serde_json::json!({
        "type": "Polygon",
        "coordinates": [
            [[1.0, 1.0], [9.0, 1.0], [9.0, 9.0], [1.0, 9.0], [1.0, 1.0]],
            [[3.0, 3.0], [7.0, 3.0], [7.0, 7.0], [3.0, 7.0], [3.0, 3.0]]
        ]
    }))
    .unwrap();
    let bools = donut.rasterize_all_touched(10, 10, bbox, &geo);
    let (bits, covered) = donut.rasterize_all_touched_bits(10, 10, bbox, &geo);
    // Center pixel (5, 5) is strictly inside the hole [3..7]x[3..7]
    assert!(!bools[5 * 10 + 5]);
    // Outer ring pixel (2, 2) is inside the donut
    assert!(bools[2 * 10 + 2]);
    assert_eq!(covered, bools.iter().filter(|&&b| b).count());
    for (i, &b) in bools.iter().enumerate() {
        let bit_set = (bits[i / 32] & (1u32 << (i % 32))) != 0;
        assert_eq!(bit_set, b, "bitset mismatch at pixel {i}");
    }
}

fn mask_from_geom(gtype: &str, coords: serde_json::Value) -> PolygonMask {
    PolygonMask::from_geojson(&serde_json::json!({ "type": gtype, "coordinates": coords }))
        .unwrap()
        .0
}

fn touched_cells(mask: &[bool], width: usize) -> Vec<(usize, usize)> {
    mask.iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some((i % width, i / width)))
        .collect()
}

#[test]
fn rasterize_all_touched_wraps_antimeridian_lines_and_points() {
    let geo = CrsModel::Geographic;
    // [0, 360] geographic grid covering longitudes 200..260 (equivalent to -160..-100).
    let bbox_360 = [200.0, 20.0, 260.0, 50.0];
    let pt = mask_from_geom("Point", serde_json::json!([-120.0, 35.0]));
    let pt_mask = pt.rasterize_all_touched(60, 30, bbox_360, &geo);
    // lon=-120 + 360 = 240 => col 40; lat=35 => row 15
    assert!(pt_mask[15 * 60 + 40], "point at -120° must wrap onto 240° in [200, 260]");
    assert_eq!(pt_mask.iter().filter(|&&b| b).count(), 1);

    // Full-period [0, 360] grid: point at 0° must burn only col 0 (not both col 0 and col 359).
    let prime_pt = mask_from_geom("Point", serde_json::json!([0.0, 0.0]));
    let full_mask = prime_pt.rasterize_all_touched(360, 180, [0.0, -90.0, 360.0, 90.0], &geo);
    assert_eq!(touched_cells(&full_mask, 360), vec![(0, 90)]);

    // Horizontal line at lat=35.5° (row 14) from -150° to -110° => cols 10..=50.
    let line = mask_from_geom("LineString", serde_json::json!([[-150.0, 35.5], [-110.0, 35.5]]));
    let line_mask = line.rasterize_all_touched(60, 30, bbox_360, &geo);
    let expected: Vec<(usize, usize)> = (10..=50).map(|c| (c, 14)).collect();
    assert_eq!(touched_cells(&line_mask, 60), expected);
}

#[test]
fn rasterize_all_touched_densifies_curved_crs_lines() {
    // Constant-latitude parallel (lat=70°, lon=-30..30) in North Polar Stereographic (EPSG:3413)
    // curves strongly; its projected midpoint (0°, 70°) must be touched.
    let polar = CrsModel::from_epsg(3413).unwrap();
    let (x0, y0) = polar.from_lonlat_deg(-30.0, 70.0);
    let (x1, y1) = polar.from_lonlat_deg(30.0, 70.0);
    let (xm, ym) = polar.from_lonlat_deg(0.0, 70.0);
    let min_x = x0.min(x1).min(xm) - 50_000.0;
    let max_x = x0.max(x1).max(xm) + 50_000.0;
    let min_y = y0.min(y1).min(ym) - 50_000.0;
    let max_y = y0.max(y1).max(ym) + 50_000.0;
    let (w, h) = (128, 128);
    let polar_bbox = [min_x, min_y, max_x, max_y];
    let arc = mask_from_geom("LineString", serde_json::json!([[-30.0, 70.0], [30.0, 70.0]]));
    let arc_mask = arc.rasterize_all_touched(w, h, polar_bbox, &polar);
    let proj = GridProjector::from_bbox(polar_bbox, w, h, &polar).unwrap();
    let (mc, mr) = proj.target_to_pixel(xm, ym);
    let (cc, cr) = (mc.floor() as usize, mr.floor() as usize);
    assert!(
        arc_mask[cr * w + cc],
        "densified curved-CRS line must touch projected midpoint pixel ({cc}, {cr})"
    );
}
