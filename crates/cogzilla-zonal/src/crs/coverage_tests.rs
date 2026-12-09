use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;
use exactcover::{PolygonMask, densify_ring_lonlat_with};

use super::super::*;


#[test]
fn rotated_ifd_longitude_wrap_reaches_bottom_row() {
    let ifd = test_ifd(2, 2, Affine2D::from_gdal([178.0, 0.1, 2.0, 2.0, 0.0, -1.0]));
    let pm = mask_from_geom("Point", serde_json::json!([-178.95, 0.5]));
    let window = project_mask_to_grid(&pm, &CrsModel::Geographic, &ifd, true, false, 1).unwrap();
    let (x, y) = window.pts_px[0];
    assert!((x - 0.5).abs() < 1e-10 && (y - 1.5).abs() < 1e-10);
    assert_eq!((window.c0, window.c1, window.r0, window.r1), (0, 2, 1, 2));
}

fn test_ifd(width: u32, height: u32, p2c: Affine2D) -> GridDesc<'static> {
    GridDesc { width, height, pixel_to_crs: p2c, gcp_poly: None }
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
    assert_eq!(empty.rasterize_all_touched_in_crs(4, 4, bbox, &geo), vec![false; 16]);
    assert_eq!(empty.rasterize_all_touched_bits_in_crs(4, 4, bbox, &geo).1, 0);
    assert!(empty.rasterize_all_touched_in_crs(0, 4, bbox, &geo).is_empty());
    assert!(empty.rasterize_all_touched_in_crs(4, 0, bbox, &geo).is_empty());

    // 2. Out-of-bounds polygon leaves mask all false
    let (oob, _) = PolygonMask::from_geojson_in_crs(&serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[20.0, 20.0], [25.0, 20.0], [25.0, 25.0], [20.0, 25.0], [20.0, 20.0]]]
    }), None)
    .unwrap();
    assert!(oob.rasterize_all_touched_in_crs(10, 10, bbox, &geo).iter().all(|&b| !b));
    assert_eq!(oob.rasterize_all_touched_bits_in_crs(10, 10, bbox, &geo).1, 0);

    // 3. Multi-ring polygon with hole: hole center is false, bitset matches bool mask bit-for-bit
    let (donut, _) = PolygonMask::from_geojson_in_crs(&serde_json::json!({
        "type": "Polygon",
        "coordinates": [
            [[1.0, 1.0], [9.0, 1.0], [9.0, 9.0], [1.0, 9.0], [1.0, 1.0]],
            [[3.0, 3.0], [7.0, 3.0], [7.0, 7.0], [3.0, 7.0], [3.0, 3.0]]
        ]
    }), None)
    .unwrap();
    let bools = donut.rasterize_all_touched_in_crs(10, 10, bbox, &geo);
    let (bits, covered) = donut.rasterize_all_touched_bits_in_crs(10, 10, bbox, &geo);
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
    PolygonMask::from_geojson_in_crs(
        &serde_json::json!({ "type": gtype, "coordinates": coords }),
        None,
    )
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
    let pt_mask = pt.rasterize_all_touched_in_crs(60, 30, bbox_360, &geo);
    // lon=-120 + 360 = 240 => col 40; lat=35 => row 15
    assert!(pt_mask[15 * 60 + 40], "point at -120° must wrap onto 240° in [200, 260]");
    assert_eq!(pt_mask.iter().filter(|&&b| b).count(), 1);

    // Full-period [0, 360] grid: point at 0° must burn only col 0 (not both col 0 and col 359).
    let prime_pt = mask_from_geom("Point", serde_json::json!([0.0, 0.0]));
    let full_mask = prime_pt.rasterize_all_touched_in_crs(360, 180, [0.0, -90.0, 360.0, 90.0], &geo);
    assert_eq!(touched_cells(&full_mask, 360), vec![(0, 90)]);

    // Horizontal line at lat=35.5° (row 14) from -150° to -110° => cols 10..=50.
    let line = mask_from_geom("LineString", serde_json::json!([[-150.0, 35.5], [-110.0, 35.5]]));
    let line_mask = line.rasterize_all_touched_in_crs(60, 30, bbox_360, &geo);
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
    let arc_mask = arc.rasterize_all_touched_in_crs(w, h, polar_bbox, &polar);
    let mc = (xm - min_x) / (max_x - min_x) * w as f64;
    let mr = (max_y - ym) / (max_y - min_y) * h as f64;
    let (cc, cr) = (mc.floor() as usize, mr.floor() as usize);
    assert!(
        arc_mask[cr * w + cc],
        "densified curved-CRS line must touch projected midpoint pixel ({cc}, {cr})"
    );
}
