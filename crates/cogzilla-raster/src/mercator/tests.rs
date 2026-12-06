use super::*;

#[test]
fn ground_dxy_3857_scales_by_cos_lat() {
    // At z=12, y=2047/2048 straddles equator (~0 deg), cos(lat) ~ 1.0
    let eq = TileCoord { z: 12, x: 2048, y: 2048 };
    let (bx0, _, bx1, _) = tile_bounds_3857(eq);
    let raw_eq = (bx1 - bx0) / 256.0;
    let (gx_eq, gy_eq) = tile_ground_dxy_3857(eq, 256);
    assert!((gx_eq - gy_eq).abs() < 1e-12);
    assert!((gx_eq / raw_eq - 1.0).abs() < 1e-3);

    // At ~60 deg N (lat = 60 -> y = 1188 at z=12), ground pixel size is ~0.5 * raw_3857
    let (_, my60) = lonlat_deg_to_mercator(0.0, 60.0);
    let c60 = mercator_cos_lat(my60);
    assert!((c60 - 0.5).abs() < 1e-6, "cos(60 deg) expected 0.5, got {c60}");
}

#[test]
fn web_mercator_max_lat_matches_origin_shift() {
    let (_, max_lat) = mercator_to_lonlat_deg(0.0, ORIGIN_SHIFT);
    assert!(
        (WEB_MERCATOR_MAX_LAT - max_lat).abs() < 1e-12,
        "WEB_MERCATOR_MAX_LAT ({WEB_MERCATOR_MAX_LAT}) drifted from inverse ORIGIN_SHIFT ({max_lat})"
    );
    let (_, my) = lonlat_deg_to_mercator(0.0, WEB_MERCATOR_MAX_LAT);
    assert!(
        (my - ORIGIN_SHIFT).abs() < 1e-6,
        "forward WEB_MERCATOR_MAX_LAT ({my}) drifted from ORIGIN_SHIFT ({ORIGIN_SHIFT})"
    );
}

#[test]
fn tile_clamp_caps_latitudes_above_web_mercator_max_lat() {
    let (mx_pos, my_pos) = lonlat_deg_to_mercator(0.0, 86.0);
    assert_eq!(mx_pos, 0.0);
    assert!(
        (my_pos - ORIGIN_SHIFT).abs() < 1e-6,
        "expected tile-clamped northing ~{ORIGIN_SHIFT}, got {my_pos}"
    );

    let (mx_neg, my_neg) = lonlat_deg_to_mercator(0.0, -86.0);
    assert_eq!(mx_neg, 0.0);
    assert!(
        (my_neg + ORIGIN_SHIFT).abs() < 1e-6,
        "expected tile-clamped southing ~-{ORIGIN_SHIFT}, got {my_neg}"
    );
}

#[test]
fn checked_web_mercator_projects_above_tile_cap_and_rejects_poles() {
    let (mx, my) = lonlat_deg_to_mercator_checked(0.0, 86.0).unwrap();
    assert_eq!(mx, 0.0);
    assert!(
        (my - 21_396_567.252_405_386).abs() < 0.01,
        "northing was {my}"
    );

    let (_, my_neg) = lonlat_deg_to_mercator_checked(0.0, -86.0).unwrap();
    assert!(
        (my_neg + 21_396_567.252_405_386).abs() < 0.01,
        "southing was {my_neg}"
    );

    assert!(lonlat_deg_to_mercator_checked(0.0, 90.0).is_none());
    assert!(lonlat_deg_to_mercator_checked(0.0, -90.0).is_none());
    assert!(lonlat_deg_to_mercator_checked(0.0, 95.0).is_none());
    assert!(lonlat_deg_to_mercator_checked(0.0, -95.0).is_none());
    assert!(lonlat_deg_to_mercator_checked(f64::NAN, 0.0).is_none());
    assert!(lonlat_deg_to_mercator_checked(0.0, f64::INFINITY).is_none());
    assert!(lonlat_deg_to_mercator_checked(f64::NEG_INFINITY, 0.0).is_none());
    assert!(lonlat_deg_to_mercator_checked(0.0, f64::NAN).is_none());
    for sign in [-1.0, 1.0] {
        let (_, northing) = lonlat_deg_to_mercator_checked(0.0, sign * 89.99999999999999).unwrap();
        assert!((northing - sign * 232_758_972.51).abs() < 0.01, "{northing}");
    }
}

#[test]
fn tile_bounds_partition_world_and_children() {
    let (x0, y0, x1, y1) = tile_bounds_3857(TileCoord { z: 0, x: 0, y: 0 });
    assert!((x0 + ORIGIN_SHIFT).abs() < 1e-6);
    assert!((y0 + ORIGIN_SHIFT).abs() < 1e-6);
    assert!((x1 - ORIGIN_SHIFT).abs() < 1e-6);
    assert!((y1 - ORIGIN_SHIFT).abs() < 1e-6);

    // z=1 four quadrants partition z=0 cleanly
    let nw = tile_bounds_3857(TileCoord { z: 1, x: 0, y: 0 });
    let ne = tile_bounds_3857(TileCoord { z: 1, x: 1, y: 0 });
    let sw = tile_bounds_3857(TileCoord { z: 1, x: 0, y: 1 });
    let se = tile_bounds_3857(TileCoord { z: 1, x: 1, y: 1 });
    assert_eq!(nw.2, ne.0);
    assert_eq!(sw.2, se.0);
    assert_eq!(nw.1, sw.3);
    assert_eq!(ne.1, se.3);
    assert!((nw.2).abs() < 1e-9);
    assert!((nw.1).abs() < 1e-9);
    assert_eq!(nw.0, x0);
    assert_eq!(ne.2, x1);
    assert_eq!(sw.1, y0);
    assert_eq!(nw.3, y1);
}

#[test]
fn mercator_forward_inverse_roundtrip_and_scale_clamping() {
    for &(lon, lat) in &[
        (0.0, 0.0),
        (-180.0, -WEB_MERCATOR_MAX_LAT),
        (180.0, WEB_MERCATOR_MAX_LAT),
        (-122.4194, 37.7749),
        (151.2093, -33.8688),
    ] {
        let (mx, my) = lonlat_deg_to_mercator(lon, lat);
        let (mx_chk, my_chk) = lonlat_deg_to_mercator_checked(lon, lat).unwrap();
        assert!((mx - mx_chk).abs() < 1e-9);
        assert!((my - my_chk).abs() < 1e-9);

        let (lon_back, lat_back) = mercator_to_lonlat_deg(mx, my);
        assert!((lon_back - lon).abs() < 1e-11, "lon={lon}, got={lon_back}");
        assert!((lat_back - lat).abs() < 1e-11, "lat={lat}, got={lat_back}");

        let (lon_r, lat_r) = mercator_to_lonlat_rad(mx, my);
        assert!((lon_r - lon.to_radians()).abs() < 1e-12);
        assert!((lat_r - lat.to_radians()).abs() < 1e-12);
    }

    // mercator_cos_lat: 1.0 at equator, symmetric, clamped >= 1e-6 near poles
    assert!((mercator_cos_lat(0.0) - 1.0).abs() < 1e-15);
    assert!(
        (mercator_cos_lat(5_000_000.0) - mercator_cos_lat(-5_000_000.0)).abs() < 1e-15,
        "mercator_cos_lat should be symmetric across the equator"
    );
    assert_eq!(mercator_cos_lat(1e12), 1e-6);
    assert_eq!(mercator_cos_lat(-1e12), 1e-6);

    // tile_ground_dxy_3857 handles n=0 without panicking/Inf, and halves when n doubles
    let t = TileCoord { z: 8, x: 100, y: 80 };
    let (dx0, dy0) = tile_ground_dxy_3857(t, 0);
    let (dx1, dy1) = tile_ground_dxy_3857(t, 1);
    assert!(dx0.is_finite() && dx0 > 0.0);
    assert_eq!((dx0, dy0), (dx1, dy1));
    let (dx256, _) = tile_ground_dxy_3857(t, 256);
    let (dx512, _) = tile_ground_dxy_3857(t, 512);
    assert!((dx256 - 2.0 * dx512).abs() < 1e-9);
}
