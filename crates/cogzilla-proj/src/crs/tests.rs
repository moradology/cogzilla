//! Unit tests for `cogzilla_proj::crs` and `cogzilla_proj::plan`.

use super::*;
use crate::SweepAxis;
use crate::plan::CoordPlan;
use crate::zoom::zoom_for_res;

#[test]
fn adaptive_low_zoom_matches_exact_projection_within_0_1_px() {
    let cases: &[(u16, Affine2D, u32, u32, TileCoord)] = &[
        (
            32610,
            Affine2D { a: 30.0, b: 0.0, c: 500_000.0, d: 0.0, e: -30.0, f: 4_250_000.0 },
            4096,
            4096,
            TileCoord { z: 5, x: 5, y: 12 },
        ),
        (
            32610,
            Affine2D { a: 30.0, b: 0.0, c: 500_000.0, d: 0.0, e: -30.0, f: 4_250_000.0 },
            4096,
            4096,
            TileCoord { z: 8, x: 40, y: 98 },
        ),
        (
            5070,
            Affine2D { a: 1000.0, b: 0.0, c: -2_000_000.0, d: 0.0, e: -1000.0, f: 3_000_000.0 },
            4000,
            3000,
            TileCoord { z: 4, x: 3, y: 6 },
        ),
        (
            3413,
            Affine2D { a: 1000.0, b: 0.0, c: -1_000_000.0, d: 0.0, e: -1000.0, f: 1_000_000.0 },
            2000,
            2000,
            TileCoord { z: 3, x: 3, y: 1 },
        ),
    ];

    for &(epsg, p2c, w, h, tile) in cases {
        let gk = GeoKeys {
            projected_cs_type: Some(epsg),
            ..Default::default()
        };
        let crs = CrsModel::from_geo_keys(&gk).unwrap();
        let c2p = p2c.invert().unwrap();
        let plan = CoordPlan::<256>::build(&crs, &c2p, None, w, h, tile)
            .unwrap_or_else(|| panic!("expected non-empty plan for EPSG:{epsg} z={}", tile.z));
        let eval_plan_px = |px: usize, py: usize| -> (f32, f32) {
            match &plan {
                CoordPlan::Exact2D { u, v, .. } => (u[py * 256 + px], v[py * 256 + px]),
                CoordPlan::Grid2D { grid_u, grid_v, .. } => {
                    let cell_px = 256 / (crate::GRID_DIM - 1);
                    let gx = (px / cell_px).min(crate::GRID_DIM - 2);
                    let gy = (py / cell_px).min(crate::GRID_DIM - 2);
                    let fx = (px - gx * cell_px) as f32 / (cell_px as f32);
                    let fy = (py - gy * cell_px) as f32 / (cell_px as f32);
                    let i00 = gy * crate::GRID_DIM + gx;
                    let i10 = i00 + 1;
                    let i01 = i00 + crate::GRID_DIM;
                    let i11 = i01 + 1;
                    let u = (grid_u[i00] + (grid_u[i10] - grid_u[i00]) * fx) * (1.0 - fy)
                        + (grid_u[i01] + (grid_u[i11] - grid_u[i01]) * fx) * fy;
                    let v = (grid_v[i00] + (grid_v[i10] - grid_v[i00]) * fx) * (1.0 - fy)
                        + (grid_v[i01] + (grid_v[i11] - grid_v[i01]) * fx) * fy;
                    (u, v)
                }
                CoordPlan::Separable1D { u, v, .. } => (u[px], v[py]),
            }
        };

        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let step_x = (max_x - min_x) / 256.0;
        let step_y = (max_y - min_y) / 256.0;
        let fw = w as f32;
        let fh = h as f32;
        let mut max_err = 0.0f32;
        let mut checked = 0usize;

        for py in 0..256 {
            let my = max_y - (py as f64 + 0.5) * step_y;
            for px in 0..256 {
                let mx = min_x + (px as f64 + 0.5) * step_x;
                let (sx, sy) = crs.from_3857(mx, my);
                if !sx.is_finite() || !sy.is_finite() {
                    continue;
                }
                let (col, row) = c2p.forward(sx, sy);
                let eu = (col - 0.5) as f32;
                let ev = (row - 0.5) as f32;
                if eu >= 0.0 && eu < fw && ev >= 0.0 && ev < fh {
                    let (au, av) = eval_plan_px(px, py);
                    assert!(
                        au.is_finite() && av.is_finite(),
                        "EPSG:{epsg} z={} pixel ({px},{py}) missed in-bounds ({eu},{ev})",
                        tile.z
                    );
                    let err = (au - eu).abs().max((av - ev).abs());
                    max_err = max_err.max(err);
                    checked += 1;
                }
            }
        }
        assert!(checked > 0, "no in-bounds pixels checked for EPSG:{epsg}");
        assert!(
            max_err <= 0.055,
            "EPSG:{epsg} z={} max projection error {max_err} px > 0.055 px",
            tile.z
        );
    }
}
fn keys(f: impl FnOnce(&mut GeoKeys)) -> GeoKeys {
    let mut gk = GeoKeys::default();
    f(&mut gk);
    gk
}

/// North-up (or rotated and sheared) synthetic raster of `npx` x `npx` pixels over `extent_m`.
fn grid2d_gate_raster(epsg: u16, ox: f64, oy: f64, extent_m: f64, npx: u32, rot_deg: f64) -> (CrsModel, Affine2D) {
    let gk = GeoKeys {
        projected_cs_type: Some(epsg),
        ..Default::default()
    };
    let crs = CrsModel::from_geo_keys(&gk).unwrap();
    let res = extent_m / npx as f64;
    let (s, c) = rot_deg.to_radians().sin_cos();
    let shear = if rot_deg != 0.0 { 0.2 } else { 0.0 };
    let p2c = Affine2D { a: res * c, b: res * (s + shear), c: ox, d: res * s, e: -res * c, f: oy };
    (crs, p2c.invert().unwrap())
}

/// Pixels of a `Grid2D` plan whose interpolated centre lies inside the raster sample extent.
fn grid2d_pixels_in_raster(plan: &CoordPlan<256>, npx: u32) -> usize {
    let CoordPlan::Grid2D { grid_u, grid_v, .. } = plan else {
        panic!("expected Grid2D");
    };
    let hi = npx as f32 - 0.5;
    let mut n = 0;
    for py in 0..256usize {
        for px in 0..256usize {
            let i = (py / 16) * crate::GRID_DIM + px / 16;
            let (fx, fy) = ((px % 16) as f32 / 16.0, (py % 16) as f32 / 16.0);
            let at = |g: &[f32; crate::GRID_DIM * crate::GRID_DIM]| {
                let l = g[i] + (g[i + crate::GRID_DIM] - g[i]) * fy;
                let r = g[i + 1] + (g[i + crate::GRID_DIM + 1] - g[i + 1]) * fy;
                l + (r - l) * fx
            };
            let (u, v) = (at(grid_u), at(grid_v));
            if u >= -0.5 && u <= hi && v >= -0.5 && v <= hi {
                n += 1;
            }
        }
    }
    n
}

#[test]
fn low_zoom_smooth_tiles_are_promoted_to_grid2d() {
    // A 16 px CONUS Albers raster: the two z2 tiles that hold it are smooth enough for the grid.
    let (crs, c2p) = grid2d_gate_raster(5070, -2_400_000.0, 3_200_000.0, 4_800_000.0, 16, 0.0);
    for (x, y) in [(0u32, 1u32), (1, 1)] {
        let tile = TileCoord { z: 2, x, y };
        let plan = CoordPlan::<256>::build(&crs, &c2p, None, 16, 16, tile).expect("tile holds the raster");
        assert!(matches!(plan, CoordPlan::Grid2D { .. }), "z2/{x}/{y} must use the 17x17 grid");
        assert!(grid2d_pixels_in_raster(&plan, 16) > 0);
    }
}

#[test]
fn grid2d_tile_with_no_pixel_in_the_raster_is_none() {
    // (epsg, origin, extent, npx, rotation, tile): in every case the bounding box of the 289
    // knots overlaps the raster but no output pixel centre lands inside it.
    let cases: &[(u16, f64, f64, f64, u32, f64, TileCoord)] = &[
        // curved low-zoom footprint south of the raster
        (5070, -2_400_000.0, 3_200_000.0, 4_800_000.0, 16, 0.0, TileCoord { z: 2, x: 0, y: 2 }),
        (5070, -2_400_000.0, 3_200_000.0, 4_800_000.0, 16, 0.0, TileCoord { z: 2, x: 1, y: 2 }),
        (5070, -2_400_000.0, 3_200_000.0, 4_800_000.0, 16, 0.0, TileCoord { z: 2, x: 0, y: 3 }),
        // the same above z8, where the grid was already in use before low-zoom promotion
        (5070, -2_400_000.0, 3_200_000.0, 4_800_000.0, 4096, 0.0, TileCoord { z: 9, x: 72, y: 177 }),
        // rotated raster: one cell's own bounding box overlaps the raster corner, the cell does not
        (32633, 200_000.0, 7_500_000.0, 600_000.0, 4096, 30.0, TileCoord { z: 7, x: 70, y: 35 }),
        (3034, 2_000_000.0, 5_500_000.0, 4_000_000.0, 256, 30.0, TileCoord { z: 3, x: 2, y: 1 }),
    ];
    for &(epsg, ox, oy, extent, npx, rot, tile) in cases {
        let (crs, c2p) = grid2d_gate_raster(epsg, ox, oy, extent, npx, rot);
        let plan = CoordPlan::<256>::build(&crs, &c2p, None, npx, npx, tile);
        assert!(
            plan.is_none(),
            "EPSG:{epsg} {npx}px rot={rot} {}/{}/{} has no pixel in the raster and must be None",
            tile.z, tile.x, tile.y
        );
    }
}

#[test]
fn grid2d_plans_always_hold_a_pixel_inside_the_raster() {
    let (crs, c2p) = grid2d_gate_raster(5070, -2_400_000.0, 3_200_000.0, 4_800_000.0, 16, 30.0);
    let mut grids = 0;
    for z in 2u8..=5 {
        for y in 0..(1u32 << z) {
            for x in 0..(1u32 << z) {
                let tile = TileCoord { z, x, y };
                if let Some(plan @ CoordPlan::Grid2D { .. }) = CoordPlan::<256>::build(&crs, &c2p, None, 16, 16, tile) {
                    grids += 1;
                    assert!(grid2d_pixels_in_raster(&plan, 16) > 0, "{z}/{x}/{y} is Grid2D with no pixel in the raster");
                }
            }
        }
    }
    assert!(grids > 20, "sweep must exercise the grid path ({grids} Grid2D plans)");
}

#[test]
fn grid2d_raster_gate_leaves_source_bounds_pixel_exact() {
    // The source window and `all_in_bounds` come from the pixels a tile samples (0..=255), not
    // from the knot one pixel past its far edge: these tiles end within one output pixel of the
    // raster's last column/row and must stay `all_in_bounds`.
    let (crs, c2p) = grid2d_gate_raster(32610, 200_000.0, 5_000_000.0, 600_000.0, 4096, 30.0);
    let plan = CoordPlan::<256>::build(&crs, &c2p, None, 4096, 4096, TileCoord { z: 13, x: 1290, y: 3037 }).unwrap();
    assert!(matches!(plan, CoordPlan::Grid2D { .. }));
    assert_eq!(plan.src_pixel_bounds(), (0, 36, 2654, 2686));
    assert!(plan.all_in_bounds());

    // A tile straddling the raster edge keeps the full window of the pixels it holds.
    let (crs, c2p) = grid2d_gate_raster(32610, 200_000.0, 5_000_000.0, 600_000.0, 16, 0.0);
    let plan = CoordPlan::<256>::build(&crs, &c2p, None, 16, 16, TileCoord { z: 9, x: 75, y: 192 }).unwrap();
    assert_eq!(plan.src_pixel_bounds(), (0, 0, 11, 14));
    assert!(!plan.all_in_bounds());
}

#[test]
fn grid2d_touches_raster_is_exact_per_pixel() {
    use crate::plan::grid2d_touches_raster;
    const G: usize = crate::GRID_DIM;
    // Affine grid `u = u0 + a*px + b*py`, `v = v0 + c*px + d*py` over a 256 px tile.
    let grid = |u0: f32, v0: f32, a: f32, b: f32, c: f32, d: f32| {
        let mut gu = [0.0f32; G * G];
        let mut gv = [0.0f32; G * G];
        for gy in 0..G {
            for gx in 0..G {
                let (px, py) = ((gx * 16) as f32, (gy * 16) as f32);
                gu[gy * G + gx] = u0 + a * px + b * py;
                gv[gy * G + gx] = v0 + c * px + d * py;
            }
        }
        (gu, gv)
    };
    let hi = 99.5f32; // 100 x 100 raster

    // wholly left of the raster
    let (gu, gv) = grid(-300.0, 10.0, 1.0, 0.0, 0.0, 1.0);
    assert!(!grid2d_touches_raster::<256>(&gu, &gv, hi, hi));

    // only the last sampled pixel column (px 255) reaches the raster's left edge
    let (gu, gv) = grid(-255.5, 10.0, 1.0, 0.0, 0.0, 0.25);
    assert!(grid2d_touches_raster::<256>(&gu, &gv, hi, hi));
    // one output pixel further left: the knot at px 256 is on the edge, no sampled pixel is
    let (gu, gv) = grid(-256.5, 10.0, 1.0, 0.0, 0.0, 0.25);
    assert!(!grid2d_touches_raster::<256>(&gu, &gv, hi, hi));

    // 45-degree footprint (`v - v0 >= |u - u0|`) whose edge passes 0.7 px outside the raster's
    // bottom-left corner `(-0.5, 99.5)`: cells along that edge have bounding boxes that overlap
    // the raster, yet no pixel centre is inside it.
    let k = std::f32::consts::FRAC_1_SQRT_2;
    let (gu, gv) = grid(-60.0, 41.0, k, -k, k, k);
    let cell_box_overlaps = (0..G - 1).any(|gy| {
        (0..G - 1).any(|gx| {
            let i = gy * G + gx;
            let c = [i, i + 1, i + G, i + G + 1];
            let (lo_u, hi_u) = c.iter().fold((f32::MAX, f32::MIN), |a, &j| (a.0.min(gu[j]), a.1.max(gu[j])));
            let (lo_v, hi_v) = c.iter().fold((f32::MAX, f32::MIN), |a, &j| (a.0.min(gv[j]), a.1.max(gv[j])));
            hi_u >= -0.5 && lo_u <= hi && hi_v >= -0.5 && lo_v <= hi
        })
    });
    assert!(cell_box_overlaps, "case must defeat a bounding-box-only test");
    assert!(!grid2d_touches_raster::<256>(&gu, &gv, hi, hi));
    // three pixels closer: the edge now cuts the corner and pixels land inside
    let (gu, gv) = grid(-60.0, 38.0, k, -k, k, k);
    assert!(grid2d_touches_raster::<256>(&gu, &gv, hi, hi));
}

#[test]
fn refuses_what_it_cannot_place() {
    let refused: Vec<(&str, GeoKeys)> = vec![
        ("an EPSG code outside the list", keys(|k| k.projected_cs_type = Some(29999))),
        ("NAD27 CONUS Albers (not in table)", keys(|k| k.projected_cs_type = Some(5069))),
        (
            "an unknown code even with parameter keys beside it",
            keys(|k| {
                k.projected_cs_type = Some(29999);
                k.proj_coord_trans = Some(1);
                k.nat_origin_long = Some(-123.0);
            }),
        ),
        (
            "unsupported non-WGS84 geographic datum (NTF Paris)",
            keys(|k| {
                k.model_type = Some(2);
                k.geographic_type = Some(4275);
            }),
        ),
        (
            "a user-defined projection on a WGS84 geographic CRS that is not implemented",
            keys(|k| {
                k.model_type = Some(1);
                k.projected_cs_type = Some(32767);
                k.proj_coord_trans = Some(22); // Polyconic
                k.geographic_type = Some(4326);
            }),
        ),
        (
            "a user-defined projection on the Clarke 1866 ellipsoid",
            keys(|k| {
                k.projected_cs_type = Some(32767);
                k.proj_coord_trans = Some(1);
                k.nat_origin_long = Some(-123.0);
                k.semi_major_axis = Some(6_378_206.4);
                k.inv_flattening = Some(294.978_698_2);
            }),
        ),
        (
            "linear units other than metres or feet",
            keys(|k| {
                k.projected_cs_type = Some(32767);
                k.proj_coord_trans = Some(1);
                k.nat_origin_long = Some(0.0);
                k.proj_linear_units = Some(9036); // kilometres
            }),
        ),
        (
            "Albers with no standard parallels",
            keys(|k| {
                k.projected_cs_type = Some(32767);
                k.proj_coord_trans = Some(11);
                k.nat_origin_long = Some(-96.0);
                k.nat_origin_lat = Some(23.0);
            }),
        ),
        (
            "angular units in grads",
            keys(|k| {
                k.model_type = Some(2);
                k.geographic_type = Some(4326);
                k.geog_angular_units = Some(9105);
            }),
        ),
        (
            "a sphere under a projection that is not defined on one",
            keys(|k| {
                k.projected_cs_type = Some(32767);
                k.proj_coord_trans = Some(1);
                k.nat_origin_long = Some(0.0);
                k.semi_major_axis = Some(6_371_007.181);
                k.semi_minor_axis = Some(6_371_007.181);
            }),
        ),
        (
            "non-Greenwich prime meridian code (Rome)",
            keys(|k| {
                k.model_type = Some(2);
                k.geographic_type = Some(4326);
                k.prime_meridian = Some(8906);
            }),
        ),
        (
            "non-Greenwich prime meridian longitude",
            keys(|k| {
                k.model_type = Some(2);
                k.geographic_type = Some(4326);
                k.prime_meridian = Some(32767);
                k.prime_meridian_long = Some(12.452333);
            }),
        ),
        (
            "EPSG:32610 with conflicting foot linear unit override",
            keys(|k| {
                k.projected_cs_type = Some(32610);
                k.proj_linear_units = Some(9002);
            }),
        ),
        ("no CRS keys at all", GeoKeys::default()),
    ];
    for (what, gk) in refused {
        assert!(CrsModel::from_geo_keys(&gk).is_err(), "{what} should be refused");
    }
}

#[test]
fn accepts_geographic_crs_on_wgs84_like_datums() {
    for gcs in [4326, 4269, 4258, 4283, 7844] {
        let gk = keys(|k| {
            k.model_type = Some(2);
            k.geographic_type = Some(gcs);
        });
        assert!(matches!(CrsModel::from_geo_keys(&gk), Ok(CrsModel::Geographic)), "EPSG:{gcs}");
    }
}

#[test]
fn coord_plan_high_res_low_zoom_does_not_overflow_i32() {
    // 1 cm/px EPSG:3857 COG near mx = -13.6e6 queried at z=0 produces max_u > 3e9 (> i32::MAX).
    let pixel_to_crs = Affine2D {
        a: 0.01,
        b: 0.0,
        c: -13_600_000.0,
        d: 0.0,
        e: -0.01,
        f: 4_500_000.0,
    };
    let crs_to_pixel = pixel_to_crs.invert().unwrap();
    let plan = CoordPlan::<256>::build(
        &CrsModel::Epsg3857,
        &crs_to_pixel,
        None,
        1024,
        1024,
        TileCoord { z: 0, x: 0, y: 0 },
    );
    assert!(plan.is_some(), "high-res COG at z=0 must not overflow i32 and drop tile");
}

#[test]
fn wgs84_bounds_does_not_expand_narrow_mercator_or_geographic_strips() {
    // Narrow EPSG:3857 strip touching (0°, 85.0511°)
    let merc_aff = Affine2D {
        a: 1000.0,
        b: 0.0,
        c: -100_000.0,
        d: 0.0,
        e: -1000.0,
        f: 20_037_508.342_789_244,
    };
    let mb = CrsModel::Epsg3857.wgs84_bounds(&merc_aff, None, 200, 200);
    assert!(mb[0] > -2.0 && mb[2] < 2.0, "unexpected mercator bounds expansion: {mb:?}");

    // Narrow Geographic strip touching (0°, 90°)
    let geo_aff = Affine2D {
        a: 0.1,
        b: 0.0,
        c: -5.0,
        d: 0.0,
        e: -0.1,
        f: 90.0,
    };
    let gb = CrsModel::Geographic.wgs84_bounds(&geo_aff, None, 100, 100);
    assert!(gb[0] >= -5.1 && gb[2] <= 5.1, "unexpected geographic bounds expansion: {gb:?}");
}

#[test]
fn refuses_degenerate_and_non_finite_user_defined_geokeys() {
    let cases = [
        (
            "LCC 2SP symmetric parallels (n == 0)",
            keys(|k| {
                k.projected_cs_type = Some(32767);
                k.proj_coord_trans = Some(8);
                k.std_parallel_1 = Some(30.0);
                k.std_parallel_2 = Some(-30.0);
                k.false_origin_lat = Some(0.0);
                k.false_origin_long = Some(0.0);
            }),
        ),
        (
            "LCC 1SP lat0 == 0",
            keys(|k| {
                k.projected_cs_type = Some(32767);
                k.proj_coord_trans = Some(9);
                k.nat_origin_lat = Some(0.0);
                k.nat_origin_long = Some(0.0);
            }),
        ),
        (
            "TM zero scale factor",
            keys(|k| {
                k.projected_cs_type = Some(32767);
                k.proj_coord_trans = Some(1);
                k.nat_origin_long = Some(0.0);
                k.scale_at_nat_origin = Some(0.0);
            }),
        ),
        (
            "PolarStereo NaN lat_ts",
            keys(|k| {
                k.projected_cs_type = Some(32767);
                k.proj_coord_trans = Some(15);
                k.nat_origin_lat = Some(f64::NAN);
                k.straight_vert_pole_long = Some(0.0);
            }),
        ),
    ];
    for (what, gk) in cases {
        assert!(CrsModel::from_geo_keys(&gk).is_err(), "{what} should be refused");
    }
}

#[test]
fn antimeridian_utm_bounds_and_zoom_range_are_accurate() {
    // UTM Zone 60N (EPSG:32660, central meridian 177°E) 10m raster spanning ~179.5°E to ~179.5°W
    let crs = CrsModel::from_geo_keys(&keys(|k| {
        k.projected_cs_type = Some(32660);
    }))
    .unwrap();
    let (cx, cy) = crs.from_lonlat_deg(180.0, 0.0);
    let aff = Affine2D {
        a: 10.0,
        b: 0.0,
        c: cx - 50_000.0,
        d: 0.0,
        e: -10.0,
        f: cy + 50_000.0,
    };
    let b = crs.wgs84_bounds(&aff, None, 10_000, 10_000);
    assert_eq!(b[0], -180.0);
    assert_eq!(b[2], 180.0);
    let (_minz, maxz) = crs.web_mercator_zoom_range(&aff, 10_000, 10_000, 16.0);
    assert!(maxz >= 13, "10m antimeridian raster should have maxzoom >= 13, got {maxz}");

    // Polar-centered Polar Stereographic (EPSG:3413) 100m raster at North Pole (lat=90°):
    // world_crs84_zoom_range must not collapse to 0 from the 1/cos(lat) longitude singularity.
    let polar = CrsModel::from_geo_keys(&keys(|k| {
        k.projected_cs_type = Some(3413);
    }))
    .unwrap();
    let polar_aff = Affine2D {
        a: 100.0,
        b: 0.0,
        c: -50_000.0,
        d: 0.0,
        e: -100.0,
        f: 50_000.0,
    };
    let (p_minz, p_maxz) = polar.world_crs84_zoom_range(&polar_aff, 1000, 1000, 8.0);
    assert!(p_maxz >= 9 && p_minz <= p_maxz, "100m polar raster should have CRS84 maxzoom >= 9, got ({p_minz}, {p_maxz})");
}

#[test]
fn sentinel2_and_mercator_zoom_range_match_titiler() {
    // Verify zoom_for_res boundary behavior against morecantile.
    const CELL0_MERC: f64 = 156_543.033_928_040_97;
    assert_eq!(zoom_for_res(CELL0_MERC, CELL0_MERC, 24), 0);
    assert_eq!(zoom_for_res(13.834, CELL0_MERC, 24), 13);
    assert_eq!(zoom_for_res(13.834 * 64.0, CELL0_MERC, 24), 7);
    assert_eq!(zoom_for_res(9.554_628_535_647_032, CELL0_MERC, 24), 14);
    assert_eq!(zoom_for_res(0.000_1, CELL0_MERC, 24), 24);

    // Nine ground-truth grids matching rio-tiler 9.4 (7 UTM, 1 geographic, 1 Web Mercator).
    let utm = |epsg: u16| {
        CrsModel::from_geo_keys(&keys(|k| {
            k.projected_cs_type = Some(epsg);
        }))
        .unwrap()
    };
    let zooms = |crs: &CrsModel, width: u32, height: u32, bounds: [f64; 4]| {
        let aff = Affine2D {
            a: (bounds[2] - bounds[0]) / width as f64,
            b: 0.0,
            c: bounds[0],
            d: 0.0,
            e: -(bounds[3] - bounds[1]) / height as f64,
            f: bounds[3],
        };
        crs.web_mercator_zoom_range(&aff, width, height, 16.0)
    };
    let s2 = [699_960.0, 4_790_220.0, 809_760.0, 4_900_020.0];
    assert_eq!(zooms(&utm(32631), 10_980, 10_980, s2), (7, 13));
    assert_eq!(zooms(&utm(32631), 5_490, 5_490, s2), (7, 12));
    assert_eq!(zooms(&utm(32631), 1_830, 1_830, s2), (8, 11));
    assert_eq!(
        zooms(&utm(32632), 10_980, 10_980, [399_960.0, 5_090_220.0, 509_760.0, 5_200_020.0]),
        (7, 13)
    );
    assert_eq!(
        zooms(&utm(32633), 10_980, 10_980, [499_980.0, 6_790_200.0, 609_780.0, 6_900_000.0]),
        (7, 13)
    );
    assert_eq!(
        zooms(&utm(32619), 7_621, 7_791, [300_000.0, 100_000.0, 528_630.0, 333_730.0]),
        (7, 12)
    );
    assert_eq!(
        zooms(&utm(32755), 10_980, 10_980, [300_000.0, 5_690_220.0, 409_800.0, 5_800_020.0]),
        (8, 14)
    );
    assert_eq!(zooms(&CrsModel::Geographic, 3_600, 1_800, [-10.0, 30.0, 26.0, 48.0]), (3, 7));
    assert_eq!(
        zooms(&CrsModel::Epsg3857, 4_096, 2_048, [500_000.0, 5_300_000.0, 622_304.0, 5_361_152.0]),
        (9, 12)
    );
}

#[test]
fn geographic_0_360_wraps_western_hemisphere() {
    // Global 0..360° × -90..90° 1° grid (360x180)
    let p2c = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1.0,
        f: 90.0,
    };
    let c2p = p2c.invert().unwrap();
    assert!(CrsModel::Geographic.is_geographic_0_360(&p2c, 360));
    let wb = CrsModel::Geographic.wgs84_bounds(&p2c, None, 360, 180);
    assert_eq!(wb, [-180.0, -90.0, 180.0, 90.0]);
    // Western Hemisphere WebMercator tile (z=2, x=0, y=1 covers lon -180..-90, lat 0..66.5)
    let plan = CoordPlan::<256>::build(
        &CrsModel::Geographic,
        &c2p,
        None,
        360,
        180,
        TileCoord { z: 2, x: 0, y: 1 },
    )
    .expect("0..360 geographic grid should intersect Western Hemisphere tile");
    let (c0, c1, _, _) = plan.src_pixel_bounds();
    assert!(c0 >= 178 && c1 <= 272, "expected wrapped cols in [178..272], got {c0}..{c1}");

    // Verify EPSG:3395 World Mercator forward/inverse round-trip accuracy (< 1e-9 deg)
    for (lon, lat) in [(10.0, 45.0), (-122.4194, 37.7749), (140.0, -35.0), (0.0, 0.0)] {
        let (mx, my) = world_mercator_forward(lon, lat);
        let (rlon, rlat) = world_mercator_inverse(mx, my);
        assert!(
            (rlon - lon).abs() < 1e-9 && (rlat - lat).abs() < 1e-9,
            "EPSG:3395 round-trip failed for ({lon}, {lat}) -> ({rlon}, {rlat})"
        );
    }
}

#[test]
fn laea_antipode_tile_does_not_interpolate_ghost_pixels() {
    // EPSG:3035 (Europe LAEA: lat0=52°N, lon0=10°E, FE=4321000, FN=3210000)
    // Antipode is (-170°W, -52°S), inside WebMercator tile z=9/14/342 and z=12/113/2743.
    let crs = CrsModel::from_epsg(3035).unwrap();
    let p2c = Affine2D {
        a: 1000.0,
        b: 0.0,
        c: 2_321_000.0,
        d: 0.0,
        e: -1000.0,
        f: 5_210_000.0,
    };
    let c2p = p2c.invert().unwrap();
    for tile in [
        TileCoord { z: 9, x: 14, y: 342 },
        TileCoord { z: 12, x: 113, y: 2743 },
    ] {
        let plan = CoordPlan::<256>::build(&crs, &c2p, None, 4000, 4000, tile);
        assert!(
            plan.is_none(),
            "antipode tile {tile:?} in South Pacific must not intersect Europe EPSG:3035 COG"
        );
    }
}

#[test]
fn geographic_antimeridian_preserves_native_bounds_and_west_tile_wrapping() {
    // 170..190 × -20..0 (20° × 20° at 1024×1024)
    let p2c_east = Affine2D {
        a: 20.0 / 1024.0,
        b: 0.0,
        c: 170.0,
        d: 0.0,
        e: -20.0 / 1024.0,
        f: 0.0,
    };
    assert_eq!(
        CrsModel::Geographic.wgs84_bounds(&p2c_east, None, 1024, 1024),
        [170.0, -20.0, 190.0, 0.0]
    );
    // Still serves tiles west of antimeridian (z=4/0/8 covers lon -180..-157.5, lat -21.9..0)
    let c2p_east = p2c_east.invert().unwrap();
    assert!(
        CoordPlan::<256>::build(
            &CrsModel::Geographic,
            &c2p_east,
            None,
            1024,
            1024,
            TileCoord { z: 4, x: 0, y: 8 },
        )
        .is_some(),
        "170..190 geographic COG must still render tiles west of the antimeridian"
    );

    // -190..-170 × -20..0 (20° × 20° at 1024×1024)
    let p2c_west = Affine2D {
        a: 20.0 / 1024.0,
        b: 0.0,
        c: -190.0,
        d: 0.0,
        e: -20.0 / 1024.0,
        f: 0.0,
    };
    assert_eq!(
        CrsModel::Geographic.wgs84_bounds(&p2c_west, None, 1024, 1024),
        [-190.0, -20.0, -170.0, 0.0]
    );
}

#[test]
fn polar_stereographic_zoom_range_and_tile_resolution() {
    // Antarctic EPSG:3031 (-1e6..1e6, 1024×1024) enclosing the South Pole
    let ps3031 = CrsModel::from_epsg(3031).unwrap();
    let p2c_3031 = Affine2D {
        a: 2_000_000.0 / 1024.0,
        b: 0.0,
        c: -1_000_000.0,
        d: 0.0,
        e: -2_000_000.0 / 1024.0,
        f: 1_000_000.0,
    };
    assert_eq!(ps3031.web_mercator_zoom_range(&p2c_3031, 1024, 1024, 4.0), (2, 2));
    let (rx_3031, ry_3031) = ps3031.target_resolution_for_tile(TileCoord { z: 1, x: 1, y: 1 }, 256);
    // Tile 1/1/1 is much coarser than the 4x overview (7812.5m), so select_ifd must pick the 4x overview
    // rather than oversampling finer levels.
    assert!(
        rx_3031.min(ry_3031) >= 7_812.5,
        "EPSG:3031 tile 1/1/1 should select 4x overview (>= 7812.5m), got ({rx_3031}, {ry_3031})"
    );

    // Arctic UPS North EPSG:32661 (1.5e6..2.5e6, 1024×1024) enclosing the North Pole
    let ups = CrsModel::from_epsg(32661).unwrap();
    let p2c_ups = Affine2D {
        a: 1_000_000.0 / 1024.0,
        b: 0.0,
        c: 1_500_000.0,
        d: 0.0,
        e: -1_000_000.0 / 1024.0,
        f: 2_500_000.0,
    };
    assert_eq!(ups.web_mercator_zoom_range(&p2c_ups, 1024, 1024, 4.0), (2, 2));
    let (rx_ups, ry_ups) = ups.target_resolution_for_tile(TileCoord { z: 3, x: 6, y: 0 }, 256);
    // UPS tile 3/6/0 (~2500 m/px at center) is coarser than 2x overview (1953.1m) and finer than 4x (3906.2m),
    // so select_ifd picks the 2x overview instead of oversampling full-res (976.6m).
    assert!(
        rx_ups.min(ry_ups) >= 1_953.125 && rx_ups.min(ry_ups) < 3_906.25,
        "UPS tile 3/6/0 should select 2x overview (in [1953.1, 3906.25)), got ({rx_ups}, {ry_ups})"
    );
}

#[test]
fn ease_grid_6933_3410_and_equal_earth_8857_match_proj() {
    // Reference coordinates computed via pyproj / PROJ 9.x
    type ProjRefPoint = (f64, f64, f64, f64);
    let cases: &[(u16, &[ProjRefPoint])] = &[
        (
            6933,
            &[
                (0.0, 0.0, 0.0, 0.0),
                (0.0, 30.0, 0.0, 3_658_789.324_855),
                (0.0, 60.0, 0.0, 6_351_419.997_326),
                (0.0, 84.0, 0.0, 7_301_649.868_311),
                (179.9, 30.0, 17_357_881.817_136, 3_658_789.324_855),
                (-179.9, -45.0, -17_357_881.817_136, -5_180_102.328_839),
            ],
        ),
        (
            3410,
            &[
                (0.0, 0.0, 0.0, 0.0),
                (0.0, 30.0, 0.0, 3_678_430.200_868),
                (0.0, 60.0, 0.0, 6_371_228.000_000),
                (0.0, 84.0, 0.0, 7_316_558.750_695),
                (179.9, 30.0, 17_324_563.835_940, 3_678_430.200_868),
                (-179.9, -45.0, -17_324_563.835_940, -5_202_085.878_311),
            ],
        ),
        (
            8857,
            &[
                (0.0, 0.0, 0.0, 0.0),
                (0.0, 30.0, 0.0, 3_764_325.426_892),
                (0.0, 60.0, 0.0, 6_924_035.137_553),
                (0.0, 84.0, 0.0, 8_324_478.230_694),
                (179.9, 30.0, 16_128_646.549_557, 3_764_325.426_892),
                (-179.9, -45.0, -14_784_256.707_468, -5_466_867.760_214),
            ],
        ),
        (
            8858,
            &[
                (0.0, 0.0, 8_621_979.531_108, 0.0),
                (0.0, 30.0, 8_068_805.944_748, 3_764_325.426_892),
                (179.9, 30.0, -8_077_771.284_687, 3_764_325.426_892),
            ],
        ),
        (
            8859,
            &[
                (0.0, 0.0, -14_369_965.885_181, 0.0),
                (0.0, 30.0, -13_448_009.907_913, 3_764_325.426_892),
                (179.9, 30.0, 2_680_636.641_644, 3_764_325.426_892),
            ],
        ),
    ];

    for &(code, pts) in cases {
        let crs = CrsModel::from_epsg(code).unwrap_or_else(|e| panic!("EPSG:{code}: {e}"));
        for &(lon, lat, ex, ey) in pts {
            let (gx, gy) = crs.from_lonlat_deg(lon, lat);
            assert!(
                (gx - ex).abs() < 1e-5 && (gy - ey).abs() < 1e-5,
                "EPSG:{code} forward ({lon},{lat}): got ({gx:.6},{gy:.6}), expected ({ex:.6},{ey:.6})"
            );
            let (rlon, rlat) = crs.to_lonlat_deg(gx, gy);
            assert!(
                (rlon - lon).abs() < 1e-9 && (rlat - lat).abs() < 1e-9,
                "EPSG:{code} inverse ({gx:.6},{gy:.6}): got ({rlon:.9},{rlat:.9}), expected ({lon},{lat})"
            );
        }
    }

    // Edge case: |q| slightly above qp from rounding clamps cleanly to +-90 deg;
    // far beyond poles returns NaN.
    let CrsModel::CylindricalEqualArea(cea) = CrsModel::from_epsg(6933).unwrap() else {
        unreachable!()
    };
    let y_pole = cea.a * cea.qp / (2.0 * cea.k0);
    let (_, lat_clamp) = cea.inverse(0.0, y_pole * (1.0 + 1e-11));
    assert!((lat_clamp.to_degrees() - 90.0).abs() < 1e-6);
    let (nan_lon, nan_lat) = cea.inverse(0.0, y_pole * 1.01);
    assert!(nan_lon.is_nan() && nan_lat.is_nan());

    // Fast path: axis-aligned EPSG:6933 uses Separable1D in CoordPlan::build
    let crs6933 = CrsModel::from_epsg(6933).unwrap();
    let p2c = Affine2D {
        a: 34_735_040.0 / 1024.0,
        b: 0.0,
        c: -17_367_520.0,
        d: 0.0,
        e: -14_629_080.0 / 512.0,
        f: 7_314_540.0,
    };
    let c2p = p2c.invert().unwrap();
    let plan = CoordPlan::<256>::build(&crs6933, &c2p, None, 1024, 512, TileCoord { z: 2, x: 3, y: 1 })
        .expect("dateline tile should intersect global EASE-2");
    assert!(matches!(plan, CoordPlan::Separable1D { .. }));
}

#[test]
fn west_antimeridian_neg190_geographic_raster_wraps_eastern_hemisphere_tiles() {
    // Geographic raster spanning [-190, -170] x [-20, 0] (100x100 px)
    let p2c = Affine2D {
        a: 0.2,
        b: 0.0,
        c: -190.0,
        d: 0.0,
        e: -0.2,
        f: 0.0,
    };
    let c2p = p2c.invert().unwrap();
    assert_eq!(CrsModel::Geographic.geographic_neg_180_max_lon(&p2c, 100), Some(-170.0));
    // WebMercator z=4, x=15, y=8 covers lon [+157.5, +180], lat [-21.94, 0] -> overlaps +170..+180 (-190..-180)
    let plan = CoordPlan::<256>::build(
        &CrsModel::Geographic,
        &c2p,
        None,
        100,
        100,
        TileCoord { z: 4, x: 15, y: 8 },
    )
    .expect("z=4/15/8 (+157.5..+180) must intersect [-190, -170] geographic COG");
    assert!(matches!(plan, CoordPlan::Separable1D { .. }));
}

#[test]
fn ferro_and_paris_prime_meridians_are_scoped_to_corresponding_epsg() {
    // EPSG:5221 / 2065 (S-JTSK Ferro) accept Ferro PM (8909 / -17°40')
    let gk_ferro = keys(|k| {
        k.projected_cs_type = Some(5221);
        k.prime_meridian = Some(8909);
        k.prime_meridian_long = Some(-17.666_666_666_666_668);
    });
    let crs_5221 = CrsModel::from_geo_keys(&gk_ferro).expect("5221 with Ferro PM must be accepted");
    let (e, n) = crs_5221.from_lonlat_deg(14.42, 50.08);
    assert!((e + 743_017.93).abs() < 0.05 && (n + 1_043_830.86).abs() < 0.05);

    // EPSG:4326 with Ferro PM (8909) must still be refused
    let gk_4326_ferro = keys(|k| {
        k.model_type = Some(2);
        k.geographic_type = Some(4326);
        k.prime_meridian = Some(8909);
    });
    assert!(CrsModel::from_geo_keys(&gk_4326_ferro).is_err());

    // EPSG:29702 (Tananarive Paris) accepts Paris PM (8903)
    let gk_paris = keys(|k| {
        k.projected_cs_type = Some(29702);
        k.prime_meridian = Some(8903);
    });
    assert!(CrsModel::from_geo_keys(&gk_paris).is_ok());
}

#[test]
fn geostationary_full_disk_bounds_and_coord_plan_limb_behavior() {
    // GOES-16 ABI full disk in radians: [-0.151872..+0.151872] over 5424x5424
    let mut goes = Geostationary::new(
        Ellipsoid::GRS80,
        35_786_023.0,
        -75.0,
        SweepAxis::X,
        0.0,
        0.0,
    );
    goes.unit = 35_786_023.0;
    let crs = CrsModel::Geostationary(goes);
    let span = 0.151_872 * 2.0;
    let p2c = Affine2D {
        a: span / 5424.0,
        b: 0.0,
        c: -0.151_872,
        d: 0.0,
        e: -span / 5424.0,
        f: 0.151_872,
    };
    let c2p = p2c.invert().unwrap();
    let [w, s, e, n] = crs.wgs84_bounds(&p2c, None, 5424, 5424);
    assert!(w < -150.0 && e > 0.0, "GOES-16 full-disk lon bounds clipped: [{w}, {e}]");
    assert!(s < -80.0 && n > 80.0, "GOES-16 full-disk lat bounds clipped: [{s}, {n}]");

    // Himawari-8 full disk (lon0=140.7E) crosses +-180 antimeridian
    let hima = CrsModel::Geostationary(Geostationary::new(
        Ellipsoid::WGS84,
        35_785_863.0,
        140.7,
        SweepAxis::Y,
        0.0,
        0.0,
    ));
    let h_span = 5_500_000.0 * 2.0;
    let h_p2c = Affine2D {
        a: h_span / 5500.0,
        b: 0.0,
        c: -5_500_000.0,
        d: 0.0,
        e: -h_span / 5500.0,
        f: 5_500_000.0,
    };
    let [hw, hs, he, hn] = hima.wgs84_bounds(&h_p2c, None, 5500, 5500);
    assert_eq!((hw, he), (-180.0, 180.0));
    assert!(hs < -80.0 && hn > 80.0);

    // The equatorial limb is at 6.2995°E. Tile 265 starts at 6.328125°E, entirely in space.
    let far_side = TileCoord { z: 9, x: 265, y: 255 };
    assert!(CoordPlan::<256>::build(&crs, &c2p, None, 5424, 5424, far_side).is_none());
    let limb_plan = CoordPlan::<256>::build(
        &crs, &c2p, None, 5424, 5424, TileCoord { x: 264, ..far_side },
    )
    .expect("limb-straddling tile must produce Exact2D plan");
    match limb_plan {
        CoordPlan::Exact2D { u, v, .. } => {
            let finite_count = u.iter().zip(v.iter()).filter(|(uu, vv)| uu.is_finite() && vv.is_finite()).count();
            let nan_count = u.len() - finite_count;
            assert!(finite_count > 0 && nan_count > 0, "expected mix of Earth and space pixels: finite={finite_count}, nan={nan_count}");
        }
        _ => panic!("limb-straddling tile must fall back to Exact2D"),
    }

    // Interior CONUS tile at z=10 (x=280 ~ -81.5W, y=385 ~ 39.6N) stays on Grid2D fast path!
    let conus_plan = CoordPlan::<256>::build(
        &crs,
        &c2p,
        None,
        5424,
        5424,
        TileCoord { z: 10, x: 280, y: 385 },
    )
    .expect("CONUS interior tile must intersect GOES-16");
    assert!(matches!(conus_plan, CoordPlan::Grid2D { .. }));

    // Far-hemisphere tile (Tokyo ~139.7E, 35.7N: z=5, x=28, y=12) returns None cleanly
    assert!(
        CoordPlan::<256>::build(&crs, &c2p, None, 5424, 5424, TileCoord { z: 5, x: 28, y: 12 }).is_none()
    );
}

#[test]
fn lon_domain_matches_between_pixel_to_crs_and_crs_to_pixel() {
    // (a) Global 0.25° pixel-centered GFS grid: outer bounds [-180.125, 179.875], width 1440
    let gfs_p2c = Affine2D {
        a: 0.25,
        b: 0.0,
        c: -180.125,
        d: 0.0,
        e: -0.25,
        f: 90.125,
    };
    let gfs_c2p = gfs_p2c.invert().unwrap();
    let gfs_from_p2c = CrsModel::Geographic.lon_domain(&gfs_p2c, 1440);
    let gfs_from_c2p = CrsModel::Geographic.lon_domain_from_crs_to_pixel(&gfs_c2p, 1440);
    assert_eq!(gfs_from_p2c, gfs_from_c2p);
    assert_eq!(gfs_from_p2c.wrap_lo, None);
    assert_eq!(gfs_from_p2c.wrap_hi, None);
    assert_eq!(gfs_from_p2c.global, Some((-180.125, 179.875, 0.25)));
    // #862 half-cell antimeridian clamp brings 179.96° inside [lo, hi] without wrapping to col 0
    let clamped = gfs_from_p2c.wrap_lon_into_domain(179.96);
    assert!((clamped - (179.875 - 1e-9)).abs() < 1e-12, "got {clamped}");

    // (b) Global 0.25° pixel-centered 0..360 ERA5 grid: outer bounds [-0.125, 359.875], width 1440
    let era5_p2c = Affine2D {
        a: 0.25,
        b: 0.0,
        c: -0.125,
        d: 0.0,
        e: -0.25,
        f: 90.125,
    };
    let era5_c2p = era5_p2c.invert().unwrap();
    let era5_from_p2c = CrsModel::Geographic.lon_domain(&era5_p2c, 1440);
    let era5_from_c2p = CrsModel::Geographic.lon_domain_from_crs_to_pixel(&era5_c2p, 1440);
    assert_eq!(era5_from_p2c, era5_from_c2p);
    assert_eq!(era5_from_p2c.wrap_lo, Some(-0.125));
    assert_eq!(era5_from_p2c.wrap_hi, None);
    assert_eq!(era5_from_p2c.global, Some((-0.125, 359.875, 0.25)));
    assert!((era5_from_p2c.wrap_lon_into_domain(-10.0) - 350.0).abs() < 1e-12);
    assert!((era5_from_p2c.wrap_lon_into_domain(-0.05) - (-0.05)).abs() < 1e-12);
    // -0.15° wraps to 359.85° (inside [-0.125, 359.875]), while -0.10° stays in column 0
    assert!((era5_from_p2c.wrap_lon_into_domain(-0.15) - 359.85).abs() < 1e-12);

    // (c) West-antimeridian [-190, -170] grid, width 100
    let west_p2c = Affine2D {
        a: 0.2,
        b: 0.0,
        c: -190.0,
        d: 0.0,
        e: -0.2,
        f: 0.0,
    };
    let west_c2p = west_p2c.invert().unwrap();
    let west_from_p2c = CrsModel::Geographic.lon_domain(&west_p2c, 100);
    let west_from_c2p = CrsModel::Geographic.lon_domain_from_crs_to_pixel(&west_c2p, 100);
    assert_eq!(west_from_p2c, west_from_c2p);
    assert_eq!(west_from_p2c.wrap_lo, None);
    assert_eq!(west_from_p2c.wrap_hi, Some(-170.0));
    assert_eq!(west_from_p2c.global, None);
    assert!((west_from_p2c.wrap_lon_into_domain(175.0) - (-185.0)).abs() < 1e-12);

    // (d) Ordinary [-180, 180] global grid, width 360
    let std_p2c = Affine2D {
        a: 1.0,
        b: 0.0,
        c: -180.0,
        d: 0.0,
        e: -1.0,
        f: 90.0,
    };
    let std_c2p = std_p2c.invert().unwrap();
    let std_from_p2c = CrsModel::Geographic.lon_domain(&std_p2c, 360);
    let std_from_c2p = CrsModel::Geographic.lon_domain_from_crs_to_pixel(&std_c2p, 360);
    assert_eq!(std_from_p2c, std_from_c2p);
    assert_eq!(std_from_p2c.wrap_lo, None);
    assert_eq!(std_from_p2c.wrap_hi, None);
    assert_eq!(std_from_p2c.global, Some((-180.0, 180.0, 1.0)));
    assert_eq!(std_from_p2c.wrap_lon_into_domain(0.0), 0.0);
    assert!(std_from_p2c.wrap_lon_into_domain(f64::NAN).is_nan());

    // Non-geographic CRS always returns LonDomain::NONE
    assert_eq!(CrsModel::Epsg3857.lon_domain(&std_p2c, 360), LonDomain::NONE);
    assert_eq!(CrsModel::Epsg3857.lon_domain_from_crs_to_pixel(&std_c2p, 360), LonDomain::NONE);
}

#[test]
fn transform_point_roundtrips_and_handles_invalid_inputs() {
    let wgs84 = CrsModel::from_epsg(4326).unwrap();
    let merc = CrsModel::from_epsg(3857).unwrap();
    let utm10 = CrsModel::from_epsg(32610).unwrap();

    // San Francisco (-122.4194, 37.7749)
    let (lon0, lat0) = (-122.4194, 37.7749);

    // 4326 -> 3857 -> 32610 -> 4326
    let (mx, my) = wgs84.transform_point(&merc, lon0, lat0).expect("4326 -> 3857");
    let (ux, uy) = merc.transform_point(&utm10, mx, my).expect("3857 -> 32610");
    let (lon1, lat1) = utm10.transform_point(&wgs84, ux, uy).expect("32610 -> 4326");
    assert!((lon1 - lon0).abs() < 1e-6, "lon mismatch: {lon1} vs {lon0}");
    assert!((lat1 - lat0).abs() < 1e-6, "lat mismatch: {lat1} vs {lat0}");

    // Direct 4326 -> 32610 matches 4326 -> 3857 -> 32610
    let (ux_direct, uy_direct) = wgs84.transform_point(&utm10, lon0, lat0).expect("4326 -> 32610");
    assert!((ux_direct - ux).abs() < 1e-3);
    assert!((uy_direct - uy).abs() < 1e-3);

    // Identical CRS fast path
    assert_eq!(wgs84.transform_point(&wgs84, lon0, lat0), Some((lon0, lat0)));
    assert_eq!(merc.transform_point(&merc, mx, my), Some((mx, my)));
    assert_eq!(utm10.transform_point(&utm10, ux, uy), Some((ux, uy)));

    // Non-finite inputs -> None (even for identical CRS)
    assert_eq!(wgs84.transform_point(&wgs84, f64::NAN, lat0), None);
    assert_eq!(wgs84.transform_point(&merc, f64::NAN, lat0), None);
    assert_eq!(wgs84.transform_point(&utm10, lon0, f64::INFINITY), None);
    assert_eq!(utm10.transform_point(&wgs84, f64::NEG_INFINITY, uy), None);

    // Out-of-domain point (>75° from UTM zone 10N central meridian -123°) -> None
    assert_eq!(wgs84.transform_point(&utm10, 100.0, 0.0), None);
}

#[test]
fn geostationary_limb_and_clipped_disk() {
    for (sweep, x45, y45) in [
        (SweepAxis::Y, 3_857_345.611693, 3_822_369.550607),
        (SweepAxis::X, 3_835_277.720691, 3_844_512.107649),
    ] {
        let geos = CrsModel::Geostationary(Geostationary::new(
            Ellipsoid::WGS84, 35_785_831.0, 0.0, sweep, 0.0, 0.0,
        ));
        let disk = geos.wgs84_bounds_of_bbox([-6e6, -6e6, 6e6, 6e6]).unwrap();
        let raster = Affine2D { a: 1e6, b: 0.0, c: -6e6, d: 0.0, e: -1e6, f: 6e6 };
        assert_eq!(geos.wgs84_bounds(&raster, None, 12, 12), disk);
        for (actual, expected) in disk.into_iter().zip([-81.29948, -81.32820, 81.29948, 81.32820]) {
            assert!((actual - expected).abs() < 1e-5, "{disk:?}");
        }
        // Vertical and horizontal edges through the same off-axis tangent point.
        let east = geos.wgs84_bounds_of_bbox([x45, 0.0, 6e6, 6e6]).unwrap();
        let north = geos.wgs84_bounds_of_bbox([0.0, y45, 6e6, 6e6]).unwrap();
        assert!((east[3] - 44.440596).abs() < 1e-5, "{east:?}");
        assert!((north[2] - 77.788470).abs() < 1e-5, "{north:?}");
    }
}

#[test]
fn geostationary_forward_rejects_far_side_of_limb() {
    let geos = CrsModel::Geostationary(Geostationary::new(
        Ellipsoid::WGS84, 35_785_831.0, 0.0, SweepAxis::Y, 0.0, 0.0,
    ));
    assert!(CrsModel::Geographic.transform_point(&geos, 81.4, 0.0).is_none());
    assert!(CrsModel::Geographic.transform_point(&geos, 81.2, 0.0).is_some());
}

#[test]
fn polar_bbox_preserves_projected_edge_northings() {
    for code in [3413, 3031] {
        let polar = CrsModel::from_epsg(code).unwrap();
        let bbox = polar.transform_bbox(&CrsModel::Epsg3857, [-1000.0, -1000.0, 1000.0, 1000.0]).unwrap();
        let (_, y) = polar.transform_point(&CrsModel::Epsg3857, 1000.0, 0.0).unwrap();
        assert!(bbox[1] <= y && y <= bbox[3], "EPSG:{code} {y} outside {bbox:?}");
    }
}

#[test]
fn line_pole_polar_strip_does_not_expand_to_global_3857_width() {
    // Narrow 20°-wide polar strip straddling lon=0° in EPSG:6933 (CylindricalEqualArea).
    let cea = CrsModel::from_epsg(6933).unwrap();
    let (x0, y0) = cea.from_lonlat_deg(-10.0, 80.0);
    let (x1, y1) = cea.from_lonlat_deg(10.0, 90.0);
    let bbox_3857 = cea.transform_bbox(&CrsModel::Epsg3857, [x0, y0, x1, y1]).unwrap();
    let (m_west, _) = CrsModel::Epsg3857.from_lonlat_deg(-10.0, 80.0);
    let (m_east, _) = CrsModel::Epsg3857.from_lonlat_deg(10.0, 80.0);
    assert!(
        (bbox_3857[0] - m_west).abs() < 1.0 && (bbox_3857[2] - m_east).abs() < 1.0,
        "narrow CEA polar strip unexpectedly expanded to global 3857 width: {bbox_3857:?}"
    );
    assert!(bbox_3857[3] >= ORIGIN_SHIFT - 1.0, "north pole should reach ORIGIN_SHIFT: {bbox_3857:?}");
}

#[test]
fn mollweide_bbox_crosses_offset_cut_at_widest_parallel() {
    let moll = CrsModel::Mollweide(Mollweide::new(Ellipsoid::WGS84, -30.0, 0.0, 0.0));
    let bbox = CrsModel::Geographic.transform_bbox(&moll, [100.0, -10.0, 180.0, 10.0]).unwrap();
    assert!((bbox[0] + 18_040_095.696).abs() < 0.001, "{bbox:?}");
    assert!((bbox[2] - 18_040_095.696).abs() < 0.001, "{bbox:?}");
}

#[test]
fn sinusoidal_bbox_intersects_both_lobe_edges() {
    let sinu = CrsModel::Sinusoidal(Sinusoidal::new(Ellipsoid::sphere(6_371_000.0), 0.0, 0.0, 0.0));
    let bbox = sinu.wgs84_bounds_of_bbox([-21e6, 1e6, 21e6, 2e6]).unwrap();
    assert!((bbox[0] + 180.0).abs() < 1e-12 && (bbox[2] - 180.0).abs() < 1e-12, "{bbox:?}");
    let shifted = CrsModel::Sinusoidal(Sinusoidal::new(Ellipsoid::sphere(6_371_000.0), 75.0, 0.0, 0.0));
    let bbox = shifted.wgs84_bounds_of_bbox([-1e9, 1e6, 1e9, 2e6]).unwrap();
    assert_eq!((bbox[0], bbox[2]), (-180.0, 180.0));
    // The tallest latitude in this strip lies on its western edge at cos(phi) = x/(pi R).
    let bbox = sinu.wgs84_bounds_of_bbox([19.5e6, 1e6, 21e6, 3e6]).unwrap();
    let expected = (19.5e6 / (std::f64::consts::PI * 6_371_000.0)).acos().to_degrees();
    assert!((bbox[3] - expected).abs() < 1e-8, "{bbox:?}");
}

#[test]
fn bbox_encloses_rotated_target_poles() {
    let rotated = CrsModel::RotatedPole(RotatedPole::new(40.0, 15.0, 0.0));
    for (bounds, i, pole) in [
        ([5.0, 30.0, 25.0, 50.0], 3, 90.0),
        ([-175.0, -50.0, -155.0, -30.0], 1, -90.0),
    ] {
        let bbox = CrsModel::Geographic.transform_bbox(&rotated, bounds).unwrap();
        assert_eq!((bbox[0], bbox[i], bbox[2]), (-180.0, pole, 180.0));
    }
}

#[test]
fn shifted_global_grid_wraps_to_native_column() {
    let geo = CrsModel::Geographic;
    let raster = Affine2D { a: 1.0, b: 0.0, c: -20.0, d: 0.0, e: -1.0, f: 90.0 };
    let grid = geo.lon_domain(&raster, 360);
    for lon in [-99.5, -819.5, 980.5] {
        let x = grid.wrap_lon_into_domain(lon);
        assert_eq!(x, 260.5);
        assert_eq!(raster.invert().unwrap().forward(x, 45.0).0.floor(), 280.0);
    }
    assert_eq!(geo.wgs84_bounds(&raster, None, 360, 180), [-180.0, -90.0, 180.0, 90.0]);
}

#[test]
fn checked_world_mercator_agrees_across_units() {
    let world = CrsModel::from_epsg(3395).unwrap();
    for (dst, unit) in [(world.clone(), 1.0), (world.with_linear_unit(1000.0), 1000.0)] {
        let (_, y) = CrsModel::Geographic.transform_point(&dst, 0.0, 88.0).unwrap();
        assert!((y * unit - 25_776_731.364).abs() < 0.001);
        assert!(CrsModel::Geographic.transform_point(&dst, 0.0, 90.0).is_none());
    }
}

#[test]
fn transform_bbox_and_wgs84_bounds_of_bbox() {
    let wgs84 = CrsModel::from_epsg(4326).unwrap();
    let merc = CrsModel::from_epsg(3857).unwrap();
    let utm10 = CrsModel::from_epsg(32610).unwrap();

    // A ~10 km × 10 km UTM zone 10N box near San Francisco
    let utm_bbox = [545_000.0, 4_175_000.0, 555_000.0, 4_185_000.0];
    let wgs_from_bbox = utm10
        .wgs84_bounds_of_bbox(utm_bbox)
        .expect("UTM bbox -> WGS84");
    let p2c = crate::Affine2D {
        a: 100.0,
        b: 0.0,
        c: utm_bbox[0],
        d: 0.0,
        e: -100.0,
        f: utm_bbox[3],
    };
    let wgs_from_affine = utm10.wgs84_bounds(&p2c, None, 100, 100);
    for i in 0..4 {
        assert!(
            (wgs_from_bbox[i] - wgs_from_affine[i]).abs() < 1e-5,
            "idx {i}: {} vs {}",
            wgs_from_bbox[i],
            wgs_from_affine[i]
        );
    }

    // UTM -> Web Mercator -> WGS84 stays consistent
    let merc_bbox = utm10
        .transform_bbox(&merc, utm_bbox)
        .expect("UTM -> 3857");
    let wgs_via_merc = merc
        .wgs84_bounds_of_bbox(merc_bbox)
        .expect("3857 -> WGS84");
    assert!(wgs_via_merc[0] <= wgs_from_bbox[0] + 1e-4);
    assert!(wgs_via_merc[1] <= wgs_from_bbox[1] + 1e-4);
    assert!(wgs_via_merc[2] >= wgs_from_bbox[2] - 1e-4);
    assert!(wgs_via_merc[3] >= wgs_from_bbox[3] - 1e-4);

    // Identical CRS fast path (normalizes inverted corners)
    assert_eq!(
        utm10.transform_bbox(&utm10, [555_000.0, 4_185_000.0, 545_000.0, 4_175_000.0]),
        Some(utm_bbox)
    );

    // Pole enclosure: EPSG:3031 Antarctic Polar Stereographic bbox containing the South Pole
    let ps3031 = CrsModel::from_epsg(3031).unwrap();
    let ant_wgs = ps3031
        .wgs84_bounds_of_bbox([-500_000.0, -500_000.0, 500_000.0, 500_000.0])
        .expect("Antarctic polar bbox");
    assert_eq!(ant_wgs[0], -180.0);
    assert_eq!(ant_wgs[1], -90.0);
    assert_eq!(ant_wgs[2], 180.0);
    assert!(ant_wgs[3] < -80.0 && ant_wgs[3] > -89.0);

    // Pole enclosure: EPSG:3413 Arctic Polar Stereographic bbox containing the North Pole
    let ps3413 = CrsModel::from_epsg(3413).unwrap();
    let arc_wgs = ps3413
        .wgs84_bounds_of_bbox([-500_000.0, -500_000.0, 500_000.0, 500_000.0])
        .expect("Arctic polar bbox");
    assert_eq!(arc_wgs[0], -180.0);
    assert!(arc_wgs[1] > 80.0 && arc_wgs[1] < 89.0);
    assert_eq!(arc_wgs[2], 180.0);
    assert_eq!(arc_wgs[3], 90.0);

    // Non-finite or completely out-of-domain bboxes -> None
    assert_eq!(utm10.wgs84_bounds_of_bbox([f64::NAN, 0.0, 1.0, 1.0]), None);
    assert_eq!(
        wgs84.transform_bbox(&utm10, [135.0, 30.0, 145.0, 40.0]),
        None
    );

    // Root re-export of GcpPoly is usable directly with wgs84_bounds
    let gcp: Option<&crate::GcpPoly> = None;
    let _ = utm10.wgs84_bounds(&p2c, gcp, 100, 100);
}

#[test]
fn crs_model_epsg_recovers_canonical_codes() {
    // Core & special codes
    assert_eq!(CrsModel::Geographic.epsg(), Some(4326));
    assert_eq!(CrsModel::Epsg3857.epsg(), Some(3857));
    assert_eq!(CrsModel::WorldMercator.epsg(), Some(3395));

    // WGS84 UTM North & South (including 32638 which shares params with earlier table code 2089)
    for code in [32601u16, 32610, 32638, 32660, 32701, 32710, 32760] {
        let crs = CrsModel::from_epsg(code).unwrap();
        assert_eq!(crs.epsg(), Some(code), "UTM EPSG:{code}");
    }

    // Well-known projected & datum-shifted EPSG codes
    for code in [
        3035u16, 3413, 3031, 2154, 6933, 27700, 28992, 2056, 21781, 26710, 4267, 4277,
    ] {
        let crs = CrsModel::from_epsg(code).unwrap();
        assert_eq!(crs.epsg(), Some(code), "EPSG:{code}");
    }

    // Preserved across from_user_str
    for (input, expected) in [
        ("EPSG:4326", 4326u16),
        ("CRS84", 4326),
        ("EPSG:3857", 3857),
        ("EPSG:32610", 32610),
        ("+proj=utm +zone=10 +south", 32710),
        ("EPSG:3035", 3035),
        ("EPSG:3413", 3413),
        ("EPSG:3031", 3031),
    ] {
        let (crs, parsed_code) = CrsModel::from_user_str(input).unwrap();
        assert_eq!(parsed_code, expected);
        assert_eq!(crs.epsg(), Some(expected), "from_user_str({input})");
    }

    // Custom projection not matching any EPSG entry -> None
    let custom = CrsModel::TransverseMercator(TransverseMercator::new(
        Ellipsoid::WGS84,
        12.345,
        1.234,
        0.9997,
        123_456.0,
        654_321.0,
    ));
    assert_eq!(custom.epsg(), None);
}

#[test]
fn crs_model_from_crs_and_to_crs_roundtrip() {
    use crate::{Bounds, Crs, Size, ValueRange};

    // Re-exports from cogzilla_proj root are usable
    let _sz = Size::square(256);
    let _vr = ValueRange::new(0.0, 1.0);
    let _b = Bounds::new(0.0, 0.0, 1.0, 1.0);

    // EPSG variants
    let wgs84 = CrsModel::from_crs(&Crs::WGS84).unwrap();
    assert_eq!(wgs84, CrsModel::Geographic);
    assert_eq!(wgs84.to_crs(), Some(Crs::WGS84));

    let merc = CrsModel::from_crs(&Crs::WEB_MERCATOR).unwrap();
    assert_eq!(merc, CrsModel::Epsg3857);
    assert_eq!(merc.to_crs(), Some(Crs::WEB_MERCATOR));

    let utm10 = CrsModel::from_crs(&Crs::Epsg(32610)).unwrap();
    assert_eq!(utm10.to_crs(), Some(Crs::Epsg(32610)));

    // Legacy 900913 & 3D WGS84 4979
    assert_eq!(
        CrsModel::from_crs(&Crs::Epsg(900913)).unwrap(),
        CrsModel::Epsg3857
    );
    assert_eq!(CrsModel::from_epsg(4979).unwrap(), CrsModel::Geographic);
    assert_eq!(
        CrsModel::from_crs(&Crs::Epsg(4979)).unwrap(),
        CrsModel::Geographic
    );
    assert_eq!(CrsModel::from_epsg(4979).unwrap(), CrsModel::Geographic);
    assert_eq!(
        CrsModel::from_user_str("+init=epsg:4979").unwrap(),
        (CrsModel::Geographic, 4979)
    );
    assert_eq!(
        CrsModel::from_wkt(
            r#"GEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563]],CS[ellipsoidal,3],ID["EPSG",4979]]"#
        )
        .unwrap(),
        (CrsModel::Geographic, 4979)
    );

    // Out-of-u16-range and unknown EPSG codes fail cleanly
    assert!(CrsModel::from_crs(&Crs::Epsg(100_000)).is_err());
    assert!(CrsModel::from_crs(&Crs::Epsg(9999)).is_err());

    // WKT1 & WKT2
    let wkt1 = Crs::Wkt(
        r#"PROJCS["WGS 84 / Pseudo-Mercator",AUTHORITY["EPSG","3857"]]"#.to_string(),
    );
    assert_eq!(CrsModel::from_crs(&wkt1).unwrap(), CrsModel::Epsg3857);

    let wkt2 = Crs::Wkt(
        r#"PROJCRS["WGS 84 / UTM zone 10N",BASEGEOGCRS["WGS 84",ID["EPSG",4326]],ID["EPSG",32610]]"#
            .to_string(),
    );
    assert_eq!(
        CrsModel::from_crs(&wkt2).unwrap().to_crs(),
        Some(Crs::Epsg(32610))
    );

    let wkt_no_epsg = Crs::Wkt(r#"PROJCS["Custom",UNIT["metre",1]]"#.to_string());
    assert!(CrsModel::from_crs(&wkt_no_epsg).is_err());

    // PROJ4
    let proj_utm = Crs::Proj4("+proj=utm +zone=10 +south".to_string());
    assert_eq!(
        CrsModel::from_crs(&proj_utm).unwrap().to_crs(),
        Some(Crs::Epsg(32710))
    );
    let proj_ll = Crs::Proj4("+proj=longlat +datum=WGS84".to_string());
    assert_eq!(CrsModel::from_crs(&proj_ll).unwrap(), CrsModel::Geographic);
    assert!(CrsModel::from_crs(&Crs::Proj4("+proj=bogus".to_string())).is_err());

    // Custom projection has no EPSG -> to_crs() returns None
    let custom = CrsModel::TransverseMercator(TransverseMercator::new(
        Ellipsoid::WGS84,
        12.345,
        1.234,
        0.9997,
        123_456.0,
        654_321.0,
    ));
    assert_eq!(custom.to_crs(), None);
}

#[test]
fn crs_model_transform_bounds_and_wgs84_bounds_of() {
    use crate::Bounds;

    let wgs84 = CrsModel::Geographic;
    let merc = CrsModel::Epsg3857;
    let utm10 = CrsModel::from_epsg(32610).unwrap();

    // Same-CRS fast path
    let sf_wgs = Bounds::new(-122.5, 37.7, -122.3, 37.85);
    assert_eq!(wgs84.transform_bounds(&wgs84, sf_wgs), Some(sf_wgs));
    assert_eq!(wgs84.wgs84_bounds_of(sf_wgs), Some(sf_wgs));

    // WGS84 -> Web Mercator -> WGS84 round-trip
    let sf_merc = wgs84.transform_bounds(&merc, sf_wgs).unwrap();
    assert!(sf_merc.is_finite());
    assert!(sf_merc.min_x < -13_600_000.0 && sf_merc.max_x > -13_650_000.0);
    let sf_back = merc.wgs84_bounds_of(sf_merc).unwrap();
    assert!((sf_back.min_x - sf_wgs.min_x).abs() < 1e-6);
    assert!((sf_back.min_y - sf_wgs.min_y).abs() < 1e-6);
    assert!((sf_back.max_x - sf_wgs.max_x).abs() < 1e-6);
    assert!((sf_back.max_y - sf_wgs.max_y).abs() < 1e-6);

    // UTM Zone 10N -> WGS84 via wgs84_bounds_of
    let sf_utm = wgs84.transform_bounds(&utm10, sf_wgs).unwrap();
    let utm_wgs = utm10.wgs84_bounds_of(sf_utm).unwrap();
    assert!(utm_wgs.contains(-122.4, 37.77));
    assert!((utm_wgs.min_x - sf_wgs.min_x).abs() < 0.05);
    assert!((utm_wgs.max_y - sf_wgs.max_y).abs() < 0.05);

    // Non-finite input returns None
    let bad = Bounds::new(f64::NAN, 0.0, 1.0, 1.0);
    assert_eq!(wgs84.transform_bounds(&merc, bad), None);
    assert_eq!(merc.wgs84_bounds_of(bad), None);
}

#[test]
fn proj_error_kind_classifies_every_variant() {
    let cases: &[(ProjError, ErrorKind)] = &[
        (
            ProjError::UnsupportedCrs {
                reason: "unknown projection method".into(),
                projected: Some(9999),
                geographic: None,
                coord_trans: Some(99),
            },
            ErrorKind::Unsupported,
        ),
        (
            ProjError::InvalidCrsString {
                input: "EPSG:notanumber".into(),
                reason: "invalid EPSG code".into(),
            },
            ErrorKind::InvalidInput,
        ),
    ];

    for (err, expected) in cases {
        assert_eq!(err.kind(), *expected, "unexpected kind for {err:?}");
    }
    // Crate-root re-export matches crs::ErrorKind.
    let root_kind: crate::ErrorKind = ErrorKind::InvalidInput;
    assert_eq!(root_kind, ErrorKind::InvalidInput);
}

#[test]
fn mollweide_from_geo_keys_esri_pe_string_and_bounds() {
    // Exact GeoKeys written by GDAL for `CRS.from_string("ESRI:54009")`:
    // GTModelTypeGeoKey=32767, no ProjectedCSTypeGeoKey, no ProjCoordTransGeoKey,
    // and `ESRI PE String = PROJCS[...]` in PCSCitationGeoKey (3073).
    let pe_string = r#"ESRI PE String = PROJCS["World_Mollweide",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Mollweide"],PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",0.0],UNIT["Meter",1.0]]"#;
    let gk = GeoKeys {
        model_type: Some(32767),
        raster_type: Some(1),
        gt_citation: Some("World_Mollweide".to_string()),
        geographic_type: Some(32767),
        geodetic_datum: Some(6326),
        geog_angular_units: Some(9102),
        semi_major_axis: Some(6_378_137.0),
        inv_flattening: Some(298.257_223_563),
        prime_meridian_long: Some(0.0),
        pcs_citation: Some(pe_string.to_string()),
        proj_linear_units: Some(9001),
        ..Default::default()
    };

    let crs = CrsModel::from_geo_keys(&gk).expect("GDAL ESRI:54009 GeoKeys should parse");
    assert_eq!(crs, CrsModel::world_mollweide());
    assert_eq!(crs.epsg(), None);
    assert_eq!(crs.linear_unit_metres(), 1.0);

    // Regional bounds from issue #1824 reproducer: (-1e6, -1e6, 1e6, 1e6)
    let wgs_regional = crs
        .wgs84_bounds_of(Bounds::new(-1e6, -1e6, 1e6, 1e6))
        .expect("regional Mollweide bounds must resolve");
    assert!(wgs_regional.min_x < -9.5 && wgs_regional.max_x > 9.5);
    assert!(wgs_regional.min_y < -8.0 && wgs_regional.max_y > 8.0);

    // Global Mollweide raster bounds (corners lie outside ellipse, poles at top/bottom)
    let x_max = 2.0 * std::f64::consts::SQRT_2 * Ellipsoid::WGS84.a;
    let y_max = std::f64::consts::SQRT_2 * Ellipsoid::WGS84.a;
    let wgs_global = crs
        .wgs84_bounds_of(Bounds::new(-x_max, -y_max, x_max, y_max))
        .expect("global Mollweide bounds must resolve");
    assert!((wgs_global.min_x + 180.0).abs() < 1e-3);
    assert!((wgs_global.max_x - 180.0).abs() < 1e-3);
    assert!((wgs_global.min_y + 90.0).abs() < 1e-3);
    assert!((wgs_global.max_y - 90.0).abs() < 1e-3);

    // Conflicting linear units override (feet vs Meter in PE string) must be rejected
    let mut bad_unit = gk.clone();
    bad_unit.proj_linear_units = Some(9002);
    assert!(CrsModel::from_geo_keys(&bad_unit).is_err());

    // Non-WGS84 datum in ESRI PE String must be rejected
    let mut bad_datum = gk.clone();
    bad_datum.pcs_citation = Some(
        r#"ESRI PE String = PROJCS["NAD27_Mollweide",GEOGCS["GCS_North_American_1927",DATUM["D_North_American_1927",SPHEROID["Clarke_1866",6378206.4,294.9786982]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Mollweide"],PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",0.0],UNIT["Meter",1.0]]"#.to_string(),
    );
    assert!(CrsModel::from_geo_keys(&bad_datum).is_err());

    // ProjectionGeoKey (3074) with a real code must take precedence over stale ESRI PE String
    let mut with_3074 = gk.clone();
    with_3074.projection_code = Some(16031);
    assert!(CrsModel::from_geo_keys(&with_3074).is_err());

    // Unrecognized ProjLinearUnitsGeoKey (e.g. 9036 km) must be rejected
    let mut km_unit = gk.clone();
    km_unit.proj_linear_units = Some(9036);
    assert!(CrsModel::from_geo_keys(&km_unit).is_err());

    // Contradictory ESRI:54009 authority in ESRI PE String (central_meridian=30) must be rejected
    let mut bad_auth = gk.clone();
    bad_auth.pcs_citation = Some(
        r#"ESRI PE String = PROJCS["World_Mollweide",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["Degree",0.0174532925199433]],PROJECTION["Mollweide"],PARAMETER["central_meridian",30],UNIT["metre",1],AUTHORITY["ESRI","54009"]]"#.to_string(),
    );
    assert!(CrsModel::from_geo_keys(&bad_auth).is_err());

    // Conflicting explicit GeoKeys sphere radius vs PE string WGS84 must be rejected
    let mut bad_ellip = gk;
    bad_ellip.semi_major_axis = Some(6_371_000.0);
    bad_ellip.inv_flattening = Some(0.0);
    assert!(CrsModel::from_geo_keys(&bad_ellip).is_err());

    // Bbox wider than the Mollweide ellipse at the equator ([-19e6, -1e6, 19e6, 1e6])
    // must resolve the full [-180°, +180°] longitude span via ellipse-boundary intersections.
    let wgs_wide = crs
        .wgs84_bounds_of_bbox([-19_000_000.0, -1_000_000.0, 19_000_000.0, 1_000_000.0])
        .expect("wide equatorial Mollweide bbox must resolve");
    assert!((wgs_wide[0] + 180.0).abs() < 1e-3, "got {wgs_wide:?}");
    assert!((wgs_wide[2] - 180.0).abs() < 1e-3, "got {wgs_wide:?}");

    // Forward Geographic -> shifted Mollweide (lon0 = -30°, cut at +150°) crossing the cut
    let shifted_moll = CrsModel::Mollweide(crate::Mollweide::new(Ellipsoid::WGS84, -30.0, 0.0, 0.0));
    let fwd = CrsModel::Geographic
        .transform_bbox(&shifted_moll, [100.0, -10.0, 180.0, 10.0])
        .expect("forward shifted Mollweide bbox must resolve");
    assert!(fwd[0] < -17_000_000.0 && fwd[2] > 17_000_000.0, "got {fwd:?}");
}

#[test]
fn geostationary_from_geo_keys_gdal_esri_pe_string_goes_and_meteosat() {
    // GOES-16 (sweep=x) as encoded by GDAL in PCSCitationGeoKey (GeoAsciiParamsTag 34737)
    let goes_pe = r#"ESRI PE String = PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],PARAMETER["satellite_height",35786023],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],EXTENSION["PROJ4","+proj=geos +h=35786023 +lon_0=-75 +sweep=x +datum=WGS84 +units=m +no_defs"]]"#;
    let gk_goes = GeoKeys {
        model_type: Some(32767),
        raster_type: Some(1),
        geographic_type: Some(4326),
        geog_angular_units: Some(9102),
        pcs_citation: Some(goes_pe.to_string()),
        proj_linear_units: Some(9001),
        ..Default::default()
    };

    let goes = CrsModel::from_geo_keys(&gk_goes).expect("GDAL GOES-16 GeoKeys should parse");
    assert_eq!(goes.epsg(), None);
    assert!(matches!(
        goes,
        CrsModel::Geostationary(g)
            if g.sweep == SweepAxis::X
                && (g.h - 35_786_023.0).abs() < 1e-6
                && (g.lon0.to_degrees() + 75.0).abs() < 1e-9
    ));
    let (gx, gy) = goes.from_lonlat_deg(-100.0, 40.0);
    assert!((gx - (-1_947_935.149)).abs() < 1.0 && (gy - 3_852_931.246).abs() < 1.0);
    let (rlon, rlat) = goes.to_lonlat_deg(gx, gy);
    assert!((rlon + 100.0).abs() < 1e-6 && (rlat - 40.0).abs() < 1e-6);

    // Meteosat (sweep=y) via GTCitationGeoKey (1026)
    let met_pe = r#"ESRI PE String = PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",0],PARAMETER["satellite_height",35785831],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],EXTENSION["PROJ4","+proj=geos +h=35785831 +lon_0=0 +sweep=y +datum=WGS84 +units=m +no_defs"]]"#;
    let gk_met = GeoKeys {
        model_type: Some(32767),
        raster_type: Some(1),
        gt_citation: Some(met_pe.to_string()),
        proj_linear_units: Some(9001),
        ..Default::default()
    };
    let met = CrsModel::from_geo_keys(&gk_met).expect("GDAL Meteosat GeoKeys should parse");
    assert!(matches!(
        met,
        CrsModel::Geostationary(g)
            if g.sweep == SweepAxis::Y && (g.h - 35_785_831.0).abs() < 1e-6
    ));
    let (mx, my) = met.from_lonlat_deg(15.0, 30.0);
    let (mlon, mlat) = met.to_lonlat_deg(mx, my);
    assert!((mlon - 15.0).abs() < 1e-6 && (mlat - 30.0).abs() < 1e-6);

    // ProjectionGeoKey (3074) precedence, linear unit & ellipsoid reconciliation
    let mut with_3074 = gk_goes.clone();
    with_3074.projection_code = Some(16031);
    assert!(CrsModel::from_geo_keys(&with_3074).is_err());

    let mut bad_unit = gk_goes.clone();
    bad_unit.proj_linear_units = Some(9002);
    assert!(CrsModel::from_geo_keys(&bad_unit).is_err());

    let mut km_unit = gk_goes.clone();
    km_unit.proj_linear_units = Some(9036);
    assert!(CrsModel::from_geo_keys(&km_unit).is_err());

    let mut bad_ellip = gk_goes;
    bad_ellip.geographic_type = Some(32767);
    bad_ellip.semi_major_axis = Some(6_371_000.0);
    bad_ellip.inv_flattening = Some(0.0);
    assert!(CrsModel::from_geo_keys(&bad_ellip).is_err());

    // Real GDAL 3.12 / rasterio 1.5 GeoTIFF outputs:
    // 1. Meteosat ESRI PE String with PARAMETER["Height", ...] & Option=0 (no EXTENSION["PROJ4"])
    let gdal_met_pe = r#"ESRI PE String = PROJCS["unnamed",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",0.0],PARAMETER["Longitude_Of_Center",0.0],PARAMETER["Height",35785831.0],PARAMETER["Option",0.0],UNIT["Meter",1.0]]"#;
    let gk_gdal_met = GeoKeys {
        model_type: Some(32767),
        raster_type: Some(1),
        geographic_type: Some(4326),
        geog_angular_units: Some(9102),
        pcs_citation: Some(gdal_met_pe.to_string()),
        proj_linear_units: Some(9001),
        ..Default::default()
    };
    let gdal_met = CrsModel::from_geo_keys(&gk_gdal_met)
        .expect("GDAL 3.12 Meteosat ESRI PE String should parse");
    assert!(matches!(
        gdal_met,
        CrsModel::Geostationary(g)
            if g.sweep == SweepAxis::Y && (g.h - 35_785_831.0).abs() < 1e-6
    ));

    // 2. GOES-16 in kilometres (ProjLinearUnitsGeoKey = 9036 + UNIT["kilometre", 1000] + Unknown based on GRS 1980)
    let gdal_km_pe = r#"ESRI PE String = PROJCS["unnamed",GEOGCS["unknown",DATUM["Unknown based on GRS 1980 ellipsoid",SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],PARAMETER["satellite_height",35786.023],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["kilometre",1000],EXTENSION["PROJ4","+proj=geos +h=35786023 +lon_0=-75 +sweep=x +a=6378137 +b=6356752.31414 +units=km +no_defs"]]"#;
    let gk_gdal_km = GeoKeys {
        model_type: Some(32767),
        raster_type: Some(1),
        geographic_type: Some(32767),
        semi_major_axis: Some(6_378_137.0),
        inv_flattening: Some(298.257_222_101),
        geog_angular_units: Some(9102),
        pcs_citation: Some(gdal_km_pe.to_string()),
        proj_linear_units: Some(9036),
        ..Default::default()
    };
    let gdal_km =
        CrsModel::from_geo_keys(&gk_gdal_km).expect("GDAL 3.12 km GOES-16 GeoKeys should parse");
    assert!(matches!(
        gdal_km,
        CrsModel::Geostationary(g)
            if g.sweep == SweepAxis::X
                && (g.h - 35_786_023.0).abs() < 1e-3
                && (g.unit - 1000.0).abs() < 1e-9
    ));
}
