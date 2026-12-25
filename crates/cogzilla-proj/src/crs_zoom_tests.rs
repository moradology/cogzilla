//! CoordPlan / TMS zoom-range tests for `CrsModel` (the projection engine itself is tested in
//! the external `pure-proj` crate).

use crate::plan::CoordPlan;
use crate::zoom::zoom_for_res;
use crate::*;

#[test]
fn adaptive_low_zoom_matches_exact_projection_within_0_1_px() {
    let cases: &[(u16, Affine2D, u32, u32, TileCoord)] = &[
        (
            32610,
            Affine2D {
                a: 30.0,
                b: 0.0,
                c: 500_000.0,
                d: 0.0,
                e: -30.0,
                f: 4_250_000.0,
            },
            4096,
            4096,
            TileCoord::new(5, 5, 12),
        ),
        (
            32610,
            Affine2D {
                a: 30.0,
                b: 0.0,
                c: 500_000.0,
                d: 0.0,
                e: -30.0,
                f: 4_250_000.0,
            },
            4096,
            4096,
            TileCoord::new(8, 40, 98),
        ),
        (
            5070,
            Affine2D {
                a: 1000.0,
                b: 0.0,
                c: -2_000_000.0,
                d: 0.0,
                e: -1000.0,
                f: 3_000_000.0,
            },
            4000,
            3000,
            TileCoord::new(4, 3, 6),
        ),
        (
            3413,
            Affine2D {
                a: 1000.0,
                b: 0.0,
                c: -1_000_000.0,
                d: 0.0,
                e: -1000.0,
                f: 1_000_000.0,
            },
            2000,
            2000,
            TileCoord::new(3, 3, 1),
        ),
    ];

    for &(epsg, p2c, w, h, tile) in cases {
        let gk = {
            let mut gk = GeoKeys::default();
            gk.projected_cs_type = Some(epsg);
            gk
        };
        let crs = CrsModel::from_geokeys(&gk).unwrap();
        let c2p = p2c.invert().unwrap();
        let plan = CoordPlan::<256>::build(&crs, &c2p, None, w, h, tile)
            .unwrap_or_else(|| panic!("expected non-empty plan for EPSG:{epsg} z={}", tile.z()));
        let eval_plan_px = |px: usize, py: usize| -> (f32, f32) {
            match &plan {
                CoordPlan::Exact2D { u, v, .. } => (u[py * 256 + px], v[py * 256 + px]),
                CoordPlan::Grid2D(grid) => grid.eval_uv(px, py),
                CoordPlan::Separable1D { u, v, .. } => (u[px], v[py]),
            }
        };

        let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tile).to_array();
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
                let (sx, sy) = crate::tiles::from_3857(&crs, mx, my);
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
                        tile.z()
                    );
                    let err = (au + plan.origin().col as f32 - eu)
                        .abs()
                        .max((av + plan.origin().row as f32 - ev).abs());
                    max_err = max_err.max(err);
                    checked += 1;
                }
            }
        }
        assert!(checked > 0, "no in-bounds pixels checked for EPSG:{epsg}");
        assert!(
            max_err <= 0.055,
            "EPSG:{epsg} z={} max projection error {max_err} px > 0.055 px",
            tile.z()
        );
    }
}

fn keys(f: impl FnOnce(&mut GeoKeys)) -> GeoKeys {
    let mut gk = GeoKeys::default();
    f(&mut gk);
    gk
}

/// North-up (or rotated and sheared) synthetic raster of `npx` x `npx` pixels over `extent_m`.
fn grid2d_gate_raster(
    epsg: u16,
    ox: f64,
    oy: f64,
    extent_m: f64,
    npx: u32,
    rot_deg: f64,
) -> (CrsModel, Affine2D) {
    let gk = {
        let mut gk = GeoKeys::default();
        gk.projected_cs_type = Some(epsg);
        gk
    };
    let crs = CrsModel::from_geokeys(&gk).unwrap();
    let res = extent_m / npx as f64;
    let (s, c) = rot_deg.to_radians().sin_cos();
    let shear = if rot_deg != 0.0 { 0.2 } else { 0.0 };
    let p2c = Affine2D {
        a: res * c,
        b: res * (s + shear),
        c: ox,
        d: res * s,
        e: -res * c,
        f: oy,
    };
    (crs, p2c.invert().unwrap())
}

/// Pixels of a `Grid2D` plan whose interpolated centre lies inside the raster sample extent.
fn grid2d_pixels_in_raster(plan: &CoordPlan<256>, npx: u32) -> usize {
    let CoordPlan::Grid2D(grid) = plan else {
        panic!("expected Grid2D");
    };
    let (grid_u, grid_v) = grid.knots();
    let hi = f64::from(npx) - 0.5;
    let mut n = 0;
    for py in 0..256usize {
        for px in 0..256usize {
            let i = (py / 16) * crate::GRID_DIM + px / 16;
            let (fx, fy) = ((px % 16) as f64 / 16.0, (py % 16) as f64 / 16.0);
            let at = |g: &[f64; crate::GRID_DIM * crate::GRID_DIM]| {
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
        let tile = TileCoord::new(2, x, y);
        let plan =
            CoordPlan::<256>::build(&crs, &c2p, None, 16, 16, tile).expect("tile holds the raster");
        assert!(
            matches!(plan, CoordPlan::Grid2D(_)),
            "z2/{x}/{y} must use the 17x17 grid"
        );
        assert!(grid2d_pixels_in_raster(&plan, 16) > 0);
    }
}

#[test]
fn grid2d_tile_with_no_pixel_in_the_raster_is_none() {
    // (epsg, origin, extent, npx, rotation, tile): in every case the bounding box of the 289
    // knots overlaps the raster but no output pixel centre lands inside it.
    let cases: &[(u16, f64, f64, f64, u32, f64, TileCoord)] = &[
        // curved low-zoom footprint south of the raster
        (
            5070,
            -2_400_000.0,
            3_200_000.0,
            4_800_000.0,
            16,
            0.0,
            TileCoord::new(2, 0, 2),
        ),
        (
            5070,
            -2_400_000.0,
            3_200_000.0,
            4_800_000.0,
            16,
            0.0,
            TileCoord::new(2, 1, 2),
        ),
        (
            5070,
            -2_400_000.0,
            3_200_000.0,
            4_800_000.0,
            16,
            0.0,
            TileCoord::new(2, 0, 3),
        ),
        // the same above z8, where the grid was already in use before low-zoom promotion
        (
            5070,
            -2_400_000.0,
            3_200_000.0,
            4_800_000.0,
            4096,
            0.0,
            TileCoord::new(9, 72, 177),
        ),
        // rotated raster: one cell's own bounding box overlaps the raster corner, the cell does not
        (
            32633,
            200_000.0,
            7_500_000.0,
            600_000.0,
            4096,
            30.0,
            TileCoord::new(7, 70, 35),
        ),
        (
            3034,
            2_000_000.0,
            5_500_000.0,
            4_000_000.0,
            256,
            30.0,
            TileCoord::new(3, 2, 1),
        ),
    ];
    for &(epsg, ox, oy, extent, npx, rot, tile) in cases {
        let (crs, c2p) = grid2d_gate_raster(epsg, ox, oy, extent, npx, rot);
        let plan = CoordPlan::<256>::build(&crs, &c2p, None, npx, npx, tile);
        assert!(
            plan.is_none(),
            "EPSG:{epsg} {npx}px rot={rot} {}/{}/{} has no pixel in the raster and must be None",
            tile.z(),
            tile.x(),
            tile.y()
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
                let tile = TileCoord::new(z, x, y);
                if let Some(plan @ CoordPlan::Grid2D(_)) =
                    CoordPlan::<256>::build(&crs, &c2p, None, 16, 16, tile)
                {
                    grids += 1;
                    assert!(
                        grid2d_pixels_in_raster(&plan, 16) > 0,
                        "{z}/{x}/{y} is Grid2D with no pixel in the raster"
                    );
                }
            }
        }
    }
    assert!(
        grids > 20,
        "sweep must exercise the grid path ({grids} Grid2D plans)"
    );
}

#[test]
fn grid2d_raster_gate_leaves_source_bounds_pixel_exact() {
    // The source window and `all_in_bounds` come from the pixels a tile samples (0..=255), not
    // from the knot one pixel past its far edge: these tiles end within one output pixel of the
    // raster's last column/row and must stay `all_in_bounds`.
    let (crs, c2p) = grid2d_gate_raster(32610, 200_000.0, 5_000_000.0, 600_000.0, 4096, 30.0);
    let plan =
        CoordPlan::<256>::build(&crs, &c2p, None, 4096, 4096, TileCoord::new(13, 1290, 3037))
            .unwrap();
    assert!(matches!(plan, CoordPlan::Grid2D(_)));
    assert_eq!(plan.src_pixel_bounds(), (0, 36, 2654, 2686));
    assert!(plan.all_in_bounds());

    // A tile straddling the raster edge keeps the full window of the pixels it holds.
    let (crs, c2p) = grid2d_gate_raster(32610, 200_000.0, 5_000_000.0, 600_000.0, 16, 0.0);
    let plan =
        CoordPlan::<256>::build(&crs, &c2p, None, 16, 16, TileCoord::new(9, 75, 192)).unwrap();
    assert_eq!(plan.src_pixel_bounds(), (0, 0, 11, 14));
    assert!(!plan.all_in_bounds());
}

#[test]
fn grid2d_touches_raster_is_exact_per_pixel() {
    use cogzilla_raster::grid::grid_touches_raster;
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
    assert!(!grid_touches_raster(
        &gu,
        &gv,
        256,
        256,
        [-0.5, hi],
        [-0.5, hi]
    ));

    // only the last sampled pixel column (px 255) reaches the raster's left edge
    let (gu, gv) = grid(-255.5, 10.0, 1.0, 0.0, 0.0, 0.25);
    assert!(grid_touches_raster(
        &gu,
        &gv,
        256,
        256,
        [-0.5, hi],
        [-0.5, hi]
    ));
    // one output pixel further left: the knot at px 256 is on the edge, no sampled pixel is
    let (gu, gv) = grid(-256.5, 10.0, 1.0, 0.0, 0.0, 0.25);
    assert!(!grid_touches_raster(
        &gu,
        &gv,
        256,
        256,
        [-0.5, hi],
        [-0.5, hi]
    ));

    // 45-degree footprint (`v - v0 >= |u - u0|`) whose edge passes 0.7 px outside the raster's
    // bottom-left corner `(-0.5, 99.5)`: cells along that edge have bounding boxes that overlap
    // the raster, yet no pixel centre is inside it.
    let k = std::f32::consts::FRAC_1_SQRT_2;
    let (gu, gv) = grid(-60.0, 41.0, k, -k, k, k);
    let cell_box_overlaps = (0..G - 1).any(|gy| {
        (0..G - 1).any(|gx| {
            let i = gy * G + gx;
            let c = [i, i + 1, i + G, i + G + 1];
            let (lo_u, hi_u) = c.iter().fold((f32::MAX, f32::MIN), |a, &j| {
                (a.0.min(gu[j]), a.1.max(gu[j]))
            });
            let (lo_v, hi_v) = c.iter().fold((f32::MAX, f32::MIN), |a, &j| {
                (a.0.min(gv[j]), a.1.max(gv[j]))
            });
            hi_u >= -0.5 && lo_u <= hi && hi_v >= -0.5 && lo_v <= hi
        })
    });
    assert!(
        cell_box_overlaps,
        "case must defeat a bounding-box-only test"
    );
    assert!(!grid_touches_raster(
        &gu,
        &gv,
        256,
        256,
        [-0.5, hi],
        [-0.5, hi]
    ));
    // three pixels closer: the edge now cuts the corner and pixels land inside
    let (gu, gv) = grid(-60.0, 38.0, k, -k, k, k);
    assert!(grid_touches_raster(
        &gu,
        &gv,
        256,
        256,
        [-0.5, hi],
        [-0.5, hi]
    ));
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
        &CrsModel::WEB_MERCATOR,
        &crs_to_pixel,
        None,
        1024,
        1024,
        TileCoord::new(0, 0, 0),
    );
    assert!(
        plan.is_some(),
        "high-res COG at z=0 must not overflow i32 and drop tile"
    );
}

#[test]
fn antimeridian_utm_bounds_and_zoom_range_are_accurate() {
    // UTM Zone 60N (EPSG:32660, central meridian 177°E) 10m raster spanning ~179.5°E to ~179.5°W
    let crs = CrsModel::from_geokeys(&keys(|k| {
        k.projected_cs_type = Some(32660);
    }))
    .unwrap();
    let (cx, cy) = crs.from_lonlat_deg_raw(180.0, 0.0);
    let aff = Affine2D {
        a: 10.0,
        b: 0.0,
        c: cx - 50_000.0,
        d: 0.0,
        e: -10.0,
        f: cy + 50_000.0,
    };
    let b = crs
        .wgs84_bounds(&aff, None, 10_000, 10_000)
        .to_unwrapped_bounds();
    assert!(
        b.min_x > 179.0 && b.min_x < 180.0,
        "expected narrow west edge near 179.55°E, got {}",
        b.min_x
    );
    assert!(
        b.max_x > 180.0 && b.max_x < 181.0,
        "expected narrow unwrapped east edge near 180.45°E, got {}",
        b.max_x
    );
    let (_minz, maxz) = crs.web_mercator_zoom_range(&aff, 10_000, 10_000, 16.0);
    assert!(
        maxz >= 13,
        "10m antimeridian raster should have maxzoom >= 13, got {maxz}"
    );

    // Polar-centered Polar Stereographic (EPSG:3413) 100m raster at North Pole (lat=90°):
    // world_crs84_zoom_range must not collapse to 0 from the 1/cos(lat) longitude singularity.
    let polar = CrsModel::from_geokeys(&keys(|k| {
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
    assert!(
        p_maxz >= 9 && p_minz <= p_maxz,
        "100m polar raster should have CRS84 maxzoom >= 9, got ({p_minz}, {p_maxz})"
    );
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
        CrsModel::from_geokeys(&keys(|k| {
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
        zooms(
            &utm(32632),
            10_980,
            10_980,
            [399_960.0, 5_090_220.0, 509_760.0, 5_200_020.0]
        ),
        (7, 13)
    );
    assert_eq!(
        zooms(
            &utm(32633),
            10_980,
            10_980,
            [499_980.0, 6_790_200.0, 609_780.0, 6_900_000.0]
        ),
        (7, 13)
    );
    assert_eq!(
        zooms(
            &utm(32619),
            7_621,
            7_791,
            [300_000.0, 100_000.0, 528_630.0, 333_730.0]
        ),
        (7, 12)
    );
    assert_eq!(
        zooms(
            &utm(32755),
            10_980,
            10_980,
            [300_000.0, 5_690_220.0, 409_800.0, 5_800_020.0]
        ),
        (8, 14)
    );
    assert_eq!(
        zooms(&CrsModel::WGS84, 3_600, 1_800, [-10.0, 30.0, 26.0, 48.0]),
        (3, 7)
    );
    assert_eq!(
        zooms(
            &CrsModel::WEB_MERCATOR,
            4_096,
            2_048,
            [500_000.0, 5_300_000.0, 622_304.0, 5_361_152.0]
        ),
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
    assert!(CrsModel::WGS84.lon_domain(&p2c, 360).is_0_360());
    let wb = CrsModel::WGS84.wgs84_bounds(&p2c, None, 360, 180);
    assert_eq!(
        wb.to_unwrapped_bounds().to_array(),
        [-180.0, -90.0, 180.0, 90.0]
    );
    // Western Hemisphere WebMercator tile (z=2, x=0, y=1 covers lon -180..-90, lat 0..66.5)
    let plan = CoordPlan::<256>::build(
        &CrsModel::WGS84,
        &c2p,
        None,
        360,
        180,
        TileCoord::new(2, 0, 1),
    )
    .expect("0..360 geographic grid should intersect Western Hemisphere tile");
    let (c0, c1, _, _) = plan.src_pixel_bounds();
    assert!(
        c0 >= 178 && c1 <= 272,
        "expected wrapped cols in [178..272], got {c0}..{c1}"
    );

    // Verify EPSG:3395 World Mercator forward/inverse round-trip accuracy (< 1e-9 deg)
    for (lon, lat) in [
        (10.0, 45.0),
        (-122.4194, 37.7749),
        (140.0, -35.0),
        (0.0, 0.0),
    ] {
        let world = CrsModel::from_epsg(3395).unwrap();
        let (mx, my) = CrsModel::WGS84
            .transformer_to(&world)
            .point(lon, lat)
            .ok()
            .unwrap();
        let (rlon, rlat) = world.to_lonlat_deg_raw(mx, my);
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
    for tile in [TileCoord::new(9, 14, 342), TileCoord::new(12, 113, 2743)] {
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
        CrsModel::WGS84
            .wgs84_bounds(&p2c_east, None, 1024, 1024)
            .to_unwrapped_bounds()
            .to_array(),
        [170.0, -20.0, 190.0, 0.0]
    );
    // Still serves tiles west of antimeridian (z=4/0/8 covers lon -180..-157.5, lat -21.9..0)
    let c2p_east = p2c_east.invert().unwrap();
    assert!(
        CoordPlan::<256>::build(
            &CrsModel::WGS84,
            &c2p_east,
            None,
            1024,
            1024,
            TileCoord::new(4, 0, 8),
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
    // West-antimeridian footprints are normalized to an eastward arc from 170°E across ±180°.
    let west = CrsModel::WGS84.wgs84_bounds(&p2c_west, None, 1024, 1024);
    assert!(west.crosses_antimeridian());
    assert_eq!((west.west(), west.east()), (170.0, -170.0));
    assert_eq!((west.south, west.north), (-20.0, 0.0));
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
    assert_eq!(
        ps3031.web_mercator_zoom_range(&p2c_3031, 1024, 1024, 4.0),
        (2, 2)
    );
    let (rx_3031, ry_3031) =
        crate::target_resolution_for_tile(&ps3031, TileCoord::new(1, 1, 1), 256);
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
    assert_eq!(
        ups.web_mercator_zoom_range(&p2c_ups, 1024, 1024, 4.0),
        (2, 2)
    );
    let (rx_ups, ry_ups) = crate::target_resolution_for_tile(&ups, TileCoord::new(3, 6, 0), 256);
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
        let crs =
            CrsModel::from_epsg(u32::from(code)).unwrap_or_else(|e| panic!("EPSG:{code}: {e}"));
        for &(lon, lat, ex, ey) in pts {
            let (gx, gy) = crs.from_lonlat_deg_raw(lon, lat);
            assert!(
                (gx - ex).abs() < 1e-5 && (gy - ey).abs() < 1e-5,
                "EPSG:{code} forward ({lon},{lat}): got ({gx:.6},{gy:.6}), expected ({ex:.6},{ey:.6})"
            );
            let (rlon, rlat) = crs.to_lonlat_deg_raw(gx, gy);
            assert!(
                (rlon - lon).abs() < 1e-9 && (rlat - lat).abs() < 1e-9,
                "EPSG:{code} inverse ({gx:.6},{gy:.6}): got ({rlon:.9},{rlat:.9}), expected ({lon},{lat})"
            );
        }
    }

    // Edge case: |q| slightly above qp from rounding clamps cleanly to +-90 deg;
    // far beyond poles returns NaN.
    let crs_6933 = CrsModel::from_epsg(6933).unwrap();
    let Projection::CylindricalEqualArea(cea) = crs_6933.projection() else {
        unreachable!()
    };
    let y_pole = cea.forward_y(std::f64::consts::FRAC_PI_2);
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
    let plan = CoordPlan::<256>::build(&crs6933, &c2p, None, 1024, 512, TileCoord::new(2, 3, 1))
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
    assert_eq!(
        CrsModel::WGS84.lon_domain(&p2c, 100).wrap_above(),
        Some(-170.0)
    );
    // WebMercator z=4, x=15, y=8 covers lon [+157.5, +180], lat [-21.94, 0] -> overlaps +170..+180 (-190..-180)
    let plan = CoordPlan::<256>::build(
        &CrsModel::WGS84,
        &c2p,
        None,
        100,
        100,
        TileCoord::new(4, 15, 8),
    )
    .expect("z=4/15/8 (+157.5..+180) must intersect [-190, -170] geographic COG");
    assert!(matches!(plan, CoordPlan::Separable1D { .. }));
}

#[test]
fn geostationary_full_disk_bounds_and_coord_plan_limb_behavior() {
    // GOES-16 ABI full disk in radians: [-0.151872..+0.151872] over 5424x5424
    let goes = Geostationary::new(
        Ellipsoid::GRS80,
        35_786_023.0,
        -75.0,
        SweepAxis::X,
        0.0,
        0.0,
    );
    // Scan angles in radians: one CRS unit is `h` metres.
    let crs = CrsModel::new(Projection::Geostationary(goes))
        .with_linear_unit(LinearUnit::new(35_786_023.0).unwrap());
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
    let [w, s, e, n] = crs
        .wgs84_bounds(&p2c, None, 5424, 5424)
        .to_unwrapped_bounds()
        .to_array();
    assert!(
        w < -150.0 && e > 0.0,
        "GOES-16 full-disk lon bounds clipped: [{w}, {e}]"
    );
    assert!(
        s < -80.0 && n > 80.0,
        "GOES-16 full-disk lat bounds clipped: [{s}, {n}]"
    );

    // Himawari-8 full disk (lon0=140.7E) crosses +-180 antimeridian
    let hima = CrsModel::new(Projection::Geostationary(Geostationary::new(
        Ellipsoid::WGS84,
        35_785_863.0,
        140.7,
        SweepAxis::Y,
        0.0,
        0.0,
    )));
    let h_span = 5_500_000.0 * 2.0;
    let h_p2c = Affine2D {
        a: h_span / 5500.0,
        b: 0.0,
        c: -5_500_000.0,
        d: 0.0,
        e: -h_span / 5500.0,
        f: 5_500_000.0,
    };
    let [hw, hs, he, hn] = hima
        .wgs84_bounds(&h_p2c, None, 5500, 5500)
        .to_unwrapped_bounds()
        .to_array();
    assert_eq!((hw, he), (-180.0, 180.0));
    assert!(hs < -80.0 && hn > 80.0);

    // The equatorial limb is at 6.2995°E. Tile 265 starts at 6.328125°E, entirely in space.
    let far_side = TileCoord::new(9, 265, 255);
    assert!(CoordPlan::<256>::build(&crs, &c2p, None, 5424, 5424, far_side).is_none());
    let limb_plan = CoordPlan::<256>::build(
        &crs,
        &c2p,
        None,
        5424,
        5424,
        TileCoord::new(far_side.z(), 264, far_side.y()),
    )
    .expect("limb-straddling tile must produce Exact2D plan");
    match limb_plan {
        CoordPlan::Exact2D { u, v, .. } => {
            let finite_count = u
                .iter()
                .zip(v.iter())
                .filter(|(uu, vv)| uu.is_finite() && vv.is_finite())
                .count();
            let nan_count = u.len() - finite_count;
            assert!(
                finite_count > 0 && nan_count > 0,
                "expected mix of Earth and space pixels: finite={finite_count}, nan={nan_count}"
            );
        }
        _ => panic!("limb-straddling tile must fall back to Exact2D"),
    }

    // Interior CONUS tile at z=10 (x=280 ~ -81.5W, y=385 ~ 39.6N) stays on Grid2D fast path!
    let conus_plan =
        CoordPlan::<256>::build(&crs, &c2p, None, 5424, 5424, TileCoord::new(10, 280, 385))
            .expect("CONUS interior tile must intersect GOES-16");
    assert!(matches!(conus_plan, CoordPlan::Grid2D(_)));

    // Far-hemisphere tile (Tokyo ~139.7E, 35.7N: z=5, x=28, y=12) returns None cleanly
    assert!(
        CoordPlan::<256>::build(&crs, &c2p, None, 5424, 5424, TileCoord::new(5, 28, 12)).is_none()
    );
}

#[test]
fn z18_mercator_preserves_adjacent_columns_and_absolute_window() {
    let tile = TileCoord::new(18, 196608, 131072);
    let scale = (1u32 << 26) as f64 / (2. * ORIGIN_SHIFT);
    let affine = Affine2D {
        a: scale,
        b: 0.,
        c: 33_554_432.,
        d: 0.,
        e: -scale,
        f: 0.,
    };
    let plan = CoordPlan::<256>::build(&CrsModel::WEB_MERCATOR, &affine, None, 1 << 26, 256, tile)
        .unwrap();
    assert_eq!(
        plan.origin(),
        PlanOrigin {
            col: 50_331_648,
            row: 0
        }
    );
    assert_eq!(plan.src_pixel_bounds(), (50_331_648, 50_331_904, 0, 255));
    let CoordPlan::Separable1D { u, v, .. } = plan else {
        panic!()
    };
    for i in 0..256 {
        assert_eq!(u[i], i as f32);
        assert!((v[i] - i as f32).abs() < 1e-5);
    }
}

#[test]
fn adaptive_ups_preserves_bottom_edge_pixels() {
    let crs = CrsModel::from_epsg(5041).unwrap();
    // Rotate the narrow raster along the parallel at the bottom of the
    // 16x16 cell starting at (128, 0). Only the arc near its midpoint enters.
    let (sin, cos) = 11.25_f64.to_radians().sin_cos();
    let affine = Affine2D {
        a: 1500.0 * sin,
        b: 2000.0 * cos,
        c: 2_093_700.0,
        d: -1500.0 * cos,
        e: 2000.0 * sin,
        f: 1_200_884.0,
    };
    let tile = TileCoord::new(0, 0, 0);
    let plan = CoordPlan::<256>::build(&crs, &affine.invert().unwrap(), None, 16, 64, tile)
        .expect("UPS raster intersects the world tile");
    let CoordPlan::Exact2D { u, v, .. } = plan else {
        panic!("expected adaptive plan")
    };
    for x in 134..=137 {
        let i = 15 * 256 + x;
        assert!(
            (0.0..16.0).contains(&u[i]) && (0.0..64.0).contains(&v[i]),
            "({x}, 15): {}, {}",
            u[i],
            v[i]
        );
    }
}
