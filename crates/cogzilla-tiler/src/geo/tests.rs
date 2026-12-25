use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use cogzilla_io::{MemoryByteStore, OpenedCog};
use cogzilla_raster::Affine2D;

use super::*;

#[test]
fn seam_contact_and_shifted_web_mercator_bounds() {
    assert!(wgs84_bboxes_intersect(
        [170.0, 0.0, 180.0, 1.0],
        [-180.0, 0.0, -170.0, 1.0]
    ));
    let merc = CrsModel::WEB_MERCATOR;
    let bounds = reproject_wgs84_bounds([200.0, 0.0, 210.0, 1.0], &merc).unwrap();
    assert_eq!(bounds[0], merc.from_lonlat_deg_raw(-160.0, 0.0).0);
    assert_eq!(bounds[2], merc.from_lonlat_deg_raw(-150.0, 1.0).0);
    let crossing = reproject_wgs84_bounds([170.0, 0.0, -170.0, 1.0], &merc).unwrap();
    assert_eq!(
        [crossing[0], crossing[2]],
        [-cogzilla_proj::ORIGIN_SHIFT, cogzilla_proj::ORIGIN_SHIFT]
    );
}

#[test]
fn multi_turn_render_bbox_keeps_the_requested_west() {
    let geo = CrsModel::WGS84;
    assert_eq!(
        normalize_render_bbox([530.0, 0.0, -170.0, 1.0], &geo).unwrap(),
        [530.0, 0.0, 550.0, 1.0]
    );
    assert!(normalize_render_bbox([180.0, 0.0, -180.0, 1.0], &geo).is_err());
}

#[test]
fn polar_bounds_include_closest_point_to_pole() {
    let polar = CrsModel::from_epsg(3413).unwrap();
    let bounds = unproject_bbox_to_wgs84([-1e6, -2e6, 2e6, -1e6], &polar).unwrap();
    assert!(bounds[3] >= 80.78, "{bounds:?}");
}

#[test]
fn polar_bounds_include_the_cardinal_meridian_between_edge_samples() {
    let polar = CrsModel::from_epsg(3413).unwrap();
    let bb = [-87.0, 70.0, 90.0, 75.0];
    let projected = CrsModel::WGS84
        .transformer_to(&polar)
        .bounds(cogzilla_proj::Bounds::from_array(bb))
        .ok()
        .map(cogzilla_proj::Bounds::to_array)
        .unwrap();
    assert!((projected[2] - 2_187_927.649).abs() < 0.001);
    assert_eq!(reproject_wgs84_bounds(bb, &polar).unwrap(), projected);
}

fn synthetic_utm_cog(id: u64) -> OpenedCog {
    let pixel_to_crs = Affine2D {
        a: 10.0,
        b: 0.0,
        c: 500_000.0,
        d: 0.0,
        e: -10.0,
        f: 4_500_000.0,
    };
    let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(256, 256)
        .bands(3)
        .pixel_to_crs(pixel_to_crs)
        .offsets_and_counts(vec![0u64], vec![256 * 256 * 3])
        .build();
    let index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
        .epsg(32618)
        .build();
    OpenedCog::from_index(id, "mem://utm.tif", index)
}

#[test]
fn cached_wgs84_bounds_computes_once_and_crs_arc_is_shared() {
    let cog = synthetic_utm_cog(42);
    let calls = AtomicUsize::new(0);
    let b1 = cog.cached_wgs84_bounds(|| {
        calls.fetch_add(1, Ordering::Relaxed);
        [-75.0, 40.0, -74.9, 40.1]
    });
    let b2 = cog.cached_wgs84_bounds(|| {
        calls.fetch_add(1, Ordering::Relaxed);
        [0.0, 0.0, 0.0, 0.0]
    });
    assert_eq!(b1, [-75.0, 40.0, -74.9, 40.1]);
    assert_eq!(b2, b1);
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    let cog2 = synthetic_utm_cog(43);
    let tiler = TilerContext::new(MemoryByteStore::new(), 1024 * 1024);
    let crs1 = tiler.get_or_build_crs_arc(&cog2).unwrap();
    let crs2 = tiler.get_or_build_crs_arc(&cog2).unwrap();
    assert!(Arc::ptr_eq(&crs1, &crs2));

    let full = cog2.index.full_res();
    let expected = crs1
        .wgs84_bounds(&full.pixel_to_crs, None, full.width, full.height)
        .to_unwrapped_bounds()
        .to_array();
    assert_eq!(tiler.cached_wgs84_bounds(&cog2).unwrap(), expected);
    // Second call returns the exact cached bounds from OpenedCog's OnceLock.
    assert_eq!(tiler.cached_wgs84_bounds(&cog2).unwrap(), expected);
}

#[test]
fn rotated_native_dimensions_follow_destination_axes() {
    let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(100, 50)
        .pixel_to_crs(Affine2D {
            a: 0.0,
            b: 0.02,
            c: 0.0,
            d: 0.01,
            e: 0.0,
            f: 0.0,
        })
        .build();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    for crs in [CrsModel::WGS84, CrsModel::WEB_MERCATOR] {
        assert_eq!(
            native_bbox_dims_in_crs(&ifd, &crs, &crs, bbox, bbox),
            (50, 100)
        );
    }
}

#[test]
fn oblique_footprint_quartiles_select_source_values() {
    use cogzilla_kernel::{BandData, BandSource, BlockStats, DecodedBand, ResampleMode};

    let band = DecodedBand {
        width: 2,
        height: 2,
        data: BandData::F64(Box::new([77.0, 63.0, 72.0, 69.0])),
        stats: BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: 63.0,
            max: 77.0,
        },
    };
    let blocks = [Some(&band)];
    let src = BandSource::new(2, 2, 2, 2, 0, 0, 1, 1, &blocks);
    // A diamond straddling all four cells, with unequal areas.
    let footprint = PixelFootprint {
        col: (1.0, 1.0),
        row: (-1.0, 1.0),
    };
    let ranks = [ResampleMode::Q1, ResampleMode::Med, ResampleMode::Q3]
        .map(|mode| footprint.sample(&src, 0.25, 0.5, mode));
    assert_eq!(ranks, [63.0, 69.0, 72.0]);
}

#[test]
fn cross_utm_map_bounds_do_not_enclose_a_geographic_envelope() {
    let src = CrsModel::from_epsg(32614).unwrap();
    let dst = CrsModel::from_epsg(32613).unwrap();
    let bounds = map_output_bbox([100000., 4200000., 300000., 4600000.], Some(&src), &dst).unwrap();
    for (actual, expected) in
        bounds
            .into_iter()
            .zip([601206.1876, 4191245.1708, 827385.6818, 4603495.5724])
    {
        assert!((actual - expected).abs() < 0.01, "{bounds:?}");
    }
}

fn north_up_ifd(
    (width, height): (u32, u32),
    (west, north): (f64, f64),
    res: f64,
) -> cogzilla_tiff::IfdMeta {
    cogzilla_tiff::fixture::IfdMetaBuilder::new(width, height)
        .pixel_to_crs(Affine2D {
            a: res,
            b: 0.0,
            c: west,
            d: 0.0,
            e: -res,
            f: north,
        })
        .offsets_and_counts(vec![0u64], vec![1])
        .build()
}

/// #3485: a strip can cross a tile between every sampled point.
#[test]
fn tile_intersects_thin_projected_strip_between_samples() {
    let ifd = north_up_ifd((50_000, 200), (600_000.0, 5_200_000.0), 1.0);
    let index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
        .epsg(32632)
        .build();
    let cog = OpenedCog::from_index(3485, "mem://strip.tif", index);
    let tiler = TilerContext::new(MemoryByteStore::new(), 1024 * 1024);
    let hits = |x, y| {
        tile_intersects_cog_with_ortho(
            &tiler,
            &cog,
            "WebMercatorQuad",
            TileCoord::new(11, x, y),
            0.0,
            256,
            &crate::ortho::OrthoOptions::default(),
        )
        .unwrap()
    };
    assert!(hits(1085, 720), "tile 11/1085/720 crosses the strip");
    for (x, y) in [(1085, 719), (1085, 721), (1081, 720), (1089, 720)] {
        assert!(!hits(x, y), "tile 11/{x}/{y} misses the strip");
    }
}

#[test]
fn tile_box_intersects_vertical_and_diagonal_strips_between_samples() {
    let utm = CrsModel::from_epsg(32632).unwrap();
    let (x, y) = utm.from_lonlat_deg_raw(10.0, 47.0);
    let (mx, my) = CrsModel::WEB_MERCATOR.from_lonlat_deg_raw(10.0, 47.0);
    // 50 km x 20 m strips that cross the box off-centre, with their midpoints outside it.
    let half = 10_000.0;
    let (cx, cy) = (mx - 0.3 * half / 8.0, my - 0.4 * half / 8.0);
    let tb = [cx - half, cy - half, cx + half, cy + half];
    for degrees in [90.0_f64, 30.0, -60.0] {
        let (s, c) = degrees.to_radians().sin_cos();
        let strip = |offset: f64| {
            let (ox, oy) = (x - offset * s, y + offset * c);
            cogzilla_tiff::fixture::IfdMetaBuilder::new(50_000, 20)
                .pixel_to_crs(Affine2D {
                    a: c,
                    b: -s,
                    c: ox - 12_000.0 * c + 10.0 * s,
                    d: s,
                    e: c,
                    f: oy - 12_000.0 * s - 10.0 * c,
                })
                .build()
        };
        let hits = |ifd| tile_box_intersects_cog(&utm, &ifd, &CrsModel::WEB_MERCATOR, tb);
        assert!(hits(strip(0.0)), "{degrees} degree strip");
        assert!(!hits(strip(12_000.0)), "{degrees} degree strip outside");
    }
}

/// Edge samples either side of the antimeridian are a world apart in the source plane. The
/// chord between them crosses a Greenwich raster that the tile never touches.
#[test]
fn antimeridian_tile_box_does_not_reach_greenwich() {
    let dst = CrsModel::from_epsg(32601).unwrap();
    let (x, y) = dst.from_lonlat_deg_raw(-180.0, 5.0);
    let tb = [x - 41_000.0, y - 40_000.0, x + 39_000.0, y + 40_000.0];
    let degrees = north_up_ifd((2000, 1000), (-10.0, 10.0), 0.01);
    assert!(!tile_box_intersects_cog(
        &CrsModel::WGS84,
        &degrees,
        &dst,
        tb
    ));
    let metres = north_up_ifd((2000, 1000), (-1e6, 1e6), 1000.0);
    assert!(!tile_box_intersects_cog(
        &CrsModel::WEB_MERCATOR,
        &metres,
        &dst,
        tb
    ));

    // A north-south strip beside the seam does cross the same box.
    let strip = north_up_ifd((10, 40_000), (179.995, 8.2), 0.0001);
    assert!(tile_box_intersects_cog(&CrsModel::WGS84, &strip, &dst, tb));

    // Same for a thin Web Mercator strip just inside the +180 seam.
    let wm_strip = north_up_ifd((10, 40_000), (20_037_000.0, 915_000.0), 10.0);
    assert!(tile_box_intersects_cog(
        &CrsModel::WEB_MERCATOR,
        &wm_strip,
        &dst,
        tb
    ));
}

/// Curved projected edge whose chord misses a thin tangential strip (EPSG:3413 on WorldCRS84Quad).
#[test]
fn curved_polar_edge_intersects_tangential_strip() {
    let polar = CrsModel::from_epsg(3413).unwrap();
    let tms = cogzilla_tms::lookup_tms("WorldCRS84Quad").unwrap();
    let tb = tms.tile_bounds(4, 16, 1, 0.0, 256).unwrap();
    let dst = tms.crs_model().unwrap();

    // Midpoint of the first 1/16th segment (0.3515625°, isotropic 1m x 1m and anisotropic
    // 200m x 1m pixels) and an off-center tangent in the second 1/16th segment (1.23°, where the
    // first bisection misses and the intersection is in the right sub-interval) along 67.5°N.
    for (lon, inward_hit, along_px, along_step) in [
        (0.3515625_f64, 15.0_f64, 80_000_u32, 1.0_f64),
        (0.3515625, 15.0, 400, 200.0),
        (1.23, 1.0, 80_000, 1.0),
    ] {
        let (ax, ay) = polar.from_lonlat_deg_raw(lon, 67.5);
        let r = ax.hypot(ay);
        // Outward radial unit vector (ux, uy) and tangent unit vector (-uy, ux).
        let (ux, uy) = (ax / r, ay / r);
        let (tx, ty) = (-uy, ux);
        // Place a 10 m-wide tangential strip inward from the arc, extending -20 km to +60 km so
        // corners and midpoint anchors lie outside the tile.
        let make_strip = |inward_m: f64| {
            let (ox, oy) = (ax - inward_m * ux, ay - inward_m * uy);
            cogzilla_tiff::fixture::IfdMetaBuilder::new(along_px, 10)
                .pixel_to_crs(Affine2D {
                    a: along_step * tx,
                    b: -ux,
                    c: ox - 20_000.0 * tx,
                    d: along_step * ty,
                    e: -uy,
                    f: oy - 20_000.0 * ty,
                })
                .build()
        };
        assert!(
            tile_box_intersects_cog(&polar, &make_strip(inward_hit), &dst, tb),
            "curved 67.5N arc at lon={lon} (step={along_step}m) crosses strip {inward_hit}m inward"
        );
        assert!(
            !tile_box_intersects_cog(&polar, &make_strip(-500.0), &dst, tb),
            "strip 500m south of 67.5N arc at lon={lon} (step={along_step}m) must not intersect"
        );
    }
}

/// World Mercator (EPSG:3395) seam crossing on a buffered WorldCRS84Quad tile near +180°.
#[test]
fn world_mercator_seam_adjacent_strip_intersects_buffered_tile() {
    let wm3395 = CrsModel::from_epsg(3395).unwrap();
    let tms = cogzilla_tms::lookup_tms("WorldCRS84Quad").unwrap();
    let tb = tms.tile_bounds(4, 31, 7, 1.0, 256).unwrap();
    let dst = tms.crs_model().unwrap();

    let (x_west, y_north) = wm3395.from_lonlat_deg_raw(179.995, 30.0);
    // 100 m wide x 3,000 km tall north-south strip near +179.995°, endpoints and midpoint outside tile.
    let strip = north_up_ifd((10, 300_000), (x_west, y_north), 10.0);
    assert!(
        tile_box_intersects_cog(&wm3395, &strip, &dst, tb),
        "buffered tile crossing +180 must hit EPSG:3395 strip at +179.995°"
    );

    // Strip near Greenwich must still miss despite the seam jump across the globe.
    let greenwich = north_up_ifd((10, 300_000), (0.0, y_north), 10.0);
    assert!(
        !tile_box_intersects_cog(&wm3395, &greenwich, &dst, tb),
        "seam chord must not falsely hit Greenwich EPSG:3395 strip"
    );
}

#[test]
fn rotated_bbox_to_wgs84_reaches_a_pole_a_turn_away_3278() {
    let rotated = CrsModel::new(cogzilla_proj::Projection::RotatedPole(
        cogzilla_proj::RotatedPole::new(45.0, 0.0, 0.0),
    ));
    for turn in [-360.0, 0.0, 360.0] {
        let bbox = [turn + 178.5, -45.485, turn + 180.5, -43.505];
        let [w, s, e, _] = bbox_to_wgs84(bbox, Some(&rotated)).unwrap();
        assert_eq!([w, s, e], [-180.0, -90.0, 180.0], "{turn}");
    }
}

#[test]
fn wide_rotated_bbox_to_wgs84_is_not_truncated_3278() {
    let rotated = CrsModel::new(cogzilla_proj::Projection::RotatedPole(
        cogzilla_proj::RotatedPole::new(45.0, 0.0, 45.0),
    ));
    let got = bbox_to_wgs84([0.0, -2.0, 360.0, 2.0], Some(&rotated)).unwrap();
    for (g, w) in got.iter().zip([-180.0, -47.0, 180.0, 47.0]) {
        assert!((g - w).abs() < 1e-6, "{got:?}");
    }
}

fn web_mercator_tile_hits(ifd: cogzilla_tiff::IfdMeta, epsg: u16, z: u8, x: u32, y: u32) -> bool {
    let index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
        .epsg(epsg)
        .build();
    let cog = OpenedCog::from_index(3189, "mem://edge.tif", index);
    let tiler = TilerContext::new(MemoryByteStore::new(), 1024 * 1024);
    tile_intersects_cog_with_ortho(
        &tiler,
        &cog,
        "WebMercatorQuad",
        TileCoord::new(z, x, y),
        0.0,
        512,
        &crate::ortho::OrthoOptions::default(),
    )
    .unwrap()
}

/// #3189: tiles up to half a source pixel outside the raster were accepted.
#[test]
fn tile_beside_geographic_raster_is_outside_3189() {
    let ifd = || north_up_ifd((3, 5), (42.48, 16.139), 0.001);
    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    let dst = tms.crs_model().unwrap();
    let both = |x: u32, y: u32| {
        let tb = tms.tile_bounds(22, x, y, 0.0, 512).unwrap();
        let exact = tile_box_intersects_cog(&CrsModel::WGS84, &ifd(), &dst, tb);
        assert_eq!(
            web_mercator_tile_hits(ifd(), 4326, 22, x, y),
            exact,
            "{x}/{y}"
        );
        exact
    };
    // The issue's tile: its east edge is 42.4799252.
    assert!(!both(2_592_078, 1_906_583));
    assert!(both(2_592_079, 1_906_583));

    // The last tile in and the first tile out on every side.
    let tile_of = |lon: f64, lat: f64| {
        let (mx, my) = dst.from_lonlat_deg_raw(lon, lat);
        let size = 2.0 * cogzilla_proj::ORIGIN_SHIFT / f64::from(1u32 << 22);
        (
            ((mx + cogzilla_proj::ORIGIN_SHIFT) / size) as u32,
            ((cogzilla_proj::ORIGIN_SHIFT - my) / size) as u32,
        )
    };
    let (x0, y0) = tile_of(42.48, 16.139);
    let (x1, y1) = tile_of(42.483, 16.134);
    let (cx, cy) = tile_of(42.4815, 16.1365);
    for (inside, outside) in [
        ((x0, cy), (x0 - 1, cy)),
        ((x1, cy), (x1 + 1, cy)),
        ((cx, y0), (cx, y0 - 1)),
        ((cx, y1), (cx, y1 + 1)),
    ] {
        assert!(both(inside.0, inside.1), "{inside:?}");
        assert!(!both(outside.0, outside.1), "{outside:?}");
    }
}

/// #3189: edge or corner contact covers no area.
#[test]
fn tile_touching_raster_is_outside_3189() {
    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    let [tx0, ty0, tx1, ty1] = tms.tile_bounds(22, 1_404_495, 2_427_936, 0.0, 512).unwrap();
    let (w, h) = (tx1 - tx0, ty1 - ty0);
    let wm = CrsModel::WEB_MERCATOR;
    let hits = |west: f64, north: f64, res: f64| {
        let ifd = || north_up_ifd((1, 1), (west, north), res);
        let exact = tile_box_intersects_cog(&wm, &ifd(), &wm, [tx0, ty0, tx1, ty1]);
        assert_eq!(
            web_mercator_tile_hits(ifd(), 3857, 22, 1_404_495, 2_427_936),
            exact,
            "west={west} north={north} res={res}"
        );
        exact
    };
    // Each side and each corner, for a pixel larger than, equal to and smaller than the tile.
    for res in [100.0, w, w / 8.0] {
        let (mid_x, mid_y) = (tx0 + 0.5 * (w - res), ty0 + 0.5 * (h + res));
        for (west, north) in [
            (tx1, mid_y),
            (tx0 - res, mid_y),
            (mid_x, ty1 + res),
            (mid_x, ty0),
            (tx1, ty0),
            (tx0 - res, ty1 + res),
        ] {
            assert!(!hits(west, north, res), "west={west} north={north}");
        }
        // A centimetre of overlap is inside.
        assert!(hits(tx1 - 0.01, mid_y, res));
        assert!(hits(tx0 - res + 0.01, mid_y, res));
        assert!(hits(mid_x, ty0 + 0.01, res));
    }
    // A raster that is exactly the tile.
    assert!(hits(tx0, ty1, w));
}

#[test]
fn strict_wgs84_overlap_excludes_contact_across_the_seam() {
    let west = [170.0, 0.0, 180.0, 1.0];
    assert!(!wgs84_bboxes_overlap_strict(
        west,
        [-180.0, 0.0, -170.0, 1.0]
    ));
    assert!(!wgs84_bboxes_overlap_strict(west, [160.0, 0.0, 170.0, 1.0]));
    assert!(!wgs84_bboxes_overlap_strict(west, [170.0, 1.0, 180.0, 2.0]));
    assert!(wgs84_bboxes_overlap_strict(
        [170.0, 0.0, 190.0, 1.0],
        [-180.0, 0.0, -175.0, 1.0]
    ));
    assert!(wgs84_bboxes_overlap_strict(
        [-180.0, -90.0, 180.0, 90.0],
        west
    ));
}

/// A z22 tile covers under a millionth of a 100 degree pixel; the contact margin must shrink
/// with it, on the `/cog` path and on the exact test `/stac` uses.
#[test]
fn tile_far_smaller_than_a_pixel_is_inside_3189() {
    let ifd = || north_up_ifd((1, 1), (0.0, 100.0), 100.0);
    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    let dst = tms.crs_model().unwrap();
    let first = 1u32 << 21;
    // The first column east of the raster's west edge, the last one west of it, and one inside.
    for (x, want) in [(first, true), (first - 1, false), (first + 1000, true)] {
        let y = first - 100_000;
        let tb = tms.tile_bounds(22, x, y, 0.0, 256).unwrap();
        assert_eq!(
            tile_box_intersects_cog(&CrsModel::WGS84, &ifd(), &dst, tb),
            want,
            "exact {x}"
        );
        assert_eq!(web_mercator_tile_hits(ifd(), 4326, 22, x, y), want, "{x}");
    }
}

/// #3189: the overlap margin shrinks with a tiny box, yet still absorbs reprojection roundoff.
#[test]
fn strict_wgs84_overlap_scales_with_tiny_boxes_3189() {
    let raster = [0.0, 0.0, 10.0, 10.0];
    let tiny = |west: f64| [west, 5.0, west + 5e-10, 5.0 + 5e-10];
    for west in [0.0, 10.0 - 5e-10, 5.0] {
        assert!(wgs84_bboxes_overlap_strict(raster, tiny(west)), "{west}");
        assert!(wgs84_bboxes_overlap_strict(tiny(west), raster), "{west}");
    }
    assert!(!wgs84_bboxes_overlap_strict(raster, tiny(-5e-10)));
    assert!(!wgs84_bboxes_overlap_strict(raster, tiny(10.0)));
    assert!(!wgs84_bboxes_overlap_strict(raster, [5.0, 5.0, 5.0, 6.0]));

    // A raster and the tile east of it, sharing an edge through two reprojections.
    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    for x in [1_404_495, 3_000_000] {
        let tb = tms.tile_bounds(22, x, 2_427_936, 0.0, 256).unwrap();
        let tile = mercator_bbox_to_wgs84(tb);
        let west = mercator_bbox_to_wgs84([tb[0] - 1000.0, tb[1], tb[0], tb[3]]);
        assert!(!wgs84_bboxes_overlap_strict(west, tile), "{x}");
        let into = mercator_bbox_to_wgs84([tb[0] - 1000.0, tb[1], tb[0] + 0.01, tb[3]]);
        assert!(wgs84_bboxes_overlap_strict(into, tile), "{x}");
    }
}

#[test]
fn warped_bounds_reach_interior_peaks_and_reject_all_non_finite_warps() {
    let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(4, 4).build();
    // Both axes peak strictly inside the image, beyond every edge.
    let peak = |c: f64, r: f64| {
        let bump = 8.0 - (c - 3.0).powi(2) - (r - 1.0).powi(2);
        (bump, -bump)
    };
    let [min_x, min_y, max_x, max_y] = warped_bounds(&ifd, false, &peak).unwrap();
    assert_eq!([min_x, max_x, min_y, max_y], [-10.0, 8.0, -8.0, 10.0]);
    assert_eq!(
        warped_bounds(&ifd, true, &|_, _| (f64::NAN, f64::NAN)),
        None
    );
}
