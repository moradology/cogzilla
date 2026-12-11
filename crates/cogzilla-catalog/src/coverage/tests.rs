use super::*;

fn square(x0: f64, y0: f64, x1: f64, y1: f64) -> Polygon {
    vec![vec![[x0, y0], [x0, y1], [x1, y1], [x1, y0], [x0, y0]]]
}

fn grid(side: u32) -> SampleGrid {
    SampleGrid {
        cols: side,
        rows: side,
        mercator_rows: false,
    }
}

#[test]
fn grid_for_image_puts_a_sample_on_each_pixel_centre() {
    assert_eq!(
        SampleGrid::for_image(256, 256, true),
        Some(SampleGrid {
            cols: 1280,
            rows: 1280,
            mercator_rows: true
        })
    );
    assert_eq!(
        SampleGrid::for_image(1024, 512, false),
        Some(SampleGrid {
            cols: 3072,
            rows: 1536,
            mercator_rows: false
        })
    );
    assert_eq!(
        SampleGrid::for_image(4096, 10, false),
        Some(SampleGrid {
            cols: 4096,
            rows: 10,
            mercator_rows: false
        })
    );
    assert_eq!(SampleGrid::for_image(4097, 10, false), None);
    assert_eq!(SampleGrid::for_image(0, 10, false), None);
}

#[test]
fn implicit_closing_edge_fills_all_four_samples() {
    let area = [vec![vec![[0., 0.], [2., 0.], [2., 2.], [0., 2.]]]];
    let mut coverage = Coverage::new(&area, grid(2)).unwrap();
    assert_eq!(coverage.add(&area), 4);
}

#[test]
fn two_halves_fill_a_box_and_a_third_adds_nothing() {
    let mut cover = Coverage::new(&[square(0.0, 0.0, 10.0, 10.0)], grid(10)).unwrap();
    assert_eq!(cover.add(&[square(-5.0, -5.0, 5.0, 15.0)]), 50);
    assert!(!cover.is_full());
    assert_eq!(cover.add(&[square(-5.0, -5.0, 5.0, 15.0)]), 0);
    assert_eq!(cover.add(&[square(1.0, 1.0, 4.0, 4.0)]), 0);
    assert_eq!(cover.add(&[square(5.0, -5.0, 15.0, 15.0)]), 50);
    assert!(cover.is_full());
}

#[test]
fn a_row_of_samples_on_a_shared_edge_belongs_to_one_side() {
    let mut cover = Coverage::new(&[square(0.0, 0.0, 10.0, 10.0)], grid(10)).unwrap();
    assert_eq!(cover.add(&[square(0.0, 4.5, 10.0, 15.0)]), 60);
    assert_eq!(cover.add(&[square(0.0, -5.0, 10.0, 4.5)]), 40);
    assert!(cover.is_full());
    let mut cover = Coverage::new(&[square(0.0, 0.0, 10.0, 10.0)], grid(3)).unwrap();
    assert_eq!(cover.add(&[square(0.0, -5.0, 10.0, 5.0)]), 3);
    assert_eq!(cover.add(&[square(0.0, 5.0, 10.0, 15.0)]), 6);
    assert!(cover.is_full());
    let mut cover = Coverage::new(&[square(0.0, 0.0, 10.0, 10.0)], grid(3)).unwrap();
    assert_eq!(
        cover.add(&[square(-5.0, 0.0, 5.0, 10.0)]) + cover.add(&[square(5.0, 0.0, 15.0, 10.0)]),
        9
    );
    assert!(cover.is_full());
}

#[test]
fn a_ring_through_the_corners_is_not_always_the_box() {
    assert_eq!(
        Coverage::new(&[square(0.0, 0.0, 10.0, 10.0)], grid(10))
            .unwrap()
            .remaining(),
        100
    );
    let folded: Polygon = vec![vec![
        [0.0, 0.0],
        [10.0, 0.0],
        [10.0, 10.0],
        [10.0, 0.0],
        [0.0, 0.0],
    ]];
    assert!(Coverage::new(&[folded], grid(10)).is_none());
    let bow_tie: Polygon = vec![vec![
        [0.0, 0.0],
        [10.0, 10.0],
        [10.0, 0.0],
        [0.0, 10.0],
        [0.0, 0.0],
    ]];
    assert!(Coverage::new(&[bow_tie], grid(10)).unwrap().remaining() < 100);
}

#[test]
fn a_sliver_between_samples_adds_nothing() {
    let mut cover = Coverage::new(&[square(0.0, 0.0, 10.0, 10.0)], grid(10)).unwrap();
    assert_eq!(cover.add(&[square(0.6, 0.0, 1.4, 10.0)]), 0);
    assert_eq!(cover.add(&[square(0.6, 0.0, 1.6, 10.0)]), 10);
}

#[test]
fn holes_and_multipolygons() {
    let mut cover = Coverage::new(&[square(0.0, 0.0, 10.0, 10.0)], grid(10)).unwrap();
    let mut ring_with_hole = square(0.0, 0.0, 10.0, 10.0);
    ring_with_hole.push(square(2.0, 2.0, 8.0, 8.0).remove(0));
    assert_eq!(cover.add(&[ring_with_hole]), 100 - 36);
    assert_eq!(
        cover.add(&[square(2.0, 2.0, 6.0, 8.0), square(4.0, 2.0, 8.0, 8.0)]),
        36
    );
    assert!(cover.is_full());
}

#[test]
fn a_request_that_is_not_a_box_counts_only_its_own_samples() {
    let triangle: Polygon = vec![vec![[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [0.0, 0.0]]];
    let mut cover = Coverage::new(&[triangle], grid(10)).unwrap();
    let wanted = cover.remaining();
    assert!((40..=55).contains(&wanted), "{wanted}");
    let other: Polygon = vec![vec![[10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [10.0, 0.0]]];
    assert_eq!(cover.add(&[other]), 0);
    assert_eq!(cover.add(&[square(-1.0, -1.0, 11.0, 11.0)]), wanted);
    assert!(cover.is_full());
}

#[test]
fn areas_with_no_sample_are_refused() {
    assert!(Coverage::new(&[], grid(10)).is_none());
    assert!(Coverage::new(&[vec![vec![[0.0, 0.0], [10.0, 0.0], [0.0, 0.0]]]], grid(10)).is_none());
    let thin: Polygon = vec![vec![
        [0.0, 0.0],
        [10.0, 0.0],
        [10.0, 1.0],
        [1.0, 1.0],
        [1.0, 10.0],
        [0.0, 10.0],
        [0.0, 0.0],
    ]];
    assert!(Coverage::new(std::slice::from_ref(&thin), grid(4)).is_none());
    assert!(Coverage::new(&[thin], grid(8)).is_some());
    assert!(
        Coverage::new(
            &[square(0.0, 0.0, 1.0, 1.0)],
            SampleGrid {
                cols: 5000,
                rows: 10,
                mercator_rows: false
            }
        )
        .is_none()
    );
}

#[test]
fn mercator_rows_follow_the_tile_not_the_latitude() {
    let area = [square(0.0, 0.0, 10.0, 80.0)];
    let mut linear = Coverage::new(&area, grid(100)).unwrap();
    let mut mercator = Coverage::new(
        &area,
        SampleGrid {
            cols: 100,
            rows: 100,
            mercator_rows: true,
        },
    )
    .unwrap();
    let top_half = [square(0.0, 40.0, 10.0, 80.0)];
    assert_eq!(linear.add(&top_half), 5000);
    let gained = mercator.add(&top_half);
    assert!((6800..=7000).contains(&gained), "{gained}");
}

#[test]
fn wide_rows_cross_word_boundaries() {
    let mut cover = Coverage::new(
        &[square(0.0, 0.0, 200.0, 2.0)],
        SampleGrid {
            cols: 200,
            rows: 2,
            mercator_rows: false,
        },
    )
    .unwrap();
    assert_eq!(cover.add(&[square(10.0, 0.0, 190.0, 2.0)]), 360);
    assert_eq!(cover.add(&[square(63.0, 0.0, 65.0, 2.0)]), 0);
    assert_eq!(cover.add(&[square(0.0, 0.0, 200.0, 1.0)]), 20);
    assert_eq!(cover.add(&[square(0.0, 0.0, 200.0, 2.0)]), 20);
    assert!(cover.is_full());
}

fn wkb_polygon(code: u32, extra: usize, rings: &[&[[f64; 2]]]) -> Vec<u8> {
    let mut out = vec![1u8];
    out.extend(code.to_le_bytes());
    out.extend((rings.len() as u32).to_le_bytes());
    for ring in rings {
        out.extend((ring.len() as u32).to_le_bytes());
        for [x, y] in *ring {
            out.extend(x.to_le_bytes());
            out.extend(y.to_le_bytes());
            out.extend(std::iter::repeat_n(0u8, extra * 8));
        }
    }
    out
}

#[test]
fn wkb_polygons_in_every_dimension() {
    let ring: &[[f64; 2]] = &[[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]];
    let expect = vec![vec![ring.to_vec()]];
    assert_eq!(
        polygons_from_wkb(&wkb_polygon(3, 0, &[ring])),
        Some(expect.clone())
    );
    assert_eq!(
        polygons_from_wkb(&wkb_polygon(1003, 1, &[ring])),
        Some(expect.clone())
    );
    assert_eq!(
        polygons_from_wkb(&wkb_polygon(3003, 2, &[ring])),
        Some(expect.clone())
    );
    assert_eq!(
        polygons_from_wkb(&wkb_polygon(0x8000_0003, 1, &[ring])),
        Some(expect.clone())
    );
    let mut multi = vec![0u8];
    multi.extend(6u32.to_be_bytes());
    multi.extend(2u32.to_be_bytes());
    multi.extend(wkb_polygon(3, 0, &[ring]));
    multi.extend(wkb_polygon(3, 0, &[ring]));
    assert_eq!(polygons_from_wkb(&multi).map(|p| p.len()), Some(2));
    let mut point = vec![1u8];
    point.extend(1u32.to_le_bytes());
    point.extend([0u8; 16]);
    assert_eq!(polygons_from_wkb(&point), Some(vec![]));
    let whole = wkb_polygon(3, 0, &[ring]);
    assert_eq!(polygons_from_wkb(&whole[..whole.len() - 1]), None);
    assert_eq!(polygons_from_wkb(&wkb_polygon(10, 0, &[ring])), None);
    let mut lying = vec![1u8];
    lying.extend(3u32.to_le_bytes());
    lying.extend(1u32.to_le_bytes());
    lying.extend(u32::MAX.to_le_bytes());
    assert_eq!(polygons_from_wkb(&lying), None);
}

#[test]
fn partial_vs_full_coverage_remaining_and_disjoint_footprints() {
    let mut cover = Coverage::new(&[square(0.0, 0.0, 10.0, 10.0)], grid(10)).unwrap();
    assert_eq!(cover.remaining(), 100);
    assert!(!cover.is_full());

    // Completely disjoint footprints add 0 and leave remaining unchanged.
    assert_eq!(cover.add(&[square(20.0, 20.0, 30.0, 30.0)]), 0);
    assert_eq!(cover.add(&[square(-20.0, -20.0, -1.0, -1.0)]), 0);
    assert_eq!(cover.remaining(), 100);

    // Four quadrants fill the tile monotonically, with an overlapping patch adding only fresh samples.
    assert_eq!(cover.add(&[square(0.0, 0.0, 5.0, 5.0)]), 25);
    assert_eq!(cover.remaining(), 75);
    assert_eq!(cover.add(&[square(0.0, 0.0, 10.0, 5.0)]), 25);
    assert_eq!(cover.remaining(), 50);
    assert!(!cover.is_full());
    assert_eq!(cover.add(&[square(0.0, 5.0, 5.0, 10.0)]), 25);
    assert_eq!(cover.remaining(), 25);
    assert_eq!(cover.add(&[square(5.0, 5.0, 10.0, 10.0)]), 25);
    assert_eq!(cover.remaining(), 0);
    assert!(cover.is_full());
    // Adding anything after full coverage returns 0.
    assert_eq!(cover.add(&[square(-5.0, -5.0, 15.0, 15.0)]), 0);
}

#[test]
fn split_edge_inverted_winding_empty_and_non_finite_footprints() {
    // Zero-sized grids and non-finite request bounds are refused.
    assert!(
        Coverage::new(
            &[square(0.0, 0.0, 10.0, 10.0)],
            SampleGrid {
                cols: 0,
                rows: 10,
                mercator_rows: false
            }
        )
        .is_none()
    );
    assert!(
        Coverage::new(
            &[square(0.0, 0.0, 10.0, 10.0)],
            SampleGrid {
                cols: 10,
                rows: 0,
                mercator_rows: false
            }
        )
        .is_none()
    );
    assert!(Coverage::new(&[square(f64::NAN, 0.0, 10.0, 10.0)], grid(10)).is_none());
    assert!(Coverage::new(&[square(0.0, 0.0, f64::INFINITY, 10.0)], grid(10)).is_none());
    assert_eq!(SampleGrid::for_image(10, 0, false), None);

    // Inverted winding (reversed vertex order) covers the exact same samples as standard winding.
    let mut cover_rev = Coverage::new(&[square(0.0, 0.0, 10.0, 10.0)], grid(10)).unwrap();
    // Empty, degenerate, and NaN footprints are safely ignored.
    assert_eq!(cover_rev.add(&[]), 0);
    assert_eq!(cover_rev.add(&[vec![]]), 0);
    assert_eq!(cover_rev.add(&[vec![vec![]]]), 0);
    assert_eq!(cover_rev.add(&[square(f64::NAN, 0.0, 5.0, 5.0)]), 0);
    assert_eq!(cover_rev.remaining(), 100);

    let reversed_half: Polygon = vec![vec![
        [0.0, 0.0],
        [5.0, 0.0],
        [5.0, 10.0],
        [0.0, 10.0],
        [0.0, 0.0],
    ]];
    assert_eq!(cover_rev.add(&[reversed_half]), 50);
    // Adding the standard-winding equivalent must add 0 new samples (exact same sample set).
    assert_eq!(cover_rev.add(&[square(0.0, 0.0, 5.0, 10.0)]), 0);
    assert_eq!(cover_rev.remaining(), 50);

    // Split multipolygon covering both edges of a global box ([-180..-170] and [170..180]).
    let mut global = Coverage::new(
        &[square(-180.0, -10.0, 180.0, 10.0)],
        SampleGrid {
            cols: 36,
            rows: 2,
            mercator_rows: false,
        },
    )
    .unwrap();
    assert_eq!(global.remaining(), 72);
    let gained = global.add(&[
        square(-180.0, -10.0, -170.0, 10.0),
        square(170.0, -10.0, 180.0, 10.0),
    ]);
    assert_eq!(gained, 4);
    assert_eq!(global.remaining(), 68);
}

fn wkb_multipolygon(polys: &[&[&[[f64; 2]]]]) -> Vec<u8> {
    let mut out = vec![1u8];
    out.extend(6u32.to_le_bytes());
    out.extend((polys.len() as u32).to_le_bytes());
    for rings in polys {
        out.extend(wkb_polygon(3, 0, rings));
    }
    out
}

#[test]
fn antimeridian_split_footprint_covers_both_hemispheres_not_prime_meridian() {
    // Real RFC 7946 antimeridian-crossing footprint spanning 170°E..170°W, 10°S..10°N,
    // encoded as a WKB MultiPolygon split along ±180° and decoded back to polygons.
    let east_ring: &[[f64; 2]] = &[
        [170.0, -10.0],
        [170.0, 10.0],
        [180.0, 10.0],
        [180.0, -10.0],
        [170.0, -10.0],
    ];
    let west_ring: &[[f64; 2]] = &[
        [-180.0, -10.0],
        [-180.0, 10.0],
        [-170.0, 10.0],
        [-170.0, -10.0],
        [-180.0, -10.0],
    ];
    let wkb = wkb_multipolygon(&[&[east_ring], &[west_ring]]);
    let footprint = polygons_from_wkb(&wkb).expect("valid antimeridian MultiPolygon WKB");
    assert_eq!(footprint.len(), 2);

    // Tile on the eastern side of the antimeridian (172°E..178°E) is fully covered.
    let mut east_tile = Coverage::new(&[square(172.0, -5.0, 178.0, 5.0)], grid(10)).unwrap();
    assert_eq!(east_tile.add(&footprint), 100);
    assert!(east_tile.is_full());

    // Tile on the western side of the antimeridian (178°W..172°W) is fully covered.
    let mut west_tile = Coverage::new(&[square(-178.0, -5.0, -172.0, 5.0)], grid(10)).unwrap();
    assert_eq!(west_tile.add(&footprint), 100);
    assert!(west_tile.is_full());

    // Tiles straddling the 170°E and 170°W boundaries are each exactly half covered.
    let mut partial_east = Coverage::new(&[square(165.0, -10.0, 175.0, 10.0)], grid(10)).unwrap();
    assert_eq!(partial_east.add(&footprint), 50);
    assert_eq!(partial_east.remaining(), 50);
    assert!(!partial_east.is_full());

    let mut partial_west = Coverage::new(&[square(-175.0, -10.0, -165.0, 10.0)], grid(10)).unwrap();
    assert_eq!(partial_west.add(&footprint), 50);
    assert_eq!(partial_west.remaining(), 50);
    assert!(!partial_west.is_full());

    // A tile at 0° longitude (prime meridian) must NOT falsely intersect the footprint.
    let mut prime_meridian_tile =
        Coverage::new(&[square(-10.0, -10.0, 10.0, 10.0)], grid(10)).unwrap();
    assert_eq!(prime_meridian_tile.add(&footprint), 0);
    assert_eq!(prime_meridian_tile.remaining(), 100);
    assert!(!prime_meridian_tile.is_full());

    // Interior tiles well away from ±180° also must not intersect.
    let mut mid_east = Coverage::new(&[square(150.0, -10.0, 160.0, 10.0)], grid(10)).unwrap();
    assert_eq!(mid_east.add(&footprint), 0);
    let mut mid_west = Coverage::new(&[square(-160.0, -10.0, -150.0, 10.0)], grid(10)).unwrap();
    assert_eq!(mid_west.add(&footprint), 0);
}

#[test]
fn antimeridian_unwrapped_footprint_covers_170_to_190_not_prime_meridian() {
    // Continuous/unwrapped longitude footprint spanning 170°E..190°E (170°W), 10°S..10°N.
    let footprint = [square(170.0, -10.0, 190.0, 10.0)];

    // Tile straddling 180° in continuous coordinates is fully covered.
    let mut straddling = Coverage::new(&[square(175.0, -5.0, 185.0, 5.0)], grid(10)).unwrap();
    assert_eq!(straddling.add(&footprint), 100);
    assert!(straddling.is_full());

    // Tiles on either side of 180° (170..180 and 180..190) are each fully covered.
    let mut east_side = Coverage::new(&[square(170.0, -10.0, 180.0, 10.0)], grid(10)).unwrap();
    assert_eq!(east_side.add(&footprint), 100);
    assert!(east_side.is_full());

    let mut west_side = Coverage::new(&[square(180.0, -10.0, 190.0, 10.0)], grid(10)).unwrap();
    assert_eq!(west_side.add(&footprint), 100);
    assert!(west_side.is_full());

    // Prime meridian tile at 0° longitude does NOT falsely intersect.
    let mut prime_meridian = Coverage::new(&[square(-10.0, -10.0, 10.0, 10.0)], grid(10)).unwrap();
    assert_eq!(prime_meridian.add(&footprint), 0);
    assert_eq!(prime_meridian.remaining(), 100);

    // Request area spanning 170..190 is unaffected by a 0° footprint and filled by its two halves.
    let mut request = Coverage::new(&footprint, grid(10)).unwrap();
    assert_eq!(request.add(&[square(-10.0, -10.0, 10.0, 10.0)]), 0);
    assert_eq!(request.add(&[square(170.0, -10.0, 180.0, 10.0)]), 50);
    assert_eq!(request.add(&[square(180.0, -10.0, 190.0, 10.0)]), 50);
    assert!(request.is_full());
}

#[test]
fn antimeridian_split_footprint_on_global_grid_leaves_prime_meridian_open() {
    let mut global = Coverage::new(
        &[square(-180.0, -10.0, 180.0, 10.0)],
        SampleGrid {
            cols: 36,
            rows: 2,
            mercator_rows: false,
        },
    )
    .unwrap();
    assert_eq!(global.remaining(), 72);

    // Antimeridian footprint covers only the 10° bands adjacent to ±180° (2 cols * 2 rows = 4).
    let antimeridian = [
        square(-180.0, -10.0, -170.0, 10.0),
        square(170.0, -10.0, 180.0, 10.0),
    ];
    assert_eq!(global.add(&antimeridian), 4);
    assert_eq!(global.remaining(), 68);

    // Prime meridian columns (-10°..10°) must still be completely open (2 cols * 2 rows = 4).
    assert_eq!(global.add(&[square(-10.0, -10.0, 10.0, 10.0)]), 4);
    assert_eq!(global.remaining(), 64);

    // The remaining interior (-170°..170° minus -10°..10°) fills the rest of the global grid.
    assert_eq!(global.add(&[square(-170.0, -10.0, 170.0, 10.0)]), 64);
    assert!(global.is_full());
}

#[test]
fn antimeridian_split_request_area_and_mercator_rows() {
    // Request area itself is a split antimeridian MultiPolygon ([170°E..180°] and [-180°..-170°W]).
    // On a 36x2 global grid (10° columns), only the 4 samples in the ±170°..±180° bands are open.
    let antimeridian_area = [
        square(-180.0, -10.0, -170.0, 10.0),
        square(170.0, -10.0, 180.0, 10.0),
    ];
    let mut cover = Coverage::new(
        &antimeridian_area,
        SampleGrid {
            cols: 36,
            rows: 2,
            mercator_rows: false,
        },
    )
    .unwrap();
    assert_eq!(cover.remaining(), 4);

    // Non-covering controls at the prime meridian and mid-Pacific add 0 samples.
    assert_eq!(cover.add(&[square(-10.0, -10.0, 10.0, 10.0)]), 0);
    assert_eq!(cover.add(&[square(150.0, -10.0, 169.0, 10.0)]), 0);
    assert_eq!(cover.add(&[square(-169.0, -10.0, -150.0, 10.0)]), 0);
    assert_eq!(cover.remaining(), 4);

    // Covering east and west hemispheres of the dateline fills the split request completely.
    assert_eq!(cover.add(&[square(170.0, -10.0, 180.0, 10.0)]), 2);
    assert_eq!(cover.remaining(), 2);
    assert!(!cover.is_full());
    assert_eq!(cover.add(&[square(-180.0, -10.0, -170.0, 10.0)]), 2);
    assert!(cover.is_full());

    // Web Mercator row spacing across the antimeridian covers both hemispheres and leaves 0° open.
    let mut mercator_global = Coverage::new(
        &[square(-180.0, 0.0, 180.0, 70.0)],
        SampleGrid {
            cols: 36,
            rows: 10,
            mercator_rows: true,
        },
    )
    .unwrap();
    assert_eq!(mercator_global.remaining(), 360);
    let mercator_split = [
        square(-180.0, 0.0, -170.0, 70.0),
        square(170.0, 0.0, 180.0, 70.0),
    ];
    assert_eq!(mercator_global.add(&mercator_split), 20);
    assert_eq!(mercator_global.remaining(), 340);
    // Non-covering control outside the split band still finds all its samples open.
    assert_eq!(mercator_global.add(&[square(-10.0, 0.0, 10.0, 70.0)]), 20);
    assert_eq!(mercator_global.remaining(), 320);
}

#[test]
fn wkb_ewkb_srid_geometry_collection_and_error_cases() {
    let ring: &[[f64; 2]] = &[[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]];
    let expect = vec![vec![ring.to_vec()]];

    // ISO M (2003) polygon
    assert_eq!(
        polygons_from_wkb(&wkb_polygon(2003, 1, &[ring])),
        Some(expect.clone())
    );

    // EWKB Polygon with SRID (0x2000_0003)
    let mut ewkb_srid = vec![1u8];
    ewkb_srid.extend((0x2000_0003u32).to_le_bytes());
    ewkb_srid.extend(4326u32.to_le_bytes());
    ewkb_srid.extend(1u32.to_le_bytes());
    ewkb_srid.extend((ring.len() as u32).to_le_bytes());
    for [x, y] in ring {
        ewkb_srid.extend(x.to_le_bytes());
        ewkb_srid.extend(y.to_le_bytes());
    }
    assert_eq!(polygons_from_wkb(&ewkb_srid), Some(expect.clone()));

    // EWKB Polygon with Z+M+SRID (0xE000_0003)
    let mut ewkb_zms = vec![1u8];
    ewkb_zms.extend((0xE000_0003u32).to_le_bytes());
    ewkb_zms.extend(4326u32.to_le_bytes());
    ewkb_zms.extend(1u32.to_le_bytes());
    ewkb_zms.extend((ring.len() as u32).to_le_bytes());
    for [x, y] in ring {
        ewkb_zms.extend(x.to_le_bytes());
        ewkb_zms.extend(y.to_le_bytes());
        ewkb_zms.extend(100.0f64.to_le_bytes()); // Z
        ewkb_zms.extend(200.0f64.to_le_bytes()); // M
    }
    assert_eq!(polygons_from_wkb(&ewkb_zms), Some(expect.clone()));

    // LineString (type 2) yields empty polygon list.
    let mut line = vec![1u8];
    line.extend(2u32.to_le_bytes());
    line.extend(2u32.to_le_bytes());
    line.extend([0u8; 32]);
    assert_eq!(polygons_from_wkb(&line), Some(vec![]));

    // GeometryCollection (type 7) containing a LineString and a Polygon extracts only the Polygon.
    let mut gc = vec![1u8];
    gc.extend(7u32.to_le_bytes());
    gc.extend(2u32.to_le_bytes());
    gc.extend(&line);
    gc.extend(wkb_polygon(3, 0, &[ring]));
    assert_eq!(polygons_from_wkb(&gc), Some(expect));

    // Invalid byte order, empty input, unknown ISO dim prefix, and excessive nesting depth (>8).
    assert_eq!(polygons_from_wkb(&[]), None);
    assert_eq!(polygons_from_wkb(&[2u8, 3, 0, 0, 0]), None);
    assert_eq!(polygons_from_wkb(&wkb_polygon(4003, 0, &[ring])), None);

    let mut deep = wkb_polygon(3, 0, &[ring]);
    for _ in 0..10 {
        let mut wrap = vec![1u8];
        wrap.extend(7u32.to_le_bytes());
        wrap.extend(1u32.to_le_bytes());
        wrap.extend(deep);
        deep = wrap;
    }
    assert_eq!(polygons_from_wkb(&deep), None);
    assert!(wkb_envelope(&deep).is_err());
}

#[test]
fn wkb_envelope_decodes_all_types_dims_srid_empty_and_rejects_malformed() {
    let make_pt = |x: f64, y: f64| -> Vec<u8> {
        let mut b = vec![1u8];
        b.extend(1u32.to_le_bytes());
        b.extend(x.to_le_bytes());
        b.extend(y.to_le_bytes());
        b
    };
    let make_line = |pts: &[[f64; 2]]| -> Vec<u8> {
        let mut b = vec![1u8];
        b.extend(2u32.to_le_bytes());
        b.extend((pts.len() as u32).to_le_bytes());
        for [x, y] in pts {
            b.extend(x.to_le_bytes());
            b.extend(y.to_le_bytes());
        }
        b
    };

    // Point
    assert_eq!(
        wkb_envelope(&make_pt(10.5, -20.25)),
        Ok(Some([10.5, -20.25, 10.5, -20.25]))
    );

    // Point Z (ISO 1001) + Point EWKB ZM + SRID (0xE000_0001)
    let mut pt_z = vec![1u8];
    pt_z.extend(1001u32.to_le_bytes());
    pt_z.extend((-5.0f64).to_le_bytes());
    pt_z.extend(12.0f64.to_le_bytes());
    pt_z.extend(999.0f64.to_le_bytes());
    assert_eq!(wkb_envelope(&pt_z), Ok(Some([-5.0, 12.0, -5.0, 12.0])));

    let mut pt_ewkb = vec![0u8]; // big-endian
    pt_ewkb.extend((0xE000_0001u32).to_be_bytes());
    pt_ewkb.extend(4326u32.to_be_bytes());
    pt_ewkb.extend(3.0f64.to_be_bytes());
    pt_ewkb.extend(4.0f64.to_be_bytes());
    pt_ewkb.extend(100.0f64.to_be_bytes());
    pt_ewkb.extend(200.0f64.to_be_bytes());
    assert_eq!(wkb_envelope(&pt_ewkb), Ok(Some([3.0, 4.0, 3.0, 4.0])));

    // LineString
    assert_eq!(
        wkb_envelope(&make_line(&[[-2.0, 5.0], [4.0, -1.0], [1.0, 3.0]])),
        Ok(Some([-2.0, -1.0, 4.0, 5.0]))
    );

    // MultiPoint (4)
    let mut mp = vec![1u8];
    mp.extend(4u32.to_le_bytes());
    mp.extend(2u32.to_le_bytes());
    mp.extend(make_pt(-10.0, 1.0));
    mp.extend(make_pt(5.0, -3.0));
    assert_eq!(wkb_envelope(&mp), Ok(Some([-10.0, -3.0, 5.0, 1.0])));

    // MultiLineString (5)
    let mut mls = vec![1u8];
    mls.extend(5u32.to_le_bytes());
    mls.extend(2u32.to_le_bytes());
    mls.extend(make_line(&[[0.0, 0.0], [1.0, 2.0]]));
    mls.extend(make_line(&[[-3.0, 4.0], [2.0, -5.0]]));
    assert_eq!(wkb_envelope(&mls), Ok(Some([-3.0, -5.0, 2.0, 4.0])));

    // GeometryCollection (7) with Polygon + outside Point
    let ring: &[[f64; 2]] = &[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]];
    let mut gc = vec![1u8];
    gc.extend(7u32.to_le_bytes());
    gc.extend(2u32.to_le_bytes());
    gc.extend(wkb_polygon(3, 0, &[ring]));
    gc.extend(make_pt(10.0, 15.0));
    assert_eq!(wkb_envelope(&gc), Ok(Some([0.0, 0.0, 10.0, 15.0])));

    // Empty geometries yield Ok(None)
    assert_eq!(wkb_envelope(&make_pt(f64::NAN, f64::NAN)), Ok(None));
    assert_eq!(wkb_envelope(&make_line(&[])), Ok(None));
    let mut empty_gc = vec![1u8];
    empty_gc.extend(7u32.to_le_bytes());
    empty_gc.extend(0u32.to_le_bytes());
    assert_eq!(wkb_envelope(&empty_gc), Ok(None));

    // Unsupported ISO WKB geometry type (kind > 7, e.g. CircularString = 8) is classified
    // as UnsupportedType rather than Malformed so callers with a valid bbox can fall back.
    let mut circular = vec![1u8];
    circular.extend(8u32.to_le_bytes());
    circular.extend(0u32.to_le_bytes());
    assert!(matches!(
        decode_wkb_structured(&circular),
        Err(WkbDecodeError::UnsupportedType(_))
    ));
    assert!(matches!(
        decode_wkb_structured(&make_pt(f64::INFINITY, 0.0)),
        Err(WkbDecodeError::NonFinite(_))
    ));
    assert!(matches!(
        decode_wkb_structured(&[1, 1, 0, 0, 0, 0, 0]),
        Err(WkbDecodeError::Malformed(_))
    ));

    // Malformed / truncated / non-finite / wrong child type yield Err
    assert!(wkb_envelope(&[]).is_err());
    assert!(wkb_envelope(&[1, 1, 0, 0, 0, 0, 0]).is_err());
    assert!(wkb_envelope(&make_pt(f64::INFINITY, 0.0)).is_err());
    let mut bad_mp = vec![1u8];
    bad_mp.extend(4u32.to_le_bytes());
    bad_mp.extend(1u32.to_le_bytes());
    bad_mp.extend(make_line(&[[0.0, 0.0]]));
    assert!(wkb_envelope(&bad_mp).is_err());

    // Trailing garbage bytes after a complete WKB geometry must be rejected
    let mut trailing_pt = make_pt(1.0, 2.0);
    trailing_pt.push(0xDE);
    assert!(wkb_envelope(&trailing_pt).is_err());
    assert!(decode_wkb_checked(&trailing_pt).is_err());
    assert_eq!(polygons_from_wkb(&trailing_pt), None);

    let mut trailing_poly = wkb_polygon(3, 0, &[ring]);
    trailing_poly.extend_from_slice(&[0xAA, 0xBB]);
    assert!(wkb_envelope(&trailing_poly).is_err());
    assert!(decode_wkb_checked(&trailing_poly).is_err());
    assert_eq!(polygons_from_wkb(&trailing_poly), None);
}
