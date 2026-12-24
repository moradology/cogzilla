use cogzilla_tms::{Affine2D, CrsModel, GeoBox, TmsDef};
use serde_json::json;

#[test]
fn cdb_tiles_and_limits_follow_the_row_width() {
    let cdb = TmsDef::by_id("CDB1GlobalGrid").unwrap();
    assert_eq!(cdb.tile_at(5.25, 84.5, 0), Some((180, 5)));
    for x in [180, 185] {
        assert_eq!(
            cdb.tile_bounds(0, x, 5, 0.0, 1024),
            Some([0., 84., 6., 85.])
        );
    }
    // The same longitude range intersects two 6-degree tiles and two 4-degree tiles.
    let bbox = [4.5, 79.5, 8.5, 80.5];
    let iter = cdb.tiles_covering_wgs84(bbox, 0).unwrap();
    assert_eq!(iter.size_hint(), (4, Some(4)));
    assert_eq!(
        iter.collect::<Vec<_>>(),
        [(180, 9), (186, 9), (184, 10), (188, 10)]
    );
    assert_eq!(
        cdb.matrix(0).unwrap().tile_limits_for_wgs84_bounds(bbox),
        (180, 188, 9, 10)
    );

    let definition = cdb.to_ogc_json();
    for (id, scale) in [("-10", 1), ("0", 1), ("1", 2), ("21", 1 << 21)] {
        let matrix = definition["tileMatrices"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == id)
            .unwrap();
        assert_eq!(
            matrix["variableMatrixWidths"][1],
            json!({"coalesce": 6, "minTileRow": scale, "maxTileRow": 10 * scale - 1})
        );
    }
}

#[test]
fn arctic_coverage_and_limits_include_the_eastern_extremum() {
    let tms = TmsDef::by_id("UPSArcticWGS84Quad").unwrap();
    let bbox = [-150., 80., 150., 81.];
    assert_eq!(tms.tile_at(89.9, 80.01, 12), Some((2186, 2048)));
    assert!(
        tms.tiles_covering_wgs84(bbox, 12)
            .unwrap()
            .any(|t| t == (2186, 2048))
    );
    let (left, right, top, bottom) = tms.matrix(12).unwrap().tile_limits_for_wgs84_bounds(bbox);
    assert_eq!(right, 2186);
    assert_eq!(
        tms.tiles_covering_wgs84([10., -90., 11., -88.], 12)
            .unwrap()
            .next(),
        None
    );
    assert!(left <= 2186 && (top..=bottom).contains(&2048));
}

#[test]
fn laea_limits_include_the_curved_southern_edge() {
    let tms = TmsDef::by_id("EuropeanETRS89_LAEAQuad").unwrap();
    let bbox = [-15., 44., 32., 50.];
    assert_eq!(tms.tile_at(10., 44.001, 12), Some((2112, 2893)));
    let (_, _, _, bottom) = tms.matrix(12).unwrap().tile_limits_for_wgs84_bounds(bbox);
    assert_eq!(bottom, 2893);
}

#[test]
fn narrow_seam_crossing_covers_only_the_two_edge_columns() {
    let grid = TmsDef::by_id("WorldCRS84Quad").unwrap();
    let tiles = grid
        .tiles_covering_wgs84([179.9999999995, 1., 181., 2.], 3)
        .unwrap();
    assert_eq!(tiles.collect::<Vec<_>>(), [(0, 3), (15, 3)]);
}

#[test]
fn global_eastern_endpoint_belongs_to_the_last_column() {
    let grid = TmsDef::by_id("WorldCRS84Quad").unwrap();
    assert_eq!(grid.tile_at(180., 0., 20), Some((2097151, 524288)));
    for (w, e, column) in [
        (180., 180., 2097151),
        (180., -180., 2097151),
        (-180., -180., 0),
    ] {
        let point = grid.tiles_covering_wgs84([w, 0., e, 0.], 20).unwrap();
        assert!(point.eq([(column, 524288)]));
    }
}

#[test]
fn world_mercator_rejects_points_beyond_its_grid() {
    let merc = TmsDef::by_id("WorldMercatorWGS84Quad").unwrap();
    for lat in [-89., 89.] {
        assert_eq!(merc.tile_at(1., lat, 2), None);
    }
    assert_eq!(merc.tile_at(1., 85.08, 2), Some((2, 0)));
}

#[test]
fn both_zoom_endpoints_use_multiplicative_distance() {
    let grid = TmsDef::by_id("WorldMercatorWGS84Quad").unwrap();
    let affine = Affine2D::from_gdal([0., 125., 0., 32000., 0., -125.]);
    let zoom = |size| grid.zoom_range_for_cog(&CrsModel::WORLD_MERCATOR, &affine, size, size);
    assert_eq!(zoom(256), (10, 10));
    // Two virtual overview levels: 500 m/px is closest to z8 (611 m).
    assert_eq!(zoom(1024), (8, 10));
}

#[test]
fn snapping_a_decimal_grid_keeps_aligned_edges() {
    let grid = GeoBox::from_bbox_resolution(
        [43. * 0.1, 0., 45. * 0.1, 1.],
        CrsModel::WGS84,
        0.1,
        1.,
        true,
    )
    .unwrap();
    assert_eq!((grid.affine.c, grid.width, grid.height), (4.3, 2, 1));
}

#[test]
fn window_cannot_cancel_opposite_edge_errors() {
    let identity = Affine2D::from_gdal([0., 1., 0., 0., 0., 1.]);
    let grid = |affine| GeoBox::new(CrsModel::WGS84, affine, 1 << 20, 1 << 20).unwrap();
    let drift = 2.0_f64.powi(-21);
    let child = grid(Affine2D {
        a: 1. + drift,
        b: -drift,
        ..identity
    });
    assert!(grid(identity).window_of(&child).is_err());
}
