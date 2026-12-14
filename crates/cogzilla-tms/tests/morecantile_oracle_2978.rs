//! Differential cases against `morecantile` 7.1.0 for #2978.

use std::collections::BTreeSet;

use cogzilla_proj::CrsModel;
use cogzilla_tms::{GeoBox, TmsDef, VariableMatrixWidth, tile_origin_span};

fn covering(tms: &TmsDef, bbox: [f64; 4], z: u8) -> BTreeSet<(u32, u32)> {
    tms.tiles_covering_wgs84(bbox, z).unwrap().collect()
}

fn band(coalesce: u32, min_tile_row: u32, max_tile_row: u32) -> VariableMatrixWidth {
    VariableMatrixWidth {
        coalesce,
        min_tile_row,
        max_tile_row,
    }
}

#[test]
fn gnosis_global_grid_coalesces_polar_rows() {
    let tms = TmsDef::by_id("GNOSISGlobalGrid").unwrap();
    assert!(tms.matrix(0).unwrap().variable_matrix_widths.is_empty());
    assert_eq!(
        tms.matrix(1).unwrap().variable_matrix_widths,
        [band(2, 0, 0), band(2, 3, 3)]
    );
    assert_eq!(
        tms.matrix(4).unwrap().variable_matrix_widths,
        [
            band(16, 0, 0),
            band(8, 1, 1),
            band(4, 2, 3),
            band(2, 4, 7),
            band(2, 24, 27),
            band(4, 28, 29),
            band(8, 30, 30),
            band(16, 31, 31),
        ]
    );
    let deepest = tms.matrix(28).unwrap();
    let widths = deepest.variable_matrix_widths;
    assert_eq!(widths.len(), 56);
    assert_eq!(widths[0], band(1 << 28, 0, 0));
    assert_eq!(widths[27], band(2, 1 << 26, (1 << 27) - 1));
    assert_eq!(widths[55].max_tile_row as u64, deepest.matrix_height - 1);

    for ((z, x, y), expected) in [
        ((2, 1, 0), [-180.0, 67.5, -90.0, 90.0]),
        ((1, 0, 3), [-180.0, -90.0, -90.0, -45.0]),
        ((2, 5, 7), [-90.0, -90.0, 0.0, -67.5]),
        ((3, 4, 1), [-135.0, 67.5, -90.0, 78.75]),
    ] {
        assert_eq!(tms.tile_bounds(z, x, y, 0.0, 256), Some(expected));
    }
    // Polar tiles at the deepest level span exactly a quarter of the globe.
    let (ox, oy, sx, sy) = tile_origin_span(deepest, 0, 0).unwrap();
    assert_eq!(
        tms.tile_bounds(28, 0, 0, 0.0, 256),
        Some([ox, oy - sy, ox + sx, oy])
    );
    assert_eq!(sx, 90.0);

    let json = tms.to_ogc_json();
    assert!(
        json["tileMatrices"][0]
            .get("variableMatrixWidths")
            .is_none()
    );
    assert_eq!(
        json["tileMatrices"][1]["variableMatrixWidths"],
        serde_json::json!([
            {"coalesce": 2, "minTileRow": 0, "maxTileRow": 0},
            {"coalesce": 2, "minTileRow": 3, "maxTileRow": 3},
        ])
    );
}

#[test]
fn european_laea_quad_covers_whole_grid_for_global_bboxes() {
    let tms = TmsDef::by_id("EuropeanETRS89_LAEAQuad").unwrap();
    let all: BTreeSet<_> = (0..4).flat_map(|x| (0..4).map(move |y| (x, y))).collect();
    // The whole grid lies inside the LAEA disc, so a world bbox covers all of it. morecantile
    // returns 12 here because it clips to a corner-sampled geographic bbox of the grid.
    for bbox in [[-180.0, -90.0, 180.0, 90.0], [-179.9, -89.9, 179.9, 89.9]] {
        assert_eq!(covering(tms, bbox, 2), all, "{bbox:?}");
        let m = tms.matrix(2).unwrap();
        assert_eq!(tms.tile_limits_for_wgs84_bounds(m, bbox), (0, 3, 0, 3));
    }
    // Regional bboxes match morecantile where its corner sampling is exact.
    assert_eq!(
        covering(tms, [-30.0, 30.0, 50.0, 70.0], 1),
        BTreeSet::from([(0, 0), (0, 1), (1, 0), (1, 1)])
    );
    assert_eq!(covering(tms, [-30.0, 30.0, 50.0, 70.0], 2), all);
    assert_eq!(
        covering(tms, [5.0, 45.0, 15.0, 55.0], 3),
        BTreeSet::from([(3, 3), (3, 4), (3, 5), (4, 3), (4, 4), (4, 5)])
    );
    // Bboxes around or just beside the antipode (-170, -52) stay away from Europe.
    for bbox in [
        [-171.0, -53.0, -169.0, -51.0],
        [-171.0, -51.99, -169.0, -51.0],
        [-171.0, -53.0, -169.0, -52.01],
        [-170.0, -60.0, -160.0, -40.0],
    ] {
        assert!(covering(tms, bbox, 2).is_empty(), "{bbox:?}");
    }
    // One reaching Europe covers only the tiles west of 15E and south of 60N.
    let west: BTreeSet<_> = all.iter().copied().filter(|&(x, _)| x <= 2).collect();
    assert_eq!(covering(tms, [-180.0, -60.0, 15.0, 60.0], 2), west);
}

#[test]
fn transverse_mercator_bboxes_beyond_its_domain_cover_nothing_there() {
    let tms = TmsDef::by_id("UTM31WGS84Quad").unwrap();
    // Around the singular point 90 degrees from the central meridian, and around its antipode.
    for bbox in [[-88.0, -2.0, -86.0, 2.0], [-178.0, -1.0, -176.0, 1.0]] {
        assert!(covering(tms, bbox, 3).is_empty(), "{bbox:?}");
    }
    let domain: BTreeSet<_> = (0..4).flat_map(|x| (2..6).map(move |y| (x, y))).collect();
    assert_eq!(covering(tms, [-180.0, -90.0, 180.0, 90.0], 3), domain);
}

#[test]
fn bbox_edges_on_tile_boundaries_do_not_pull_in_neighbours() {
    let wm = TmsDef::by_id("WebMercatorQuad").unwrap();
    assert_eq!(
        covering(wm, [135.0, 5.0, 136.0, 10.0], 3),
        BTreeSet::from([(7, 3)])
    );

    for id in [
        "WebMercatorQuad",
        "WorldMercatorWGS84Quad",
        "WorldCRS84Quad",
        "WGS1984Quad",
        "GNOSISGlobalGrid",
    ] {
        let tms = TmsDef::by_id(id).unwrap();
        for z in [6u8, 10] {
            let m = tms.matrix(z).unwrap();
            let (w, h) = (m.matrix_width as u32, m.matrix_height as u32);
            for i in 0..64u32 {
                let y = (i * 7919 + 13) % h;
                let stride = m
                    .variable_matrix_widths
                    .iter()
                    .find(|b| (b.min_tile_row..=b.max_tile_row).contains(&y))
                    .map_or(1, |b| b.coalesce);
                let x = (i * 104_729 + 31) % w;
                let x = x - x % stride;
                let bounds = GeoBox::from_tms_tile(tms, z, x, y, None)
                    .unwrap()
                    .bounds_wgs84();
                assert_eq!(
                    covering(tms, bounds, z),
                    BTreeSet::from([(x, y)]),
                    "{id} z{z} ({x}, {y}) {bounds:?}"
                );
            }
        }
    }
}

#[test]
fn unsnapped_geobox_ignores_float_noise_in_pixel_counts() {
    for (bbox, res, expected) in [
        ([0.1, 0.1, 0.4, 0.4], 0.1, (3, 3)),
        ([0.1, 0.2, 0.7, 0.9], 0.1, (6, 7)),
        ([1.1, 2.2, 3.3, 4.4], 1.1, (2, 2)),
        ([0.3, 0.6, 0.9, 1.2], 0.3, (2, 2)),
        // Endpoint rounding far from zero dwarfs the extent's own.
        ([5.0, 5.0, 5.2, 5.2], 0.1, (2, 2)),
        ([500_000.0, 500_000.0, 500_000.2, 500_000.2], 0.1, (2, 2)),
        // A real partial pixel still rounds up.
        ([0.0, 0.0, 0.35, 0.35], 0.1, (4, 4)),
        ([0.0, 0.0, 0.3001, 0.3001], 0.1, (4, 4)),
        (
            [500_000.0, 500_000.0, 500_000.200_1, 500_000.200_1],
            0.1,
            (3, 3),
        ),
    ] {
        let gb = GeoBox::from_bbox_resolution(bbox, CrsModel::WGS84, res, res, false).unwrap();
        assert_eq!((gb.width, gb.height), expected, "{bbox:?} @ {res}");
    }
}

#[test]
fn ogc_uris_follow_morecantile_and_negative_buffers_cannot_invert_bounds() {
    for (id, uri) in [
        ("LINZAntarticaMapTilegrid", None),
        ("NZTM2000Quad", None),
        (
            "WGS1984Quad",
            Some("http://www.opengis.net/def/tilematrixset/OGC/1.0/WorldCRS84Quad"),
        ),
        (
            "WebMercatorQuad",
            Some("http://www.opengis.net/def/tilematrixset/OGC/1.0/WebMercatorQuad"),
        ),
    ] {
        let tms = TmsDef::by_id(id).unwrap();
        assert_eq!(tms.uri, uri);
        assert_eq!(tms.to_ogc_json().get("uri").and_then(|v| v.as_str()), uri);
    }

    let tms = TmsDef::by_id("WorldCRS84Quad").unwrap();
    assert_eq!(tms.tile_bounds(1, 0, 0, -128.0, 256), None);
    assert_eq!(tms.tile_bounds(1, 0, 0, -200.0, 256), None);
    let [min_x, min_y, max_x, max_y] = tms.tile_bounds(1, 0, 0, -64.0, 256).unwrap();
    assert_eq!([min_x, min_y, max_x, max_y], [-157.5, 22.5, -112.5, 67.5]);
}
