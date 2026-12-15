use super::*;

fn global_header() -> PmTilesHeader {
    PmTilesHeader {
        root_dir_offset: 127,
        root_dir_bytes: 0,
        json_metadata_offset: 127,
        json_metadata_bytes: 0,
        leaf_dirs_offset: 127,
        leaf_dirs_bytes: 0,
        tile_data_offset: 127,
        tile_data_bytes: 0,
        addressed_tiles_count: 0,
        tile_entries_count: 0,
        tile_contents_count: 0,
        clustered: false,
        internal_compression: Compression::None,
        tile_compression: Compression::None,
        tile_type: TileType::Png,
        min_zoom: 0,
        max_zoom: 4,
        min_lon_e7: 0,
        min_lat_e7: 0,
        max_lon_e7: 0,
        max_lat_e7: 0,
        center_zoom: 0,
        center_lon_e7: 0,
        center_lat_e7: 0,
    }
}

#[test]
fn point_within_bounds_rejects_past_web_mercator_max_lat() {
    let h = global_header();
    assert_eq!(
        h.wgs84_bounds(),
        [
            -180.0,
            -cogzilla_raster::WEB_MERCATOR_MAX_LAT,
            180.0,
            cogzilla_raster::WEB_MERCATOR_MAX_LAT,
        ]
    );
    assert!(h.point_within_bounds(0.0, cogzilla_raster::WEB_MERCATOR_MAX_LAT));
    assert!(h.point_within_bounds(0.0, -cogzilla_raster::WEB_MERCATOR_MAX_LAT));
    assert!(!h.point_within_bounds(0.0, 85.051129));
    assert!(!h.point_within_bounds(0.0, -85.051129));
}

#[test]
fn compression_and_tile_type_display_from_str() {
    for c in [
        Compression::Unknown,
        Compression::None,
        Compression::Gzip,
        Compression::Brotli,
        Compression::Zstd,
    ] {
        assert_eq!(c.to_string().parse::<Compression>().unwrap(), c);
    }
    assert!("bogus".parse::<Compression>().unwrap_err().contains("gzip"));

    for t in [
        TileType::Unknown,
        TileType::Mvt,
        TileType::Png,
        TileType::Jpeg,
        TileType::Webp,
        TileType::Avif,
    ] {
        assert_eq!(t.to_string().parse::<TileType>().unwrap(), t);
    }
    assert_eq!("jpg".parse::<TileType>().unwrap(), TileType::Jpeg);
    assert!("bogus".parse::<TileType>().unwrap_err().contains("mvt"));
}

#[test]
fn compression_from_byte_and_other_normalization() {
    assert_eq!(Compression::from_byte(0), Compression::Unknown);
    assert_eq!(Compression::from_byte(1), Compression::None);
    assert_eq!(Compression::from_byte(2), Compression::Gzip);
    assert_eq!(Compression::from_byte(3), Compression::Brotli);
    assert_eq!(Compression::from_byte(4), Compression::Zstd);
    assert_eq!(Compression::from_byte(99), Compression::Other(99));

    assert_eq!(Compression::Other(1).normalize(), Compression::None);
    assert_eq!(Compression::Other(1).as_str(), "none");
    assert_eq!(Compression::Other(2).normalize(), Compression::Gzip);
    assert_eq!(Compression::Other(99).normalize(), Compression::Other(99));
    assert_eq!(Compression::Other(99).as_str(), "other");
}

#[test]
fn tile_within_bounds_accepts_z30_with_tight_e7_bounds() {
    let mut h = global_header();
    h.min_zoom = 30;
    h.max_zoom = 30;
    // Tight E7-rounded bounds of tile 30/536870912/536870912: [0, -0.0000003, 0.0000003, 0]
    h.min_lon_e7 = 0;
    h.min_lat_e7 = -3;
    h.max_lon_e7 = 3;
    h.max_lat_e7 = 0;

    let x = 536_870_912;
    let y = 536_870_912;
    assert!(h.tile_within_bounds(30, x, y));

    // Adjacent boundary-touching tiles at z30 must be rejected.
    assert!(
        !h.tile_within_bounds(30, x - 1, y),
        "west neighbor touches aw=0"
    );
    assert!(
        !h.tile_within_bounds(30, x + 1, y),
        "east neighbor starts past ae=3e-7"
    );
    assert!(
        !h.tile_within_bounds(30, x, y - 1),
        "north neighbor touches an=0"
    );
    assert!(
        !h.tile_within_bounds(30, x, y + 1),
        "south neighbor ends past as=-3e-7"
    );

    // Clearly out-of-bounds tiles at z30 must be rejected.
    assert!(!h.tile_within_bounds(30, 0, 0));
    assert!(!h.tile_within_bounds(30, x + 100, y + 100));
}

#[test]
fn tile_within_bounds_rejects_low_zoom_boundary_touching_and_oob_tiles() {
    let mut h = global_header();
    h.min_zoom = 1;
    h.max_zoom = 4;
    // Exact WGS84 bounds of tile 1/0/0: lon [-180, 0], lat [0, ~85.0511288]
    h.min_lon_e7 = -1_800_000_000;
    h.min_lat_e7 = 0;
    h.max_lon_e7 = 0;
    h.max_lat_e7 = 850_511_288;

    assert!(h.tile_within_bounds(1, 0, 0));
    // Exact boundary-touching neighbors at z1
    assert!(
        !h.tile_within_bounds(1, 1, 0),
        "east neighbor touches lon=0"
    );
    assert!(
        !h.tile_within_bounds(1, 0, 1),
        "south neighbor touches lat=0"
    );
    // Diagonal out-of-bounds tile
    assert!(!h.tile_within_bounds(1, 1, 1));

    // Same check at z2: (2, 1, 1) is inside; (2, 2, 1) and (2, 1, 2) touch the boundary.
    assert!(h.tile_within_bounds(2, 1, 1));
    assert!(!h.tile_within_bounds(2, 2, 1));
    assert!(!h.tile_within_bounds(2, 1, 2));
    assert!(!h.tile_within_bounds(2, 3, 3));
}

#[test]
fn tile_within_bounds_detects_one_e7_of_overlap() {
    let mut h = global_header();
    h.min_lon_e7 = -10_000_000;
    h.min_lat_e7 = -10_000_000;
    h.max_lon_e7 = 1;
    h.max_lat_e7 = 1;
    assert!(h.tile_within_bounds(1, 1, 0));
    h.max_lon_e7 = 0;
    assert!(!h.tile_within_bounds(1, 1, 0));
    assert!(h.tile_within_bounds(1, 0, 0));
    h.max_lat_e7 = 0;
    assert!(!h.tile_within_bounds(1, 0, 0));
}

#[test]
fn tile_within_bounds_accepts_low_zoom_parent_of_tiny_archive() {
    let mut h = global_header();
    h.min_zoom = 1;
    h.max_zoom = 30;
    h.min_lon_e7 = 0;
    h.min_lat_e7 = -3;
    h.max_lon_e7 = 3;
    h.max_lat_e7 = 0;

    // Tile 1/1/1 covers lon [0, 180], lat [-85.05, 0], which contains the tiny archive.
    assert!(h.tile_within_bounds(1, 1, 1));
    // Adjacent z1 tiles only touch the archive along lon=0 or lat=0.
    assert!(!h.tile_within_bounds(1, 0, 1));
    assert!(!h.tile_within_bounds(1, 1, 0));
    assert!(!h.tile_within_bounds(1, 0, 0));
}

#[test]
fn xyz_wgs84_bounds_handles_high_zoom_without_shift_overflow() {
    for z in [63u8, 64, 100, 255] {
        let b = xyz_wgs84_bounds(z, 0, 0);
        assert!(
            b.iter().all(|v| v.is_finite()),
            "z={z} produced non-finite bounds: {b:?}"
        );
        assert_eq!(b[0], -180.0);
        assert!(b[0] <= b[2], "z={z} inverted lon bounds: {b:?}");
        assert!(b[1] <= b[3], "z={z} inverted lat bounds: {b:?}");
    }
    // z=64 must be a tiny sliver near (-180, +85.0511), not wrapped to z=0 ([-180, -85.05, 180, 85.05]).
    let b64 = xyz_wgs84_bounds(64, 0, 0);
    assert!(b64[2] < -179.999_999, "z=64 wrapped to z=0: {b64:?}");
    assert!(b64[1] > 85.0, "z=64 wrapped to z=0: {b64:?}");
}

#[test]
fn pacific_bounds_preserve_both_halves_and_latitude() {
    let h = PmTilesHeader {
        min_lon_e7: 1_700_000_000,
        max_lon_e7: -1_700_000_000,
        min_lat_e7: -200_000_000,
        max_lat_e7: -100_000_000,
        ..global_header()
    };
    assert_eq!(h.wgs84_bounds(), [170., -20., -170., -10.]);
    assert_eq!(h.center(), [180., -15., 0.]);
    for lon in [-175., 175.] {
        assert!(h.point_within_bounds(lon, -15.));
    }
    assert!(!h.point_within_bounds(0., -15.));
    assert!(!h.point_within_bounds(175., 15.));
    for x in [0, 15] {
        assert!(h.tile_within_bounds(4, x, 8));
    }
    assert!(!h.tile_within_bounds(4, 8, 8));
    assert!(!h.tile_within_bounds(4, 0, 7));
}

#[test]
fn center_handles_inverted_zoom_limits() {
    let mut h = global_header();
    h.min_zoom = 8;
    h.center_zoom = 6;
    assert_eq!(h.center()[2], f64::from(h.max_zoom));
}

#[test]
fn other_codes_parse_like_wire_bytes() {
    for code in 0..=u8::MAX {
        let text = format!("other({code})");
        assert_eq!(text.parse(), Ok(Compression::from_u8(code)));
        assert_eq!(text.parse(), Ok(TileType::from_u8(code)));
    }
    assert!("other(256)".parse::<TileType>().is_err());
}
