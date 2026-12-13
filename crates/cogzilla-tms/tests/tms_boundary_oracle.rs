//! Ignored differential oracle cases surfacing #2847 (`cogzilla-tms`).

use cogzilla_tms::TmsDef;

#[test]
#[ignore = "tracks #2847: rounded geographic cell sizes mis-index prime meridian at z18-22"]
fn world_crs84_quad_prime_meridian_col_at_z18_to_z22_2847() {
    let tms = TmsDef::by_id("WorldCRS84Quad").unwrap();
    for z in [18u8, 19, 22] {
        let expected_col = 1u32 << z; // halfway across 2^(z+1) columns
        let (x, _y) = tms.tile_at(0.0, 0.0, z).unwrap();
        assert_eq!(
            x, expected_col,
            "z={z}: prime meridian lon=0.0 must map to col {expected_col}, got {x}"
        );
    }
}

#[test]
#[ignore = "tracks #2847: fixed 1e-9 epsilon drops tiles with small positive intersection"]
fn world_crs84_quad_small_crossing_includes_east_tile_2847() {
    let tms = TmsDef::by_id("WorldCRS84Quad").unwrap();
    let tiles: Vec<_> = tms
        .tiles_covering_wgs84([-1.0, -1.0, 1e-8, 1.0], 0)
        .unwrap()
        .collect();
    assert_eq!(
        tiles.len(),
        2,
        "bbox crossing prime meridian to +1e-8 must cover both z=0 columns, got {tiles:?}"
    );
}

#[test]
#[ignore = "tracks #2847: to_ogc_json emits GoogleMapsCompatible for non-Mercator TMSs"]
fn ogc_json_does_not_emit_google_maps_scale_set_for_canadian_lcc_2847() {
    let tms = TmsDef::by_id("CanadianNAD83_LCC").unwrap();
    let json = tms.to_ogc_json();
    let wkss = json.get("wellKnownScaleSet").and_then(|v| v.as_str());
    assert_ne!(
        wkss,
        Some("http://www.opengis.net/def/wkss/OGC/1.0/GoogleMapsCompatible"),
        "CanadianNAD83_LCC (EPSG:3978) must not advertise GoogleMapsCompatible"
    );
}
