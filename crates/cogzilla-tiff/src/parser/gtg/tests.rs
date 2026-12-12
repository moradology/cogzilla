use super::parse_grid_ifds;
use crate::fixture_gtg::{GtgGridSpec, build_gtg};
use crate::types::TiffError;

fn grid(w: u32, h: u32, west: f64, north: f64, res: f64) -> GtgGridSpec {
    GtgGridSpec::from_fn(w, h, west, north, res, false, &[("geoid_undulation", "metre")], |_, lon, _| lon)
}

#[test]
fn keeps_every_grid_with_its_own_georeference_and_metadata() {
    let parent = grid(32, 16, 10.0, 50.0, 0.5)
        .item("TYPE", "VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL")
        .child(grid(16, 16, 12.0, 48.0, 0.125).child(grid(16, 16, 12.5, 47.5, 0.0625)));
    let sibling = grid(16, 16, 40.0, 10.0, 1.0);
    let bytes = build_gtg(&[parent, sibling]);
    let grids = parse_grid_ifds(&bytes).unwrap();
    let summary: Vec<_> = grids
        .iter()
        .map(|g| (g.index.ifds.len(), g.index.ifds[0].width, g.index.ifds[0].pixel_to_crs.a, g.parent))
        .collect();
    // Pre-order: parent, child, grandchild, then the chained sibling; finer grids are not
    // sorted away as overviews.
    assert_eq!(
        summary,
        [(1, 32, 0.5, None), (1, 16, 0.125, Some(0)), (1, 16, 0.0625, Some(1)), (1, 16, 1.0, None)]
    );
    assert_eq!(grids[1].index.ifds[0].pixel_to_crs.c, 12.0);
    assert_eq!(grids[3].index.ifds[0].pixel_to_crs.f, 10.0);
    assert!(grids[0].gdal_metadata.as_deref().unwrap().contains("VERTICAL_OFFSET"));
    assert_eq!(grids[2].index.band_descriptions, ["geoid_undulation"]);
    assert_eq!(grids[2].index.geo_keys.geographic_type, Some(4326));
}

#[test]
fn short_prefix_asks_for_more_bytes() {
    let bytes = build_gtg(&[grid(16, 16, 0.0, 0.0, 1.0)]);
    assert!(matches!(parse_grid_ifds(&bytes[..40]), Err(TiffError::NeedMoreBytes { .. })));
}
