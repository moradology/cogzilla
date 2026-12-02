//! Acceptance tests for checked CRS transforms vs. explicit Web Mercator tile clamping (#1295).

use cogzilla_proj::mercator::lonlat_deg_to_mercator;
use cogzilla_proj::{CrsModel, ORIGIN_SHIFT};

#[test]
fn identity_transform_rejects_an_invalid_latitude() {
    let geographic = CrsModel::from_epsg(4326).unwrap();
    assert!(geographic.transform_point(&geographic, 0., 95.).is_none());
    assert_eq!(
        geographic.transform_point(&geographic, 0., 86.),
        Some((0., 86.))
    );
}

#[test]
fn web_mercator_transform_rejects_an_invalid_latitude() {
    let geographic = CrsModel::from_epsg(4326).unwrap();
    let mercator = CrsModel::from_epsg(3857).unwrap();
    assert!(geographic.transform_point(&mercator, 0., 95.).is_none());
}

#[test]
fn project_a_valid_latitude_above_the_web_mercator_tile_cap() {
    let geographic = CrsModel::from_epsg(4326).unwrap();
    let mercator = CrsModel::from_epsg(3857).unwrap();
    let (_, northing) = geographic.transform_point(&mercator, 0., 86.).unwrap();
    assert!(
        (northing - 21_396_567.252_405_386).abs() < 0.01,
        "northing was {northing}"
    );
}

#[test]
fn web_mercator_transform_rejects_pole_singularities_and_datum_shifted_invalid_latitudes() {
    let geographic = CrsModel::from_epsg(4326).unwrap();
    let nad27 = CrsModel::from_epsg(4267).unwrap();
    let mercator = CrsModel::from_epsg(3857).unwrap();

    // Poles are valid in geographic identity transforms, but singular in Web Mercator.
    assert_eq!(
        geographic.transform_point(&geographic, 0., 90.),
        Some((0., 90.))
    );
    assert_eq!(
        geographic.transform_point(&geographic, 0., -90.),
        Some((0., -90.))
    );
    assert!(geographic.transform_point(&mercator, 0., 90.).is_none());
    assert!(geographic.transform_point(&mercator, 0., -90.).is_none());
    assert!(geographic.transform_point(&mercator, 0., -95.).is_none());
    assert!(geographic.transform_point(&geographic, 0., -95.).is_none());

    // Datum-shifted geographic CRSes also validate latitude before identity and projection.
    assert!(nad27.transform_point(&nad27, 0., 95.).is_none());
    assert!(nad27.transform_point(&mercator, 0., 95.).is_none());
    assert!(nad27.transform_point(&geographic, 0., -95.).is_none());
}

#[test]
fn explicit_web_mercator_tile_clamp_retains_world_edge_above_cap() {
    let (easting, northing) = lonlat_deg_to_mercator(0.0, 86.0);
    assert_eq!(easting, 0.0);
    assert!(
        (northing - ORIGIN_SHIFT).abs() < 0.01,
        "clamped tile-edge northing was {northing}, expected ~{ORIGIN_SHIFT}"
    );
    assert!(
        (northing - 20_037_508.34).abs() < 0.01,
        "clamped tile-edge northing was {northing}"
    );

    let (_, southing) = lonlat_deg_to_mercator(0.0, -86.0);
    assert!(
        (southing + ORIGIN_SHIFT).abs() < 0.01,
        "clamped tile-edge southing was {southing}, expected ~-{ORIGIN_SHIFT}"
    );

    // Geographic global bbox touching ±90° still transforms cleanly to Web Mercator world bounds.
    let geographic = CrsModel::from_epsg(4326).unwrap();
    let mercator = CrsModel::from_epsg(3857).unwrap();
    let world = geographic
        .transform_bbox(&mercator, [-180.0, -90.0, 180.0, 90.0])
        .unwrap();
    assert!((world[0] + ORIGIN_SHIFT).abs() < 1e-3);
    assert!((world[1] + ORIGIN_SHIFT).abs() < 1e-3);
    assert!((world[2] - ORIGIN_SHIFT).abs() < 1e-3);
    assert!((world[3] - ORIGIN_SHIFT).abs() < 1e-3);
}
