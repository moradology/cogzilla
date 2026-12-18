use super::*;
use crate::{ZarrHierarchy, fixture::ZarrFixtureBuilder};
use cogzilla_proj::wkt::DeclaredProjection;

fn parse_linear_unit_metres(raw: &str) -> Option<f64> {
    LinearUnit::from_name(raw).map(LinearUnit::metres)
}

fn extract_params_from_projjson(val: &serde_json::Value) -> DeclaredProjection {
    match declared_from_projjson(val).kind {
        DeclaredKind::Projected(p) => p,
        other => panic!("expected a projected PROJJSON CRS, got {other:?}"),
    }
}
use cogzilla_proj::{
    LambertAzimuthalEqualArea, LambertConformalConic, Mercator, PolarStereographic,
};

#[test]
fn extracts_epsg_from_wkt1_and_wkt2() {
    let wkt1 = r#"PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","3857"]]"#;
    assert_eq!(extract_epsg_from_wkt(wkt1), Some(3857));

    let wkt2 = r#"PROJCRS["WGS 84 / UTM zone 10N",ID["EPSG",32610]]"#;
    assert_eq!(extract_epsg_from_wkt(wkt2), Some(32610));

    // Inner-only unit authority must NOT be misread as CRS EPSG
    let no_outer = r#"PROJCS["Custom",UNIT["metre",1,AUTHORITY["EPSG","9001"]]]"#;
    assert_eq!(extract_epsg_from_wkt(no_outer), None);
}

#[tokio::test]
async fn geozarr_proj_and_unmodellable_crs_are_handled_explicitly() {
    // 1. GeoZarr `proj:code`
    let crs1 = resolve_with_attrs(
        serde_json::json!({}),
        serde_json::json!({"proj:code": "EPSG:32610"}),
    )
    .await
    .unwrap();
    assert_eq!(crs1.epsg, Some(32610));
    assert!(matches!(
        crs1.model.projection(),
        Projection::TransverseMercator(_)
    ));

    // 2. Unmodellable CF grid_mapping must return UnsupportedCrs (never silent 4326!)
    let err = resolve_cf_grid_mapping(serde_json::json!({"grid_mapping_name": "polyconic"}))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, ZarrError::UnsupportedCrs { crs, .. } if crs == "polyconic"),
        "{err}"
    );
}

#[tokio::test]
async fn resolves_cf_geos_omerc_rotated_pole_and_krovak_with_units() {
    let s = ZarrFixtureBuilder::v3()
        .consolidated(true)
        .array_meta(
            "gm_geos_x",
            &[],
            &[],
            "int32",
            &[],
            serde_json::json!(0),
            serde_json::json!({
                "grid_mapping_name": "geostationary",
                "perspective_point_height": 35_786_023.0,
                "longitude_of_projection_origin": -75.0,
                "sweep_angle_axis": "x",
                "semi_major_axis": 6_378_137.0,
                "inverse_flattening": 298.257_222_101
            }),
        )
        .array_meta(
            "gm_geos_fixed",
            &[],
            &[],
            "int32",
            &[],
            serde_json::json!(0),
            serde_json::json!({
                "grid_mapping_name": "geostationary",
                "perspective_point_height": 35_785_831.0,
                "longitude_of_projection_origin": 0.0,
                "fixed_angle_axis": "x"
            }),
        )
        .array_meta(
            "gm_omerc",
            &[],
            &[],
            "int32",
            &[],
            serde_json::json!(0),
            serde_json::json!({
                "grid_mapping_name": "oblique_mercator",
                "latitude_of_projection_origin": 27.5,
                "longitude_of_projection_origin": 52.6,
                "azimuth_of_central_line": 10.0,
                "scale_factor_at_projection_origin": 0.9998
            }),
        )
        .array_meta(
            "gm_rot",
            &[],
            &[],
            "int32",
            &[],
            serde_json::json!(0),
            serde_json::json!({
                "grid_mapping_name": "rotated_latitude_longitude",
                "grid_north_pole_latitude": 39.25,
                "grid_north_pole_longitude": -162.0,
                "north_pole_grid_longitude": 0.0
            }),
        )
        .array_meta(
            "gm_krovak",
            &[],
            &[],
            "int32",
            &[],
            serde_json::json!(0),
            serde_json::json!({
                "grid_mapping_name": "krovak",
                "crs_wkt": "PROJCRS[\"S-JTSK / Krovak East North\",ID[\"EPSG\",5514]]"
            }),
        )
        .array_meta(
            "b_geos",
            &[8, 8],
            &[8, 8],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({"grid_mapping": "gm_geos_x"}),
        )
        .array_meta(
            "b_geos_fixed",
            &[8, 8],
            &[8, 8],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({"grid_mapping": "gm_geos_fixed"}),
        )
        .array_meta(
            "b_omerc",
            &[8, 8],
            &[8, 8],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({"grid_mapping": "gm_omerc"}),
        )
        .array_meta(
            "b_rot",
            &[8, 8],
            &[8, 8],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({"grid_mapping": "gm_rot"}),
        )
        .array_meta(
            "b_krovak",
            &[8, 8],
            &[8, 8],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({"grid_mapping": "gm_krovak"}),
        )
        .build_memory();
    let h = ZarrHierarchy::open(&s).await.unwrap();
    let g = h.group(None).unwrap();

    let geos_rad =
        resolve_crs_with_units(&g, g.array("b_geos").unwrap(), Some("rad"), Some("rad")).unwrap();
    assert!((geos_rad.model.linear_unit().metres() - 35_786_023.0).abs() < 1e-6);
    let geos_m =
        resolve_crs_with_units(&g, g.array("b_geos").unwrap(), Some("m"), Some("m")).unwrap();
    assert!((geos_m.model.linear_unit().metres() - 1.0).abs() < 1e-9);
    assert!(
        resolve_crs_with_units(&g, g.array("b_geos").unwrap(), Some("rad"), Some("m")).is_err()
    );

    let geos_fixed = resolve_crs(&g, g.array("b_geos_fixed").unwrap()).unwrap();
    assert!(
        matches!(geos_fixed.model.projection(), Projection::Geostationary(p) if p.sweep() == SweepAxis::Y)
    );

    let omerc = resolve_crs(&g, g.array("b_omerc").unwrap()).unwrap();
    assert!(matches!(
        omerc.model.projection(),
        Projection::HotineObliqueMercator(_)
    ));

    let rot = resolve_crs(&g, g.array("b_rot").unwrap()).unwrap();
    assert!(matches!(rot.model.projection(), Projection::RotatedPole(_)));

    let krovak = resolve_crs(&g, g.array("b_krovak").unwrap()).unwrap();
    assert_eq!(krovak.epsg, Some(5514));
    assert!(!krovak.model.datum_bridge().is_wgs84());
}

async fn resolve_with_attrs(
    group_attrs: serde_json::Value,
    array_attrs: serde_json::Value,
) -> Result<ZarrCrs, ZarrError> {
    let s = ZarrFixtureBuilder::v3()
        .consolidated(true)
        .group_attrs(group_attrs)
        .array_meta(
            "band",
            &[8, 8],
            &[8, 8],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            array_attrs,
        )
        .build_memory();
    let h = ZarrHierarchy::open(&s).await.unwrap();
    let g = h.group(None).unwrap();
    resolve_crs(&g, g.array("band").unwrap())
}

#[tokio::test]
async fn resolves_crs_wkt2_projjson_and_string_codes_issue_1266() {
    let wkt2_utm11 = r#"PROJCRS["WGS 84 / UTM zone 11N",BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],ID["EPSG",4326]],CONVERSION["UTM zone 11N",METHOD["Transverse Mercator",ID["EPSG",9807]]],CS[Cartesian,2],AXIS["(E)",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["(N)",north,ORDER[2],LENGTHUNIT["metre",1]],ID["EPSG",32611]]"#;
    let projjson_utm11 = serde_json::json!({
        "$schema": "https://proj.org/schemas/v0.7/projjson.schema.json",
        "type": "ProjectedCRS",
        "name": "WGS 84 / UTM zone 11N",
        "base_crs": { "name": "WGS 84", "id": { "authority": "EPSG", "code": 4326 } },
        "id": { "authority": "EPSG", "code": 32611 }
    });

    // 1. Group attribute `crs: "EPSG:32611"`
    let c = resolve_with_attrs(
        serde_json::json!({"crs": "EPSG:32611"}),
        serde_json::json!({}),
    )
    .await
    .unwrap();
    assert_eq!(c.epsg, Some(32611));
    assert!(matches!(
        c.model.projection(),
        Projection::TransverseMercator(_)
    ));

    // 1b. Array attribute `crs` as WKT2 and PROJJSON object
    let c = resolve_with_attrs(
        serde_json::json!({}),
        serde_json::json!({"crs": wkt2_utm11}),
    )
    .await
    .unwrap();
    assert_eq!(c.epsg, Some(32611));

    let c = resolve_with_attrs(
        serde_json::json!({}),
        serde_json::json!({"crs": projjson_utm11.clone()}),
    )
    .await
    .unwrap();
    assert_eq!(c.epsg, Some(32611));

    // 2. `proj:wkt2` only
    let c = resolve_with_attrs(
        serde_json::json!({"proj:wkt2": wkt2_utm11}),
        serde_json::json!({}),
    )
    .await
    .unwrap();
    assert_eq!(c.epsg, Some(32611));

    // 3. `proj:projjson` only (numeric code, string code, `ids` array, JSON-encoded string)
    let c = resolve_with_attrs(
        serde_json::json!({"proj:projjson": projjson_utm11}),
        serde_json::json!({}),
    )
    .await
    .unwrap();
    assert_eq!(c.epsg, Some(32611));

    let c = resolve_with_attrs(
        serde_json::json!({
            "proj:projjson": {
                "type": "ProjectedCRS",
                "id": { "authority": "epsg", "code": "32611" }
            }
        }),
        serde_json::json!({}),
    )
    .await
    .unwrap();
    assert_eq!(c.epsg, Some(32611));

    let c = resolve_with_attrs(
        serde_json::json!({
            "proj:projjson": {
                "type": "ProjectedCRS",
                "ids": [{ "authority": "EPSG", "code": 32611 }]
            }
        }),
        serde_json::json!({}),
    )
    .await
    .unwrap();
    assert_eq!(c.epsg, Some(32611));

    // 4. String-valued `proj:epsg` and `epsg` (both bare digits and `EPSG:n`)
    for (k, v) in [
        ("proj:epsg", "32611"),
        ("proj:epsg", "EPSG:32611"),
        ("epsg", "32611"),
        ("epsg", "epsg:32611"),
        ("epsg_code", "32611"),
    ] {
        let c = resolve_with_attrs(serde_json::json!({k: v}), serde_json::json!({}))
            .await
            .unwrap();
        assert_eq!(c.epsg, Some(32611), "failed for {k}={v}");
    }

    // 5. Control: numeric `proj:epsg: 26711` resolves with datum shift
    let c = resolve_with_attrs(
        serde_json::json!({"proj:epsg": 26711}),
        serde_json::json!({}),
    )
    .await
    .unwrap();
    assert_eq!(c.epsg, Some(26711));
    assert!(!c.model.datum_bridge().is_wgs84());

    // 6. Combined `proj:wkt2` (no authority) + `proj:projjson` (with EPSG id) resolves
    let c = resolve_with_attrs(
        serde_json::json!({
            "proj:wkt2": r#"PROJCRS["Custom",CS[Cartesian,2]]"#,
            "proj:projjson": {
                "type": "ProjectedCRS",
                "id": { "authority": "EPSG", "code": 32611 }
            }
        }),
        serde_json::json!({}),
    )
    .await
    .unwrap();
    assert_eq!(c.epsg, Some(32611));
}

#[tokio::test]
async fn refuses_uninterpretable_crs_attributes_naming_the_attribute_issue_1266() {
    let cases: &[(&str, serde_json::Value)] = &[
        // `proj:wkt2` without authority / unparseable / empty / wrong type
        (
            "proj:wkt2",
            serde_json::json!({"proj:wkt2": r#"PROJCRS["Custom",UNIT["metre",1,ID["EPSG",9001]]]"#}),
        ),
        (
            "proj:wkt2",
            serde_json::json!({"proj:wkt2": "not valid wkt"}),
        ),
        ("proj:wkt2", serde_json::json!({"proj:wkt2": ""})),
        ("proj:wkt2", serde_json::json!({"proj:wkt2": 42})),
        // `proj:projjson` without top-level EPSG id (must NOT fall back to base_crs.id = 4326!)
        (
            "proj:projjson",
            serde_json::json!({
                "proj:projjson": {
                    "type": "ProjectedCRS",
                    "name": "Custom Local",
                    "base_crs": { "name": "WGS 84", "id": { "authority": "EPSG", "code": 4326 } }
                }
            }),
        ),
        (
            "proj:projjson",
            serde_json::json!({
                "proj:projjson": {
                    "type": "GeographicCRS",
                    "id": { "authority": "OGC", "code": "CRS84" }
                }
            }),
        ),
        ("proj:projjson", serde_json::json!({"proj:projjson": 123})),
        // Invalid `proj:epsg`, `epsg`, `crs`
        ("proj:epsg", serde_json::json!({"proj:epsg": "not-a-code"})),
        ("proj:epsg", serde_json::json!({"proj:epsg": -1})),
        ("proj:epsg", serde_json::json!({"proj:epsg": true})),
        ("epsg", serde_json::json!({"epsg": "abc"})),
        (
            "crs",
            serde_json::json!({"crs": "urn:ogc:def:crs:EPSG::32611"}),
        ),
        (
            "crs",
            serde_json::json!({"crs": {"type": "ProjectedCRS", "name": "No ID"}}),
        ),
        ("crs", serde_json::json!({"crs": 32611})),
        // Controls: WKT without authority and non-EPSG `proj:code`
        (
            "crs_wkt",
            serde_json::json!({"crs_wkt": r#"PROJCS["Custom",UNIT["metre",1]]"#}),
        ),
        (
            "proj:code",
            serde_json::json!({"proj:code": "urn:ogc:def:crs:EPSG::32611"}),
        ),
    ];

    for (expected_attr, group_attrs) in cases {
        let err = resolve_with_attrs(group_attrs.clone(), serde_json::json!({}))
            .await
            .unwrap_err();
        assert!(
            matches!(err, ZarrError::UnsupportedCrs { .. }),
            "expected UnsupportedCrs for {expected_attr} ({group_attrs}), got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains(expected_attr),
            "error for {group_attrs} should name {expected_attr:?}, got: {msg}"
        );
    }
}

#[tokio::test]
async fn default_epsg_4326_applies_only_for_no_crs_with_geographic_coords() {
    let make_store = |xs: &[f64], ys: &[f64], group_attrs: serde_json::Value| {
        ZarrFixtureBuilder::v3()
            .consolidated(true)
            .group_attrs(group_attrs)
            .coord_f64("x", xs, serde_json::json!({}))
            .coord_f64("y", ys, serde_json::json!({}))
            .array_meta(
                "band",
                &[ys.len() as u64, xs.len() as u64],
                &[ys.len() as u64, xs.len() as u64],
                "float32",
                &["y", "x"],
                serde_json::json!("NaN"),
                serde_json::json!({}),
            )
            .build_memory()
    };

    // Geographic coordinates with no CRS -> defaults to EPSG:4326
    let s_geo = make_store(
        &[-120.0, -119.0, -118.0, -117.0],
        &[35.0, 34.0, 33.0, 32.0],
        serde_json::json!({}),
    );
    let h_geo = ZarrHierarchy::open(&s_geo).await.unwrap();
    let g_geo = h_geo.group(None).unwrap();
    let geo = crate::resolve_geo(&s_geo, &g_geo, g_geo.array("band").unwrap())
        .await
        .unwrap();
    assert_eq!(geo.crs.epsg, Some(4326));
    assert!(geo.crs.model.is_geographic());

    // Projected UTM coordinates with NO CRS -> refused with UnsupportedCrs
    let s_utm_nocrs = make_store(
        &[400_000.0, 400_030.0, 400_060.0, 400_090.0],
        &[3_800_000.0, 3_799_970.0, 3_799_940.0, 3_799_910.0],
        serde_json::json!({}),
    );
    let h_utm = ZarrHierarchy::open(&s_utm_nocrs).await.unwrap();
    let g_utm = h_utm.group(None).unwrap();
    let err = crate::resolve_geo(&s_utm_nocrs, &g_utm, g_utm.array("band").unwrap())
        .await
        .unwrap_err();
    assert!(matches!(err, ZarrError::UnsupportedCrs { .. }), "{err:?}");

    // Same UTM coordinates WITH `crs: "EPSG:32611"` -> resolves cleanly
    let s_utm = make_store(
        &[400_000.0, 400_030.0, 400_060.0, 400_090.0],
        &[3_800_000.0, 3_799_970.0, 3_799_940.0, 3_799_910.0],
        serde_json::json!({"crs": "EPSG:32611"}),
    );
    let h_utm_ok = ZarrHierarchy::open(&s_utm).await.unwrap();
    let g_utm_ok = h_utm_ok.group(None).unwrap();
    let geo_utm = crate::resolve_geo(&s_utm, &g_utm_ok, g_utm_ok.array("band").unwrap())
        .await
        .unwrap();
    assert_eq!(geo_utm.crs.epsg, Some(32611));
    assert!(matches!(
        geo_utm.crs.model.projection(),
        Projection::TransverseMercator(_)
    ));
}

#[tokio::test]
async fn refuses_wkt_and_projjson_epsg_parameter_contradictions_issue_1267() {
    async fn resolve_with_group_attrs(attrs: Value) -> Result<ZarrCrs, ZarrError> {
        resolve_with_attrs(attrs, serde_json::json!({})).await
    }

    // NAD27 / Clarke 1866 UTM 11N WKT1 with contradicting AUTHORITY["EPSG","32611"]
    let nad27_as_32611_wkt1 = concat!(
        r#"PROJCS["NAD27 / UTM 11N",GEOGCS["NAD27",DATUM["North_American_Datum_1927","#,
        r#"SPHEROID["Clarke 1866",6378206.4,294.978698213898]],PRIMEM["Greenwich",0],"#,
        r#"UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],"#,
        r#"PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-117],"#,
        r#"PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],"#,
        r#"PARAMETER["false_northing",0],UNIT["metre",1],AUTHORITY["EPSG","32611"]]"#,
    );
    // Same contradiction in WKT2
    let nad27_as_32611_wkt2 = concat!(
        r#"PROJCRS["NAD27 / UTM 11N",BASEGEOGCRS["NAD27","#,
        r#"DATUM["North American Datum 1927","#,
        r#"ELLIPSOID["Clarke 1866",6378206.4,294.978698213898,LENGTHUNIT["metre",1]]]],"#,
        r#"CONVERSION["UTM 11N",METHOD["Transverse Mercator"],"#,
        r#"PARAMETER["Longitude of natural origin",-117]],"#,
        r#"CS[Cartesian,2],AXIS["E",east,LENGTHUNIT["metre",1]],ID["EPSG",32611]]"#,
    );
    // Reverse: WGS84 UTM 11N WKT1 with contradicting AUTHORITY["EPSG","26711"] (NAD27)
    let wgs84_as_26711_wkt1 = concat!(
        r#"PROJCS["WGS 84 / UTM 11N",GEOGCS["WGS 84",DATUM["WGS_1984","#,
        r#"SPHEROID["WGS 84",6378137,298.257223563]]],PROJECTION["Transverse_Mercator"],"#,
        r#"PARAMETER["central_meridian",-117],PARAMETER["scale_factor",0.9996],"#,
        r#"PARAMETER["false_easting",500000],PARAMETER["false_northing",0],"#,
        r#"UNIT["metre",1],AUTHORITY["EPSG","26711"]]"#,
    );
    // Projection method mismatch (LCC with EPSG:32611)
    let lcc_as_32611 = concat!(
        r#"PROJCS["Custom LCC",GEOGCS["WGS 84",DATUM["WGS_1984","#,
        r#"SPHEROID["WGS 84",6378137,298.257223563]]],"#,
        r#"PROJECTION["Lambert_Conformal_Conic_2SP"],AUTHORITY["EPSG","32611"]]"#,
    );
    // Central meridian mismatch (UTM 10N -123 with EPSG:32611 = -117)
    let zone10_as_32611 = concat!(
        r#"PROJCS["UTM 10N",GEOGCS["WGS 84",DATUM["WGS_1984","#,
        r#"SPHEROID["WGS 84",6378137,298.257223563]]],PROJECTION["Transverse_Mercator"],"#,
        r#"PARAMETER["central_meridian",-123],AUTHORITY["EPSG","32611"]]"#,
    );
    // Contradicting PROJJSON (NAD27 datum / Clarke 1866 ellipsoid + id EPSG:32611)
    let nad27_as_32611_projjson = serde_json::json!({
        "type": "ProjectedCRS",
        "name": "NAD27 / UTM 11N",
        "base_crs": {
            "name": "NAD27",
            "datum": {
                "name": "North American Datum 1927",
                "ellipsoid": {
                    "name": "Clarke 1866",
                    "semi_major_axis": 6378206.4,
                    "inverse_flattening": 294.978698213898
                }
            }
        },
        "conversion": {
            "method": {"name": "Transverse Mercator"},
            "parameters": [
                {"name": "Longitude of natural origin", "value": -117.0, "unit": "degree"}
            ]
        },
        "id": {"authority": "EPSG", "code": 32611}
    });

    let bad_cases = [
        serde_json::json!({"crs_wkt": nad27_as_32611_wkt1}),
        serde_json::json!({"spatial_ref": nad27_as_32611_wkt1}),
        serde_json::json!({"proj:wkt2": nad27_as_32611_wkt2}),
        serde_json::json!({"crs": nad27_as_32611_wkt1}),
        serde_json::json!({"crs_wkt": wgs84_as_26711_wkt1}),
        serde_json::json!({"crs_wkt": lcc_as_32611}),
        serde_json::json!({"crs_wkt": zone10_as_32611}),
        serde_json::json!({"proj:projjson": nad27_as_32611_projjson}),
        serde_json::json!({"crs": nad27_as_32611_projjson}),
    ];
    for attrs in bad_cases {
        let err = resolve_with_group_attrs(attrs.clone()).await.unwrap_err();
        match &err {
            ZarrError::UnsupportedCrs { detail, .. } => {
                assert!(
                    detail.contains("contradict"),
                    "expected mismatch detail for {attrs}, got: {detail}"
                );
            }
            other => panic!("expected UnsupportedCrs for {attrs}, got {other:?}"),
        }
    }

    // Valid consistent WKTs still resolve cleanly
    let valid_wgs84_32611 = concat!(
        r#"PROJCS["WGS 84 / UTM 11N",GEOGCS["WGS 84",DATUM["WGS_1984","#,
        r#"SPHEROID["WGS 84",6378137,298.257223563]]],PROJECTION["Transverse_Mercator"],"#,
        r#"PARAMETER["central_meridian",-117],PARAMETER["scale_factor",0.9996],"#,
        r#"PARAMETER["false_easting",500000],PARAMETER["false_northing",0],"#,
        r#"UNIT["metre",1],AUTHORITY["EPSG","32611"]]"#,
    );
    let valid_nad27_26711 = concat!(
        r#"PROJCS["NAD27 / UTM 11N",GEOGCS["NAD27",DATUM["North_American_Datum_1927","#,
        r#"SPHEROID["Clarke 1866",6378206.4,294.978698213898]]],PROJECTION["Transverse_Mercator"],"#,
        r#"PARAMETER["central_meridian",-117],PARAMETER["scale_factor",0.9996],"#,
        r#"PARAMETER["false_easting",500000],PARAMETER["false_northing",0],"#,
        r#"UNIT["metre",1],AUTHORITY["EPSG","26711"]]"#,
    );
    let c1 = resolve_with_group_attrs(serde_json::json!({"crs_wkt": valid_wgs84_32611}))
        .await
        .unwrap();
    assert_eq!(c1.epsg, Some(32611));
    let c2 = resolve_with_group_attrs(serde_json::json!({"crs_wkt": valid_nad27_26711}))
        .await
        .unwrap();
    assert_eq!(c2.epsg, Some(26711));
}

async fn resolve_cf_grid_mapping(gm_attrs: Value) -> Result<ZarrCrs, ZarrError> {
    resolve_cf_grid_mapping_with_units(gm_attrs, None, None).await
}

#[tokio::test]
async fn cf_mercator_uses_projection_parameters_issue_1255() {
    // 1. rioxarray EPSG:3832 (PDC Mercator: lon_0=150, k=1, x_0=0, y_0=0, WGS84)
    let crs_3832 = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "mercator",
        "longitude_of_projection_origin": 150.0,
        "scale_factor_at_projection_origin": 1.0,
        "false_easting": 0.0,
        "false_northing": 0.0,
        "semi_major_axis": 6_378_137.0,
        "inverse_flattening": 298.257_223_563,
        "crs_wkt": r#"PROJCRS["WGS 84 / PDC Mercator",ID["EPSG",3832]]"#
    }))
    .await
    .unwrap();
    assert_eq!(crs_3832.epsg, Some(3832));
    assert!(matches!(
        crs_3832.model.projection(),
        Projection::Mercator(_)
    ));
    let ref_3832 = CrsModel::from_epsg(3832).unwrap();
    assert_eq!(crs_3832.model, ref_3832);
    // A point at (160.0°E, 10.0°N) must round-trip near 160°E (NOT 10°E!)
    let (x0, y0) = ref_3832.from_lonlat_deg_raw(160.0, 10.0);
    let (lon_left, _) = crs_3832.model.to_lonlat_deg_raw(x0 - 300.0, y0);
    let (lon_right, _) = crs_3832.model.to_lonlat_deg_raw(x0 + 780.0, y0);
    assert!(
        (lon_left - 159.997_3).abs() < 1e-3 && (lon_right - 160.007_0).abs() < 1e-3,
        "EPSG:3832 lon range should be ~159.997..160.007, got {lon_left}..{lon_right}"
    );

    // 2. rioxarray EPSG:3994 (Mercator 41: standard_parallel=-41, lon_0=100, WGS84)
    let crs_3994 = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "mercator",
        "standard_parallel": -41.0,
        "longitude_of_projection_origin": 100.0,
        "false_easting": 0.0,
        "false_northing": 0.0,
        "semi_major_axis": 6_378_137.0,
        "inverse_flattening": 298.257_223_563,
        "crs_wkt": r#"PROJCRS["WGS 84 / Mercator 41",ID["EPSG",3994]]"#
    }))
    .await
    .unwrap();
    assert_eq!(crs_3994.epsg, Some(3994));
    assert!(matches!(
        crs_3994.model.projection(),
        Projection::Mercator(_)
    ));
    let ref_3994 = CrsModel::from_epsg(3994).unwrap();
    assert_eq!(crs_3994.model, ref_3994);
    let (mx, my) = ref_3994.from_lonlat_deg_raw(170.0, -45.0);
    let (rlon, rlat) = crs_3994.model.to_lonlat_deg_raw(mx, my);
    assert!(
        (rlon - 170.0).abs() < 1e-9 && (rlat - (-45.0)).abs() < 1e-9,
        "EPSG:3994 point mismatch: ({rlon}, {rlat})"
    );

    // 3. CF-only 1SP (+proj=merc +lon_0=110 +k=0.997 +x_0=3900000 +y_0=900000)
    let crs_1sp = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "mercator",
        "longitude_of_projection_origin": 110.0,
        "scale_factor_at_projection_origin": 0.997,
        "false_easting": 3_900_000.0,
        "false_northing": 900_000.0,
        "semi_major_axis": 6_378_137.0,
        "inverse_flattening": 298.257_223_563
    }))
    .await
    .unwrap();
    assert_eq!(crs_1sp.epsg, None);
    let expected_1sp = cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::Mercator(
        Mercator::new_1sp(Ellipsoid::WGS84, 110.0, 0.997, 3_900_000.0, 900_000.0),
    ));
    assert_eq!(crs_1sp.model, expected_1sp);
    // At origin (110°E, 0°N), easting/northing must equal false_easting/false_northing
    let (ox, oy) = crs_1sp.model.from_lonlat_deg_raw(110.0, 0.0);
    assert!((ox - 3_900_000.0).abs() < 1e-6 && (oy - 900_000.0).abs() < 1e-6);
    // At (115°E, 5°N), verify inverse round-trip
    let (px, py) = crs_1sp.model.from_lonlat_deg_raw(115.0, 5.0);
    let (lon, lat) = crs_1sp.model.to_lonlat_deg_raw(px, py);
    assert!((lon - 115.0).abs() < 1e-9 && (lat - 5.0).abs() < 1e-9);

    // 4. CF-only 2SP (+lat_ts=-41 +lon_0=100)
    let crs_2sp = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "mercator",
        "standard_parallel": -41.0,
        "longitude_of_projection_origin": 100.0,
        "semi_major_axis": 6_378_137.0,
        "inverse_flattening": 298.257_223_563
    }))
    .await
    .unwrap();
    assert_eq!(crs_2sp.epsg, None);
    assert_eq!(crs_2sp.model, ref_3994);

    // 5. Controls: EPSG:3857 and EPSG:3395 reduce ONLY when all parameters match
    let crs_3857_sphere = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "mercator",
        "longitude_of_projection_origin": 0.0,
        "false_easting": 0.0,
        "false_northing": 0.0,
        "semi_major_axis": 6_378_137.0,
        "semi_minor_axis": 6_378_137.0
    }))
    .await
    .unwrap();
    assert_eq!(crs_3857_sphere.model, CrsModel::WEB_MERCATOR);

    let crs_3857_tagged = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "mercator",
        "longitude_of_projection_origin": 0.0,
        "scale_factor_at_projection_origin": 1.0,
        "false_easting": 0.0,
        "false_northing": 0.0,
        "semi_major_axis": 6_378_137.0,
        "inverse_flattening": 298.257_223_563,
        "crs_wkt": r#"PROJCRS["WGS 84 / Pseudo-Mercator",ID["EPSG",3857]]"#
    }))
    .await
    .unwrap();
    assert_eq!(crs_3857_tagged.model, CrsModel::WEB_MERCATOR);

    let crs_3395 = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "mercator",
        "longitude_of_projection_origin": 0.0,
        "scale_factor_at_projection_origin": 1.0,
        "false_easting": 0.0,
        "false_northing": 0.0,
        "semi_major_axis": 6_378_137.0,
        "inverse_flattening": 298.257_223_563
    }))
    .await
    .unwrap();
    assert_eq!(crs_3395.model, CrsModel::WORLD_MERCATOR);

    // Non-canonical lon_0 with equal 6378137 axes must NOT collapse to EPSG:3857
    let crs_shifted_sphere = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "mercator",
        "longitude_of_projection_origin": 150.0,
        "semi_major_axis": 6_378_137.0,
        "semi_minor_axis": 6_378_137.0
    }))
    .await
    .unwrap();
    assert!(matches!(
        crs_shifted_sphere.model.projection(),
        Projection::Mercator(_)
    ));

    // Custom earth_radius must NOT collapse to EPSG:3857
    let crs_custom_r = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "mercator",
        "earth_radius": 6_371_229.0
    }))
    .await
    .unwrap();
    assert_eq!(
        crs_custom_r.model,
        cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::Mercator(Mercator::new_1sp(
            Ellipsoid::sphere(6_371_229.0),
            0.0,
            1.0,
            0.0,
            0.0,
        )))
    );
}

#[tokio::test]
async fn cf_earth_radius_builds_spherical_ellipsoid_issue_1256() {
    // Direct unit check on parse_cf_ellipsoid
    let mut earth_only = BTreeMap::new();
    earth_only.insert("earth_radius".into(), serde_json::json!(6_371_229.0));
    let e_sphere = parse_cf_ellipsoid(&earth_only);
    assert_eq!(e_sphere.a(), 6_371_229.0);
    assert_eq!(e_sphere.f(), 0.0);
    assert_eq!(e_sphere.e2(), 0.0);

    // Control: semi_major_axis == semi_minor_axis also builds a sphere
    let mut equal_axes = BTreeMap::new();
    equal_axes.insert("semi_major_axis".into(), serde_json::json!(6_371_229.0));
    equal_axes.insert("semi_minor_axis".into(), serde_json::json!(6_371_229.0));
    assert_eq!(
        parse_cf_ellipsoid(&equal_axes),
        Ellipsoid::sphere(6_371_229.0)
    );

    // Control: semi_major_axis alone (no earth_radius, no semi_minor_axis/inverse_flattening)
    // preserves WGS84 flattening
    let mut semi_major_only = BTreeMap::new();
    semi_major_only.insert("semi_major_axis".into(), serde_json::json!(6_378_137.0));
    assert_eq!(parse_cf_ellipsoid(&semi_major_only), Ellipsoid::WGS84);

    // 1. HRRR/WRF Lambert conformal conic (standard_parallel=38.5, lon_0=262.5, earth_radius=6371229)
    let lcc = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "lambert_conformal_conic",
        "standard_parallel": 38.5,
        "latitude_of_projection_origin": 38.5,
        "longitude_of_central_meridian": 262.5,
        "earth_radius": 6_371_229.0
    }))
    .await
    .unwrap();
    let expected_lcc = cogzilla_proj::CrsModel::new(
        cogzilla_proj::Projection::LambertConformalConic(LambertConformalConic::new_1sp(
            Ellipsoid::sphere(6_371_229.0),
            38.5,
            262.5,
            1.0,
            0.0,
            0.0,
        )),
    );
    assert_eq!(lcc.model, expected_lcc);
    // Verify spherical vs buggy WGS84-flattened offset at a CONUS point (~1.7 km difference)
    let buggy_lcc = cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::LambertConformalConic(
        LambertConformalConic::new_1sp(
            Ellipsoid::new(6_371_229.0, 298.257_223_563),
            38.5,
            262.5,
            1.0,
            0.0,
            0.0,
        ),
    ));
    let (sx, sy) = lcc.model.from_lonlat_deg_raw(-105.0, 45.0);
    let (bx, by) = buggy_lcc.from_lonlat_deg_raw(-105.0, 45.0);
    let lcc_diff = (sx - bx).hypot(sy - by);
    assert!(
        lcc_diff > 1_000.0,
        "spherical LCC should differ substantially from WGS84-flattened, diff={lcc_diff} m"
    );
    let (rlon, rlat) = lcc.model.to_lonlat_deg_raw(sx, sy);
    let dlon = (rlon - (-105.0)).rem_euclid(360.0);
    let dlon_err = dlon.min(360.0 - dlon);
    assert!(
        dlon_err < 1e-8 && (rlat - 45.0).abs() < 1e-8,
        "spherical LCC round-trip mismatch: ({rlon}, {rlat})"
    );

    // 2. Polar stereographic with earth_radius=6371229
    let pstere = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "polar_stereographic",
        "standard_parallel": 60.0,
        "straight_vertical_longitude_from_pole": -105.0,
        "earth_radius": 6_371_229.0
    }))
    .await
    .unwrap();
    let expected_pstere =
        cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::PolarStereographic(
            PolarStereographic::new(Ellipsoid::sphere(6_371_229.0), 60.0, -105.0, 0.0, 0.0),
        ));
    assert_eq!(pstere.model, expected_pstere);
    let buggy_pstere = cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::PolarStereographic(
        PolarStereographic::new(
            Ellipsoid::new(6_371_229.0, 298.257_223_563),
            60.0,
            -105.0,
            0.0,
            0.0,
        ),
    ));
    let (px, py) = pstere.model.from_lonlat_deg_raw(-105.0, 45.0);
    let (bpx, bpy) = buggy_pstere.from_lonlat_deg_raw(-105.0, 45.0);
    let pstere_diff = (px - bpx).hypot(py - bpy);
    assert!(
        pstere_diff > 5_000.0,
        "spherical polar stereographic should differ by km from WGS84-flattened, diff={pstere_diff} m"
    );

    // 3. Lambert azimuthal equal area with earth_radius=6370997
    let laea = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "lambert_azimuthal_equal_area",
        "latitude_of_projection_origin": 45.0,
        "longitude_of_projection_origin": -100.0,
        "earth_radius": 6_370_997.0
    }))
    .await
    .unwrap();
    let expected_laea = cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::Laea(
        LambertAzimuthalEqualArea::new(Ellipsoid::sphere(6_370_997.0), 45.0, -100.0, 0.0, 0.0),
    ));
    assert_eq!(laea.model, expected_laea);
    let buggy_laea = cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::Laea(
        LambertAzimuthalEqualArea::new(
            Ellipsoid::new(6_370_997.0, 298.257_223_563),
            45.0,
            -100.0,
            0.0,
            0.0,
        ),
    ));
    let (lx, ly) = laea.model.from_lonlat_deg_raw(-95.0, 50.0);
    let (blx, bly) = buggy_laea.from_lonlat_deg_raw(-95.0, 50.0);
    let laea_diff = (lx - blx).hypot(ly - bly);
    assert!(
        laea_diff > 1_000.0,
        "spherical LAEA should differ substantially from WGS84-flattened, diff={laea_diff} m"
    );
}

async fn resolve_cf_grid_mapping_with_units(
    gm_attrs: Value,
    x_units: Option<&str>,
    y_units: Option<&str>,
) -> Result<ZarrCrs, ZarrError> {
    let s = ZarrFixtureBuilder::v3()
        .consolidated(true)
        .array_meta(
            "spatial_ref",
            &[],
            &[],
            "int32",
            &[],
            serde_json::json!(0),
            gm_attrs,
        )
        .array_meta(
            "band",
            &[20, 36],
            &[20, 36],
            "float32",
            &["y", "x"],
            serde_json::json!("NaN"),
            serde_json::json!({"grid_mapping": "spatial_ref"}),
        )
        .build_memory();
    let h = ZarrHierarchy::open(&s).await.unwrap();
    let g = h.group(None).unwrap();
    resolve_crs_with_units(&g, g.array("band").unwrap(), x_units, y_units)
}

#[tokio::test]
async fn cf_polar_stereographic_variant_a_and_b_both_poles_issue_1166() {
    // 1. CF-only Variant A: UPS North (matches EPSG:32661 & EPSG:5041)
    let ups_n = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "polar_stereographic",
        "latitude_of_projection_origin": 90.0,
        "straight_vertical_longitude_from_pole": 0.0,
        "scale_factor_at_projection_origin": 0.994,
        "false_easting": 2_000_000.0,
        "false_northing": 2_000_000.0,
        "semi_major_axis": 6_378_137.0,
        "inverse_flattening": 298.257_223_563
    }))
    .await
    .unwrap();
    let ref_32661 = CrsModel::from_epsg(32661).unwrap();
    let ref_5041 = CrsModel::from_epsg(5041).unwrap();
    assert_eq!(ups_n.model, ref_32661);
    assert_eq!(ups_n.model, ref_5041);
    // Verify exact reference coordinates at (20°E, 80°N)
    let (x, y) = ups_n.model.from_lonlat_deg_raw(20.0, 80.0);
    let (rx, ry) = ref_32661.from_lonlat_deg_raw(20.0, 80.0);
    assert!((x - rx).abs() < 1e-6 && (y - ry).abs() < 1e-6);
    let (lon, lat) = ups_n.model.to_lonlat_deg_raw(x, y);
    assert!((lon - 20.0).abs() < 1e-9 && (lat - 80.0).abs() < 1e-9);

    // 2. CF-only Variant A: UPS South (matches EPSG:32761)
    let ups_s = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "polar_stereographic",
        "latitude_of_projection_origin": -90.0,
        "straight_vertical_longitude_from_pole": 0.0,
        "scale_factor_at_projection_origin": 0.994,
        "false_easting": 2_000_000.0,
        "false_northing": 2_000_000.0,
        "semi_major_axis": 6_378_137.0,
        "inverse_flattening": 298.257_223_563
    }))
    .await
    .unwrap();
    let ref_32761 = CrsModel::from_epsg(32761).unwrap();
    assert_eq!(ups_s.model, ref_32761);
    let (xs, ys) = ups_s.model.from_lonlat_deg_raw(20.0, -80.0);
    let (lons, lats) = ups_s.model.to_lonlat_deg_raw(xs, ys);
    assert!((lons - 20.0).abs() < 1e-9 && (lats - (-80.0)).abs() < 1e-9);

    // 3. CF-only Variant A with non-zero central meridian (-45°), both poles
    let rot_n = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "polar_stereographic",
        "latitude_of_projection_origin": 90.0,
        "straight_vertical_longitude_from_pole": -45.0,
        "scale_factor_at_projection_origin": 0.994,
        "false_easting": 0.0,
        "false_northing": 0.0
    }))
    .await
    .unwrap();
    let expected_rot_n =
        cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::PolarStereographic(
            PolarStereographic::new_pole_scale(Ellipsoid::WGS84, false, 0.994, -45.0, 0.0, 0.0),
        ));
    assert_eq!(rot_n.model, expected_rot_n);
    let (rnx, rny) = rot_n.model.from_lonlat_deg_raw(-45.0, 75.0);
    assert!(
        rnx.abs() < 1e-6 && rny < 0.0,
        "north pole along lon0=-45 should have x=0, y<0"
    );
    let (rnlon, rnlat) = rot_n.model.to_lonlat_deg_raw(rnx, rny);
    assert!((rnlon - (-45.0)).abs() < 1e-9 && (rnlat - 75.0).abs() < 1e-9);

    let rot_s = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "polar_stereographic",
        "latitude_of_projection_origin": -90.0,
        "straight_vertical_longitude_from_pole": -45.0,
        "scale_factor_at_projection_origin": 0.994,
        "false_easting": 0.0,
        "false_northing": 0.0
    }))
    .await
    .unwrap();
    let expected_rot_s =
        cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::PolarStereographic(
            PolarStereographic::new_pole_scale(Ellipsoid::WGS84, true, 0.994, -45.0, 0.0, 0.0),
        ));
    assert_eq!(rot_s.model, expected_rot_s);
    let (rsx, rsy) = rot_s.model.from_lonlat_deg_raw(-45.0, -75.0);
    assert!(
        rsx.abs() < 1e-6 && rsy > 0.0,
        "south pole along lon0=-45 should have x=0, y>0"
    );
    let (rslon, rslat) = rot_s.model.to_lonlat_deg_raw(rsx, rsy);
    assert!((rslon - (-45.0)).abs() < 1e-9 && (rslat - (-75.0)).abs() < 1e-9);

    // 4. CF-only Variant B (`standard_parallel`), north (EPSG:3413) & south (EPSG:3031)
    let nsidc_n = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "polar_stereographic",
        "standard_parallel": 70.0,
        "straight_vertical_longitude_from_pole": -45.0,
        "false_easting": 0.0,
        "false_northing": 0.0
    }))
    .await
    .unwrap();
    assert_eq!(nsidc_n.model, CrsModel::from_epsg(3413).unwrap());

    let antarctic_s = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "polar_stereographic",
        "standard_parallel": -71.0,
        "straight_vertical_longitude_from_pole": 0.0,
        "false_easting": 0.0,
        "false_northing": 0.0
    }))
    .await
    .unwrap();
    assert_eq!(antarctic_s.model, CrsModel::from_epsg(3031).unwrap());

    // 5. rioxarray-style EPSG:32661 (both CF Variant A attrs and crs_wkt)
    let rio_32661 = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "polar_stereographic",
        "latitude_of_projection_origin": 90.0,
        "straight_vertical_longitude_from_pole": 0.0,
        "scale_factor_at_projection_origin": 0.994,
        "false_easting": 2_000_000.0,
        "false_northing": 2_000_000.0,
        "semi_major_axis": 6_378_137.0,
        "inverse_flattening": 298.257_223_563,
        "crs_wkt": r#"PROJCRS["WGS 84 / UPS North (E,N)",ID["EPSG",32661]]"#
    }))
    .await
    .unwrap();
    assert_eq!(rio_32661.epsg, Some(32661));
    assert_eq!(rio_32661.model, ref_32661);
}

#[tokio::test]
async fn cf_grid_mapping_honors_epsg_datum_shifts_2m_gate_and_linear_units_issue_1165() {
    // 1. rioxarray EPSG:27700 (OSGB36 / BNG): must use DatumShifted with OSGB36 Helmert
    let bng = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "transverse_mercator",
        "latitude_of_projection_origin": 49.0,
        "longitude_of_central_meridian": -2.0,
        "scale_factor_at_central_meridian": 0.999_601_271_7,
        "false_easting": 400_000.0,
        "false_northing": -100_000.0,
        "semi_major_axis": 6_377_563.396,
        "inverse_flattening": 299.324_964_6,
        "crs_wkt": r#"PROJCRS["OSGB36 / British National Grid",ID["EPSG",27700]]"#
    }))
    .await
    .unwrap();
    assert_eq!(bng.epsg, Some(27700));
    assert_eq!(bng.model, CrsModel::from_epsg(27700).unwrap());
    assert!(!bng.model.datum_bridge().is_wgs84());

    // 2. rioxarray EPSG:4267 (NAD27 geographic): must use DatumShifted with NAD27 Helmert
    let nad27 = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "latitude_longitude",
        "semi_major_axis": 6_378_206.4,
        "inverse_flattening": 294.978_698_213_898,
        "crs_wkt": r#"GEOGCRS["NAD27",ID["EPSG",4267]]"#
    }))
    .await
    .unwrap();
    assert_eq!(nad27.epsg, Some(4267));
    assert_eq!(nad27.model, CrsModel::from_epsg(4267).unwrap());
    assert!(!nad27.model.datum_bridge().is_wgs84());

    // 3. rioxarray EPSG:2227 (CA State Plane Zone 3, US survey feet, no x/y units)
    let ca_ftus = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "lambert_conformal_conic",
        "standard_parallel": [37.066_666_666_666_67, 38.433_333_333_333_33],
        "latitude_of_projection_origin": 36.5,
        "longitude_of_central_meridian": -120.5,
        "false_easting": 6_561_666.666_666_667,
        "false_northing": 1_640_416.666_666_667,
        "semi_major_axis": 6_378_137.0,
        "inverse_flattening": 298.257_222_101,
        "crs_wkt": r#"PROJCRS["NAD83 / California zone 3 (ftUS)",ID["EPSG",2227]]"#
    }))
    .await
    .unwrap();
    assert_eq!(ca_ftus.epsg, Some(2227));
    assert_eq!(ca_ftus.model, CrsModel::from_epsg(2227).unwrap());
    assert!((ca_ftus.model.linear_unit().metres() - 1200.0 / 3937.0).abs() < 1e-12);

    // 4. Unsupported datum EPSG code (ED50 EPSG:23030) alongside CF grid_mapping_name
    //    must be refused (not fall back to unshifted CF!).
    let ed50_err = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "transverse_mercator",
        "latitude_of_projection_origin": 0.0,
        "longitude_of_central_meridian": -3.0,
        "scale_factor_at_central_meridian": 0.9996,
        "false_easting": 500_000.0,
        "false_northing": 0.0,
        "semi_major_axis": 6_378_388.0,
        "inverse_flattening": 297.0,
        "crs_wkt": r#"PROJCRS["ED50 / UTM zone 30N",ID["EPSG",23030]]"#
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(ed50_err, ZarrError::UnsupportedCrs { .. }),
        "{ed50_err:?}"
    );

    // 5. CF parameters contradicting accompanying EPSG code are refused (#1267/#1317)
    let contradict_err = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "transverse_mercator",
        "latitude_of_projection_origin": 0.0,
        "longitude_of_central_meridian": -123.0,
        "scale_factor_at_central_meridian": 0.9996,
        "false_easting": 500_000.0,
        "false_northing": 0.0,
        "crs_wkt": r#"PROJCRS["WGS 84 / UTM zone 11N",ID["EPSG",32611]]"#
    }))
    .await
    .unwrap_err();
    match &contradict_err {
        ZarrError::UnsupportedCrs { detail, .. } => {
            assert!(detail.contains("contradict"), "unexpected detail: {detail}");
        }
        other => panic!("expected UnsupportedCrs, got {other:?}"),
    }

    // 6. CF-only non-WGS84 ellipsoid (Airy 1830, no EPSG, no towgs84) must be refused
    let airy_err = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "transverse_mercator",
        "latitude_of_projection_origin": 49.0,
        "longitude_of_central_meridian": -2.0,
        "scale_factor_at_central_meridian": 0.999_601_271_7,
        "false_easting": 400_000.0,
        "false_northing": -100_000.0,
        "semi_major_axis": 6_377_563.396,
        "inverse_flattening": 299.324_964_6
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(airy_err, ZarrError::UnsupportedCrs { .. }),
        "{airy_err:?}"
    );

    // 7. CF-only non-WGS84 horizontal_datum_name must be refused
    let datum_err = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "latitude_longitude",
        "horizontal_datum_name": "European Datum 1950"
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(datum_err, ZarrError::UnsupportedCrs { .. }),
        "{datum_err:?}"
    );

    // 7b. pyproj.CRS.to_cf() sentinel `horizontal_datum_name: "unknown"` with WGS84/sphere
    //     ellipsoid must be accepted, while `"unknown"` with a non-WGS84 ellipsoid (Airy 1830)
    //     must still be refused.
    let unknown_wgs84 = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "latitude_longitude",
        "horizontal_datum_name": "unknown",
        "semi_major_axis": 6_378_137.0,
        "inverse_flattening": 298.257_223_563
    }))
    .await
    .expect("pyproj unknown datum on WGS84 ellipsoid must resolve");
    assert_eq!(unknown_wgs84.model, CrsModel::from_epsg(4326).unwrap());

    let unknown_airy = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "latitude_longitude",
        "horizontal_datum_name": "unknown",
        "semi_major_axis": 6_377_563.396,
        "inverse_flattening": 299.324_964_6
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(unknown_airy, ZarrError::UnsupportedCrs { .. }),
        "{unknown_airy:?}"
    );

    // 8. CF-only Airy 1830 WITH explicit 7-param towgs84 resolves to DatumShifted
    let airy_shifted = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "transverse_mercator",
        "latitude_of_projection_origin": 49.0,
        "longitude_of_central_meridian": -2.0,
        "scale_factor_at_central_meridian": 0.999_601_271_7,
        "false_easting": 400_000.0,
        "false_northing": -100_000.0,
        "semi_major_axis": 6_377_563.396,
        "inverse_flattening": 299.324_964_6,
        "towgs84": [446.448, -125.157, 542.060, 0.1502, 0.2470, 0.8421, -20.4894]
    }))
    .await
    .unwrap();
    assert!(!airy_shifted.model.datum_bridge().is_wgs84());
    let (ax, ay) = airy_shifted.model.from_lonlat_deg_raw(-0.1276, 51.5072);
    let (bx, by) = bng.model.from_lonlat_deg_raw(-0.1276, 51.5072);
    assert!((ax - bx).hypot(ay - by) < 1e-3);

    // 9. Hand-written CF transverse_mercator with x/y `units: "km"`
    let tm_km = resolve_cf_grid_mapping_with_units(
        serde_json::json!({
            "grid_mapping_name": "transverse_mercator",
            "latitude_of_projection_origin": 0.0,
            "longitude_of_central_meridian": -3.0,
            "scale_factor_at_central_meridian": 0.9996,
            "false_easting": 500.0,
            "false_northing": 0.0
        }),
        Some("km"),
        Some("km"),
    )
    .await
    .unwrap();
    assert!((tm_km.model.linear_unit().metres() - 1000.0).abs() < 1e-9);
    let utm30 = CrsModel::from_epsg(32630).unwrap();
    let (xm, ym) = utm30.from_lonlat_deg_raw(-1.5, 52.0);
    let (xkm, ykm) = tm_km.model.from_lonlat_deg_raw(-1.5, 52.0);
    assert!((xkm * 1000.0 - xm).abs() < 1e-4 && (ykm * 1000.0 - ym).abs() < 1e-4);

    // 10. Mismatched or unknown projected coordinate units are refused
    let mismatch_err = resolve_cf_grid_mapping_with_units(
        serde_json::json!({
            "grid_mapping_name": "transverse_mercator",
            "longitude_of_central_meridian": -3.0
        }),
        Some("km"),
        Some("m"),
    )
    .await
    .unwrap_err();
    assert!(matches!(mismatch_err, ZarrError::UnsupportedCrs { .. }));

    let bad_unit_err = resolve_cf_grid_mapping_with_units(
        serde_json::json!({
            "grid_mapping_name": "transverse_mercator",
            "longitude_of_central_meridian": -3.0
        }),
        Some("furlongs"),
        Some("furlongs"),
    )
    .await
    .unwrap_err();
    assert!(matches!(bad_unit_err, ZarrError::UnsupportedCrs { .. }));

    // 11. EPSG:32630 store with explicit `units: "km"` on x/y rescales false_easting to km
    let epsg_km = resolve_cf_grid_mapping_with_units(
        serde_json::json!({
            "grid_mapping_name": "transverse_mercator",
            "latitude_of_projection_origin": 0.0,
            "longitude_of_central_meridian": -3.0,
            "scale_factor_at_central_meridian": 0.9996,
            "false_easting": 500.0,
            "false_northing": 0.0,
            "crs_wkt": r#"PROJCRS["WGS 84 / UTM zone 30N",ID["EPSG",32630]]"#
        }),
        Some("km"),
        Some("km"),
    )
    .await
    .unwrap();
    assert_eq!(epsg_km.epsg, Some(32630));
    assert!((epsg_km.model.linear_unit().metres() - 1000.0).abs() < 1e-9);
    let (ekx, eky) = epsg_km.model.from_lonlat_deg_raw(-1.5, 52.0);
    assert!((ekx * 1000.0 - xm).abs() < 1e-4 && (eky * 1000.0 - ym).abs() < 1e-4);
}

#[test]
fn info_label_formats_epsg_uri_or_falls_back_to_description() {
    let with_epsg = ZarrCrs {
        model: CrsModel::WEB_MERCATOR,
        epsg: Some(3857),
        description: "EPSG:3857".into(),
    };
    assert_eq!(
        with_epsg.info_label(),
        "http://www.opengis.net/def/crs/EPSG/0/3857"
    );

    let custom = ZarrCrs {
        model: CrsModel::WGS84,
        epsg: None,
        description: "CF:albers_conical_equal_area".into(),
    };
    assert_eq!(custom.info_label(), "CF:albers_conical_equal_area");
}

#[test]
fn pure_unit_epsg_datum_and_projjson_helpers_handle_edge_cases() {
    // parse_linear_unit_metres
    assert_eq!(parse_linear_unit_metres("m"), Some(1.0));
    assert_eq!(parse_linear_unit_metres("Metres"), Some(1.0));
    assert_eq!(parse_linear_unit_metres("km"), Some(1000.0));
    assert_eq!(parse_linear_unit_metres("cm"), Some(0.01));
    assert_eq!(parse_linear_unit_metres("mm"), Some(0.001));
    assert_eq!(parse_linear_unit_metres("dm"), Some(0.1));
    assert_eq!(parse_linear_unit_metres("international_foot"), Some(0.3048));
    assert_eq!(
        parse_linear_unit_metres("us-survey-foot"),
        Some(1200.0 / 3937.0)
    );
    assert_eq!(parse_linear_unit_metres("mi"), Some(1609.344));
    assert_eq!(parse_linear_unit_metres("yd"), Some(0.9144));
    assert_eq!(parse_linear_unit_metres("degrees"), None);
    assert_eq!(parse_linear_unit_metres(""), None);

    // parse_epsg_str
    assert_eq!(parse_epsg_str("EPSG:4326"), Some(4326));
    assert_eq!(parse_epsg_str("  epsg: 32610 "), Some(32610));
    assert_eq!(parse_epsg_str("EPSG:0"), None);
    assert_eq!(parse_epsg_str("EPSG:99999"), Some(99999));
    assert_eq!(parse_epsg_str("EPSG:4294967296"), None);
    assert_eq!(parse_epsg_str("OGC:CRS84"), None);
    assert_eq!(parse_epsg_str("4326"), None);
    assert_eq!(parse_epsg_str("épsg:4326"), None);

    // PROJJSON parameter extraction shares DeclaredCrsParams::apply_named_parameter,
    // including geostationary satellite height validation.
    let geos_pj = serde_json::json!({
        "type": "ProjectedCRS",
        "base_crs": {
            "type": "GeographicCRS",
            "datum": {
                "type": "GeodeticReferenceFrame",
                "name": "WGS 84",
                "ellipsoid": {"name": "WGS 84", "semi_major_axis": 6_378_137.0, "inverse_flattening": 298.257_223_563}
            }
        },
        "conversion": {
            "method": {"name": "Geostationary Satellite (Sweep X)"},
            "parameters": [
                {"name": "Longitude of natural origin", "value": -75.0, "unit": "degree"},
                {"name": "Satellite height", "value": 35_786.023, "unit": "km"}
            ]
        },
        "coordinate_system": {"subtype": "Cartesian", "axis": [
            {"name": "Easting", "abbreviation": "E", "direction": "east", "unit": "m"},
            {"name": "Northing", "abbreviation": "N", "direction": "north", "unit": "m"}
        ]}
    });
    let extracted = extract_params_from_projjson(&geos_pj);
    assert!(
        (extracted.satellite_height_m.unwrap() - 35_786_023.0).abs() < 1e-6,
        "expected satellite height in metres, got {:?}",
        extracted.satellite_height_m
    );

    // Separator-only reference_ellipsoid_name must not invent a WGS84 ellipsoid constraint.
    let mut sep_attrs = BTreeMap::new();
    sep_attrs.insert("reference_ellipsoid_name".into(), serde_json::json!("_"));
    assert!(explicit_cf_ellipsoid_for_validation(&CrsModel::WGS84, &sep_attrs).is_none());

    // Malformed towgs84 with non-numeric elements must fail instead of silently dropping nulls.
    let mut bad_tw = BTreeMap::new();
    bad_tw.insert("towgs84".into(), serde_json::json!([1.0, null, 2.0, 3.0]));
    assert!(crs_from_cf_grid_mapping("latitude_longitude", &bad_tw, None, None).is_err());

    // Geostationary x/y unit mismatch between international ft and US survey ft must fail.
    assert!(
        resolve_geostationary_linear_unit(
            "CF:geostationary",
            35_786_023.0,
            Some("ft"),
            Some("ftus"),
            None
        )
        .is_err()
    );

    // extract_epsg_from_projjson
    assert_eq!(
        epsg_from_projjson(&serde_json::json!({"id": {"authority": "EPSG", "code": 0}})),
        None
    );
    assert_eq!(
        epsg_from_projjson(&serde_json::json!({
            "ids": [
                {"authority": "OGC", "code": "CRS84"},
                {"authority": "EPSG", "code": "3857"}
            ]
        })),
        Some(3857)
    );
}

#[tokio::test]
async fn resolves_extended_cf_grid_mapping_geoproj_and_additional_cf_projections() {
    // 1. GeoZarr `geo-proj` object with epsg and code
    let gp_epsg = resolve_with_attrs(
        serde_json::json!({"geo-proj": {"epsg": 3857}}),
        serde_json::json!({}),
    )
    .await
    .unwrap();
    assert_eq!(gp_epsg.epsg, Some(3857));
    assert_eq!(gp_epsg.model, CrsModel::WEB_MERCATOR);

    let gp_code = resolve_with_attrs(
        serde_json::json!({"geo-proj": {"code": "EPSG:4326"}}),
        serde_json::json!({}),
    )
    .await
    .unwrap();
    assert_eq!(gp_code.epsg, Some(4326));

    // 2. Missing referenced `grid_mapping` variable refuses instead of defaulting to 4326
    let missing_gm = resolve_with_attrs(
        serde_json::json!({}),
        serde_json::json!({"grid_mapping": "nonexistent_gm: x y"}),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(missing_gm, ZarrError::UnsupportedCrs { ref crs, .. } if crs == "nonexistent_gm")
    );

    // 3. CF Albers (2 parallels & 1 parallel), Sinusoidal, Cylindrical Equal Area, Equal Earth
    let alb = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "albers_conical_equal_area",
        "standard_parallel": [29.5, 45.5],
        "latitude_of_projection_origin": 23.0,
        "longitude_of_central_meridian": -96.0
    }))
    .await
    .unwrap();
    assert!(matches!(alb.model.projection(), Projection::Albers(_)));

    let alb_missing = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "albers_conical_equal_area",
        "longitude_of_central_meridian": -96.0
    }))
    .await
    .unwrap_err();
    assert!(matches!(alb_missing, ZarrError::UnsupportedCrs { .. }));

    let sinu = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "sinusoidal",
        "longitude_of_central_meridian": 0.0
    }))
    .await
    .unwrap();
    assert!(matches!(sinu.model.projection(), Projection::Sinusoidal(_)));

    let cea = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "lambert_cylindrical_equal_area",
        "standard_parallel": 30.0,
        "longitude_of_central_meridian": 0.0
    }))
    .await
    .unwrap();
    assert!(matches!(
        cea.model.projection(),
        Projection::CylindricalEqualArea(_)
    ));

    let ee = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "equal_earth",
        "longitude_of_central_meridian": 0.0
    }))
    .await
    .unwrap();
    assert!(matches!(ee.model.projection(), Projection::EqualEarth(_)));

    // 4. Non-Greenwich prime meridian and malformed towgs84 are rejected
    let paris_pm = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "latitude_longitude",
        "longitude_of_prime_meridian": 2.3372291667
    }))
    .await
    .unwrap_err();
    assert!(matches!(paris_pm, ZarrError::UnsupportedCrs { .. }));

    let bad_towgs = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "latitude_longitude",
        "towgs84": [1.0, 2.0, 3.0, 4.0, 5.0]
    }))
    .await
    .unwrap_err();
    assert!(matches!(bad_towgs, ZarrError::UnsupportedCrs { .. }));

    // 5. 3-param zero towgs84 on WGS84 keeps plain Geographic (not DatumShifted)
    let zero_towgs = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "latitude_longitude",
        "towgs84": [0.0, 0.0, 0.0]
    }))
    .await
    .unwrap();
    assert_eq!(zero_towgs.epsg, Some(4326));
    assert!(matches!(zero_towgs.model, CrsModel::WGS84));
}

#[tokio::test]
async fn scope_first_crs_precedence_same_scope_conflict_and_cf_fallback_issue_1700() {
    async fn resolve_with_scopes(
        group_attrs: Value,
        array_attrs: Value,
        gm_attrs: Option<Value>,
    ) -> Result<ZarrCrs, ZarrError> {
        let mut band_attrs = array_attrs.as_object().cloned().unwrap_or_default();
        let mut b = ZarrFixtureBuilder::v3()
            .consolidated(true)
            .group_attrs(group_attrs);
        if let Some(gm) = gm_attrs {
            band_attrs.insert("grid_mapping".into(), Value::String("gm".into()));
            b = b.array_meta("gm", &[], &[], "int32", &[], serde_json::json!(0), gm);
        }
        let store = b
            .array_meta(
                "band",
                &[4, 4],
                &[4, 4],
                "float32",
                &["y", "x"],
                serde_json::json!(0.0),
                Value::Object(band_attrs),
            )
            .build_memory();
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let g = h.group(None).unwrap();
        resolve_crs(&g, g.array("band").unwrap())
    }

    let wkt_3857 = r#"PROJCRS["WGS 84 / Pseudo-Mercator",ID["EPSG",3857]]"#;

    // 1. Group EPSG:4326 + variable grid_mapping WKT for EPSG:3857 -> EPSG:3857 wins!
    let local_gm_wins = resolve_with_scopes(
        serde_json::json!({"epsg": 4326}),
        serde_json::json!({}),
        Some(serde_json::json!({"crs_wkt": wkt_3857})),
    )
    .await
    .unwrap();
    assert_eq!(local_gm_wins.epsg, Some(3857));
    assert_eq!(local_gm_wins.model, CrsModel::WEB_MERCATOR);

    // 2. Group EPSG:4326 + array-level WKT for EPSG:3857 -> EPSG:3857 wins over group!
    let local_arr_wins = resolve_with_scopes(
        serde_json::json!({"proj:epsg": 4326}),
        serde_json::json!({"proj:wkt2": wkt_3857}),
        None,
    )
    .await
    .unwrap();
    assert_eq!(local_arr_wins.epsg, Some(3857));
    assert_eq!(local_arr_wins.model, CrsModel::WEB_MERCATOR);

    // 3. Conflicting EPSG:4326 and WKT for EPSG:3857 on the SAME grid mapping -> conflict error.
    let same_gm_conflict = resolve_with_scopes(
        serde_json::json!({}),
        serde_json::json!({}),
        Some(serde_json::json!({
            "epsg": 4326,
            "crs_wkt": wkt_3857
        })),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(&same_gm_conflict, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting")),
        "expected explicit conflict error, got: {same_gm_conflict:?}"
    );

    // 4. Conflicting EPSG:4326 and PROJJSON for EPSG:3857 on the SAME array -> conflict error.
    let same_arr_conflict = resolve_with_scopes(
        serde_json::json!({}),
        serde_json::json!({
            "proj:code": "EPSG:4326",
            "proj:projjson": {
                "type": "ProjectedCRS",
                "name": "WGS 84 / Pseudo-Mercator",
                "id": {"authority": "EPSG", "code": 3857}
            }
        }),
        None,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(&same_arr_conflict, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting")),
        "expected explicit conflict error, got: {same_arr_conflict:?}"
    );

    // 5. Agreeing EPSG:3857 + WKT for EPSG:3857 on the SAME grid mapping -> succeeds!
    let same_gm_agree = resolve_with_scopes(
        serde_json::json!({}),
        serde_json::json!({}),
        Some(serde_json::json!({
            "epsg": 3857,
            "crs_wkt": wkt_3857
        })),
    )
    .await
    .unwrap();
    assert_eq!(same_gm_agree.epsg, Some(3857));

    // 6. Valid authority-less WKT + CF grid_mapping_name falls back cleanly to CF
    //    (even when group has an inherited EPSG:4326 default!).
    let authorityless_wkt = concat!(
        r#"PROJCS["Custom TM",GEOGCS["WGS 84",DATUM["WGS_1984","#,
        r#"SPHEROID["WGS 84",6378137,298.257223563]]],PROJECTION["Transverse_Mercator"],"#,
        r#"PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-123],"#,
        r#"PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],"#,
        r#"PARAMETER["false_northing",0],UNIT["metre",1]]"#,
    );
    let cf_fallback = resolve_with_scopes(
        serde_json::json!({"epsg": 4326}),
        serde_json::json!({}),
        Some(serde_json::json!({
            "crs_wkt": authorityless_wkt,
            "grid_mapping_name": "transverse_mercator",
            "latitude_of_projection_origin": 0.0,
            "longitude_of_central_meridian": -123.0,
            "scale_factor_at_central_meridian": 0.9996,
            "false_easting": 500_000.0,
            "false_northing": 0.0
        })),
    )
    .await
    .unwrap();
    assert_eq!(cf_fallback.epsg, None);
    assert_eq!(cf_fallback.description, "CF:transverse_mercator");
    assert!(matches!(
        cf_fallback.model.projection(),
        Projection::TransverseMercator(_)
    ));

    // 7. Malformed WKT (missing closing bracket) on grid_mapping MUST be rejected even if
    //    CF grid_mapping_name is also present (no silent fallback on syntax errors!).
    let malformed_wkt_err = resolve_with_scopes(
        serde_json::json!({}),
        serde_json::json!({}),
        Some(serde_json::json!({
            "crs_wkt": r#"PROJCRS["broken",ID["EPSG",4326]"#,
            "grid_mapping_name": "latitude_longitude"
        })),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(&malformed_wkt_err, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("invalid WKT syntax")),
        "expected invalid WKT syntax error, got: {malformed_wkt_err:?}"
    );

    // 8. Unresolved authority-less WKT in a higher scope (grid_mapping or array attributes)
    //    with NO CF projection attributes MUST surface its error instead of silently
    //    inheriting a lower-scope group default (EPSG:4326).
    let unresolved_gm_err = resolve_with_scopes(
        serde_json::json!({"epsg": 4326}),
        serde_json::json!({}),
        Some(serde_json::json!({"crs_wkt": authorityless_wkt})),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(&unresolved_gm_err, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("no recognized trailing EPSG")),
        "expected unresolved higher-scope WKT error instead of group 4326 fallback, got: {unresolved_gm_err:?}"
    );

    let unresolved_arr_err = resolve_with_scopes(
        serde_json::json!({"epsg": 4326}),
        serde_json::json!({"proj:wkt2": authorityless_wkt}),
        None,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(&unresolved_arr_err, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("no recognized trailing EPSG")),
        "expected unresolved array-scope WKT error instead of group 4326 fallback, got: {unresolved_arr_err:?}"
    );

    // 9. Authority-less Transverse Mercator WKT + contradictory CF `latitude_longitude`
    //    in the same grid_mapping MUST return a conflict error instead of accepting CF.
    let wkt_vs_cf_conflict = resolve_with_scopes(
        serde_json::json!({}),
        serde_json::json!({}),
        Some(serde_json::json!({
            "crs_wkt": authorityless_wkt,
            "grid_mapping_name": "latitude_longitude"
        })),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(&wkt_vs_cf_conflict, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting")),
        "expected WKT vs CF conflict error, got: {wkt_vs_cf_conflict:?}"
    );
}

#[tokio::test]
async fn cf_spherical_latitude_longitude_with_authorityless_spatial_ref_succeeds() {
    // Exact Dynamical.org / NOAA GFS / GEFS / ECMWF spherical-Earth WKT2 pattern
    let gfs_sphere_wkt = concat!(
        r#"GEOGCRS["unknown","#,
        r#"DATUM["unknown","#,
        r#"ELLIPSOID["unknown",6371229,0,LENGTHUNIT["metre",1,ID["EPSG",9001]]]],"#,
        r#"PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433,ID["EPSG",9122]]],"#,
        r#"CS[ellipsoidal,2],"#,
        r#"AXIS["longitude",east,ORDER[1],ANGLEUNIT["degree",0.0174532925199433,ID["EPSG",9122]]],"#,
        r#"AXIS["latitude",north,ORDER[2],ANGLEUNIT["degree",0.0174532925199433,ID["EPSG",9122]]]]"#,
    );

    // 1. Dynamical.org / NOAA GFS: semi_major_axis = 6371229, inverse_flattening = 0,
    //    horizontal_datum_name = "unknown", plus matching spatial_ref & crs_wkt -> succeeds!
    let gfs_crs = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "latitude_longitude",
        "horizontal_datum_name": "unknown",
        "semi_major_axis": 6_371_229.0,
        "inverse_flattening": 0.0,
        "spatial_ref": gfs_sphere_wkt,
        "crs_wkt": gfs_sphere_wkt
    }))
    .await
    .expect(
        "spherical-Earth GFS/Dynamical.org latitude_longitude + matching spatial_ref must succeed",
    );
    assert_eq!(gfs_crs.model, CrsModel::WGS84);
    assert_eq!(gfs_crs.epsg, Some(4326));

    // 2. Same with `earth_radius = 6371229` + matching `spatial_ref` -> succeeds!
    let earth_radius_crs = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "latitude_longitude",
        "earth_radius": 6_371_229.0,
        "spatial_ref": gfs_sphere_wkt
    }))
    .await
    .expect("earth_radius=6371229 + matching spatial_ref must succeed");
    assert_eq!(earth_radius_crs.model, CrsModel::WGS84);

    // 3. Same with authority-less `proj:projjson` sphere -> succeeds!
    let projjson_sphere_crs = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "latitude_longitude",
        "semi_major_axis": 6_371_229.0,
        "inverse_flattening": 0.0,
        "proj:projjson": {
            "type": "GeographicCRS",
            "name": "unknown",
            "datum": {
                "type": "GeodeticReferenceFrame",
                "name": "unknown",
                "ellipsoid": {
                    "name": "unknown",
                    "radius": 6_371_229.0
                }
            }
        }
    }))
    .await
    .expect("spherical-Earth latitude_longitude + matching PROJJSON sphere must succeed");
    assert_eq!(projjson_sphere_crs.model, CrsModel::WGS84);

    // 4. CF `latitude_longitude` with NO ellipsoid attributes + authority-less Earth sphere
    //    `spatial_ref` -> succeeds (CF did not assert WGS84; Earth sphere is accepted).
    let omitted_ellip_crs = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "latitude_longitude",
        "spatial_ref": gfs_sphere_wkt
    }))
    .await
    .expect(
        "CF latitude_longitude without ellipsoid attrs + Earth sphere spatial_ref must succeed",
    );
    assert_eq!(omitted_ellip_crs.model, CrsModel::WGS84);

    // 5. Genuine contradiction: CF explicitly declares WGS84 (`semi_major_axis = 6378137`),
    //    while `spatial_ref` declares a 6371229 sphere -> MUST fail!
    let wgs84_vs_sphere = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "latitude_longitude",
        "semi_major_axis": 6_378_137.0,
        "inverse_flattening": 298.257_223_563,
        "spatial_ref": gfs_sphere_wkt
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(&wgs84_vs_sphere, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting") && detail.contains("ellipsoid")),
        "expected conflicting ellipsoid error for explicit WGS84 vs sphere, got: {wgs84_vs_sphere:?}"
    );

    // 6. Genuine contradiction: CF declares 6371229 sphere, while `spatial_ref` declares
    //    Clarke 1866 -> MUST fail!
    let clarke_wkt = concat!(
        r#"GEOGCRS["unknown","#,
        r#"DATUM["unknown","#,
        r#"ELLIPSOID["Clarke 1866",6378206.4,294.978698213898,LENGTHUNIT["metre",1]]],"#,
        r#"CS[ellipsoidal,2],AXIS["lon",east,ORDER[1]],AXIS["lat",north,ORDER[2]]]"#,
    );
    let sphere_vs_clarke = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "latitude_longitude",
        "semi_major_axis": 6_371_229.0,
        "inverse_flattening": 0.0,
        "spatial_ref": clarke_wkt
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(&sphere_vs_clarke, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting") && detail.contains("ellipsoid")),
        "expected conflicting ellipsoid error for sphere vs Clarke 1866, got: {sphere_vs_clarke:?}"
    );

    // 7. Genuine contradiction: CF declares 6371229 sphere, while `spatial_ref` declares
    //    WGS84 ellipsoid -> MUST fail!
    let wgs84_wkt = concat!(
        r#"GEOGCRS["unknown","#,
        r#"DATUM["unknown","#,
        r#"ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],"#,
        r#"CS[ellipsoidal,2],AXIS["lon",east,ORDER[1]],AXIS["lat",north,ORDER[2]]]"#,
    );
    let sphere_vs_wgs84 = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "latitude_longitude",
        "semi_major_axis": 6_371_229.0,
        "inverse_flattening": 0.0,
        "spatial_ref": wgs84_wkt
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(&sphere_vs_wgs84, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting") && detail.contains("ellipsoid")),
        "expected conflicting ellipsoid error for sphere vs WGS84, got: {sphere_vs_wgs84:?}"
    );

    // 8. Genuine contradiction: CF `latitude_longitude` with NO ellipsoid attrs + Clarke 1866
    //    `spatial_ref` -> MUST still fail!
    let omitted_vs_clarke = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "latitude_longitude",
        "spatial_ref": clarke_wkt
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(&omitted_vs_clarke, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting") && detail.contains("ellipsoid")),
        "expected conflicting ellipsoid error for omitted CF ellipsoid vs Clarke 1866, got: {omitted_vs_clarke:?}"
    );
}

#[tokio::test]
async fn geostationary_spatial_ref_wkt_never_leaks_epsg_zero_and_honors_rad_units() {
    let goes_wkt = r#"PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],PARAMETER["satellite_height",35786023],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],EXTENSION["PROJ4","+proj=geos +h=35786023 +lon_0=-75 +sweep=x +datum=WGS84 +units=m +no_defs"]]"#;
    let gm_attrs = serde_json::json!({
        "spatial_ref": goes_wkt,
        "grid_mapping_name": "geostationary",
        "perspective_point_height": 35_786_023.0,
        "longitude_of_projection_origin": -75.0,
        "sweep_angle_axis": "x"
    });

    let crs_m = resolve_cf_grid_mapping(gm_attrs.clone())
        .await
        .expect("Geostationary spatial_ref should resolve");
    assert_eq!(crs_m.epsg, None, "must never leak Some(0) into epsg");
    assert!(matches!(
        crs_m.model.projection(),
        cogzilla_proj::Projection::Geostationary(p)
            if p.sweep() == SweepAxis::X && (p.height_m() - 35_786_023.0).abs() < 1e-6 && (p.linear_unit().metres() - 1.0).abs() < 1e-12
    ));

    let crs_rad = resolve_cf_grid_mapping_with_units(gm_attrs, Some("rad"), Some("rad"))
        .await
        .expect("Geostationary spatial_ref with radian axis units should resolve");
    assert_eq!(crs_rad.epsg, None);
    assert!(matches!(
        crs_rad.model.projection(),
        cogzilla_proj::Projection::Geostationary(p)
            if p.sweep() == SweepAxis::X && (p.linear_unit().metres() - 35_786_023.0).abs() < 1e-6
    ));

    // Same-scope conflict: epsg=3857 + Geostationary spatial_ref must error
    let err_epsg_vs_geos = resolve_cf_grid_mapping(serde_json::json!({
        "epsg": 3857,
        "spatial_ref": goes_wkt
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(&err_epsg_vs_geos, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting CRS declarations")),
        "expected conflict between epsg=3857 and geostationary spatial_ref, got: {err_epsg_vs_geos:?}"
    );

    // Same-scope conflict: sweep=x spatial_ref + sweep=y crs_wkt must error
    let met_wkt = r#"PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],PARAMETER["satellite_height",35786023],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1],EXTENSION["PROJ4","+proj=geos +h=35786023 +lon_0=-75 +sweep=y +datum=WGS84 +units=m +no_defs"]]"#;
    let err_sweep_vs_sweep = resolve_cf_grid_mapping(serde_json::json!({
        "spatial_ref": goes_wkt,
        "crs_wkt": met_wkt
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(&err_sweep_vs_sweep, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting CRS declarations")),
        "expected conflict between sweep=x and sweep=y WKTs, got: {err_sweep_vs_sweep:?}"
    );

    // Internal WKT conflict (central_meridian vs EXTENSION +lon_0) must be a hard error even with valid CF attrs
    let bad_wkt = r#"PROJCS["unnamed",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["central_meridian",-75],PARAMETER["satellite_height",35786023],UNIT["metre",1],EXTENSION["PROJ4","+proj=geos +h=35786023 +lon_0=-137 +sweep=x"]]"#;
    let err_wkt_conflict = resolve_cf_grid_mapping(serde_json::json!({
        "spatial_ref": bad_wkt,
        "grid_mapping_name": "geostationary",
        "perspective_point_height": 35_786_023.0,
        "longitude_of_projection_origin": -75.0,
        "sweep_angle_axis": "x"
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(&err_wkt_conflict, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting")),
        "expected hard error for conflicting WKT EXTENSION, got: {err_wkt_conflict:?}"
    );

    // Malformed CF sweep_angle_axis="z" and conflicting sweep_angle_axis + fixed_angle_axis must error
    let err_bad_sweep = resolve_cf_grid_mapping(serde_json::json!({
        "spatial_ref": goes_wkt,
        "grid_mapping_name": "geostationary",
        "perspective_point_height": 35_786_023.0,
        "longitude_of_projection_origin": -75.0,
        "sweep_angle_axis": "z"
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(&err_bad_sweep, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("sweep_angle_axis")),
        "expected error for malformed sweep_angle_axis, got: {err_bad_sweep:?}"
    );

    let err_conflicting_axes = resolve_cf_grid_mapping(serde_json::json!({
        "grid_mapping_name": "geostationary",
        "perspective_point_height": 35_786_023.0,
        "longitude_of_projection_origin": -75.0,
        "sweep_angle_axis": "x",
        "fixed_angle_axis": "x"
    }))
    .await
    .unwrap_err();
    assert!(
        matches!(&err_conflicting_axes, ZarrError::UnsupportedCrs { detail, .. } if detail.contains("conflicting")),
        "expected error for conflicting sweep_angle_axis and fixed_angle_axis, got: {err_conflicting_axes:?}"
    );
}

#[tokio::test]
async fn cf_cea_scale_factor() {
    let mut attrs = serde_json::json!({
        "grid_mapping_name": "lambert_cylindrical_equal_area",
        "longitude_of_central_meridian": 0.0,
        "scale_factor_at_projection_origin": 0.8,
        "semi_major_axis": 6378137.0,
        "inverse_flattening": 298.257223563
    });
    // PROJ +proj=cea +k_0=0.8 on WGS84 (lat_ts = 36.9623047652689 degrees).
    for (inv_f, scale, expected_x) in [
        (298.257223563, 0.8, 300000.0),
        (298.257223563, 1.0, 375000.0),
        (0.0, 0.8, 300000.0),
    ] {
        attrs["inverse_flattening"] = inv_f.into();
        attrs["scale_factor_at_projection_origin"] = scale.into();
        let crs = resolve_cf_grid_mapping(attrs.clone()).await.unwrap();
        let (x, y) = crs.model.from_lonlat_deg_raw(3.3686823154482064, 0.0);
        assert!(
            (x - expected_x).abs() < 1e-6 && y.abs() < 1e-6,
            "{attrs}: {x}, {y}"
        );
    }
    for scale in [-0.1, 0.0, 1.01] {
        attrs["scale_factor_at_projection_origin"] = scale.into();
        assert!(matches!(
            resolve_cf_grid_mapping(attrs.clone()).await,
            Err(ZarrError::UnsupportedCrs { .. })
        ));
    }
}

#[tokio::test]
async fn cf_oblique_mercator_rectified_grid_angle() {
    let mut attrs = serde_json::json!({
        "grid_mapping_name": "oblique_mercator",
        "latitude_of_projection_origin": 35.0,
        "longitude_of_projection_origin": -95.0,
        "azimuth_of_central_line": 30.0,
        "scale_factor_at_projection_origin": 1.0,
        "semi_major_axis": 6378137.0,
        "inverse_flattening": 298.257223563
    });
    // pyproj CRS.from_cf defaults to gamma=90. Compare explicit PROJ +gamma=30.
    for (angle, expected_x, expected_y) in [
        (None, 100000.0, 100000.0),
        (Some(30.0), -36602.5403784434, 136602.54037844355),
    ] {
        if let Some(angle) = angle {
            attrs["rectified_grid_angle"] = angle.into();
        }
        let crs = resolve_cf_grid_mapping(attrs.clone()).await.unwrap();
        let (x, y) = crs
            .model
            .from_lonlat_deg_raw(-95.40716005298955, 36.23044367598445);
        assert!(
            (x - expected_x).abs() < 1e-6 && (y - expected_y).abs() < 1e-6,
            "{attrs}: {x}, {y}"
        );
    }
}
