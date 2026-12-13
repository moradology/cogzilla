use super::*;

fn run(name: &str, json: &str) -> Result<(), String> {
    check(
        name,
        serde_json::from_str::<Value>(json)
            .unwrap()
            .as_object()
            .unwrap(),
    )
}

#[test]
fn titilers_words_for_what_it_refuses() {
    // As TiTiler 2.4 and titiler-pgstac answer them, but for the documentation link.
    assert_eq!(
        run("hillshade", r#"{"azimuth":400}"#).unwrap_err(),
        "1 validation error for HillShade\nazimuth\n  Input should be less than or equal to 360 [type=less_than_equal, input_value=400, input_type=int]"
    );
    assert_eq!(
        run("hillshade", r#"{"buffer":null}"#).unwrap_err(),
        "1 validation error for HillShade\nbuffer\n  Input should be a valid integer [type=int_type, input_value=None, input_type=NoneType]"
    );
    assert_eq!(
        run("slope", r#"{"z_exaggeration":0}"#).unwrap_err(),
        "1 validation error for Slope\nz_exaggeration\n  Input should be greater than or equal to 0.000001 [type=greater_than_equal, input_value=0, input_type=int]"
    );
    assert!(
        run("hillshade", r#"{"angle_altitude":"x"}"#)
            .unwrap_err()
            .contains("[type=float_parsing, input_value='x', input_type=str]")
    );
    assert!(
        run("contours", r#"{"thickness":11,"increment":1000}"#)
            .unwrap_err()
            .starts_with("2 validation errors for Contours\nincrement")
    );
    // A fractional increment is taken, beyond TiTiler.
    assert!(run("contours", r#"{"increment":0.1}"#).is_ok());
    assert!(run("terrarium", r#"{"nodata_height":100000}"#).is_err());
    assert!(run("terrainrgb", r#"{"interval":2}"#).is_err());
    assert!(
        run("hillshade", r#"{"azimuth":45.5}"#)
            .unwrap_err()
            .contains("int_from_float")
    );
    assert!(
        run("shaded_relief", r#"{"multidirectional":"maybe"}"#)
            .unwrap_err()
            .contains("bool_parsing")
    );
    assert!(
        run("shaded_relief", r#"{"multidirectional":[1]}"#)
            .unwrap_err()
            .contains("bool_type")
    );
    assert!(
        run("shaded_relief", r#"{"blend_intensity":1.5}"#)
            .unwrap_err()
            .contains("less_than_equal")
    );
    assert!(run("curvature", r#"{"kind":"profile"}"#).is_ok());
    assert_eq!(
        run("curvature", r#"{"kind":"bogus"}"#).unwrap_err(),
        "1 validation error for Curvature\nkind\n  Input should be 'mean', 'profile', 'planform', 'tangential' or 'gaussian' [type=literal_error, input_value='bogus', input_type=str]"
    );
    assert!(
        run("curvature", r#"{"kind":123}"#)
            .unwrap_err()
            .contains("[type=literal_error, input_value=123, input_type=int]")
    );
}

#[test]
fn what_pydantic_takes_and_passes_over() {
    for ok in [
        r#"{"azimuth":"45"}"#,
        r#"{"azimuth":45.0}"#,
        r#"{"azimuth":true}"#,
        r#"{"foo":1}"#,
        r#"{"angle_altitude":-90}"#,
    ] {
        assert!(run("hillshade", ok).is_ok(), "{ok}");
    }
    for ok in [
        r#"{"multidirectional":true,"blend_intensity":0.8}"#,
        r#"{"multidirectional":"1"}"#,
        r#"{"multidirectional":"false"}"#,
    ] {
        assert!(run("shaded_relief", ok).is_ok(), "{ok}");
    }
    assert!(run("terrarium", r#"{"nodata_height":null}"#).is_ok());
    // An algorithm without parameters takes whatever it is given.
    assert!(run("cast", r#"{"azimuth":400}"#).is_ok());
    let params =
        serde_json::from_str::<Value>(r#"{"azimuth":"30","buffer":true,"x":null}"#).unwrap();
    let params = params.as_object().unwrap();
    assert_eq!(
        (
            number(params, "azimuth"),
            number(params, "buffer"),
            number(params, "x")
        ),
        (Some(30.0), Some(1.0), None)
    );
    assert!(run("lee", r#"{"window":7,"looks":4.4,"to_db":true}"#).is_ok());
    assert!(
        run("lee", r#"{"window":6}"#)
            .unwrap_err()
            .contains("odd_int")
    );
    assert!(
        run("gamma_map", r#"{"to_db":"nope"}"#)
            .unwrap_err()
            .contains("bool_parsing")
    );
    assert!(run("svf", r#"{"radius":32,"directions":8}"#).is_ok());
    assert!(run("svf", r#"{"radius":64}"#).is_ok());
    assert!(
        run("svf", r#"{"radius":4}"#)
            .unwrap_err()
            .contains("greater_than_equal")
    );
    assert!(
        run("svf", r#"{"radius":65}"#)
            .unwrap_err()
            .contains("less_than_equal")
    );
    assert!(
        run(
            "openness",
            r#"{"kind":"negative","radius":32,"directions":16}"#
        )
        .is_ok()
    );
    assert!(
        run("openness", r#"{"kind":"bogus"}"#)
            .unwrap_err()
            .contains("literal_error")
    );
    assert!(
        run(
            "shadows",
            r#"{"azimuth":315,"altitude":25,"radius":32,"penumbra_deg":0.53}"#
        )
        .is_ok()
    );
    assert!(
        run("shadows", r#"{"penumbra_deg":12}"#)
            .unwrap_err()
            .contains("less_than_equal")
    );
    assert!(
        run(
            "shaded_relief",
            r#"{"cast_shadows":true,"ambient_svf":0.4,"shadow_radius":32,"penumbra_deg":0.53}"#
        )
        .is_ok()
    );
    assert!(
        run("shaded_relief", r#"{"ambient_svf":1.5}"#)
            .unwrap_err()
            .contains("less_than_equal")
    );
}

#[test]
fn contours_rejects_inverted_equal_and_non_finite_bounds() {
    assert!(run("contours", r#"{"minz":500,"maxz":500}"#).is_err());
    assert!(run("contours", r#"{"minz":1000,"maxz":500}"#).is_err());
    assert!(run("contours", r#"{"minz":9000}"#).is_err()); // >= default maxz 8000
    assert!(run("contours", r#"{"maxz":-12000}"#).is_err()); // <= default minz -12000
    assert!(
        run("contours", r#"{"increment":"NaN"}"#)
            .unwrap_err()
            .contains("finite_number")
    );
    assert!(
        run("contours", r#"{"increment":"inf"}"#)
            .unwrap_err()
            .contains("finite_number")
    );
    assert!(run("contours", r#"{"minz":100,"maxz":500}"#).is_ok());
}
