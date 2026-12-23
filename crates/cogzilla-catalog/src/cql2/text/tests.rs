use super::*;

/// Text, and what the `cql2` library (0.6.0, as shipped with titiler-pgstac 3.2.2) gives
/// for it: its JSON and whether its `validate()` passes, or `null` where it cannot parse.
const VECTORS: &str = include_str!("../cql2_text_vectors.json");

#[test]
fn json_given_as_text_is_written_as_the_reference_writes_it() {
    let tidy =
        |text: &str| json_to_json(&serde_json::from_str(text).unwrap()).map(|v| v.to_string());
    let p = r#"{"property":"eo:cloud_cover"}"#;
    // What titiler-pgstac 3.2.2 registered for each, read back from its `info`.
    for (given, written) in [
        (
            format!(r#"{{"op":"AND","args":[{{"op":"<","args":[{p},50]}},{{"op":"Not","args":[{{"op":"IsNull","args":[{p}]}}]}}]}}"#),
            format!(r#"{{"args":[{{"args":[{p},50.0],"op":"<"}},{{"args":[{{"args":[{p}],"op":"isNull"}}],"op":"not"}}],"op":"and"}}"#),
        ),
        (format!(r#"{{"op":"IN","args":[{p},[1,2]]}}"#), format!(r#"{{"args":[{p},[1.0,2.0]],"op":"in"}}"#)),
        (format!(r#"{{"op":"BETWEEN","args":[{p},1,2]}}"#), format!(r#"{{"args":[{p},1.0,2.0],"op":"between"}}"#)),
        (format!(r#"{{"op":"<","args":[{p},50],"extra":1}}"#), format!(r#"{{"args":[{p},50.0],"op":"<"}}"#)),
        (format!(r#"{{"op":"=","args":[{p},true]}}"#), format!(r#"{{"args":[{p},true],"op":"="}}"#)),
        (
            r#"{"op":"T_AFTER","args":[{"property":"datetime"},{"timestamp":"2020-01-01T00:00:00+02:00"}]}"#.to_string(),
            r#"{"args":[{"property":"datetime"},{"timestamp":"2019-12-31T22:00:00Z"}],"op":"t_after"}"#.to_string(),
        ),
        (
            r#"{"op":"t_during","args":[{"property":"datetime"},{"interval":["2020-01-01","2021-01-01T00:00:00.120Z"]}]}"#.to_string(),
            r#"{"args":[{"property":"datetime"},{"interval":["2020-01-01","2021-01-01T00:00:00.12Z"]}],"op":"t_during"}"#.to_string(),
        ),
        (
            r#"{"op":"S_INTERSECTS","args":[{"property":"geometry"},{"type":"Point","coordinates":[8,45],"extra":1}]}"#.to_string(),
            r#"{"args":[{"property":"geometry"},{"coordinates":[8.0,45.0],"extra":1.0,"type":"Point"}],"op":"s_intersects"}"#.to_string(),
        ),
        (
            r#"{"op":"LIKE","args":[{"property":"platform"},"sen%"]}"#.to_string(),
            r#"{"args":[{"property":"platform"},"sen%"],"op":"like"}"#.to_string(),
        ),
        (
            r#"{"op":"t_metBy","args":[{"property":"datetime"},{"interval":["2024-01-01T00:00:00Z","2024-06-01T00:00:00Z"]}]}"#.to_string(),
            r#"{"args":[{"property":"datetime"},{"interval":["2024-01-01T00:00:00Z","2024-06-01T00:00:00Z"]}],"op":"t_metBy"}"#.to_string(),
        ),
        (
            r#"{"op":"T_STARTEDBY","args":[{"property":"datetime"},{"interval":["2024-01-01T00:00:00Z","2024-06-01T00:00:00Z"]}]}"#.to_string(),
            r#"{"args":[{"property":"datetime"},{"interval":["2024-01-01T00:00:00Z","2024-06-01T00:00:00Z"]}],"op":"t_startedBy"}"#.to_string(),
        ),
        (
            r#"{"op":"t_finishedby","args":[{"property":"datetime"},{"interval":["2024-01-01T00:00:00Z","2024-06-01T00:00:00Z"]}]}"#.to_string(),
            r#"{"args":[{"property":"datetime"},{"interval":["2024-01-01T00:00:00Z","2024-06-01T00:00:00Z"]}],"op":"t_finishedBy"}"#.to_string(),
        ),
        (
            r#"{"op":"t_overlappedBy","args":[{"property":"datetime"},{"interval":["2024-01-01T00:00:00Z","2024-06-01T00:00:00Z"]}]}"#.to_string(),
            r#"{"args":[{"property":"datetime"},{"interval":["2024-01-01T00:00:00Z","2024-06-01T00:00:00Z"]}],"op":"t_overlappedBy"}"#.to_string(),
        ),
        (
            r#"{"op":"A_CONTAINEDBY","args":[{"property":"tags"},["a","b"]]}"#.to_string(),
            r#"{"args":[{"property":"tags"},["a","b"]],"op":"a_containedBy"}"#.to_string(),
        ),
    ] {
        assert_eq!(tidy(&given).unwrap().as_str(), written.as_str(), "{given}");
    }
    // What it answered 422 for.
    for bad in [
        "{}".to_string(),
        r#"{"foo":1}"#.to_string(),
        r#"{"property":"x"}"#.to_string(),
        "true".to_string(),
        format!(r#"{{"op":"=","args":[{p}]}}"#),
        format!(r#"{{"op":"=","args":[{p},null]}}"#),
        r#"{"op":"and","args":[true]}"#.to_string(),
        format!(r#"{{"op":"=","args":[{p},{{"timestamp":"nope"}}]}}"#),
        format!(r#"{{"op":"=","args":[{p},{{"function":{{"name":"f","args":[1]}}}}]}}"#),
        r#"{"op":"s_intersects","args":[{"property":"geometry"},{"type":"GeometryCollection","geometries":[]}]}"#.to_string(),
    ] {
        assert!(tidy(&bad).is_err(), "{bad}");
    }
}

#[test]
fn matches_the_reference_converter() {
    let vectors: Vec<Value> = serde_json::from_str(VECTORS).unwrap();
    assert!(vectors.len() > 300);
    let mut wrong = Vec::new();
    for case in &vectors {
        let text = case["text"].as_str().unwrap();
        let ours = to_json(text).ok();
        // What the reference accepts and validates has to come out the same; what it
        // rejects, at either step, has to be rejected.
        let expected = (case["valid"] == true)
            .then(|| case["json"].clone())
            .filter(Value::is_object);
        if case["quirk"] == true {
            assert!(ours.is_none(), "{text}: {ours:?}");
        } else if ours != expected {
            wrong.push(format!(
                "{text}\n   ours     {}\n   expected {}",
                json!(ours),
                json!(expected)
            ));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {} differ:\n{}",
        wrong.len(),
        vectors.len(),
        wrong.join("\n")
    );
}

#[test]
fn numbers_are_floats_in_the_json_text() {
    let json = to_json("eo:cloud_cover < 20 AND gsd = 10.5").unwrap();
    assert_eq!(
        json.to_string(),
        r#"{"args":[{"args":[{"property":"eo:cloud_cover"},20.0],"op":"<"},{"args":[{"property":"gsd"},10.5],"op":"="}],"op":"and"}"#
    );
}

#[test]
fn timestamps_are_brought_to_utc() {
    for (given, expected) in [
        ("2024-12-01T00:00:00Z", "2024-12-01T00:00:00Z"),
        ("2024-12-01T00:00:00.120Z", "2024-12-01T00:00:00.12Z"),
        ("2024-12-01T00:00:00.000Z", "2024-12-01T00:00:00Z"),
        ("2024-12-01 00:00Z", "2024-12-01T00:00:00Z"),
        ("2024-01-01T00:00:00+01:00", "2023-12-31T23:00:00Z"),
        ("2024-02-29T23:30:00-05:30", "2024-03-01T05:00:00Z"),
        ("2024-12-01T00:00:00", "2024-12-01T00:00:00Z"),
        ("2024-12-01T23:59:60Z", "2024-12-01T23:59:60Z"),
        ("2016-12-31 23:59:60Z", "2017-01-01T00:00:00Z"),
        ("2017-01-01T05:29:60+05:30", "2017-01-01T00:00:00Z"),
        ("2016-12-31T23:59:60", "2017-01-01T00:00:00Z"),
        ("2024-02-30T00:00:00Z", "2024-02-30T00:00:00Z"),
        ("nope", "nope"),
    ] {
        assert_eq!(normalize_timestamp(given), expected, "{given}");
    }
    for expr in [
        "a = TIMESTAMP('2016-12-31 23:59:60Z')",
        "a = TIMESTAMP('2017-01-01T05:29:60+05:30')",
        "a = TIMESTAMP('2016-12-31T23:59:60')",
    ] {
        assert!(to_json(expr).is_ok(), "{expr}");
    }
    assert_eq!(
        crate::datetime::civil_from_days(crate::datetime::days_from_civil(2000, 2, 29)),
        (2000, 2, 29)
    );
    assert_eq!(crate::datetime::days_from_civil(1970, 1, 1), 0);
}

#[test]
fn bad_filters_are_errors() {
    for text in [
        "",
        "a =",
        "a = 1 AND",
        "(a = 1",
        "a = 'x",
        "a",
        "1",
        "TRUE",
        "a + 1",
        "a = NULL",
    ] {
        assert!(to_json(text).is_err(), "{text}");
    }
    // Deep nesting is refused, not followed.
    let deep = format!("{}a = 1{}", "(".repeat(500), ")".repeat(500));
    assert!(matches!(
        to_json(&deep),
        Err(CatalogError::InvalidCql2(ref msg)) if msg == "the filter is nested too deeply"
    ));
    // Long left-associative operator chains are refused too, not recursed into.
    for opr in ["-", "+", "*", "/", "^"] {
        let chain = format!("a=1{}", format!("{opr}1").repeat(1000));
        assert!(
            matches!(
                to_json(&chain),
                Err(CatalogError::InvalidCql2(ref msg)) if msg == "the filter is nested too deeply"
            ),
            "{opr}"
        );
    }
    assert!(to_json("a=1-1-1-1").is_ok());
    assert!(parse_only("a").is_ok_and(|(_, valid)| !valid));
}

#[test]
fn large_int64_literals_are_not_rounded_to_f64() {
    let a = 9_007_199_254_740_992_i64; // 2^53
    let b = 9_007_199_254_740_993_i64; // 2^53 + 1
    let c = 9_007_199_254_740_994_i64; // 2^53 + 2

    // Exact mode preserves every integer literal as a JSON integer.
    for (text, expected) in [
        (format!("scene_no = {a}"), a),
        (format!("scene_no = {b}"), b),
        (format!("scene_no = {c}"), c),
        (format!("scene_no = -{b}"), -b),
        (format!("scene_no = {}", i64::MAX), i64::MAX),
        (format!("scene_no = {}", i64::MIN), i64::MIN),
    ] {
        let parsed = to_json_exact(&text).unwrap();
        assert_eq!(
            parsed["args"][1].as_i64(),
            Some(expected),
            "{text}: {parsed}"
        );
        assert!(!parsed["args"][1].is_f64(), "{text}: {parsed}");

        let normalized = json_to_json_exact(&parsed).unwrap();
        assert_eq!(
            normalized["args"][1].as_i64(),
            Some(expected),
            "{text}: {normalized}"
        );
    }

    // u64::MAX is also preserved as an exact JSON unsigned integer.
    let umax_text = format!("scene_no = {}", u64::MAX);
    let parsed_umax = to_json_exact(&umax_text).unwrap();
    assert_eq!(parsed_umax["args"][1].as_u64(), Some(u64::MAX));
    let norm_umax = json_to_json_exact(&parsed_umax).unwrap();
    assert_eq!(norm_umax["args"][1].as_u64(), Some(u64::MAX));

    // Even pgSTAC-compat to_json / json_to_json never corrupts integers outside ±2^53.
    for (text, expected) in [
        (format!("scene_no = {b}"), b),
        (format!("scene_no = -{b}"), -b),
        (format!("scene_no = {}", i64::MIN), i64::MIN),
    ] {
        let compat = to_json(&text).unwrap();
        assert_eq!(
            compat["args"][1].as_i64(),
            Some(expected),
            "{text}: {compat}"
        );
        let compat_json = json_to_json(&compat).unwrap();
        assert_eq!(
            compat_json["args"][1].as_i64(),
            Some(expected),
            "{text}: {compat_json}"
        );
    }

    // Fractional floats remain floats in exact mode.
    let frac = to_json_exact("cloud_cover < 10.5").unwrap();
    assert_eq!(frac["args"][1].as_f64(), Some(10.5));
    assert!(frac["args"][1].is_f64());
}

#[test]
fn boolean_operator_precedence_and_flattening() {
    // AND binds tighter than OR: `a = 1 OR b = 2 AND c = 3` => `or(=(a,1), and(=(b,2), =(c,3)))`
    let parsed = to_json_exact("a = 1 OR b = 2 AND c = 3").unwrap();
    assert_eq!(
        parsed,
        json!({
            "op": "or",
            "args": [
                { "op": "=", "args": [{ "property": "a" }, 1] },
                {
                    "op": "and",
                    "args": [
                        { "op": "=", "args": [{ "property": "b" }, 2] },
                        { "op": "=", "args": [{ "property": "c" }, 3] }
                    ]
                }
            ]
        })
    );

    // Parentheses override precedence.
    let grouped = to_json_exact("(a = 1 OR b = 2) AND c = 3").unwrap();
    assert_eq!(
        grouped,
        json!({
            "op": "and",
            "args": [
                {
                    "op": "or",
                    "args": [
                        { "op": "=", "args": [{ "property": "a" }, 1] },
                        { "op": "=", "args": [{ "property": "b" }, 2] }
                    ]
                },
                { "op": "=", "args": [{ "property": "c" }, 3] }
            ]
        })
    );

    // NOT binds tighter than AND: `NOT a = 1 AND b = 2` => `and(not(=(a,1)), =(b,2))`
    let not_and = to_json_exact("NOT a = 1 AND b = 2").unwrap();
    assert_eq!(
        not_and,
        json!({
            "op": "and",
            "args": [
                { "op": "not", "args": [{ "op": "=", "args": [{ "property": "a" }, 1] }] },
                { "op": "=", "args": [{ "property": "b" }, 2] }
            ]
        })
    );

    // Double negation nests cleanly.
    let dbl_not = to_json_exact("NOT NOT a = 1").unwrap();
    assert_eq!(
        dbl_not,
        json!({
            "op": "not",
            "args": [{
                "op": "not",
                "args": [{ "op": "=", "args": [{ "property": "a" }, 1] }]
            }]
        })
    );

    // Chained AND / OR flatten even across parentheses.
    let flat = to_json_exact("(a = 1 AND b = 2) AND c = 3").unwrap();
    assert_eq!(flat["op"], "and");
    assert_eq!(flat["args"].as_array().unwrap().len(), 3);

    // Negated predicates wrap the underlying operator in `not`.
    for (text, inner_op) in [
        ("a IS NOT NULL", "isNull"),
        ("a NOT LIKE 's2%'", "like"),
        ("a NOT BETWEEN 1 AND 5", "between"),
        ("a NOT IN (1, 2)", "in"),
    ] {
        let v = to_json_exact(text).unwrap();
        assert_eq!(v["op"], "not", "{text}");
        assert_eq!(v["args"][0]["op"], inner_op, "{text}");
    }
}

#[test]
fn arithmetic_unary_and_quoting_parsing() {
    // `*` binds tighter than `+`, `^` binds tighter than `*`.
    let v = to_json_exact("a + b * c ^ 2 = 10").unwrap();
    assert_eq!(
        v["args"][0],
        json!({
            "op": "+",
            "args": [
                { "property": "a" },
                {
                    "op": "*",
                    "args": [
                        { "property": "b" },
                        { "op": "^", "args": [{ "property": "c" }, 2] }
                    ]
                }
            ]
        })
    );

    // Leading minus on a property becomes `*( -1, property )`; on a number it negates directly.
    let neg_prop = to_json_exact("-a = -5").unwrap();
    assert_eq!(
        neg_prop,
        json!({
            "op": "=",
            "args": [
                { "op": "*", "args": [-1, { "property": "a" }] },
                -5
            ]
        })
    );

    // Leading plus is accepted before digits and rejected before a property.
    let pos_num = to_json_exact("a = +42").unwrap();
    assert_eq!(pos_num["args"][1], json!(42));
    assert!(to_json_exact("+a = 1").is_err());

    // Doubled single quotes in strings and doubled double quotes in property names.
    let quoted = to_json_exact(r#""eo:""cloud""" = 'it''s ok'"#).unwrap();
    assert_eq!(quoted["args"][0], json!({ "property": r#"eo:"cloud""# }));
    assert_eq!(quoted["args"][1], json!("it's ok"));
}

#[test]
fn malformed_syntax_wkt_and_json_normalization_errors() {
    let bad_texts = [
        "a IS TRUE",
        "a IS NOT",
        "a BETWEEN 1",
        "a BETWEEN 1 OR 2",
        "a NOT 1",
        "a IN ()",
        "a IN (1, 2",
        "TIMESTAMP(123)",
        "DATE()",
        "a = 1e400",
        r#""unclosed = 1"#,
        "S_INTERSECTS(g, POINT EMPTY)",
        "S_INTERSECTS(g, LINESTRING(0 0, 1 1 1))",
        "S_INTERSECTS(g, POINT(1e2 3))",
        "S_INTERSECTS(g, POINT(1))",
        "S_INTERSECTS(g, POINT Z (1 2))",
        "a = 1 trailing",
    ];
    for text in bad_texts {
        assert!(
            matches!(to_json(text), Err(CatalogError::InvalidCql2(_))),
            "expected InvalidCql2 for text: {text}"
        );
    }

    // Malformed CQL2-JSON structures rejected by `json_to_json_exact`.
    let bad_jsons = [
        json!(null),
        json!({ "op": "=", "args": "not-an-array" }),
        json!({ "op": "=", "args": [{ "property": 123 }, 1] }),
        json!({ "op": "=", "args": [{ "property": "d" }, { "date": "not-a-date" }] }),
        json!({ "op": "t_during", "args": [{ "property": "d" }, { "interval": ["2024-01-01"] }] }),
        json!({ "op": "t_during", "args": [{ "property": "d" }, { "interval": ["bad", "2024-01-01"] }] }),
        json!({ "op": "in", "args": [{ "property": "a" }, []] }),
    ];
    for val in &bad_jsons {
        assert!(
            matches!(json_to_json_exact(val), Err(CatalogError::InvalidCql2(_))),
            "expected InvalidCql2 for json: {val}"
        );
    }

    // Deeply nested CQL2-JSON is also rejected by MAX_DEPTH guard.
    let mut deep_json = json!({ "op": "=", "args": [{ "property": "a" }, 1] });
    for _ in 0..80 {
        deep_json = json!({ "op": "not", "args": [deep_json] });
    }
    assert!(matches!(
        json_to_json_exact(&deep_json),
        Err(CatalogError::InvalidCql2(ref msg)) if msg == "the filter is nested too deeply"
    ));
}

#[test]
fn cql2_date_calendar_validation_and_finite_wkt_coords() {
    // Leap years and valid end-of-month dates are accepted.
    for valid in ["2024-02-29", "2000-02-29", "2024-01-31", "2024-04-30"] {
        assert!(
            to_json_exact(&format!("d = DATE('{valid}')")).is_ok(),
            "expected valid calendar date {valid} to be accepted"
        );
    }
    // Impossible calendar dates are rejected in both CQL2-Text and CQL2-JSON.
    for invalid in [
        "2024-02-30",
        "2023-02-29",
        "1900-02-29",
        "2024-04-31",
        "2024-13-01",
        "2024-00-10",
    ] {
        assert!(
            to_json_exact(&format!("d = DATE('{invalid}')")).is_err(),
            "expected impossible calendar date {invalid} to be rejected in CQL2-Text"
        );
        let j = json!({ "op": "=", "args": [{ "property": "d" }, { "date": invalid }] });
        assert!(
            json_to_json_exact(&j).is_err(),
            "expected impossible calendar date {invalid} to be rejected in CQL2-JSON"
        );
    }
    // Overflowing positive and negative WKT coordinates are rejected before JSON serialization.
    let huge = "9".repeat(310);
    assert!(to_json_exact(&format!("S_INTERSECTS(g, POINT({huge} 0))")).is_err());
    assert!(to_json_exact(&format!("S_INTERSECTS(g, POINT(-{huge} 0))")).is_err());
}

/// Used by the tests: the JSON whether or not it passes the schema check.
fn parse_only(text: &str) -> Result<(Value, bool), CatalogError> {
    let mut parser = Parser {
        src: text,
        pos: 0,
        depth: 0,
        preserve_ints: false,
    };
    let expr = parser.expr()?;
    parser.skip_space();
    if parser.pos != parser.src.len() {
        return Err(parser.unexpected());
    }
    let valid = is_boolean(&expr);
    Ok((expr, valid))
}

#[test]
fn geometry_collections_given_as_json_are_validated_3345() {
    let text = "S_INTERSECTS(geometry, GEOMETRYCOLLECTION(POINT(1 2), LINESTRING(0 0, 1 1)))";
    let written = to_json(text).unwrap();
    assert_eq!(json_to_json(&written).unwrap(), written);

    let point = json!({"type": "Point", "coordinates": [1, 2]});
    let pair = json!({"type": "GeometryCollection", "geometries": [point, point]});
    let intersects = |geometry: &Value| {
        json_to_json(&json!({"op": "s_intersects", "args": [{"property": "geometry"}, geometry]}))
    };
    assert!(intersects(&pair).is_ok());
    let collection = |members: Value| json!({"type": "GeometryCollection", "geometries": members});
    for bad in [
        collection(json!([])),
        collection(json!([point])),
        collection(json!([point, pair])),
        collection(json!([point, {}])),
        collection(json!([point, {"type": "Point"}])),
        collection(json!([point, {"bbox": [0, 0, 1, 1]}])),
        collection(json!([point, {"type": "Circle", "coordinates": [1, 2]}])),
        collection(json!([point, {"type": "LineString", "coordinates": [[0, 0]]}])),
        collection(json!("points")),
        json!({"type": "GeometryCollection"}),
        json!({"type": "GeometryCollection", "coordinates": []}),
        json!({"type": "GeometryCollection", "geometries": [], "bbox": [0, 0, 1, 1]}),
        json!({"type": "Point", "geometries": [point, point]}),
    ] {
        assert!(intersects(&bad).is_err(), "{bad}");
    }
}
