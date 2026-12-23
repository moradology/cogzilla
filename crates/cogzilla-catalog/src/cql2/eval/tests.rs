use super::*;

#[test]
fn temporal_intervals_resolve_row_endpoints_and_order_open_bounds() {
    let row = |name: &str| match name {
        "start" => Some(RowValue::TimestampNs(0)),
        "finish" => Some(RowValue::TimestampNs(2_000_000_000)),
        _ => None,
    };
    let closed = "INTERVAL(start,finish)";
    let open = "INTERVAL('1970-01-01T00:00:01Z','..')";
    for expr in [
        format!("T_INTERSECTS({closed}, TIMESTAMP('1970-01-01T00:00:01Z'))"),
        format!("T_OVERLAPS({closed}, {open})"),
        format!("T_OVERLAPPEDBY({open}, {closed})"),
        format!("T_OVERLAPS(INTERVAL('..',finish), {open})"),
    ] {
        let filter = Cql2Filter::parse(&expr, None).unwrap();
        assert!(filter.eval_row(&row), "{expr}");
        assert!(!filter.eval_row(&|_| None), "{expr}");
    }
}

#[test]
fn cql2_text_and_json_prune_and_eval() {
    let f = Cql2Filter::parse(
        "eo:cloud_cover <= 15 AND platform = 'sentinel-2b'",
        Some("cql2-text"),
    )
    .unwrap();
    assert_eq!(
        f.referenced_properties(),
        &["eo:cloud_cover".to_string(), "platform".to_string()]
    );

    let keep_summary = |p: &str| match p {
        "eo:cloud_cover" => Some(ColumnStatSummary {
            bound: Some(PropertyBound::Float(5.0, 25.0)),
            null_count: Some(0),
            num_rows: Some(10),
        }),
        "platform" => Some(ColumnStatSummary {
            bound: Some(PropertyBound::StrRange(
                "sentinel-2a".into(),
                "sentinel-2c".into(),
            )),
            null_count: Some(0),
            num_rows: Some(10),
        }),
        _ => None,
    };
    assert_eq!(f.prune_with(&keep_summary), PruneDecision::MaybeMatch);

    let skip_cloud = |p: &str| match p {
        "eo:cloud_cover" => Some(ColumnStatSummary {
            bound: Some(PropertyBound::Float(20.0, 80.0)),
            null_count: Some(0),
            num_rows: Some(10),
        }),
        _ => keep_summary(p),
    };
    assert_eq!(f.prune_with(&skip_cloud), PruneDecision::DefiniteSkip);

    let skip_platform = |p: &str| match p {
        "platform" => Some(ColumnStatSummary {
            bound: Some(PropertyBound::StrRange(
                "landsat-8".into(),
                "landsat-9".into(),
            )),
            null_count: Some(0),
            num_rows: Some(10),
        }),
        _ => keep_summary(p),
    };
    assert_eq!(f.prune_with(&skip_platform), PruneDecision::DefiniteSkip);

    // Missing stats conservatively keeps RowGroup
    assert_eq!(f.prune_with(&|_| None), PruneDecision::MaybeMatch);

    // Row-level evaluation
    assert!(f.eval_row(&|p| match p {
        "eo:cloud_cover" => Some(RowValue::Float(10.0)),
        "platform" => Some(RowValue::Str("sentinel-2b".into())),
        _ => None,
    }));
    assert!(!f.eval_row(&|p| match p {
        "eo:cloud_cover" => Some(RowValue::Float(10.0)),
        "platform" => Some(RowValue::Str("sentinel-2a".into())),
        _ => None,
    }));
}

#[test]
fn cql2_temporal_and_pre1970_timestamps_work() {
    let (pre_ns, _) = parse_rfc3339_to_utc_ns("1969-12-31T23:59:59Z").unwrap();
    assert_eq!(pre_ns, -1_000_000_000);
    let (post_ns, _) = parse_rfc3339_to_utc_ns("2024-06-15T12:00:00+02:00").unwrap();
    let (utc_ns, _) = parse_rfc3339_to_utc_ns("2024-06-15T10:00:00Z").unwrap();
    assert_eq!(post_ns, utc_ns);

    let f = Cql2Filter::parse(
        "T_DURING(datetime, INTERVAL('2024-06-01', '2024-08-31'))",
        None,
    )
    .unwrap();
    let (may_lo, _) = parse_rfc3339_to_utc_ns("2024-05-01T00:00:00Z").unwrap();
    let (may_hi, _) = parse_rfc3339_to_utc_ns("2024-05-31T23:59:59Z").unwrap();
    assert_eq!(
        f.prune_with(&|_| Some(ColumnStatSummary {
            bound: Some(PropertyBound::TimestampNs(may_lo, may_hi)),
            null_count: Some(0),
            num_rows: Some(5),
        })),
        PruneDecision::DefiniteSkip
    );
    let (jul_ns, _) = parse_rfc3339_to_utc_ns("2024-07-15T00:00:00Z").unwrap();
    assert!(f.eval_row(&|_| Some(RowValue::TimestampNs(jul_ns))));
    assert!(!f.eval_row(&|_| Some(RowValue::TimestampNs(pre_ns))));
}

#[test]
fn cql2_null_not_in_between_like() {
    let f = Cql2Filter::parse(
        "eo:cloud_cover BETWEEN 5 AND 15 AND collection IN ('s2', 'l9') AND id LIKE 'S2B_%' AND extra IS NOT NULL",
        None,
    )
    .unwrap();
    assert!(f.eval_row(&|p| match p {
        "eo:cloud_cover" => Some(RowValue::Int(10)),
        "collection" => Some(RowValue::Str("s2".into())),
        "id" => Some(RowValue::Str("S2B_20240615".into())),
        "extra" => Some(RowValue::Str("ok".into())),
        _ => None,
    }));
    assert!(!f.eval_row(&|p| match p {
        "eo:cloud_cover" => Some(RowValue::Int(10)),
        "collection" => Some(RowValue::Str("s2".into())),
        "id" => Some(RowValue::Str("S2B_20240615".into())),
        _ => Some(RowValue::Null),
    }));
}

#[test]
fn cql2_int64_precision_around_two_pow_53_text_json_and_pruning() {
    const A: i64 = 9_007_199_254_740_992; // 2^53
    const B: i64 = 9_007_199_254_740_993; // 2^53 + 1
    const C: i64 = 9_007_199_254_740_994; // 2^53 + 2
    let rows = [("A", A), ("B", B), ("C", C)];

    let cases: &[(&str, &str, &[&str])] = &[
        (
            "scene_no = 9007199254740993",
            r#"{"op":"=","args":[{"property":"scene_no"},9007199254740993]}"#,
            &["B"],
        ),
        (
            "scene_no > 9007199254740992",
            r#"{"op":">","args":[{"property":"scene_no"},9007199254740992]}"#,
            &["B", "C"],
        ),
        (
            "scene_no < 9007199254740994",
            r#"{"op":"<","args":[{"property":"scene_no"},9007199254740994]}"#,
            &["A", "B"],
        ),
        (
            "scene_no != 9007199254740993",
            r#"{"op":"<>","args":[{"property":"scene_no"},9007199254740993]}"#,
            &["A", "C"],
        ),
        (
            "scene_no <= 9007199254740993",
            r#"{"op":"<=","args":[{"property":"scene_no"},9007199254740993]}"#,
            &["A", "B"],
        ),
        (
            "scene_no >= 9007199254740993",
            r#"{"op":">=","args":[{"property":"scene_no"},9007199254740993]}"#,
            &["B", "C"],
        ),
        (
            "scene_no BETWEEN 9007199254740993 AND 9007199254740994",
            r#"{"op":"between","args":[{"property":"scene_no"},9007199254740993,9007199254740994]}"#,
            &["B", "C"],
        ),
        (
            "scene_no IN (9007199254740993, 9007199254740994)",
            r#"{"op":"in","args":[{"property":"scene_no"},[9007199254740993,9007199254740994]]}"#,
            &["B", "C"],
        ),
    ];

    for &(text_expr, json_expr, expected) in cases {
        for (expr, lang) in [(text_expr, "cql2-text"), (json_expr, "cql2-json")] {
            let f = Cql2Filter::parse(expr, Some(lang)).unwrap();
            let eval_hits: Vec<&str> = rows
                .iter()
                .filter(|&&(_, v)| f.eval_row(&|_| Some(RowValue::Int(v))))
                .map(|&(name, _)| name)
                .collect();
            assert_eq!(eval_hits, expected, "eval_row failed for {lang}: {expr}");

            // Single-value row-group stats must prune non-matching groups identically.
            let prune_hits: Vec<&str> = rows
                .iter()
                .filter(|&&(_, v)| {
                    f.prune_with(&|_| {
                        Some(ColumnStatSummary {
                            bound: Some(PropertyBound::Int(v, v)),
                            null_count: Some(0),
                            num_rows: Some(1),
                        })
                    }) == PruneDecision::MaybeMatch
                })
                .map(|&(name, _)| name)
                .collect();
            assert_eq!(prune_hits, expected, "prune_with failed for {lang}: {expr}");
        }
    }
}

#[test]
fn cql2_negative_int64_and_mixed_int_float_comparisons() {
    const NA: i64 = -9_007_199_254_740_994;
    const NB: i64 = -9_007_199_254_740_993;
    const NC: i64 = -9_007_199_254_740_992;
    let rows = [("NA", NA), ("NB", NB), ("NC", NC)];

    let cases: &[(&str, &str, &[&str])] = &[
        (
            "scene_no = -9007199254740993",
            r#"{"op":"=","args":[{"property":"scene_no"},-9007199254740993]}"#,
            &["NB"],
        ),
        (
            "scene_no > -9007199254740994",
            r#"{"op":">","args":[{"property":"scene_no"},-9007199254740994]}"#,
            &["NB", "NC"],
        ),
        (
            "scene_no < -9007199254740992",
            r#"{"op":"<","args":[{"property":"scene_no"},-9007199254740992]}"#,
            &["NA", "NB"],
        ),
        (
            "scene_no BETWEEN -9007199254740994 AND -9007199254740993",
            r#"{"op":"between","args":[{"property":"scene_no"},-9007199254740994,-9007199254740993]}"#,
            &["NA", "NB"],
        ),
        (
            "scene_no IN (-9007199254740993)",
            r#"{"op":"in","args":[{"property":"scene_no"},[-9007199254740993]]}"#,
            &["NB"],
        ),
    ];

    for &(text_expr, json_expr, expected) in cases {
        for (expr, lang) in [(text_expr, "cql2-text"), (json_expr, "cql2-json")] {
            let f = Cql2Filter::parse(expr, Some(lang)).unwrap();
            let eval_hits: Vec<&str> = rows
                .iter()
                .filter(|&&(_, v)| f.eval_row(&|_| Some(RowValue::Int(v))))
                .map(|&(name, _)| name)
                .collect();
            assert_eq!(eval_hits, expected, "eval_row failed for {lang}: {expr}");

            let prune_hits: Vec<&str> = rows
                .iter()
                .filter(|&&(_, v)| {
                    f.prune_with(&|_| {
                        Some(ColumnStatSummary {
                            bound: Some(PropertyBound::Int(v, v)),
                            null_count: Some(0),
                            num_rows: Some(1),
                        })
                    }) == PruneDecision::MaybeMatch
                })
                .map(|&(name, _)| name)
                .collect();
            assert_eq!(prune_hits, expected, "prune_with failed for {lang}: {expr}");
        }
    }

    // Exact i128 vs f64 total ordering without casting i64 -> f64.
    use std::cmp::Ordering;
    assert_eq!(
        cmp_i128_f64(9_007_199_254_740_993, 9_007_199_254_740_992.0),
        Some(Ordering::Greater)
    );
    assert_eq!(
        cmp_i128_f64(9_007_199_254_740_992, 9_007_199_254_740_992.0),
        Some(Ordering::Equal)
    );
    assert_eq!(
        cmp_i128_f64(-9_007_199_254_740_993, -9_007_199_254_740_992.0),
        Some(Ordering::Less)
    );
    assert_eq!(
        cmp_i128_f64(i128::from(i64::MAX), 9_223_372_036_854_775_808.0),
        Some(Ordering::Less)
    );
    assert_eq!(
        cmp_i128_f64(i128::from(i64::MIN), -9_223_372_036_854_775_808.0),
        Some(Ordering::Equal)
    );
    // Fractional controls (positive and negative).
    assert_eq!(cmp_i128_f64(1, 1.5), Some(Ordering::Less));
    assert_eq!(cmp_i128_f64(2, 1.5), Some(Ordering::Greater));
    assert_eq!(cmp_i128_f64(0, 0.5), Some(Ordering::Less));
    assert_eq!(cmp_i128_f64(1, 0.5), Some(Ordering::Greater));
    assert_eq!(cmp_i128_f64(0, -0.5), Some(Ordering::Greater));
    assert_eq!(cmp_i128_f64(-1, -0.5), Some(Ordering::Less));
    assert_eq!(cmp_i128_f64(-1, -1.5), Some(Ordering::Greater));
    assert_eq!(cmp_i128_f64(-2, -1.5), Some(Ordering::Less));
    assert_eq!(cmp_i128_f64(0, -0.0), Some(Ordering::Equal));
    assert_eq!(cmp_i128_f64(0, f64::NAN), None);
    assert_eq!(cmp_i128_f64(0, f64::INFINITY), None);

    // Mixed Int row vs Float literal filter (e.g., 9007199254740992.0).
    let f_gt_float = Cql2Filter::parse("scene_no > 9007199254740992.0", None).unwrap();
    assert!(!f_gt_float.eval_row(&|_| Some(RowValue::Int(9_007_199_254_740_992))));
    assert!(f_gt_float.eval_row(&|_| Some(RowValue::Int(9_007_199_254_740_993))));
    assert_eq!(
        f_gt_float.prune_with(&|_| Some(ColumnStatSummary {
            bound: Some(PropertyBound::Int(
                9_007_199_254_740_992,
                9_007_199_254_740_992
            )),
            null_count: Some(0),
            num_rows: Some(1),
        })),
        PruneDecision::DefiniteSkip
    );
    assert_eq!(
        f_gt_float.prune_with(&|_| Some(ColumnStatSummary {
            bound: Some(PropertyBound::Int(
                9_007_199_254_740_993,
                9_007_199_254_740_993
            )),
            null_count: Some(0),
            num_rows: Some(1),
        })),
        PruneDecision::MaybeMatch
    );

    // Fractional float control on both Int and Float rows.
    let f_frac = Cql2Filter::parse("cloud_cover < 10.5", None).unwrap();
    assert!(f_frac.eval_row(&|_| Some(RowValue::Float(10.4))));
    assert!(!f_frac.eval_row(&|_| Some(RowValue::Float(10.5))));
    assert!(f_frac.eval_row(&|_| Some(RowValue::Int(10))));
    assert!(!f_frac.eval_row(&|_| Some(RowValue::Int(11))));
}

#[test]
fn cql2_rejects_unsupported_and_unknown_operators_1186() {
    let unsupported: &[(&str, &str, &str)] = &[
        (
            "S_INTERSECTS(geometry, POLYGON((0 0, 1 0, 1 1, 0 1, 0 0)))",
            "cql2-text",
            "s_intersects",
        ),
        (
            r#"{"op":"s_intersects","args":[{"property":"geometry"},{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}]}"#,
            "cql2-json",
            "s_intersects",
        ),
        (
            "NOT S_INTERSECTS(geometry, POLYGON((0 0, 1 0, 1 1, 0 1, 0 0)))",
            "cql2-text",
            "s_intersects",
        ),
        (
            "S_INTERSECTS(geometry, POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))) OR eo:cloud_cover <= 20",
            "cql2-text",
            "s_intersects",
        ),
        ("A_CONTAINS(keywords, ('a'))", "cql2-text", "a_contains"),
        (
            r#"{"op":"a_containedBy","args":[{"property":"keywords"},["a","b"]]}"#,
            "cql2-json",
            "a_containedBy",
        ),
        ("frobnicate(platform) = 'x'", "cql2-text", "frobnicate"),
        (
            r#"{"op":"frobnicate","args":[{"property":"platform"}]}"#,
            "cql2-json",
            "frobnicate",
        ),
    ];

    for &(expr, lang, expected_op) in unsupported {
        let err = Cql2Filter::parse(expr, Some(lang))
            .expect_err(&format!("expected error for {lang}: {expr}"));
        let msg = err.to_string();
        assert!(
            matches!(err, CatalogError::InvalidCql2(_)),
            "expected InvalidCql2 for {expr}, got {err:?}"
        );
        assert!(
            msg.contains(expected_op),
            "error message for {expr} should name '{expected_op}', got: {msg}"
        );
    }
}

#[test]
fn cql2_camelcase_temporal_ops_match_text_and_json_1186() {
    let t1 = parse_rfc3339_to_utc_ns("2024-06-01T00:00:00Z").unwrap().0;
    let t2 = parse_rfc3339_to_utc_ns("2024-07-01T00:00:00Z").unwrap().0;
    let t3 = parse_rfc3339_to_utc_ns("2024-08-01T00:00:00Z").unwrap().0;

    // Instant meets interval end => t_metBy is true for t2 against [t1, t2]
    let f_text = Cql2Filter::parse(
        "T_METBY(datetime, INTERVAL('2024-06-01T00:00:00Z', '2024-07-01T00:00:00Z'))",
        Some("cql2-text"),
    )
    .unwrap();
    let f_json_camel = Cql2Filter::parse(
        r#"{"op":"t_metBy","args":[{"property":"datetime"},{"interval":["2024-06-01T00:00:00Z","2024-07-01T00:00:00Z"]}]}"#,
        Some("cql2-json"),
    )
    .unwrap();
    let f_json_lower = Cql2Filter::parse(
        r#"{"op":"t_metby","args":[{"property":"datetime"},{"interval":["2024-06-01T00:00:00Z","2024-07-01T00:00:00Z"]}]}"#,
        Some("cql2-json"),
    )
    .unwrap();
    assert_eq!(f_text.canonical_json(), f_json_camel.canonical_json());
    assert_eq!(f_text.canonical_json(), f_json_lower.canonical_json());

    for f in [&f_text, &f_json_camel, &f_json_lower] {
        assert!(!f.eval_row(&|_| Some(RowValue::TimestampNs(t1))));
        assert!(f.eval_row(&|_| Some(RowValue::TimestampNs(t2))));
        assert!(!f.eval_row(&|_| Some(RowValue::TimestampNs(t3))));
    }

    // All four camelCase temporal operators canonicalize identically in JSON and text.
    for (text_op, json_op) in [
        ("T_METBY", "t_metBy"),
        ("T_STARTEDBY", "t_startedBy"),
        ("T_FINISHEDBY", "t_finishedBy"),
        ("T_OVERLAPPEDBY", "t_overlappedBy"),
    ] {
        let text_expr = format!(
            "{text_op}(INTERVAL('2024-06-01T00:00:00Z', '2024-08-01T00:00:00Z'), INTERVAL('2024-06-01T00:00:00Z', '2024-07-01T00:00:00Z'))"
        );
        let json_expr = format!(
            r#"{{"op":"{json_op}","args":[{{"interval":["2024-06-01T00:00:00Z","2024-08-01T00:00:00Z"]}},{{"interval":["2024-06-01T00:00:00Z","2024-07-01T00:00:00Z"]}}]}}"#
        );
        let ft = Cql2Filter::parse(&text_expr, Some("cql2-text")).unwrap();
        let fj = Cql2Filter::parse(&json_expr, Some("cql2-json")).unwrap();
        assert_eq!(
            ft.canonical_json(),
            fj.canonical_json(),
            "{text_op} vs {json_op}"
        );
        assert_eq!(ft.eval_row(&|_| None), fj.eval_row(&|_| None));
    }

    // Interval vs interval positive checks for t_startedBy, t_finishedBy, t_overlappedBy
    let started_by = Cql2Filter::parse(
        r#"{"op":"t_startedBy","args":[{"interval":["2024-06-01T00:00:00Z","2024-08-01T00:00:00Z"]},{"interval":["2024-06-01T00:00:00Z","2024-07-01T00:00:00Z"]}]}"#,
        Some("cql2-json"),
    )
    .unwrap();
    assert!(started_by.eval_row(&|_| None));

    let finished_by = Cql2Filter::parse(
        r#"{"op":"t_finishedBy","args":[{"interval":["2024-06-01T00:00:00Z","2024-08-01T00:00:00Z"]},{"interval":["2024-07-01T00:00:00Z","2024-08-01T00:00:00Z"]}]}"#,
        Some("cql2-json"),
    )
    .unwrap();
    assert!(finished_by.eval_row(&|_| None));

    let overlapped_by = Cql2Filter::parse(
        r#"{"op":"t_overlappedBy","args":[{"interval":["2024-07-01T00:00:00Z","2024-09-01T00:00:00Z"]},{"interval":["2024-06-01T00:00:00Z","2024-08-01T00:00:00Z"]}]}"#,
        Some("cql2-json"),
    )
    .unwrap();
    assert!(overlapped_by.eval_row(&|_| None));
}

#[test]
fn cql2_eval_conformance_vectors_1187() {
    let t_before = parse_rfc3339_to_utc_ns("2024-06-01T00:00:00Z").unwrap().0;
    let t_after = parse_rfc3339_to_utc_ns("2024-08-01T00:00:00Z").unwrap().0;

    // 1. NOT over temporal operators must exclude null and unparseable datetimes (3-valued logic).
    let temporal_vectors: &[(&str, &str, Option<RowValue>, bool)] = &[
        (
            "T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
            r#"{"op":"t_after","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}"#,
            Some(RowValue::TimestampNs(t_after)),
            true,
        ),
        (
            "T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
            r#"{"op":"t_after","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}"#,
            Some(RowValue::Null),
            false,
        ),
        (
            "NOT T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
            r#"{"op":"not","args":[{"op":"t_after","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}]}"#,
            Some(RowValue::TimestampNs(t_before)),
            true,
        ),
        (
            "NOT T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
            r#"{"op":"not","args":[{"op":"t_after","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}]}"#,
            Some(RowValue::TimestampNs(t_after)),
            false,
        ),
        (
            "NOT T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
            r#"{"op":"not","args":[{"op":"t_after","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}]}"#,
            Some(RowValue::Null),
            false,
        ),
        (
            "NOT T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
            r#"{"op":"not","args":[{"op":"t_after","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}]}"#,
            None,
            false,
        ),
        (
            "NOT T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
            r#"{"op":"not","args":[{"op":"t_after","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}]}"#,
            Some(RowValue::Str("not-a-timestamp".into())),
            false,
        ),
        (
            "NOT T_BEFORE(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
            r#"{"op":"not","args":[{"op":"t_before","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}]}"#,
            Some(RowValue::Null),
            false,
        ),
        (
            "NOT T_BEFORE(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
            r#"{"op":"not","args":[{"op":"t_before","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}]}"#,
            Some(RowValue::TimestampNs(t_after)),
            true,
        ),
    ];

    for (text_expr, json_expr, val, expected) in temporal_vectors {
        for (expr, lang) in [(*text_expr, "cql2-text"), (*json_expr, "cql2-json")] {
            let f = Cql2Filter::parse(expr, Some(lang)).unwrap();
            assert_eq!(
                f.eval_row(&|_| val.clone()),
                *expected,
                "temporal vector failed for {lang} '{expr}' with {val:?}"
            );
        }
    }

    // 2. LIKE % wildcard across literal '%' and escaped '\%'.
    let like_vectors: &[(&str, &str, &str, bool)] = &[
        (
            "title LIKE '100%'",
            r#"{"op":"like","args":[{"property":"title"},"100%"]}"#,
            "100% cloud free",
            true,
        ),
        (
            "title LIKE '100%'",
            r#"{"op":"like","args":[{"property":"title"},"100%"]}"#,
            "100x cloud",
            true,
        ),
        (
            "title LIKE '100%'",
            r#"{"op":"like","args":[{"property":"title"},"100%"]}"#,
            "100%",
            true,
        ),
        (
            "title LIKE '100%'",
            r#"{"op":"like","args":[{"property":"title"},"100%"]}"#,
            "100",
            true,
        ),
        (
            r"title LIKE '100\% %'",
            r#"{"op":"like","args":[{"property":"title"},"100\\% %"]}"#,
            "100% cloud free",
            true,
        ),
        (
            r"title LIKE '100\% %'",
            r#"{"op":"like","args":[{"property":"title"},"100\\% %"]}"#,
            "100x cloud free",
            false,
        ),
        (
            "title LIKE 'a%c'",
            r#"{"op":"like","args":[{"property":"title"},"a%c"]}"#,
            "a%b%c",
            true,
        ),
        (
            r"title LIKE 'a\_b'",
            r#"{"op":"like","args":[{"property":"title"},"a\\_b"]}"#,
            "a_b",
            true,
        ),
        (
            r"title LIKE 'a\_b'",
            r#"{"op":"like","args":[{"property":"title"},"a\\_b"]}"#,
            "axb",
            false,
        ),
    ];

    for &(text_expr, json_expr, title, expected) in like_vectors {
        for (expr, lang) in [(text_expr, "cql2-text"), (json_expr, "cql2-json")] {
            let f = Cql2Filter::parse(expr, Some(lang)).unwrap();
            assert_eq!(
                f.eval_row(&|_| Some(RowValue::Str(title.into()))),
                expected,
                "LIKE vector failed for {lang} '{expr}' on '{title}'"
            );
        }
    }

    // 3. ACCENTI folds diacritics while preserving case; CASEI folds case only;
    //    CASEI(ACCENTI(x)) folds both.
    let accenti_vectors: &[(&str, &str, &str, bool)] = &[
        (
            "ACCENTI(title) = ACCENTI('Cafe')",
            r#"{"op":"=","args":[{"op":"accenti","args":[{"property":"title"}]},{"op":"accenti","args":["Cafe"]}]}"#,
            "Café",
            true,
        ),
        (
            "ACCENTI(title) = ACCENTI('Cafe')",
            r#"{"op":"=","args":[{"op":"accenti","args":[{"property":"title"}]},{"op":"accenti","args":["Cafe"]}]}"#,
            "Cafe\u{0301}",
            true,
        ),
        (
            "ACCENTI(title) = ACCENTI('cafe')",
            r#"{"op":"=","args":[{"op":"accenti","args":[{"property":"title"}]},{"op":"accenti","args":["cafe"]}]}"#,
            "café",
            true,
        ),
        (
            "ACCENTI(title) = ACCENTI('cafe')",
            r#"{"op":"=","args":[{"op":"accenti","args":[{"property":"title"}]},{"op":"accenti","args":["cafe"]}]}"#,
            "Café",
            false,
        ),
        (
            "ACCENTI(title) = ACCENTI('cafe')",
            r#"{"op":"=","args":[{"op":"accenti","args":[{"property":"title"}]},{"op":"accenti","args":["cafe"]}]}"#,
            "CAFE",
            false,
        ),
        (
            "ACCENTI(title) = ACCENTI('cafe')",
            r#"{"op":"=","args":[{"op":"accenti","args":[{"property":"title"}]},{"op":"accenti","args":["cafe"]}]}"#,
            "cafe",
            true,
        ),
        (
            "CASEI(title) = CASEI('cafe')",
            r#"{"op":"=","args":[{"op":"casei","args":[{"property":"title"}]},{"op":"casei","args":["cafe"]}]}"#,
            "CAFE",
            true,
        ),
        (
            "CASEI(title) = CASEI('cafe')",
            r#"{"op":"=","args":[{"op":"casei","args":[{"property":"title"}]},{"op":"casei","args":["cafe"]}]}"#,
            "Café",
            false,
        ),
        (
            "CASEI(ACCENTI(title)) = CASEI(ACCENTI('cafe'))",
            r#"{"op":"=","args":[{"op":"casei","args":[{"op":"accenti","args":[{"property":"title"}]}]},{"op":"casei","args":[{"op":"accenti","args":["cafe"]}]}]}"#,
            "Café",
            true,
        ),
        (
            "CASEI(ACCENTI(title)) = CASEI(ACCENTI('cafe'))",
            r#"{"op":"=","args":[{"op":"casei","args":[{"op":"accenti","args":[{"property":"title"}]}]},{"op":"casei","args":[{"op":"accenti","args":["cafe"]}]}]}"#,
            "CAFE",
            true,
        ),
        (
            "ACCENTI(title) LIKE 'Cafe%'",
            r#"{"op":"like","args":[{"op":"accenti","args":[{"property":"title"}]},"Cafe%"]}"#,
            "Café Noir",
            true,
        ),
        (
            "ACCENTI(title) LIKE 'cafe%'",
            r#"{"op":"like","args":[{"op":"accenti","args":[{"property":"title"}]},"cafe%"]}"#,
            "Café Noir",
            false,
        ),
        (
            "CASEI(ACCENTI(title)) LIKE 'cafe%'",
            r#"{"op":"like","args":[{"op":"casei","args":[{"op":"accenti","args":[{"property":"title"}]}]},"cafe%"]}"#,
            "Café Noir",
            true,
        ),
    ];

    for &(text_expr, json_expr, title, expected) in accenti_vectors {
        for (expr, lang) in [(text_expr, "cql2-text"), (json_expr, "cql2-json")] {
            let f = Cql2Filter::parse(expr, Some(lang)).unwrap();
            assert_eq!(
                f.eval_row(&|_| Some(RowValue::Str(title.into()))),
                expected,
                "ACCENTI/CASEI vector failed for {lang} '{expr}' on '{title}'"
            );
        }
    }
}

#[test]
fn cql2_boolean_precedence_and_kleene_three_valued_logic() {
    // Exhaustive Kleene truth table for TriBool.
    use TriBool::{False as F, True as T, Unknown as U};
    assert_eq!(T.and(T), T);
    assert_eq!(T.and(F), F);
    assert_eq!(T.and(U), U);
    assert_eq!(F.and(U), F);
    assert_eq!(U.and(F), F);
    assert_eq!(U.and(U), U);
    assert_eq!(T.or(F), T);
    assert_eq!(T.or(U), T);
    assert_eq!(U.or(T), T);
    assert_eq!(F.or(F), F);
    assert_eq!(F.or(U), U);
    assert_eq!(U.or(U), U);
    assert_eq!(!T, F);
    assert_eq!(!F, T);
    assert_eq!(!U, U);

    // Precedence: AND binds tighter than OR.
    let f_prec = Cql2Filter::parse("a = 1 OR b = 2 AND c = 3", None).unwrap();
    let f_paren = Cql2Filter::parse("(a = 1 OR b = 2) AND c = 3", None).unwrap();
    let row = |p: &str| match p {
        "a" => Some(RowValue::Int(1)),
        "b" => Some(RowValue::Int(0)),
        "c" => Some(RowValue::Int(0)),
        _ => None,
    };
    assert!(f_prec.eval_row(&row));
    assert!(!f_paren.eval_row(&row));

    // Precedence: NOT binds tighter than AND.
    let f_not_and = Cql2Filter::parse("NOT a = 1 AND b = 2", None).unwrap();
    assert!(f_not_and.eval_row(&|p| match p {
        "a" => Some(RowValue::Int(0)),
        "b" => Some(RowValue::Int(2)),
        _ => None,
    }));
    assert!(!f_not_and.eval_row(&|p| match p {
        "a" => Some(RowValue::Int(1)),
        "b" => Some(RowValue::Int(2)),
        _ => None,
    }));

    // Missing property & Null follow SQL/CQL2 3-valued logic.
    let f_eq = Cql2Filter::parse("missing = 1", None).unwrap();
    let f_not_eq = Cql2Filter::parse("NOT (missing = 1)", None).unwrap();
    let f_or_true = Cql2Filter::parse("missing = 1 OR a = 1", None).unwrap();
    let f_not_and_false = Cql2Filter::parse("NOT (missing = 1 AND a = 0)", None).unwrap();
    let row_a1 = |p: &str| (p == "a").then_some(RowValue::Int(1));
    assert!(!f_eq.eval_row(&row_a1));
    assert!(!f_not_eq.eval_row(&row_a1));
    assert!(f_or_true.eval_row(&row_a1));
    // Unknown AND False == False; NOT False == True.
    assert!(f_not_and_false.eval_row(&row_a1));
}

#[test]
fn cql2_in_between_and_is_null_edge_cases() {
    // BETWEEN / NOT BETWEEN: inclusive endpoints, inverted range, int/float coercion, missing.
    let f_btw = Cql2Filter::parse("x BETWEEN 5 AND 15", None).unwrap();
    let f_not_btw = Cql2Filter::parse("x NOT BETWEEN 5 AND 15", None).unwrap();
    assert!(f_btw.eval_row(&|_| Some(RowValue::Int(5))));
    assert!(f_btw.eval_row(&|_| Some(RowValue::Float(15.0))));
    assert!(!f_btw.eval_row(&|_| Some(RowValue::Float(4.99))));
    assert!(!f_btw.eval_row(&|_| Some(RowValue::Int(16))));
    assert!(!f_btw.eval_row(&|_| None));
    assert!(!f_btw.eval_row(&|_| Some(RowValue::Null)));
    assert!(f_not_btw.eval_row(&|_| Some(RowValue::Int(4))));
    assert!(!f_not_btw.eval_row(&|_| Some(RowValue::Int(10))));
    // Unknown negated is still Unknown -> false.
    assert!(!f_not_btw.eval_row(&|_| None));

    let f_inv_btw = Cql2Filter::parse("x BETWEEN 15 AND 5", None).unwrap();
    assert!(!f_inv_btw.eval_row(&|_| Some(RowValue::Int(10))));

    // IN / NOT IN with int/float coercion and missing property.
    let f_in = Cql2Filter::parse("x IN (1, 2.5, 3)", None).unwrap();
    let f_not_in = Cql2Filter::parse("x NOT IN (1, 2.5, 3)", None).unwrap();
    assert!(f_in.eval_row(&|_| Some(RowValue::Float(1.0))));
    assert!(f_in.eval_row(&|_| Some(RowValue::Float(2.5))));
    assert!(!f_in.eval_row(&|_| Some(RowValue::Int(4))));
    assert!(!f_in.eval_row(&|_| None));
    assert!(f_not_in.eval_row(&|_| Some(RowValue::Int(4))));
    assert!(!f_not_in.eval_row(&|_| Some(RowValue::Int(1))));
    assert!(!f_not_in.eval_row(&|_| Some(RowValue::Null)));

    // IS NULL / IS NOT NULL on Null, missing (None), and present value.
    let f_null = Cql2Filter::parse("x IS NULL", None).unwrap();
    let f_not_null = Cql2Filter::parse("x IS NOT NULL", None).unwrap();
    assert!(f_null.eval_row(&|_| Some(RowValue::Null)));
    assert!(f_null.eval_row(&|_| None));
    assert!(!f_null.eval_row(&|_| Some(RowValue::Int(0))));
    assert!(!f_not_null.eval_row(&|_| Some(RowValue::Null)));
    assert!(!f_not_null.eval_row(&|_| None));
    assert!(f_not_null.eval_row(&|_| Some(RowValue::Int(0))));

    // Pruning with null counts and StrValues.
    let all_null = ColumnStatSummary {
        bound: None,
        null_count: Some(10),
        num_rows: Some(10),
    };
    let no_null = ColumnStatSummary {
        bound: Some(PropertyBound::Int(1, 3)),
        null_count: Some(0),
        num_rows: Some(10),
    };
    let some_null = ColumnStatSummary {
        bound: Some(PropertyBound::Int(1, 3)),
        null_count: Some(2),
        num_rows: Some(10),
    };
    assert_eq!(
        f_null.prune_with(&|_| Some(all_null.clone())),
        PruneDecision::MaybeMatch
    );
    assert_eq!(
        f_null.prune_with(&|_| Some(no_null.clone())),
        PruneDecision::DefiniteSkip
    );
    assert_eq!(
        f_null.prune_with(&|_| Some(some_null.clone())),
        PruneDecision::MaybeMatch
    );
    assert_eq!(
        f_not_null.prune_with(&|_| Some(all_null.clone())),
        PruneDecision::DefiniteSkip
    );
    assert_eq!(
        f_not_null.prune_with(&|_| Some(no_null.clone())),
        PruneDecision::MaybeMatch
    );
    assert_eq!(
        f_btw.prune_with(&|_| Some(no_null.clone())),
        PruneDecision::DefiniteSkip
    );
    assert_eq!(
        f_btw.prune_with(&|_| Some(all_null.clone())),
        PruneDecision::DefiniteSkip
    );

    let f_str_in = Cql2Filter::parse("platform IN ('s2a', 's2b')", None).unwrap();
    assert_eq!(
        f_str_in.prune_with(&|_| Some(ColumnStatSummary {
            bound: Some(PropertyBound::StrValues(vec!["l8".into(), "l9".into()])),
            null_count: Some(0),
            num_rows: Some(5),
        })),
        PruneDecision::DefiniteSkip
    );
    assert_eq!(
        f_str_in.prune_with(&|_| Some(ColumnStatSummary {
            bound: Some(PropertyBound::StrValues(vec!["l8".into(), "s2b".into()])),
            null_count: Some(0),
            num_rows: Some(5),
        })),
        PruneDecision::MaybeMatch
    );
}

#[test]
fn cql2_like_wildcards_escapes_and_nulls() {
    let cases: &[(&str, &str, bool)] = &[
        // `%` matches 0, 1, or many chars including consecutive `%%`
        ("s LIKE '%'", "", true),
        ("s LIKE '%%'", "abc", true),
        ("s LIKE ''", "", true),
        ("s LIKE ''", "a", false),
        ("s LIKE '%bar'", "foobar", true),
        ("s LIKE '%bar'", "bar", true),
        ("s LIKE '%bar'", "barx", false),
        // `_` matches exactly one char (ASCII or multi-byte UTF-8)
        ("s LIKE 'a_c'", "abc", true),
        ("s LIKE 'a_c'", "aéc", true),
        ("s LIKE 'a_c'", "a🌍c", true),
        ("s LIKE 'a_c'", "ac", false),
        ("s LIKE 'a_c'", "abbc", false),
        // Escaped `%`, `_`, and `\\`
        (r"s LIKE '50\%'", "50%", true),
        (r"s LIKE '50\%'", "500", false),
        (r"s LIKE 'a\_b'", "a_b", true),
        (r"s LIKE 'a\_b'", "a1b", false),
        (r"s LIKE 'a\\b'", r"a\b", true),
        (r"s LIKE 'a\\b'", "ab", false),
        // NOT LIKE
        ("s NOT LIKE 'S2%'", "L9_001", true),
        ("s NOT LIKE 'S2%'", "S2A_001", false),
    ];
    for &(expr, val, expected) in cases {
        let f = Cql2Filter::parse(expr, None).unwrap();
        assert_eq!(
            f.eval_row(&|_| Some(RowValue::Str(val.into()))),
            expected,
            "{expr} on {val:?}"
        );
    }

    // Null, missing, or non-string property evaluates to Unknown (false) for both LIKE and NOT LIKE.
    let f_like = Cql2Filter::parse("s LIKE '%'", None).unwrap();
    let f_not_like = Cql2Filter::parse("s NOT LIKE 'x%'", None).unwrap();
    for val in [None, Some(RowValue::Null), Some(RowValue::Int(42))] {
        assert!(!f_like.eval_row(&|_| val.clone()), "LIKE with {val:?}");
        assert!(
            !f_not_like.eval_row(&|_| val.clone()),
            "NOT LIKE with {val:?}"
        );
    }
}

#[test]
fn cql2_temporal_operators_eval_and_pruning() {
    let t_may = parse_rfc3339_to_utc_ns("2024-05-15T00:00:00Z").unwrap().0;
    let t_jun1 = parse_rfc3339_to_utc_ns("2024-06-01T00:00:00Z").unwrap().0;
    let t_jun15 = parse_rfc3339_to_utc_ns("2024-06-15T12:00:00Z").unwrap().0;
    let t_jun30 = parse_rfc3339_to_utc_ns("2024-06-30T23:59:59Z").unwrap().0;
    let t_jul = parse_rfc3339_to_utc_ns("2024-07-15T00:00:00Z").unwrap().0;

    // t_before / t_after strict boundary semantics
    let f_before =
        Cql2Filter::parse("T_BEFORE(dt, TIMESTAMP('2024-06-01T00:00:00Z'))", None).unwrap();
    assert!(f_before.eval_row(&|_| Some(RowValue::TimestampNs(t_may))));
    assert!(!f_before.eval_row(&|_| Some(RowValue::TimestampNs(t_jun1))));
    assert!(!f_before.eval_row(&|_| Some(RowValue::TimestampNs(t_jul))));

    let f_after =
        Cql2Filter::parse("T_AFTER(dt, TIMESTAMP('2024-06-01T00:00:00Z'))", None).unwrap();
    assert!(!f_after.eval_row(&|_| Some(RowValue::TimestampNs(t_may))));
    assert!(!f_after.eval_row(&|_| Some(RowValue::TimestampNs(t_jun1))));
    assert!(f_after.eval_row(&|_| Some(RowValue::TimestampNs(t_jul))));
    // Also works when row stores an RFC 3339 string with a timezone offset.
    assert!(f_after.eval_row(&|_| Some(RowValue::Str("2024-06-01T03:00:00+02:00".into()))));
    assert!(!f_after.eval_row(&|_| Some(RowValue::Str("2024-06-01T01:00:00+02:00".into()))));

    // Open-ended intervals in T_DURING: closed/inclusive at the finite endpoint
    // (exact boundary inclusivity is pinned in `cql2_temporal_boundary_semantics_and_allen_duality`).
    let f_open_lo = Cql2Filter::parse("T_DURING(dt, INTERVAL('..', '2024-06-30'))", None).unwrap();
    assert!(f_open_lo.eval_row(&|_| Some(RowValue::TimestampNs(t_may))));
    assert!(f_open_lo.eval_row(&|_| Some(RowValue::TimestampNs(t_jun15))));
    assert!(f_open_lo.eval_row(&|_| Some(RowValue::TimestampNs(t_jun30))));
    assert!(!f_open_lo.eval_row(&|_| Some(RowValue::TimestampNs(t_jul))));

    let f_open_hi = Cql2Filter::parse("T_DURING(dt, INTERVAL('2024-06-01', '..'))", None).unwrap();
    assert!(!f_open_hi.eval_row(&|_| Some(RowValue::TimestampNs(t_may))));
    assert!(f_open_hi.eval_row(&|_| Some(RowValue::TimestampNs(t_jun1))));
    assert!(f_open_hi.eval_row(&|_| Some(RowValue::TimestampNs(t_jun15))));
    assert!(f_open_hi.eval_row(&|_| Some(RowValue::TimestampNs(t_jul))));

    // t_disjoint, t_intersects, t_equals, t_meets, t_starts, t_finishes, t_overlaps
    let f_disjoint =
        Cql2Filter::parse("T_DISJOINT(dt, INTERVAL('2024-06-01', '2024-06-30'))", None).unwrap();
    assert!(f_disjoint.eval_row(&|_| Some(RowValue::TimestampNs(t_may))));
    assert!(!f_disjoint.eval_row(&|_| Some(RowValue::TimestampNs(t_jun15))));
    assert!(f_disjoint.eval_row(&|_| Some(RowValue::TimestampNs(t_jul))));

    let f_eq = Cql2Filter::parse("T_EQUALS(dt, TIMESTAMP('2024-06-15T12:00:00Z'))", None).unwrap();
    assert!(f_eq.eval_row(&|_| Some(RowValue::TimestampNs(t_jun15))));
    assert!(!f_eq.eval_row(&|_| Some(RowValue::TimestampNs(t_jun1))));

    let f_overlaps = Cql2Filter::parse(
        "T_OVERLAPS(INTERVAL('2024-06-01T00:00:00Z', '2024-07-01T00:00:00Z'), INTERVAL('2024-06-15T00:00:00Z', '2024-08-01T00:00:00Z'))",
        None,
    )
    .unwrap();
    assert!(f_overlaps.eval_row(&|_| None));

    // Pruning on TimestampNs, canonical UTC StrRange, and non-UTC StrRange.
    let jun_summary = ColumnStatSummary {
        bound: Some(PropertyBound::TimestampNs(t_jun1, t_jun30)),
        null_count: Some(0),
        num_rows: Some(10),
    };
    assert_eq!(
        f_before.prune_with(&|_| Some(jun_summary.clone())),
        PruneDecision::DefiniteSkip
    );
    assert_eq!(
        f_after.prune_with(&|_| Some(jun_summary.clone())),
        PruneDecision::MaybeMatch
    );
    assert_eq!(
        f_disjoint.prune_with(&|_| Some(jun_summary.clone())),
        PruneDecision::DefiniteSkip
    );

    // String datetime stats cannot be pruned safely (lexical "00Z" > "00.500Z" and mixed offsets).
    let utc_str_summary = ColumnStatSummary {
        bound: Some(PropertyBound::StrRange(
            "2024-07-01T00:00:00Z".into(),
            "2024-07-31T23:59:59Z".into(),
        )),
        null_count: Some(0),
        num_rows: Some(5),
    };
    assert_eq!(
        f_open_lo.prune_with(&|_| Some(utc_str_summary.clone())),
        PruneDecision::MaybeMatch
    );
    let f_gt_ts = Cql2Filter::parse("dt > TIMESTAMP('2024-07-31T23:59:59Z')", None).unwrap();
    assert_eq!(
        f_gt_ts.prune_with(&|_| Some(utc_str_summary.clone())),
        PruneDecision::MaybeMatch
    );

    let non_utc_summary = ColumnStatSummary {
        bound: Some(PropertyBound::StrRange(
            "2024-07-01T00:00:00+02:00".into(),
            "2024-07-31T23:59:59+02:00".into(),
        )),
        null_count: Some(0),
        num_rows: Some(5),
    };
    assert_eq!(
        f_open_lo.prune_with(&|_| Some(non_utc_summary.clone())),
        PruneDecision::MaybeMatch
    );
}

#[test]
fn cql2_temporal_boundary_semantics_and_allen_duality() {
    let t_jun1 = parse_rfc3339_to_utc_ns("2024-06-01T00:00:00Z").unwrap().0;
    let t_jun15 = parse_rfc3339_to_utc_ns("2024-06-15T12:00:00Z").unwrap().0;
    let t_jun30 = parse_rfc3339_to_utc_ns("2024-06-30T23:59:59Z").unwrap().0;

    // T_DURING closed-interval boundary semantics for instants:
    // start-equals, end-equals, and strictly-inside all match; 1 ns outside does not.
    let f_during_closed = Cql2Filter::parse(
        "T_DURING(dt, INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z'))",
        None,
    )
    .unwrap();
    assert!(!f_during_closed.eval_row(&|_| Some(RowValue::TimestampNs(t_jun1 - 1))));
    assert!(f_during_closed.eval_row(&|_| Some(RowValue::TimestampNs(t_jun1))));
    assert!(f_during_closed.eval_row(&|_| Some(RowValue::TimestampNs(t_jun15))));
    assert!(f_during_closed.eval_row(&|_| Some(RowValue::TimestampNs(t_jun30))));
    assert!(!f_during_closed.eval_row(&|_| Some(RowValue::TimestampNs(t_jun30 + 1))));

    // Open-ended intervals in T_DURING are also inclusive at the finite endpoint.
    let f_open_lo =
        Cql2Filter::parse("T_DURING(dt, INTERVAL('..', '2024-06-30T23:59:59Z'))", None).unwrap();
    assert!(f_open_lo.eval_row(&|_| Some(RowValue::TimestampNs(t_jun30))));
    assert!(!f_open_lo.eval_row(&|_| Some(RowValue::TimestampNs(t_jun30 + 1))));

    let f_open_hi =
        Cql2Filter::parse("T_DURING(dt, INTERVAL('2024-06-01T00:00:00Z', '..'))", None).unwrap();
    assert!(!f_open_hi.eval_row(&|_| Some(RowValue::TimestampNs(t_jun1 - 1))));
    assert!(f_open_hi.eval_row(&|_| Some(RowValue::TimestampNs(t_jun1))));

    // T_DURING / T_CONTAINS interval-to-interval boundary matrix:
    // strictly-inside, start-equals, end-equals, both-equal, outside, and open-ended.
    let interval_cases = [
        // (a, b, expected t_during(a, b))
        (
            "INTERVAL('2024-06-10T00:00:00Z', '2024-06-20T00:00:00Z')",
            "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
            true, // strictly inside
        ),
        (
            "INTERVAL('2024-06-01T00:00:00Z', '2024-06-20T00:00:00Z')",
            "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
            true, // start-equals (closed boundary)
        ),
        (
            "INTERVAL('2024-06-10T00:00:00Z', '2024-06-30T23:59:59Z')",
            "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
            true, // end-equals (closed boundary)
        ),
        (
            "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
            "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
            true, // both-equal (closed boundary)
        ),
        (
            "INTERVAL('2024-05-31T23:59:59Z', '2024-06-20T00:00:00Z')",
            "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
            false, // extends before start
        ),
        (
            "INTERVAL('2024-06-10T00:00:00Z', '2024-07-01T00:00:00Z')",
            "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
            false, // extends past end
        ),
        (
            "INTERVAL('..', '2024-06-20T00:00:00Z')",
            "INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z')",
            false, // unbounded-below not during lower-bounded
        ),
        (
            "INTERVAL('..', '2024-06-20T00:00:00Z')",
            "INTERVAL('..', '2024-06-30T23:59:59Z')",
            true, // both unbounded-below, end inside
        ),
    ];
    for (a, b, expected) in interval_cases {
        let f_during = Cql2Filter::parse(&format!("T_DURING({a}, {b})"), None).unwrap();
        let f_contains = Cql2Filter::parse(&format!("T_CONTAINS({b}, {a})"), None).unwrap();
        assert_eq!(f_during.eval_row(&|_| None), expected, "T_DURING({a}, {b})");
        assert_eq!(
            f_contains.eval_row(&|_| None),
            expected,
            "T_CONTAINS({b}, {a})"
        );
    }

    // Pruning consistency for T_DURING at exact boundaries:
    // - Range touching lo or hi must NOT skip (MaybeMatch).
    // - Range strictly outside skips (DefiniteSkip).
    // - NOT T_DURING on an exact-boundary enclosed non-null range returns DefiniteSkip
    //   because eval_temporal_bounds evaluates T_DURING to TriBool::True at [lo, hi].
    let mk_summary = |lo: i128, hi: i128| ColumnStatSummary {
        bound: Some(PropertyBound::TimestampNs(lo, hi)),
        null_count: Some(0),
        num_rows: Some(10),
    };
    assert_eq!(
        f_during_closed.prune_with(&|_| Some(mk_summary(t_jun1 - 100, t_jun1 - 1))),
        PruneDecision::DefiniteSkip
    );
    assert_eq!(
        f_during_closed.prune_with(&|_| Some(mk_summary(t_jun1 - 100, t_jun1))),
        PruneDecision::MaybeMatch
    );
    assert_eq!(
        f_during_closed.prune_with(&|_| Some(mk_summary(t_jun30, t_jun30 + 100))),
        PruneDecision::MaybeMatch
    );
    assert_eq!(
        f_during_closed.prune_with(&|_| Some(mk_summary(t_jun30 + 1, t_jun30 + 100))),
        PruneDecision::DefiniteSkip
    );
    let f_not_during = Cql2Filter::parse(
        "NOT T_DURING(dt, INTERVAL('2024-06-01T00:00:00Z', '2024-06-30T23:59:59Z'))",
        None,
    )
    .unwrap();
    assert_eq!(
        f_not_during.prune_with(&|_| Some(mk_summary(t_jun1, t_jun30))),
        PruneDecision::DefiniteSkip
    );

    // Full Allen relation duality and boundary checks across all 15 temporal operators.
    let eval_op = |op: &str, a: &str, b: &str| {
        Cql2Filter::parse(&format!("{op}({a}, {b})"), None)
            .unwrap()
            .eval_row(&|_| None)
    };
    let i_base = "INTERVAL('2024-06-10T00:00:00Z', '2024-06-20T00:00:00Z')";
    let i_before = "INTERVAL('2024-06-01T00:00:00Z', '2024-06-09T00:00:00Z')";
    let i_meets = "INTERVAL('2024-06-01T00:00:00Z', '2024-06-10T00:00:00Z')";
    let i_starts = "INTERVAL('2024-06-10T00:00:00Z', '2024-06-15T00:00:00Z')";
    let i_finishes = "INTERVAL('2024-06-15T00:00:00Z', '2024-06-20T00:00:00Z')";
    let i_overlaps = "INTERVAL('2024-06-05T00:00:00Z', '2024-06-15T00:00:00Z')";

    // Exact duality pairs: op(a, b) == dual(b, a)
    assert!(eval_op("T_BEFORE", i_before, i_base));
    assert!(eval_op("T_AFTER", i_base, i_before));
    assert!(!eval_op("T_BEFORE", i_meets, i_base));
    assert!(!eval_op("T_AFTER", i_base, i_meets));

    assert!(eval_op("T_MEETS", i_meets, i_base));
    assert!(eval_op("T_METBY", i_base, i_meets));
    assert!(!eval_op("T_MEETS", i_before, i_base));

    assert!(eval_op("T_STARTS", i_starts, i_base));
    assert!(eval_op("T_STARTEDBY", i_base, i_starts));
    assert!(!eval_op("T_STARTS", i_base, i_base));
    assert!(!eval_op("T_STARTEDBY", i_base, i_base));

    assert!(eval_op("T_FINISHES", i_finishes, i_base));
    assert!(eval_op("T_FINISHEDBY", i_base, i_finishes));
    assert!(!eval_op("T_FINISHES", i_base, i_base));
    assert!(!eval_op("T_FINISHEDBY", i_base, i_base));

    assert!(eval_op("T_OVERLAPS", i_overlaps, i_base));
    assert!(eval_op("T_OVERLAPPEDBY", i_base, i_overlaps));
    assert!(!eval_op("T_OVERLAPS", i_meets, i_base));
    assert!(!eval_op("T_OVERLAPS", i_starts, i_base));
    assert!(!eval_op("T_OVERLAPS", i_finishes, i_base));

    assert!(eval_op("T_EQUALS", i_base, i_base));
    assert!(!eval_op("T_EQUALS", i_starts, i_base));

    // T_INTERSECTS and T_DISJOINT are exact complements on all pairs.
    for other in [i_before, i_meets, i_starts, i_finishes, i_overlaps, i_base] {
        let inter = eval_op("T_INTERSECTS", other, i_base);
        let disj = eval_op("T_DISJOINT", other, i_base);
        assert_ne!(inter, disj, "T_INTERSECTS vs T_DISJOINT for {other}");
    }
    assert!(eval_op("T_DISJOINT", i_before, i_base));
    assert!(eval_op("T_INTERSECTS", i_meets, i_base));
}

#[test]
fn cql2_numeric_coercion_arithmetic_and_parse_errors() {
    // Mixed int/float arithmetic and comparisons.
    let f_arith = Cql2Filter::parse("a + b * 2 - 1 = 10", None).unwrap();
    assert!(f_arith.eval_row(&|p| match p {
        "a" => Some(RowValue::Int(3)),
        "b" => Some(RowValue::Int(4)),
        _ => None,
    }));
    assert!(f_arith.eval_row(&|p| match p {
        "a" => Some(RowValue::Float(3.0)),
        "b" => Some(RowValue::Int(4)),
        _ => None,
    }));

    // Integer `div`, `%`, `/`, `^`, and division-by-zero returning Unknown (false).
    let f_div = Cql2Filter::parse("a div b = 3", None).unwrap();
    assert!(f_div.eval_row(&|p| match p {
        "a" => Some(RowValue::Int(10)),
        "b" => Some(RowValue::Int(3)),
        _ => None,
    }));
    assert!(!f_div.eval_row(&|p| match p {
        "a" => Some(RowValue::Int(10)),
        "b" => Some(RowValue::Int(0)),
        _ => None,
    }));

    let f_mod = Cql2Filter::parse("a % b = 1", None).unwrap();
    assert!(f_mod.eval_row(&|p| match p {
        "a" => Some(RowValue::Int(10)),
        "b" => Some(RowValue::Int(3)),
        _ => None,
    }));
    assert!(!f_mod.eval_row(&|p| match p {
        "a" => Some(RowValue::Int(10)),
        "b" => Some(RowValue::Int(0)),
        _ => None,
    }));

    let f_fdiv = Cql2Filter::parse("a / b = 2.5", None).unwrap();
    assert!(f_fdiv.eval_row(&|p| match p {
        "a" => Some(RowValue::Int(5)),
        "b" => Some(RowValue::Int(2)),
        _ => None,
    }));
    // Division by zero yields unknown (not +Inf), so even `> 0` and `<> 2.5` evaluate false.
    let f_fdiv_gt = Cql2Filter::parse("a / b > 0", None).unwrap();
    let f_fdiv_ne = Cql2Filter::parse("a / b <> 2.5", None).unwrap();
    let div_zero_row = |p: &str| match p {
        "a" => Some(RowValue::Float(5.0)),
        "b" => Some(RowValue::Float(0.0)),
        _ => None,
    };
    assert!(!f_fdiv_gt.eval_row(&div_zero_row));
    assert!(!f_fdiv_ne.eval_row(&div_zero_row));

    let f_pow = Cql2Filter::parse("a ^ 3 = 8", None).unwrap();
    assert!(f_pow.eval_row(&|_| Some(RowValue::Int(2))));

    // NaN / Inf row values never match comparisons (even predicates that would be true under plain IEEE).
    let f_gt = Cql2Filter::parse("x > 100", None).unwrap();
    let f_ne = Cql2Filter::parse("x <> 1", None).unwrap();
    assert!(!f_gt.eval_row(&|_| Some(RowValue::Float(f64::INFINITY))));
    assert!(!f_ne.eval_row(&|_| Some(RowValue::Float(f64::NAN))));
    assert!(!f_ne.eval_row(&|_| Some(RowValue::Float(f64::INFINITY))));

    // Flipped literal-on-left comparison in both eval_row and prune_with.
    let f_flipped = Cql2Filter::parse("10 < eo:cloud_cover", None).unwrap();
    assert!(f_flipped.eval_row(&|_| Some(RowValue::Float(15.0))));
    assert!(!f_flipped.eval_row(&|_| Some(RowValue::Float(10.0))));
    assert_eq!(
        f_flipped.prune_with(&|_| Some(ColumnStatSummary {
            bound: Some(PropertyBound::Float(0.0, 10.0)),
            null_count: Some(0),
            num_rows: Some(5),
        })),
        PruneDecision::DefiniteSkip
    );
    assert_eq!(
        f_flipped.prune_with(&|_| Some(ColumnStatSummary {
            bound: Some(PropertyBound::Float(5.0, 20.0)),
            null_count: Some(0),
            num_rows: Some(5),
        })),
        PruneDecision::MaybeMatch
    );

    // Parse error paths: unsupported filter-lang, malformed JSON, auto-detected JSON error.
    assert!(matches!(
        Cql2Filter::parse("a = 1", Some("sql")),
        Err(CatalogError::BadRequest(_))
    ));
    assert!(matches!(
        Cql2Filter::parse("{not valid json", Some("cql2-json")),
        Err(CatalogError::InvalidCql2(_))
    ));
    assert!(matches!(
        Cql2Filter::parse("{not valid json", None),
        Err(CatalogError::InvalidCql2(_))
    ));
    // Auto-detected valid JSON when filter_lang is None.
    let auto_json =
        Cql2Filter::parse(r#"{"op":"=","args":[{"property":"platform"},"s2b"]}"#, None).unwrap();
    assert!(auto_json.eval_row(&|_| Some(RowValue::Str("s2b".into()))));
}

#[test]
fn cql2_date_literal_evaluates_as_full_day_interval() {
    let (before_ns, _) = parse_rfc3339_to_utc_ns("2024-05-31T23:59:59Z").unwrap();
    let (start_ns, _) = parse_rfc3339_to_utc_ns("2024-06-01T00:00:00Z").unwrap();
    let (midday_ns, _) = parse_rfc3339_to_utc_ns("2024-06-01T12:00:00Z").unwrap();
    let (end_ns, _) = parse_rfc3339_to_utc_ns("2024-06-01T23:59:59.999999999Z").unwrap();
    let (after_ns, _) = parse_rfc3339_to_utc_ns("2024-06-02T00:00:00Z").unwrap();

    let eval_at = |f: &Cql2Filter, ns: i128| {
        f.eval_row(&|prop| (prop == "datetime").then_some(RowValue::TimestampNs(ns)))
    };

    let during =
        Cql2Filter::parse("T_DURING(datetime, DATE('2024-06-01'))", Some("cql2-text")).unwrap();
    assert!(!eval_at(&during, before_ns));
    assert!(eval_at(&during, start_ns));
    assert!(eval_at(&during, midday_ns));
    assert!(eval_at(&during, end_ns));
    assert!(!eval_at(&during, after_ns));

    let after =
        Cql2Filter::parse("T_AFTER(datetime, DATE('2024-06-01'))", Some("cql2-text")).unwrap();
    assert!(!eval_at(&after, midday_ns));
    assert!(!eval_at(&after, end_ns));
    assert!(eval_at(&after, after_ns));

    let before =
        Cql2Filter::parse("T_BEFORE(datetime, DATE('2024-06-01'))", Some("cql2-text")).unwrap();
    assert!(eval_at(&before, before_ns));
    assert!(!eval_at(&before, start_ns));
    assert!(!eval_at(&before, midday_ns));
}

#[cfg(feature = "parquet")]
#[test]
fn parquet_timestamp_scaling() {
    assert_eq!(scale_ts_to_ns(1_000, TimeUnit::Millis), 1_000_000_000);
    assert_eq!(scale_ts_to_ns(1_000, TimeUnit::Micros), 1_000_000);
    assert_eq!(scale_ts_to_ns(1_000, TimeUnit::Nanos), 1_000);
}

#[test]
fn is_null_on_boolean_expression_checks_for_unknown() {
    for (lang, expr) in [
        ("cql2-text", "(x = 7) IS NULL"),
        (
            "cql2-json",
            r#"{"op":"isNull","args":[{"op":"=","args":[{"property":"x"},7]}]}"#,
        ),
    ] {
        let filter = Cql2Filter::parse(expr, Some(lang)).unwrap();
        for x in [7, 8] {
            assert!(
                !filter.eval_row(&|_| Some(RowValue::Int(x))),
                "{lang}, x={x}"
            );
        }
        assert!(filter.eval_row(&|_| Some(RowValue::Null)), "{lang}");
        assert!(filter.eval_row(&|_| None), "{lang}");
    }
}

#[test]
fn negative_integer_literal_cannot_round_to_i64_min() {
    let filter = Cql2Filter::parse("x = -9223372036854775808", None).unwrap();
    assert!(filter.eval_row(&|_| Some(RowValue::Int(i64::MIN))));
    for expr in ["x = -9223372036854775809", "x = -18446744073709551616"] {
        assert!(Cql2Filter::parse(expr, None).is_err());
        assert!(cql2_text::to_json(expr).is_err());
    }
}

#[test]
fn nullable_between_matches_sql_expansion_and_never_prunes_a_hit() {
    // Exhaust the truth table, including an unknown on either side of FALSE.
    // CQL2 represents nullable operands as properties, not literal NULLs.
    let between = Cql2Filter::parse("x BETWEEN lo AND hi", None).unwrap();
    let negated = Cql2Filter::parse(
        r#"{"op":"not","args":[{"op":"between","args":[{"property":"x"},{"property":"lo"},{"property":"hi"}]}]}"#,
        Some("cql2-json"),
    ).unwrap();
    let expanded = Cql2Filter::parse("x >= lo AND x <= hi", None).unwrap();
    let values = [None, Some(0), Some(1), Some(2)];
    for x in values {
        for lo in values {
            for hi in values {
                let get = |p: &str| match p {
                    "x" => x,
                    "lo" => lo,
                    "hi" => hi,
                    _ => unreachable!(),
                };
                let row = |p: &str| get(p).map(RowValue::Int);
                let stats = |p: &str| {
                    Some(ColumnStatSummary {
                        bound: get(p).map(|v| PropertyBound::Int(v, v)),
                        null_count: Some(i64::from(get(p).is_none())),
                        num_rows: Some(1),
                    })
                };
                let truth = eval_node_row(&expanded.ast, &row);
                assert_eq!(eval_node_row(&between.ast, &row), truth);
                assert_eq!(eval_node_row(&negated.ast, &row), !truth);
                for filter in [&between, &negated] {
                    if filter.eval_row(&row) {
                        assert_eq!(filter.prune_with(&stats), PruneDecision::MaybeMatch);
                    }
                }
            }
        }
    }
    // Arithmetic on NULL may yield None instead of an explicit Null value.
    for expr in ["x NOT BETWEEN lo + 1 AND 0", "x NOT BETWEEN 2 AND hi + 1"] {
        let filter = Cql2Filter::parse(expr, None).unwrap();
        assert!(filter.eval_row(&|p| (p == "x").then_some(RowValue::Int(1))));
    }
}

#[test]
fn repeated_predicates_use_the_same_element_through_negation_and_nulls() {
    let row = |p: &str| {
        Some(match p {
            "x" => RowValue::Repeated(vec![RowValue::Int(1), RowValue::Null, RowValue::Int(3)]),
            "y" => RowValue::Repeated(vec![RowValue::Int(3)]),
            _ => RowValue::Null,
        })
    };
    for (expr, hit) in [
        ("x = 1 AND x = 3", false),
        ("x = 1 AND y = 3", true),
        ("x = 3 AND y IS NULL", true),
        ("x = y", false),
        ("x IS NULL AND x IS NOT NULL", false),
        ("NOT (x = 1 OR x = 3)", false),
        ("x NOT IN (1, missing)", false),
        ("x IN (missing, 3)", true),
        ("x NOT BETWEEN missing AND 2", true),
    ] {
        assert_eq!(
            Cql2Filter::parse(expr, None).unwrap().eval_row(&row),
            hit,
            "{expr}"
        );
    }
}

#[test]
fn partition_element_counts_cannot_overrule_a_nonnull_range() {
    for null_count in [1, 2] {
        let summary = |_: &str| {
            Some(ColumnStatSummary {
                bound: Some(PropertyBound::Int(1, 1)),
                null_count: Some(null_count),
                num_rows: Some(1),
            })
        };
        for expr in ["x = 1", "x IS NOT NULL", "x BETWEEN 0 AND 1"] {
            let filter = Cql2Filter::parse(expr, None).unwrap();
            assert_eq!(filter.prune_with(&summary), PruneDecision::MaybeMatch);
        }
    }
}

#[test]
fn only_infer_json_when_filter_language_is_absent() {
    let json = r#"  {"op":"=","args":[{"property":"id"},5]}"#;
    let inferred = Cql2Filter::parse(json, None).unwrap();
    let explicit = Cql2Filter::parse(json, Some("cql2-json")).unwrap();
    assert_eq!(inferred.canonical_json(), explicit.canonical_json());
    assert!(Cql2Filter::parse(json, Some("cql2-text")).is_err());
    assert!(Cql2Filter::parse("id = 5", Some("cql2-json")).is_err());
    assert!(Cql2Filter::parse("id = 5", Some("cql2-text")).is_ok());
}

#[test]
fn timestamp_literals_validate_calendar_and_clock_in_both_languages() {
    let check = |ts: &str, valid: bool| {
        let text = format!("d = TIMESTAMP('{ts}')");
        let json =
            serde_json::json!({"op":"=", "args":[{"property":"d"},{"timestamp":ts}]}).to_string();
        for (expr, lang) in [(text, "cql2-text"), (json, "cql2-json")] {
            let result = Cql2Filter::parse(&expr, Some(lang));
            if valid {
                let filter = result.unwrap();
                let (ns, _) = parse_rfc3339_to_utc_ns(ts).unwrap();
                assert!(
                    filter.eval_row(&|_| Some(RowValue::TimestampNs(ns))),
                    "{expr}"
                );
            } else {
                assert!(
                    matches!(result, Err(CatalogError::InvalidCql2(_))),
                    "{expr}"
                );
            }
        }
    };
    for zone in ["Z", "+00:00"] {
        for date in [
            "2023-02-29",
            "1900-02-29",
            "2023-04-31",
            "2023-13-01",
            "2023-01-00",
        ] {
            check(&format!("{date}T00:00:00{zone}"), false);
        }
        for date in ["2024-02-29", "2000-02-29"] {
            check(&format!("{date}T00:00:00{zone}"), true);
        }
        for time in ["24:00:00", "00:60:00", "00:00:61", "23:59:61.5"] {
            check(&format!("2024-02-29T{time}{zone}"), false);
        }
    }
    // IS NULL accepts arbitrary operands, so validation must happen at the literal.
    for expr in [
        "TIMESTAMP('2023-02-29T00:00:00Z') IS NULL",
        "INTERVAL('2023-02-29T00:00:00Z','..') IS NULL",
    ] {
        assert!(
            matches!(
                Cql2Filter::parse(expr, None),
                Err(CatalogError::InvalidCql2(_))
            ),
            "{expr}"
        );
    }
    for zone in ["+24:00", "-00:60"] {
        check(&format!("2024-02-29T00:00:00{zone}"), false);
    }
}

#[test]
fn accenti_canonical_equivalence() {
    use unicode_normalization::UnicodeNormalization;
    for (input, expected) in [
        ("ḃ", "b"),
        ("b\u{307}", "b"),
        ("ệ", "e"),
        ("ớ", "o"),
        ("e\u{323}\u{302}", "e"),
        ("ÉČǧΆЁ", "ECgΑЕ"),
        ("ØđŁı", "OdLi"),
        ("x\u{1ab0}\u{fe20}", "x"),
    ] {
        let expr = format!("ACCENTI('{input}') = '{expected}'");
        assert!(
            Cql2Filter::parse(&expr, None).unwrap().eval_row(&|_| None),
            "{expr}"
        );
    }
    for c in ('\u{c0}'..='\u{24f}')
        .chain('\u{370}'..='\u{52f}')
        .chain('\u{1e00}'..='\u{1fff}')
    {
        let s = c.to_string();
        let nfd = s.nfd().collect::<String>();
        assert_eq!(fold_accents(&s), fold_accents(&nfd), "U+{:04X}", c as u32);
    }
}

#[test]
fn accenti_preserves_hangul_syllables() {
    for expr in [
        "ACCENTI('서울') = '서울'",
        "ACCENTI('서울') LIKE '서_'",
        "ACCENTI('\u{1109}\u{1165}\u{110b}\u{116e}\u{11af}') = ACCENTI('서울')",
    ] {
        assert!(
            Cql2Filter::parse(expr, None).unwrap().eval_row(&|_| None),
            "{expr}"
        );
    }
}

#[test]
fn accenti_preserves_kana_dakuten() {
    assert!(
        Cql2Filter::parse("ACCENTI('が') = 'が'", None)
            .unwrap()
            .eval_row(&|_| None)
    );
}

#[test]
fn like_folds_only_the_wrapped_operand_3345() {
    for (expr, value, expected) in [
        ("ACCENTI(s) LIKE 'é'", "é", false),
        ("ACCENTI(s) LIKE 'e'", "é", true),
        ("s LIKE ACCENTI('é')", "e", true),
        ("s LIKE ACCENTI('é')", "é", false),
        ("CASEI(s) LIKE 'ABC'", "abc", false),
        ("CASEI(s) LIKE 'abc'", "abc", true),
        ("s LIKE CASEI('ABC')", "abc", true),
        ("s LIKE CASEI('ABC')", "ABC", false),
        ("CASEI(s) LIKE CASEI('ABC')", "abc", true),
        ("CASEI(ACCENTI(s)) LIKE CASEI(ACCENTI('É%'))", "éa", true),
        ("ACCENTI(CASEI(s)) LIKE ACCENTI(CASEI('É%'))", "éa", true),
        ("CASEI(s) LIKE ACCENTI('É')", "É", false),
    ] {
        let f = Cql2Filter::parse(expr, None).unwrap();
        assert_eq!(
            f.eval_row(&|_| Some(RowValue::Str(value.into()))),
            expected,
            "{expr} on '{value}'"
        );
    }
}
