//! HTTP E2E integration tests for GitHub issues #1186 and #1187:
//! - #1186: GeoParquet mosaics reject unsupported CQL2 spatial (`S_*`), array (`A_*`),
//!   and unknown function operators with HTTP 400 naming the operator; camelCase temporal
//!   operators (`t_metBy`, `t_startedBy`, `t_finishedBy`, `t_overlappedBy`) match identically
//!   in CQL2-Text and CQL2-JSON.
//! - #1187: `NOT` over temporal operators excludes null datetimes (SQL 3-valued logic),
//!   `LIKE %` matches across literal `%` signs while `\%` matches literal `%`, and `ACCENTI`
//!   folds diacritics while preserving letter case (distinct from `CASEI`).

use crate::common;
use std::sync::Arc;

use cogzilla_catalog::parquet_fixture::{
    FixtureColumnOrders, FixtureSchema, FixtureValues, LevelEncoder, ParquetFixtureBuilder,
    encode_bit_packed_bits, stac_geo_json, union_bbox,
};
use cogzilla_rt::text::percent_encode_component as percent_encode;
use common::{MockHttpRangeServer, get, get_ok_json, post_json, run_on_large_stack};
use hyper::StatusCode;
use parqour::{CompressionCodec, PhysicalType, Repetition};
use serde_json::{Value, json};

struct Cql2TestRow<'a> {
    id: &'a str,
    bbox: [f64; 4],
    datetime: Option<&'a str>,
    start_datetime: Option<&'a str>,
    end_datetime: Option<&'a str>,
    cloud_cover: f64,
    platform: &'a str,
    title: &'a str,
    visual_href: &'a str,
}

fn build_cql2_test_geoparquet(rows: &[Cql2TestRow<'_>]) -> Vec<u8> {
    let mut fb = ParquetFixtureBuilder::new();
    let rg_start = fb.len();
    let mut cols = Vec::new();
    let boxes: Vec<_> = rows.iter().map(|r| r.bbox).collect();
    fb.push_bbox_columns(&mut cols, CompressionCodec::Zstd, &boxes);
    let assets: Vec<String> = rows
        .iter()
        .map(|r| {
            json!({ "visual": { "href": r.visual_href, "type": "image/tiff; application=geotiff" } })
                .to_string()
        })
        .collect();
    let optional = Some(encode_bit_packed_bits as LevelEncoder);
    for (name, values, levels) in [
        ("id", FixtureValues::strs(rows.iter().map(|r| r.id)), None),
        (
            "datetime",
            FixtureValues::opt_strs(rows.iter().map(|r| r.datetime)),
            optional,
        ),
        (
            "start_datetime",
            FixtureValues::opt_strs(rows.iter().map(|r| r.start_datetime)),
            optional,
        ),
        (
            "end_datetime",
            FixtureValues::opt_strs(rows.iter().map(|r| r.end_datetime)),
            optional,
        ),
        (
            "eo:cloud_cover",
            FixtureValues::f64s(rows.iter().map(|r| r.cloud_cover)),
            None,
        ),
        (
            "platform",
            FixtureValues::strs(rows.iter().map(|r| r.platform)),
            None,
        ),
        (
            "title",
            FixtureValues::strs(rows.iter().map(|r| r.title)),
            None,
        ),
        (
            "assets",
            FixtureValues::strs(assets.iter().map(String::as_str)),
            None,
        ),
    ] {
        fb.push_column(&mut cols, CompressionCodec::Zstd, &[name], &values, levels);
    }
    fb.push_row_group(rg_start, rows.len() as i64, 256, cols);
    fb.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 9),
        FixtureSchema::group("bbox", Repetition::Required, 4),
        FixtureSchema::leaf("xmin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("xmax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("id", PhysicalType::ByteArray, Repetition::Required),
        FixtureSchema::leaf("datetime", PhysicalType::ByteArray, Repetition::Optional),
        FixtureSchema::leaf(
            "start_datetime",
            PhysicalType::ByteArray,
            Repetition::Optional,
        ),
        FixtureSchema::leaf(
            "end_datetime",
            PhysicalType::ByteArray,
            Repetition::Optional,
        ),
        FixtureSchema::leaf("eo:cloud_cover", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("platform", PhysicalType::ByteArray, Repetition::Required),
        FixtureSchema::leaf("title", PhysicalType::ByteArray, Repetition::Required),
        FixtureSchema::leaf("assets", PhysicalType::ByteArray, Repetition::Required),
    ]);
    fb.add_kv("geo", stac_geo_json(union_bbox(boxes)));
    fb.set_column_orders(FixtureColumnOrders::TypeDefined(12));
    fb.finish().0
}

fn extract_matched_ids(body: &Value) -> Vec<String> {
    let mut ids: Vec<String> = body
        .as_array()
        .expect("assets response should be a JSON array")
        .iter()
        .map(|entry| {
            let href = entry
                .as_str()
                .or_else(|| entry.get("uri").and_then(Value::as_str))
                .or_else(|| entry.get("href").and_then(Value::as_str))
                .expect("asset entry should contain href/uri");
            href.rsplit('/')
                .next()
                .unwrap()
                .trim_end_matches(".tif")
                .to_string()
        })
        .collect();
    ids.sort();
    ids
}

#[test]
fn geoparquet_cql2_ops_and_semantics_1186_1187() {
    run_on_large_stack(geoparquet_cql2_ops_and_semantics_1186_1187_impl());
}

async fn geoparquet_cql2_ops_and_semantics_1186_1187_impl() {
    let srv = MockHttpRangeServer::start().await;
    let scene_bbox = [0.0, 0.0, 10.0, 10.0];

    let rows = vec![
        Cql2TestRow {
            id: "i1",
            bbox: scene_bbox,
            datetime: Some("2024-06-01T00:00:00Z"),
            start_datetime: None,
            end_datetime: None,
            cloud_cover: 10.0,
            platform: "sentinel-2a",
            title: "100% cloud free",
            visual_href: "https://cdn.example/i1.tif",
        },
        Cql2TestRow {
            id: "i2",
            bbox: scene_bbox,
            datetime: Some("2024-07-15T00:00:00Z"),
            start_datetime: None,
            end_datetime: None,
            cloud_cover: 15.0,
            platform: "sentinel-2b",
            title: "100x cloud",
            visual_href: "https://cdn.example/i2.tif",
        },
        Cql2TestRow {
            id: "i3",
            bbox: scene_bbox,
            datetime: Some("2024-08-01T00:00:00Z"),
            start_datetime: None,
            end_datetime: None,
            cloud_cover: 35.0,
            platform: "landsat-8",
            title: "Café",
            visual_href: "https://cdn.example/i3.tif",
        },
        Cql2TestRow {
            id: "i4",
            bbox: scene_bbox,
            datetime: None,
            start_datetime: Some("2024-05-01T00:00:00Z"),
            end_datetime: Some("2024-09-01T00:00:00Z"),
            cloud_cover: 50.0,
            platform: "landsat-9",
            title: "CAFE",
            visual_href: "https://cdn.example/i4.tif",
        },
        Cql2TestRow {
            id: "i5",
            bbox: scene_bbox,
            datetime: Some("2024-09-01T00:00:00Z"),
            start_datetime: None,
            end_datetime: None,
            cloud_cover: 60.0,
            platform: "sentinel-2a",
            title: "cafe",
            visual_href: "https://cdn.example/i5.tif",
        },
        Cql2TestRow {
            id: "i6",
            bbox: scene_bbox,
            datetime: Some("2024-10-01T00:00:00Z"),
            start_datetime: None,
            end_datetime: None,
            cloud_cover: 80.0,
            platform: "sentinel-2b",
            title: "café",
            visual_href: "https://cdn.example/i6.tif",
        },
    ];

    let pfile = build_cql2_test_geoparquet(&rows);
    let cat_url = srv
        .put("/cql2_1186_1187.parquet", pfile, "\"gp-cql2\"")
        .await;

    let engine = Arc::new(cogzilla_server::TileEngine::new(8 * 1024 * 1024));
    let (st, reg) = Box::pin(post_json(
        &engine,
        "/mosaic/register",
        &json!({
            "name": "gp_cql2",
            "geoparquet_url": cat_url,
            "assets": ["visual"],
        }),
    ))
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(reg["scenes"], 6);

    let query_uri = |filter: &str, lang: &str| {
        format!(
            "/mosaic/gp_cql2/bbox/1,1,9,9/assets?filter={}&filter-lang={lang}",
            percent_encode(filter)
        )
    };

    // Control: eo:cloud_cover <= 20 in text and JSON
    for (expr, lang) in [
        ("eo:cloud_cover <= 20", "cql2-text"),
        (
            r#"{"op":"<=","args":[{"property":"eo:cloud_cover"},20]}"#,
            "cql2-json",
        ),
    ] {
        let body = Box::pin(get_ok_json(&engine, &query_uri(expr, lang))).await;
        assert_eq!(
            extract_matched_ids(&body),
            vec!["i1", "i2"],
            "control {lang}"
        );
    }

    // -------------------------------------------------------------------------
    // Issue #1186: unsupported spatial, array, and unknown operators -> HTTP 400
    // naming the operator.
    // -------------------------------------------------------------------------
    let rejected_cases: &[(&str, &str, &str)] = &[
        (
            "S_INTERSECTS(geometry, POLYGON((0 0, 10 0, 10 10, 0 10, 0 0)))",
            "cql2-text",
            "s_intersects",
        ),
        (
            r#"{"op":"s_intersects","args":[{"property":"geometry"},{"type":"Polygon","coordinates":[[[0,0],[10,0],[10,10],[0,10],[0,0]]]}]}"#,
            "cql2-json",
            "s_intersects",
        ),
        (
            "NOT S_INTERSECTS(geometry, POLYGON((50 50, 51 50, 51 51, 50 51, 50 50)))",
            "cql2-text",
            "s_intersects",
        ),
        (
            "S_INTERSECTS(geometry, POLYGON((0 0, 10 0, 10 10, 0 10, 0 0))) OR eo:cloud_cover <= 20",
            "cql2-text",
            "s_intersects",
        ),
        ("A_CONTAINS(keywords, ('a'))", "cql2-text", "a_contains"),
        ("frobnicate(platform) = 'x'", "cql2-text", "frobnicate"),
        (
            r#"{"op":"frobnicate","args":[{"property":"platform"}]}"#,
            "cql2-json",
            "frobnicate",
        ),
    ];

    for &(expr, lang, expected_op) in rejected_cases {
        let resp = Box::pin(get(&engine, &query_uri(expr, lang))).await;
        let text = String::from_utf8_lossy(&resp.body);
        assert_eq!(
            resp.status,
            StatusCode::BAD_REQUEST,
            "expected 400 for {lang}: {expr}, got {} ({text})",
            resp.status,
        );
        assert!(
            text.contains(expected_op),
            "400 body for {expr} must name '{expected_op}', got: {text}"
        );
    }

    // -------------------------------------------------------------------------
    // Issue #1186: camelCase temporal operators match identically in JSON & text
    // -------------------------------------------------------------------------
    let metby_text = "T_METBY(datetime, INTERVAL('2024-05-01T00:00:00Z', '2024-06-01T00:00:00Z'))";
    let metby_json = r#"{"op":"t_metBy","args":[{"property":"datetime"},{"interval":["2024-05-01T00:00:00Z","2024-06-01T00:00:00Z"]}]}"#;
    let body_text = Box::pin(get_ok_json(&engine, &query_uri(metby_text, "cql2-text"))).await;
    let body_json = Box::pin(get_ok_json(&engine, &query_uri(metby_json, "cql2-json"))).await;
    assert_eq!(extract_matched_ids(&body_text), vec!["i1"], "T_METBY text");
    assert_eq!(extract_matched_ids(&body_json), vec!["i1"], "t_metBy json");

    for (text_op, json_op) in [
        ("T_STARTEDBY", "t_startedBy"),
        ("T_FINISHEDBY", "t_finishedBy"),
        ("T_OVERLAPPEDBY", "t_overlappedBy"),
    ] {
        let t_expr = format!(
            "{text_op}(INTERVAL('2024-06-01T00:00:00Z', '2024-08-01T00:00:00Z'), INTERVAL('2024-06-01T00:00:00Z', '2024-07-01T00:00:00Z'))"
        );
        let j_expr = format!(
            r#"{{"op":"{json_op}","args":[{{"interval":["2024-06-01T00:00:00Z","2024-08-01T00:00:00Z"]}},{{"interval":["2024-06-01T00:00:00Z","2024-07-01T00:00:00Z"]}}]}}"#
        );
        let bt = Box::pin(get_ok_json(&engine, &query_uri(&t_expr, "cql2-text"))).await;
        let bj = Box::pin(get_ok_json(&engine, &query_uri(&j_expr, "cql2-json"))).await;
        assert_eq!(
            extract_matched_ids(&bt),
            extract_matched_ids(&bj),
            "{text_op} vs {json_op} mismatch"
        );
    }

    // -------------------------------------------------------------------------
    // Issue #1187 (1): NOT over temporal operators excludes null datetime (i4)
    // -------------------------------------------------------------------------
    let after_body = Box::pin(get_ok_json(
        &engine,
        &query_uri(
            "T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
            "cql2-text",
        ),
    ))
    .await;
    assert_eq!(
        extract_matched_ids(&after_body),
        vec!["i2", "i3", "i5", "i6"]
    );

    for (expr, lang) in [
        (
            "NOT T_AFTER(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
            "cql2-text",
        ),
        (
            r#"{"op":"not","args":[{"op":"t_after","args":[{"property":"datetime"},{"timestamp":"2024-07-01T00:00:00Z"}]}]}"#,
            "cql2-json",
        ),
        (
            "NOT datetime > TIMESTAMP('2024-07-01T00:00:00Z')",
            "cql2-text",
        ),
    ] {
        let body = Box::pin(get_ok_json(&engine, &query_uri(expr, lang))).await;
        assert_eq!(
            extract_matched_ids(&body),
            vec!["i1"],
            "NOT temporal/cmp must exclude null i4 for {lang}: {expr}"
        );
    }

    let not_before_body = Box::pin(get_ok_json(
        &engine,
        &query_uri(
            "NOT T_BEFORE(datetime, TIMESTAMP('2024-07-01T00:00:00Z'))",
            "cql2-text",
        ),
    ))
    .await;
    assert_eq!(
        extract_matched_ids(&not_before_body),
        vec!["i2", "i3", "i5", "i6"],
        "NOT T_BEFORE must exclude null i4"
    );

    // -------------------------------------------------------------------------
    // Issue #1187 (2): LIKE % matches across literal '%' while '\%' is literal
    // -------------------------------------------------------------------------
    for (expr, lang) in [
        ("title LIKE '100%'", "cql2-text"),
        (
            r#"{"op":"like","args":[{"property":"title"},"100%"]}"#,
            "cql2-json",
        ),
    ] {
        let body = Box::pin(get_ok_json(&engine, &query_uri(expr, lang))).await;
        assert_eq!(
            extract_matched_ids(&body),
            vec!["i1", "i2"],
            "LIKE '100%' must match both '100% cloud free' and '100x cloud' ({lang})"
        );
    }

    for (expr, lang) in [
        (r"title LIKE '100\% %'", "cql2-text"),
        (
            r#"{"op":"like","args":[{"property":"title"},"100\\% %"]}"#,
            "cql2-json",
        ),
    ] {
        let body = Box::pin(get_ok_json(&engine, &query_uri(expr, lang))).await;
        assert_eq!(
            extract_matched_ids(&body),
            vec!["i1"],
            "escaped LIKE '100\\% %' must match only '100% cloud free' ({lang})"
        );
    }

    // -------------------------------------------------------------------------
    // Issue #1187 (3): ACCENTI folds diacritics only (leaves case alone);
    // CASEI folds case only; CASEI(ACCENTI(...)) folds both.
    // -------------------------------------------------------------------------
    for (expr, lang, expected) in [
        (
            "ACCENTI(title) = ACCENTI('cafe')",
            "cql2-text",
            vec!["i5", "i6"],
        ),
        (
            r#"{"op":"=","args":[{"op":"accenti","args":[{"property":"title"}]},{"op":"accenti","args":["cafe"]}]}"#,
            "cql2-json",
            vec!["i5", "i6"],
        ),
        ("ACCENTI(title) = ACCENTI('Cafe')", "cql2-text", vec!["i3"]),
        (
            "CASEI(title) = CASEI('cafe')",
            "cql2-text",
            vec!["i4", "i5"],
        ),
        (
            "CASEI(ACCENTI(title)) = CASEI(ACCENTI('cafe'))",
            "cql2-text",
            vec!["i3", "i4", "i5", "i6"],
        ),
    ] {
        let body = Box::pin(get_ok_json(&engine, &query_uri(expr, lang))).await;
        assert_eq!(
            extract_matched_ids(&body),
            expected,
            "ACCENTI/CASEI mismatch for {lang}: {expr}"
        );
    }
}
