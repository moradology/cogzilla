use super::*;
use http_body_util::BodyExt;
use serde_json::json;

async fn read_body_string(resp: Resp) -> String {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn unit_square_feature(id: &str) -> serde_json::Value {
    json!({
        "type": "Feature",
        "id": id,
        "properties": { "name": id },
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
        }
    })
}

#[tokio::test]
async fn format_statistics_response_handles_geojson_ndjson_geometry_and_x_assets() {
    let fc = json!({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "id": "z1",
            "properties": { "name": "zone-1", "statistics": { "b1": { "mean": 42.0 } } },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]]
            }
        }]
    });

    let assets = vec![
        "s3://bucket/a.tif".to_string(),
        "s3://bucket/b.tif".to_string(),
    ];
    let resp = format_statistics_response(fc.clone(), false, false, Some(&assets));
    assert_eq!(resp.headers()[CONTENT_TYPE], "application/geo+json");
    assert_eq!(resp.headers()[ACCESS_CONTROL_ALLOW_ORIGIN], "*");
    assert_eq!(
        resp.headers().get("x-assets").and_then(|v| v.to_str().ok()),
        Some("s3://bucket/a.tif,s3://bucket/b.tif")
    );
    let parsed: serde_json::Value = serde_json::from_str(&read_body_string(resp).await).unwrap();
    assert!(parsed["features"][0]["geometry"].is_null());

    let ndjson_resp = format_statistics_response(fc, true, true, None);
    assert_eq!(ndjson_resp.headers()[CONTENT_TYPE], "application/x-ndjson");
    assert!(ndjson_resp.headers().get("x-assets").is_none());
    let body = read_body_string(ndjson_resp).await;
    let lines: Vec<&str> = body.lines().collect();
    assert_eq!(lines.len(), 1);
    let row: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(row["id"], "z1");
    assert_eq!(row["statistics"]["b1"]["mean"], 42.0);
    assert_eq!(row["geometry"]["type"], "Polygon");
}

#[tokio::test]
async fn dispatch_geojson_stats_single_feature_and_invalid_json() {
    let err = dispatch_geojson_stats(
        b"{not-json",
        None,
        true,
        false,
        false,
        Arc::new(|_, _| async { Ok((json!({}), vec![])) }),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(msg) if msg.contains("invalid GeoJSON")));

    let body = serde_json::to_vec(&unit_square_feature("f1")).unwrap();
    let resp = dispatch_geojson_stats(
        &body,
        None,
        false,
        false,
        true,
        Arc::new(|_mask, bbox| async move {
            assert_eq!(bbox, [0.0, 0.0, 1.0, 1.0]);
            Ok((
                json!({"b1": {"min": 1.0, "max": 5.0}}),
                vec!["s3://b/one.tif".into()],
            ))
        }),
    )
    .await
    .unwrap();

    assert_eq!(resp.headers()[CONTENT_TYPE], "application/geo+json");
    assert_eq!(
        resp.headers().get("x-assets").and_then(|v| v.to_str().ok()),
        Some("s3://b/one.tif")
    );
    let parsed: serde_json::Value = serde_json::from_str(&read_body_string(resp).await).unwrap();
    assert!(parsed["geometry"].is_null());
    assert_eq!(parsed["properties"]["statistics"]["b1"]["max"], 5.0);
}

#[tokio::test]
async fn dispatch_geojson_stats_feature_collection_ndjson_and_error_propagation() {
    let fc = json!({
        "type": "FeatureCollection",
        "features": [unit_square_feature("a"), unit_square_feature("b")]
    });
    let body = serde_json::to_vec(&fc).unwrap();

    let resp = dispatch_geojson_stats(
        &body,
        Some(&CrsModel::WGS84),
        true,
        true,
        true,
        Arc::new(|_mask, _bbox| async {
            Ok((
                json!({"b1": {"mean": 3.5}}),
                vec!["s3://b/shared.tif".into(), "s3://b/extra.tif".into()],
            ))
        }),
    )
    .await
    .unwrap();

    assert_eq!(resp.headers()[CONTENT_TYPE], "application/x-ndjson");
    assert_eq!(
        resp.headers().get("x-assets").and_then(|v| v.to_str().ok()),
        Some("s3://b/shared.tif,s3://b/extra.tif")
    );
    let text = read_body_string(resp).await;
    let rows: Vec<serde_json::Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["statistics"]["b1"]["mean"], 3.5);
    assert_eq!(rows[1]["statistics"]["b1"]["mean"], 3.5);

    // Compute callback error propagates cleanly
    let err = dispatch_geojson_stats(
        &body,
        None,
        true,
        false,
        false,
        Arc::new(|_, _| async { Err(TilerError::BadRequest("boom".into())) }),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(msg) if msg.contains("boom")));
}

#[test]
fn reexported_ndjson_and_zones_url_guards_work() {
    assert!(wants_ndjson(Some("application/x-ndjson"), None));
    assert!(wants_ndjson(
        Some("text/plain, application/ndjson; charset=utf-8"),
        None
    ));
    assert!(wants_ndjson(None, Some("NDJSON")));
    assert!(!wants_ndjson(Some("application/geo+json"), Some("geojson")));

    assert!(reject_zones_url_with_body(None, b"{}").is_ok());
    assert!(reject_zones_url_with_body(Some("s3://b/z.fgb"), b"").is_ok());
    assert!(reject_zones_url_with_body(Some("s3://b/z.fgb"), b"{}").is_err());
}

#[test]
fn statistics_accept_quality_prefers_acceptable_formats() {
    for q in ["0", "0.0", "0.000", "1.001", "0.0001", "-1", "NaN"] {
        let h = format!("application/geo+json, application/x-ndjson;q={q}");
        assert!(!wants_ndjson(Some(&h), None), "{h}");
    }
    for (h, ndjson) in [
        (
            "application/x-ndjson;q=0.3, application/geo+json;q=0.4",
            false,
        ),
        (
            "application/geo+json;q=0.099, APPLICATION/NDJSON; charset=utf-8; Q=0.1",
            true,
        ),
        ("application/json, application/x-ndjson;q=0.1", false),
        ("application/x-ndjson;q=0, */*", false),
        ("application/ndjson;q=0.000", false),
        ("application/ndjson;q=0.001", true),
        (
            "application/x-ndjson;q=1.000, application/geo+json;q=0.999",
            true,
        ),
        ("application/x-ndjson;q=0.2, application/*;q=0.9", false),
        ("application/geo+json;q=0, application/*", true),
        ("application/geo+json, application/ndjson", true),
        ("*/*", false),
    ] {
        assert_eq!(wants_ndjson(Some(h), None), ndjson, "{h}");
    }
}

#[tokio::test]
async fn zones_statistics_response_attaches_failed_assets_and_ndjson_no_store() {
    use bytes::Bytes;
    use futures_util::stream;
    use http_body_util::BodyExt;
    use hyper::header::{CACHE_CONTROL, VARY};

    // 1. Buffered GeoJSON with partial failures must receive X-Failed-Assets, Vary: Accept, and Cache-Control: no-store.
    let sink = FailedAssetSink::default();
    sink.extend(vec!["https://example.com/bad_first.tif".into()]);
    sink.extend(vec!["https://example.com/bad_last.tif".into()]);
    let mut partial_geo = finalize_zones_statistics_response(
        core_zones::ZonesStatsOutput::GeoJson {
            body: Bytes::from_static(br#"{"type":"FeatureCollection","features":[]}"#),
            x_assets: vec!["https://example.com/good.tif".into()],
        },
        Some(&sink),
    );
    sink.attach(&mut partial_geo);
    assert_eq!(
        partial_geo
            .headers()
            .get(CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-store"),
        "partial buffered zones_url GeoJSON must be marked no-store"
    );
    assert_eq!(
        partial_geo
            .headers()
            .get(VARY)
            .and_then(|v| v.to_str().ok()),
        Some("Accept")
    );
    assert!(
        partial_geo.headers().get("x-failed-assets").is_some(),
        "partial buffered zones_url GeoJSON must expose X-Failed-Assets"
    );

    // 2. Complete buffered GeoJSON with empty sink must NOT be marked no-store, and still varies on Accept.
    let empty_sink = FailedAssetSink::default();
    let mut complete_geo = finalize_zones_statistics_response(
        core_zones::ZonesStatsOutput::GeoJson {
            body: Bytes::from_static(br#"{"type":"FeatureCollection","features":[]}"#),
            x_assets: vec!["https://example.com/good.tif".into()],
        },
        Some(&empty_sink),
    );
    empty_sink.attach(&mut complete_geo);
    assert!(complete_geo.headers().get(CACHE_CONTROL).is_none());
    assert!(complete_geo.headers().get("x-failed-assets").is_none());
    assert_eq!(
        complete_geo
            .headers()
            .get(VARY)
            .and_then(|v| v.to_str().ok()),
        Some("Accept")
    );

    // 3. Potentially partial NDJSON stream must declare Cache-Control: no-store BEFORE headers are sent,
    //    mark its StreamBody ignore_rtt, and surface late failures after headers as a terminal stream error.
    let late_sink = FailedAssetSink::default();
    let late_sink_in_stream = late_sink.clone();
    let batches = stream::iter(vec![0u8, 1u8]).map(move |batch_idx| {
        if batch_idx == 1 {
            late_sink_in_stream.extend(vec!["https://example.com/late_fail.tif".into()]);
        }
        Ok::<_, std::io::Error>(Bytes::from(format!("{{\"batch\":{batch_idx}}}\n")))
    });
    use futures_util::StreamExt;
    let ndjson_partial = finalize_zones_statistics_response(
        core_zones::ZonesStatsOutput::NdjsonStream {
            stream: Box::pin(batches),
            x_assets: vec!["https://example.com/good.tif".into()],
        },
        Some(&late_sink),
    );
    assert_eq!(
        ndjson_partial
            .headers()
            .get(CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("no-store"),
        "potentially partial NDJSON stream must declare no-store upfront"
    );
    match ndjson_partial.body() {
        RespBody::Stream(sb) => assert!(sb.ignore_rtt, "NDJSON stream must ignore AIMD RTT"),
        RespBody::Full(_) => panic!("expected streaming NDJSON body"),
    }
    let collect_err = ndjson_partial
        .into_body()
        .collect()
        .await
        .expect_err("late asset failure after headers must terminate NDJSON stream with error");
    assert!(
        collect_err
            .to_string()
            .contains("failed asset(s) skipped after headers"),
        "unexpected late-failure error: {collect_err}"
    );
}
