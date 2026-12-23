use super::*;

#[tokio::test]
async fn load_mosaicjson_revalidates_local_file_on_inplace_modification() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "cogzilla-mj-reval-{}-{nanos}.json",
        std::process::id()
    ));
    let uri = path.to_str().unwrap();

    let v1 = serde_json::json!({
        "mosaicjson": "0.0.2",
        "version": "1.0.0",
        "minzoom": 0,
        "maxzoom": 4,
        "quadkey_zoom": 0,
        "bounds": [-180.0, -85.0, 180.0, 85.0],
        "tiles": { "": ["scene_a.tif"] }
    });
    std::fs::write(&path, v1.to_string()).unwrap();

    let engine = TileEngine::new(1024 * 1024);
    let cat1 = load_mosaicjson(&engine, uri).await.unwrap();
    assert_eq!(cat1.maxzoom, 4);
    let hash1 = engine
        .mosaicjson_source_hash(uri)
        .expect("hash recorded on load");

    // Modify the local MosaicJSON in-place with updated maxzoom and tile list.
    let v2 = serde_json::json!({
        "mosaicjson": "0.0.2",
        "version": "2.0.0-updated",
        "minzoom": 0,
        "maxzoom": 8,
        "quadkey_zoom": 0,
        "bounds": [-180.0, -85.0, 180.0, 85.0],
        "tiles": { "": ["scene_b_updated.tif", "scene_c_updated.tif"] }
    });
    std::fs::write(&path, v2.to_string()).unwrap();

    // Reload without clearing mosaicjson_cache; revalidation must pick up v2.
    let cat2 = load_mosaicjson(&engine, uri).await.unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(cat2.maxzoom, 8);
    assert_eq!(cat2.doc_version, "2.0.0-updated");
    let hash2 = engine
        .mosaicjson_source_hash(uri)
        .expect("hash updated on reload");
    assert_ne!(
        hash1, hash2,
        "content hash must change when MosaicJSON changes"
    );
}

#[test]
fn web_mercator_buffered_3857_bbox_zero_and_positive_buffer() {
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(TileCoord::new(3, 2, 5)).to_array();
    let exact = web_mercator_buffered_3857_bbox(3, 2, 5, 0.0, 256);
    assert_eq!(exact, [min_x, min_y, max_x, max_y]);

    let buffered = web_mercator_buffered_3857_bbox(3, 2, 5, 16.0, 256);
    let pad_x = (max_x - min_x) * (16.0 / 256.0);
    let pad_y = (max_y - min_y) * (16.0 / 256.0);
    assert!((buffered[0] - (min_x - pad_x)).abs() < 1e-6);
    assert!((buffered[1] - (min_y - pad_y)).abs() < 1e-6);
    assert!((buffered[2] - (max_x + pad_x)).abs() < 1e-6);
    assert!((buffered[3] - (max_y + pad_y)).abs() < 1e-6);
}

#[test]
fn build_tile_geobox_handles_integer_fractional_named_tms_and_oob() {
    let wm = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();

    let p0 = build_tile_geobox(wm, "WebMercatorQuad", 2, 1, 1, 256, 0.0).unwrap();
    assert_eq!((p0.buffer_px, p0.out_dim, p0.geobox.width), (0, 256, 256));
    assert_eq!(
        p0.out_bbox,
        web_mercator_buffered_3857_bbox(2, 1, 1, 0.0, 256)
    );

    let p_int = build_tile_geobox(wm, "WebMercatorQuad", 2, 1, 1, 256, 8.0).unwrap();
    assert_eq!(
        (p_int.buffer_px, p_int.out_dim, p_int.geobox.width),
        (8, 272, 256)
    );

    let p_frac = build_tile_geobox(wm, "WebMercatorQuad", 2, 1, 1, 256, 0.5).unwrap();
    assert_eq!(
        (p_frac.buffer_px, p_frac.out_dim, p_frac.geobox.width),
        (0, 257, 257)
    );
    let expected_frac = web_mercator_buffered_3857_bbox(2, 1, 1, 0.5, 256);
    for i in 0..4 {
        assert!((p_frac.out_bbox[i] - expected_frac[i]).abs() < 1e-5);
    }

    // Named TMS preserves EPSG on fractional buffers and rejects OOB with NotFound.
    let crs84 = cogzilla_tms::lookup_tms("WorldCRS84Quad").unwrap();
    let p_crs84 = build_tile_geobox(crs84, "WorldCRS84Quad", 0, 0, 0, 256, 0.5).unwrap();
    assert_eq!(p_crs84.geobox.epsg, Some(crs84.epsg));
    let err = build_tile_geobox(crs84, "WorldCRS84Quad", 0, 99, 0, 256, 0.0)
        .err()
        .unwrap();
    assert!(matches!(err, TilerError::OutOfBounds(_)));
    let err_frac = build_tile_geobox(crs84, "WorldCRS84Quad", 0, 99, 0, 256, 0.5)
        .err()
        .unwrap();
    assert!(matches!(err_frac, TilerError::OutOfBounds(_)));

    // Internal algorithm halo may push total margin past the 256px user buffer cap.
    let margin = cogzilla_tiler::HalfPixels::from_f64(256.0)
        .unwrap()
        .checked_add_pixels(2)
        .unwrap();
    let p_halo = build_tile_geobox_with_margin(wm, "WebMercatorQuad", 2, 1, 1, 256, margin)
        .expect("max user buffer + internal halo must succeed");
    assert_eq!((p_halo.buffer_px, p_halo.out_dim), (258, 772));
    let err_user_cap = build_tile_geobox(wm, "WebMercatorQuad", 2, 1, 1, 256, 256.5)
        .err()
        .unwrap();
    assert!(matches!(err_user_cap, TilerError::BadRequest(_)));
}

#[test]
fn resolve_custom_lut_opt_handles_none_valid_and_invalid_json() {
    let pq_none = crate::http::query::parse_query(None);
    let style = RenderStyle::SingleBand {
        band_1based: 1,
        colormap: cogzilla_tiler::ColormapName::Grayscale,
        rescale: (0.0, 255.0),
    };
    assert!(
        resolve_custom_lut_opt(&pq_none, None, &style)
            .unwrap()
            .is_none()
    );

    let pq_valid = crate::http::query::parse_query(Some(
        "colormap=%7B%220%22%3A%5B0%2C0%2C0%2C255%5D%2C%221%22%3A%5B255%2C255%2C255%2C255%5D%7D",
    ));
    assert!(
        resolve_custom_lut_opt(&pq_valid, None, &style)
            .unwrap()
            .is_some()
    );

    let pq_empty_obj = crate::http::query::parse_query(Some("colormap=[[1,2]]&colormap=%7B%7D"));
    assert!(pq_empty_obj.custom_colormap_json.is_none());
    assert!(
        resolve_custom_lut_opt(&pq_empty_obj, None, &style)
            .unwrap()
            .is_none()
    );

    let pq_empty_arr = crate::http::query::parse_query(Some("colormap=%5B%5D"));
    assert!(pq_empty_arr.custom_colormap_json.is_none());
    assert!(
        resolve_custom_lut_opt(&pq_empty_arr, None, &style)
            .unwrap()
            .is_none()
    );

    for empty in ["{}", "[]"] {
        let mut pq_empty_raw = crate::http::query::parse_query(None);
        pq_empty_raw.custom_colormap_json = Some(empty.into());
        assert!(
            resolve_custom_lut_opt(&pq_empty_raw, None, &style)
                .unwrap()
                .is_none()
        );
    }

    let mut pq_invalid = crate::http::query::parse_query(None);
    pq_invalid.custom_colormap_json = Some("{not-valid-json".into());
    let err = resolve_custom_lut_opt(&pq_invalid, None, &style).unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(_)));
}

#[tokio::test]
async fn plain_full_resp_and_plain_resp_set_status_headers_and_body() {
    let resp = plain_full_resp(
        StatusCode::CREATED,
        "hello world",
        "text/plain; charset=utf-8",
    );
    assert_eq!(resp.status(), StatusCode::CREATED);
    assert_eq!(
        resp.headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("text/plain; charset=utf-8")
    );
    assert_eq!(
        resp.headers()
            .get(ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("*")
    );
    let collected = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(&collected[..], b"hello world");

    let resp2 = plain_resp(StatusCode::ACCEPTED, b"ok".as_slice(), "application/json");
    assert_eq!(resp2.status(), StatusCode::ACCEPTED);
    assert_eq!(
        resp2
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("application/json")
    );
    let collected2 = resp2.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(&collected2[..], b"ok");
}

#[test]
fn fnv1a64_matches_standard_test_vectors() {
    assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(fnv1a64(b"foobar"), 0x8594_4171_f739_67e8);
    assert_ne!(fnv1a64(b"foo"), fnv1a64(b"bar"));
}

#[test]
fn check_feature_collection_len_enforces_configured_cap() {
    let cap = max_statistics_features();
    assert!(check_feature_collection_len(0).is_ok());
    assert!(check_feature_collection_len(cap).is_ok());
    if cap > 0 {
        let err = check_feature_collection_len(cap + 1).unwrap_err();
        match err {
            TilerError::BadRequest(msg) => {
                assert!(msg.contains(&cap.to_string()), "unexpected msg: {msg}");
                assert!(
                    msg.contains(&(cap + 1).to_string()),
                    "unexpected msg: {msg}"
                );
            }
            other => panic!("expected BadRequest, got {other:?}"),
        }
    }
}

#[test]
fn parse_feature_mask_or_null_handles_null_valid_and_invalid_geometries() {
    let null_feat = serde_json::json!({
        "type": "Feature",
        "geometry": null,
        "properties": {}
    });
    assert!(is_null_geometry_feature(&null_feat));
    let (mask, bbox) = parse_feature_mask_or_null(&null_feat, None).unwrap();
    assert_eq!(bbox, [0.0; 4]);
    assert!(!mask.contains(0.0, 0.0));

    let non_feat = serde_json::json!({ "type": "FeatureCollection", "features": [] });
    assert!(!is_null_geometry_feature(&non_feat));

    let poly_feat = serde_json::json!({
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
        },
        "properties": {}
    });
    assert!(!is_null_geometry_feature(&poly_feat));
    let (poly_mask, poly_bbox) = parse_feature_mask_or_null(&poly_feat, None).unwrap();
    assert_eq!(poly_bbox, [0.0, 0.0, 2.0, 2.0]);
    assert!(poly_mask.contains(1.0, 1.0));

    let bad_feat = serde_json::json!({ "type": "Feature", "properties": {} });
    assert!(parse_feature_mask_or_null(&bad_feat, None).is_err());
}

#[test]
fn wrap_feature_error_formats_string_numeric_and_missing_ids() {
    let feat_str = serde_json::json!({ "id": "parcel-7" });
    let err = wrap_feature_error(2, &feat_str, TilerError::BadRequest("bad ring".into()));
    assert!(
        matches!(err, TilerError::BadRequest(ref s) if s == "features[2] (id=\"parcel-7\"): bad ring")
    );

    let feat_num = serde_json::json!({ "id": 42 });
    let err = wrap_feature_error(0, &feat_num, TilerError::BadRequest("empty".into()));
    assert!(matches!(err, TilerError::BadRequest(ref s) if s == "features[0] (id=42): empty"));

    let feat_null = serde_json::json!({ "id": null });
    let err = wrap_feature_error(1, &feat_null, TilerError::BadRequest("oops".into()));
    assert!(matches!(err, TilerError::BadRequest(ref s) if s == "features[1]: oops"));

    let feat_none = serde_json::json!({});
    let passthrough = wrap_feature_error(3, &feat_none, TilerError::LimitExceeded("big".into()));
    assert!(matches!(passthrough, TilerError::LimitExceeded(ref s) if s == "big"));
}

#[test]
fn insert_feature_stats_preserves_existing_properties_or_creates_object() {
    let mut with_props = serde_json::json!({
        "type": "Feature",
        "properties": { "name": "zone-a" }
    });
    insert_feature_stats(&mut with_props, serde_json::json!({ "mean": 12.5 }));
    assert_eq!(with_props["properties"]["name"], "zone-a");
    assert_eq!(with_props["properties"]["statistics"]["mean"], 12.5);

    let mut null_props = serde_json::json!({
        "type": "Feature",
        "properties": null
    });
    insert_feature_stats(&mut null_props, serde_json::json!({ "count": 3 }));
    assert_eq!(null_props["properties"]["statistics"]["count"], 3);

    let mut missing_props = serde_json::json!({ "type": "Feature" });
    insert_feature_stats(&mut missing_props, serde_json::json!({ "count": 1 }));
    assert_eq!(missing_props["properties"]["statistics"]["count"], 1);
}

#[test]
fn fc_worker_count_bounds_by_feature_count() {
    assert_eq!(fc_worker_count(0), 0);
    assert_eq!(fc_worker_count(1), 1);
    assert_eq!(fc_worker_count(2), 2);
    let many = fc_worker_count(1000);
    assert!((2..=16).contains(&many));
}

fn unit_square_feature(id: serde_json::Value, x0: f64) -> serde_json::Value {
    serde_json::json!({
        "type": "Feature",
        "id": id,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[x0, 0.0], [x0 + 1.0, 0.0], [x0 + 1.0, 1.0], [x0, 1.0], [x0, 0.0]]]
        },
        "properties": { "tag": id }
    })
}

#[tokio::test]
async fn run_feature_collection_stats_handles_single_multi_null_and_errors() {
    let mut missing = serde_json::json!({ "type": "FeatureCollection" });
    let err = run_feature_collection_stats(&mut missing, None, |_, _| async {
        Ok((serde_json::json!({}), 0usize))
    })
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(ref s) if s.contains("missing 'features'")));

    // Single-feature sequential path.
    let mut single = serde_json::json!({
        "type": "FeatureCollection",
        "features": [unit_square_feature(serde_json::json!("f0"), 0.0)]
    });
    let extras = run_feature_collection_stats(&mut single, None, |_mask, bbox| async move {
        Ok((serde_json::json!({ "minx": bbox[0] }), bbox[0] as i32))
    })
    .await
    .unwrap();
    assert_eq!(extras, vec![0]);
    assert_eq!(
        single["features"][0]["properties"]["statistics"]["minx"],
        0.0
    );

    // Multi-feature parallel path including a null-geometry feature.
    let mut multi = serde_json::json!({
        "type": "FeatureCollection",
        "features": [
            unit_square_feature(serde_json::json!(1), 1.0),
            serde_json::json!({ "type": "Feature", "id": "null-geom", "geometry": null, "properties": null }),
            unit_square_feature(serde_json::json!(3), 3.0),
            unit_square_feature(serde_json::json!(4), 4.0)
        ]
    });
    let extras = run_feature_collection_stats(&mut multi, None, |_mask, bbox| async move {
        Ok((serde_json::json!({ "minx": bbox[0] }), bbox[0] as i32))
    })
    .await
    .unwrap();
    assert_eq!(extras, vec![1, 0, 3, 4]);
    assert_eq!(
        multi["features"][0]["properties"]["statistics"]["minx"],
        1.0
    );
    assert_eq!(
        multi["features"][1]["properties"]["statistics"]["minx"],
        0.0
    );
    assert_eq!(
        multi["features"][2]["properties"]["statistics"]["minx"],
        3.0
    );
    assert_eq!(
        multi["features"][3]["properties"]["statistics"]["minx"],
        4.0
    );

    // Compute error in multi-feature path wraps with feature index and id.
    let mut failing = serde_json::json!({
        "type": "FeatureCollection",
        "features": [
            unit_square_feature(serde_json::json!("ok"), 0.0),
            unit_square_feature(serde_json::json!("boom"), 5.0)
        ]
    });
    let err = run_feature_collection_stats(&mut failing, None, |_mask, bbox| async move {
        if bbox[0] > 2.0 {
            Err(TilerError::BadRequest("bad area".into()))
        } else {
            Ok((serde_json::json!({}), ()))
        }
    })
    .await
    .unwrap_err();
    assert!(
        matches!(err, TilerError::BadRequest(ref s) if s == "features[1] (id=\"boom\"): bad area")
    );
}

#[tokio::test]
async fn read_limited_body_enforces_exact_byte_kib_and_mib_limits() {
    let ok_exact =
        read_limited_body_with_limit_and_timeout(Full::new(Bytes::from_static(b"12345")), 5, 0)
            .await
            .unwrap();
    assert_eq!(&ok_exact[..], b"12345");

    let err_bytes =
        read_limited_body_with_limit_and_timeout(Full::new(Bytes::from_static(b"123456")), 5, 0)
            .await
            .unwrap_err();
    assert!(matches!(err_bytes, TilerError::LimitExceeded(ref s) if s.contains("5 byte limit")));

    let err_kib =
        read_limited_body_with_limit_and_timeout(Full::new(Bytes::from(vec![0u8; 2049])), 2048, 0)
            .await
            .unwrap_err();
    assert!(matches!(err_kib, TilerError::LimitExceeded(ref s) if s.contains("2 KiB limit")));

    let err_mib = read_limited_body_with_limit_and_timeout(
        Full::new(Bytes::from(vec![0u8; 1024 * 1024 + 1])),
        1024 * 1024,
        0,
    )
    .await
    .unwrap_err();
    assert!(matches!(err_mib, TilerError::LimitExceeded(ref s) if s.contains("1 MiB limit")));
}

#[tokio::test]
async fn open_query_urls_and_first_mosaic_validate_input_bounds() {
    let engine = TileEngine::new(1024 * 1024);

    let err_empty = open_query_urls(&engine, &[], None).await.unwrap_err();
    assert!(matches!(err_empty, TilerError::BadRequest(ref s) if s.contains("missing ?url=")));

    let too_many: Vec<String> = (0..17).map(|i| format!("file:///tmp/a{i}.tif")).collect();
    let err_many = open_query_urls(&engine, &too_many, None).await.unwrap_err();
    assert!(matches!(err_many, TilerError::BadRequest(ref s) if s.contains("too many ?url=")));

    let err_mosaic = open_first_mosaic_cog(&engine, &[]).await.unwrap_err();
    assert!(matches!(err_mosaic, TilerError::Upstream(ref s) if s.contains("no readable scenes")));
}

#[test]
fn preflight_geojson_bytes_rejects_excess_features_and_vertices_1690() {
    let fc = br#"{"type":"FeatureCollection","features":[{"type":"Feature","geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,0]]]}},{"type":"Feature","geometry":null},{"type":"Feature","geometry":null}]}"#;
    preflight_geojson_bytes(fc, 3, 16).expect("within limits");
    let err_feat = preflight_geojson_bytes(fc, 2, 16).unwrap_err();
    assert!(
        matches!(err_feat, TilerError::BadRequest(ref s) if s.contains("exceeds max 2 features"))
    );

    let err_vert = preflight_geojson_bytes(fc, 10, 4).unwrap_err();
    assert!(
        matches!(err_vert, TilerError::BadRequest(ref s) if s.contains("maximum vertex limit"))
    );
}

#[tokio::test]
async fn feature_collection_adapts_parallelism_on_working_mem_busy_and_sheds_when_saturated_1755() {
    use cogzilla_rt::{WorkError, WorkingMemoryBudget};
    // Budget allows exactly 1 feature (100 B) in flight at a time.
    let budget = Arc::new(WorkingMemoryBudget::new(100));
    let make_fc = || {
        serde_json::json!({
            "type": "FeatureCollection",
            "features": (0..6).map(|i| serde_json::json!({
                "type": "Feature",
                "id": format!("f{i}"),
                "properties": {},
                "geometry": null
            })).collect::<Vec<_>>()
        })
    };

    // 1. With 6 features and 1-feature budget, coordinator throttles down and completes 6/6.
    let mut fc = make_fc();
    let b1 = Arc::clone(&budget);
    let extras = run_feature_collection_stats(&mut fc, None, move |_mask, _bbox| {
        let b = Arc::clone(&b1);
        async move {
            let _lease = b.try_acquire(100)?;
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            Ok((serde_json::json!({"ok": true}), 1usize))
        }
    })
    .await
    .expect("adaptive throttling should complete all 6 features");
    assert_eq!(extras.len(), 6);
    assert_eq!(budget.live_bytes(), 0);

    // 2. When budget is externally saturated (0 active workers for this request), shed with Busy.
    let _external = budget.try_acquire(100).unwrap();
    let mut fc2 = make_fc();
    let b2 = Arc::clone(&budget);
    let err = run_feature_collection_stats(&mut fc2, None, move |_mask, _bbox| {
        let b = Arc::clone(&b2);
        async move {
            let _lease = b.try_acquire(100)?;
            Ok((serde_json::json!({"ok": true}), 1usize))
        }
    })
    .await
    .unwrap_err();
    assert!(matches!(err, TilerError::Work(WorkError::Busy { .. })));
}

#[tokio::test]
async fn dropping_feature_collection_request_aborts_workers_and_signals_their_probes() {
    let (entered, mut started) = tokio::sync::mpsc::unbounded_channel();
    let request = tokio::spawn(cogzilla_tiler::cancellation::request(async move {
        let mut fc = serde_json::json!({
            "features": [
                unit_square_feature(serde_json::json!(1), 1.0),
                unit_square_feature(serde_json::json!(2), 2.0)
            ]
        });
        run_feature_collection_stats(&mut fc, None, move |_, _| {
            let entered = entered.clone();
            async move {
                let (exited, exit) = tokio::sync::oneshot::channel::<()>();
                entered
                    .send((cogzilla_tiler::cancellation::current_probe(), exit))
                    .unwrap();
                let _on_drop = exited;
                std::future::pending::<Result<(serde_json::Value, ()), TilerError>>().await
            }
        })
        .await
    }));
    let workers = [started.recv().await.unwrap(), started.recv().await.unwrap()];
    request.abort();
    assert!(request.await.unwrap_err().is_cancelled());
    for (probe, exit) in workers {
        assert!(exit.await.is_err());
        assert_eq!(probe.check(), Err(cogzilla_tiler::WorkError::Cancelled));
    }
}

/// An inconclusive check keeps the source (no epoch bump), so only the explicit eviction stops
/// routes that ignore the error from serving a tile they could not verify.
#[tokio::test]
async fn failed_freshness_check_still_evicts_tiles_3481() {
    let dir = std::env::temp_dir().join(format!("cogzilla-api-3481-{}", std::process::id()));
    let parent = dir.join("sub");
    std::fs::create_dir_all(&parent).unwrap();
    let source = crate::http::test_support::TempTestFile::write_geotiff(
        "freshness_3481",
        4326,
        [-10.0, -10.0, 10.0, 10.0],
        1,
        cogzilla_tiler::SampleType::Float32,
        &[1.0; 4],
        2,
        2,
    );
    let path = parent.join("a.tif");
    std::fs::copy(&source.path, &path).unwrap();
    let uri = path.to_str().unwrap().to_owned();

    let store = std::sync::Arc::new(cogzilla_tiler::CogStore::new(1024 * 1024));
    let engine = TileEngine::with_store_and_tile_cache(store, 64 * 1024);
    engine.store.open_uri(&uri).await.unwrap();
    engine
        .tile_cache
        .get_or_render(format!("/cog/tiles/0/0/0.png?url={uri}"), || async {
            Ok((bytes::Bytes::from_static(b"PNG"), "image/png"))
        })
        .await
        .unwrap();
    assert!(engine.tile_cache.current_bytes() > 0);
    let epoch = engine
        .store
        .invalidation_epoch
        .load(std::sync::atomic::Ordering::Acquire);

    // ENOTDIR: the check fails without saying the file changed or is gone.
    std::fs::rename(&parent, dir.join("moved")).unwrap();
    std::fs::write(&parent, b"").unwrap();
    let result = ensure_sources_fresh_for_cache(&engine, std::slice::from_ref(&uri), None).await;
    let _ = std::fs::remove_dir_all(&dir);

    assert!(result.is_err());
    assert_eq!(
        engine
            .store
            .invalidation_epoch
            .load(std::sync::atomic::Ordering::Acquire),
        epoch
    );
    assert_eq!(engine.tile_cache.current_bytes(), 0);
}

/// Issue #3480: checking several sources evicts only the tiles of those that expired or failed,
/// and a failed check does not hide a later change.
#[tokio::test]
async fn mixed_freshness_check_keeps_tiles_of_fresh_sources_3480() {
    use crate::tile_cache::{CachePolicy, TileKey};
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};
    use std::sync::atomic::{AtomicBool, Ordering};

    let cog = crate::http::test_support::TempTestFile::write_geotiff(
        "mixed_freshness_3480",
        4326,
        [-10.0, -10.0, 10.0, 10.0],
        1,
        cogzilla_tiler::SampleType::Float32,
        &[1.0; 4],
        2,
        2,
    );
    let bytes = std::fs::read(&cog.path).unwrap();
    let failing = Arc::new(AtomicBool::new(false));
    let server = MockHttpServer::spawn({
        let failing = Arc::clone(&failing);
        move |req| match req.path.as_str() {
            // No validator, so with a zero TTL every check finds it expired.
            "/expires.tif" => MockResponse::range_bytes(&req, &bytes),
            "/fails.tif" if failing.load(Ordering::SeqCst) => MockResponse::status(403, []),
            _ if req.header("if-none-match") == Some("\"v1\"") => {
                MockResponse::status(304, []).header("ETag", "\"v1\"")
            }
            _ => MockResponse::range_bytes(&req, &bytes).header("ETag", "\"v1\""),
        }
    })
    .await;
    let url = |name: &str| format!("{}/{name}.tif", server.url());
    let (fresh, expires, fails) = (url("fresh"), url("expires"), url("fails"));
    let unopened = url("unopened");

    for check_fails in [false, true] {
        failing.store(false, Ordering::SeqCst);
        let mut store = cogzilla_tiler::CogStore::new(1024 * 1024);
        store.remote_cache_ttl = std::time::Duration::ZERO;
        let engine = TileEngine::with_store_and_tile_cache(Arc::new(store), 64 * 1024);
        for uri in [&fresh, &expires, &fails] {
            engine.store.open_uri(uri).await.unwrap();
        }
        let key = |name: &str| format!("/stac/tiles/0/0/0.png?url=https://x.test/{name}.json");
        let render = || async { Ok((Bytes::from_static(b"PNG"), "image/png")) };
        for (name, uri) in [
            ("fresh", &fresh),
            ("expires", &expires),
            ("fails", &fails),
            ("unopened", &unopened),
        ] {
            engine
                .tile_cache
                .get_or_render_keyed(
                    TileKey::scoped(key(name), [uri]),
                    CachePolicy::CacheAndCoalesce,
                    render,
                )
                .await
                .unwrap();
        }
        failing.store(check_fails, Ordering::SeqCst);

        // The check runs while a render that reads only the fresh source is in flight.
        engine
            .tile_cache
            .get_or_render_keyed(
                TileKey::scoped(key("in-flight"), [&fresh]),
                CachePolicy::CacheAndCoalesce,
                || async {
                    let uris = [fails.clone(), fresh.clone(), unopened.clone()];
                    let checked =
                        ensure_sources_fresh_for_cache(&engine, &uris, Some(&expires)).await;
                    assert_eq!(checked.is_err(), check_fails);
                    render().await
                },
            )
            .await
            .unwrap();

        for (name, kept) in [
            ("fresh", true),
            ("in-flight", true),
            ("expires", false),
            ("unopened", false),
            ("fails", !check_fails),
        ] {
            assert_eq!(
                engine.tile_cache.get(&key(name)).is_some(),
                kept,
                "{name} with check_fails={check_fails}"
            );
        }
    }
}
