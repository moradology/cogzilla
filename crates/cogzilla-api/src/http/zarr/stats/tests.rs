use super::super::test_fixtures::{
    make_temp_dir, parse_zarr_q, write_geo_zarr_v3, write_temporal_zarr_v3,
};
use super::*;
use http_body_util::BodyExt;
use serde_json::json;

#[test]
fn parse_coord_crs_opt_handles_none_known_epsgs_and_unsupported() {
    assert!(parse_coord_crs_opt(None).unwrap().is_none());
    assert!(matches!(
        parse_coord_crs_opt(Some(4326)).unwrap(),
        Some(CrsModel::WGS84)
    ));
    assert!(parse_coord_crs_opt(Some(3857)).unwrap().is_some());
    assert!(parse_coord_crs_opt(Some(32610)).unwrap().is_some());

    let err = parse_coord_crs_opt(Some(9999)).unwrap_err();
    assert!(matches!(err, ZarrError::UnsupportedCrs { ref crs, .. } if crs == "EPSG:9999"));
}

#[tokio::test]
async fn handlers_reject_unsupported_algorithms_and_invalid_inputs_early() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));

    // handle_statistics rejects algorithm=...
    let q_alg = parse_zarr_q("url=file:///nonexistent.zarr&algorithm=hillshade");
    let err = handle_statistics(&engine, &Method::GET, &q_alg, None, Bytes::new())
        .await
        .unwrap_err();
    assert!(matches!(err, TilerError::BadRequest(ref msg) if msg.contains("/zarr/statistics")));

    // handle_statistics rejects invalid expression syntax before opening store.
    let q_expr = parse_zarr_q("url=file:///nonexistent.zarr&expression=b1+");
    assert!(
        handle_statistics(&engine, &Method::GET, &q_expr, None, Bytes::new())
            .await
            .is_err()
    );

    // handle_statistics rejects zones_url combined with a non-empty POST body.
    let q_zones =
        parse_zarr_q("url=file:///nonexistent.zarr&zones_url=https://example.invalid/z.parquet");
    let err_zones = handle_statistics(
        &engine,
        &Method::POST,
        &q_zones,
        None,
        Bytes::from_static(b"{}"),
    )
    .await
    .unwrap_err();
    assert!(matches!(err_zones, TilerError::BadRequest(_)));

    // handle_post_points rejects algorithm=...
    let err_pts = handle_post_points(&engine, &q_alg, Bytes::new())
        .await
        .unwrap_err();
    assert!(
        matches!(err_pts, TilerError::BadRequest(ref msg) if msg.contains("POST /zarr/points"))
    );

    // handle_post_profile rejects algorithm=...
    let err_prof = handle_post_profile(&engine, &q_alg, Bytes::new())
        .await
        .unwrap_err();
    assert!(
        matches!(err_prof, TilerError::BadRequest(ref msg) if msg.contains("POST /zarr/profile"))
    );

    // handle_post_feature rejects multiple bidx, invalid JSON, and unsupported coord_crs.
    let q_multi = parse_zarr_q("url=file:///nonexistent.zarr&bidx=1&bidx=2");
    let err_multi = handle_post_feature(
        &engine,
        &q_multi,
        None,
        Some("png"),
        Bytes::from_static(b"{}"),
    )
    .await
    .unwrap_err();
    assert!(matches!(
        err_multi,
        TilerError::Zarr(ZarrError::InvalidSelection { .. })
    ));

    let q_plain = parse_zarr_q("url=file:///nonexistent.zarr");
    assert!(
        handle_post_feature(
            &engine,
            &q_plain,
            None,
            Some("png"),
            Bytes::from_static(b"not-json")
        )
        .await
        .is_err()
    );

    let q_bad_crs = parse_zarr_q("url=file:///nonexistent.zarr&coord_crs=epsg:9999");
    let poly = Bytes::from(
        json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
        })
        .to_string(),
    );
    let err_crs = handle_post_feature(&engine, &q_bad_crs, None, Some("png"), poly)
        .await
        .unwrap_err();
    assert!(matches!(
        err_crs,
        TilerError::Zarr(ZarrError::UnsupportedCrs { .. })
    ));
}

#[tokio::test]
async fn handle_statistics_supports_get_feature_feature_collection_ndjson_and_rejects_bad_json() {
    let tmp = make_temp_dir("stats");
    let vals: [f32; 16] = std::array::from_fn(|i| 1.0 + i as f32);
    let url = write_geo_zarr_v3(&tmp.0, &vals);
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let q = parse_zarr_q(&format!("url={url}&variable=band"));

    // 1. GET whole-dataset statistics.
    let resp = handle_statistics(&engine, &Method::GET, &q, None, Bytes::new())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let doc: Value = serde_json::from_slice(&bytes).unwrap();
    let band_stats = doc.as_object().unwrap().values().next().unwrap();
    assert_eq!(band_stats["min"].as_f64().unwrap(), 1.0);
    assert_eq!(band_stats["max"].as_f64().unwrap(), 16.0);
    assert_eq!(band_stats["count"].as_u64().unwrap(), 16);

    // 2. POST invalid JSON returns BadRequest.
    let err_json = handle_statistics(
        &engine,
        &Method::POST,
        &q,
        None,
        Bytes::from_static(b"{bad"),
    )
    .await
    .unwrap_err();
    assert!(matches!(err_json, TilerError::BadRequest(ref msg) if msg.contains("invalid GeoJSON")));

    // 3. POST single GeoJSON Feature.
    let feature_body = Bytes::from(
        json!({
            "type": "Feature",
            "properties": {"name": "box"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
            }
        })
        .to_string(),
    );
    let resp_feat = handle_statistics(&engine, &Method::POST, &q, None, feature_body.clone())
        .await
        .unwrap();
    assert_eq!(resp_feat.status(), StatusCode::OK);
    let feat_doc: Value =
        serde_json::from_slice(&resp_feat.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(feat_doc["type"], "Feature");
    assert!(feat_doc["properties"]["statistics"].is_object());

    // 4. POST FeatureCollection with NDJSON Accept header and return_geometry=false.
    let q_ndjson = parse_zarr_q(&format!("url={url}&variable=band&return_geometry=false"));
    let fc_body = Bytes::from(
        json!({
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"id": 1},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]]
                    }
                },
                {
                    "type": "Feature",
                    "properties": {"id": 2},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[2.0, 2.0], [4.0, 2.0], [4.0, 4.0], [2.0, 4.0], [2.0, 2.0]]]
                    }
                }
            ]
        })
        .to_string(),
    );
    let resp_fc = handle_statistics(
        &engine,
        &Method::POST,
        &q_ndjson,
        Some("application/x-ndjson"),
        fc_body,
    )
    .await
    .unwrap();
    assert_eq!(resp_fc.status(), StatusCode::OK);
    let ndjson_bytes = resp_fc.into_body().collect().await.unwrap().to_bytes();
    let lines: Vec<&str> = std::str::from_utf8(&ndjson_bytes)
        .unwrap()
        .lines()
        .collect();
    assert_eq!(lines.len(), 2);
    for line in lines {
        let item: Value = serde_json::from_str(line).unwrap();
        assert!(item.get("geometry").is_none());
        assert!(item["statistics"].is_object());
    }
}

#[tokio::test]
async fn handle_post_points_profile_and_feature_work_and_reject_temporal_reducers() {
    let tmp = make_temp_dir("points_profile_feature");
    let vals: [f32; 16] = std::array::from_fn(|i| 10.0 + (i as f32) * 2.0);
    let url = write_geo_zarr_v3(&tmp.0, &vals);
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let q = parse_zarr_q(&format!("url={url}&variable=band"));

    // 1. POST /zarr/points samples pixel centers.
    let pts_body = Bytes::from(
        json!({
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [0.5, 3.5]}},
                {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [3.5, 0.5]}}
            ]
        })
        .to_string(),
    );
    let resp_pts = handle_post_points(&engine, &q, pts_body).await.unwrap();
    assert_eq!(resp_pts.status(), StatusCode::OK);
    let pts_doc: Value =
        serde_json::from_slice(&resp_pts.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let values = pts_doc["values"].as_array().unwrap();
    assert_eq!(values.len(), 2);
    assert!((values[0][0].as_f64().unwrap() - 10.0).abs() < 1e-4);
    assert!((values[1][0].as_f64().unwrap() - 40.0).abs() < 1e-4);

    // 2. POST /zarr/profile samples along a LineString.
    let line_body = Bytes::from(
        json!({
            "type": "LineString",
            "coordinates": [[0.5, 3.5], [3.5, 3.5]]
        })
        .to_string(),
    );
    let raw_q = format!("url={url}&variable=band&samples=4");
    let resp_prof = handle_post_profile(&engine, &parse_zarr_q(&raw_q), line_body)
        .await
        .unwrap();
    assert_eq!(resp_prof.status(), StatusCode::OK);
    let prof_doc: Value =
        serde_json::from_slice(&resp_prof.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(prof_doc["distances_m"].as_array().unwrap().len(), 4);

    // 3. POST /zarr/feature returns PNG with CORS + geo headers.
    let poly_body = Bytes::from(
        json!({
            "type": "Polygon",
            "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
        })
        .to_string(),
    );
    let q_feat = parse_zarr_q(&format!("url={url}&variable=band&rescale=0,50"));
    let resp_feat = handle_post_feature(&engine, &q_feat, Some((8, 8)), Some("png"), poly_body)
        .await
        .unwrap();
    assert_eq!(resp_feat.status(), StatusCode::OK);
    assert_eq!(resp_feat.headers().get(CONTENT_TYPE).unwrap(), "image/png");
    assert_eq!(
        resp_feat
            .headers()
            .get(ACCESS_CONTROL_ALLOW_ORIGIN)
            .unwrap(),
        "*"
    );
    assert!(resp_feat.headers().contains_key("content-bbox"));
    let png_bytes = resp_feat.into_body().collect().await.unwrap().to_bytes();
    assert!(png_bytes.starts_with(b"\x89PNG"));

    // 4. Temporal reducers are rejected on POST /zarr/points and POST /zarr/profile.
    let tmp_t = make_temp_dir("temporal");
    let t_url = write_temporal_zarr_v3(&tmp_t.0);
    let q_temp = parse_zarr_q(&format!("url={t_url}&variable=band&temporal_op=mean"));
    let err_pts_t = handle_post_points(&engine, &q_temp, Bytes::from_static(b"{}"))
        .await
        .unwrap_err();
    assert!(
        err_pts_t
            .to_string()
            .contains("temporal reducers are not supported")
    );
    let err_prof_t = handle_post_profile(&engine, &q_temp, Bytes::from_static(b"{}"))
        .await
        .unwrap_err();
    assert!(
        err_prof_t
            .to_string()
            .contains("temporal reducers are not supported")
    );
}

#[tokio::test]
async fn whole_zarr_statistics_honor_max_size_and_resampling() {
    use super::super::tests::zarr_get;
    use cogzilla_zarr::fixture::ZarrFixtureBuilder;

    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    for (w, h, query, count, sum, min, max) in [
        (2, 2, "&max_size=1", 1, 4., 4., 4.),
        (3, 3, "&max_size=1", 1, 5., 5., 5.),
        (3, 3, "&max_size=2", 4, 20., 1., 9.),
        (2, 2, "&max_size=2", 4, 10., 1., 4.),
        (2, 2, "&max_size=8", 4, 10., 1., 4.),
        (2, 2, "&max_size=0", 4, 10., 1., 4.),
        (2, 2, "", 4, 10., 1., 4.),
        (2, 2, "&max_size=1&resampling=average", 1, 3., 3., 3.),
        (
            2,
            2,
            "&max_size=1&resampling=average&expression=b1*2",
            1,
            6.,
            6.,
            6.,
        ),
        (
            2,
            2,
            "&max_size=1&resampling=average&unscale=true",
            1,
            7.,
            7.,
            7.,
        ),
        (2, 2, "&max_size=1&expression=b1*2", 1, 8., 8., 8.),
        // ceil(2 * 2 / 3) keeps both rows.
        (3, 2, "&max_size=2", 4, 14., 1., 6.),
    ] {
        let tmp = make_temp_dir("stats_size");
        let shape = [h, w];
        let attrs = if query.contains("unscale=true") {
            json!({"scale_factor": 2.0, "add_offset": 1.0})
        } else {
            json!({})
        };
        ZarrFixtureBuilder::v2()
            .consolidated(true)
            .lat_lon_f64(
                &[2.5, 1.5, 0.5][..h as usize],
                &[0.5, 1.5, 2.5][..w as usize],
            )
            .array_meta("v", &shape, &shape, "|u1", &["y", "x"], json!(0), attrs)
            .chunk("v", &[0, 0], (1..=(w * h) as u8).collect::<Vec<_>>())
            .write_to_dir(&tmp.0);
        let uri = format!("/zarr/statistics?url={}&variable=v{query}", tmp.0.display());
        let (status, _, bytes) = zarr_get(&engine, &uri).await;
        assert_eq!(status, StatusCode::OK, "{uri}: {bytes:?}");
        let doc: Value = serde_json::from_slice(&bytes).unwrap();
        let band = doc.as_object().unwrap().values().next().unwrap();
        assert_eq!(band["count"], count, "{uri}: {doc}");
        for (key, expected) in [
            ("sum", sum),
            ("mean", sum / f64::from(count)),
            ("min", min),
            ("max", max),
        ] {
            assert_eq!(band[key].as_f64(), Some(expected), "{uri}: {key}");
        }
    }
}

#[tokio::test]
async fn zarr_feature_all_touched_and_unscaled_zero() {
    use super::super::tests::{read_npy_f32, zarr_req};
    use cogzilla_zarr::fixture::ZarrFixtureBuilder;
    let tmp = make_temp_dir("feature_l");
    ZarrFixtureBuilder::v2()
        .consolidated(true)
        .lat_lon_f64(&[1.5, 0.5], &[0.5, 1.5])
        .array_meta(
            "v",
            &[2, 2],
            &[2, 2],
            "|u1",
            &["y", "x"],
            json!(0),
            json!({"_FillValue":0,"scale_factor":2.0,"add_offset":-4.0}),
        )
        .chunk("v", &[0, 0], vec![2, 3, 4, 5])
        .write_to_dir(&tmp.0);
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let polygon = json!({"type":"Polygon","coordinates":[[[0,0],[2,0],[2,0.25],[0.25,0.25],[0.25,2],[0,2],[0,0]]]});
    let mask = [255, 0, 255, 255];
    for (fmt, query) in [
        ("png", "&rescale=0,5"),
        ("npy", ""),
        ("tif", ""),
        ("png", "&rescale=0,5&coord_crs=EPSG:4326&dst_crs=EPSG:3857"),
        ("npy", "&unscale=true&return_mask=false"),
        ("tif", "&unscale=true&return_mask=false"),
    ] {
        let uri = format!(
            "/zarr/feature/2x2.{fmt}?url={}&variable=v{query}",
            tmp.0.display()
        );
        let (status, _, bytes) = zarr_req(
            &engine,
            Method::POST,
            &uri,
            Some(("content-type", "application/json")),
            Bytes::from(polygon.to_string()),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{uri}: {bytes:?}");
        match fmt {
            "png" => {
                let (w, h, rgba) = cogzilla_codec::decode_png_rgba(&bytes).unwrap();
                assert_eq!((w, h), (2, 2));
                assert_eq!(
                    rgba.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|p| p[3])
                        .collect::<Vec<_>>(),
                    mask
                );
            }
            "npy" if query.is_empty() => {
                let values = read_npy_f32(&bytes);
                assert!(values[1].is_nan());
                assert_eq!(&values[4..], &[f32::MAX, f32::MIN, f32::MAX, f32::MAX]);
            }
            "tif" if query.is_empty() => {
                let cog = cogzilla_tiff::parse_cog(&bytes).unwrap();
                let image = &cog.ifds[0];
                assert_eq!(image.samples_per_pixel, 2);
                let start = image.tile_offsets[0] as usize;
                assert_eq!(
                    bytes[start..start + 8]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|p| p[1])
                        .collect::<Vec<_>>(),
                    mask
                );
            }
            _ => {
                let data = if fmt == "npy" {
                    let start = bytes.iter().position(|&b| b == b'\n').unwrap() + 1;
                    &bytes[start..]
                } else {
                    let cog = cogzilla_tiff::parse_cog(&bytes).unwrap();
                    assert!(cog.nodata_f64.is_none_or(f64::is_nan));
                    let image = &cog.ifds[0];
                    assert_eq!(image.samples_per_pixel, 1);
                    assert!(image.mask_ifd.is_none());
                    let start = image.tile_offsets[0] as usize;
                    &bytes[start..start + image.tile_byte_counts[0] as usize]
                };
                let values: Vec<_> = data
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|v| f64::from_le_bytes(*v))
                    .collect();
                assert_eq!(values.len(), 4);
                assert_eq!(values[0], 0.);
                assert!(values[1].is_nan(), "{uri}: {values:?}");
                assert_eq!(&values[2..], &[4., 6.]);
            }
        }
    }
}

#[tokio::test]
async fn zarr_polygon_statistics_max_size_and_explicit_dimensions() {
    use super::super::tests::zarr_req;
    use cogzilla_zarr::fixture::ZarrFixtureBuilder;
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let tmp = make_temp_dir("polygon_stats_size");
    let axis: Vec<_> = (0..32).map(|x| f64::from(x) + 0.5).collect();
    let shape = [32, 32];
    ZarrFixtureBuilder::v2()
        .consolidated(true)
        .lat_lon_f64(&axis.iter().copied().rev().collect::<Vec<_>>(), &axis)
        .array_meta("v", &shape, &shape, "|u1", &["y", "x"], json!(0), json!({}))
        .chunk("v", &[0, 0], vec![1; 1024])
        .write_to_dir(&tmp.0);
    let feature = json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[0,0],[32,0],[32,32],[0,32],[0,0]]]}});
    for (query, count) in [
        ("max_size=16", 256),
        ("max_size=64", 1024),
        ("max_size=0", 1024),
        ("max_size=16&width=8&height=4", 32),
        ("max_size=4&width=8", 64),
    ] {
        let uri = format!(
            "/zarr/statistics?url={}&variable=v&{query}",
            tmp.0.display()
        );
        let (status, _, bytes) = zarr_req(
            &engine,
            Method::POST,
            &uri,
            Some(("content-type", "application/json")),
            Bytes::from(feature.to_string()),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{uri}: {bytes:?}");
        let doc: Value = serde_json::from_slice(&bytes).unwrap();
        let band = doc["properties"]["statistics"]
            .as_object()
            .unwrap()
            .values()
            .next()
            .unwrap();
        assert_eq!(
            band["count"].as_f64(),
            Some(f64::from(count)),
            "{uri}: {doc}"
        );
    }
}
