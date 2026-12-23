use super::*;
use crate::http::RequestCtx;
use crate::http::query::parse_query;
use cogzilla_tiler::Selection;
use http_body_util::{BodyExt, Full};
use hyper::{Request, StatusCode};

/// Returns the same scenes for every query.
struct FixedCatalog(Vec<String>);
impl SceneCatalog for FixedCatalog {
    fn query_bbox_3857(&self, _min_x: f64, _min_y: f64, _max_x: f64, _max_y: f64) -> Vec<String> {
        self.0.clone()
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn query_bbox_3857_in_datetime_async<'a>(
        &'a self,
        _min_x: f64,
        _min_y: f64,
        _max_x: f64,
        _max_y: f64,
        _range: &'a cogzilla_catalog::datetime::DatetimeRange,
        _grid: Option<SampleGrid>,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = Result<Vec<String>, cogzilla_catalog::CatalogError>>
                + Send
                + 'a,
        >,
    > {
        Box::pin(async move { Ok(self.0.clone()) })
    }
}

fn test_spec(fmt: OutputFormat, ct: &'static str, auto_fmt: bool) -> TemporalOutputSpec {
    TemporalOutputSpec {
        out_w: 2,
        out_h: 2,
        bbox: [0.0, 0.0, 100.0, 100.0],
        epsg: 3857,
        fmt,
        ct,
        auto_fmt,
    }
}

#[test]
fn parse_window_specs_validates_windows_expressions_and_errors() {
    let pq = parse_query(Some(
        "datetime_a=2024-01-01T00:00:00Z/2024-01-31T00:00:00Z&datetime_b=2024-06-01T00:00:00Z/2024-06-30T00:00:00Z&pixel_selection_a=first&pixel_selection_b=median&expression=t2_b1-t1_b1",
    ));
    let windows = parse_window_specs(&pq).expect("valid dual-window spec");
    assert_eq!(windows.len(), 2);
    assert_eq!(windows[0].selection, Selection::First);
    assert_eq!(windows[1].selection, Selection::Median);

    // Missing expression is rejected.
    let pq_no_expr = parse_query(Some(
        "datetime_a=2024-01-01T00:00:00Z/2024-01-31T00:00:00Z&datetime_b=2024-06-01T00:00:00Z/2024-06-30T00:00:00Z",
    ));
    let err = parse_window_specs(&pq_no_expr).unwrap_err();
    assert!(
        matches!(err, TilerError::BadRequest(_)),
        "expected BadRequest, got {err:?}"
    );

    // Invalid datetime string (missing datetime_b) is rejected.
    let pq_bad_dt = parse_query(Some(
        "datetime_a=2024-01-01T00:00:00Z/2024-01-31T00:00:00Z&expression=t2_b1-t1_b1",
    ));
    let err_dt = parse_window_specs(&pq_bad_dt).unwrap_err();
    assert!(
        matches!(err_dt, TilerError::BadRequest(_)),
        "expected BadRequest, got {err_dt:?}"
    );
}

#[test]
fn parse_window_specs_rejects_algorithm() {
    let pq = parse_query(Some(
        "datetime_a=2024-01-01T00:00:00Z/2024-01-31T00:00:00Z&datetime_b=2024-06-01T00:00:00Z/2024-06-30T00:00:00Z&expression=t2_b1-t1_b1&algorithm=hillshade",
    ));
    let err = parse_window_specs(&pq).unwrap_err();
    assert!(
        matches!(err, TilerError::BadRequest(ref msg) if msg.contains("algorithm is not supported")),
        "expected BadRequest rejecting algorithm, got {err:?}"
    );
}

#[test]
fn temporal_raster_opts_requires_expression_and_forwards_fields() {
    let pq_empty = parse_query(None);
    let err = temporal_raster_opts(&pq_empty).unwrap_err();
    assert!(
        matches!(err, TilerError::BadRequest(ref msg) if msg.contains("?expression=")),
        "expected BadRequest mentioning ?expression=, got {err:?}"
    );

    let pq = parse_query(Some(
        "expression=t2_b1-t1_b1&bidx=1,2&unscale=true&nodata=-9999",
    ));
    let opts = temporal_raster_opts(&pq).expect("valid temporal raster opts");
    assert_eq!(opts.expr_raw, "t2_b1-t1_b1");
    assert_eq!(opts.bidx, &[1, 2]);
    assert!(opts.unscale);
    assert_eq!(opts.nodata, Some(-9999.0));
    assert_eq!(opts.max_median_buffer_bytes, MAX_MEDIAN_BUFFER_BYTES);
}

#[test]
fn encode_temporal_selected_output_handles_raw_geotiff_npy_visual_and_invalid_bands() {
    let pq = parse_query(Some("rescale=0,10"));

    // RawF32 -> raw f32 payload (4 pixels * 4 bytes = 16 bytes when return_mask=false).
    let pq_no_mask = parse_query(Some("return_mask=false&rescale=0,10"));
    let sel_1b = Selected {
        bands: 1,
        values: vec![1.0, 2.0, 3.0, 4.0],
    };
    let (raw_bytes, raw_ct) = encode_temporal_selected_output(
        sel_1b.clone(),
        &test_spec(OutputFormat::RawF32, "application/octet-stream", false),
        &pq_no_mask,
    )
    .unwrap();
    assert_eq!(raw_ct, "application/octet-stream");
    assert_eq!(raw_bytes.len(), 16);

    // RawF32 with GEOTIFF_CONTENT_TYPE -> GeoTIFF bytes (TIFF magic header II*\0 or MM\0*).
    let (tif_bytes, tif_ct) = encode_temporal_selected_output(
        sel_1b.clone(),
        &test_spec(
            OutputFormat::RawF32,
            crate::http::format::GEOTIFF_CONTENT_TYPE,
            false,
        ),
        &pq,
    )
    .unwrap();
    assert_eq!(tif_ct, crate::http::format::GEOTIFF_CONTENT_TYPE);
    assert!(
        tif_bytes.starts_with(b"II*\0") || tif_bytes.starts_with(b"MM\0*"),
        "expected TIFF header"
    );

    // Npy -> NumPy header (\x93NUMPY).
    let (npy_bytes, npy_ct) = encode_temporal_selected_output(
        sel_1b.clone(),
        &test_spec(OutputFormat::Npy, "application/x-npy", false),
        &pq,
    )
    .unwrap();
    assert_eq!(npy_ct, "application/x-npy");
    assert!(
        npy_bytes.starts_with(b"\x93NUMPY"),
        "expected NPY magic header"
    );

    // Unsupported band count (2 bands) for PNG visual output -> BadRequest.
    let sel_2b = Selected {
        bands: 2,
        values: vec![1.0; 8],
    };
    let err = encode_temporal_selected_output(
        sel_2b,
        &test_spec(OutputFormat::Png, "image/png", false),
        &pq,
    )
    .unwrap_err();
    assert!(
        matches!(err, TilerError::BadRequest(ref msg) if msg.contains("unsupported expression band count 2")),
        "expected BadRequest for 2-band visual output, got {err:?}"
    );

    // 1-band PNG output -> valid PNG signature.
    let (png1, ct1) = encode_temporal_selected_output(
        sel_1b.clone(),
        &test_spec(OutputFormat::Png, "image/png", false),
        &pq,
    )
    .unwrap();
    assert_eq!(ct1, "image/png");
    assert!(png1.starts_with(b"\x89PNG\r\n\x1a\n"));

    // 3-band RGB PNG output -> valid PNG signature.
    let sel_3b = Selected {
        bands: 3,
        values: vec![5.0; 12],
    };
    let (png3, ct3) = encode_temporal_selected_output(
        sel_3b,
        &test_spec(OutputFormat::Png, "image/png", false),
        &pq,
    )
    .unwrap();
    assert_eq!(ct3, "image/png");
    assert!(png3.starts_with(b"\x89PNG\r\n\x1a\n"));

    // auto_fmt=true produces valid PNG or JPEG bytes.
    let (auto_bytes, auto_ct) = encode_temporal_selected_output(
        sel_1b,
        &test_spec(OutputFormat::Png, "image/png", true),
        &pq,
    )
    .unwrap();
    assert!(auto_ct == "image/png" || auto_ct == "image/jpeg");
    assert!(!auto_bytes.is_empty());
}

#[tokio::test]
async fn render_temporal_mosaic_tile_returns_bad_request_and_no_content_for_empty_catalog() {
    let engine = TileEngine::new(1024 * 1024);
    let catalog: Arc<dyn SceneCatalog> = Arc::new(FixedCatalog(Vec::new()));

    // Missing expression -> 400 Bad Request.
    let pq_bad = parse_query(Some(
        "datetime_a=2024-01-01T00:00:00Z/2024-01-31T00:00:00Z&datetime_b=2024-06-01T00:00:00Z/2024-06-30T00:00:00Z",
    ));
    let resp_bad = render_temporal_mosaic_tile(
        &engine,
        Arc::clone(&catalog),
        &TemporalTileReq {
            tms: "WebMercatorQuad",
            z: 0,
            x: 0,
            y: 0,
            sc: None,
            ext: Some("png"),
            path: "/mosaic/tiles/WebMercatorQuad/0/0/0.png",
            raw_query: "",
            if_none_match: None,
        },
        &pq_bad,
    )
    .await;
    assert_eq!(resp_bad.status(), StatusCode::BAD_REQUEST);

    // Valid dual-window query against empty catalog -> 204 No Content with geo headers attached.
    let raw_q = "datetime_a=2024-01-01T00:00:00Z/2024-01-31T00:00:00Z&datetime_b=2024-06-01T00:00:00Z/2024-06-30T00:00:00Z&expression=t2_b1-t1_b1";
    let pq_ok = parse_query(Some(raw_q));
    let resp_empty = render_temporal_mosaic_tile(
        &engine,
        catalog,
        &TemporalTileReq {
            tms: "WebMercatorQuad",
            z: 0,
            x: 0,
            y: 0,
            sc: None,
            ext: Some("png"),
            path: "/mosaic/tiles/WebMercatorQuad/0/0/0.png",
            raw_query: raw_q,
            if_none_match: None,
        },
        &pq_ok,
    )
    .await;
    assert_eq!(resp_empty.status(), StatusCode::NO_CONTENT);
}

#[tokio::test]
async fn handle_catalog_subroute_rejects_unknown_route_bad_bbox_and_invalid_feature_geojson() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    let catalog: Arc<dyn SceneCatalog> = Arc::new(FixedCatalog(Vec::new()));

    // Unknown subroute -> 404 Not Found.
    let resp_404 = handle_catalog_subroute(
        RequestCtx {
            engine: &engine,
            path: "/mosaic/unknown",
            raw_query: "",
            #[cfg(feature = "pgstac")]
            query_pairs: &[],
            host: "http://localhost:8080",
            forwarded_prefix: "",
            if_none_match: None,
        },
        Arc::clone(&catalog),
        Method::GET,
        &["unknown"],
        parse_query(None),
        Request::new(Full::new(Bytes::new())),
    )
    .await;
    assert_eq!(resp_404.status(), StatusCode::NOT_FOUND);

    // Invalid bbox segment -> 400 Bad Request.
    let resp_bad_bbox = handle_catalog_subroute(
        RequestCtx {
            engine: &engine,
            path: "/mosaic/bbox/not-a-bbox",
            raw_query: "",
            #[cfg(feature = "pgstac")]
            query_pairs: &[],
            host: "http://localhost:8080",
            forwarded_prefix: "",
            if_none_match: None,
        },
        Arc::clone(&catalog),
        Method::GET,
        &["bbox", "not-a-bbox"],
        parse_query(None),
        Request::new(Full::new(Bytes::new())),
    )
    .await;
    assert_eq!(resp_bad_bbox.status(), StatusCode::BAD_REQUEST);
    let bbox_body = resp_bad_bbox
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes();
    assert!(String::from_utf8_lossy(&bbox_body).contains("invalid bbox"));

    // Invalid JSON body on POST /feature -> 400 Bad Request.
    let resp_bad_feat = handle_catalog_subroute(
        RequestCtx {
            engine: &engine,
            path: "/mosaic/feature.png",
            raw_query: "",
            #[cfg(feature = "pgstac")]
            query_pairs: &[],
            host: "http://localhost:8080",
            forwarded_prefix: "",
            if_none_match: None,
        },
        Arc::clone(&catalog),
        Method::POST,
        &["feature.png"],
        parse_query(None),
        Request::new(Full::new(Bytes::from_static(b"{not-json"))),
    )
    .await;
    assert_eq!(resp_bad_feat.status(), StatusCode::BAD_REQUEST);
    let feat_body = resp_bad_feat
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes();
    assert!(String::from_utf8_lossy(&feat_body).contains("invalid GeoJSON"));

    // Regression test: valid 2-segment bitemporal bbox without explicit dimensions must not panic.
    let raw_q = "datetime_a=2024-01-01T00:00:00Z/2024-01-31T00:00:00Z&datetime_b=2024-06-01T00:00:00Z/2024-06-30T00:00:00Z&expression=t2_b1-t1_b1";
    let resp_bbox_2seg = handle_catalog_subroute(
        RequestCtx {
            engine: &engine,
            path: "/mosaic/bbox/-10,-10,10,10.png",
            raw_query: raw_q,
            #[cfg(feature = "pgstac")]
            query_pairs: &[],
            host: "http://localhost:8080",
            forwarded_prefix: "",
            if_none_match: None,
        },
        catalog,
        Method::GET,
        &["bbox", "-10,-10,10,10.png"],
        parse_query(Some(raw_q)),
        Request::new(Full::new(Bytes::new())),
    )
    .await;
    assert_eq!(resp_bbox_2seg.status(), StatusCode::NOT_FOUND);
}

#[test]
fn validate_bitemporal_quality_selection_covers_all_combinations() {
    // Global median + window B quality_high without quality_expr -> error.
    let pq = parse_query(Some(
        "pixel_selection=median&pixel_selection_b=quality_high",
    ));
    assert!(validate_bitemporal_quality_selection(&pq, 2).is_err());

    // Global median + window B quality_high with quality_expr -> ok.
    let pq = parse_query(Some(
        "pixel_selection=median&pixel_selection_b=quality_high&quality_expr=b1",
    ));
    assert!(validate_bitemporal_quality_selection(&pq, 2).is_ok());

    // Global quality_high overridden on all active windows by first/median + quality_expr -> error
    // reporting the active window selections rather than the overridden global selection.
    let pq = parse_query(Some(
        "pixel_selection=quality_high&pixel_selection_a=first&pixel_selection_b=median&quality_expr=b1",
    ));
    let err = validate_bitemporal_quality_selection(&pq, 2).unwrap_err();
    assert!(
        err.contains("first, median"),
        "expected active selections in error, got: {err}"
    );
    assert!(
        !err.contains("got quality_high"),
        "should not report overridden global selection: {err}"
    );

    // Global quality_high overridden on all active windows without quality_expr -> ok.
    let pq = parse_query(Some(
        "pixel_selection=quality_high&pixel_selection_a=first&pixel_selection_b=median",
    ));
    assert!(validate_bitemporal_quality_selection(&pq, 2).is_ok());

    // Unused window C quality_high is ignored when only 2 windows are present.
    let pq = parse_query(Some("pixel_selection=first&pixel_selection_c=quality_high"));
    assert!(validate_bitemporal_quality_selection(&pq, 2).is_ok());
    // Same query with 3 windows requires quality_expr.
    assert!(validate_bitemporal_quality_selection(&pq, 3).is_err());

    // Unused window C quality_high does not justify quality_expr when only 2 windows are present.
    let pq = parse_query(Some(
        "pixel_selection=first&pixel_selection_c=quality_high&quality_expr=b1",
    ));
    assert!(validate_bitemporal_quality_selection(&pq, 2).is_err());
    assert!(validate_bitemporal_quality_selection(&pq, 3).is_ok());

    // Plain non-quality selections without quality_expr -> ok; with quality_expr (including blank) -> error.
    let pq = parse_query(Some("pixel_selection=first&pixel_selection_b=median"));
    assert!(validate_bitemporal_quality_selection(&pq, 2).is_ok());
    let pq = parse_query(Some(
        "pixel_selection=first&pixel_selection_b=median&quality_expr=b1",
    ));
    assert!(validate_bitemporal_quality_selection(&pq, 2).is_err());
    let pq_blank = parse_query(Some("pixel_selection=first&quality_expr="));
    assert!(validate_bitemporal_quality_selection(&pq_blank, 2).is_err());

    // parse_window_specs validates repeatable datetime= windows and per-window overrides.
    let pq_rep_ok = parse_query(Some(
        "datetime=2024-01-01/2024-01-31&datetime=2024-02-01/2024-02-28&pixel_selection_b=quality_high&quality_expr=b1&expression=t2_b1-t1_b1",
    ));
    let wins = parse_window_specs(&pq_rep_ok).expect("valid repeatable temporal windows");
    assert_eq!(wins.len(), 2);

    let pq_rep_missing = parse_query(Some(
        "datetime=2024-01-01/2024-01-31&datetime=2024-02-01/2024-02-28&pixel_selection_b=quality_high&expression=t2_b1-t1_b1",
    ));
    assert!(parse_window_specs(&pq_rep_missing).is_err());
}

#[test]
fn encode_temporal_selected_output_applies_inline_custom_colormap() {
    let pq = parse_query(Some(r#"colormap={"1":[255,0,0,255],"2":[0,255,0,255]}"#));
    let sel = Selected {
        bands: 1,
        values: vec![1.0, 2.0, 1.0, 2.0],
    };
    let (rgba, ct) = encode_temporal_selected_output(
        sel,
        &test_spec(OutputFormat::RawRgba, "application/octet-stream", false),
        &pq,
    )
    .unwrap();
    assert_eq!(ct, "application/octet-stream");
    assert_eq!(
        rgba.as_ref(),
        &[
            255, 0, 0, 255, 0, 255, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255,
        ]
    );
}

/// Issue #3480: `first` stops at the scene that fills the tile. The scenes it never opened evict
/// the tile neither on every request, as unverified sources, nor when they are invalidated.
#[tokio::test]
async fn temporal_tile_stays_cached_when_first_selection_skips_scenes_3480() {
    let scene = |name| {
        crate::http::test_support::TempTestFile::write_geotiff(
            name,
            3857,
            [-20_037_508.0, -20_037_508.0, 20_037_508.0, 20_037_508.0],
            1,
            cogzilla_tiler::SampleType::Float32,
            &[1.0; 4],
            2,
            2,
        )
    };
    let files = [scene("temporal_read_3480"), scene("temporal_skipped_3480")];
    let uris: Vec<String> = files
        .iter()
        .map(|file| file.path.to_str().unwrap().to_owned())
        .collect();
    let catalog: Arc<dyn SceneCatalog> = Arc::new(FixedCatalog(uris.clone()));
    let engine = TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_tiler::CogStore::new(1024 * 1024)),
        4 * 1024 * 1024,
    );
    let raw_query =
        "datetime_a=2024-01-01/2024-01-31&datetime_b=2024-06-01/2024-06-30&expression=t2_b1-t1_b1";
    let pq = parse_query(Some(raw_query));
    let hits = || {
        engine
            .tile_cache
            .hits
            .load(std::sync::atomic::Ordering::Relaxed)
    };
    for expected_hits in [0, 1, 2] {
        let resp = render_temporal_mosaic_tile(
            &engine,
            Arc::clone(&catalog),
            &TemporalTileReq {
                tms: "WebMercatorQuad",
                z: 2,
                x: 1,
                y: 1,
                sc: None,
                ext: Some("npy"),
                path: "/mosaic/tiles/WebMercatorQuad/2/1/1.npy",
                raw_query,
                if_none_match: None,
            },
            &pq,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(hits(), expected_hits);
    }
    assert_eq!(
        engine.store.ensure_uris_fresh(&uris[1..]).await.unwrap(),
        cogzilla_tiler::UriFreshness::Unknown,
        "the second scene was never opened"
    );

    engine.store.invalidate_uri(&uris[1], None);
    engine.sync_tile_cache_epoch();
    assert!(engine.tile_cache.current_bytes() > 0);
    // The scene that was read still evicts the tile.
    engine.store.invalidate_uri(&uris[0], None);
    engine.sync_tile_cache_epoch();
    assert_eq!(engine.tile_cache.current_bytes(), 0);
}
