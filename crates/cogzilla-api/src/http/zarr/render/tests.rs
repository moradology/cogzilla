use super::super::test_fixtures::{make_temp_dir, parse_zarr_q, write_geo_zarr_v3};
use super::*;
use http_body_util::BodyExt;
use hyper::StatusCode;

#[test]
fn resolve_zarr_tile_size_handles_scale_explicit_default_and_bounds() {
    let q_default = parse_zarr_q("url=file:///tmp/x.zarr");
    assert_eq!(
        resolve_zarr_tile_size(&q_default, "WebMercatorQuad", 256, None).unwrap(),
        256
    );
    assert_eq!(
        resolve_zarr_tile_size(&q_default, "WebMercatorQuad", 256, Some(1)).unwrap(),
        256
    );
    assert_eq!(
        resolve_zarr_tile_size(&q_default, "WebMercatorQuad", 256, Some(2)).unwrap(),
        512
    );
    assert_eq!(
        resolve_zarr_tile_size(&q_default, "WebMercatorQuad", 256, Some(4)).unwrap(),
        1024
    );

    // Out-of-range scales rejected.
    for bad_scale in [0, 5, 99] {
        let err = resolve_zarr_tile_size(&q_default, "WebMercatorQuad", 256, Some(bad_scale))
            .unwrap_err();
        assert!(
            matches!(err, ZarrError::InvalidSelection { .. }),
            "scale {bad_scale}"
        );
        assert!(err.to_string().contains("expected 1..=4"));
    }

    // Scaled size exceeding max_tilesize rejected.
    let max_ts = crate::config::Config::global().max_tilesize;
    let err_overflow =
        resolve_zarr_tile_size(&q_default, "WebMercatorQuad", max_ts, Some(2)).unwrap_err();
    assert!(matches!(err_overflow, ZarrError::InvalidSelection { .. }));
    assert!(err_overflow.to_string().contains("exceeds maximum"));

    // Zero base tile size rejected.
    let err_zero = resolve_zarr_tile_size(&q_default, "WebMercatorQuad", 0, None).unwrap_err();
    assert!(matches!(err_zero, ZarrError::InvalidSelection { .. }));

    // Explicit tilesize parameter overrides base_tile_size when scale is None.
    let q_explicit = parse_zarr_q("url=file:///tmp/x.zarr&tilesize=512");
    assert_eq!(
        resolve_zarr_tile_size(&q_explicit, "WebMercatorQuad", 256, None).unwrap(),
        512
    );

    // Invalid tilesize query parameter surfaces as InvalidSelection.
    let q_bad = parse_zarr_q("url=file:///tmp/x.zarr&tilesize=notanumber");
    let err_bad = resolve_zarr_tile_size(&q_bad, "WebMercatorQuad", 256, None).unwrap_err();
    assert!(matches!(err_bad, ZarrError::InvalidSelection { .. }));
}

#[tokio::test]
async fn try_build_zarr_render_plan_selects_expected_styles_and_filters_formats_and_epsg() {
    use cogzilla_tiler::RenderStyle;
    let try_build_zarr_render_plan = |reader: &ServerZarrReader,
                                      q: &ZarrQuery,
                                      spec: &ZarrRenderSpec,
                                      fmt: OutputFormat,
                                      epsg: u16| {
        cogzilla_tiler::zarr::try_build_zarr_render_plan(
            &q.to_render_opts(),
            spec,
            reader.asset.dtype.is_complex() && !reader.selection.is_temporal(),
            fmt,
            epsg,
        )
    };
    let tmp = make_temp_dir("render_plan");
    let vals: [f32; 16] = std::array::from_fn(|i| 10.0 + i as f32);
    let url = write_geo_zarr_v3(&tmp.0, &vals);
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let base_q = parse_zarr_q(&format!("url={url}&variable=band"));
    let reader = open_zarr_reader(&engine, &base_q, true, false)
        .await
        .unwrap();
    let base_spec = zarr_render_spec_from_query(&base_q).unwrap();

    // Unsupported formats & EPSGs return None.
    assert!(
        try_build_zarr_render_plan(&reader, &base_q, &base_spec, OutputFormat::Npy, 3857).is_none()
    );
    assert!(
        try_build_zarr_render_plan(&reader, &base_q, &base_spec, OutputFormat::RawF32, 3857)
            .is_none()
    );
    assert!(
        try_build_zarr_render_plan(&reader, &base_q, &base_spec, OutputFormat::Png, 32610)
            .is_none()
    );

    // SingleBand default on EPSG:3857 and EPSG:4326.
    for epsg in [3857u16, 4326] {
        let plan =
            try_build_zarr_render_plan(&reader, &base_q, &base_spec, OutputFormat::Png, epsg)
                .unwrap();
        assert!(matches!(
            plan.style,
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 255.0),
                ..
            }
        ));
    }

    // Expression -> ExprVm.
    let q_expr = parse_zarr_q(&format!(
        "url={url}&variable=band&expression=b1*2&rescale=0,100"
    ));
    let spec_expr = zarr_render_spec_from_query(&q_expr).unwrap();
    let plan_expr =
        try_build_zarr_render_plan(&reader, &q_expr, &spec_expr, OutputFormat::RawRgba, 4326)
            .unwrap();
    assert!(matches!(
        plan_expr.style,
        RenderStyle::ExprVm {
            rescale: (0.0, 100.0),
            ..
        }
    ));

    // DEM stencil (hillshade) -> Dem with default rescale.
    let q_hs = parse_zarr_q(&format!("url={url}&variable=band&algorithm=hillshade"));
    let spec_hs = zarr_render_spec_from_query(&q_hs).unwrap();
    let plan_hs =
        try_build_zarr_render_plan(&reader, &q_hs, &spec_hs, OutputFormat::Png, 3857).unwrap();
    assert!(matches!(
        plan_hs.style,
        RenderStyle::Dem { band_1based: 1, .. }
    ));

    // Shaded relief -> Dem defaulting colormap to terrain unless explicit.
    let q_sr = parse_zarr_q(&format!("url={url}&variable=band&algorithm=shaded_relief"));
    let spec_sr = zarr_render_spec_from_query(&q_sr).unwrap();
    let plan_sr =
        try_build_zarr_render_plan(&reader, &q_sr, &spec_sr, OutputFormat::Png, 3857).unwrap();
    match plan_sr.style {
        RenderStyle::Dem { colormap, .. } => {
            assert_eq!(
                colormap,
                "terrain"
                    .parse::<ColormapName>()
                    .unwrap_or(ColormapName::Viridis)
            );
        }
        other => panic!("expected Dem style for shaded_relief, got {other:?}"),
    }

    // TerrainRGB -> Terrain.
    let q_trgb = parse_zarr_q(&format!("url={url}&variable=band&algorithm=terrainrgb"));
    let spec_trgb = zarr_render_spec_from_query(&q_trgb).unwrap();
    let plan_trgb =
        try_build_zarr_render_plan(&reader, &q_trgb, &spec_trgb, OutputFormat::Png, 3857).unwrap();
    assert!(matches!(
        plan_trgb.style,
        RenderStyle::Terrain { band_1based: 1, .. }
    ));

    // Speckle (lee) without expression -> Speckle; with expression -> None.
    let q_lee = parse_zarr_q(&format!("url={url}&variable=band&algorithm=lee"));
    let spec_lee = zarr_render_spec_from_query(&q_lee).unwrap();
    let plan_lee =
        try_build_zarr_render_plan(&reader, &q_lee, &spec_lee, OutputFormat::Png, 3857).unwrap();
    assert!(matches!(plan_lee.style, RenderStyle::Speckle { .. }));

    let q_lee_expr = parse_zarr_q(&format!(
        "url={url}&variable=band&algorithm=lee&expression=b1*2"
    ));
    let spec_lee_expr = zarr_render_spec_from_query(&q_lee_expr).unwrap();
    assert!(
        try_build_zarr_render_plan(
            &reader,
            &q_lee_expr,
            &spec_lee_expr,
            OutputFormat::Png,
            3857
        )
        .is_none()
    );

    // Vector algorithm (isobands) -> None (not a raster RenderPlan).
    let q_vec = parse_zarr_q(&format!("url={url}&variable=band&algorithm=isobands"));
    let spec_vec = zarr_render_spec_from_query(&q_vec).unwrap();
    assert!(
        try_build_zarr_render_plan(&reader, &q_vec, &spec_vec, OutputFormat::Png, 3857).is_none()
    );

    // Complex phase mode defaults colormap to twilight unless explicitly overridden.
    let q_phase = parse_zarr_q(&format!("url={url}&variable=band&complex_mode=phase"));
    let spec_phase = zarr_render_spec_from_query(&q_phase).unwrap();
    let plan_phase =
        try_build_zarr_render_plan(&reader, &q_phase, &spec_phase, OutputFormat::Png, 4326)
            .unwrap();
    match plan_phase.style {
        RenderStyle::Complex { mode, colormap, .. } => {
            assert_eq!(mode, ComplexMode::Phase);
            assert_eq!(
                colormap,
                "twilight"
                    .parse::<ColormapName>()
                    .unwrap_or(ColormapName::Viridis)
            );
        }
        other => panic!("expected Complex style, got {other:?}"),
    }
}

#[tokio::test]
async fn handle_point_and_tile_and_bbox_validate_inputs_before_opening_store() {
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));

    // handle_point rejects algorithms, invalid complex_mode, invalid expressions, and bad coords.
    let q_alg = parse_zarr_q("url=file:///nonexistent.zarr&algorithm=hillshade");
    let err = handle_point(&engine, &q_alg, "1.0,2.0").await.unwrap_err();
    assert!(matches!(
        err,
        TilerError::Zarr(ZarrError::InvalidSelection { .. })
    ));
    assert!(err.to_string().contains("not supported on /zarr/point"));

    let q_cx = parse_zarr_q("url=file:///nonexistent.zarr&complex_mode=bogus");
    let err = handle_point(&engine, &q_cx, "1.0,2.0").await.unwrap_err();
    assert!(matches!(
        err,
        TilerError::Zarr(ZarrError::InvalidSelection { .. })
    ));

    let q_expr = parse_zarr_q("url=file:///nonexistent.zarr&expression=b1+");
    assert!(handle_point(&engine, &q_expr, "1.0,2.0").await.is_err());

    let q_ok = parse_zarr_q("url=file:///nonexistent.zarr");
    assert!(handle_point(&engine, &q_ok, "not_a_pair").await.is_err());

    // handle_tile rejects unknown TMS, invalid z/x/y, out-of-range zoom, and multiple bidx.
    let err_tms = handle_tile(
        &engine,
        &q_ok,
        &ZarrTileReq {
            path: "/zarr/tiles/NoSuchTMS/0/0/0.png",
            tms_id: "NoSuchTMS",
            zs: "0",
            xs: "0",
            ys: "0.png",
            raw_query: "",
            if_none_match: None,
        },
    )
    .await
    .unwrap_err();
    assert!(matches!(
        err_tms,
        TilerError::Zarr(ZarrError::InvalidSelection { .. })
    ));

    let err_coord = handle_tile(
        &engine,
        &q_ok,
        &ZarrTileReq {
            path: "/zarr/tiles/WebMercatorQuad/abc/0/0.png",
            tms_id: "WebMercatorQuad",
            zs: "abc",
            xs: "0",
            ys: "0.png",
            raw_query: "",
            if_none_match: None,
        },
    )
    .await
    .unwrap_err();
    assert!(matches!(
        err_coord,
        TilerError::Zarr(ZarrError::InvalidSelection { .. })
    ));

    let err_zoom = handle_tile(
        &engine,
        &q_ok,
        &ZarrTileReq {
            path: "/zarr/tiles/WebMercatorQuad/99/0/0.png",
            tms_id: "WebMercatorQuad",
            zs: "99",
            xs: "0",
            ys: "0.png",
            raw_query: "",
            if_none_match: None,
        },
    )
    .await
    .unwrap_err();
    assert!(matches!(
        err_zoom,
        TilerError::Zarr(ZarrError::NotFound { .. })
    ));

    let q_multi_bidx = parse_zarr_q("url=file:///nonexistent.zarr&bidx=1&bidx=2");
    let err_bidx = handle_tile(
        &engine,
        &q_multi_bidx,
        &ZarrTileReq {
            path: "/zarr/tiles/WebMercatorQuad/0/0/0.png",
            tms_id: "WebMercatorQuad",
            zs: "0",
            xs: "0",
            ys: "0.png",
            raw_query: "",
            if_none_match: None,
        },
    )
    .await
    .unwrap_err();
    assert!(matches!(
        err_bidx,
        TilerError::Zarr(ZarrError::InvalidSelection { .. })
    ));

    // handle_bbox rejects malformed bbox string before opening store.
    let err_bbox = handle_bbox(&engine, &q_ok, "1,2,3", None, Some("png"), "", None)
        .await
        .unwrap_err();
    assert!(matches!(
        err_bbox,
        TilerError::Zarr(ZarrError::InvalidSelection { .. })
    ));
}

#[tokio::test]
async fn render_zarr_raw_f32_and_handlers_work_end_to_end_on_local_store() {
    let tmp = make_temp_dir("e2e");
    let vals: [f32; 16] = std::array::from_fn(|i| 10.0 + (i as f32) * 5.0);
    let url = write_geo_zarr_v3(&tmp.0, &vals);
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));

    // 1. handle_point returns expected sampled value at pixel center (0.5, 3.5) -> vals[0] = 10.0.
    let q_pt = parse_zarr_q(&format!("url={url}&variable=band"));
    let resp = handle_point(&engine, &q_pt, "0.5,3.5").await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let doc: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let sampled = doc["values"][0].as_f64().unwrap();
    assert!(
        (sampled - 10.0).abs() < 1e-4,
        "expected ~10.0, got {sampled}"
    );

    // 2. handle_preview returns 200 PNG with geo headers and ETag; matching If-None-Match returns 304.
    let raw_q = format!("url={url}&variable=band&rescale=0,100");
    let q_prev = parse_zarr_q(&raw_q);
    let resp_prev = handle_preview(&engine, &q_prev, Some((8, 8)), Some("png"), &raw_q, None)
        .await
        .unwrap();
    assert_eq!(resp_prev.status(), StatusCode::OK);
    assert!(resp_prev.headers().contains_key("content-bbox"));
    let etag = resp_prev
        .headers()
        .get("etag")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let bytes_prev = resp_prev.into_body().collect().await.unwrap().to_bytes();
    assert!(bytes_prev.starts_with(b"\x89PNG"));

    let resp_304 = handle_preview(
        &engine,
        &q_prev,
        Some((8, 8)),
        Some("png"),
        &raw_q,
        Some(&etag),
    )
    .await
    .unwrap();
    assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);

    // 3. handle_bbox with raw f32 + expression evaluates pointwise expression into little-endian f32 bytes.
    let raw_q_f32 = format!("url={url}&variable=band&expression=b1*2");
    let q_f32 = parse_zarr_q(&raw_q_f32);
    let resp_f32 = handle_bbox(
        &engine,
        &q_f32,
        "0,0,4,4",
        Some((4, 4)),
        Some("f32"),
        &raw_q_f32,
        None,
    )
    .await
    .unwrap();
    assert_eq!(resp_f32.status(), StatusCode::OK);
    let f32_bytes = resp_f32.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(f32_bytes.len(), 16 * 4);
    let first_val = f32::from_le_bytes(f32_bytes[0..4].try_into().unwrap());
    assert!(
        (first_val - 20.0).abs() < 1e-3,
        "expected ~20.0, got {first_val}"
    );

    // 4. render_raw_f32 rejects vector algorithms with InvalidSelection.
    let q_vec = parse_zarr_q(&format!("url={url}&variable=band&algorithm=isobands"));
    let reader = open_zarr_reader(&engine, &q_vec, true, false)
        .await
        .unwrap();
    let spec_vec = zarr_render_spec_from_query(&q_vec).unwrap();
    let err_vec = reader
        .render_raw_f32(
            &CrsModel::WGS84,
            [0.0, 0.0, 4.0, 4.0],
            4326,
            4,
            4,
            None,
            &q_vec.to_render_opts(),
            spec_vec,
        )
        .await
        .unwrap_err();
    assert!(matches!(err_vec, ZarrError::InvalidSelection { .. }));

    // 5. handle_get_contours returns valid GeoJSON FeatureCollection.
    let raw_q_cnt = format!("url={url}&variable=band&increment=20");
    let q_cnt = parse_zarr_q(&raw_q_cnt);
    let resp_cnt = handle_get_contours(&engine, &q_cnt, &raw_q_cnt, None)
        .await
        .unwrap();
    assert_eq!(resp_cnt.status(), StatusCode::OK);
    let cnt_bytes = resp_cnt.into_body().collect().await.unwrap().to_bytes();
    let cnt_doc: serde_json::Value = serde_json::from_slice(&cnt_bytes).unwrap();
    assert_eq!(cnt_doc["type"], "FeatureCollection");
}

#[tokio::test]
async fn preview_builds_one_render_spec_with_auto_rescale() {
    use super::super::query::RENDER_SPEC_BUILDS;

    let tmp = make_temp_dir("preview_single_spec");
    let url = write_geo_zarr_v3(&tmp.0, &std::array::from_fn(|i| i as f32));
    let q = parse_zarr_q(&format!("url={url}&variable=band&rescale=auto"));
    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let before = RENDER_SPEC_BUILDS.get();
    let response = handle_preview(&engine, &q, Some((4, 4)), Some("png"), "", None)
        .await
        .unwrap();
    assert_eq!(response.status(), hyper::StatusCode::OK);
    assert_eq!(RENDER_SPEC_BUILDS.get() - before, 1);
}
