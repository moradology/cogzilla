use super::*;
use crate::http::query::{QueryParseError, parse_query as parse_query_opt};
use crate::pgstac_http::query_params::sample_grid_for_part;
use bytes::Bytes;

fn parse_query(raw: &str) -> ParsedQuery {
    parse_query_opt((!raw.is_empty()).then_some(raw))
}

fn pairs(raw: &str) -> Vec<(String, String)> {
    crate::http::query::parse_searches_request(raw).pairs
}

#[test]
fn query_pairs_decodes_and_skips_empty_segments() {
    assert!(pairs("").is_empty());
    assert_eq!(
        pairs("&&a=1&bare&&k%201=v%2F2&"),
        vec![
            ("a".to_string(), "1".to_string()),
            ("bare".to_string(), String::new()),
            ("k 1".to_string(), "v/2".to_string()),
        ]
    );
}

#[test]
fn plain_numbers_normalizes_python_spelled_numbers_and_drops_zero_dims() {
    let parsed = crate::http::query::parse_family_request(
        "/searches/abc/tiles/WebMercatorQuad/0/0/0.png",
        &["searches"],
        "tilesize=256.0&padding=100&width=0&buffer=1_0.5&assets=red",
    );
    let out = parsed.normalized_query.expect("expected normalized query");
    assert!(out.contains("tilesize=256"), "output: {out}");
    assert!(out.contains("padding=64"), "output: {out}");
    assert!(!out.contains("width=0"), "output: {out}");
    assert!(out.contains("buffer=10.5"), "output: {out}");
    assert!(out.contains("assets=red"), "output: {out}");
    assert_eq!(parsed.common.tile_size, 256);
    assert_eq!(parsed.common.buffer, 10.5);
    assert!(
        parsed
            .pairs
            .iter()
            .any(|(k, v)| k == "tilesize" && v == "256")
    );
    assert!(!parsed.pairs.iter().any(|(k, _)| k == "width"));
}

#[test]
fn tile_bounds_point_and_render_query_validation() {
    assert!(tile_bounds_error(&pairs("tilesize=256&padding=16&buffer=2.5")).is_none());
    assert_eq!(
        tile_bounds_error(&pairs("tilesize=0")).unwrap().status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        tile_bounds_error(&pairs("padding=1.5")).unwrap().status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        tile_bounds_error(&pairs("buffer=-1")).unwrap().status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );

    // point_query_error only validates resampling, nodata, unscale and ignores unrelated params.
    assert!(
        point_query_error(&pairs(
            "resampling=bilinear&nodata=0&unscale=true&colormap_name=bogus"
        ))
        .is_none()
    );
    assert_eq!(
        point_query_error(&pairs("resampling=bogus"))
            .unwrap()
            .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        point_query_error(&pairs("nodata=not_num"))
            .unwrap()
            .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        point_query_error(&pairs("unscale=maybe")).unwrap().status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );

    assert!(
        render_query_error(&pairs("resampling=cubic&pixel_selection=median&color_formula=Gamma%20RGB%201.5&colormap_name=viridis"))
            .is_none()
    );
    assert_eq!(
        render_query_error(&pairs("pixel_selection=bogus"))
            .unwrap()
            .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        render_query_error(&pairs("colormap_name=bogus"))
            .unwrap()
            .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        render_query_error(&pairs("algorithm=no_such_algo"))
            .unwrap()
            .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
}

#[tokio::test]
async fn strict_pgstac_preserves_duplicate_precedence_alias_422_and_non_render_scope() {
    use http_body_util::BodyExt;

    // 1. Duplicate colormap_name: earlier uppercase VIRIDIS overridden by final lowercase viridis.
    let dup_cm = crate::http::query::parse_searches_request(
        "assets=red&colormap_name=VIRIDIS&colormap_name=viridis",
    );
    assert!(check_mosaic_query(&dup_cm.common, &dup_cm.pairs).is_ok());

    // 2. Alias `resample=max` rejected with 422 and loc=["query", "resample"] (not 400).
    let bad_alias = crate::http::query::parse_searches_request("assets=red&resample=max");
    let err = check_mosaic_query(&bad_alias.common, &bad_alias.pairs)
        .err()
        .unwrap();
    assert_eq!(err.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let bytes = err.into_body().collect().await.unwrap().to_bytes();
    let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        body["detail"][0]["loc"],
        serde_json::json!(["query", "resample"])
    );

    // 3. Canonical `resampling=bilinear` takes precedence over `resample=max`.
    let canon =
        crate::http::query::parse_searches_request("assets=red&resample=max&resampling=bilinear");
    let mq = check_mosaic_query(&canon.common, &canon.pairs)
        .ok()
        .unwrap();
    assert_eq!(mq.resampling, ResampleMode::Bilinear);

    // 4. Non-rendering routes (point/info) ignore strict-only colormap_name=VIRIDIS.
    let non_render = crate::http::query::parse_searches_request("assets=red&colormap_name=VIRIDIS");
    assert!(non_render.common.errors.is_empty());
    assert!(point_query_error(&non_render.pairs).is_none());
}

#[test]
fn limits_lookup_grids_tms_and_resample_parsing() {
    assert!(parse_limits(&pairs("scan_limit=100&items_limit=10&time_limit=5")).is_ok());
    assert_eq!(
        parse_limits(&pairs("scan_limit=-1")).unwrap_err().status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );

    assert_eq!(parse_lookup(&pairs("")).unwrap(), Lookup::Configured);
    assert_eq!(
        parse_lookup(&pairs("item_lookup=lean")).unwrap(),
        Lookup::Lean
    );
    assert_eq!(
        parse_lookup(&pairs("item_lookup=geojsonsearch")).unwrap(),
        Lookup::Reference
    );
    assert_eq!(
        parse_lookup(&pairs("item_lookup=bogus"))
            .unwrap_err()
            .status(),
        StatusCode::BAD_REQUEST
    );

    let pq = parse_query("tile_size=512");
    assert!(tile_grid(None, &pq).is_some());
    assert!(tile_grid(Some(2), &pq).is_some());
    assert!(sample_grid_for_part(PartSize::Exact(128, 64), [0.0, 0.0, 1.0, 1.0]).is_some());
    assert!(
        sample_grid_for_part(
            PartSize::Query {
                max_size: Some(256),
                width: None,
                height: None
            },
            [0.0, 0.0, 2.0, 1.0],
        )
        .is_some()
    );

    assert!(check_tms("WebMercatorQuad").is_ok());
    assert_eq!(
        check_tms("NoSuchTms").unwrap_err().status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );

    assert_eq!(
        parse_resample(&pairs(""), "resampling").unwrap(),
        ResampleMode::Nearest
    );
    assert_eq!(
        parse_resample(&pairs("resampling=bilinear"), "resampling").unwrap(),
        ResampleMode::Bilinear
    );
    assert_eq!(
        parse_resample(&pairs("resampling=invalid"), "resampling")
            .unwrap_err()
            .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );

    assert!(tileset_format_error(&pairs("f=json")).is_none());
    assert!(tileset_format_error(&pairs("f=html")).is_none());
    assert_eq!(
        tileset_format_error(&pairs("f=xml")).unwrap().status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
}

#[test]
fn crs_checks_and_coordinate_transforms() {
    let pq_default = parse_query("");
    assert!(check_coord_crs(&pq_default, &pairs("")).is_ok());

    let pq_4326 = parse_query("coord_crs=EPSG:4326");
    assert!(check_coord_crs(&pq_4326, &pairs("coord_crs=EPSG:4326")).is_ok());

    let pq_3857 = parse_query("coord_crs=EPSG:3857");
    let err = check_coord_crs(&pq_3857, &pairs("coord_crs=EPSG:3857")).unwrap_err();
    assert_eq!(err.status(), StatusCode::BAD_REQUEST);

    let (lon, lat) = in_degrees(&pq_4326, &pairs(""), -122.4, 37.8).unwrap();
    assert!((lon - -122.4).abs() < 1e-6 && (lat - 37.8).abs() < 1e-6);

    let (lon0, lat0) = in_degrees(&pq_3857, &pairs("coord_crs=EPSG:3857"), 0.0, 0.0).unwrap();
    assert!(lon0.abs() < 1e-6 && lat0.abs() < 1e-6);

    assert!(!drawn_in_mercator(&pairs(""), false).unwrap());
    assert!(drawn_in_mercator(&pairs(""), true).unwrap());
    assert!(!drawn_in_mercator(&pairs("dst_crs=EPSG:4326"), true).unwrap());
    assert!(drawn_in_mercator(&pairs("dst_crs=EPSG:3857"), false).unwrap());
    assert_eq!(
        drawn_in_mercator(&pairs("dst_crs=EPSG:32610"), false)
            .unwrap_err()
            .status(),
        StatusCode::BAD_REQUEST
    );

    assert_eq!(
        resolve_coord_crs(&pq_3857, &pairs("")).unwrap(),
        (CrsModel::WEB_MERCATOR, 3857)
    );
    assert_eq!(
        resolve_coord_crs(&pq_4326, &pairs("")).unwrap(),
        (CrsModel::WGS84, 4326)
    );
    assert_eq!(
        resolve_coord_crs(&pq_default, &pairs("coord_crs=EPSG:3857")).unwrap(),
        (CrsModel::WEB_MERCATOR, 3857)
    );
    assert_eq!(
        resolve_coord_crs(&pq_default, &pairs("")).unwrap(),
        (CrsModel::WGS84, 4326)
    );
    assert_eq!(
        resolve_coord_crs(&pq_default, &pairs("coord_crs=invalid"))
            .unwrap_err()
            .status(),
        StatusCode::BAD_REQUEST
    );

    assert_eq!(
        resolve_dst_crs(&pairs(""), (CrsModel::WEB_MERCATOR, 3857)).unwrap(),
        (CrsModel::WEB_MERCATOR, 3857)
    );
    assert_eq!(
        resolve_dst_crs(&pairs("dst_crs=EPSG:4326"), (CrsModel::WEB_MERCATOR, 3857)).unwrap(),
        (CrsModel::WGS84, 4326)
    );
    assert_eq!(
        resolve_dst_crs(&pairs("dst_crs=invalid"), (CrsModel::WGS84, 4326))
            .unwrap_err()
            .status(),
        StatusCode::BAD_REQUEST
    );
}

#[test]
fn check_mosaic_query_and_renderer_assets_paths() {
    let raw = "assets=red&assets=nir&resampling=bilinear&reproject=cubic&pixel_selection=median";
    let mut pq = parse_query(raw);
    let p = pairs(raw);
    let mq = check_mosaic_query(&pq, &p).expect("valid mosaic query");
    assert_eq!(mq.assets.len(), 2);
    assert_eq!(mq.resampling, ResampleMode::Bilinear);
    assert_eq!(mq.reproject, ResampleMode::Cubic);
    assert_eq!(mq.selection, Some(Selection::Median));
    assert!(wants_planes(&pq, &mq));
    assert!(planes_read_all(&pq, &mq));
    let pq_nonplain = parse_query("assets=red&assets=nir&expression=where(red>0,nir,0)");
    assert!(!planes_read_all(&pq_nonplain, &mq));

    pq.bidx = vec![1, 2];
    let names = renderer_assets(&mut pq, &mq).expect("renderer assets");
    assert_eq!(names, vec!["red".to_string(), "nir".to_string()]);
    assert_eq!(pq.assets, names);

    // Incompatible quality_expr with non-quality selection -> 400
    let raw_bad_q = "assets=red&pixel_selection=first&quality_expr=b1";
    let pq_bad_q = parse_query(raw_bad_q);
    let err_q = check_mosaic_query(&pq_bad_q, &pairs(raw_bad_q))
        .err()
        .expect("incompatible quality_expr");
    assert_eq!(err_q.status(), StatusCode::BAD_REQUEST);

    // Invalid pixel_selection -> 422
    let raw_bad_ps = "assets=red&pixel_selection=bogus";
    let pq_bad_ps = parse_query(raw_bad_ps);
    let err_ps = check_mosaic_query(&pq_bad_ps, &pairs(raw_bad_ps))
        .err()
        .expect("invalid pixel_selection");
    assert_eq!(err_ps.status(), StatusCode::UNPROCESSABLE_ENTITY);

    // Bare asset name in expression is rejected (expects band-qualified names like nir_b1-red_b1)
    let pq_expr_ok = parse_query("assets=red&assets=nir&expression=nir_b1-red_b1");
    assert!(expression_names(&pq_expr_ok, &mq).is_ok());
    let pq_expr_bare = parse_query("assets=red&assets=nir&expression=nir-red");
    assert_eq!(
        expression_names(&pq_expr_bare, &mq).unwrap_err().status(),
        StatusCode::BAD_REQUEST
    );

    // parse_error maps QueryParseError to HTTP error response
    let err_resp = parse_error(&QueryParseError::invalid_value("rescale", "bad rescale"));
    assert!(err_resp.status().is_client_error());
}

#[test]
fn parse_zxy_tms_addr_point_coords_and_sizes() {
    assert_eq!(
        parse_zxy("0", "0", 0).unwrap(),
        Some(TileCoord::new(0, 0, 0))
    );
    assert_eq!(parse_zxy("0", "5", 0).unwrap(), None);
    assert_eq!(
        parse_zxy("abc", "0", 0).unwrap_err().status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );

    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    let addr = parse_tms_addr(tms, "1", "1", 0).unwrap().unwrap();
    assert_eq!((addr.x, addr.y), (1, 0));
    assert!(parse_tms_addr(tms, "0", "9", 0).unwrap().is_none());
    assert_eq!(
        parse_tms_addr(tms, "0", "bad", 0).err().unwrap().status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );

    assert_eq!(point_coords("-122.4,37.8").unwrap(), (-122.4, 37.8));
    assert_eq!(point_coords("-122.4%2C37.8").unwrap(), (-122.4, 37.8));
    assert!(point_coords("not-coords").is_err());

    let (sz, ext) = path_size("256x128.png", &pairs("")).unwrap();
    assert!(matches!(sz, PartSize::Exact(256, 128)));
    assert_eq!(ext, Some("png"));
    assert!(path_size("bad_dims", &pairs("")).is_err());

    assert!(format_error(Some("png")).is_none());
    assert!(format_error(Some("not_a_fmt")).is_some());

    let ps = part_size_from_query(&pairs("width=100&height=200")).unwrap();
    assert!(matches!(
        ps,
        PartSize::Query {
            width: Some(100),
            height: Some(200),
            ..
        }
    ));
    assert!(part_size_from_query(&pairs("width=0")).is_err());

    assert!(parse_assets(&pairs("assets=red")).is_ok());
}

#[test]
fn normalized_index_as_band_math_rewrites_only_eligible_queries() {
    let mut pq = parse_query("assets=red&assets=nir&algorithm=normalizedindex");
    assert!(normalized_index_as_band_math(&mut pq, Some("png")));
    assert_eq!(pq.algorithm, None);
    assert_eq!(pq.expr_raw.as_deref(), Some("(b2-b1)/(b2+b1)"));
    assert_eq!(pq.rescale, vec![RescaleSpec::Numeric(-1.0, 1.0)]);

    // Does not inject default rescale for tif/npy
    let mut pq_tif = parse_query("assets=red&assets=nir&algorithm=normalizedindex");
    assert!(normalized_index_as_band_math(&mut pq_tif, Some("tif")));
    assert!(pq_tif.rescale.is_empty());

    // Preserves caller-provided rescale
    let mut pq_rescaled =
        parse_query("assets=red&assets=nir&algorithm=normalizedindex&rescale=0,1");
    assert!(normalized_index_as_band_math(&mut pq_rescaled, Some("png")));
    assert_eq!(pq_rescaled.rescale, vec![RescaleSpec::Numeric(0.0, 1.0)]);

    // Skips raw/bin/f32, single asset, or existing expression
    let mut pq_f32 = parse_query("assets=red&assets=nir&algorithm=normalizedindex");
    assert!(!normalized_index_as_band_math(&mut pq_f32, Some("f32")));
    assert_eq!(pq_f32.algorithm.as_deref(), Some("normalizedindex"));

    let mut pq_one = parse_query("assets=red&algorithm=normalizedindex");
    assert!(!normalized_index_as_band_math(&mut pq_one, Some("png")));

    let mut pq_expr =
        parse_query("assets=red&assets=nir&algorithm=normalizedindex&expression=b1+b2");
    assert!(!normalized_index_as_band_math(&mut pq_expr, Some("png")));
}

#[test]
fn resolve_pg_part_bboxes_reprojects_and_handles_zero_area_mask() {
    let bbox = [-10.0, -5.0, 10.0, 5.0];
    let (wgs, drawn) =
        resolve_pg_part_bboxes(bbox, 4326, &CrsModel::WGS84, 4326, &CrsModel::WGS84, false)
            .unwrap()
            .unwrap();
    assert_eq!(wgs, bbox);
    assert_eq!(drawn, bbox);

    let (wgs2, drawn_3857) = resolve_pg_part_bboxes(
        bbox,
        4326,
        &CrsModel::WGS84,
        3857,
        &CrsModel::WEB_MERCATOR,
        false,
    )
    .unwrap()
    .unwrap();
    assert_eq!(wgs2, bbox);
    assert!(drawn_3857[2] > drawn_3857[0] && drawn_3857[3] > drawn_3857[1]);

    let zero = resolve_pg_part_bboxes(
        [1.0, 2.0, 1.0, 2.0],
        4326,
        &CrsModel::WGS84,
        4326,
        &CrsModel::WGS84,
        true,
    )
    .unwrap();
    assert!(zero.is_none());
}

#[test]
fn parse_feature_path_and_body_validate_routes_and_geojson() {
    let (sz, ext) = parse_feature_path(&["feature"], &pairs("max_size=512")).unwrap();
    assert!(matches!(
        sz,
        PartSize::Query {
            max_size: Some(512),
            ..
        }
    ));
    assert_eq!(ext, None);

    let (_, ext_png) = parse_feature_path(&["feature.png"], &pairs("")).unwrap();
    assert_eq!(ext_png, Some("png"));

    let (sz_exact, ext_jpg) = parse_feature_path(&["feature", "128x64.jpg"], &pairs("")).unwrap();
    assert!(matches!(sz_exact, PartSize::Exact(128, 64)));
    assert_eq!(ext_jpg, Some("jpg"));

    assert_eq!(
        parse_feature_path(&["unknown"], &pairs(""))
            .err()
            .unwrap()
            .status(),
        StatusCode::NOT_FOUND
    );

    assert_eq!(
        parse_feature_body(None).unwrap_err().status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        parse_feature_body(Some(&Bytes::from_static(b"not-json")))
            .unwrap_err()
            .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        parse_feature_body(Some(&Bytes::from_static(
            br#"{"type":"FeatureCollection","features":[]}"#
        )))
        .unwrap_err()
        .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        parse_feature_body(Some(&Bytes::from_static(
            br#"{"type":"Feature","geometry":null}"#
        )))
        .unwrap_err()
        .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );

    let valid = Bytes::from_static(
        br#"{"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}}"#,
    );
    let feat = parse_feature_body(Some(&valid)).unwrap();
    assert_eq!(feat["type"], "Feature");
}

#[test]
fn check_temporal_mosaic_query_validates_selection_and_quality_expr() {
    // Invalid global selection spelling -> 422 Unprocessable Entity.
    let q_bad_spell = "assets=red&pixel_selection=not_a_mode";
    let pq_bad_spell = parse_query(q_bad_spell);
    assert_eq!(
        check_temporal_mosaic_query(&pq_bad_spell, &pairs(q_bad_spell), 2)
            .err()
            .unwrap()
            .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );

    // Global median + window B quality_high without quality_expr -> 400 Bad Request.
    let q_missing = "assets=red&pixel_selection=median&pixel_selection_b=quality_high";
    let pq_missing = parse_query(q_missing);
    assert_eq!(
        check_temporal_mosaic_query(&pq_missing, &pairs(q_missing), 2)
            .err()
            .unwrap()
            .status(),
        StatusCode::BAD_REQUEST
    );

    // Global median + window B quality_high with quality_expr -> Ok with preserved quality_expr.
    let q_ok = "assets=red&pixel_selection=median&pixel_selection_b=quality_high&quality_expr=b1";
    let pq_ok = parse_query(q_ok);
    let mq = check_temporal_mosaic_query(&pq_ok, &pairs(q_ok), 2).expect("valid temporal query");
    assert_eq!(mq.selection, Some(Selection::Median));
    assert_eq!(mq.quality_expr.as_deref(), Some("b1"));

    // Global quality_high overridden by first/median + quality_expr -> 400 Bad Request.
    let q_overridden = "assets=red&pixel_selection=quality_high&pixel_selection_a=first&pixel_selection_b=median&quality_expr=b1";
    let pq_overridden = parse_query(q_overridden);
    assert_eq!(
        check_temporal_mosaic_query(&pq_overridden, &pairs(q_overridden), 2)
            .err()
            .unwrap()
            .status(),
        StatusCode::BAD_REQUEST
    );

    // Blank ?quality_expr= is rejected consistently on both single-window and temporal queries.
    let q_blank = "assets=red&pixel_selection=first&quality_expr=";
    let pq_blank = parse_query(q_blank);
    assert_eq!(
        check_mosaic_query(&pq_blank, &pairs(q_blank))
            .err()
            .unwrap()
            .status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        check_temporal_mosaic_query(&pq_blank, &pairs(q_blank), 2)
            .err()
            .unwrap()
            .status(),
        StatusCode::BAD_REQUEST
    );
}
