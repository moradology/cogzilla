use super::*;
use crate::engine::TileEngine;
use crate::http::RespBody;
use crate::http::pgstac::query_pairs;
use crate::http::query::parse_query;
use http_body_util::{BodyExt, Full};
use hyper::Response;
use hyper::header::HeaderValue;

fn ok_resp() -> Resp {
    Response::new(RespBody::Full(Full::new(Bytes::from_static(b"ok"))))
}

async fn resp_json(resp: Resp) -> (StatusCode, Value) {
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body: Value = serde_json::from_slice(&bytes).expect("valid JSON error response");
    (status, body)
}

#[tokio::test]
async fn item_asset_options_handles_empty_bidx_and_unsupported_per_asset_expression() {
    // Preview/statistics routes bypass per-asset option parsing.
    assert_eq!(
        item_asset_options(&["preview"], &query_pairs("assets=red|bidx=1")).unwrap(),
        None
    );
    assert_eq!(
        item_asset_options(&["statistics"], &query_pairs("assets=red|bidx=1")).unwrap(),
        None
    );

    // Plain asset list with no per-asset bidx/expression yields None.
    assert_eq!(
        item_asset_options(
            &["tiles", "WebMercatorQuad", "0", "0", "0"],
            &query_pairs("assets=red")
        )
        .unwrap(),
        None
    );

    // Per-asset bidx is extracted alongside top-level bidx.
    let parsed = item_asset_options(
        &["tiles", "WebMercatorQuad", "0", "0", "0"],
        &query_pairs("assets=red|bidx=1,2&bidx=3"),
    )
    .unwrap()
    .expect("expected parsed asset options");
    assert_eq!(parsed.0, vec![("red".to_string(), vec![1, 2])]);
    assert_eq!(parsed.1, vec![3]);

    // Per-asset expression is rejected on non-point routes with 400.
    let err_resp = item_asset_options(
        &["tiles", "WebMercatorQuad", "0", "0", "0"],
        &query_pairs("assets=red|expression=b1*2"),
    )
    .unwrap_err();
    let (status, body) = resp_json(err_resp).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        body["detail"]
            .as_str()
            .unwrap_or("")
            .contains("not supported on this item route")
    );
}

#[test]
fn item_passes_over_and_passes_over_error_respect_route_param_usage() {
    // Checked / algorithm params are passed over on metadata routes that ignore them.
    assert!(item_passes_over(&Method::GET, &["assets"], "nodata"));
    assert!(item_passes_over(&Method::GET, &["assets"], "buffer"));
    assert!(item_passes_over(&Method::GET, &["assets"], "algorithm"));
    assert!(item_passes_over(
        &Method::GET,
        &["assets"],
        "algorithm_params"
    ));
    // Unchecked params are never passed over.
    assert!(!item_passes_over(
        &Method::GET,
        &["assets"],
        "completely_unknown_param"
    ));
    // Tile routes read nodata, buffer, and algorithm, so they are NOT passed over.
    assert!(!item_passes_over(
        &Method::GET,
        &["tiles", "WebMercatorQuad", "0", "0", "0"],
        "nodata"
    ));
    assert!(!item_passes_over(
        &Method::GET,
        &["tiles", "WebMercatorQuad", "0", "0", "0"],
        "buffer"
    ));
    assert!(!item_passes_over(
        &Method::GET,
        &["tiles", "WebMercatorQuad", "0", "0", "0"],
        "algorithm"
    ));

    // Exercise item_passes_over_error via real QueryParseError produced by parse_query.
    let pq = parse_query(Some("nodata=not_a_number"));
    let err = pq
        .errors
        .first()
        .expect("expected parse error for bad nodata");
    assert!(item_passes_over_error(&Method::GET, &["assets"], err));
    assert!(!item_passes_over_error(
        &Method::GET,
        &["tiles", "WebMercatorQuad", "0", "0", "0"],
        err
    ));
}

#[test]
fn grid_extent_computes_wgs84_mercator_and_zoom_bounds() {
    let crs = CrsModel::from_epsg(3857).expect("EPSG:3857 CrsModel");
    let grid = ProjGrid {
        bounds: [-100_000.0, -100_000.0, 100_000.0, 100_000.0],
        width: 512.0,
        height: 512.0,
    };
    let ext = grid_extent(&crs, grid);
    assert!(ext.wgs84[0] < ext.wgs84[2] && ext.wgs84[1] < ext.wgs84[3]);
    assert!(ext.wgs84[0] > -2.0 && ext.wgs84[2] < 2.0);
    let merc = ext.mercator.expect("finite mercator bounds");
    assert!((merc[0] - (-100_000.0)).abs() < 1.0);
    assert!((merc[2] - 100_000.0).abs() < 1.0);
    assert!(ext.minzoom >= 0 && ext.minzoom <= ext.maxzoom);
}

#[test]
fn respelled_rewrites_valid_geo_headers_and_leaves_missing_or_invalid_untouched() {
    // Missing headers -> untouched.
    let plain = respelled(ok_resp());
    assert!(plain.headers().get("content-bbox").is_none());
    assert!(plain.headers().get("content-crs").is_none());

    // Valid headers -> respelled via placed().
    let mut r = ok_resp();
    r.headers_mut()
        .insert("content-bbox", HeaderValue::from_static("0, 1, 2, 3"));
    r.headers_mut().insert(
        "content-crs",
        HeaderValue::from_static("<http://www.opengis.net/def/crs/EPSG/0/4326>"),
    );
    let out = respelled(r);
    assert!(out.headers().get("content-bbox").is_some());
    assert_eq!(
        out.headers()
            .get("content-crs")
            .and_then(|v| v.to_str().ok()),
        Some("<http://www.opengis.net/def/crs/EPSG/0/4326>")
    );

    // Invalid bbox -> returned unchanged.
    let mut bad = ok_resp();
    bad.headers_mut()
        .insert("content-bbox", HeaderValue::from_static("not,a,bbox"));
    bad.headers_mut().insert(
        "content-crs",
        HeaderValue::from_static("<http://www.opengis.net/def/crs/EPSG/0/4326>"),
    );
    let out_bad = respelled(bad);
    assert_eq!(
        out_bad
            .headers()
            .get("content-bbox")
            .and_then(|v| v.to_str().ok()),
        Some("not,a,bbox")
    );
}

#[test]
fn item_placed_attaches_headers_for_tiles_and_bbox_and_skips_errors() {
    // Non-200 status is returned unchanged.
    let mut not_found = ok_resp();
    *not_found.status_mut() = StatusCode::NOT_FOUND;
    let out = item_placed(
        not_found,
        &["tiles", "WebMercatorQuad", "0", "0", "0.png"],
        "",
    );
    assert!(out.headers().get("content-bbox").is_none());

    // Valid WebMercatorQuad tile -> EPSG:3857 headers.
    let out = item_placed(
        ok_resp(),
        &["tiles", "WebMercatorQuad", "0", "0", "0.png"],
        "",
    );
    assert!(out.headers().get("content-bbox").is_some());
    assert_eq!(
        out.headers()
            .get("content-crs")
            .and_then(|v| v.to_str().ok()),
        Some("<http://www.opengis.net/def/crs/EPSG/0/3857>")
    );

    // buffer=0 still computes exact tile bounds.
    let out_b0 = item_placed(
        ok_resp(),
        &["tiles", "WebMercatorQuad", "0", "0", "0.png"],
        "buffer=0",
    );
    assert!(out_b0.headers().get("content-bbox").is_some());

    // Non-zero buffer delegates to respelled() (which is a no-op when headers are absent).
    let out_b1 = item_placed(
        ok_resp(),
        &["tiles", "WebMercatorQuad", "0", "0", "0.png"],
        "buffer=2",
    );
    assert!(out_b1.headers().get("content-bbox").is_none());

    // Out-of-range zoom or x/y is ignored.
    let out_oob = item_placed(
        ok_resp(),
        &["tiles", "WebMercatorQuad", "1", "2", "0.png"],
        "",
    );
    assert!(out_oob.headers().get("content-bbox").is_none());
    let out_z31 = item_placed(
        ok_resp(),
        &["tiles", "WebMercatorQuad", "31", "0", "0.png"],
        "",
    );
    assert!(out_z31.headers().get("content-bbox").is_none());

    // Non-WebMercatorQuad tiles route delegates to respelled().
    let mut crs84_tile = ok_resp();
    crs84_tile
        .headers_mut()
        .insert("content-bbox", HeaderValue::from_static("-180,-90,0,90"));
    crs84_tile.headers_mut().insert(
        "content-crs",
        HeaderValue::from_static("<http://www.opengis.net/def/crs/OGC/0/CRS84>"),
    );
    let out_other = item_placed(
        crs84_tile,
        &["tiles", "WorldCRS84Quad", "0", "0", "0.png"],
        "",
    );
    assert!(out_other.headers().get("content-bbox").is_some());

    // Bbox route attaches EPSG:4326 by default and honors dst_crs=EPSG:3857.
    let out_bbox = item_placed(ok_resp(), &["bbox", "-10,-5,10,5.png"], "");
    assert!(out_bbox.headers().get("content-bbox").is_some());
    assert_eq!(
        out_bbox
            .headers()
            .get("content-crs")
            .and_then(|v| v.to_str().ok()),
        Some("<http://www.opengis.net/def/crs/EPSG/0/4326>")
    );

    let out_bbox_3857 = item_placed(
        ok_resp(),
        &["bbox", "-10,-5,10,5", "128x128.png"],
        "dst_crs=EPSG:3857",
    );
    assert!(out_bbox_3857.headers().get("content-bbox").is_some());
    assert_eq!(
        out_bbox_3857
            .headers()
            .get("content-crs")
            .and_then(|v| v.to_str().ok()),
        Some("<http://www.opengis.net/def/crs/EPSG/0/3857>")
    );

    // Invalid bbox segment and non-spatial route leave response unchanged.
    assert!(
        item_placed(ok_resp(), &["bbox", "bad"], "")
            .headers()
            .get("content-bbox")
            .is_none()
    );
    assert!(
        item_placed(ok_resp(), &["info"], "")
            .headers()
            .get("content-bbox")
            .is_none()
    );
}

#[test]
fn item_drawn_placed_applies_only_to_picture_routes_with_finite_bounds() {
    let valid = Some(([-10.0, -5.0, 10.0, 5.0], Some(4326), false));
    for sub in [
        &["preview"][..],
        &["preview", "256x256.png"][..],
        &["preview.png"][..],
        &["feature"][..],
        &["feature.png"][..],
        &["feature", "256x256.png"][..],
    ] {
        let out = item_drawn_placed(ok_resp(), sub, valid);
        assert!(
            out.headers().get("content-bbox").is_some(),
            "expected headers for {sub:?}"
        );
        assert_eq!(
            out.headers()
                .get("content-crs")
                .and_then(|v| v.to_str().ok()),
            Some("<http://www.opengis.net/def/crs/EPSG/0/4326>")
        );
    }

    // crs84=true emits OGC CRS84 URI.
    let out_crs84 = item_drawn_placed(
        ok_resp(),
        &["preview.png"],
        Some(([-1.0, -1.0, 1.0, 1.0], Some(4326), true)),
    );
    assert_eq!(
        out_crs84
            .headers()
            .get("content-crs")
            .and_then(|v| v.to_str().ok()),
        Some("<http://www.opengis.net/def/crs/OGC/0/CRS84>")
    );

    // Non-picture route, missing epsg, None, or non-finite bounds are untouched.
    assert!(
        item_drawn_placed(ok_resp(), &["info"], valid)
            .headers()
            .get("content-bbox")
            .is_none()
    );
    assert!(
        item_drawn_placed(ok_resp(), &["preview"], None)
            .headers()
            .get("content-bbox")
            .is_none()
    );
    assert!(
        item_drawn_placed(
            ok_resp(),
            &["preview"],
            Some(([0.0, 0.0, 1.0, 1.0], None, false))
        )
        .headers()
        .get("content-bbox")
        .is_none()
    );
    assert!(
        item_drawn_placed(
            ok_resp(),
            &["preview"],
            Some(([f64::NAN, 0.0, 1.0, 1.0], Some(4326), false))
        )
        .headers()
        .get("content-bbox")
        .is_none()
    );
}

#[test]
fn check_item_band_math_names_accepts_valid_and_rejects_invalid_expressions() {
    assert!(check_item_band_math_names("b1").is_ok());
    assert!(check_item_band_math_names("(b1-b2)/(b1+b2)").is_ok());

    for bad in ["", "b0", "foo+bar", "b1+"] {
        let err = check_item_band_math_names(bad).unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(_)),
            "expected BadRequest for {bad:?}, got {err:?}"
        );
    }
}

#[tokio::test]
async fn item_fixup_rewrites_jpg_content_type_tilejson_extent_and_reports_bad_point_expr() {
    // .jpg tile with image/jpeg is respelled to image/jpg.
    let (body, ct) = item_fixup(
        &["tiles", "WebMercatorQuad", "0", "0", "0.jpg"],
        None,
        &[],
        Bytes::from_static(b"jpegbytes"),
        "image/jpeg",
    )
    .unwrap();
    assert_eq!(body, Bytes::from_static(b"jpegbytes"));
    assert_eq!(ct, "image/jpg");

    // .png tile or non-fixup route is untouched.
    let (_, ct_png) = item_fixup(
        &["tiles", "WebMercatorQuad", "0", "0", "0.png"],
        None,
        &[],
        Bytes::from_static(b"pngbytes"),
        "image/png",
    )
    .unwrap();
    assert_eq!(ct_png, "image/png");

    // Invalid JSON on info route is passed through untouched.
    let (raw, ct_raw) = item_fixup(
        &["info"],
        None,
        &[],
        Bytes::from_static(b"not json"),
        "application/json",
    )
    .unwrap();
    assert_eq!(raw, Bytes::from_static(b"not json"));
    assert_eq!(ct_raw, "application/json");

    // tilejson.json applies ItemExtent bounds/minzoom/maxzoom.
    let extent = ItemExtent {
        wgs84: [-10.0, -5.0, 10.0, 5.0],
        mercator: None,
        minzoom: 3,
        maxzoom: 12,
    };
    let tj_in = Bytes::from(
        json!({"tilejson": "2.2.0", "bounds": [0, 0, 1, 1], "minzoom": 0, "maxzoom": 24})
            .to_string(),
    );
    let (tj_out, _) = item_fixup(
        &["WebMercatorQuad", "tilejson.json"],
        Some(&extent),
        &[],
        tj_in,
        "application/json",
    )
    .unwrap();
    let tj_doc: Value = serde_json::from_slice(&tj_out).unwrap();
    assert_eq!(tj_doc["bounds"], json!([-10.0, -5.0, 10.0, 5.0]));
    assert_eq!(tj_doc["minzoom"], json!(3));
    assert_eq!(tj_doc["maxzoom"], json!(12));

    // Invalid expression on point route returns 400 BadRequest Resp.
    let pt_in = Bytes::from(
        json!({"coordinates": [0.0, 0.0], "values": [1.0], "band_names": ["red_b1"]}).to_string(),
    );
    let err_resp = item_fixup(
        &["point", "0,0"],
        None,
        &query_pairs("expression=invalid_syntax+"),
        pt_in,
        "application/json",
    )
    .unwrap_err();
    let (status, _) = resp_json(err_resp).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[test]
fn item_preview_by_query_handles_zero_dims_and_rejects_nonzero_or_oversized() {
    let mut pq = parse_query(None);
    assert_eq!(
        item_preview_by_query(&["preview", "0x256.png"], &mut pq),
        Some("preview.png".to_string())
    );
    assert_eq!(pq.width, None);
    assert_eq!(pq.height, Some(256));

    let mut pq2 = parse_query(None);
    assert_eq!(
        item_preview_by_query(&["preview", "512x0.jpg"], &mut pq2),
        Some("preview.jpg".to_string())
    );
    assert_eq!(pq2.width, Some(512));
    assert_eq!(pq2.height, None);

    // Both non-zero or non-preview route -> None.
    let mut pq3 = parse_query(None);
    assert_eq!(
        item_preview_by_query(&["preview", "256x256.png"], &mut pq3),
        None
    );
    assert_eq!(item_preview_by_query(&["info"], &mut pq3), None);
}

#[test]
fn without_search_options_and_item_picture_by_asset_behave_as_expected() {
    // Strips mosaic search options and orphan algorithm_params when algorithm is absent.
    let stripped = without_search_options(
        "assets=red&pixel_selection=first&items_limit=10&scan_limit=50&time_limit=5&exitwhenfull=false&skipcovered=false&algorithm_params=%7B%7D&rescale=0,255",
    );
    assert!(stripped.contains("assets=red"));
    assert!(stripped.contains("rescale=0,255"));
    assert!(!stripped.contains("pixel_selection="));
    assert!(!stripped.contains("items_limit="));
    assert!(!stripped.contains("scan_limit="));
    assert!(!stripped.contains("time_limit="));
    assert!(!stripped.contains("exitwhenfull="));
    assert!(!stripped.contains("skipcovered="));
    assert!(!stripped.contains("algorithm_params="));

    // Keeps algorithm_params when algorithm= is present.
    let with_algo =
        without_search_options("algorithm=hillshade&algorithm_params=%7B%7D&scan_limit=10");
    assert!(with_algo.contains("algorithm=hillshade"));
    assert!(with_algo.contains("algorithm_params="));
    assert!(!with_algo.contains("scan_limit="));

    // Picture route with .tif/.npy format or multi-asset per-asset bidx triggers item_picture_by_asset.
    let pairs_multi = query_pairs("assets=red|bidx=1&assets=green");
    assert!(item_picture_by_asset(
        &["tiles", "WebMercatorQuad", "0", "0", "0.png"],
        &pairs_multi
    ));
    assert!(item_picture_by_asset(
        &["tiles", "WebMercatorQuad", "0", "0", "0.tif"],
        &[]
    ));
    assert!(item_picture_by_asset(&["bbox", "0,0,1,1.npy"], &[]));
    assert!(!item_picture_by_asset(
        &["tiles", "WebMercatorQuad", "0", "0", "0.png"],
        &query_pairs("assets=red")
    ));
    assert!(!item_picture_by_asset(&["info"], &pairs_multi));
}

#[tokio::test]
async fn item_route_returns_503_when_pgstac_is_not_configured() {
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    let ctx = Ctx {
        engine: &engine,
        path: "/collections/col/items/item-1/assets",
        host: "http://localhost:8080",
        forwarded_prefix: "",
        raw_query: "",
        query_pairs: &[],
        if_none_match: None,
        only: None,
    };
    let pq = parse_query(None);
    let res = item_route(&ctx, &Method::GET, "col", "item-1", &["assets"], &pq, None).await;
    let ItemRoute::Done(resp) = res else {
        panic!("expected ItemRoute::Done(503) when pgstac is not configured");
    };
    let (status, body) = resp_json(resp).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        body["detail"]
            .as_str()
            .unwrap_or("")
            .contains("pgSTAC is not configured")
    );
}
