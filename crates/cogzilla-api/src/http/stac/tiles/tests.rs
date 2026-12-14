use super::*;
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, StatusCode};
use std::sync::atomic::Ordering;

async fn send_get(
    engine: &Arc<TileEngine>,
    uri: &str,
    if_none_match: Option<&str>,
) -> (StatusCode, hyper::HeaderMap, Bytes) {
    let mut builder = Request::builder().method(Method::GET).uri(uri);
    if let Some(inm) = if_none_match {
        builder = builder.header("if-none-match", inm);
    }
    let req = builder.body(Full::new(Bytes::new())).unwrap();
    let resp = crate::http::router::handle_request(Arc::clone(engine), req)
        .await
        .unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, body)
}

#[tokio::test]
async fn stac_url_tile_revalidates_edited_item_and_busts_tile_cache() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    let old_tif = tmp_dir.join(format!("cogzilla_1227_old_{pid}_{nanos}.tif"));
    let new_tif = tmp_dir.join(format!("cogzilla_1227_new_updated_{pid}_{nanos}.tif"));
    let item_path = tmp_dir.join(format!("cogzilla_1227_item_{pid}_{nanos}.json"));

    let world = 20_037_508.342_789_244_f64;
    let raw_old: Vec<u8> = (0..16 * 16).flat_map(|_| 20.0f32.to_le_bytes()).collect();
    let raw_new: Vec<u8> = (0..16 * 16).flat_map(|_| 220.0f32.to_le_bytes()).collect();
    std::fs::write(
        &old_tif,
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            16,
            16,
            &raw_old,
            [-world, -world, world, world],
            3857,
            false,
        ),
    )
    .unwrap();
    std::fs::write(
        &new_tif,
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            16,
            16,
            &raw_new,
            [-world, -world, world, world],
            3857,
            false,
        ),
    )
    .unwrap();

    let make_item = |id: &str, href: &std::path::Path| {
        serde_json::json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": id,
            "geometry": { "type": "Polygon", "coordinates": [[[-180.0,-85.0],[180.0,-85.0],[180.0,85.0],[-180.0,85.0],[-180.0,-85.0]]] },
            "bbox": [-180.0, -85.0, 180.0, 85.0],
            "properties": { "datetime": "2025-01-01T00:00:00Z" },
            "assets": {
                "visual": { "href": href.display().to_string(), "type": "image/tiff; application=geotiff" }
            }
        })
    };
    std::fs::write(&item_path, make_item("item-old", &old_tif).to_string()).unwrap();

    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_tiler::CogStore::new(16 * 1024 * 1024)),
        4 * 1024 * 1024,
    ));
    let stac_uri = format!(
        "/stac/tiles/WebMercatorQuad/0/0/0.png?url={}&assets=visual&rescale=0,255",
        item_path.display()
    );
    let direct_new_uri = format!(
        "/cog/tiles/WebMercatorQuad/0/0/0.png?url={}&rescale=0,255",
        new_tif.display()
    );

    // 1. Cold render of old.tif through /stac/tiles + warm cache hit check.
    let (st1, hdrs1, body1) = send_get(&engine, &stac_uri, None).await;
    assert_eq!(
        st1,
        StatusCode::OK,
        "body={}",
        String::from_utf8_lossy(&body1)
    );
    assert!(body1.starts_with(b"\x89PNG"));
    let etag1 = hdrs1
        .get("etag")
        .expect("cached tile must return ETag")
        .to_str()
        .unwrap()
        .to_string();

    let (st1_hit, hdrs1_hit, body1_hit) = send_get(&engine, &stac_uri, None).await;
    assert_eq!(st1_hit, StatusCode::OK);
    assert_eq!(body1_hit, body1);
    assert_eq!(hdrs1_hit.get("etag").unwrap().to_str().unwrap(), etag1);
    assert_eq!(engine.tile_cache.hits.load(Ordering::Relaxed), 1);

    // 2. Edit item.json in place to point at new.tif (without modifying old.tif or new.tif).
    std::fs::write(
        &item_path,
        make_item("item-new-updated", &new_tif).to_string(),
    )
    .unwrap();

    // 3. Re-request the exact same URL (even with old If-None-Match): must re-read item.json,
    //    produce a distinct TileCache key, render new.tif's pixels, and return a new ETag.
    let (st2, hdrs2, body2) = send_get(&engine, &stac_uri, Some(&etag1)).await;
    assert_eq!(
        st2,
        StatusCode::OK,
        "edited STAC item must not return 304 for stale ETag"
    );
    assert!(body2.starts_with(b"\x89PNG"));
    assert_ne!(
        body2, body1,
        "edited STAC item must serve new.tif pixels, not cached old.tif"
    );
    let etag2 = hdrs2
        .get("etag")
        .expect("re-rendered tile must return ETag")
        .to_str()
        .unwrap()
        .to_string();
    assert_ne!(etag2, etag1, "edited STAC item must produce a new ETag");

    // Confirm the rendered bytes match new.tif directly.
    let (st_ref, _, body_ref) = send_get(&engine, &direct_new_uri, None).await;
    assert_eq!(st_ref, StatusCode::OK);
    assert_eq!(body2, body_ref, "re-rendered STAC tile must match new.tif");

    for p in [&old_tif, &new_tif, &item_path] {
        let _ = std::fs::remove_file(p);
    }
}
