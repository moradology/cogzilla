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

#[tokio::test]
async fn stac_wind_png_npy_preserves_signed_fractional_uv_3402() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    let u_tif = tmp_dir.join(format!("cogzilla_3402_u_{pid}_{nanos}.tif"));
    let v_tif = tmp_dir.join(format!("cogzilla_3402_v_{pid}_{nanos}.tif"));
    let item_path = tmp_dir.join(format!("cogzilla_3402_wind_{pid}_{nanos}.json"));

    let world = 20_037_508.342_789_244_f64;
    let raw_u: Vec<u8> = (0..16 * 16)
        .flat_map(|_| (-1.25f32).to_le_bytes())
        .collect();
    let raw_v: Vec<u8> = (0..16 * 16).flat_map(|_| 0.75f32.to_le_bytes()).collect();
    std::fs::write(
        &u_tif,
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            16,
            16,
            &raw_u,
            [-world, -world, world, world],
            3857,
            false,
        ),
    )
    .unwrap();
    std::fs::write(
        &v_tif,
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            16,
            16,
            &raw_v,
            [-world, -world, world, world],
            3857,
            false,
        ),
    )
    .unwrap();

    let item = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "wind-item-3402",
        "geometry": { "type": "Polygon", "coordinates": [[[-180.0,-85.0],[180.0,-85.0],[180.0,85.0],[-180.0,85.0],[-180.0,-85.0]]] },
        "bbox": [-180.0, -85.0, 180.0, 85.0],
        "properties": { "datetime": "2025-01-01T00:00:00Z" },
        "assets": {
            "u": { "href": u_tif.display().to_string(), "type": "image/tiff; application=geotiff" },
            "v": { "href": v_tif.display().to_string(), "type": "image/tiff; application=geotiff" }
        }
    });
    std::fs::write(&item_path, item.to_string()).unwrap();

    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_tiler::CogStore::new(16 * 1024 * 1024)),
        4 * 1024 * 1024,
    ));
    let uri = format!(
        "/stac/tiles/WebMercatorQuad/0/0/0.npy?url={}&assets=u&assets=v&algorithm=wind_png&tilesize=16&return_mask=false",
        item_path.display()
    );
    let (status, _, body) = send_get(&engine, &uri, None).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "body={}",
        String::from_utf8_lossy(&body)
    );
    // Must stay float32 (`<f4`) with signed fractional U/V preserved, NOT truncated to Uint8.
    let (shape, start) = cogzilla_raster::f32_npy_shape(&body)
        .expect("wind_png .npy on /stac/tiles must preserve <f4 float32 header");
    assert_eq!(shape, vec![2, 16, 16]);
    let floats: Vec<f32> = body[start..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let u_center = floats[8 * 16 + 8];
    let v_center = floats[16 * 16 + 8 * 16 + 8];
    assert!(
        (u_center - (-1.25)).abs() < 1e-3,
        "expected signed fractional U ~ -1.25, got {u_center}"
    );
    assert!(
        (v_center - 0.75).abs() < 1e-3,
        "expected fractional V ~ 0.75, got {v_center}"
    );

    for p in [&u_tif, &v_tif, &item_path] {
        let _ = std::fs::remove_file(p);
    }
}
