use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
use cogzilla_tiler::CrsModel;
use cogzilla_tiler::SampleType;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, StatusCode};

use crate::engine::TileEngine;
use crate::http::handle_request;

async fn get_json(engine: &Arc<TileEngine>, uri: &str) -> serde_json::Value {
    let req = Request::builder()
        .method(Method::GET)
        .uri(uri)
        .body(Full::new(Bytes::new()))
        .unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "GET {uri} failed");
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

fn json_bounds(v: &serde_json::Value) -> [f64; 4] {
    let arr = v.as_array().expect("bounds array");
    assert_eq!(arr.len(), 4);
    [
        arr[0].as_f64().unwrap(),
        arr[1].as_f64().unwrap(),
        arr[2].as_f64().unwrap(),
        arr[3].as_f64().unwrap(),
    ]
}

#[tokio::test]
async fn cog_bounds_and_info_return_exact_native_bounds_for_native_crs() {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let pid = std::process::id();

    let cases: &[(u16, [f64; 4], u16)] = &[
        (
            3035,
            [4_000_000.0, 2_800_000.0, 4_100_000.0, 2_900_000.0],
            3857,
        ),
        (
            2193,
            [1_700_000.0, 5_400_000.0, 1_800_000.0, 5_500_000.0],
            3857,
        ),
        (
            26711,
            [400_000.0, 3_700_000.0, 500_000.0, 3_800_000.0],
            3857,
        ),
    ];

    for &(epsg, native_bounds, other_epsg) in cases {
        let tmp = std::env::temp_dir().join(format!("cogzilla_issue1272_{epsg}_{pid}.tif"));
        let tif = write_geotiff_typed_f64(
            &[1.0f64; 16],
            1,
            SampleType::Uint8,
            GeoTiffGridSpec::uncompressed(4, 4, native_bounds, epsg, false),
        );
        std::fs::write(&tmp, tif.as_ref()).unwrap();
        let url = tmp.to_string_lossy();

        // 1. /cog/bounds?crs=EPSG:{epsg} returns exact native bounds (0.0 excess).
        let b_native = get_json(&engine, &format!("/cog/bounds?url={url}&crs=EPSG:{epsg}")).await;
        assert_eq!(
            json_bounds(&b_native["bounds"]),
            native_bounds,
            "/cog/bounds?crs=EPSG:{epsg} must return exact native bounds"
        );

        // 2. /cog/info?crs=EPSG:{epsg} returns exact native bounds and CRS URI.
        let info_native = get_json(&engine, &format!("/cog/info?url={url}&crs=EPSG:{epsg}")).await;
        assert_eq!(
            json_bounds(&info_native["bounds"]),
            native_bounds,
            "/cog/info?crs=EPSG:{epsg} must return exact native bounds"
        );
        assert_eq!(
            info_native["crs"],
            serde_json::json!(format!("http://www.opengis.net/def/crs/EPSG/0/{epsg}"))
        );

        // 3. /cog/info.geojson?crs=EPSG:{epsg} returns exact native bounds in properties.
        let gj_native = get_json(
            &engine,
            &format!("/cog/info.geojson?url={url}&crs=EPSG:{epsg}"),
        )
        .await;
        assert_eq!(
            json_bounds(&gj_native["properties"]["bounds"]),
            native_bounds,
            "/cog/info.geojson?crs=EPSG:{epsg} must return exact native bounds"
        );
        assert_eq!(
            gj_native["properties"]["crs"],
            serde_json::json!(format!("http://www.opengis.net/def/crs/EPSG/0/{epsg}"))
        );

        // 4. /cog/bounds?crs=EPSG:{other_epsg} transforms native footprint directly.
        let b_other = get_json(
            &engine,
            &format!("/cog/bounds?url={url}&crs=EPSG:{other_epsg}"),
        )
        .await;
        let native_crs = CrsModel::from_epsg(u32::from(epsg)).unwrap();
        let other_crs = CrsModel::from_epsg(u32::from(other_epsg)).unwrap();
        let got_other = json_bounds(&b_other["bounds"]);
        let want_other = native_crs
            .transformer_to(&other_crs)
            .bounds(cogzilla_proj::Bounds::from_array(native_bounds))
            .ok()
            .map(cogzilla_proj::Bounds::to_array)
            .unwrap();
        for (g, w) in got_other.iter().zip(&want_other) {
            assert!(
                (g - w).abs() <= 1e-9,
                "/cog/bounds?crs=EPSG:{other_epsg} for EPSG:{epsg} must match direct transform_bbox: {got_other:?} vs {want_other:?}"
            );
        }

        // 5. /cog/bounds?crs=EPSG:4326 matches default /cog/bounds (WGS84).
        let b_default = get_json(&engine, &format!("/cog/bounds?url={url}")).await;
        let b_wgs84 = get_json(&engine, &format!("/cog/bounds?url={url}&crs=EPSG:4326")).await;
        assert_eq!(
            json_bounds(&b_wgs84["bounds"]),
            json_bounds(&b_default["bounds"])
        );

        let _ = std::fs::remove_file(&tmp);
    }
}
