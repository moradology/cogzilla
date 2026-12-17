//! End-to-end HTTP pluggability tests covering all 3 pillars of issue #2724:
//! 1. Pluggable `ByteStore` via custom URI schemes (`CogStoreBuilder::register_scheme_store` +
//!    `UrlAllowlist` + `#2721` middleware) across COG & Zarr HTTP routes.
//! 2. Custom named RGBA LUT colormaps (`TileEngine::register_colormap`) & pluggable CPU pixel
//!    algorithms (`TileEngine::register_algorithm`) across tile, preview, bbox, and catalog routes.
//! 3. Custom `DatasetReader` (`Dataset::Custom` + `TileEngine::register_dataset`) across
//!    `/datasets/{name}/{info,bounds,tilejson.json,tiles,preview,bbox,point,statistics}` and
//!    `/tiles/{name}/{z}/{x}/{y}.{ext}`.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytes::Bytes;
use cogzilla_api::{Api, CustomAlgorithm, DatasetReader, TileEngine, TilerError};
use cogzilla_io::{ByteStoreExt, CogStore, MemoryByteStore, UrlAllowlist};
use cogzilla_tiler::{
    BandMeta, CrsModel, DatasetInfo, DatasetStatistics, DatasetStatsOpts, EncodedOutput, GeoBox,
    PointOpts, PointResult, RasterBuffer, RasterMask, RasterPlanes, RasterStorage, ReadOpts,
    RenderPlan, SampleType, render_via_read,
};
use http_body_util::{BodyExt, Empty};
use hyper::{Request, StatusCode};

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const BOUNDS: [f64; 4] = [-10.0, 40.0, -9.0, 41.0];

async fn get_with_headers(api: &Api, uri: &str) -> (StatusCode, hyper::HeaderMap, Bytes) {
    let req = Request::builder()
        .uri(uri)
        .body(Empty::<Bytes>::new())
        .unwrap();
    let resp = api.handle(req).await;
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, body)
}

async fn get(api: &Api, uri: &str) -> (StatusCode, String, Bytes) {
    let (status, headers, body) = get_with_headers(api, uri).await;
    let ct = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    (status, ct, body)
}

fn png_dimensions(png: &[u8]) -> (u32, u32) {
    assert!(png.len() >= 24 && png.starts_with(PNG_MAGIC));
    let w = u32::from_be_bytes(png[16..20].try_into().unwrap());
    let h = u32::from_be_bytes(png[20..24].try_into().unwrap());
    (w, h)
}

struct GainOffsetAlgorithm;

impl CustomAlgorithm for GainOffsetAlgorithm {
    fn name(&self) -> &str {
        "gain_offset"
    }

    fn description(&self) -> Option<&str> {
        Some("Linear gain and offset transform")
    }

    fn input_nbands(&self) -> Option<u16> {
        Some(1)
    }

    fn output_nbands(&self) -> Option<u16> {
        Some(1)
    }

    fn execute(
        &self,
        input: &RasterBuffer,
        params: Option<&serde_json::Map<String, serde_json::Value>>,
    ) -> Result<RasterBuffer, TilerError> {
        let gain = params
            .and_then(|m| m.get("gain"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(2.0) as f32;
        let offset = params
            .and_then(|m| m.get("offset"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(10.0) as f32;
        let plane = input
            .band_as_f32(0)
            .ok_or_else(|| TilerError::BadRequest("missing band 0".into()))?;
        let transformed: Vec<f32> = plane.iter().map(|&v| v * gain + offset).collect();
        RasterBuffer::try_new(
            input.geobox().clone(),
            RasterStorage::ContiguousChw {
                bands: 1,
                data: RasterPlanes::from_f32_planes(&[&transformed]),
            },
            input.mask().clone(),
            input.band_meta().to_vec(),
        )
    }
}

struct SyntheticDataset {
    bounds: [f64; 4],
    value: f32,
    renders: Arc<AtomicUsize>,
}

impl DatasetReader for SyntheticDataset {
    fn info(&self) -> DatasetInfo {
        DatasetInfo {
            bounds_wgs84: self.bounds,
            minzoom: 0,
            maxzoom: 12,
            width: 32,
            height: 32,
            band_count: 1,
            sample_type: SampleType::Float32,
            nodata: None,
            band_descriptions: vec!["temperature".into()],
            crs: Some(CrsModel::WGS84),
            native_affine: None,
        }
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        Ok(self.info())
    }

    async fn read(&self, geobox: &GeoBox, _opts: &ReadOpts) -> Result<RasterBuffer, TilerError> {
        let n = (geobox.width as usize) * (geobox.height as usize);
        RasterBuffer::try_new(
            geobox.clone(),
            RasterStorage::ContiguousChw {
                bands: 1,
                data: RasterPlanes::from_f32_planes(&[&vec![self.value; n]]),
            },
            RasterMask::AllValid,
            vec![BandMeta {
                name: "temperature".into(),
                source_sample_type: SampleType::Float32,
                ..Default::default()
            }],
        )
    }

    async fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<EncodedOutput, TilerError> {
        self.renders.fetch_add(1, Ordering::Relaxed);
        render_via_read(self, geobox, plan).await
    }

    async fn point(
        &self,
        lon: f64,
        lat: f64,
        _opts: &PointOpts,
    ) -> Result<PointResult, TilerError> {
        let [min_x, min_y, max_x, max_y] = self.bounds;
        if lon < min_x || lon > max_x || lat < min_y || lat > max_y {
            return Err(TilerError::Empty);
        }
        Ok(PointResult {
            exact_values: vec![],
            coordinates: [lon, lat],
            values: vec![Some(f64::from(self.value))],
            band_names: vec!["temperature".into()],
        })
    }

    async fn statistics(&self, opts: &DatasetStatsOpts) -> Result<DatasetStatistics, TilerError> {
        let geobox = GeoBox::from_bbox(self.bounds, CrsModel::WGS84, 8, 8)?;
        let buf = self.read(&geobox, &ReadOpts::default()).await?;
        let plane = buf.band_to_f32(0).unwrap();
        let stats =
            cogzilla_zonal::compute_f32_band_stats_typed(&plane, "temperature", &opts.stats);
        let mut bands = std::collections::BTreeMap::new();
        bands.insert("b1".to_string(), stats);
        Ok(DatasetStatistics { bands })
    }

    fn working_mem(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        None
    }
}

fn brand_heat_lut() -> Arc<[[u8; 4]; 256]> {
    let mut lut = [[0u8; 4]; 256];
    for (i, entry) in lut.iter_mut().enumerate() {
        *entry = [i as u8, 255 - i as u8, 64, 255];
    }
    Arc::new(lut)
}

#[tokio::test]
async fn end_to_end_pluggable_store_hooks_and_custom_dataset() {
    // ── Pillar 1: Pluggable ByteStore (MemoryByteStore + #2721 CachedStore middleware)
    //    mounted inside CogStore with strict UrlAllowlist ──
    let mem = MemoryByteStore::new();
    let cog_bytes = cogzilla_tiff::fixture::GeoTiffBuilder::new(16, 16)
        .bounds(BOUNDS)
        .build_f32_const(&[25.0]);
    mem.insert("mem://allowed/scene.tif", cog_bytes.clone());
    mem.insert("mem://secret/scene.tif", cog_bytes);

    let middleware_store = mem.clone().with_cache(1 << 20);
    let store = CogStore::builder()
        .cache_mb(4)
        .allowlist(UrlAllowlist::new(vec!["mem://allowed/".into()], false))
        .register_scheme_store("mem", middleware_store)
        .expect("register mem:// scheme store")
        .build();

    let render_count = Arc::new(AtomicUsize::new(0));
    let engine = Arc::new(
        TileEngine::with_store_and_tile_cache(Arc::new(store), 4 << 20)
            .with_colormap("brand_heat", brand_heat_lut())
            .with_algorithm("gain_offset", GainOffsetAlgorithm)
            .with_dataset(
                "synthetic",
                SyntheticDataset {
                    bounds: BOUNDS,
                    value: 25.0,
                    renders: Arc::clone(&render_count),
                },
            ),
    );
    let api = Api::new(Arc::clone(&engine));

    // 1a. Allowlist/SSRF enforcement on custom scheme (0 requests to MemoryByteStore).
    let (st, _, _) = get(&api, "/cog/info?url=mem://secret/scene.tif").await;
    assert_eq!(st, StatusCode::FORBIDDEN);
    let (st, _, _) = get(&api, "/cog/info?url=mem://allowed/../secret/scene.tif").await;
    assert_eq!(st, StatusCode::FORBIDDEN);
    assert_eq!(mem.requests(), 0);

    // 1b. Allowed mem:// COG works across info, point, statistics, tile, preview, bbox.
    let (st, ct, body) = get(&api, "/cog/info?url=mem://allowed/scene.tif").await;
    assert_eq!(st, StatusCode::OK);
    assert!(ct.contains("application/json"));
    let info: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(info["width"], 16);
    assert_eq!(info["height"], 16);

    let (st, _, body) = get(&api, "/cog/point/-9.5,40.5?url=mem://allowed/scene.tif").await;
    assert_eq!(st, StatusCode::OK);
    let pt: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(pt["values"][0], 25.0);

    let (st, _, body) = get(&api, "/cog/statistics?url=mem://allowed/scene.tif").await;
    assert_eq!(st, StatusCode::OK);
    let stats: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(stats["b1"]["mean"], 25.0);

    let (st, ct, body) = get(
        &api,
        "/cog/tiles/WebMercatorQuad/10/484/385.png?url=mem://allowed/scene.tif",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ct, "image/png");
    assert!(body.starts_with(PNG_MAGIC));

    let (st, ct, body) = get(&api, "/cog/preview.png?url=mem://allowed/scene.tif").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ct, "image/png");
    assert!(body.starts_with(PNG_MAGIC));

    // ── Pillar 2: Custom Colormap LUT & Custom Pixel Algorithm ──
    // 2a. Catalog endpoints list and serve registered custom colormap & algorithm.
    let (st, _, body) = get(&api, "/colorMaps").await;
    assert_eq!(st, StatusCode::OK);
    let cmaps: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(
        cmaps["colormaps"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["id"] == "brand_heat")
    );

    let (st, _, body) = get(&api, "/colorMaps/brand_heat").await;
    assert_eq!(st, StatusCode::OK);
    let lut_json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(lut_json["100"], serde_json::json!([100, 155, 64, 255]));

    let (st, ct, body) = get(&api, "/colorMaps/brand_heat?f=png").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ct, "image/png");
    assert_eq!(png_dimensions(&body), (256, 16));

    let (st, ct, body) = get(&api, "/colorMaps/brand_heat?f=png&orientation=vertical").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ct, "image/png");
    assert_eq!(png_dimensions(&body), (16, 256));

    let (st, _, body) = get(&api, "/algorithms").await;
    assert_eq!(st, StatusCode::OK);
    let algs: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(
        algs["algorithms"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["id"] == "gain_offset")
    );

    let (st, _, body) = get(&api, "/algorithms/gain_offset").await;
    assert_eq!(st, StatusCode::OK);
    let alg_doc: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(alg_doc["id"], "gain_offset");

    // 2b. Custom colormap + custom algorithm on /cog/tiles, /cog/preview, /cog/bbox!
    let (st, ct, body) = get(
        &api,
        "/cog/tiles/WebMercatorQuad/10/484/385.png?url=mem://allowed/scene.tif&colormap_name=brand_heat&rescale=0,100",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ct, "image/png");
    assert!(body.starts_with(PNG_MAGIC));

    let (st, ct, body) = get(
        &api,
        "/cog/bbox/-10,40,-9,41/8x8.png?url=mem://allowed/scene.tif&algorithm=gain_offset&algorithm_params=%7B%22gain%22%3A2.0%2C%22offset%22%3A10.0%7D&colormap_name=brand_heat&rescale=0,100",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ct, "image/png");
    assert!(body.starts_with(PNG_MAGIC));

    // Verify exact numeric output of custom algorithm via raw f32 / preview.
    let (st, _, body) = get(
        &api,
        "/cog/bbox/-10,40,-9,41/4x4.f32?url=mem://allowed/scene.tif&algorithm=gain_offset&algorithm_params=%7B%22gain%22%3A3.0%2C%22offset%22%3A5.0%7D",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(body.len(), 4 * 4 * 4);
    let val = f32::from_le_bytes(body[0..4].try_into().unwrap());
    assert!((val - 80.0).abs() < 1e-4, "expected 25*3+5=80, got {val}");

    // POST /cog/feature/4x4.f32 must run registered custom algorithms for BOTH shape_mask=true and false (#3352).
    let rect_geojson =
        r#"{"type":"Polygon","coordinates":[[[-10,40],[-9,40],[-9,41],[-10,41],[-10,40]]]}"#;
    for shape_mask in ["true", "false"] {
        let uri = format!(
            "/cog/feature/4x4.f32?url=mem://allowed/scene.tif&algorithm=gain_offset&algorithm_params=%7B%22gain%22%3A3.0%2C%22offset%22%3A5.0%7D&shape_mask={shape_mask}"
        );
        let req = Request::builder()
            .method(hyper::Method::POST)
            .uri(&uri)
            .header("content-type", "application/json")
            .body(http_body_util::Full::new(Bytes::from_static(
                rect_geojson.as_bytes(),
            )))
            .unwrap();
        let resp = api.handle(req).await;
        assert_eq!(resp.status(), StatusCode::OK, "shape_mask={shape_mask}");
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(body.len(), 4 * 4 * 4);
        let center = f32::from_le_bytes(body[5 * 4..6 * 4].try_into().unwrap());
        assert!(
            (center - 80.0).abs() < 1e-4,
            "shape_mask={shape_mask}: expected 25*3+5=80, got {center}"
        );
    }

    // Triangle covering only the lower-left half: exterior top-right pixel must be NaN with shape_mask=true.
    let tri_geojson = r#"{"type":"Polygon","coordinates":[[[-10,40],[-9,40],[-10,41],[-10,40]]]}"#;
    let uri_tri = "/cog/feature/4x4.f32?url=mem://allowed/scene.tif&algorithm=gain_offset&algorithm_params=%7B%22gain%22%3A3.0%2C%22offset%22%3A5.0%7D&shape_mask=true";
    let req_tri = Request::builder()
        .method(hyper::Method::POST)
        .uri(uri_tri)
        .header("content-type", "application/json")
        .body(http_body_util::Full::new(Bytes::from_static(
            tri_geojson.as_bytes(),
        )))
        .unwrap();
    let resp_tri = api.handle(req_tri).await;
    assert_eq!(resp_tri.status(), StatusCode::OK);
    let body_tri = resp_tri.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(body_tri.len(), 4 * 4 * 4);
    let top_right = f32::from_le_bytes(body_tri[3 * 4..4 * 4].try_into().unwrap());
    let bottom_left = f32::from_le_bytes(body_tri[12 * 4..13 * 4].try_into().unwrap());
    assert!(
        top_right.is_nan(),
        "exterior pixel must be masked to NaN, got {top_right}"
    );
    assert!(
        (bottom_left - 80.0).abs() < 1e-4,
        "interior triangle pixel must be 80, got {bottom_left}"
    );

    // Unknown colormap and malformed algorithm_params are still rejected cleanly.
    let (st, _, _) = get(
        &api,
        "/cog/preview.png?url=mem://allowed/scene.tif&colormap_name=does_not_exist",
    )
    .await;
    assert!(st.is_client_error(), "expected 4xx, got {st}");

    let (st, _, _) = get(
        &api,
        "/cog/preview.png?url=mem://allowed/scene.tif&algorithm=gain_offset&algorithm_params=not_json",
    )
    .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);

    // ── Pillar 3: Custom DatasetReader via Dataset::Custom on /datasets/{name}/* and /tiles/{name}/* ──
    let (st, _, body) = get(&api, "/datasets/synthetic/info").await;
    assert_eq!(st, StatusCode::OK);
    let ds_info: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(ds_info["name"], "synthetic");
    assert_eq!(ds_info["count"], 1);

    let (st, _, body) = get(&api, "/datasets/synthetic/bounds").await;
    assert_eq!(st, StatusCode::OK);
    let ds_bounds: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(ds_bounds["bounds"], serde_json::json!(BOUNDS));

    let (st, _, body) = get(&api, "/datasets/synthetic/tilejson.json").await;
    assert_eq!(st, StatusCode::OK);
    let tj: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(
        tj["tiles"][0]
            .as_str()
            .unwrap()
            .contains("/datasets/synthetic/tiles/")
    );

    let (st, ct, body) = get(
        &api,
        "/datasets/synthetic/tiles/WebMercatorQuad/10/484/385.png?algorithm=gain_offset&colormap_name=brand_heat&rescale=0,100",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ct, "image/png");
    assert!(body.starts_with(PNG_MAGIC));

    let (st, ct, body) = get(&api, "/tiles/synthetic/10/484/385.png").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ct, "image/png");
    assert!(body.starts_with(PNG_MAGIC));

    let (st, ct, body) = get(&api, "/datasets/synthetic/preview.png").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ct, "image/png");
    assert!(body.starts_with(PNG_MAGIC));

    let (st, ct, body) = get(&api, "/datasets/synthetic/bbox/-10,40,-9,41/8x8.png").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ct, "image/png");
    assert!(body.starts_with(PNG_MAGIC));

    let (st, _, body) = get(&api, "/datasets/synthetic/point/-9.5,40.5").await;
    assert_eq!(st, StatusCode::OK);
    let ds_pt: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(ds_pt["values"][0], 25.0);

    let (st, _, body) = get(&api, "/datasets/synthetic/statistics").await;
    assert_eq!(st, StatusCode::OK);
    let ds_stats: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(ds_stats["b1"]["mean"], 25.0);

    let (st, _, _) = get(&api, "/datasets/missing/info").await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // ── Round 2 Regressions ──
    // R2-1: /cog/preview honors custom_algorithm (both .f32 exact values and .png pixel diff).
    let (st, _, preview_base_png) = get(
        &api,
        "/cog/preview.png?url=mem://allowed/scene.tif&colormap_name=brand_heat&rescale=0,100",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let (st, _, preview_alg_png) = get(
        &api,
        "/cog/preview.png?url=mem://allowed/scene.tif&algorithm=gain_offset&algorithm_params=%7B%22gain%22%3A2.0%2C%22offset%22%3A10.0%7D&colormap_name=brand_heat&rescale=0,100",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(preview_alg_png.starts_with(PNG_MAGIC));
    assert_ne!(
        preview_base_png, preview_alg_png,
        "/cog/preview.png must apply custom_algorithm instead of silently ignoring it"
    );
    let (st, _, preview_alg_f32) = get(
        &api,
        "/cog/preview.f32?url=mem://allowed/scene.tif&algorithm=gain_offset&algorithm_params=%7B%22gain%22%3A2.0%2C%22offset%22%3A10.0%7D",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let pv = f32::from_le_bytes(preview_alg_f32[0..4].try_into().unwrap());
    assert!(
        (pv - 60.0).abs() < 1e-4,
        "expected 25*2+10=60 on /cog/preview.f32, got {pv}"
    );

    // R2-2: GET /datasets lists registered custom datasets; /datasets/{name}/tiles/* hits tile
    //       cache on 2nd request and attaches geo headers.
    let (st, _, body) = get(&api, "/datasets").await;
    assert_eq!(st, StatusCode::OK);
    let ds_list: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(
        ds_list["datasets"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["id"] == "synthetic")
    );
    let before_renders = render_count.load(Ordering::Relaxed);
    let tile_uri = "/datasets/synthetic/tiles/WebMercatorQuad/10/484/385.png?colormap_name=brand_heat&rescale=0,100";
    let (st1, hdrs1, tile1) = get_with_headers(&api, tile_uri).await;
    assert_eq!(st1, StatusCode::OK);
    assert!(hdrs1.contains_key("x-tile-bbox") || hdrs1.contains_key("etag"));
    assert_eq!(render_count.load(Ordering::Relaxed), before_renders + 1);
    let (st2, _, tile2) = get_with_headers(&api, tile_uri).await;
    assert_eq!(st2, StatusCode::OK);
    assert_eq!(tile1, tile2);
    assert_eq!(
        render_count.load(Ordering::Relaxed),
        before_renders + 1,
        "second /datasets/{{name}}/tiles/* request must hit tile cache"
    );

    // R2-3: Hot-swapping a registered colormap invalidates tile_cache immediately; unregister_*
    //       removes entries and invalidates tile_cache.
    let mut inverted_lut = [[0u8; 4]; 256];
    for (i, entry) in inverted_lut.iter_mut().enumerate() {
        *entry = [255 - i as u8, i as u8, 200, 255];
    }
    engine.register_colormap("brand_heat", inverted_lut);
    let (st3, _, tile3) = get_with_headers(&api, tile_uri).await;
    assert_eq!(st3, StatusCode::OK);
    assert_ne!(
        tile1, tile3,
        "re-registering a colormap must clear tile_cache and produce updated pixels"
    );

    // R2-4: Zarr routes over custom mem:// scheme honor registered custom colormap & algorithm.
    let zarr_fixture = cogzilla_zarr::fixture::ZarrFixtureBuilder::v2()
        .consolidated(true)
        .lat_lon_f64(
            &[40.875, 40.625, 40.375, 40.125],
            &[-9.875, -9.625, -9.375, -9.125],
        )
        .array_meta(
            "var",
            &[4, 4],
            &[4, 4],
            "<f4",
            &["lat", "lon"],
            serde_json::Value::Null,
            serde_json::json!({}),
        );
    for (key, bytes) in zarr_fixture.build_files() {
        mem.insert(format!("mem://allowed/cube.zarr/{key}"), bytes);
    }
    let zarr_vals: Vec<u8> = [25.0f32; 16].iter().flat_map(|v| v.to_le_bytes()).collect();
    mem.insert("mem://allowed/cube.zarr/var/0.0", zarr_vals);

    let (st, ct, z_png) = get(
        &api,
        "/zarr/tiles/WebMercatorQuad/10/484/385.png?url=mem://allowed/cube.zarr&variable=var&colormap_name=brand_heat&algorithm=gain_offset&rescale=0,100",
    )
    .await;
    assert_eq!(
        st,
        StatusCode::OK,
        "zarr tile failed: {}",
        String::from_utf8_lossy(&z_png)
    );
    assert_eq!(ct, "image/png");
    assert!(z_png.starts_with(PNG_MAGIC));

    let (st, _, z_f32) = get(
        &api,
        "/zarr/bbox/-10,40,-9,41/4x4.f32?url=mem://allowed/cube.zarr&variable=var&algorithm=gain_offset&algorithm_params=%7B%22gain%22%3A2.0%2C%22offset%22%3A10.0%7D",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let zv = f32::from_le_bytes(z_f32[0..4].try_into().unwrap());
    assert!(
        (zv - 60.0).abs() < 1e-4,
        "expected 25*2+10=60 on /zarr/bbox.f32, got {zv}"
    );

    // R2-5: unregister_{colormap,algorithm,dataset} clean up registries cleanly.
    assert!(engine.unregister_colormap("brand_heat"));
    assert!(!engine.unregister_colormap("brand_heat"));
    let (st, _, _) = get(&api, tile_uri).await;
    assert!(st.is_client_error());

    assert!(engine.unregister_algorithm("gain_offset"));
    let (st, _, _) = get(
        &api,
        "/cog/preview.png?url=mem://allowed/scene.tif&algorithm=gain_offset",
    )
    .await;
    assert!(st.is_client_error());

    assert!(engine.unregister_dataset("synthetic"));
    let (st, _, _) = get(&api, "/datasets/synthetic/info").await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // R2-6: TileEngine::with_byte_store one-liner works end-to-end.
    let one_liner_api = Api::new(Arc::new(TileEngine::with_byte_store(mem, 4 << 20)));
    let (st, _, body) = get(
        &one_liner_api,
        "/cog/point/-9.5,40.5?url=mem://allowed/scene.tif",
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let pt: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(pt["values"][0], 25.0);
}
