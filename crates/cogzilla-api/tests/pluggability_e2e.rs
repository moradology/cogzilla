//! End-to-end HTTP pluggability tests covering all 3 pillars of issue #2724:
//! 1. Pluggable `ByteStore` via custom URI schemes (`CogStoreBuilder::register_scheme_store` +
//!    `UrlAllowlist` + `#2721` middleware) across COG & Zarr HTTP routes.
//! 2. Custom named RGBA LUT colormaps (`TileEngine::register_colormap`) & pluggable CPU pixel
//!    algorithms (`TileEngine::register_algorithm`) across tile, preview, bbox, and catalog routes.
//! 3. Custom `DatasetReader` (`Dataset::Custom` + `TileEngine::register_dataset`) across
//!    `/datasets/{name}/{info,bounds,tilejson.json,tiles,preview,bbox,point,statistics}` and
//!    `/tiles/{name}/{z}/{x}/{y}.{ext}`.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_api::{
    Api, CustomAlgorithm, DatasetReader, TileEngine, TilerError,
};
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

async fn get(api: &Api, uri: &str) -> (StatusCode, String, Bytes) {
    let req = Request::builder()
        .uri(uri)
        .body(Empty::<Bytes>::new())
        .unwrap();
    let resp = api.handle(req).await;
    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    (status, ct, body)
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
            crs: Some(CrsModel::Geographic),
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

    async fn render(&self, geobox: &GeoBox, plan: &RenderPlan) -> Result<EncodedOutput, TilerError> {
        render_via_read(self, geobox, plan).await
    }

    async fn point(&self, lon: f64, lat: f64, _opts: &PointOpts) -> Result<PointResult, TilerError> {
        let [min_x, min_y, max_x, max_y] = self.bounds;
        if lon < min_x || lon > max_x || lat < min_y || lat > max_y {
            return Err(TilerError::Empty);
        }
        Ok(PointResult {
            coordinates: [lon, lat],
            values: vec![Some(f64::from(self.value))],
            band_names: vec!["temperature".into()],
        })
    }

    async fn statistics(&self, opts: &DatasetStatsOpts) -> Result<DatasetStatistics, TilerError> {
        let geobox = GeoBox::from_bbox(self.bounds, CrsModel::Geographic, 8, 8)?;
        let buf = self.read(&geobox, &ReadOpts::default()).await?;
        let plane = buf.band_to_f32(0).unwrap();
        let stats = cogzilla_zonal::compute_f32_band_stats_typed(&plane, "temperature", &opts.stats);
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

    let engine = Arc::new(
        TileEngine::with_store(Arc::new(store))
            .with_colormap("brand_heat", brand_heat_lut())
            .with_algorithm("gain_offset", GainOffsetAlgorithm)
            .with_dataset(
                "synthetic",
                SyntheticDataset {
                    bounds: BOUNDS,
                    value: 25.0,
                },
            ),
    );
    let api = Api::new(engine);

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
    assert!(body.starts_with(PNG_MAGIC));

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
}
