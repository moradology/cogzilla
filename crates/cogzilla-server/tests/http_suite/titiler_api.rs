use crate::common;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cogzilla_server::{TileEngine, serve_listener};
use common::{
    GeoTiffBuilder, ProjectedGrid,
    write_f32_projected_geotiff as write_synthetic_f32_projected_geotiff,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("cogzilla_{prefix}_{}_{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write(&self, name: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, contents).unwrap();
        p
    }

    fn write_json(&self, name: &str, val: &Value) -> PathBuf {
        self.write(name, serde_json::to_vec(val).unwrap())
    }
}

impl std::ops::Deref for TempDir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct TestServer {
    base: String,
    client: reqwest::Client,
    engine: Arc<TileEngine>,
    task: tokio::task::JoinHandle<()>,
}

impl TestServer {
    async fn start() -> Self {
        Self::with_cache(64 * 1024 * 1024).await
    }

    async fn with_cache(cache_bytes: usize) -> Self {
        Self::with_engine(Arc::new(TileEngine::new(cache_bytes))).await
    }

    async fn with_engine(engine: Arc<TileEngine>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let engine_srv = engine.clone();
        let task = tokio::spawn(async move {
            let _ = serve_listener(engine_srv, listener).await;
        });
        Self {
            base: format!("http://{addr}"),
            client: reqwest::Client::new(),
            engine,
            task,
        }
    }

    fn url(&self, path: &str) -> String {
        if path.starts_with("http://") || path.starts_with("https://") {
            path.to_string()
        } else {
            format!("{}{path}", self.base)
        }
    }

    async fn get(&self, path: &str) -> reqwest::Response {
        self.client.get(self.url(path)).send().await.unwrap()
    }

    async fn get_status(&self, path: &str, expected: u16) -> reqwest::Response {
        let resp = self.get(path).await;
        let status = resp.status().as_u16();
        assert_eq!(
            status, expected,
            "GET {path}: expected {expected}, got {status}"
        );
        resp
    }

    async fn get_bytes(&self, path: &str) -> Vec<u8> {
        self.get_status(path, 200)
            .await
            .bytes()
            .await
            .unwrap()
            .to_vec()
    }

    async fn get_png(&self, path: &str) -> Vec<u8> {
        let bytes = self.get_bytes(path).await;
        assert!(
            bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
            "GET {path}: expected PNG magic"
        );
        bytes
    }

    async fn get_text(&self, path: &str) -> String {
        self.get_status(path, 200).await.text().await.unwrap()
    }

    async fn get_json(&self, path: &str) -> Value {
        let bytes = self.get_bytes(path).await;
        serde_json::from_slice(&bytes).unwrap()
    }

    async fn get_json_status(&self, path: &str, expected: u16) -> Value {
        let bytes = self.get_status(path, expected).await.bytes().await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    async fn get_npy(&self, path: &str) -> NpyArray {
        NpyArray::parse(&self.get_bytes(path).await)
    }

    async fn post_json(&self, path: &str, body: &Value) -> reqwest::Response {
        self.client
            .post(self.url(path))
            .header("content-type", "application/json")
            .body(body.to_string())
            .send()
            .await
            .unwrap()
    }

    async fn post_json_status(&self, path: &str, body: &Value, expected: u16) -> reqwest::Response {
        let resp = self.post_json(path, body).await;
        let status = resp.status().as_u16();
        assert_eq!(
            status, expected,
            "POST {path}: expected {expected}, got {status}"
        );
        resp
    }

    async fn post_json_ok(&self, path: &str, body: &Value) -> Value {
        let bytes = self
            .post_json_status(path, body, 200)
            .await
            .bytes()
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    async fn post_json_bytes(&self, path: &str, body: &Value) -> Vec<u8> {
        self.post_json_status(path, body, 200)
            .await
            .bytes()
            .await
            .unwrap()
            .to_vec()
    }

    async fn post_json_npy(&self, path: &str, body: &Value) -> NpyArray {
        NpyArray::parse(&self.post_json_bytes(path, body).await)
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct NpyArray {
    header: String,
    descr: String,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl NpyArray {
    fn parse(bytes: &[u8]) -> Self {
        let p = crate::common::parse_npy(bytes);
        Self {
            header: p.header.to_string(),
            descr: p.descr,
            shape: p.shape,
            data: p.body.to_vec(),
        }
    }

    fn as_f64(&self) -> Vec<f64> {
        let step = crate::common::npy_elem_bytes(&self.descr);
        self.data
            .chunks_exact(step)
            .map(|c| crate::common::read_npy_elem_as_f64(&self.descr, c))
            .collect()
    }

    fn as_f32(&self) -> Vec<f32> {
        self.as_f64().into_iter().map(|v| v as f32).collect()
    }

    fn as_u8(&self) -> &[u8] {
        &self.data
    }
}

fn png_dims(png: &[u8]) -> (u32, u32) {
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"), "not a PNG");
    (
        u32::from_be_bytes(png[16..20].try_into().unwrap()),
        u32::from_be_bytes(png[20..24].try_into().unwrap()),
    )
}

fn decode_png(png: &[u8]) -> (u32, u32, u8, Vec<u8>) {
    let img = cogzilla_codec::decode_png_image(png).expect("decode PNG");
    let color_type = png[25];
    (img.width, img.height, color_type, img.pixels)
}

fn decode_png_rgba(png: &[u8]) -> (u32, u32, Vec<[u8; 4]>) {
    assert_eq!(png[25], 6, "expected RGBA8 PNG, got color_type {}", png[25]);
    let (w, h, px) = crate::common::decode_png_rgba(png);
    (
        w,
        h,
        px.chunks_exact(4)
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect(),
    )
}

fn decode_png_alpha(png: &[u8]) -> (u32, u32, Vec<u8>) {
    assert!(
        matches!(png[25], 4 | 6),
        "expected alpha PNG (4 or 6), got {}",
        png[25]
    );
    let (w, h, px) = crate::common::decode_png_rgba(png);
    (w, h, px.chunks_exact(4).map(|c| c[3]).collect())
}

fn stac_item(id: &str, bbox: [f64; 4], assets: Value) -> Value {
    let [w, s, e, n] = bbox;
    json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": id,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]
        },
        "bbox": [w, s, e, n],
        "properties": {"datetime": "2024-01-01T00:00:00Z"},
        "assets": assets
    })
}

fn stac_asset(path: &Path) -> Value {
    json!({
        "href": path.to_string_lossy(),
        "type": "image/tiff; application=geotiff"
    })
}

#[tokio::test]
async fn full_titiler_cog_api_surface_works_end_to_end() {
    let srv = TestServer::with_cache(128 * 1024 * 1024).await;
    let tmp = TempDir::new("full_api");

    // Synthesize 2048x2048 3-band Float32 UTM 10N (30m) satellite COG using a repeated 256x256 tile (~768 KiB).
    let sat_path = tmp.path("synth_sat_utm10n_rgb.tif");
    {
        let mut tile = Vec::with_capacity(256 * 256 * 3 * 4);
        for y in 0..256u32 {
            for x in 0..256u32 {
                let b1 = 0.10 + 0.20 * (x as f32 / 255.0);
                let b2 = 0.08 + 0.15 * (y as f32 / 255.0);
                let b3 = 0.05 + 0.10 * ((x + y) as f32 / 510.0);
                for v in [b1, b2, b3] {
                    tile.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        GeoTiffBuilder::new(2048, 2048)
            .bands(3)
            .bps(32)
            .sample_format(3)
            .photometric(2)
            .tiled(256, 256)
            .geo_projected(32610, 500_000.0, 4_211_440.0, 30.0)
            .nodata("NaN")
            .repeated_tile(tile, 64)
            .write(&sat_path);
    }
    let sat_url = sat_path.to_string_lossy().to_string();

    // Synthesize 3 single-band uint16 Landsat-like bands covering SF Bay (with odd B2+B3 sums for pixel_selection tests).
    let lsat_bbox = [-123.0, 37.5, -122.2, 38.0];
    let (lsat_b4_path, lsat_b3_path, lsat_b2_path) = (
        tmp.path("synth_lsat_b4.tif"),
        tmp.path("synth_lsat_b3.tif"),
        tmp.path("synth_lsat_b2.tif"),
    );
    let write_lsat = |p: &Path, f: fn(u32, u32) -> u16| {
        let px: Vec<u16> = (0..128u32)
            .flat_map(|y| (0..128u32).map(move |x| f(x, y)))
            .collect();
        GeoTiffBuilder::new(128, 128)
            .geo_4326_bbox(lsat_bbox)
            .pixels_u16(&px)
            .write(p);
    };
    write_lsat(&lsat_b4_path, |x, y| 14_000 + (x * 20 + y * 10) as u16);
    write_lsat(&lsat_b3_path, |x, y| 11_000 + (x * 10 + y * 15) as u16);
    write_lsat(&lsat_b2_path, |x, y| 8_001 + (x * 10 + y * 15) as u16);
    let (lsat_b4, lsat_b3, lsat_b2) = (
        lsat_b4_path.to_string_lossy().to_string(),
        lsat_b3_path.to_string_lossy().to_string(),
        lsat_b2_path.to_string_lossy().to_string(),
    );

    // Synthesize STAC item referencing the synthetic Landsat bands + a non-data thumbnail.
    let stac_path = tmp.write_json(
        "synth_landsat_stac.json",
        &stac_item(
            "synth-landsat-c2",
            lsat_bbox,
            json!({
                "red": stac_asset(&lsat_b4_path),
                "green": stac_asset(&lsat_b3_path),
                "blue": stac_asset(&lsat_b2_path),
                "thumbnail": {"href": "thumb.png", "type": "image/png", "roles": ["thumbnail"]}
            }),
        ),
    );

    // Synthesize EPSG:3857 DEM (merc_path), partial-nodata coastal overlay (coastal_path), and EPSG:4326 DEM (geo4326_path).
    let merc_bounds = [-13_680_000.0, 4_520_000.0, -13_580_000.0, 4_620_000.0];
    let merc_path = tmp.path("synth_merc_dem.tif");
    {
        let mut tiles = Vec::with_capacity(16);
        for ty in 0..4u32 {
            for tx in 0..4u32 {
                let mut tile = Vec::with_capacity(128 * 128 * 4);
                for py in 0..128u32 {
                    for px in 0..128u32 {
                        let gx = (tx * 128 + px) as f32;
                        let gy = (ty * 128 + py) as f32;
                        let elev =
                            1000.0 + 300.0 * (gx * 0.05).sin() * (gy * 0.05).cos() + gx * 0.5;
                        tile.extend_from_slice(&elev.to_le_bytes());
                    }
                }
                tiles.push(tile);
            }
        }
        GeoTiffBuilder::new(512, 512)
            .bps(32)
            .sample_format(3)
            .tiled(128, 128)
            .geo_bbox(3857, merc_bounds)
            .nodata("NaN")
            .tiles_bytes(tiles)
            .write(&merc_path);
    }
    let merc_url = merc_path.to_string_lossy().to_string();

    let coastal_path = tmp.path("synth_coastal_nodata.tif");
    {
        let px: Vec<f32> = (0..128u32)
            .flat_map(|_y| (0..128u32).map(|x| if x < 64 { f32::NAN } else { 500.0 }))
            .collect();
        GeoTiffBuilder::new(128, 128)
            .geo_bbox(3857, merc_bounds)
            .nodata("NaN")
            .pixels_f32(&px)
            .write(&coastal_path);
    }
    let coastal_url = coastal_path.to_string_lossy().to_string();

    let geo4326_path = tmp.path("synth_geo4326_dem.tif");
    {
        let px: Vec<f32> = (0..256u32)
            .flat_map(|y| {
                (0..256u32).map(move |x| {
                    1000.0 + 300.0 * (x as f32 * 0.08).sin() * (y as f32 * 0.08).cos()
                })
            })
            .collect();
        GeoTiffBuilder::new(256, 256)
            .geo_4326_bbox([-123.0, 37.0, -122.0, 38.0])
            .nodata("NaN")
            .pixels_f32(&px)
            .write(&geo4326_path);
    }
    let geo_url = geo4326_path.to_string_lossy().to_string();

    // 0. GET / serves the landing page with the crate version filled in
    let landing = srv.get_status("/", 200).await;
    assert!(
        landing.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/html")
    );
    let landing = landing.text().await.unwrap();
    assert!(landing.contains(concat!("v", env!("CARGO_PKG_VERSION"))));
    assert!(!landing.contains("{{VERSION}}"));

    // 0b. Options this server does not implement are rejected, not ignored.
    let tile = format!("/cog/tiles/WebMercatorQuad/10/163/395.png?url={sat_url}");
    for (what, path) in [
        (
            "unknown algorithm",
            format!("{tile}&algorithm=does_not_exist"),
        ),
        ("unsupported resampling", format!("{tile}&resampling=bogus")),
        ("excessive padding", format!("{tile}&padding=999")),
        ("unsupported reproject", format!("{tile}&reproject=bogus")),
        ("bad rescale", format!("{tile}&rescale=abc")),
        (
            "unknown colormap",
            format!("{tile}&bidx=1&colormap_name=nope"),
        ),
        ("bad tilesize", format!("{tile}&tilesize=0")),
        (
            "unknown tms tile",
            format!("/cog/tiles/FakeQuad/10/163/395.png?url={sat_url}"),
        ),
        (
            "unknown tms tilejson",
            format!("/cog/FakeQuad/tilejson.json?url={sat_url}"),
        ),
        (
            "non-stats percentiles",
            format!("/cog/info?url={sat_url}&p=5"),
        ),
        (
            "point algorithm",
            format!("/cog/point/-122.6,37.7?url={sat_url}&algorithm=hillshade"),
        ),
        (
            "point unsupported coord_crs",
            format!("/cog/point/1,1?url={sat_url}&coord_crs=epsg:4275"),
        ),
        (
            "preview explicit dims width",
            format!("/cog/preview/256x256.png?url={sat_url}&width=300"),
        ),
        (
            "bbox explicit dims width",
            format!("/cog/bbox/-122.8,37.6,-122.5,37.8/256x256.png?url={sat_url}&width=300"),
        ),
        (
            "non-colormap orientation",
            format!("/cog/info?url={sat_url}&orientation=vertical"),
        ),
    ] {
        let body = srv.get_json_status(&path, 422).await;
        assert!(
            body["detail"][0]["msg"].is_string(),
            "{what}: 422 should match FastAPI JSON schema"
        );
    }
    // Supported spellings and parameters this server does not know are still accepted.
    for (what, path) in [
        ("tilesize alias", format!("{tile}&tilesize=512&rescale=0,1")),
        (
            "cubic_spline",
            format!("{tile}&resampling=cubic_spline&rescale=0,1"),
        ),
        ("lanczos", format!("{tile}&resampling=lanczos&rescale=0,1")),
        ("average", format!("{tile}&resampling=average&rescale=0,1")),
        ("mode", format!("{tile}&resampling=mode&rescale=0,1")),
        ("gauss", format!("{tile}&resampling=gauss&rescale=0,1")),
        ("rms", format!("{tile}&resampling=rms&rescale=0,1")),
        ("med", format!("{tile}&resampling=med&rescale=0,1")),
        ("q1", format!("{tile}&resampling=q1&rescale=0,1")),
        ("q3", format!("{tile}&resampling=q3&rescale=0,1")),
        ("sum", format!("{tile}&resampling=sum&rescale=0,1")),
        (
            "reproject=average",
            format!("{tile}&reproject=average&rescale=0,1"),
        ),
        (
            "algorithm contours",
            format!(
                "{tile}&bidx=1&algorithm=contours&algorithm_params=%7B%22increment%22:0.1,%22thickness%22:2%7D"
            ),
        ),
        (
            "algorithm contours meta",
            "/algorithms/contours".to_string(),
        ),
        (
            "reproject=bilinear",
            format!("{tile}&reproject=bilinear&rescale=0,1"),
        ),
        ("padding=0", format!("{tile}&padding=0&rescale=0,1")),
        ("padding=4", format!("{tile}&padding=4&rescale=0,1")),
        (
            "unrelated parameter",
            format!("{tile}&rescale=0,1&_cachebust=1&access_token=x"),
        ),
        ("hillshade", format!("{tile}&bidx=1&algorithm=hillshade")),
        (
            "WorldCRS84Quad",
            format!("/cog/WorldCRS84Quad/tilejson.json?url={sat_url}"),
        ),
        (
            "UTM31WGS84Quad tilejson",
            format!("/cog/UTM31WGS84Quad/tilejson.json?url={sat_url}"),
        ),
        (
            "WorldMercatorWGS84Quad tilejson",
            format!("/cog/WorldMercatorWGS84Quad/tilejson.json?url={sat_url}"),
        ),
        (
            "WGS1984Quad tile",
            format!("/cog/tiles/WGS1984Quad/2/1/1.png?url={sat_url}&rescale=0,1"),
        ),
        (
            "point coord_crs 4326",
            format!("/cog/point/-122.6,37.7?url={sat_url}&coord_crs=epsg:4326"),
        ),
        (
            "point coord_crs 32610 UTM",
            format!("/cog/point/535280,4172640?url={sat_url}&coord_crs=epsg:32610"),
        ),
        (
            "preview width query",
            format!("/cog/preview.png?url={sat_url}&width=300"),
        ),
        (
            "preview dst_crs 4326",
            format!("/cog/preview/64x64.png?url={sat_url}&dst_crs=epsg:4326"),
        ),
        (
            "preview dst_crs 3857",
            format!("/cog/preview/64x64.tif?url={sat_url}&dst_crs=epsg:3857"),
        ),
        (
            "info.geojson crs 32610",
            format!("/cog/info.geojson?url={sat_url}&crs=epsg:32610"),
        ),
        (
            "bounds crs 3857",
            format!("/cog/bounds?url={sat_url}&crs=epsg:3857"),
        ),
        (
            "bbox geotiff without dims",
            format!("/cog/bbox/-122.8,37.6,-122.5,37.8.tif?url={sat_url}&max_size=64&rescale=0,1"),
        ),
        (
            "preview max_size=0",
            format!("/cog/preview.png?url={sat_url}&max_size=0&rescale=0,1"),
        ),
        (
            "colormap vertical orientation",
            "/colorMaps/viridis?f=png&orientation=vertical".to_string(),
        ),
        ("algorithms list", "/algorithms".to_string()),
        ("algorithm hillshade", "/algorithms/hillshade".to_string()),
        ("cog validate", format!("/cog/validate?url={sat_url}")),
        (
            "cog wmts",
            format!("/cog/WebMercatorQuad/WMTSCapabilities.xml?url={sat_url}"),
        ),
        (
            "statistics custom percentiles & bins & bidx",
            format!(
                "/cog/statistics?url={sat_url}&bidx=1&p=5&p=95&histogram_bins=20&categorical=true"
            ),
        ),
        (
            "point expression",
            format!("/cog/point/-122.6,37.7?url={sat_url}&expression=b1-b2"),
        ),
        (
            "point bidx",
            format!("/cog/point/-122.6,37.7?url={sat_url}&bidx=2"),
        ),
        (
            "mosaic tile buffer+nodata",
            format!(
                "/mosaic/tiles/WebMercatorQuad/10/163/395.png?url={sat_url}&rescale=0,1&buffer=4&nodata=0"
            ),
        ),
        ("algorithm grayscale", format!("{tile}&algorithm=grayscale")),
        (
            "algorithm normalizedIndex",
            format!("{tile}&algorithm=normalizedIndex&bidx=1,2"),
        ),
        (
            "algorithm median 4-band",
            format!("{tile}&algorithm=median&bidx=1&bidx=2&bidx=3&bidx=1"),
        ),
        (
            "algorithm std 1-band",
            format!("{tile}&algorithm=std&bidx=1"),
        ),
        (
            "algorithm cast uint8 3-band",
            format!("{tile}&algorithm=cast&algorithm_params=%7B%22dtype%22:%22uint8%22%7D"),
        ),
        ("algorithm ceil 3-band", format!("{tile}&algorithm=ceil")),
        ("algorithm floor 3-band", format!("{tile}&algorithm=floor")),
        (
            "fractional buffer=0.5",
            format!("{tile}&buffer=0.5&rescale=0,1"),
        ),
        (
            "algorithm bitonal",
            format!("{tile}&algorithm=bitonal&algorithm_params=%7B%22threshold%22:0.5%7D"),
        ),
        (
            "statistics expression",
            format!("/cog/statistics?url={sat_url}&expression=b1-b2;b2-b3"),
        ),
        (
            "point multi-expression",
            format!("/cog/point/-122.6,37.7?url={sat_url}&expression=b1-b2;b2-b3"),
        ),
        (
            "cog tile geotiff",
            format!("/cog/tiles/WebMercatorQuad/10/163/395.tif?url={sat_url}&rescale=0,1"),
        ),
        (
            "cog preview geotiff",
            format!("/cog/preview/64x64.tif?url={sat_url}&rescale=0,1"),
        ),
        (
            "cog tile 3-band rgb expr",
            format!("{tile}&expression=b3*1.0;b2*1.0;b1*1.0&rescale=0,1"),
        ),
        ("ogc conformance", "/conformance".to_string()),
        (
            "cog map",
            format!("/cog/map?url={sat_url}&width=64&height=64&rescale=0,1"),
        ),
        (
            "cog map with bbox and crs",
            format!(
                "/cog/map?url={sat_url}&bbox=-122.8,37.6,-122.5,37.8&width=64&height=64&crs=epsg:3857&rescale=0,1"
            ),
        ),
        (
            "color_formula numeric channels 123",
            format!("{tile}&rescale=0,1&color_formula=Gamma%20123%201.5"),
        ),
        (
            "trailing slash normalized",
            format!("/cog/info/?url={sat_url}"),
        ),
    ] {
        let resp = srv.get_status(&path, 200).await;
        assert!(
            resp.headers().get("server-timing").is_some(),
            "{what} should include Server-Timing"
        );
    }

    let st_custom = srv
        .get_json(&format!(
            "/cog/statistics?url={sat_url}&bidx=1&p=5&p=95&histogram_bins=20"
        ))
        .await;
    assert_eq!(st_custom.as_object().unwrap().len(), 1);
    assert!(
        st_custom["b1"]["percentile_5"].is_number() && st_custom["b1"]["percentile_95"].is_number()
    );
    assert_eq!(
        st_custom["b1"]["histogram"][0].as_array().unwrap().len(),
        20
    );
    let st_cat = srv
        .get_json(&format!(
            "/cog/statistics?url={sat_url}&bidx=1&max_size=64&categorical=true&c=0&c=1"
        ))
        .await;
    assert_eq!(st_cat["b1"]["histogram"][0].as_array().unwrap().len(), 2);
    assert_eq!(st_cat["b1"]["histogram"][1], json!([0, 1]));
    assert!(st_cat["b1"]["categories"].is_object());

    let pt_expr = srv
        .get_json(&format!(
            "/cog/point/-122.6,37.7?url={sat_url}&expression=b1-b2"
        ))
        .await;
    assert_eq!(pt_expr["values"].as_array().unwrap().len(), 1);
    assert_eq!(pt_expr["band_names"][0], "b1");
    assert_eq!(pt_expr["band_descriptions"][0], "b1-b2");

    let pt_b2 = srv
        .get_json(&format!("/cog/point/-122.6,37.7?url={sat_url}&bidx=2"))
        .await;
    assert_eq!(pt_b2["values"].as_array().unwrap().len(), 1);
    assert_eq!(pt_b2["band_names"][0], "b2");

    // Multi-expression /cog/statistics and /cog/point + GeoTIFF .tif output validation
    let st_expr = srv
        .get_json(&format!(
            "/cog/statistics?url={sat_url}&expression=b1-b2;b2-b3"
        ))
        .await;
    assert!(st_expr["b1"]["mean"].is_number() && st_expr["b1"]["description"] == "b1-b2");
    assert!(st_expr["b2"]["mean"].is_number() && st_expr["b2"]["description"] == "b2-b3");

    let pt_multi = srv
        .get_json(&format!(
            "/cog/point/-122.6,37.7?url={sat_url}&expression=b1-b2;b2-b3"
        ))
        .await;
    assert_eq!(pt_multi["values"].as_array().unwrap().len(), 2);
    assert_eq!(pt_multi["band_names"], json!(["b1", "b2"]));
    assert_eq!(pt_multi["band_descriptions"], json!(["b1-b2", "b2-b3"]));

    let tif_resp = srv
        .get_status(
            &format!("/cog/tiles/WebMercatorQuad/10/163/395.tif?url={sat_url}&rescale=0,1"),
            200,
        )
        .await;
    assert_eq!(
        tif_resp.headers().get("content-type").unwrap(),
        "image/tiff; application=geotiff"
    );
    let tif_bytes = tif_resp.bytes().await.unwrap();
    assert_eq!(
        &tif_bytes[0..4],
        b"II\x2a\x00",
        "valid little-endian Classic TIFF magic"
    );
    let parsed_tif = cogzilla_tiff::parse_cog(&tif_bytes).unwrap();
    assert_eq!(
        (parsed_tif.full_res().width, parsed_tif.full_res().height),
        (256, 256)
    );
    assert_eq!(parsed_tif.geo_keys.projected_cs_type, Some(3857));

    // Out-of-bounds /cog/tiles returns 404 Not Found (matching TiTiler TileOutsideBounds)
    srv.get_status(
        &format!("/cog/tiles/WebMercatorQuad/10/0/0.png?url={sat_url}"),
        404,
    )
    .await;
    assert_eq!(
        png_dims(
            &srv.get_png(&format!("/cog/preview.png?url={sat_url}&width=300"))
                .await
        )
        .0,
        300
    );
    assert_eq!(
        png_dims(
            &srv.get_png("/colorMaps/viridis?f=png&orientation=vertical")
                .await
        ),
        (20, 256)
    );
    assert_eq!(
        png_dims(
            &srv.get_png(&format!("{tile}&tilesize=512&rescale=0,1"))
                .await
        )
        .0,
        512
    );

    // 1-5. /cog/info, info.geojson, tilejson, tiles, map.html
    let info = srv.get_json(&format!("/cog/info?url={sat_url}")).await;
    assert_eq!(
        (&info["dtype"], &info["count"], &info["width"]),
        (&json!("float32"), &json!(3), &json!(2048))
    );
    let bounds = info["wgs84_bounds"].as_array().unwrap();
    assert!(bounds[0].as_f64().unwrap() < -122.5 && bounds[2].as_f64().unwrap() > -122.5);

    let gj = srv
        .get_json(&format!("/cog/info.geojson?url={sat_url}"))
        .await;
    assert_eq!(
        (&gj["type"], &gj["geometry"]["type"]),
        (&json!("Feature"), &json!("Polygon"))
    );

    let tj = srv
        .get_json(&format!("/cog/WebMercatorQuad/tilejson.json?url={sat_url}"))
        .await;
    assert_eq!(tj["tilejson"], "3.0.0");
    assert!(
        tj["tiles"][0]
            .as_str()
            .unwrap()
            .contains("/cog/tiles/WebMercatorQuad/{z}/{x}/{y}")
    );

    srv.get_status("/cog/tiles", 200).await;
    srv.get_status("/cog/tiles/WebMercatorQuad", 200).await;
    assert!(
        srv.get_text(&format!("/cog/WebMercatorQuad/map.html?url={sat_url}"))
            .await
            .contains("maplibregl")
    );

    // 6-12. Tiles (@1x, @2x, expr, multi-COG), point, statistics, preview, bbox, feature
    srv.get_png(&format!("/cog/tiles/WebMercatorQuad/12/652/1583@1x.png?url={sat_url}&bidx=1&bidx=2&bidx=3&rescale=0,0.35")).await;
    srv.get_png(&format!("/cog/tiles/WebMercatorQuad/12/652/1583@2x.png?url={sat_url}&expression=(b1-b2)/(b1+b2)&rescale=-0.5,0.5&colormap_name=ndvi")).await;
    srv.get_png(&format!("/cog/tiles/WebMercatorQuad/12/652/1583.png?url={lsat_b4}&url={lsat_b3}&url={lsat_b2}&rescale=7500,22500")).await;

    let pt = srv
        .get_json(&format!("/cog/point/-122.65,37.773?url={sat_url}"))
        .await;
    assert_eq!(pt["band_names"].as_array().unwrap().len(), 3);
    assert!(pt["values"][0].as_f64().unwrap() > 0.0);

    let stats = srv
        .get_json(&format!("/cog/statistics?url={sat_url}&max_size=512"))
        .await;
    assert!(
        stats["b1"]["valid_pixels"].as_u64().unwrap() > 1000
            && stats["b1"]["mean"].as_f64().unwrap() > 0.0
    );

    srv.get_png(&format!(
        "/cog/preview/256x256.png?url={sat_url}&rescale=0,0.35"
    ))
    .await;
    srv.get_png(&format!(
        "/cog/bbox/-122.8,37.6,-122.5,37.9/256x256.png?url={sat_url}&rescale=0,0.35"
    ))
    .await;

    let feat = json!({
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [[[-122.8, 37.6], [-122.5, 37.6], [-122.5, 37.9], [-122.8, 37.9], [-122.8, 37.6]]]},
        "properties": {}
    });
    let feat_img = srv
        .post_json_bytes(
            &format!("/cog/feature/256x256.png?url={sat_url}&rescale=0,0.35"),
            &feat,
        )
        .await;
    assert!(feat_img.starts_with(b"\x89PNG\r\n\x1a\n"));

    // 13-14. /colorMaps, /tileMatrixSets, GeoTIFF wrapping, .npy Content-Type, WMTS ScaleDenominator
    let cmaps = srv.get_json("/colorMaps").await;
    let cmap_list = cmaps["colormaps"].as_array().unwrap();
    assert!(
        cmap_list.iter().any(|v| v["id"] == "viridis")
            && cmap_list.iter().any(|v| v["id"] == "rdylgn")
    );
    let viridis_json = srv.get_json("/colorMaps/viridis").await;
    assert_eq!(viridis_json.as_object().unwrap().len(), 256);
    assert_eq!(viridis_json["0"], json!([68, 1, 84, 255]));
    srv.get_png("/colorMaps/viridis?format=png").await;

    let tms_list = srv.get_json("/tileMatrixSets").await;
    let tms_arr = tms_list["tileMatrixSets"].as_array().unwrap();
    assert_eq!(
        tms_arr.len(),
        13,
        "expected all 13 morecantile TileMatrixSets"
    );
    for id in [
        "WebMercatorQuad",
        "WorldCRS84Quad",
        "UTM31WGS84Quad",
        "WorldMercatorWGS84Quad",
    ] {
        assert!(tms_arr.iter().any(|t| t["id"] == id));
    }

    let mosaic_tif = srv
        .get_bytes(&format!(
            "/mosaic/tiles/WebMercatorQuad/10/163/395.tif?url={sat_url}&rescale=0,1"
        ))
        .await;
    assert_eq!(&mosaic_tif[0..4], b"II\x2a\x00");
    let preview_tif = srv
        .get_bytes(&format!("/cog/preview/64x64.tif?url={sat_url}&rescale=0,1"))
        .await;
    assert_eq!(
        cogzilla_tiff::parse_cog(&preview_tif)
            .unwrap()
            .geo_keys
            .projected_cs_type,
        Some(32610)
    );

    let npy_resp = srv
        .get_status(
            &format!("/cog/tiles/WebMercatorQuad/10/163/395.npy?url={sat_url}"),
            200,
        )
        .await;
    assert_eq!(
        npy_resp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap(),
        "application/x-binary"
    );

    let first_sd = |xml: &str| -> f64 {
        xml.split("<ScaleDenominator>")
            .nth(1)
            .unwrap()
            .split("</ScaleDenominator>")
            .next()
            .unwrap()
            .parse()
            .unwrap()
    };
    let sd1 = first_sd(
        &srv.get_text(&format!(
            "/cog/WebMercatorQuad/WMTSCapabilities.xml?url={sat_url}&tile_scale=1"
        ))
        .await,
    );
    let sd2 = first_sd(
        &srv.get_text(&format!(
            "/cog/WebMercatorQuad/WMTSCapabilities.xml?url={sat_url}&tile_scale=2"
        ))
        .await,
    );
    assert!(
        ((sd1 / sd2) - 2.0).abs() < 1e-6,
        "WMTS ScaleDenominator should halve for tile_scale=2 ({sd1} vs {sd2})"
    );

    let tms_wm = srv.get_json("/tileMatrixSets/WebMercatorQuad").await;
    assert_eq!(tms_wm["id"], "WebMercatorQuad");
    assert_eq!(tms_wm["tileMatrices"].as_array().unwrap().len(), 25);

    // 15. /stac/* (MultiBaseTilerFactory(reader=STACReader))
    {
        let stac_url = stac_path.to_string_lossy();
        let assets = srv.get_json(&format!("/stac/assets?url={stac_url}")).await;
        let arr = assets.as_array().unwrap();
        assert!(
            arr.iter().any(|v| v == "red")
                && arr.iter().any(|v| v == "green")
                && arr.iter().any(|v| v == "blue")
        );
        assert!(!arr.iter().any(|v| v == "thumbnail"));

        let stac_info = srv
            .get_json(&format!(
                "/stac/info?url={stac_url}&assets=red&assets=green"
            ))
            .await;
        assert!(stac_info.get("red").is_some() && stac_info.get("green").is_some());

        let stac_tile = srv.get_png(&format!("/stac/tiles/WebMercatorQuad/12/652/1583.png?url={stac_url}&assets=red&assets=green&assets=blue&rescale=7000,20000")).await;
        let stac_ab_resp = srv.get_status(&format!("/stac/tiles/WebMercatorQuad/12/652/1583.png?url={stac_url}&asset_bidx=red|1&asset_bidx=green|1&asset_bidx=blue|1&rescale=7000,20000"), 200).await;
        assert_eq!(
            stac_ab_resp
                .headers()
                .get("x-assets")
                .and_then(|v| v.to_str().ok()),
            Some("red,green,blue")
        );
        assert_eq!(
            stac_ab_resp.bytes().await.unwrap().as_ref(),
            stac_tile.as_slice()
        );

        srv.get_png(&format!("/stac/tiles/WebMercatorQuad/12/652/1583.png?url={stac_url}&expression=(red-green)/(red+green)&rescale=-0.5,0.5&colormap_name=rdylgn")).await;
        assert_eq!(srv.get_json(&format!("/stac/WebMercatorQuad/tilejson.json?url={stac_url}&assets=red&assets=green&assets=blue")).await["tilejson"], "3.0.0");

        let stac_pt = srv
            .get_json(&format!(
                "/stac/point/-122.65,37.77?url={stac_url}&assets=red&assets=green&assets=blue"
            ))
            .await;
        assert_eq!(
            (
                stac_pt["values"].as_array().unwrap().len(),
                stac_pt["band_names"].as_array().unwrap().len()
            ),
            (3, 3)
        );

        let stac_astats = srv
            .get_json(&format!(
                "/stac/asset_statistics?url={stac_url}&assets=red&assets=green&max_size=256"
            ))
            .await;
        assert!(stac_astats.get("red").is_some() && stac_astats.get("green").is_some());
        let stac_stats = srv
            .get_json(&format!(
                "/stac/statistics?url={stac_url}&assets=red&assets=green&max_size=256"
            ))
            .await;
        assert!(stac_stats.get("b1").is_some() && stac_stats.get("b2").is_some());
        srv.get_png(&format!("/stac/preview/256x256.png?url={stac_url}&assets=red&assets=green&assets=blue&rescale=7000,20000")).await;
    }

    // 16. Dynamic early-exit COG mosaic (/mosaic/tiles/...)
    {
        let engine = &srv.engine;
        let client = &srv.client;
        let base = &srv.base;
        // Proof 1: When the front scene covers 100% of the tile, background URLs are NEVER opened!
        {
            let hits = Arc::new(AtomicU64::new(0));
            let hits_srv = hits.clone();
            let bg_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let bg_addr = bg_listener.local_addr().unwrap();
            tokio::spawn(async move {
                while bg_listener.accept().await.is_ok() {
                    hits_srv.fetch_add(1, Ordering::Relaxed);
                }
            });
            let bg_url = format!("http://{bg_addr}/never_touched.tif");
            srv.get_png(&format!("/mosaic/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&url={bg_url}&rescale=0,2500&colormap_name=viridis")).await;
            assert_eq!(
                hits.load(Ordering::Relaxed),
                0,
                "background scene should never be opened when front scene covers 100%"
            );
        }

        // Proof 2: When the front scene has partial nodata holes (synthetic coastal fixture),
        // the mosaic fills those holes from the background scene!
        {
            let bytes = srv.get_png(&format!("/mosaic/tiles/WebMercatorQuad/12/655/1583.png?url={coastal_url}&url={merc_url}&rescale=0,2500&colormap_name=viridis")).await;
            assert_eq!(
                bytes[25], 2,
                "expected opaque RGB PNG (color_type=2) after filling coastal nodata holes"
            );
        }

        // 17. Indexed spatial catalog mosaic (/mosaic/{name}/tiles/...)
        {
            use cogzilla_proj::{TileCoord, tile_bounds_3857};
            use cogzilla_server::{InMemoryCatalog, SceneEntry};
            let [tx0, ty0, tx1, ty1] = tile_bounds_3857(TileCoord::new(12, 655, 1583)).to_array();
            let bbox = [tx0 - 500.0, ty0 - 500.0, tx1 + 500.0, ty1 + 500.0];
            let cat = InMemoryCatalog::new(vec![
                SceneEntry {
                    uri: merc_url.clone(),
                    bbox_3857: bbox,
                    priority: 100,
                },
                SceneEntry {
                    uri: "/nonexistent/low_priority_scene.tif".into(),
                    bbox_3857: bbox,
                    priority: 10,
                },
            ]);
            engine.register_catalog("demo", Arc::new(cat));
            srv.get_png("/mosaic/demo/tiles/WebMercatorQuad/12/655/1583.png?rescale=0,2500&colormap_name=viridis").await;
            srv.get_png("/mosaic/demo/tiles/WebMercatorQuad/12/0/0.png")
                .await;
            srv.get_status("/mosaic/nope/tiles/WebMercatorQuad/12/655/1583.png", 404)
                .await;
        }

        // 18. HTTP Caching (ETag, Cache-Control, If-None-Match -> 304) & /metrics
        {
            let tile_url = format!(
                "{base}/cog/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&rescale=0,2500&colormap_name=viridis"
            );
            let r1 = srv.get_status(&tile_url, 200).await;
            let etag = r1
                .headers()
                .get("etag")
                .expect("ETag missing")
                .to_str()
                .unwrap()
                .to_string();
            let cc = r1
                .headers()
                .get("cache-control")
                .expect("Cache-Control missing")
                .to_str()
                .unwrap();
            assert!(cc.contains("public"), "unexpected Cache-Control: {cc}");
            let _ = r1.bytes().await.unwrap();

            let r2 = client
                .get(&tile_url)
                .header("If-None-Match", &etag)
                .send()
                .await
                .unwrap();
            assert_eq!(r2.status(), 304);
            assert!(r2.bytes().await.unwrap().is_empty());

            let m = srv.get_status("/metrics", 200).await;
            assert!(
                m.headers()
                    .get("content-type")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .starts_with("text/plain")
            );
            let body = m.text().await.unwrap();
            for metric in [
                "cogzilla_tiles_served_total ",
                "cogzilla_http_304_not_modified_total 1",
                "cogzilla_tile_cache_coalesced_total ",
            ] {
                assert!(body.contains(metric), "missing metric {metric}");
            }
        }

        // 19. MosaicJSON (/mosaicjson/*) & Dynamic Registration (POST /mosaic/register)
        {
            let qk = cogzilla_server::tile_to_quadkey(12, 655, 1583);
            let mj_doc = json!({
                "mosaicjson": "0.0.3", "minzoom": 10, "maxzoom": 16, "quadkey_zoom": 12,
                "bounds": [-123.0, 37.0, -122.0, 38.0],
                "tiles": { qk: [merc_url.clone(), "/nonexistent_bg.tif"] }
            });
            let mj_url = tmp
                .write_json("test_mosaic.json", &mj_doc)
                .to_string_lossy()
                .to_string();

            let mj_info = srv
                .get_json(&format!("/mosaicjson/info?url={mj_url}"))
                .await;
            assert_eq!(
                (
                    &mj_info["quadkey_zoom"],
                    &mj_info["tiles_count"],
                    &mj_info["mosaic_tilematrixset"]
                ),
                (&json!(12), &json!(1), &json!("WebMercatorQuad"))
            );
            assert!(
                mj_info["quadkeys"]
                    .as_array()
                    .is_some_and(|a| !a.is_empty())
                    && mj_info["crs"].is_string()
            );

            srv.get_png(&format!("/mosaicjson/tiles/WorldCRS84Quad/10/327/297.png?url={mj_url}&rescale=0,2500&colormap_name=viridis")).await;
            srv.get_png(&format!("/mosaicjson/tiles/WebMercatorQuad/12/655/1583.png?url={mj_url}&rescale=0,2500&colormap_name=viridis")).await;

            assert_eq!(
                srv.get_json(&format!("/mosaicjson/info.geojson?url={mj_url}"))
                    .await["type"],
                "Feature"
            );
            assert_eq!(
                srv.get_json(&format!("/mosaicjson/assets?url={mj_url}"))
                    .await
                    .as_array()
                    .unwrap()
                    .len(),
                2
            );
            assert!(
                !srv.get_json(&format!("/mosaicjson/point/-122.4,37.75?url={mj_url}"))
                    .await["assets"]
                    .as_array()
                    .unwrap()
                    .is_empty()
            );
            let mj_pt_expr = srv
                .get_json(&format!(
                    "/mosaicjson/point/-122.4,37.75?url={mj_url}&expression=b1*2"
                ))
                .await;
            assert_eq!(
                (
                    &mj_pt_expr["assets"][0]["band_names"][0],
                    &mj_pt_expr["assets"][0]["band_descriptions"][0]
                ),
                (&json!("b1"), &json!("b1*2"))
            );
            assert!(
                srv.get_json(&format!("/mosaicjson/statistics?url={mj_url}&max_size=128"))
                    .await["b1"]["mean"]
                    .is_number()
            );
            srv.get_png(&format!("/mosaicjson/bbox/-122.5,37.7,-122.3,37.8/64x64.png?url={mj_url}&rescale=0,2500&colormap_name=viridis")).await;
            srv.get_status(
                &format!("/mosaicjson/tiles/WebMercatorQuad/12/0/0.png?url={mj_url}&buffer=8"),
                404,
            )
            .await;

            srv.post_json_status(
                "/mosaic/register",
                &json!({"name": "live_mj", "catalog": mj_doc}),
                200,
            )
            .await;
            srv.get_status("/mosaic/live_mj/tiles/WebMercatorQuad/12/655/1583.png?rescale=0,2500&colormap_name=viridis", 200).await;
        }

        // 20. Terrain Tiles: Terrarium & Mapbox Terrain-RGB (?algorithm=...)
        for alg in ["terrarium", "terrainrgb"] {
            let bytes = srv
                .get_png(&format!(
                    "/cog/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&algorithm={alg}"
                ))
                .await;
            assert_eq!(bytes[25], 2, "expected RGB PNG for algorithm={alg}");
            let npy = srv
                .get_npy(&format!(
                    "/cog/tiles/WebMercatorQuad/12/655/1583.npy?url={merc_url}&algorithm={alg}"
                ))
                .await;
            assert_eq!(
                npy.shape,
                vec![4, 256, 256],
                "expected 3-band RGB + mask NPY for {alg}"
            );
        }

        // 21. On-the-Fly DEM Hillshade, Slope, Aspect, Shaded Relief, Curvature, Geomorphometry, Horizon
        for alg in ["hillshade", "multidirectional_hillshade", "slope", "aspect"] {
            let bytes = srv.get_png(&format!("/cog/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&algorithm={alg}&azimuth=315&altitude=45&z_factor=2.0")).await;
            assert!(
                matches!(bytes[25], 0 | 3 | 4),
                "expected grayscale/LA/indexed PNG for {alg}, got {}",
                bytes[25]
            );
        }
        {
            let meta_json = srv.get_json("/algorithms/multidirectional_hillshade").await;
            assert_eq!(
                (
                    &meta_json["outputs"]["dtype"],
                    &meta_json["parameters"]["altitude"]["default"]
                ),
                (&json!("uint8"), &json!(30.0))
            );
            let _ = srv
                .get_json(&format!(
                    "/cog/statistics?url={merc_url}&algorithm=multidirectional_hillshade"
                ))
                .await;

            let sr_png_b = srv.get_png(&format!("/cog/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&algorithm=shaded_relief&rescale=100,1400&blend_intensity=0.6&multidirectional=true")).await;
            assert!(
                matches!(sr_png_b[25], 2 | 6),
                "expected RGB/RGBA PNG for shaded_relief, got {}",
                sr_png_b[25]
            );
            let sr_npy = srv.get_npy(&format!("/cog/tiles/WebMercatorQuad/12/655/1583.npy?url={merc_url}&algorithm=shaded_relief&rescale=100,1400&colormap_name=terrain")).await;
            assert_eq!(
                (sr_npy.descr.as_str(), sr_npy.shape.as_slice()),
                ("|u1", &[4, 256, 256][..])
            );
            srv.get_status(&format!("/cog/tiles/WebMercatorQuad/12/655/1583.tif?url={merc_url}&algorithm=shaded_relief&rescale=100,1400"), 200).await;
            srv.get_status(
                &format!("/cog/statistics?url={merc_url}&algorithm=shaded_relief"),
                400,
            )
            .await;
        }

        // Curvature algorithm suite (#721)
        {
            let curv_meta = srv.get_json("/algorithms/curvature").await;
            assert_eq!(curv_meta["outputs"]["dtype"], "float32");
            assert_eq!(
                curv_meta["parameters"]["kind"]["enum"],
                json!(["mean", "profile", "planform", "tangential", "gaussian"])
            );
            let bad_txt = srv.get_status(&format!("/cog/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&algorithm=curvature&algorithm_params=%7B%22kind%22%3A%22bad%22%7D"), 400).await.text().await.unwrap();
            assert!(
                bad_txt.contains("literal_error"),
                "expected literal_error, got: {bad_txt}"
            );

            for kind in ["mean", "profile", "planform", "tangential", "gaussian"] {
                srv.get_png(&format!("/cog/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&algorithm=curvature&algorithm_params=%7B%22kind%22%3A%22{kind}%22%7D")).await;
                let npy = srv.get_npy(&format!("/cog/tiles/WebMercatorQuad/12/655/1583.npy?url={merc_url}&algorithm=curvature&algorithm_params=%7B%22kind%22%3A%22{kind}%22%7D")).await;
                assert_eq!(npy.descr, "<f4", "expected <f4 NPY for {kind}");
            }
            assert!(
                srv.get_bytes(&format!(
                    "/cog/tiles/WebMercatorQuad/12/655/1583.tif?url={merc_url}&algorithm=curvature"
                ))
                .await
                .len()
                    > 100
            );

            let merc_st = srv
                .get_json(&format!(
                    "/cog/statistics?url={merc_url}&algorithm=curvature"
                ))
                .await;
            assert!(
                merc_st["b1"]["min"].as_f64().unwrap().abs() < 1.0
                    && merc_st["b1"]["max"].as_f64().unwrap().abs() < 1.0
            );

            {
                let geo_st = srv
                    .get_json(&format!(
                        "/cog/statistics?url={geo_url}&algorithm=curvature"
                    ))
                    .await;
                let (gmin, gmax) = (
                    geo_st["b1"]["min"].as_f64().unwrap(),
                    geo_st["b1"]["max"].as_f64().unwrap(),
                );
                assert!(
                    gmin.abs() < 5.0 && gmax.abs() < 5.0 && (gmax - gmin) > 1e-5,
                    "expected physical m^-1 on 4326: {geo_st}"
                );
            }
        }

        // Geomorphometry (#722) & Horizon (#794) suites + tile-boundary seam checks
        {
            let tpi_meta = srv.get_json("/algorithms/tpi").await;
            assert_eq!(
                (
                    &tpi_meta["parameters"]["radius"]["default"],
                    &tpi_meta["parameters"]["radius"]["maximum"]
                ),
                (&json!(1), &json!(32))
            );
            srv.get_status(&format!("/cog/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&algorithm=tpi&algorithm_params=%7B%22radius%22%3A33%7D"), 400).await;

            for qs in [
                "algorithm=tri",
                "algorithm=roughness",
                "algorithm=tpi&algorithm_params=%7B%22radius%22%3A1%7D",
                "algorithm=tpi&algorithm_params=%7B%22radius%22%3A16%7D",
            ] {
                srv.get_png(&format!(
                    "/cog/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&{qs}"
                ))
                .await;
                assert_eq!(
                    srv.get_npy(&format!(
                        "/cog/tiles/WebMercatorQuad/12/655/1583.npy?url={merc_url}&{qs}"
                    ))
                    .await
                    .descr,
                    "<f4"
                );
            }
            assert!(
                srv.get_json(&format!("/cog/statistics?url={merc_url}&algorithm=tri"))
                    .await["b1"]["min"]
                    .as_f64()
                    .unwrap()
                    >= 0.0
            );
            assert!(
                srv.get_json(&format!(
                    "/cog/statistics?url={merc_url}&algorithm=roughness"
                ))
                .await["b1"]["min"]
                    .as_f64()
                    .unwrap()
                    >= 0.0
            );
            let tpi16_st = srv
                .get_json(&format!(
                    "/cog/statistics?url={merc_url}&algorithm=tpi&radius=16"
                ))
                .await;
            assert!(
                tpi16_st["b1"]["min"].as_f64().unwrap() < 0.0
                    && tpi16_st["b1"]["max"].as_f64().unwrap() > 0.0
            );

            let svf_meta = srv.get_json("/algorithms/svf").await;
            assert_eq!(
                (
                    &svf_meta["parameters"]["radius"]["default"],
                    &svf_meta["parameters"]["radius"]["maximum"],
                    &svf_meta["outputs"]["dtype"]
                ),
                (&json!(32), &json!(64), &json!("float32"))
            );
            let open_meta = srv.get_json("/algorithms/openness").await;
            assert_eq!(
                (
                    &open_meta["parameters"]["kind"]["default"],
                    &open_meta["outputs"]["dtype"]
                ),
                (&json!("positive"), &json!("float32"))
            );
            let shd_meta = srv.get_json("/algorithms/shadows").await;
            assert_eq!(
                (
                    &shd_meta["parameters"]["azimuth"]["default"],
                    &shd_meta["parameters"]["altitude"]["default"],
                    &shd_meta["outputs"]["dtype"]
                ),
                (&json!(315.0), &json!(25.0), &json!("float32"))
            );

            for bad_qs in [
                "algorithm=svf&algorithm_params=%7B%22radius%22%3A65%7D",
                "algorithm=svf&algorithm_params=%7B%22directions%22%3A3%7D",
                "algorithm=openness&algorithm_params=%7B%22kind%22%3A%22bogus%22%7D",
                "algorithm=shadows&algorithm_params=%7B%22altitude%22%3A95%7D",
            ] {
                srv.get_status(
                    &format!("/cog/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&{bad_qs}"),
                    400,
                )
                .await;
            }
            for qs in [
                "algorithm=svf&algorithm_params=%7B%22radius%22%3A16%2C%22directions%22%3A8%7D",
                "algorithm=openness&algorithm_params=%7B%22kind%22%3A%22positive%22%2C%22radius%22%3A16%2C%22directions%22%3A8%7D",
                "algorithm=openness&algorithm_params=%7B%22kind%22%3A%22negative%22%2C%22radius%22%3A16%2C%22directions%22%3A8%7D",
                "algorithm=shadows&algorithm_params=%7B%22azimuth%22%3A315%2C%22altitude%22%3A20%2C%22radius%22%3A16%7D",
            ] {
                srv.get_png(&format!(
                    "/cog/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&{qs}"
                ))
                .await;
                assert_eq!(
                    srv.get_npy(&format!(
                        "/cog/tiles/WebMercatorQuad/12/655/1583.npy?url={merc_url}&{qs}"
                    ))
                    .await
                    .descr,
                    "<f4"
                );
                assert!(
                    srv.get_bytes(&format!(
                        "/cog/tiles/WebMercatorQuad/12/655/1583.tif?url={merc_url}&{qs}"
                    ))
                    .await
                    .len()
                        > 100
                );
            }
            for qs in [
                "algorithm=svf&radius=16&directions=8",
                "algorithm=shadows&azimuth=315&altitude=20&radius=16",
            ] {
                let st = srv
                    .get_json(&format!("/cog/statistics?url={merc_url}&{qs}"))
                    .await;
                assert!(
                    st["b1"]["min"].as_f64().unwrap() >= 0.0
                        && st["b1"]["max"].as_f64().unwrap() <= 1.0001
                );
            }
            let sr_plain = srv.get_png(&format!("/cog/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&algorithm=shaded_relief")).await;
            let sr_lit = srv.get_png(&format!("/cog/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&algorithm=shaded_relief&algorithm_params=%7B%22cast_shadows%22%3Atrue%2C%22ambient_svf%22%3A0.4%2C%22shadow_radius%22%3A16%7D")).await;
            assert_ne!(
                sr_plain, sr_lit,
                "cast_shadows/ambient_svf must alter shaded_relief output"
            );

            // Adjacent WebMercatorQuad tile-boundary seam check for both TPI(r=16) and SVF(r=16)
            let [lx0, ly0, lx1, ly1] =
                cogzilla_proj::tile_bounds_3857(cogzilla_proj::TileCoord::new(12, 655, 1583))
                    .to_array();
            let (mid_x, half_w) = (lx1, 0.5 * (lx1 - lx0));
            for (label, qs) in [
                ("TPI(r=16)", "algorithm=tpi&radius=16"),
                ("SVF(r=16)", "algorithm=svf&radius=16&directions=8"),
            ] {
                let l = srv
                    .get_npy(&format!(
                        "/cog/tiles/WebMercatorQuad/12/655/1583.npy?url={merc_url}&{qs}"
                    ))
                    .await
                    .as_f32();
                let r = srv
                    .get_npy(&format!(
                        "/cog/tiles/WebMercatorQuad/12/656/1583.npy?url={merc_url}&{qs}"
                    ))
                    .await
                    .as_f32();
                let s = srv.get_npy(&format!("/cog/bbox/{},{},{},{}/256x256.npy?url={merc_url}&coord_crs=epsg:3857&dst_crs=epsg:3857&{qs}", mid_x - half_w, ly0, mid_x + half_w, ly1)).await.as_f32();
                let max_err = (16..240).fold(0.0f32, |acc, py| {
                    acc.max((l[py * 256 + 255] - s[py * 256 + 127]).abs())
                        .max((r[py * 256] - s[py * 256 + 128]).abs())
                });
                assert!(
                    max_err < 1e-3,
                    "{label} HTTP tile-boundary seam error: {max_err}"
                );
            }
        }

        // algorithm_params JSON, mixed-CRS composite, Audit c40/c42/c45/c47/c48/c69/c75/c77/c78
        {
            let b_default = srv
                .get_png(&format!(
                    "/cog/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&algorithm=hillshade"
                ))
                .await;
            let b_json = srv.get_png(&format!("/cog/tiles/WebMercatorQuad/12/655/1583.png?url={merc_url}&algorithm=hillshade&algorithm_params=%7B%22azimuth%22%3A180%2C%22angle_altitude%22%3A30%2C%22z_factor%22%3A2.5%7D")).await;
            assert_ne!(
                b_default, b_json,
                "algorithm_params JSON should alter hillshade lighting"
            );

            srv.get_png(&format!("/cog/tiles/WebMercatorQuad/12/655/1583.png?url={sat_url}&url={merc_url}&expression=b1+b2&rescale=0,500")).await;
            srv.get_status(&format!("/cog/preview/5000x5000.tif?url={merc_url}"), 400)
                .await;

            let nad83 = cogzilla_tiff::parse_cog(
                &srv.get_bytes(&format!(
                    "/cog/bbox/-122.5,37.7,-122.4,37.8/16x16.tif?url={merc_url}&dst_crs=EPSG:4269"
                ))
                .await,
            )
            .unwrap();
            assert_eq!(
                (
                    nad83.geo_keys.model_type,
                    nad83.geo_keys.geographic_type,
                    nad83.geo_keys.projected_cs_type
                ),
                (Some(2), Some(4269), None)
            );
            assert_eq!(
                nad83.full_res().sample_type,
                cogzilla_raster::SampleType::Float32
            );

            let styled = cogzilla_tiff::parse_cog(&srv.get_bytes(&format!("/cog/bbox/-122.5,37.7,-122.4,37.8/16x16.tif?url={merc_url}&rescale=0,2500&colormap_name=viridis")).await).unwrap();
            assert_eq!(
                styled.full_res().sample_type,
                cogzilla_raster::SampleType::Uint8
            );
            let mosaic_f32 = cogzilla_tiff::parse_cog(
                &srv.get_bytes(&format!(
                    "/mosaic/tiles/WebMercatorQuad/12/655/1583.tif?url={merc_url}"
                ))
                .await,
            )
            .unwrap();
            assert_eq!(
                mosaic_f32.full_res().sample_type,
                cogzilla_raster::SampleType::Float32
            );
            let contours = cogzilla_tiff::parse_cog(
                &srv.get_bytes(&format!(
                    "/cog/tiles/WebMercatorQuad/12/655/1583.tif?url={merc_url}&algorithm=contours"
                ))
                .await,
            )
            .unwrap();
            assert_eq!(
                contours.full_res().sample_type,
                cogzilla_raster::SampleType::Uint8
            );

            let bad_wmts = srv
                .get(&format!("/cog/a&b/WMTSCapabilities.xml?url={merc_url}"))
                .await
                .status();
            assert!(
                bad_wmts == 404 || bad_wmts == 422,
                "unknown WMTS TMS should be rejected, got {bad_wmts}"
            );
            srv.get_status(
                &format!("/cog/tiles/WebMercatorQuad/1/0/0.png?url={sat_url}&buffer=2&rescale=0,1"),
                200,
            )
            .await;

            let const_stats = srv
                .get_json(&format!(
                    "/cog/statistics?url={merc_url}&expression=42&max_size=64"
                ))
                .await;
            assert!(
                (const_stats["b1"]["mean"].as_f64().unwrap() - 42.0).abs() < 1e-4
                    && const_stats["b1"]["description"] == "42"
            );

            let mut pal = vec![[10u8, 20, 30, 255]; 300];
            pal[299] = [200, 150, 100, 255];
            assert_eq!(
                cogzilla_kernel::CustomColormapLookup::from_rgba_palette(&pal)
                    .color(299.0, 0.0, 1.0),
                [200, 150, 100, 255]
            );

            // Audit c69: antimeridian (w > e) and inverted (s > n) STAC Item bboxes on /stac/map
            let am_url = tmp.write_json("stac_am.json", &json!({"type":"Feature","stac_version":"1.0.0","id":"fiji-antimeridian","bbox":[177.0,-20.0,-178.0,-16.0],"geometry":null,"properties":{},"assets":{"b1":stac_asset(&sat_path)}})).to_string_lossy().to_string();
            srv.get_status(
                &format!("/stac/map?url={am_url}&assets=b1&max_size=128&rescale=0,1"),
                404,
            )
            .await;
            let inv_url = tmp.write_json("stac_inv.json", &json!({"type":"Feature","stac_version":"1.0.0","id":"inverted-bbox","bbox":[0.0,10.0,1.0,-10.0],"geometry":null,"properties":{},"assets":{"b1":stac_asset(&sat_path)}})).to_string_lossy().to_string();
            srv.get_status(
                &format!("/stac/map?url={inv_url}&assets=b1&rescale=0,1"),
                400,
            )
            .await;

            // Audit c75/c77/c78: GeometryCollection PolygonMask + constant expr + mixed-grid + 2-vertex rejection
            let gc_poly = json!({"type": "GeometryCollection", "geometries": [{"type": "Polygon", "coordinates": [[[-122.65, 37.76], [-122.60, 37.76], [-122.65, 37.80], [-122.65, 37.76]]]}]});
            let f32s = |b: &[u8]| -> Vec<f32> {
                b.chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            };
            for path in [
                format!("/cog/feature/32x32.f32?url={sat_url}&expression=1"),
                format!("/cog/feature/32x32.f32?url={sat_url}&url={merc_url}&expression=1"),
            ] {
                let vals = f32s(&srv.post_json_bytes(&path, &gc_poly).await);
                assert_eq!(vals.len(), 32 * 32);
                assert!(vals[31].is_nan() && vals[30 * 32 + 1] == 1.0, "{path}");
            }
            let two_vtx =
                json!({"type": "Polygon", "coordinates": [[[-122.65, 37.76], [-122.60, 37.80]]]});
            srv.post_json_status(
                &format!("/cog/feature/32x32.png?url={merc_url}&rescale=0,2500"),
                &two_vtx,
                400,
            )
            .await;

            let mg_b2 = f32s(&srv.post_json_bytes(&format!("/cog/feature/32x32.f32?url={merc_url}&url={sat_url}&expression=where(b2%3E=0,b2,0)"), &gc_poly).await);
            assert!(mg_b2[31].is_nan() && mg_b2[30 * 32 + 1].is_finite());

            srv.get_png(&format!("/mosaic/tiles/WebMercatorQuad/12/655/1583.png?url=/nonexistent_cogzilla_scene_0.tif&url={merc_url}&rescale=0,2500")).await;

            let bidx_stac = tmp.write_json("stac_bidx.json", &json!({"type":"Feature","stac_version":"1.0.0","id":"bidx-order","bbox":[-122.8,37.6,-122.5,37.9],"geometry":null,"properties":{},"assets":{"visual":stac_asset(&sat_path)}}));
            let bidx_stats = srv
                .get_json(&format!(
                    "/stac/statistics?url={}&assets=visual&bidx=3&bidx=1&max_size=64",
                    bidx_stac.display()
                ))
                .await;
            assert_eq!(
                (
                    bidx_stats["b1"]["description"].as_str(),
                    bidx_stats["b2"]["description"].as_str()
                ),
                (Some("visual_b3"), Some("visual_b1"))
            );

            // MosaicJSON tile assets & pixel_selection
            let pair_arr = json!([sat_path.to_str().unwrap(), merc_path.to_str().unwrap()]);
            let mj_ps = tmp.write_json("mj_ps.json", &json!({"mosaicjson":"0.0.2","minzoom":8,"maxzoom":14,"bounds":[-123.0,37.0,-121.5,38.5],"quadkey_zoom":8,"tiles":{"02301020":pair_arr,"02301021":pair_arr,"02301022":pair_arr,"02301023":pair_arr}}));
            assert!(
                !srv.get_json(&format!(
                    "/mosaicjson/tiles/WebMercatorQuad/12/655/1583/assets?url={}",
                    mj_ps.display()
                ))
                .await
                .as_array()
                .unwrap()
                .is_empty()
            );
            assert!(
                !srv.get_json(&format!(
                    "/mosaicjson/point/-122.4,37.75/assets?url={}",
                    mj_ps.display()
                ))
                .await
                .as_array()
                .unwrap()
                .is_empty()
            );

            let ps_tile = "/mosaic/tiles/WebMercatorQuad/12/657/1582";
            let sat_tile = "/mosaic/tiles/WebMercatorQuad/12/652/1583";
            let hi_v = f32s(
                &srv.get_bytes(&format!(
                    "{ps_tile}.f32?url={merc_url}&url={sat_url}&bidx=1&pixel_selection=highest"
                ))
                .await,
            )
            .into_iter()
            .find(|v| v.is_finite())
            .unwrap_or(f32::NAN);
            let lo_v = f32s(
                &srv.get_bytes(&format!(
                    "{ps_tile}.f32?url={merc_url}&url={sat_url}&bidx=1&pixel_selection=lowest"
                ))
                .await,
            )
            .into_iter()
            .find(|v| v.is_finite())
            .unwrap_or(f32::NAN);
            let counts = f32s(
                &srv.get_bytes(&format!(
                    "{ps_tile}.f32?url={merc_url}&url={merc_url}&bidx=1&pixel_selection=count"
                ))
                .await,
            );
            let cnt_v = counts
                .iter()
                .copied()
                .find(|v| v.is_finite())
                .unwrap_or(f32::NAN);
            assert!(
                hi_v >= lo_v
                    && (cnt_v - 2.0).abs() < 1e-4
                    && counts.len() == 256 * 256
                    && counts.iter().all(|v| *v == 0.0 || *v == 2.0)
            );

            let stdev = srv
                .get_bytes(&format!(
                    "{ps_tile}.f32?url={merc_url}&url={sat_url}&bidx=1&pixel_selection=stdev"
                ))
                .await;
            for name in ["std", "STD", "Stdev"] {
                assert_eq!(
                    srv.get_bytes(&format!(
                        "{ps_tile}.f32?url={merc_url}&url={sat_url}&bidx=1&pixel_selection={name}"
                    ))
                    .await,
                    stdev,
                    "{name}"
                );
            }
            srv.get_status(
                &format!("{ps_tile}.f32?url={merc_url}&url={sat_url}&bidx=1&pixel_selection=sum"),
                422,
            )
            .await;

            for name in ["lastbandhigh", "lastbandlow"] {
                assert_eq!(srv.get_bytes(&format!("{sat_tile}.f32?url={sat_url}&url={sat_url}&bidx=1&bidx=2&bidx=3&pixel_selection={name}")).await.len(), 2 * 256 * 256 * 4);
                srv.get_status(
                    &format!(
                        "{sat_tile}.f32?url={sat_url}&url={sat_url}&bidx=1&pixel_selection={name}"
                    ),
                    400,
                )
                .await;
            }
            assert_eq!(
                srv.get_bytes(&format!("{sat_tile}.f32?url={sat_url}&bidx=1&bidx=2&bidx=3&pixel_selection=lastbandhigh")).await,
                srv.get_bytes(&format!("{sat_tile}.f32?url={sat_url}&url={sat_url}&bidx=1&bidx=2&pixel_selection=highest")).await
            );

            let over = srv.get_status(&format!("{sat_tile}.f32?url={sat_url}&url={sat_url}&bidx=1&bidx=2&bidx=3&pixel_selection=median&tilesize=2048"), 400).await.text().await.unwrap();
            assert!(
                over.contains("pixel_selection=median exceeds memory budget (64 MiB limit)"),
                "{over}"
            );
            assert_eq!(
                srv.get_bytes(&format!(
                    "{sat_tile}.f32?url={sat_url}&url={sat_url}&bidx=1&pixel_selection=median"
                ))
                .await,
                srv.get_bytes(&format!(
                    "{sat_tile}.f32?url={sat_url}&url={sat_url}&bidx=1&pixel_selection=highest"
                ))
                .await
            );

            {
                let pair = format!("url={lsat_b2}&url={lsat_b3}&bidx=1");
                let hi = f32s(
                    &srv.get_bytes(&format!("{sat_tile}.f32?{pair}&pixel_selection=highest"))
                        .await,
                );
                let lo = f32s(
                    &srv.get_bytes(&format!("{sat_tile}.f32?{pair}&pixel_selection=lowest"))
                        .await,
                );
                assert!(
                    hi.iter()
                        .zip(&lo)
                        .any(|(h, l)| h.is_finite() && (*h + *l) % 2.0 == 1.0)
                );
                for name in ["mean", "median"] {
                    let got = f32s(
                        &srv.get_bytes(&format!("{sat_tile}.f32?{pair}&pixel_selection={name}"))
                            .await,
                    );
                    assert_eq!(got.len(), hi.len());
                    for (i, v) in got.iter().enumerate() {
                        if hi[i].is_finite() {
                            assert_eq!(
                                f64::from(*v),
                                ((f64::from(hi[i]) + f64::from(lo[i])) / 2.0).trunc(),
                                "{name} at {i}"
                            );
                        } else {
                            assert!(v.is_nan(), "{name} at {i}");
                        }
                    }
                }
            }
            let mean = f32s(
                &srv.get_bytes(&format!(
                    "{ps_tile}.f32?url={merc_url}&url={sat_url}&bidx=1&pixel_selection=mean"
                ))
                .await,
            );
            assert!(mean.iter().any(|v| v.is_finite() && v.fract() != 0.0));

            for (ext, magic) in [
                ("png", &b"\x89PNG"[..]),
                ("jpg", &[0xff, 0xd8][..]),
                ("webp", &b"RIFF"[..]),
            ] {
                for look in [
                    "",
                    "&return_mask=false",
                    "&rescale=0,100&colormap_name=viridis",
                    "&color_formula=gamma%20rgb%202",
                ] {
                    for bands in ["bidx=1", "bidx=1&bidx=2&bidx=3"] {
                        if look.contains("colormap_name") && bands != "bidx=1" {
                            continue;
                        }
                        let body = srv.get_bytes(&format!("{sat_tile}.{ext}?url={sat_url}&url={sat_url}&{bands}&pixel_selection=highest{look}")).await;
                        assert!(body.starts_with(magic), "{ext} {look} {bands}");
                    }
                }
            }

            // Sweep #1, #7, #8, #9, #10, N4 regression checks
            let cog_stac = srv.get_json(&format!("/cog/stac?url={sat_url}&id=my-sat&collection=c1&collection_url=https://example.com/c1&asset_name=rgb&asset_href=https://example.com/sat.tif&asset_roles=visual&extensions=https://example.com/ext.json")).await;
            assert_eq!(
                (
                    &cog_stac["type"],
                    &cog_stac["stac_version"],
                    &cog_stac["id"],
                    &cog_stac["collection"]
                ),
                (
                    &json!("Feature"),
                    &json!("1.1.0"),
                    &json!("my-sat"),
                    &json!("c1")
                )
            );
            assert_eq!(cog_stac["properties"]["proj:epsg"], 32610);
            assert!(cog_stac["properties"]["proj:geometry"].is_object());
            assert_eq!(
                (
                    &cog_stac["assets"]["rgb"]["href"],
                    &cog_stac["assets"]["rgb"]["roles"],
                    &cog_stac["assets"]["rgb"]["type"]
                ),
                (
                    &json!("https://example.com/sat.tif"),
                    &json!(["visual"]),
                    &json!("image/tiff; application=geotiff")
                )
            );
            assert!(
                cog_stac["assets"]["rgb"]["raster:bands"][0]["statistics"].is_object()
                    && cog_stac["assets"]["rgb"]["raster:bands"][0]["histogram"].is_object()
            );
            assert_eq!(
                cog_stac["assets"]["rgb"]["raster:bands"][0]["sampling"],
                "area"
            );
            assert!(
                cog_stac["assets"]["rgb"]["eo:bands"].is_array()
                    && cog_stac["links"][0]["rel"] == "collection"
            );
            assert!(
                cog_stac["stac_extensions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v == "https://example.com/ext.json")
            );

            assert!(
                srv.get_text(&format!("/cog/viewer?url={sat_url}"))
                    .await
                    .contains("tilejson.json")
            );

            let stac_renders = tmp.write_json("stac_renders.json", &json!({"type":"Feature","stac_version":"1.0.0","id":"renders-test","bbox":[-122.9,37.5,-122.4,38.0],"geometry":null,"properties":{},"assets":{"red":stac_asset(&sat_path)},"renders":{"visual":{"assets":["red"],"rescale":[[0,1]]}}}));
            let stac_item_url = stac_renders.to_string_lossy();
            srv.get_status(&format!("/stac/viewer?url={stac_item_url}&assets=red"), 200)
                .await;
            let renders_json = srv
                .get_json(&format!("/stac/renders?url={stac_item_url}"))
                .await;
            assert!(
                renders_json["renders"]["visual"]["valid"] == true
                    && renders_json["renders"]["visual"]["params"]["assets"][0] == "red"
                    && renders_json["links"].is_array()
            );
            let visual_render = srv
                .get_json(&format!("/stac/renders/visual?url={stac_item_url}"))
                .await;
            assert!(
                visual_render["valid"] == true
                    && visual_render["params"]["assets"][0] == "red"
                    && visual_render["links"].as_array().unwrap().len() == 3
            );
            srv.get_status(
                &format!("/stac/renders/nonexistent?url={stac_item_url}"),
                404,
            )
            .await;

            let mj_doc = json!({"mosaicjson":"0.0.3","minzoom":10,"maxzoom":12,"quadkey_zoom":10,"bounds":[-123.0,37.0,-122.0,38.0],"name":null,"attribution":null,"tiles":{"0230102033":[merc_url.clone()]}});
            let mj_val_json = srv.post_json_ok("/mosaicjson/validate", &mj_doc).await;
            assert!(
                mj_val_json["mosaicjson"] == "0.0.3"
                    && mj_val_json.get("name").is_none()
                    && mj_val_json["tiles"].is_object()
            );
            let mj_root_path = tmp.write_json("mj_root.json", &mj_doc);
            let mj_root = srv
                .get_json(&format!("/mosaicjson/?url={}", mj_root_path.display()))
                .await;
            assert!(
                mj_root["mosaicjson"] == "0.0.3"
                    && mj_root.get("name").is_none()
                    && mj_root.get("attribution").is_none()
                    && mj_root["tiles"].is_object()
            );

            let mj_cf_bytes = srv.get_png(&format!("/mosaicjson/tiles/WebMercatorQuad/10/163/395.png?url={}&rescale=0,1000&color_formula=gamma%20r%201.6", mj_root_path.display())).await;
            assert!(
                matches!(mj_cf_bytes[25], 0 | 4),
                "single-band mosaic with color_formula must stay grayscale, got {}",
                mj_cf_bytes[25]
            );
            assert!(
                srv.get_status(
                    &format!("/mosaicjson/point/0,0?url={}", mj_root_path.display()),
                    204
                )
                .await
                .bytes()
                .await
                .unwrap()
                .is_empty()
            );

            let ts_one = srv
                .get_json(&format!("/cog/tiles/WebMercatorQuad?url={sat_url}"))
                .await;
            assert!(
                ts_one["links"].as_array().is_some_and(|l| l.len() >= 3)
                    && ts_one["boundingBox"]["lowerLeft"].is_array()
                    && ts_one["tileMatrixSetLimits"]
                        .as_array()
                        .is_some_and(|l| !l.is_empty())
                    && ts_one["accessConstraints"] == "unclassified"
            );
            let tms_one = srv.get_json("/tileMatrixSets/WebMercatorQuad").await;
            assert!(
                tms_one["uri"]
                    .as_str()
                    .is_some_and(|s| s.contains("WebMercatorQuad"))
                    && tms_one["wellKnownScaleSet"]
                        .as_str()
                        .is_some_and(|s| s.contains("GoogleMapsCompatible"))
            );
            assert_eq!(
                srv.get_json("/conformance").await["conformsTo"]
                    .as_array()
                    .unwrap()
                    .len(),
                26
            );

            let mna1 = client
                .post(format!("{base}/cog/info?url={sat_url}"))
                .send()
                .await
                .unwrap();
            assert!(mna1.status() == 405 && mna1.headers().get("allow").is_some());
            srv.get_status(&format!("/cog/feature?url={sat_url}"), 405)
                .await;
            assert_eq!(
                client
                    .delete(format!("{base}/healthz"))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                405
            );

            // Gzip + Vary + Cache-Control on metadata & binary .npy, plus 13-TMS WMTS
            let gz_resp = client
                .get(format!("{base}/tileMatrixSets/WebMercatorQuad"))
                .header("accept-encoding", "gzip")
                .send()
                .await
                .unwrap();
            assert_eq!(gz_resp.status(), 200);
            assert_eq!(
                gz_resp
                    .headers()
                    .get("content-encoding")
                    .and_then(|v| v.to_str().ok()),
                Some("gzip")
            );
            assert!(
                gz_resp
                    .headers()
                    .get("vary")
                    .and_then(|v| v.to_str().ok())
                    .is_some_and(|v| v.to_ascii_lowercase().contains("accept-encoding"))
            );
            assert!(gz_resp.headers().get("cache-control").is_some());
            let tms_decomp: Value = serde_json::from_slice(
                &cogzilla_codec::decompress_gzip_limited(
                    &gz_resp.bytes().await.unwrap(),
                    1024 * 1024,
                )
                .unwrap(),
            )
            .unwrap();
            assert_eq!(tms_decomp["id"], "WebMercatorQuad");

            let wmts_all = srv
                .get_status(&format!("/cog/WMTSCapabilities.xml?url={sat_url}"), 200)
                .await;
            assert!(wmts_all.headers().get("cache-control").is_some());
            let wmts_body = wmts_all.text().await.unwrap();
            assert_eq!(
                (
                    wmts_body.matches("<Layer>").count(),
                    wmts_body.matches("<TileMatrixSet>").count(),
                    wmts_body.matches("<TileMatrixSetLimits>").count()
                ),
                (13, 26, 13)
            );
            assert!(
                wmts_body.contains("<MinTileRow>") && wmts_body.contains("<ServiceMetadataURL")
            );
            let wmts_epsg = srv.get_text(&format!("/cog/WMTSCapabilities.xml?url={sat_url}&use_epsg=true&zooms=WebMercatorQuad::9,10")).await;
            assert!(
                wmts_epsg.contains("<ows:SupportedCRS>EPSG:3857</ows:SupportedCRS>")
                    && wmts_epsg.contains("<ows:SupportedCRS>EPSG:4326</ows:SupportedCRS>")
            );
            assert!(
                wmts_epsg
                    .lines()
                    .filter(|l| l.contains("<ResourceURL"))
                    .all(|l| !l.contains("zooms="))
            );

            let npy_gz = client
                .get(format!(
                    "{base}/cog/tiles/WebMercatorQuad/12/652/1583.npy?url={sat_url}"
                ))
                .header("accept-encoding", "gzip")
                .send()
                .await
                .unwrap();
            assert_eq!(npy_gz.status(), 200);
            assert_eq!(
                npy_gz
                    .headers()
                    .get("content-encoding")
                    .and_then(|v| v.to_str().ok()),
                Some("gzip")
            );
            assert!(
                cogzilla_codec::decompress_gzip_limited(
                    &npy_gz.bytes().await.unwrap(),
                    8 * 1024 * 1024
                )
                .unwrap()
                .starts_with(b"\x93NUMPY")
            );

            // Sweep #9 J1-J6 & N4
            for ok_path in [
                format!("/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat_url}&expression="),
                format!(
                    "/cog/tiles/WebMercatorQuad/12.0/652/1583.png?url={sat_url}&bidx=1.0&tilesize=16.0"
                ),
                format!("/cog/point/-122.65,%2037.773?url={sat_url}"),
                format!("/cog/bbox/-122.8,%2037.6,-122.5,37.9/32x32.png?url={sat_url}"),
                format!("/cog/preview/32x32.png?url={sat_url}&dst_crs=EPSG:4979"),
                format!("/cog/preview/32x32.png?url={sat_url}&dst_crs=ESRI:102100"),
                format!(
                    "/cog/preview/32x32.png?url={sat_url}&dst_crs=+proj=longlat%20+datum=WGS84"
                ),
                format!("/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat_url}&rescale=0,0.3"),
                format!(
                    "/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat_url}&rescale=0,0.3&rescale=0,0.3&rescale=0,0.3"
                ),
            ] {
                srv.get_status(&ok_path, 200).await;
            }
            let j6_body = srv
                .get_status(&format!("/cog/preview/5000x5000.png?url={sat_url}"), 400)
                .await
                .text()
                .await
                .unwrap();
            assert!(
                j6_body.contains("4096") && j6_body.to_ascii_lowercase().contains("exceed"),
                "{j6_body}"
            );
            let n4_body = srv.get_status(&format!("/cog/tiles/WebMercatorQuad/12/652/1583.png?url={sat_url}&rescale=0,0.3&rescale=0,0.3"), 400).await.text().await.unwrap();
            assert!(n4_body.contains('2') && n4_body.contains('3'), "{n4_body}");
        }
    }
}

fn decode_npy_f32(bytes: &[u8]) -> Vec<f32> {
    NpyArray::parse(bytes).as_f32()
}

#[tokio::test]
async fn sweep11_l1_l2_and_sweep12_m1_self_contained() {
    let tmp = TempDir::new("l1_l2_m1");
    let (w, h) = (64u32, 64u32);
    let grad: Vec<f32> = (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| ((y * 7 + x * 3) % 97) as f32 / 100.0 + (x as f32) * 0.01)
        })
        .collect();
    let grad_path = tmp.path("grad_64_utm10n.tif");
    write_synthetic_f32_projected_geotiff(
        &grad_path,
        &ProjectedGrid {
            width: w,
            height: h,
            epsg: 32610,
            origin_x: 500_000.0,
            origin_y: 4_200_000.0,
            pixel_size: 30.0,
        },
        &grad,
    );

    let mut cat = vec![0.0f32; (w * h) as usize];
    for by in 0..16u32 {
        for bx in 0..16u32 {
            let dominant = ((by * 16 + bx) % 10 + 1) as f32;
            for dy in 0..4u32 {
                for dx in 0..4u32 {
                    let v = if dy == 0 && dx < 2 {
                        99.0
                    } else if dy == 3 && dx >= 1 {
                        88.0
                    } else {
                        dominant
                    };
                    cat[((by * 4 + dy) * w + (bx * 4 + dx)) as usize] = v;
                }
            }
        }
    }
    let cat_path = tmp.path("cat_64_utm10n.tif");
    write_synthetic_f32_projected_geotiff(
        &cat_path,
        &ProjectedGrid {
            width: w,
            height: h,
            epsg: 32610,
            origin_x: 500_000.0,
            origin_y: 4_200_000.0,
            pixel_size: 30.0,
        },
        &cat,
    );

    let unsup_path = tmp.path("robinson_54030.tif");
    write_synthetic_f32_projected_geotiff(
        &unsup_path,
        &ProjectedGrid {
            width: 16,
            height: 16,
            epsg: 54030,
            origin_x: 0.0,
            origin_y: 100_000.0,
            pixel_size: 1000.0,
        },
        &vec![42.0; 256],
    );
    let ease6933_path = tmp.path("ease_6933.tif");
    write_synthetic_f32_projected_geotiff(
        &ease6933_path,
        &ProjectedGrid {
            width: 32,
            height: 32,
            epsg: 6933,
            origin_x: -1_000_000.0,
            origin_y: 4_000_000.0,
            pixel_size: 25_000.0,
        },
        &(0..1024)
            .map(|i| (i % 50) as f32 + 10.0)
            .collect::<Vec<_>>(),
    );
    let ease3410_path = tmp.path("ease_3410.tif");
    write_synthetic_f32_projected_geotiff(
        &ease3410_path,
        &ProjectedGrid {
            width: 32,
            height: 32,
            epsg: 3410,
            origin_x: -1_000_000.0,
            origin_y: 4_000_000.0,
            pixel_size: 25_000.0,
        },
        &vec![7.0; 1024],
    );
    let ee8857_path = tmp.path("equal_earth_8857.tif");
    write_synthetic_f32_projected_geotiff(
        &ee8857_path,
        &ProjectedGrid {
            width: 32,
            height: 32,
            epsg: 8857,
            origin_x: -1_000_000.0,
            origin_y: 4_000_000.0,
            pixel_size: 25_000.0,
        },
        &vec![13.0; 1024],
    );

    let srv = TestServer::start().await;
    let (grad_url, cat_url, unsup_url) = (
        grad_path.to_string_lossy(),
        cat_path.to_string_lossy(),
        unsup_path.to_string_lossy(),
    );
    let (ease6933_url, ease3410_url, ee8857_url) = (
        ease6933_path.to_string_lossy(),
        ease3410_path.to_string_lossy(),
        ee8857_path.to_string_lossy(),
    );

    // L1: resampling=average at 1x, 2x, 4x, 8x equals exact full-res block mean
    for factor in [1u32, 2, 4, 8] {
        let out_dim = w / factor;
        let vals = srv.get_npy(&format!("/cog/preview.npy?url={grad_url}&max_size={out_dim}&resampling=average&return_mask=false")).await.as_f32();
        assert_eq!(vals.len(), (out_dim * out_dim) as usize);
        let mut max_err = 0.0f64;
        let grad_ref = &grad;
        for by in 0..out_dim {
            for bx in 0..out_dim {
                let sum: f64 = (0..factor)
                    .flat_map(|dy| {
                        (0..factor).map(move |dx| {
                            grad_ref[((by * factor + dy) * w + (bx * factor + dx)) as usize] as f64
                        })
                    })
                    .sum();
                max_err = max_err.max(
                    (vals[(by * out_dim + bx) as usize] as f64 - sum / (factor * factor) as f64)
                        .abs(),
                );
            }
        }
        assert!(max_err < 1e-6, "L1 average at {factor}x max_err={max_err}");
    }

    // L1: resampling=mode at 4x matches exact 4x4 block mode
    let mode_vals = srv
        .get_npy(&format!(
            "/cog/preview.npy?url={cat_url}&max_size=16&resampling=mode&return_mask=false"
        ))
        .await
        .as_f32();
    assert_eq!(mode_vals.len(), 256);
    for i in 0..256u32 {
        assert_eq!(
            mode_vals[i as usize],
            ((i % 10) + 1) as f32,
            "L1 mode mismatch at {i}"
        );
    }

    // L2: legacy GeoJSON `crs` member honoured on /cog/statistics and /cog/feature
    let utm_geom = json!({"type": "Polygon", "coordinates": [[[500_000.0, 4_200_000.0], [500_300.0, 4_200_000.0], [500_300.0, 4_199_700.0], [500_000.0, 4_199_700.0], [500_000.0, 4_200_000.0]]]});
    let utm_feat_crs = json!({"type": "Feature", "crs": {"type": "name", "properties": {"name": "EPSG:32610"}}, "properties": {}, "geometry": utm_geom});
    let st_crs = srv
        .post_json_ok(
            &format!("/cog/statistics?url={grad_url}&max_size=0"),
            &utm_feat_crs,
        )
        .await;
    assert!(
        (st_crs["properties"]["statistics"]["b1"]["count"]
            .as_f64()
            .unwrap()
            - 100.0)
            .abs()
            < 1e-4
    );

    let utm_fc_crs = json!({"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:32610"}}, "features": [{"type": "Feature", "properties": {}, "geometry": utm_geom}]});
    let fc_crs = srv
        .post_json_ok(
            &format!("/cog/statistics?url={grad_url}&max_size=0"),
            &utm_fc_crs,
        )
        .await;
    assert!(
        (fc_crs["features"][0]["properties"]["statistics"]["b1"]["count"]
            .as_f64()
            .unwrap()
            - 100.0)
            .abs()
            < 1e-4
    );

    srv.post_json_status(
        &format!("/cog/feature.npy?url={grad_url}&max_size=64"),
        &utm_feat_crs,
        200,
    )
    .await;

    // L2: projected coordinates without coord_crs or `crs` return 400 with hint
    let utm_no_crs = json!({"type": "Feature", "properties": {}, "geometry": utm_geom});
    for ep in [
        format!("/cog/statistics?url={grad_url}&max_size=0"),
        format!("/cog/feature.npy?url={grad_url}&max_size=64"),
    ] {
        let body = srv
            .post_json_status(&ep, &utm_no_crs, 400)
            .await
            .text()
            .await
            .unwrap();
        assert!(
            body.contains("coord_crs"),
            "400 should hint coord_crs: {body}"
        );
    }

    // M1: unsupported CRS (EPSG:54030) returns 400 on /cog/info and /cog/tiles
    for ep in [
        format!("/cog/info?url={unsup_url}"),
        format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={unsup_url}"),
    ] {
        let body = srv.get_status(&ep, 400).await.text().await.unwrap();
        assert!(
            body.to_ascii_lowercase().contains("unsupported crs"),
            "{ep}: {body}"
        );
    }

    // EPSG:6933, EPSG:3410, EPSG:8857
    for u in [&ease6933_url, &ease3410_url, &ee8857_url] {
        srv.get_status(&format!("/cog/info?url={u}"), 200).await;
        srv.get_status(
            &format!("/cog/tiles/WebMercatorQuad/2/1/1.png?url={u}"),
            200,
        )
        .await;
    }

    // Equal-area zonal statistics on EPSG:6933
    let ease_poly = json!({"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[[-1_000_000.0, 4_000_000.0], [-750_000.0, 4_000_000.0], [-750_000.0, 3_750_000.0], [-1_000_000.0, 3_750_000.0], [-1_000_000.0, 4_000_000.0]]]}});
    let st_aw = srv.post_json_ok(&format!("/cog/statistics?url={ease6933_url}&max_size=0&coord_crs=EPSG:6933&area_weighted=true"), &ease_poly).await;
    let st_un = srv.post_json_ok(&format!("/cog/statistics?url={ease6933_url}&max_size=0&coord_crs=EPSG:6933&area_weighted=false"), &ease_poly).await;
    let (b1_aw, b1_un) = (
        &st_aw["properties"]["statistics"]["b1"],
        &st_un["properties"]["statistics"]["b1"],
    );
    assert!((b1_aw["count"].as_f64().unwrap() - 100.0).abs() < 1e-4);
    let expected_area = 100.0 * 25_000.0 * 25_000.0;
    assert!((b1_aw["area"].as_f64().unwrap() - expected_area).abs() / expected_area < 1e-5);
    assert!((b1_aw["mean"].as_f64().unwrap() - b1_un["mean"].as_f64().unwrap()).abs() < 1e-12);
}

#[tokio::test]
async fn uniform_semantic_http_statuses_across_all_tms() {
    let tmp = TempDir::new("statuses");
    let utm_path = tmp.path("small_utm10n.tif");
    write_synthetic_f32_projected_geotiff(
        &utm_path,
        &ProjectedGrid {
            width: 32,
            height: 32,
            epsg: 32610,
            origin_x: 500_000.0,
            origin_y: 4_200_000.0,
            pixel_size: 30.0,
        },
        &vec![123.0; 1024],
    );
    let nodata_path = tmp.path("all_nodata_utm10n.tif");
    write_synthetic_f32_projected_geotiff(
        &nodata_path,
        &ProjectedGrid {
            width: 32,
            height: 32,
            epsg: 32610,
            origin_x: 500_000.0,
            origin_y: 4_200_000.0,
            pixel_size: 30.0,
        },
        &vec![f32::NAN; 1024],
    );

    let utm_url = utm_path.to_string_lossy().to_string();
    let nodata_url = nodata_path.to_string_lossy().to_string();
    let mj_path = tmp.write_json("gap_mosaic.json", &json!({"mosaicjson":"0.0.3","minzoom":8,"maxzoom":12,"bounds":[-125.0,35.0,-120.0,40.0],"quadkey_zoom":8,"tiles":{"02301020":[utm_url]}}));
    let mj_url = mj_path.to_string_lossy();

    let srv = TestServer::with_cache(32 * 1024 * 1024).await;
    srv.get_status(
        &format!("/cog/tiles/WebMercatorQuad/4/99/0.png?url={utm_url}"),
        404,
    )
    .await;
    srv.get_status(
        &format!("/cog/tiles/WebMercatorQuad/4/abc/0.png?url={utm_url}"),
        400,
    )
    .await;

    for (tms, zxy) in [
        ("WebMercatorQuad", "4/15/15"),
        ("WorldCRS84Quad", "4/31/15"),
        ("WorldMercatorWGS84Quad", "4/15/15"),
        ("WGS1984Quad", "4/31/15"),
        ("UPSArcticWGS84Quad", "4/0/0"),
        ("UPSAntarcticWGS84Quad", "4/0/0"),
        ("CanadianNAD83_LCC", "4/0/0"),
        ("EuropeanETRS89_LAEAQuad", "4/0/0"),
        ("NZTM2000Quad", "4/0/0"),
        ("LINZAntarticaMapTilegrid", "4/0/0"),
        ("UTM31WGS84Quad", "4/0/0"),
        ("CDB1GlobalGrid", "4/0/0"),
        ("GNOSISGlobalGrid", "4/0/0"),
    ] {
        let body = srv
            .get_status(&format!("/cog/tiles/{tms}/{zxy}.png?url={utm_url}"), 404)
            .await
            .text()
            .await
            .unwrap();
        assert!(
            body.contains("outside") && body.contains(tms),
            "404 for {tms}: {body}"
        );
    }

    srv.get_status(
        &format!("/cog/tiles/WebMercatorQuad/10/162/395.png?url={nodata_url}"),
        200,
    )
    .await;
    srv.get_status(
        &format!("/mosaicjson/tiles/WebMercatorQuad/8/41/99.png?url={mj_url}"),
        204,
    )
    .await;
    srv.get_status(
        &format!("/mosaicjson/tiles/WebMercatorQuad/8/0/0.png?url={mj_url}"),
        404,
    )
    .await;
    srv.get_status(&format!("/cog/point/0,0?url={utm_url}"), 404)
        .await;
    srv.get_status(&format!("/cog/bbox/0,0,1,1/32x32.png?url={utm_url}"), 404)
        .await;
    srv.post_json_status(&format!("/cog/feature.png?url={utm_url}&max_size=32"), &json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}}), 404).await;
}

#[tokio::test]
async fn s1_cylindrical_equal_area_exact_in_worldcrs84_and_worldmercator() {
    let tmp = TempDir::new("s1");
    let (w, h) = (512u32, 256u32);
    let ramp: Vec<f32> = (0..(w * h)).map(|i| i as f32).collect();
    let g6933 = tmp.path("g6933_ramp.tif");
    write_synthetic_f32_projected_geotiff(
        &g6933,
        &ProjectedGrid {
            width: w,
            height: h,
            epsg: 6933,
            origin_x: -17_367_520.0,
            origin_y: 7_314_540.0,
            pixel_size: 34_735_040.0 / w as f64,
        },
        &ramp,
    );
    let g3410 = tmp.path("g3410_ramp.tif");
    write_synthetic_f32_projected_geotiff(
        &g3410,
        &ProjectedGrid {
            width: w,
            height: h,
            epsg: 3410,
            origin_x: -17_334_200.0,
            origin_y: 7_344_784.0,
            pixel_size: 34_668_400.0 / w as f64,
        },
        &ramp,
    );

    let srv = TestServer::with_cache(32 * 1024 * 1024).await;
    for (epsg, path, ox, oy, px_sz) in [
        (
            6933u16,
            &g6933,
            -17_367_520.0,
            7_314_540.0,
            34_735_040.0 / w as f64,
        ),
        (
            3410u16,
            &g3410,
            -17_334_200.0,
            7_344_784.0,
            34_668_400.0 / w as f64,
        ),
    ] {
        let crs = cogzilla_proj::CrsModel::from_epsg(u32::from(epsg)).unwrap();
        let u = path.to_string_lossy();
        for (tms, dst_crs, tb) in [
            (
                "WorldCRS84Quad",
                cogzilla_proj::CrsModel::WGS84,
                [-90.0, 0.0, -45.0, 45.0],
            ),
            (
                "WorldMercatorWGS84Quad",
                cogzilla_proj::CrsModel::WORLD_MERCATOR,
                [0.0, 0.0, 10_018_754.171_394_622, 10_018_754.171_394_622],
            ),
        ] {
            let vals = srv.get_npy(&format!("/cog/tiles/{tms}/2/2/1.npy?url={u}&bidx=1&resampling=nearest&reproject=nearest&return_mask=false")).await.as_f32();
            assert_eq!(vals.len(), 256 * 256);
            let (dlx, dly) = ((tb[2] - tb[0]) / 256.0, (tb[3] - tb[1]) / 256.0);
            let mut mismatches = 0usize;
            for py in 0..256usize {
                let dy = tb[3] - (py as f64 + 0.5) * dly;
                for px in 0..256usize {
                    let (lon, lat) = dst_crs.to_lonlat_deg(tb[0] + (px as f64 + 0.5) * dlx, dy);
                    let (sx, sy) = crs.from_lonlat_deg(lon, lat);
                    let (col, row) = (
                        ((sx - ox) / px_sz).floor() as i64,
                        ((oy - sy) / px_sz).floor() as i64,
                    );
                    if col >= 0
                        && col < w as i64
                        && row >= 0
                        && row < h as i64
                        && (vals[py * 256 + px] - (row as u32 * w + col as u32) as f32).abs() > 0.5
                    {
                        mismatches += 1;
                    }
                }
            }
            assert_eq!(
                mismatches, 0,
                "S1 EPSG:{epsg} in {tms} had {mismatches} mismatches"
            );
        }
    }
}

#[tokio::test]
async fn sweep15_t1_t2_t3_t4_self_contained() {
    let tmp = TempDir::new("sweep15");
    let (w, h, ox, oy, px) = (64u32, 64u32, 500_000.0_f64, 4_200_000.0_f64, 30.0_f64);
    let mut data = vec![999.0f32; (w * h) as usize];
    for r in 0..h {
        for c in 0..w {
            if r == 9 || r == 13 || c == 9 || c == 13 {
                data[(r * w + c) as usize] = -999.0;
            }
        }
    }
    for r in 10..13u32 {
        for c in 10..13u32 {
            data[(r * w + c) as usize] = 0.17 + ((r - 10) * 3 + (c - 10)) as f32 * 0.01;
        }
    }
    let utm_path = tmp.path("t1_t2_t3_utm.tif");
    write_synthetic_f32_projected_geotiff(
        &utm_path,
        &ProjectedGrid {
            width: w,
            height: h,
            epsg: 32610,
            origin_x: ox,
            origin_y: oy,
            pixel_size: px,
        },
        &data,
    );

    let mut merc_cat = vec![1.0f32; 256];
    merc_cat[128..].fill(2.0);
    let merc_path = tmp.path("t4_merc_cat.tif");
    write_synthetic_f32_projected_geotiff(
        &merc_path,
        &ProjectedGrid {
            width: 16,
            height: 16,
            epsg: 3857,
            origin_x: 0.0,
            origin_y: 6_446_275.841_017_158,
            pixel_size: 180_000.0,
        },
        &merc_cat,
    );

    let srv = TestServer::with_cache(32 * 1024 * 1024).await;
    let (utm_url, merc_url) = (utm_path.to_string_lossy(), merc_path.to_string_lossy());

    // T1 & T2: aligned 3x3 UTM polygon through coord_crs=EPSG:32610 + float categorical
    let rect_feat = |x0: f64, y0: f64, x1: f64, y1: f64| json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[x0,y1],[x1,y1],[x1,y0],[x0,y0],[x0,y1]]]}});
    let sq_3x3 = rect_feat(
        ox + 10.0 * px,
        oy - 13.0 * px,
        ox + 13.0 * px,
        oy - 10.0 * px,
    );
    let j_t12 = srv.post_json_ok(&format!("/cog/statistics?url={utm_url}&bidx=1&max_size=0&coord_crs=EPSG:32610&categorical=true"), &sq_3x3).await;
    let b1 = &j_t12["properties"]["statistics"]["b1"];
    assert_eq!(
        (
            b1["valid_pixels"].as_f64().unwrap(),
            b1["count"].as_f64().unwrap()
        ),
        (9.0, 9.0)
    );
    assert!(
        (b1["min"].as_f64().unwrap() - 0.17).abs() < 1e-5
            && (b1["max"].as_f64().unwrap() - 0.25).abs() < 1e-5
    );
    assert_eq!(
        (
            b1["histogram"][0].as_array().unwrap().len(),
            b1["histogram"][1].as_array().unwrap().len()
        ),
        (9, 9)
    );
    assert!((b1["histogram"][1][0].as_f64().unwrap() - 0.17).abs() < 1e-5);

    // T3: POST /cog/feature/32x32.npy matches GET /cog/bbox/.../32x32.npy
    let full_rect = rect_feat(ox, oy - 64.0 * px, ox + 64.0 * px, oy);
    let bbox_str = format!("{},{},{},{}", ox, oy - 64.0 * px, ox + 64.0 * px, oy);
    let v_feat = srv.post_json_npy(&format!("/cog/feature/32x32.npy?url={utm_url}&bidx=1&coord_crs=EPSG:32610&dst_crs=EPSG:32610&resampling=average&return_mask=false"), &full_rect).await.as_f32();
    let v_bbox = srv.get_npy(&format!("/cog/bbox/{bbox_str}/32x32.npy?url={utm_url}&bidx=1&coord_crs=EPSG:32610&dst_crs=EPSG:32610&resampling=average&return_mask=false")).await.as_f32();
    assert_eq!(v_feat.len(), v_bbox.len());
    assert!(
        v_feat
            .iter()
            .zip(&v_bbox)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
            < 1e-6
    );

    // T4: histogram & categories in coverage units even with area_weighted=true + category_areas
    let merc_poly = rect_feat(
        0.0,
        6_446_275.841_017_158 - 16.0 * 180_000.0,
        16.0 * 180_000.0,
        6_446_275.841_017_158,
    );
    let j_t4 = srv.post_json_ok(&format!("/cog/statistics?url={merc_url}&bidx=1&max_size=0&coord_crs=EPSG:3857&categorical=true&area_weighted=true"), &merc_poly).await;
    let b1_t4 = &j_t4["properties"]["statistics"]["b1"];
    assert_eq!(
        (
            b1_t4["categories"]["1"].as_f64().unwrap(),
            b1_t4["categories"]["2"].as_f64().unwrap()
        ),
        (128.0, 128.0)
    );
    assert_eq!(b1_t4["histogram"], json!([[128.0, 128.0], [1.0, 2.0]]));
    let (a1, a2, total_area) = (
        b1_t4["category_areas"]["1"].as_f64().unwrap(),
        b1_t4["category_areas"]["2"].as_f64().unwrap(),
        b1_t4["area"].as_f64().unwrap(),
    );
    assert!(
        a2 > a1
            && ((a1 + a2) - total_area).abs() / total_area < 1e-9
            && b1_t4["mean"].as_f64().unwrap() > 1.55
    );
}

#[tokio::test]
async fn sweep16_u1_stac_post_expr_and_u2a_gcp_message() {
    let tmp = TempDir::new("sweep16");
    let (w, h, ox, oy, px) = (64u32, 64u32, 500_000.0_f64, 4_200_000.0_f64, 30.0_f64);
    let (red_path, green_path) = (tmp.path("red.tif"), tmp.path("green.tif"));
    let rg_grid = ProjectedGrid {
        width: w,
        height: h,
        epsg: 32610,
        origin_x: ox,
        origin_y: oy,
        pixel_size: px,
    };
    write_synthetic_f32_projected_geotiff(&red_path, &rg_grid, &vec![30.0; 4096]);
    write_synthetic_f32_projected_geotiff(&green_path, &rg_grid, &vec![10.0; 4096]);

    let stac_path = tmp.write_json("item.json", &json!({"type":"Feature","stac_version":"1.0.0","id":"u1-test","bbox":[-123.0,37.9,-122.9,38.0],"geometry":null,"properties":{},"assets":{"red":stac_asset(&red_path),"green":stac_asset(&green_path)}}));
    let gcp_path = tmp.path("gcp_only.tif");
    GeoTiffBuilder::new(8, 8)
        .gcps_4326(&[
            [0.0, 0.0, 0.0, -122.5, 37.9, 0.0],
            [8.0, 0.0, 0.0, -122.4, 37.9, 0.0],
            [0.0, 8.0, 0.0, -122.5, 37.8, 0.0],
            [8.0, 8.0, 0.0, -122.4, 37.8, 0.0],
        ])
        .pixels_f32(&vec![1.0; 64])
        .write(&gcp_path);

    let srv = TestServer::with_cache(32 * 1024 * 1024).await;
    let (stac_url, gcp_url) = (stac_path.to_string_lossy(), gcp_path.to_string_lossy());

    // U1: Tilted quad in pixel space -> exact shoelace area = 305.5 px
    let pts = [(10.0, 10.0), (30.0, 12.0), (28.0, 27.0), (9.0, 25.0)];
    let mut ring: Vec<[f64; 2]> = pts
        .iter()
        .map(|&(c, r)| [ox + c * px, oy - r * px])
        .collect();
    ring.push(ring[0]);
    let poly = json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[ring]}});
    let true_px = 0.5
        * (0..pts.len())
            .map(|i| {
                let (x0, y0) = pts[i];
                let (x1, y1) = pts[(i + 1) % pts.len()];
                x0 * y1 - x1 * y0
            })
            .sum::<f64>()
            .abs();

    for (label, query, expected_mean) in [
        (
            "single-asset red/2",
            "assets=red&asset_as_band=true&expression=red/2",
            15.0,
        ),
        (
            "two-asset red_b1-green_b1",
            "expression=(red_b1-green_b1)/(red_b1%2Bgreen_b1)",
            0.5,
        ),
        (
            "two-asset asset_as_band",
            "assets=red&assets=green&asset_as_band=true&expression=(red-green)/(red%2Bgreen)",
            0.5,
        ),
    ] {
        let j = srv
            .post_json_ok(
                &format!("/stac/statistics?url={stac_url}&{query}&max_size=0&coord_crs=EPSG:32610"),
                &poly,
            )
            .await;
        let b1 = &j["properties"]["statistics"]["b1"];
        assert!(
            (b1["count"].as_f64().unwrap() - true_px).abs() < 1e-4,
            "U1 {label}"
        );
        assert!(
            (b1["mean"].as_f64().unwrap() - expected_mean).abs() < 1e-5,
            "U1 {label}"
        );
    }

    // U2(b): 4-GCP affine TIFF succeeds with 200, gcp_residual_px ~ 0, and exact /cog/point
    let gcp_info = srv.get_json(&format!("/cog/info?url={gcp_url}")).await;
    assert!(
        gcp_info["gcp_residual_px"]
            .as_f64()
            .expect("gcp_residual_px")
            < 1e-9
    );
    assert_eq!(
        srv.get_json(&format!("/cog/point/-122.45,37.85?url={gcp_url}"))
            .await["values"][0]
            .as_f64()
            .unwrap(),
        1.0
    );
}

#[tokio::test]
async fn upstream_http_faults_and_uri_schemes_return_semantic_statuses() {
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};

    let mock_srv = MockHttpServer::spawn_with_addr(|addr| {
        move |req| match req.path.split('/').nth(1).unwrap_or("") {
            "e401" => MockResponse::status(401, []),
            "e403" => MockResponse::status(403, []),
            "e500" => MockResponse::status(500, []),
            "e503" => MockResponse::status(503, []),
            "norange" => MockResponse::ok([]).header("Content-Length", "512000"),
            "trunc" => {
                MockResponse::status(206, b"0123456789abcdef").header("Content-Length", "4096")
            }
            "redirloop" => {
                MockResponse::status(302, []).header("Location", format!("http://{addr}/redirloop"))
            }
            _ => MockResponse::status(404, []),
        }
    })
    .await;
    let mock_addr = mock_srv.addr();

    let closed_port = TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let srv = TestServer::with_cache(16 * 1024 * 1024).await;

    // V1 & V2: COG upstream statuses
    for (target, expected, needles) in [
        (
            format!("http://{mock_addr}/e401/a.tif"),
            403,
            vec!["origin refused access", "401"],
        ),
        (
            format!("http://{mock_addr}/e403/a.tif"),
            403,
            vec!["origin refused access", "403"],
        ),
        (format!("http://{mock_addr}/e404/a.tif"), 404, vec![]),
        (
            format!("http://{mock_addr}/e500/a.tif"),
            502,
            vec!["500", "/e500/a.tif"],
        ),
        (
            format!("http://{mock_addr}/e503/a.tif"),
            502,
            vec!["503", "/e503/a.tif"],
        ),
        (format!("http://{mock_addr}/trunc/a.tif"), 502, vec![]),
        (format!("http://{mock_addr}/redirloop/a.tif"), 502, vec![]),
        (format!("http://127.0.0.1:{closed_port}/a.tif"), 502, vec![]),
        (
            format!("http://{mock_addr}/norange/a.tif"),
            502,
            vec!["origin does not support HTTP range requests"],
        ),
    ] {
        let body = srv
            .get_status(&format!("/cog/info?url={target}"), expected)
            .await
            .text()
            .await
            .unwrap();
        for needle in needles {
            assert!(
                body.contains(needle),
                "{target}: expected {needle:?} in {body}"
            );
        }
    }

    // V3: Unsupported URI schemes -> 400 naming the scheme and supported ones
    for route in ["/cog/info", "/stac/info", "/mosaicjson/info"] {
        let body = srv
            .get_status(&format!("{route}?url=ftp://127.0.0.1/x.tif"), 400)
            .await
            .text()
            .await
            .unwrap();
        assert!(
            body.contains("ftp://") && body.contains("supported"),
            "route={route} body={body}"
        );
    }
    // V1 on STAC & MosaicJSON routes too
    for route in ["/stac/info", "/mosaicjson/info"] {
        for (ep, code) in [("e403", 403), ("e500", 502), ("e404", 404)] {
            srv.get_status(
                &format!("{route}?url=http://{mock_addr}/{ep}/item.json"),
                code,
            )
            .await;
        }
    }
    mock_srv.abort();
}

#[tokio::test]
async fn sweep17_v4_non_cog_ifd_seeking_and_v5_tight_block_fetch() {
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};
    use std::sync::atomic::AtomicUsize;

    let block_bytes = 256usize * 256 * 4;
    let tiles: Vec<Vec<u8>> = (0..4)
        .map(|b| {
            let vb = ((b as f32 + 1.0) * 10.0).to_le_bytes();
            vb.repeat(256 * 256)
        })
        .collect();
    let tif_arc = Arc::new(
        GeoTiffBuilder::new(512, 512)
            .bps(32)
            .sample_format(3)
            .tiled(256, 256)
            .geo_4326(10.0, 45.0, 0.001)
            .ifd_at_tail(2 * 1024 * 1024 + 4096)
            .tiles_bytes(tiles)
            .build(),
    );

    let (req_count, bytes_sent) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let (tif_srv, rc_srv, bs_srv) = (tif_arc.clone(), req_count.clone(), bytes_sent.clone());
    let mock_srv = MockHttpServer::spawn(move |req| {
        let total = tif_srv.len();
        let (s, e) = req.range_span(total).unwrap_or((0, total - 1));
        let slice = &tif_srv[s..=e];
        rc_srv.fetch_add(1, Ordering::Relaxed);
        bs_srv.fetch_add(slice.len(), Ordering::Relaxed);
        MockResponse::partial(slice, s, e, total)
    })
    .await;
    let mock_addr = mock_srv.addr();

    let srv = TestServer::with_cache(16 * 1024 * 1024).await;
    let url = format!("http://{mock_addr}/noncog.tif");

    // V4: Opening non-COG with IFD > 2 MiB should jump directly to IFD (< 256 KiB total)
    srv.get_status(&format!("/cog/info?url={url}"), 200).await;
    assert!(
        bytes_sent.load(Ordering::Relaxed) < 256 * 1024,
        "V4 fetched {} bytes",
        bytes_sent.load(Ordering::Relaxed)
    );

    // V5: 1-block 256x256 native window fetches ONLY 1 block in 1 range request
    req_count.store(0, Ordering::Relaxed);
    bytes_sent.store(0, Ordering::Relaxed);
    srv.get_status(&format!("/cog/bbox/10.0,44.744,10.256,45.0/256x256.npy?url={url}&coord_crs=EPSG:4326&dst_crs=EPSG:4326"), 200).await;
    assert_eq!(
        req_count.load(Ordering::Relaxed),
        1,
        "V5 expected 1 range request"
    );
    assert_eq!(
        bytes_sent.load(Ordering::Relaxed),
        block_bytes,
        "V5 expected 1 block"
    );
    mock_srv.abort();
}

#[tokio::test]
async fn sweep16_u3_ungeoreferenced_and_u2b_nonlinear_gcp_self_contained() {
    let tmp = TempDir::new("u3_u2b");
    let nogeo_path = tmp.path("nogeo.tif");
    let nogeo_px: Vec<f32> = (0..(32 * 32)).map(|i| (i % 32) as f32 * 10.0).collect();
    GeoTiffBuilder::new(32, 32)
        .pixels_f32(&nogeo_px)
        .write(&nogeo_path);

    let gcp_nl_path = tmp.path("gcp_nonlinear.tif");
    let mut nl_gcps = Vec::new();
    for &row in &[0.0f64, 32.0, 64.0] {
        for &col in &[0.0f64, 32.0, 64.0] {
            let (u, v) = (col / 64.0, row / 64.0);
            nl_gcps.push([
                col,
                row,
                0.0,
                -122.5 + 0.25 * u + 0.01 * u * v,
                37.9 - 0.25 * v - 0.01 * u * u,
                0.0,
            ]);
        }
    }
    let nl_px: Vec<f32> = (0..64)
        .flat_map(|r| (0..64).map(move |c| (r * 100 + c) as f32))
        .collect();
    GeoTiffBuilder::new(64, 64)
        .gcps_4326(&nl_gcps)
        .pixels_f32(&nl_px)
        .write(&gcp_nl_path);

    let srv = TestServer::with_cache(16 * 1024 * 1024).await;
    let (nogeo_url, nl_url) = (nogeo_path.to_string_lossy(), gcp_nl_path.to_string_lossy());

    // U3: /cog/info returns crs=null, bounds=null; preview & stats succeed; geo routes return 400
    let info = srv.get_json(&format!("/cog/info?url={nogeo_url}")).await;
    assert!(
        info["crs"].is_null()
            && info["bounds"].is_null()
            && info["width"] == 32
            && info["height"] == 32
    );
    srv.get_status(
        &format!("/cog/preview.png?url={nogeo_url}&rescale=0,310"),
        200,
    )
    .await;
    srv.get_status(
        &format!("/cog/preview/16x16.png?url={nogeo_url}&rescale=0,310"),
        200,
    )
    .await;
    assert!(
        (srv.get_json(&format!("/cog/statistics?url={nogeo_url}"))
            .await["b1"]["mean"]
            .as_f64()
            .unwrap()
            - 155.0)
            .abs()
            < 1e-4
    );
    for path in [
        format!("/cog/bounds?url={nogeo_url}"),
        format!("/cog/point/0,0?url={nogeo_url}"),
        format!("/cog/tiles/WebMercatorQuad/0/0/0.png?url={nogeo_url}"),
        format!("/cog/bbox/0,0,1,1/16x16.png?url={nogeo_url}"),
        format!("/cog/WebMercatorQuad/tilejson.json?url={nogeo_url}"),
    ] {
        srv.get_status(&path, 400).await;
    }

    // U2(b) & #550: Nonlinear 9-GCP TIFF succeeds on /cog/info, /cog/point, and TileJSON bounds match
    let nl_info = srv.get_json(&format!("/cog/info?url={nl_url}")).await;
    assert!(
        nl_info["gcp_residual_px"]
            .as_f64()
            .expect("gcp_residual_px")
            < 0.05
    );
    let (u, v) = (32.5 / 64.0, 32.5 / 64.0);
    let (qx, qy) = (
        -122.5 + 0.25 * u + 0.01 * u * v,
        37.9 - 0.25 * v - 0.01 * u * u,
    );
    assert_eq!(
        srv.get_json(&format!("/cog/point/{qx},{qy}?url={nl_url}"))
            .await["values"][0]
            .as_f64()
            .unwrap(),
        (32 * 100 + 32) as f64
    );
    assert_eq!(
        srv.get_json(&format!("/cog/WebMercatorQuad/tilejson.json?url={nl_url}"))
            .await["bounds"],
        nl_info["wgs84_bounds"]
    );
}

#[tokio::test]
async fn sweep18_w1_source_freshness_and_w2_referenced_asset_errors() {
    use cogzilla_io::test_http::{MockHttpServer, MockResponse};

    let tmp = TempDir::new("w1_w2");
    let build_geo_tiff = |w: u32, h: u32, fill_val: f32| -> Vec<u8> {
        GeoTiffBuilder::new(w, h)
            .geo_4326(-122.5, 37.9, 0.256 / w as f64)
            .pixels_f32(&vec![fill_val; (w * h) as usize])
            .build()
    };

    // Mutable remote HTTP origin supporting Range, ETag, If-Match (412), and If-None-Match (304)
    let remote_state = Arc::new(std::sync::Mutex::new((
        "\"v1\"".to_string(),
        build_geo_tiff(64, 64, 111.0),
    )));
    let rs_srv = remote_state.clone();
    let mock_srv = MockHttpServer::spawn(move |req| {
        let (etag, data) = rs_srv.lock().unwrap().clone();
        if req.header("if-match").is_some_and(|im| im != etag) {
            return MockResponse::status(412, []).header("ETag", etag);
        }
        if req.header("if-none-match") == Some(etag.as_str()) {
            return MockResponse::status(304, []).header("ETag", etag);
        }
        let total = data.len();
        let (s, e) = req.range_span(total).unwrap_or((0, total - 1));
        MockResponse::partial(&data[s..=e], s, e, total).header("ETag", etag)
    })
    .await;
    let mock_addr = mock_srv.addr();

    let mut store = cogzilla_io::CogStore::new(16 * 1024 * 1024);
    store.remote_cache_ttl = std::time::Duration::ZERO;
    let srv = TestServer::with_engine(Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(store),
        4 * 1024 * 1024,
    )))
    .await;

    // W1 Local: overwrite (same size + TileCache invalidation), overwrite (larger size), delete
    let local_path = tmp.write("mutable.tif", build_geo_tiff(64, 64, 111.0));
    let local_url = local_path.to_string_lossy().to_string();
    assert_eq!(
        srv.get_json(&format!("/cog/point/-122.4,37.8?url={local_url}"))
            .await["values"][0]
            .as_f64()
            .unwrap(),
        111.0
    );

    let tile_path = format!("/cog/tiles/WebMercatorQuad/12/655/1583.npy?url={local_url}");
    let t1_bytes = srv.get_bytes(&tile_path).await;
    let tmp_swap = tmp.write("mutable_v2.tif", build_geo_tiff(64, 64, 222.0));
    std::fs::rename(&tmp_swap, &local_path).unwrap();
    assert_ne!(
        srv.get_bytes(&tile_path).await,
        t1_bytes,
        "W1 TileCache must invalidate after overwrite"
    );
    assert_eq!(
        srv.get_json(&format!("/cog/point/-122.4,37.8?url={local_url}"))
            .await["values"][0]
            .as_f64()
            .unwrap(),
        222.0
    );

    std::fs::write(&local_path, build_geo_tiff(128, 128, 333.0)).unwrap();
    assert_eq!(
        srv.get_json(&format!("/cog/point/-122.4,37.8?url={local_url}"))
            .await["values"][0]
            .as_f64()
            .unwrap(),
        333.0
    );

    std::fs::remove_file(&local_path).unwrap();
    srv.get_status(&format!("/cog/point/-122.4,37.8?url={local_url}"), 404)
        .await;

    // W1 Remote: ETag replacement detected and re-read
    let remote_url = format!("http://{mock_addr}/live.tif");
    assert_eq!(
        srv.get_json(&format!("/cog/point/-122.4,37.8?url={remote_url}"))
            .await["values"][0]
            .as_f64()
            .unwrap(),
        111.0
    );
    *remote_state.lock().unwrap() = ("\"v2\"".to_string(), build_geo_tiff(64, 64, 222.0));
    assert_eq!(
        srv.get_json(&format!("/cog/point/-122.4,37.8?url={remote_url}"))
            .await["values"][0]
            .as_f64()
            .unwrap(),
        222.0
    );

    // W2: Referenced STAC & MosaicJSON asset failures -> 502; partial mosaic -> X-Failed-Assets
    let gone_path = tmp.path("gone_asset.tif");
    let valid_path = tmp.write("valid_asset.tif", build_geo_tiff(64, 64, 42.0));
    let stac_path = tmp.write_json("w2_item.json", &json!({"type":"Feature","stac_version":"1.0.0","id":"w2-stac","bbox":[-122.5,37.644,-122.244,37.9],"geometry":null,"properties":{},"assets":{"red":stac_asset(&gone_path)}}));
    assert!(
        srv.get_status(
            &format!("/stac/info?url={}&assets=red", stac_path.display()),
            502
        )
        .await
        .text()
        .await
        .unwrap()
        .contains("gone_asset.tif")
    );

    let qk = "023010203333";
    let mj_all_gone = tmp.write_json("mj_all_gone.json", &json!({"mosaicjson":"0.0.2","minzoom":10,"maxzoom":14,"quadkey_zoom":12,"bounds":[-122.5,37.644,-122.244,37.9],"tiles":{qk:[gone_path.to_string_lossy()]}}));
    assert!(
        srv.get_status(
            &format!(
                "/mosaicjson/tiles/WebMercatorQuad/12/655/1583.png?url={}",
                mj_all_gone.display()
            ),
            502
        )
        .await
        .text()
        .await
        .unwrap()
        .contains("gone_asset.tif")
    );
    srv.get_status(
        &format!(
            "/mosaicjson/point/-122.4,37.75?url={}",
            mj_all_gone.display()
        ),
        502,
    )
    .await;

    let mj_partial = tmp.write_json("mj_partial.json", &json!({"mosaicjson":"0.0.2","minzoom":10,"maxzoom":14,"quadkey_zoom":12,"bounds":[-122.5,37.644,-122.244,37.9],"tiles":{qk:[gone_path.to_string_lossy(),valid_path.to_string_lossy()]}}));
    let r = srv
        .get_status(
            &format!(
                "/mosaicjson/tiles/WebMercatorQuad/12/655/1583.png?url={}",
                mj_partial.display()
            ),
            200,
        )
        .await;
    assert!(
        r.headers()
            .get("x-failed-assets")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .contains("gone_asset.tif")
    );
    mock_srv.abort();
}

#[tokio::test]
async fn sweep23_cc1_null_geometry_and_indexed_fc_errors() {
    let tmp = TempDir::new("sweep23_cc1");
    let cog_path = tmp.path("scene.tif");
    write_synthetic_f32_projected_geotiff(
        &cog_path,
        &ProjectedGrid {
            width: 64,
            height: 64,
            epsg: 32610,
            origin_x: 500_000.0,
            origin_y: 4_200_000.0,
            pixel_size: 30.0,
        },
        &vec![42.0; 64 * 64],
    );
    let cog_url = cog_path.to_string_lossy().to_string();
    let stac_url = tmp
        .write_json(
            "item.json",
            &stac_item(
                "cc1-item",
                [-123.5, 37.5, -122.5, 38.5],
                json!({"data": stac_asset(&cog_path)}),
            ),
        )
        .to_string_lossy()
        .to_string();
    let mj_url = tmp.write_json("mosaic.json", &json!({"mosaicjson":"0.0.3","minzoom":8,"maxzoom":12,"quadkey_zoom":8,"bounds":[-124.0,37.0,-122.0,39.0],"tiles":{"02301020":[cog_url]}})).to_string_lossy().to_string();

    let srv = TestServer::with_cache(32 * 1024 * 1024).await;
    let poly_a = json!({"type":"Polygon","coordinates":[[[500_300.0,4_199_100.0],[500_900.0,4_199_100.0],[500_900.0,4_199_700.0],[500_300.0,4_199_700.0],[500_300.0,4_199_100.0]]]});
    let poly_c = json!({"type":"Polygon","coordinates":[[[501_000.0,4_198_500.0],[501_600.0,4_198_500.0],[501_600.0,4_199_000.0],[501_000.0,4_199_000.0],[501_000.0,4_198_500.0]]]});
    let fc_with_null = json!({"type":"FeatureCollection","features":[
        {"type":"Feature","id":"f0","properties":{"name":"first"},"geometry":poly_a},
        {"type":"Feature","id":"f1-null","properties":{"name":"middle"},"geometry":null},
        {"type":"Feature","id":"f2","properties":{"name":"last"},"geometry":poly_c}
    ]});
    let fc_malformed = json!({"type":"FeatureCollection","features":[
        {"type":"Feature","id":"ok-0","properties":{},"geometry":poly_a},
        {"type":"Feature","id":"bad-parcel-42","properties":{},"geometry":{"type":"Polygon","coordinates":[[[500_300.0,4_199_100.0],[500_900.0,4_199_100.0]]]}},
        {"type":"Feature","id":"ok-2","properties":{},"geometry":poly_c}
    ]});

    for (label, path) in [
        (
            "cog",
            format!("/cog/statistics?url={cog_url}&coord_crs=EPSG:32610"),
        ),
        (
            "stac",
            format!("/stac/statistics?url={stac_url}&assets=data&coord_crs=EPSG:32610"),
        ),
        (
            "mosaicjson",
            format!("/mosaicjson/statistics?url={mj_url}&coord_crs=EPSG:32610"),
        ),
    ] {
        let body = srv.post_json_ok(&path, &fc_with_null).await;
        let feats = body["features"].as_array().unwrap();
        assert_eq!(
            (
                feats.len(),
                &feats[0]["id"],
                &feats[1]["id"],
                &feats[2]["id"]
            ),
            (3, &json!("f0"), &json!("f1-null"), &json!("f2"))
        );
        assert!(
            feats[0]["properties"]["statistics"]["b1"]["count"]
                .as_f64()
                .unwrap()
                > 0.0
        );
        let mid = &feats[1]["properties"]["statistics"]["b1"];
        assert!(
            mid["count"].as_f64().unwrap() == 0.0 && mid["mean"].is_null(),
            "{label}: {mid}"
        );
        assert!(
            feats[2]["properties"]["statistics"]["b1"]["count"]
                .as_f64()
                .unwrap()
                > 0.0
        );

        let bad_text = srv
            .post_json_status(&path, &fc_malformed, 400)
            .await
            .text()
            .await
            .unwrap();
        assert!(
            bad_text.contains("features[1]") && bad_text.contains("bad-parcel-42"),
            "{label}: {bad_text}"
        );
    }

    for extra in ["&algorithm=hillshade", "&expression=data*2&width=32"] {
        let b = srv
            .post_json_ok(
                &format!("/stac/statistics?url={stac_url}&assets=data&coord_crs=EPSG:32610{extra}"),
                &fc_with_null,
            )
            .await;
        assert_eq!(
            b["features"][1]["properties"]["statistics"]["b1"]["count"]
                .as_f64()
                .unwrap(),
            0.0
        );
    }
    srv.post_json_status(
        &format!("/mosaicjson/statistics?url={mj_url}&bidx=99"),
        &json!({"type":"Feature","properties":{},"geometry":null}),
        400,
    )
    .await;
}

#[tokio::test]
async fn audit53_color_formula_with_custom_colormap_and_where_nan_zonal() {
    let tmp = TempDir::new("audit53");
    let b1: Vec<f32> = (0..64 * 64).map(|i| 10.0 + (i % 64) as f32).collect();
    let (a_path, b_path) = (tmp.path("a.tif"), tmp.path("b.tif"));
    let ab_grid = ProjectedGrid {
        width: 64,
        height: 64,
        epsg: 32610,
        origin_x: 500_000.0,
        origin_y: 4_200_640.0,
        pixel_size: 10.0,
    };
    write_synthetic_f32_projected_geotiff(&a_path, &ab_grid, &b1);
    write_synthetic_f32_projected_geotiff(&b_path, &ab_grid, &vec![f32::NAN; 64 * 64]);
    let stac_path = tmp.write_json("item.json", &json!({"type":"Feature","stac_version":"1.0.0","id":"audit53","geometry":null,"bbox":[-123.0,37.9,-122.9,38.0],"properties":{},"assets":{"a":{"href":a_path.to_string_lossy()},"b":{"href":b_path.to_string_lossy()}}}));

    let srv = TestServer::with_cache(16 * 1024 * 1024).await;
    let (a_url, b_url, stac_url) = (
        a_path.to_string_lossy(),
        b_path.to_string_lossy(),
        stac_path.to_string_lossy(),
    );
    let poly = json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[500_100.0,4_200_100.0],[500_200.0,4_200_100.0],[500_200.0,4_200_200.0],[500_100.0,4_200_200.0],[500_100.0,4_200_100.0]]]}});

    let cog_b1 = &srv.post_json_ok(&format!("/cog/statistics?url={b_url}&coord_crs=EPSG:32610&max_size=0&expression=where(1,42,b1)"), &poly).await["properties"]["statistics"]["b1"];
    assert!(
        cog_b1["valid_pixels"].as_f64().unwrap() == 100.0
            && (cog_b1["mean"].as_f64().unwrap() - 42.0).abs() < 1e-4
    );

    let stac_b1 = &srv.post_json_ok(&format!("/stac/statistics?url={stac_url}&assets=a&assets=b&coord_crs=EPSG:32610&max_size=0&expression=where(a%3E0,a,b)"), &poly).await["properties"]["statistics"]["b1"];
    assert!(
        stac_b1["valid_pixels"].as_f64().unwrap() == 100.0
            && (stac_b1["mean"].as_f64().unwrap() - 24.5).abs() < 1e-4
    );

    let cmap = "%5B%5B%5B0%2C100%5D%2C%5B120%2C120%2C120%2C255%5D%5D%5D";
    let png_plain = srv.get_bytes(&format!("/cog/bbox/500000,4200000,500640,4200640/32x32.png?url={a_url}&bidx=1&coord_crs=EPSG:32610&dst_crs=EPSG:32610&colormap={cmap}")).await;
    let png_cf = srv.get_bytes(&format!("/cog/bbox/500000,4200000,500640,4200640/32x32.png?url={a_url}&bidx=1&coord_crs=EPSG:32610&dst_crs=EPSG:32610&colormap={cmap}&color_formula=Gamma+RGB+2.0")).await;
    assert_ne!(
        png_plain, png_cf,
        "color_formula must not be dropped when custom JSON colormap is active"
    );
}

#[tokio::test]
async fn audit55_admin_clear_cache_and_mosaic_tile_cache_freshness() {
    let tmp = TempDir::new("audit55");
    let (w, h, tile_span) = (64u32, 64u32, 20_037_508.342789244 / 2.0);
    let px = tile_span / w as f64;
    let tif_path = tmp.path("fresh_mosaic.tif");
    write_synthetic_f32_projected_geotiff(
        &tif_path,
        &ProjectedGrid {
            width: w,
            height: h,
            epsg: 3857,
            origin_x: -tile_span,
            origin_y: tile_span,
            pixel_size: px,
        },
        &vec![10.0; (w * h) as usize],
    );

    let engine = Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_io::CogStore::new(16 * 1024 * 1024)),
        16 * 1024 * 1024,
    ));
    let srv = TestServer::with_engine(engine.clone()).await;
    let tif_url = tif_path.to_string_lossy();

    let b1 = srv
        .get_bytes(&format!(
            "/mosaic/tiles/2/1/1.png?url={tif_url}&rescale=0,100"
        ))
        .await;
    let tmp_swap = tmp.path("fresh_mosaic_v2.tif");
    write_synthetic_f32_projected_geotiff(
        &tmp_swap,
        &ProjectedGrid {
            width: w,
            height: h,
            epsg: 3857,
            origin_x: -tile_span,
            origin_y: tile_span,
            pixel_size: px,
        },
        &vec![90.0; (w * h) as usize],
    );
    std::fs::rename(&tmp_swap, &tif_path).unwrap();
    let b2 = srv
        .get_bytes(&format!(
            "/mosaic/tiles/2/1/1.png?url={tif_url}&rescale=0,100"
        ))
        .await;
    assert_ne!(
        b1, b2,
        "warm tile_cache on /mosaic/tiles must invalidate when backing file is replaced"
    );

    let ep_before = engine.store.invalidation_epoch.load(Ordering::Acquire);
    assert_eq!(
        srv.client
            .post(srv.url("/admin/clear-cache"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert!(engine.store.invalidation_epoch.load(Ordering::Acquire) > ep_before);
}

#[tokio::test]
async fn sweep26_dd1_antimeridian_bbox_and_dd2_partial_polygon_valid_percent() {
    let tmp = TempDir::new("sweep26");
    let am_px: Vec<f32> = (0..512u32)
        .flat_map(|_| (1..=1024u32).map(|c| c as f32))
        .collect();
    let am_path = tmp.path("am32701.tif");
    write_synthetic_f32_projected_geotiff(
        &am_path,
        &ProjectedGrid {
            width: 1024,
            height: 512,
            epsg: 32701,
            origin_x: 70_000.0,
            origin_y: 8_230_000.0,
            pixel_size: 500.0,
        },
        &am_px,
    );
    let z_path = tmp.path("dd2_utm10n.tif");
    write_synthetic_f32_projected_geotiff(
        &z_path,
        &ProjectedGrid {
            width: 64,
            height: 64,
            epsg: 32610,
            origin_x: 500_000.0,
            origin_y: 4_200_640.0,
            pixel_size: 10.0,
        },
        &vec![42.0; 64 * 64],
    );

    let srv = TestServer::with_cache(16 * 1024 * 1024).await;
    let (am_url, z_url) = (am_path.to_string_lossy(), z_path.to_string_lossy());

    // DD1a-c: wrapped west>east matches +360 unwrapped form identically
    for (wrapped, unwrapped) in [
        (
            format!("/cog/bbox/179.5,-17.5,-178.5,-16.5.npy?url={am_url}"),
            format!("/cog/bbox/179.5,-17.5,181.5,-16.5.npy?url={am_url}"),
        ),
        (
            format!("/cog/bbox/179.5,-17.5,-178.5,-16.5/200x100.npy?url={am_url}"),
            format!("/cog/bbox/179.5,-17.5,181.5,-16.5/200x100.npy?url={am_url}"),
        ),
        (
            format!(
                "/cog/map?url={am_url}&bbox=179.5,-17.5,-178.5,-16.5&width=64&height=32&format=npy"
            ),
            format!(
                "/cog/map?url={am_url}&bbox=179.5,-17.5,181.5,-16.5&width=64&height=32&format=npy"
            ),
        ),
    ] {
        assert_eq!(
            srv.get_bytes(&wrapped).await,
            srv.get_bytes(&unwrapped).await,
            "DD1 mismatch: {wrapped}"
        );
    }
    // DD1d: projected coord_crs with minx > maxx returns 400 naming minx and maxx
    for path in [
        format!("/cog/bbox/179.5,-17.5,-178.5,-16.5.npy?url={am_url}&coord_crs=EPSG:3857"),
        format!("/cog/bbox/179.5,-17.5,-178.5,-16.5/200x100.npy?url={am_url}&coord_crs=EPSG:3857"),
    ] {
        let msg = srv.get_status(&path, 400).await.text().await.unwrap();
        assert!(
            msg.contains("minx") && msg.contains("maxx"),
            "{path}: {msg}"
        );
    }

    // DD2a-b: fully inside vs half-inside polygon valid_percent & masked_pixels
    let rect = |x0: f64, y0: f64, x1: f64, y1: f64| json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[x0,y0],[x1,y0],[x1,y1],[x0,y1],[x0,y0]]]}});
    let b_in = &srv
        .post_json_ok(
            &format!("/cog/statistics?url={z_url}&coord_crs=EPSG:32610&max_size=0"),
            &rect(500_100.0, 4_200_100.0, 500_300.0, 4_200_300.0),
        )
        .await["properties"]["statistics"]["b1"];
    assert_eq!(
        (
            b_in["valid_percent"].as_f64().unwrap(),
            b_in["masked_pixels"].as_f64().unwrap()
        ),
        (100.0, 0.0)
    );

    let b_half = &srv
        .post_json_ok(
            &format!("/cog/statistics?url={z_url}&coord_crs=EPSG:32610&max_size=0"),
            &rect(500_440.0, 4_200_100.0, 500_840.0, 4_200_300.0),
        )
        .await["properties"]["statistics"]["b1"];
    assert!(
        (b_half["count"].as_f64().unwrap() - 400.0).abs() < 1e-4
            && (b_half["valid_percent"].as_f64().unwrap() - 50.0).abs() < 1e-4
            && (b_half["masked_pixels"].as_f64().unwrap() - 400.0).abs() < 1e-4
    );
}

fn write_synthetic_u16_2band_4326_geotiff(
    path: &Path,
    width: u32,
    height: u32,
    bounds: [f64; 4],
    band1_val: u16,
    band2_val: u16,
    hole: Option<&str>,
) {
    let mut pixels = Vec::with_capacity((width * height * 2) as usize);
    for row in 0..height {
        for col in 0..width {
            let masked = matches!(
                (hole, col < width / 2, row < height / 2),
                (Some("left"), true, _) | (Some("top"), _, true)
            );
            let px = if masked {
                [0, 0]
            } else {
                [band1_val, band2_val]
            };
            pixels.extend_from_slice(&px);
        }
    }
    GeoTiffBuilder::new(width, height)
        .bands(2)
        .geo_4326_xy(
            bounds[0],
            bounds[3],
            (bounds[2] - bounds[0]) / width as f64,
            (bounds[3] - bounds[1]) / height as f64,
        )
        .nodata("0")
        .pixels_u16(&pixels)
        .write(path);
}

/// Parity Sweep #30 FF1:
/// - /mosaicjson/bbox & GET/POST /mosaicjson/statistics honour all 9 pixel_selection methods + X-Assets
/// - Unsupported routes refuse ?pixel_selection= with 400 (while bogus values stay 422)
#[tokio::test]
async fn sweep30_ff1_mosaic_bbox_statistics_pixel_selection_and_400_refusal() {
    let tmp = TempDir::new("sweep30_ff1");
    let bounds = [
        -122.6953125,
        37.71859032558816,
        -122.34375,
        37.996162679728116,
    ];
    let (a_path, b_path, c_path) = (tmp.path("a.tif"), tmp.path("b.tif"), tmp.path("c.tif"));
    write_synthetic_u16_2band_4326_geotiff(&a_path, 64, 64, bounds, 10, 300, Some("left"));
    write_synthetic_u16_2band_4326_geotiff(&b_path, 64, 64, bounds, 20, 100, None);
    write_synthetic_u16_2band_4326_geotiff(&c_path, 64, 64, bounds, 30, 200, Some("top"));

    let mj_path = tmp.write_json("m.json", &json!({
        "mosaicjson":"0.0.3","minzoom":8,"maxzoom":12,"quadkey_zoom":10,"bounds":bounds,
        "center":[(bounds[0]+bounds[2])/2.0,(bounds[1]+bounds[3])/2.0,10],
        "tiles":{"0230102033":[a_path.to_str().unwrap(),b_path.to_str().unwrap(),c_path.to_str().unwrap()]}
    }));

    let srv = TestServer::with_cache(16 * 1024 * 1024).await;
    let (mp, ap) = (mj_path.to_string_lossy(), a_path.to_string_lossy());
    let bbox_str = format!("{},{},{},{}", bounds[0], bounds[1], bounds[2], bounds[3]);

    let cases = [
        (
            "first",
            [20.0f32, 10.0, 20.0, 10.0],
            2usize,
            10.0f64,
            20.0f64,
            15.0f64,
        ),
        ("highest", [20.0, 20.0, 30.0, 30.0], 2, 20.0, 30.0, 25.0),
        ("lowest", [20.0, 10.0, 20.0, 10.0], 2, 10.0, 20.0, 15.0),
        ("mean", [20.0, 15.0, 25.0, 20.0], 2, 15.0, 25.0, 20.0),
        ("median", [20.0, 15.0, 25.0, 20.0], 2, 15.0, 25.0, 20.0),
        (
            "stdev",
            [0.0, 5.0, 5.0, 8.164966],
            2,
            0.0,
            8.164966,
            4.541241,
        ),
        ("count", [1.0, 2.0, 2.0, 3.0], 1, 1.0, 3.0, 2.0),
        (
            "lastbandhigh",
            [20.0, 10.0, 30.0, 10.0],
            1,
            10.0,
            30.0,
            17.5,
        ),
        ("lastbandlow", [20.0, 20.0, 20.0, 20.0], 1, 20.0, 20.0, 20.0),
    ];

    let poly = json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[bounds[0],bounds[1]],[bounds[2],bounds[1]],[bounds[2],bounds[3]],[bounds[0],bounds[3]],[bounds[0],bounds[1]]]]}});

    for (ps, expected_q, expected_nb, exp_min, exp_max, exp_mean) in cases {
        // 1. FF1(a): /mosaicjson/bbox/{bbox}/64x64.npy
        let r = srv
            .get_status(
                &format!("/mosaicjson/bbox/{bbox_str}/64x64.npy?url={mp}&pixel_selection={ps}"),
                200,
            )
            .await;
        let xa = r
            .headers()
            .get("x-assets")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(
            xa.contains("a.tif") && xa.contains("b.tif"),
            "bbox {ps} X-Assets: {xa:?}"
        );
        let vals = decode_npy_f32(&r.bytes().await.unwrap());
        assert_eq!(vals.len(), (expected_nb + 1) * 64 * 64, "bbox {ps}");
        let got_q = [
            vals[16 * 64 + 16],
            vals[16 * 64 + 48],
            vals[48 * 64 + 16],
            vals[48 * 64 + 48],
        ];
        for (&g, &e) in got_q.iter().zip(&expected_q) {
            assert!(
                (g - e).abs() < 1e-3,
                "bbox {ps}: got {got_q:?}, expected {expected_q:?}"
            );
        }

        // 2-3. FF1(b): GET & POST /mosaicjson/statistics
        let rg = srv
            .get_status(
                &format!("/mosaicjson/statistics?url={mp}&pixel_selection={ps}"),
                200,
            )
            .await;
        let xa_g = rg
            .headers()
            .get("x-assets")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        assert!(
            xa_g.contains("a.tif")
                && xa_g.contains("b.tif")
                && (ps == "first" || xa_g.contains("c.tif")),
            "GET stats {ps}: {xa_g:?}"
        );
        let jg: Value = serde_json::from_slice(&rg.bytes().await.unwrap()).unwrap();

        let rp = srv
            .post_json_status(
                &format!(
                    "/mosaicjson/statistics?url={mp}&pixel_selection={ps}&area_weighted=false"
                ),
                &poly,
                200,
            )
            .await;
        let xa_p = rp
            .headers()
            .get("x-assets")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        assert!(
            xa_p.contains("a.tif") && xa_p.contains("b.tif"),
            "POST stats {ps}: {xa_p:?}"
        );
        let jp: Value = serde_json::from_slice(&rp.bytes().await.unwrap()).unwrap();

        for (tag, obj) in [
            ("GET", jg.as_object().unwrap()),
            ("POST", jp["properties"]["statistics"].as_object().unwrap()),
        ] {
            assert_eq!(obj.len(), expected_nb, "{tag} {ps}");
            let b1 = &obj["b1"];
            assert!(
                (b1["count"].as_f64().unwrap() - 4096.0).abs() < 1e-4,
                "{tag} {ps}: {b1}"
            );
            assert!(
                (b1["min"].as_f64().unwrap() - exp_min).abs() < 1e-3,
                "{tag} {ps} min"
            );
            assert!(
                (b1["max"].as_f64().unwrap() - exp_max).abs() < 1e-3,
                "{tag} {ps} max"
            );
            assert!(
                (b1["mean"].as_f64().unwrap() - exp_mean).abs() < 1e-3,
                "{tag} {ps} mean"
            );
        }
    }

    // 4. Unsupported routes refuse ?pixel_selection= with 400 (bogus stays 422)
    let (cx, cy) = (
        (bounds[0] + bounds[2]) / 2.0 + 0.01,
        (bounds[1] + bounds[3]) / 2.0 - 0.01,
    );
    for (path, code) in [
        (
            format!("/mosaicjson/point/{cx},{cy}?url={mp}&pixel_selection=highest"),
            400,
        ),
        (
            format!("/mosaicjson/info?url={mp}&pixel_selection=highest"),
            400,
        ),
        (
            format!("/cog/bbox/{bbox_str}/32x32.npy?url={ap}&pixel_selection=highest"),
            400,
        ),
        (
            format!("/cog/statistics?url={ap}&pixel_selection=highest"),
            400,
        ),
        (
            format!("/mosaicjson/bbox/{bbox_str}/32x32.npy?url={mp}&pixel_selection=bogus"),
            422,
        ),
        (
            format!("/mosaicjson/viewer?url={mp}&pixel_selection=highest"),
            200,
        ),
        (
            format!(
                "/mosaicjson/tiles/WebMercatorQuad/10/163/395/assets?url={mp}&pixel_selection=highest"
            ),
            400,
        ),
        (format!("/mosaicjson/tiles/10/163/395/assets?url={mp}"), 200),
        (
            format!("/mosaicjson/tiles/BogusTMS/10/163/395/assets?url={mp}"),
            422,
        ),
        (
            format!(
                "/mosaicjson/tiles/WebMercatorQuad/10/163/395.npy?url={mp}&resampling=Bilinear"
            ),
            200,
        ),
        (
            format!(
                "/mosaicjson/tiles/WebMercatorQuad/10/163/395.png?url={mp}&pixel_selection=lastbandhigh"
            ),
            200,
        ),
        (
            format!("/mosaicjson/assets?url={mp}&bbox={bbox_str}&coord_crs=EPSG:4326"),
            200,
        ),
        (
            format!(
                "/mosaicjson/tiles/WebMercatorQuad/10/163/395.png?url={mp}&bidx=1&bidx=2&pixel_selection=lastbandhigh&rescale=0,100"
            ),
            200,
        ),
        (
            format!(
                "/mosaicjson/bbox/{bbox_str}/32x32.png?url={mp}&bidx=1&bidx=2&pixel_selection=highest"
            ),
            400,
        ),
    ] {
        srv.get_status(&path, code).await;
    }

    // 5. Audit #64 & #73 regressions: feature count mask, Vary: Accept on /, /stats Cache-Control, Point/LineString stats
    let tri = json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[bounds[0],bounds[1]],[bounds[2],bounds[1]],[bounds[0],bounds[3]],[bounds[0],bounds[1]]]]}});
    let feat_vals = srv
        .post_json_npy(
            &format!("/mosaicjson/feature.npy?url={mp}&width=32&height=32&pixel_selection=count"),
            &tri,
        )
        .await
        .as_f32();
    assert_eq!(
        (feat_vals[32 * 32 + 31], feat_vals[32 * 32 + 31 * 32]),
        (0.0, 255.0)
    );

    let r_root = srv.get_status("/", 200).await;
    assert!(
        r_root
            .headers()
            .get("vary")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("accept")
    );
    assert!(
        srv.get_status("/stats", 200)
            .await
            .headers()
            .get("cache-control")
            .is_none()
    );

    for feat in [
        json!({"type":"Feature","properties":{},"geometry":{"type":"Point","coordinates":[cx,cy]}}),
        json!({"type":"Feature","properties":{},"geometry":{"type":"LineString","coordinates":[[bounds[0]+0.05,cy],[bounds[2]-0.05,cy]]}}),
    ] {
        let j = srv
            .post_json_ok(
                &format!("/mosaicjson/statistics?url={mp}&pixel_selection=count"),
                &feat,
            )
            .await;
        assert!(
            j["properties"]["statistics"]["b1"]["count"]
                .as_f64()
                .unwrap()
                >= 1.0
        );
    }
}

/// Parity Sweep #31 GG1: one-file & heterogeneous mosaic + STAC exact zonal statistics
#[tokio::test]
async fn sweep31_gg1_mosaic_and_stac_exact_zonal_statistics() {
    let tmp = TempDir::new("sweep31_gg1");
    let utm_path = tmp.path("utm10n.tif");
    let utm_px: Vec<f32> = (0..64)
        .flat_map(|r| (0..64).map(move |c| ((r * 3 + c * 5) % 17 + 1) as f32))
        .collect();
    write_synthetic_f32_projected_geotiff(
        &utm_path,
        &ProjectedGrid {
            width: 64,
            height: 64,
            epsg: 32610,
            origin_x: 500_000.0,
            origin_y: 4_200_640.0,
            pixel_size: 10.0,
        },
        &utm_px,
    );
    let one_mj = tmp.write_json("one.json", &json!({"mosaicjson":"0.0.3","minzoom":0,"maxzoom":14,"quadkey_zoom":0,"bounds":[-124.0,37.0,-122.0,39.0],"center":[-123.0,38.0,10],"tiles":{"":[utm_path.to_str().unwrap()]}}));

    let g_bounds = [
        -122.6953125,
        37.71859032558816,
        -122.34375,
        37.996162679728116,
    ];
    let (g64_path, g32_path) = (tmp.path("g64.tif"), tmp.path("g32.tif"));
    write_synthetic_u16_2band_4326_geotiff(&g64_path, 64, 64, g_bounds, 10, 100, None);
    write_synthetic_u16_2band_4326_geotiff(&g32_path, 32, 32, g_bounds, 20, 200, None);
    let het_mj = tmp.write_json("het.json", &json!({"mosaicjson":"0.0.3","minzoom":0,"maxzoom":14,"quadkey_zoom":0,"bounds":g_bounds,"center":[(g_bounds[0]+g_bounds[2])/2.0,(g_bounds[1]+g_bounds[3])/2.0,10],"tiles":{"":[g64_path.to_str().unwrap(),g32_path.to_str().unwrap()]}}));
    let stac_path = tmp.write_json(
        "het_stac.json",
        &stac_item(
            "het-stac",
            g_bounds,
            json!({"hi":stac_asset(&g64_path),"lo":stac_asset(&g32_path)}),
        ),
    );

    let srv = TestServer::with_cache(16 * 1024 * 1024).await;
    let utm_quad = json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[500_103.3,4_200_121.6],[500_412.7,4_200_154.2],[500_389.4,4_200_487.8],[500_124.1,4_200_441.5],[500_103.3,4_200_121.6]]]}});

    // A. One-file mosaic POST /mosaicjson/statistics == POST /cog/statistics to 1e-9
    for extra in ["", "&categorical=true"] {
        let j_cog = srv
            .post_json_ok(
                &format!(
                    "/cog/statistics?url={}&bidx=1&coord_crs=EPSG:32610{extra}",
                    utm_path.display()
                ),
                &utm_quad,
            )
            .await;
        let j_mos = srv
            .post_json_ok(
                &format!(
                    "/mosaicjson/statistics?url={}&bidx=1&coord_crs=EPSG:32610{extra}",
                    one_mj.display()
                ),
                &utm_quad,
            )
            .await;
        let (bc, bm) = (
            &j_cog["properties"]["statistics"]["b1"],
            &j_mos["properties"]["statistics"]["b1"],
        );
        for f in [
            "count",
            "mean",
            "std",
            "sum",
            "min",
            "max",
            "valid_pixels",
            "masked_pixels",
            "valid_percent",
            "area",
        ] {
            assert!(
                (bc[f].as_f64().unwrap() - bm[f].as_f64().unwrap()).abs() <= 1e-9,
                "GG1 {f} ({extra})"
            );
        }
        assert_eq!(bm["valid_percent"].as_f64().unwrap(), 100.0);
        assert!(bm["count"].as_f64().unwrap().fract().abs() > 1e-3);
        if !extra.is_empty() {
            let (cc, cm) = (
                bc["category_areas"].as_object().unwrap(),
                bm["category_areas"].as_object().unwrap(),
            );
            assert_eq!(cc.len(), cm.len());
            for (k, v) in cc {
                assert!(
                    (v.as_f64().unwrap() - cm[k].as_f64().unwrap()).abs() <= 1e-9,
                    "GG1 category_areas[{k}]"
                );
            }
        }
    }

    // B & C. Heterogeneous-grid mosaic & STAC expression exact coverage & polygon valid_percent
    let g_quad = json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[-122.62,37.76],[-122.41,37.78],[-122.43,37.94],[-122.60,37.91],[-122.62,37.76]]]}});
    for (path, expected_mean) in [
        (
            format!(
                "/mosaicjson/statistics?url={}&bidx=1&pixel_selection=highest",
                het_mj.display()
            ),
            20.0,
        ),
        (
            format!(
                "/stac/statistics?url={}&assets=hi&assets=lo&expression=b1%2Bb3",
                stac_path.display()
            ),
            30.0,
        ),
    ] {
        let b = &srv.post_json_ok(&path, &g_quad).await["properties"]["statistics"]["b1"];
        assert!(
            (b["mean"].as_f64().unwrap() - expected_mean).abs() < 1e-6,
            "{path}: {b}"
        );
        assert_eq!(b["valid_percent"].as_f64().unwrap(), 100.0);
        assert!(
            b["area"].as_f64().unwrap() > 1e6 && b["count"].as_f64().unwrap().fract().abs() > 1e-3
        );
    }
}

#[tokio::test]
async fn audit75_power_expr_npy_and_unscale_heterogeneous_geotiff_dtypes() {
    let tmp = TempDir::new("audit75");
    let make_1b = || GeoTiffBuilder::new(16, 16).geo_4326_xy(-122.5, 37.9, 0.2 / 16.0, 0.2 / 16.0);
    let (u8_path, u8_scaled_path, u16_path, u16_two_path, f32_path) = (
        tmp.path("a_u8.tif"),
        tmp.path("scaled_u8.tif"),
        tmp.path("b_u16.tif"),
        tmp.path("two_u16.tif"),
        tmp.path("c_f32.tif"),
    );
    make_1b()
        .sample_format(1)
        .pixels_u8(&[50u8; 256])
        .write(&u8_path);
    make_1b().sample_format(1).gdal_metadata(r#"<GDALMetadata><Item name="scale" sample="0" role="scale">0.01</Item><Item name="offset" sample="0" role="offset">10.0</Item></GDALMetadata>"#).pixels_u8(&[50u8; 256]).write(&u8_scaled_path);
    make_1b()
        .sample_format(1)
        .pixels_u16(&[500u16; 256])
        .write(&u16_path);
    make_1b()
        .sample_format(1)
        .pixels_u16(&[2u16; 256])
        .write(&u16_two_path);
    make_1b().pixels_f32(&[1234.5f32; 256]).write(&f32_path);

    let stac_path = tmp.write_json("item.json", &stac_item("audit75-het", [-122.5, 37.7, -122.3, 37.9], json!({
        "a_u8":{"href":u8_path.to_string_lossy()},"b_u16":{"href":u16_path.to_string_lossy()},"c_f32":{"href":f32_path.to_string_lossy()}
    })));

    let srv = TestServer::with_cache(16 * 1024 * 1024).await;
    // A. Power expressions on integer COGs promote to Float64 (<f8)
    for expr in ["b1**-1", "b1%5E-1"] {
        let npy = srv
            .get_npy(&format!(
                "/cog/preview.npy?url={}&expression={expr}&return_mask=false",
                u16_two_path.display()
            ))
            .await;
        assert_eq!(npy.descr, "<f8", "expected <f8 for {expr}");
        assert!((npy.as_f64()[0] - 0.5).abs() < 1e-6);
    }
    // B. unscale=true on Uint8 COG emits Float32 GeoTIFF
    let idx_u = cogzilla_tiff::parse_cog(
        &srv.get_bytes(&format!(
            "/cog/preview.tif?url={}&unscale=true",
            u8_scaled_path.display()
        ))
        .await,
    )
    .unwrap();
    assert_eq!(
        idx_u.full_res().sample_type,
        cogzilla_raster::SampleType::Float32
    );
    // C. Heterogeneous STAC (u8, u16, f32) emits 3-band Float32 GeoTIFF
    let idx_s = cogzilla_tiff::parse_cog(
        &srv.get_bytes(&format!(
            "/stac/preview.tif?url={}&assets=a_u8&assets=b_u16&assets=c_f32&return_mask=false",
            stac_path.display()
        ))
        .await,
    )
    .unwrap();
    assert_eq!(
        (
            idx_s.full_res().sample_type,
            idx_s.full_res().samples_per_pixel
        ),
        (cogzilla_raster::SampleType::Float32, 3)
    );
}

#[tokio::test]
async fn audit77_shown_npy_multiband_palette_and_invalid_formula() {
    let tmp = TempDir::new("audit77");
    let two_band = tmp.path("two_band.tif");
    write_synthetic_u16_2band_4326_geotiff(
        &two_band,
        16,
        16,
        [-122.5, 37.7, -122.3, 37.9],
        50,
        100,
        None,
    );
    let rgb_path = tmp.write(
        "rgb3.tif",
        cogzilla_tiff::geotiff::encode_geotiff_rgba(
            16,
            16,
            &vec![100u8; 16 * 16 * 4],
            [-122.5, 37.7, -122.3, 37.9],
            4326,
            false,
        ),
    );

    let mut cmap = vec![0u16; 256 * 3];
    (cmap[1], cmap[257], cmap[513]) = (10u16 << 8, 20u16 << 8, 30u16 << 8);
    let pal_path = tmp.path("paletted.tif");
    GeoTiffBuilder::new(8, 8)
        .geo_4326_xy(-122.5, 37.9, 0.2 / 8.0, 0.2 / 8.0)
        .colormap(cmap)
        .pixels_u8(&[1u8; 64])
        .write(&pal_path);

    let srv = TestServer::with_cache(16 * 1024 * 1024).await;
    let n2 = srv
        .get_npy(&format!(
            "/cog/preview.npy?url={}&bidx=1&bidx=2&rescale=0,100&rescale=0,200",
            two_band.display()
        ))
        .await;
    assert_eq!(
        (n2.descr.as_str(), n2.shape.as_slice()),
        ("|u1", &[3, 16, 16][..])
    );
    assert_eq!((n2.data[0], n2.data[256], n2.data[512]), (127, 127, 255));

    let np = srv
        .get_npy(&format!(
            "/cog/preview.npy?url={}&color_formula=gamma%20rgb%201.0",
            pal_path.display()
        ))
        .await;
    assert_eq!(
        (np.descr.as_str(), np.shape.as_slice()),
        ("|u1", &[4, 8, 8][..])
    );
    assert_eq!(
        (np.data[0], np.data[64], np.data[128], np.data[192]),
        (10, 20, 30, 255)
    );

    srv.get_status(
        &format!(
            "/cog/tiles/WebMercatorQuad/12/655/1583.npy?url={}&color_formula=bogus_op",
            rgb_path.display()
        ),
        400,
    )
    .await;
}

#[tokio::test]
async fn sweeps_34_to_37_kk1_ii1_jj1_hh1_self_contained() {
    let tmp = TempDir::new("sweeps34_37");

    // 1. Float32 EPSG:3857 GeoTIFF covering WebMercator tile 10/164/395 for KK1
    let tile_b = cogzilla_proj::tile_bounds_3857(cogzilla_proj::TileCoord::new(10, 164, 395));
    let f32_raw: Vec<u8> = (0..32 * 32u32)
        .flat_map(|i| (100.0f32 + (i % 32) as f32).to_le_bytes())
        .collect();
    let f32_path = tmp.write(
        "kk1_f32.tif",
        cogzilla_tiff::geotiff::encode_geotiff_f32(32, 32, &f32_raw, tile_b.into(), 3857, false),
    );
    let f32_stac = tmp.write_json(
        "kk1_stac.json",
        &stac_item(
            "kk1-f32",
            [-122.4, 37.7, -122.0, 38.0],
            json!({"data":{"href":f32_path.to_string_lossy()}}),
        ),
    );
    let qk_sf = cogzilla_server::tile_to_quadkey(10, 164, 395);
    let f32_mj = tmp.write_json("kk1_mosaic.json", &json!({"mosaicjson":"0.0.3","minzoom":10,"maxzoom":10,"bounds":[-122.7,37.4,-121.9,38.1],"quadkey_zoom":10,"tiles":{qk_sf:[f32_path.to_string_lossy()]}}));

    // 2. EPSG:32701 antimeridian GeoTIFF for II1 & JJ1
    let am_raw: Vec<u8> = (0..64u32)
        .flat_map(|_| (0..64u32).flat_map(|c| ((c as f32) * 10.0 + 1.0).to_le_bytes()))
        .collect();
    let am_path = tmp.write(
        "am32701.tif",
        cogzilla_tiff::geotiff::encode_geotiff_f32(
            64,
            64,
            &am_raw,
            [74_300.0, 8_009_000.0, 606_500.0, 8_231_000.0],
            32701,
            false,
        ),
    );
    let am_stac = tmp.write_json(
        "am_stac.json",
        &stac_item(
            "am32701",
            [-180.0, -18.0, 180.0, -16.0],
            json!({"data":{"href":am_path.to_string_lossy()}}),
        ),
    );
    let am_mj = tmp.write_json("am_mosaic.json", &json!({"mosaicjson":"0.0.3","minzoom":0,"maxzoom":12,"bounds":[-180.0,-18.0,180.0,-16.0],"quadkey_zoom":0,"tiles":{"":[am_path.to_string_lossy()]}}));

    // 3. Space in filename for HH1
    let space_path = tmp.path("my scene.tif");
    write_synthetic_u16_2band_4326_geotiff(
        &space_path,
        16,
        16,
        [-122.5, 37.7, -122.3, 37.9],
        10,
        20,
        None,
    );

    let srv = TestServer::with_cache(16 * 1024 * 1024).await;

    // KK1: /cog, /stac, /mosaicjson share identical .npy mask (f32::MAX) and .tif nodata (None)
    for path in [
        format!(
            "/cog/tiles/WebMercatorQuad/10/164/395.npy?url={}",
            f32_path.display()
        ),
        format!(
            "/stac/tiles/WebMercatorQuad/10/164/395.npy?url={}&assets=data",
            f32_stac.display()
        ),
        format!(
            "/mosaicjson/tiles/WebMercatorQuad/10/164/395.npy?url={}",
            f32_mj.display()
        ),
        format!(
            "/mosaicjson/bbox/-122.3,37.75,-122.1,37.9/32x32.npy?url={}",
            f32_mj.display()
        ),
    ] {
        let npy = srv.get_npy(&path).await;
        assert_eq!(npy.descr, "<f4", "KK1 {path}");
        let vals = npy.as_f32();
        assert_eq!(vals[vals.len() / 2], f32::MAX, "KK1 mask {path}");
    }
    for path in [
        format!(
            "/cog/tiles/WebMercatorQuad/10/164/395.tif?url={}",
            f32_path.display()
        ),
        format!(
            "/stac/tiles/WebMercatorQuad/10/164/395.tif?url={}&assets=data",
            f32_stac.display()
        ),
        format!(
            "/mosaicjson/tiles/WebMercatorQuad/10/164/395.tif?url={}",
            f32_mj.display()
        ),
    ] {
        let idx = cogzilla_tiff::parse_cog(&srv.get_bytes(&path).await).unwrap();
        assert_eq!(
            (idx.full_res().sample_type, idx.nodata),
            (cogzilla_raster::SampleType::Float32, None)
        );
    }
    assert_eq!(
        srv.get_npy(&format!(
            "/mosaicjson/tiles/WebMercatorQuad/10/164/395.npy?url={}&rescale=100,131",
            f32_mj.display()
        ))
        .await
        .descr,
        "|u1"
    );

    // II1: literal 358-degree dateline ring renders 200 across /cog, /stac, /mosaicjson; disjoint 404s
    let dateline_ring = json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[179.5,-17.5],[-178.5,-17.5],[-178.5,-16.5],[179.5,-16.5],[179.5,-17.5]]]}});
    for path in [
        format!("/cog/feature.npy?url={}", am_path.display()),
        format!("/cog/feature/512x64.npy?url={}", am_path.display()),
        format!("/cog/feature/64x64.npy?url={}", am_path.display()),
        format!("/cog/feature.npy?url={}&max_size=64", am_path.display()),
        format!("/cog/feature/64x64.png?url={}", am_path.display()),
        format!(
            "/stac/feature/64x64.npy?url={}&assets=data",
            am_stac.display()
        ),
        format!("/mosaicjson/feature/64x64.npy?url={}", am_mj.display()),
    ] {
        srv.post_json_status(&path, &dateline_ring, 200).await;
    }
    let disjoint = json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[10.0,10.0],[11.0,10.0],[11.0,11.0],[10.0,11.0],[10.0,10.0]]]}});
    srv.post_json_status(
        &format!("/cog/feature/64x64.npy?url={}", am_path.display()),
        &disjoint,
        404,
    )
    .await;

    // JJ1: symmetric ±2-turn longitude normalisation across /cog/point and /mosaicjson/point
    let mut vals_by_lon = std::collections::HashMap::new();
    for lon in ["179.5", "180.5", "-180.5", "181.5", "-540.5", "540.5"] {
        let v_cog = srv
            .get_json(&format!("/cog/point/{lon},-17?url={}", am_path.display()))
            .await["values"][0]
            .as_f64()
            .unwrap();
        let v_mj = srv
            .get_json(&format!(
                "/mosaicjson/point/{lon},-17?url={}",
                am_mj.display()
            ))
            .await["assets"][0]["values"][0]
            .as_f64()
            .unwrap();
        assert_eq!(v_cog, v_mj, "JJ1 mismatch at lon={lon}");
        vals_by_lon.insert(lon, v_cog);
    }
    assert_eq!(vals_by_lon["179.5"], vals_by_lon["-180.5"]);
    assert_eq!(vals_by_lon["179.5"], vals_by_lon["-540.5"]);
    assert_eq!(vals_by_lon["180.5"], vals_by_lon["540.5"]);
    for far_lon in ["900.5", "-900.5"] {
        srv.get_status(
            &format!("/cog/point/{far_lon},-17?url={}", am_path.display()),
            404,
        )
        .await;
        srv.get_status(
            &format!("/mosaicjson/point/{far_lon},-17?url={}", am_mj.display()),
            404,
        )
        .await;
    }

    // HH1: `+` and `%20` in url=, raw `+` and `%2B` in expression=
    let plus_url = space_path.to_string_lossy().replace(' ', "+");
    let pct_url = space_path.to_string_lossy().replace(' ', "%20");
    srv.get_status(&format!("/cog/info?url={plus_url}"), 200)
        .await;
    srv.get_status(&format!("/cog/info?url={pct_url}"), 200)
        .await;
    for expr in ["b1+b2", "b1%2Bb2"] {
        let j = srv
            .get_json(&format!("/cog/statistics?url={plus_url}&expression={expr}"))
            .await;
        assert!((j["b1"]["mean"].as_f64().unwrap() - 30.0).abs() < 1e-6);
    }
}

#[tokio::test]
async fn sweep40_mm1_validate_ungeoreferenced_and_rpc_tiffs() {
    let tmp = TempDir::new("sweep40_mm1");
    let (plain_path, rpc_path) = (tmp.path("ungeoref.tif"), tmp.path("rpc_only.tif"));
    GeoTiffBuilder::new(16, 16)
        .pixels_u8(&[42u8; 256])
        .write(&plain_path);
    GeoTiffBuilder::new(16, 16)
        .rpc(vec![0.0; 92])
        .pixels_u8(&[42u8; 256])
        .write(&rpc_path);

    let srv = TestServer::with_cache(16 * 1024 * 1024).await;
    let j_val = srv
        .get_json(&format!("/cog/validate?url={}", plain_path.display()))
        .await;
    assert_eq!(
        (&j_val["COG"], &j_val["Profile"]["Width"]),
        (&json!(true), &json!(16))
    );
    assert!(j_val["GEO"]["CRS"].is_null() && j_val["GEO"]["BoundingBox"].is_null());
    assert!(
        j_val["COG_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap_or("").contains("georeferencing"))
    );
    let pt_body = srv
        .get_status(&format!("/cog/point/0,0?url={}", plain_path.display()), 400)
        .await
        .text()
        .await
        .unwrap();
    assert!(pt_body.contains("GeoTransform/GCPs") && pt_body.contains("RPC"));

    let j_rpc = srv
        .get_json(&format!("/cog/validate?url={}", rpc_path.display()))
        .await;
    assert_eq!(j_rpc["COG"], json!(true));
    assert!(
        j_rpc["COG_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w.as_str().unwrap_or("").contains("RPC"))
    );
    assert!(
        srv.get_status(&format!("/cog/point/0,0?url={}", rpc_path.display()), 400)
            .await
            .text()
            .await
            .unwrap()
            .contains("RPC")
    );
}

#[tokio::test]
async fn parity_nn1_r2_raster_layers_and_f2_sample_types() {
    let tmp = TempDir::new("parity_all4");
    let write_16x16 = |name: &str, bps: u16, sf: u16, payload: Vec<u8>, tail: bool| -> PathBuf {
        let p = tmp.path(name);
        let mut b = GeoTiffBuilder::new(16, 16)
            .bps(bps)
            .sample_format(sf)
            .tiled(16, 16)
            .geo_4326(0.0, 16.0, 1.0)
            .pixels_bytes(payload);
        if tail {
            b = b.ifd_at_tail(400);
        }
        b.write(&p);
        p
    };

    let cog_ok = write_16x16("cog_front.tif", 8, 1, vec![42u8; 256], false);
    let gtiff_tail = write_16x16("gtiff_tail.tif", 8, 1, vec![42u8; 256], true);
    let u1_path = write_16x16("u1.tif", 1, 1, vec![0xAAu8; 32], false);
    let u4_path = write_16x16("u4.tif", 4, 1, vec![0x3Cu8; 128], false);
    let i64_path = write_16x16(
        "i64.tif",
        64,
        2,
        std::iter::repeat_n((-500i64).to_le_bytes(), 256)
            .flatten()
            .collect(),
        false,
    );
    let u64_path = write_16x16(
        "u64.tif",
        64,
        1,
        std::iter::repeat_n(900u64.to_le_bytes(), 256)
            .flatten()
            .collect(),
        false,
    );

    let srv = TestServer::start().await;

    // 1. NN1: front-IFD COG vs tail-IFD GTiff
    let v_ok = srv
        .get_json(&format!("/cog/validate?url={}", cog_ok.display()))
        .await;
    assert!(v_ok["COG"] == true && v_ok["COG_errors"].as_array().unwrap().is_empty());
    let v_tail = srv
        .get_json(&format!("/cog/validate?url={}", gtiff_tail.display()))
        .await;
    assert_eq!(v_tail["COG"], json!(false));
    let errs = v_tail["COG_errors"].as_array().unwrap();
    assert!(
        errs.len() == 2
            && errs[0].as_str().unwrap().contains("< 300")
            && errs[1].as_str().unwrap().contains("after its IFD")
    );

    // 2. TileJSON raster_layers field
    assert!(
        srv.get_json(&format!(
            "/cog/WebMercatorQuad/tilejson.json?url={}",
            cog_ok.display()
        ))
        .await
        .get("raster_layers")
        .is_some_and(Value::is_object)
    );

    // 3. F2: 1-bit, 4-bit, int64, uint64 info + point + statistics + .npy dtype
    for (path, exp_dtype, exp_val, exp_descr) in [
        (&u1_path, "uint8", 1.0f64, "|u1"),
        (&u4_path, "uint8", 3.0, "|u1"),
        (&i64_path, "int64", -500.0, "<i8"),
        (&u64_path, "uint64", 900.0, "<u8"),
    ] {
        let p = path.display();
        assert_eq!(
            srv.get_json(&format!("/cog/info?url={p}")).await["dtype"],
            exp_dtype
        );
        assert!(
            (srv.get_json(&format!("/cog/point/0.5,15.5?url={p}")).await["values"][0]
                .as_f64()
                .unwrap()
                - exp_val)
                .abs()
                < 1e-4
        );
        srv.get_status(&format!("/cog/statistics?url={p}"), 200)
            .await;
        assert_eq!(
            srv.get_npy(&format!("/cog/preview.npy?url={p}"))
                .await
                .descr,
            exp_descr
        );
    }

    // 4. R2: unsized /cog/bbox + dst_crs matches GDAL/TiTiler WarpedVRT dimensions exactly
    // Synthesize a 2048x2048 30 m UTM 10N (EPSG:32610) raster matching the SF Bay footprint.
    let sat_fixture = tmp.path("synth_utm10n_30m.tif");
    GeoTiffBuilder::new(2048, 2048)
        .geo_projected(32610, 500_000.0, 4_211_440.0, 30.0)
        .pixels_u8(&vec![128u8; 2048 * 2048])
        .write(&sat_fixture);
    let sat = sat_fixture.display();
    for (q, exp_w, exp_h) in [
        ("", 976u32, 976u32),
        ("&dst_crs=EPSG:3857", 879, 1111),
        ("&dst_crs=EPSG:32610", 885, 1113),
    ] {
        assert_eq!(
            png_dims(
                &srv.get_png(&format!(
                    "/cog/bbox/-122.8,37.6,-122.5,37.9.png?url={sat}&max_size=0{q}"
                ))
                .await
            ),
            (exp_w, exp_h)
        );
    }
}

#[tokio::test]
async fn sweep43_oo1_exact_wide_dtype_roundtrip() {
    let tmp = TempDir::new("sweep43_oo1");
    let write_8x8 = |name: &str, bps: u16, sf: u16, payload: Vec<u8>| -> PathBuf {
        let p = tmp.path(name);
        GeoTiffBuilder::new(8, 8)
            .bps(bps)
            .sample_format(sf)
            .tiled(8, 8)
            .geo_4326(0.0, 8.0, 1.0)
            .pixels_bytes(payload)
            .write(&p);
        p
    };

    let mut u32_vals = [16_777_217u32; 64];
    (u32_vals[1], u32_vals[2]) = (2_147_483_647, u32::MAX);
    let u32_path = write_8x8(
        "u32_big.tif",
        32,
        1,
        u32_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    );

    let mut i32_vals = [16_777_217i32; 64];
    (i32_vals[1], i32_vals[2]) = (16_777_219, i32::MIN);
    let i32_path = write_8x8(
        "i32_big.tif",
        32,
        2,
        i32_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    );

    let mut i64_vals = [1_000_000_000_001i64; 64];
    i64_vals[1] = (1i64 << 53) - 1;
    let i64_path = write_8x8(
        "i64_big.tif",
        64,
        2,
        i64_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    );

    let mut f64_vals = [12_345_678_901.234_568_f64; 64];
    f64_vals[1] = f64::MIN;
    let f64_path = write_8x8(
        "f64_big.tif",
        64,
        3,
        f64_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    );

    let srv = TestServer::start().await;
    let p_u32 = u32_path.display();
    assert_eq!(
        srv.get_json(&format!("/cog/point/0.5,7.5?url={p_u32}"))
            .await["values"][0]
            .as_f64()
            .unwrap(),
        16_777_217.0
    );
    assert_eq!(
        srv.get_json(&format!("/cog/statistics?url={p_u32}")).await["b1"]["max"]
            .as_f64()
            .unwrap(),
        4_294_967_295.0
    );

    let n_u32 = srv
        .get_npy(&format!(
            "/cog/bbox/0,0,8,8/8x8.npy?url={p_u32}&resampling=nearest"
        ))
        .await;
    assert_eq!(
        u32::from_le_bytes(n_u32.data[0..4].try_into().unwrap()),
        16_777_217
    );
    assert_eq!(
        u32::from_le_bytes(n_u32.data[4..8].try_into().unwrap()),
        2_147_483_647
    );
    assert_eq!(
        u32::from_le_bytes(n_u32.data[8..12].try_into().unwrap()),
        u32::MAX
    );

    let tif = srv
        .get_bytes(&format!(
            "/cog/bbox/0,0,8,8/8x8.tif?url={p_u32}&resampling=nearest&return_mask=false"
        ))
        .await;
    let parsed = cogzilla_tiff::parse_cog(&tif).unwrap();
    assert_eq!(
        parsed.full_res().sample_type,
        cogzilla_raster::SampleType::Uint32
    );
    let dec = cogzilla_codec::decode_tile(
        &tif[parsed.full_res().tile_offsets[0] as usize
            ..parsed.full_res().tile_offsets[0] as usize
                + parsed.full_res().tile_byte_counts[0] as usize],
        &parsed.full_res().layout,
        None,
    )
    .unwrap();
    assert_eq!(
        (
            dec.bands[0].data.get_f64(0),
            dec.bands[0].data.get_f64(1),
            dec.bands[0].data.get_f64(2)
        ),
        (16_777_217.0, 2_147_483_647.0, 4_294_967_295.0)
    );

    let n_i32 = srv
        .get_npy(&format!(
            "/cog/bbox/0,0,8,8/8x8.npy?url={}&resampling=nearest",
            i32_path.display()
        ))
        .await;
    assert_eq!(
        (
            i32::from_le_bytes(n_i32.data[0..4].try_into().unwrap()),
            i32::from_le_bytes(n_i32.data[4..8].try_into().unwrap()),
            i32::from_le_bytes(n_i32.data[8..12].try_into().unwrap())
        ),
        (16_777_217, 16_777_219, i32::MIN)
    );

    let n_i64 = srv
        .get_npy(&format!(
            "/cog/bbox/0,0,8,8/8x8.npy?url={}&resampling=nearest",
            i64_path.display()
        ))
        .await;
    assert_eq!(
        (
            i64::from_le_bytes(n_i64.data[0..8].try_into().unwrap()),
            i64::from_le_bytes(n_i64.data[8..16].try_into().unwrap())
        ),
        (1_000_000_000_001, (1i64 << 53) - 1)
    );

    let p_f64 = f64_path.display();
    assert_eq!(
        srv.get_json(&format!("/cog/statistics?url={p_f64}")).await["b1"]["min"]
            .as_f64()
            .unwrap(),
        f64::MIN
    );
    let n_f64 = srv
        .get_npy(&format!(
            "/cog/bbox/0,0,8,8/8x8.npy?url={p_f64}&resampling=nearest"
        ))
        .await;
    assert_eq!(
        (
            f64::from_le_bytes(n_f64.data[0..8].try_into().unwrap()),
            f64::from_le_bytes(n_f64.data[8..16].try_into().unwrap())
        ),
        (12_345_678_901.234_568, f64::MIN)
    );

    // Audit #94 regressions: wide-dtype mask, styled .npy |u1, multi-COG uint32 .tif, extreme f64 stats
    let tif_m = srv
        .get_bytes(&format!(
            "/cog/bbox/0,0,16,8/16x8.tif?url={p_u32}&resampling=nearest"
        ))
        .await;
    let idx_m = cogzilla_tiff::parse_cog(&tif_m).unwrap();
    assert_eq!(
        (
            idx_m.full_res().samples_per_pixel,
            idx_m.full_res().sample_type
        ),
        (1, cogzilla_raster::SampleType::Uint32)
    );
    let mask_ifd_m = idx_m
        .full_res()
        .mask_ifd
        .as_ref()
        .expect("Uint32 internal mask IFD");
    let (moff, mlen) = (
        mask_ifd_m.tile_offsets[0] as usize,
        mask_ifd_m.tile_byte_counts[0] as usize,
    );
    let mask_px =
        cogzilla_codec::decode_mask_tile_rows(&tif_m[moff..moff + mlen], &mask_ifd_m.layout, 8)
            .unwrap();
    assert_eq!((mask_px[0], mask_px[12]), (255, 0));

    assert_eq!(
        srv.get_npy(&format!(
            "/cog/preview.npy?url={p_u32}&rescale=0,4294967295"
        ))
        .await
        .descr,
        "|u1"
    );

    let idx_multi = cogzilla_tiff::parse_cog(
        &srv.get_bytes(&format!(
            "/cog/bbox/0,0,8,8/8x8.tif?url={p_u32}&url={p_u32}&return_mask=false&resampling=nearest"
        ))
        .await,
    )
    .unwrap();
    assert_eq!(
        (
            idx_multi.full_res().samples_per_pixel,
            idx_multi.full_res().sample_type
        ),
        (2, cogzilla_raster::SampleType::Uint32)
    );

    let f64_ext_path = write_8x8(
        "f64_ext.tif",
        64,
        3,
        (0..64)
            .flat_map(|i| (if i % 2 == 0 { f64::MIN } else { f64::MAX }).to_le_bytes())
            .collect(),
    );
    let st_ext = srv
        .get_json(&format!("/cog/statistics?url={}", f64_ext_path.display()))
        .await;
    assert!(
        st_ext["b1"]["mean"].as_f64().is_some_and(f64::is_finite)
            && st_ext["b1"]["std"].as_f64().is_some_and(f64::is_finite)
    );
    assert!(
        st_ext["b1"]["histogram"][1]
            .as_array()
            .unwrap()
            .iter()
            .all(|e| e.as_f64().is_some_and(f64::is_finite))
    );
}

/// Statistics at a size between a raster's levels are those of its preview read with the
/// resampling asked for, as rio-tiler takes them; a uint16 band's resampled values are whole
/// numbers, as GDAL rounds them into the band's type, in the statistics and the array alike.
#[tokio::test]
async fn statistics_follow_the_resampling_of_the_preview() {
    let tmp = TempDir::new("stats_resampling");
    let tif = tmp.path("synth_u16_512.tif");
    let mut px = Vec::with_capacity(512 * 512);
    for y in 0..512u32 {
        for x in 0..512u32 {
            // Non-linear high-frequency pattern so nearest, bilinear, and average at max_size=300 differ.
            let v = 5000 + (((x * 7 + y * 13) % 97) * 100 + ((x * x + y * 3) % 251) * 40) as u16;
            px.push(v);
        }
    }
    GeoTiffBuilder::new(512, 512)
        .geo_4326_bbox([-122.8, 37.5, -122.4, 37.9])
        .pixels_u16(&px)
        .write(&tif);
    let url = tif.to_string_lossy().to_string();
    let srv = TestServer::with_cache(128 * 1024 * 1024).await;
    let mut means = Vec::new();
    for resampling in ["nearest", "bilinear", "average"] {
        let q = format!("url={url}&max_size=300&resampling={resampling}");
        let stats = srv.get_json(&format!("/cog/statistics?{q}")).await;
        let values = srv.get_npy(&format!("/cog/preview.npy?{q}")).await.as_f32();
        let (data, mask) = values.split_at(values.len() / 2);
        let valid: Vec<f64> = data
            .iter()
            .zip(mask)
            .filter(|(_, m)| **m > 0.0)
            .map(|(v, _)| f64::from(*v))
            .collect();
        assert!(
            valid.iter().all(|v| v.fract() == 0.0),
            "{resampling}: uint16 read is whole"
        );
        let mean = valid.iter().sum::<f64>() / valid.len() as f64;
        assert_eq!(
            stats["b1"]["count"].as_f64().unwrap(),
            valid.len() as f64,
            "{resampling}"
        );
        assert!(
            (stats["b1"]["mean"].as_f64().unwrap() - mean).abs() < 1e-6 * mean,
            "{resampling}"
        );
        means.push(mean);
    }
    assert!(
        means[0] != means[1] && means[1] != means[2],
        "resampling changes numbers: {means:?}"
    );
}

#[tokio::test]
async fn nodata_query_replaces_the_rasters_own() {
    let tmp = TempDir::new("nodata_override");
    let path = tmp.path("u16_nodata0.tif");
    write_synthetic_u16_2band_4326_geotiff(
        &path,
        64,
        64,
        [10.0, 40.0, 10.64, 40.64],
        7,
        7,
        Some("left"),
    );
    let url = path.to_string_lossy();
    let srv = TestServer::start().await;
    let half = (64 * 32) as f64;
    for (q, expected) in [
        ("", (half, 7.0, 7.0)),
        ("&nodata=0", (half, 7.0, 7.0)),
        ("&nodata=7", (half, 0.0, 0.0)),
        ("&nodata=5", (2.0 * half, 0.0, 7.0)),
    ] {
        let v = srv.get_json(&format!("/cog/statistics?url={url}{q}")).await;
        assert_eq!(
            (
                v["b1"]["count"].as_f64().unwrap(),
                v["b1"]["min"].as_f64().unwrap(),
                v["b1"]["max"].as_f64().unwrap()
            ),
            expected,
            "{q}"
        );
    }
    for (q, valid, want) in [
        ("&nodata=7", half, 0.0),
        ("", half, 7.0),
        ("&nodata=5", 2.0 * half, 7.0),
    ] {
        let values = srv
            .get_npy(&format!("/cog/preview.npy?url={url}&bidx=1{q}"))
            .await
            .as_f32();
        let (data, mask) = values.split_at(values.len() / 2);
        assert_eq!(
            mask.iter().filter(|m| **m > 0.0).count() as f64,
            valid,
            "{q}"
        );
        assert!(
            data.iter().zip(mask).any(|(v, m)| *m > 0.0 && *v == want),
            "{q}"
        );
    }
}

#[tokio::test]
async fn nodata_override_preserves_f64_precision_for_uint32_and_int32() {
    let tmp = TempDir::new("nodata_f64_precision");
    let bounds = [10.0, 40.0, 10.64, 40.64];
    let (w, h) = (64u32, 64u32);
    let half = (w as usize / 2) * (h as usize);

    // 1. UInt32 GeoTIFF: left half = 4294967295 (nodata override), right half = 4294967294 (valid).
    let mut u32_vals = Vec::with_capacity((w * h) as usize);
    for _r in 0..h {
        for c in 0..w {
            u32_vals.push(if c < w / 2 {
                4_294_967_295.0
            } else {
                4_294_967_294.0
            });
        }
    }
    let u32_path = tmp.path("uint32_nodata.tif");
    std::fs::write(
        &u32_path,
        cogzilla_tiff::geotiff::write_geotiff_typed_f64(
            &u32_vals,
            1,
            cogzilla_raster::SampleType::Uint32,
            cogzilla_tiff::geotiff::GeoTiffGridSpec::uncompressed(w, h, bounds, 4326, false),
        ),
    )
    .unwrap();

    // 2. Int32 GeoTIFF: left half = 16777217 (nodata override, > 2^24), right half = 16777216 (valid).
    let mut i32_vals = Vec::with_capacity((w * h) as usize);
    for _r in 0..h {
        for c in 0..w {
            i32_vals.push(if c < w / 2 {
                16_777_217.0
            } else {
                16_777_216.0
            });
        }
    }
    let i32_path = tmp.path("int32_nodata.tif");
    std::fs::write(
        &i32_path,
        cogzilla_tiff::geotiff::write_geotiff_typed_f64(
            &i32_vals,
            1,
            cogzilla_raster::SampleType::Int32,
            cogzilla_tiff::geotiff::GeoTiffGridSpec::uncompressed(w, h, bounds, 4326, false),
        ),
    )
    .unwrap();

    let srv = TestServer::start().await;

    for (label, path, nd_str, nd_exact, valid_exact, expected_descr, rescale) in [
        (
            "uint32",
            &u32_path,
            "4294967295",
            4_294_967_295.0f64,
            4_294_967_294.0f64,
            "<u4",
            "4294967290,4294967295",
        ),
        (
            "int32",
            &i32_path,
            "16777217",
            16_777_217.0f64,
            16_777_216.0f64,
            "<i4",
            "16777210,16777220",
        ),
    ] {
        let url = path.to_string_lossy();
        // Statistics must mask exact > 2^24 nodata and preserve adjacent valid pixels.
        let stats = srv
            .get_json(&format!("/cog/statistics?url={url}&nodata={nd_str}"))
            .await;
        assert_eq!(
            stats["b1"]["count"].as_f64().unwrap(),
            half as f64,
            "{label} stats count"
        );
        assert_eq!(
            stats["b1"]["min"].as_f64().unwrap(),
            valid_exact,
            "{label} stats min"
        );
        assert_eq!(
            stats["b1"]["max"].as_f64().unwrap(),
            valid_exact,
            "{label} stats max"
        );

        // Typed .npy preview must preserve exact integer dtype, mask, and valid values!
        let npy = srv
            .get_npy(&format!("/cog/preview.npy?url={url}&nodata={nd_str}"))
            .await;
        assert_eq!(npy.descr, expected_descr, "{label} npy dtype");
        let vals = npy.as_f64();
        let (data, mask) = vals.split_at(vals.len() / 2);
        assert_eq!(
            mask.iter().filter(|m| **m > 0.0).count(),
            half,
            "{label} npy valid count"
        );
        assert_eq!(
            mask.iter().filter(|m| **m <= 0.0).count(),
            half,
            "{label} npy masked count"
        );
        assert!(
            data.iter()
                .zip(mask)
                .filter(|(_, m)| **m > 0.0)
                .all(|(v, _)| *v == valid_exact),
            "{label} valid pixels must equal {valid_exact}",
        );
        assert!(
            data.iter()
                .zip(mask)
                .filter(|(_, m)| **m <= 0.0)
                .all(|(v, _)| *v != nd_exact),
            "{label} masked pixels must not leak raw nodata sentinel {nd_exact}",
        );

        // PNG render must render nodata pixels transparent (alpha == 0) and valid pixels opaque (alpha == 255).
        let png = srv
            .get_png(&format!(
                "/cog/preview.png?url={url}&nodata={nd_str}&rescale={rescale}"
            ))
            .await;
        let (pw, ph, alpha) = decode_png_alpha(&png);
        assert_eq!((pw, ph), (w, h), "{label} png dims");
        assert_eq!(
            alpha[32 * pw as usize + 4],
            0,
            "{label} nodata pixel must be transparent"
        );
        assert_eq!(
            alpha[32 * pw as usize + 60],
            255,
            "{label} valid pixel must be opaque"
        );
    }

    // Verify typed-array nodata fill preserves exact > 2^24 integer values on asymmetric per-band NaN
    // (when retyping an f32 .npy via `array_in_its_type_rounded` with exact f64 nodata_fill).
    let raw_2band_f32: Vec<u8> = [
        f32::NAN,
        1.0, // band 1: pixel 0 is NaN, pixel 1 is valid
        5.0,
        2.0, // band 2: both pixels valid -> mask is valid for pixel 0
    ]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    let f32_npy = cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(
        cogzilla_io::Bytes::from(raw_2band_f32),
        2,
        1,
        2,
        true,
    );
    for (kind, fill_f64, expected_le) in [
        (
            cogzilla_raster::SampleType::Uint32,
            4_294_967_295.0f64,
            4_294_967_295u32.to_le_bytes(),
        ),
        (
            cogzilla_raster::SampleType::Int32,
            16_777_217.0f64,
            16_777_217i32.to_le_bytes(),
        ),
    ] {
        let retyped = cogzilla_tiler::output::select::array_in_its_type_rounded(
            f32_npy.clone(),
            Some(kind),
            true,
            Some(fill_f64),
            None,
            cogzilla_tiff::geotiff::GeoTiffWriteOptions::default(),
        );
        let parsed = NpyArray::parse(&retyped);
        assert_eq!(
            &parsed.data[..4],
            &expected_le,
            "exact nodata fill for {kind:?}"
        );
    }
}

#[tokio::test]
async fn encoded_query_keys_and_grey_mosaic_tiles() {
    let tmp = TempDir::new("encoded_keys_grey");
    let [tx0, ty0, tx1, ty1] =
        cogzilla_proj::tile_bounds_3857(cogzilla_proj::TileCoord::new(12, 653, 1583)).to_array();
    let bbox = [tx0 - 500.0, ty0 - 500.0, tx1 + 500.0, ty1 + 500.0];
    let (b4_path, b3_path) = (tmp.path("synth_b4.tif"), tmp.path("synth_b3.tif"));
    let px4: Vec<u16> = (0..128 * 128)
        .map(|i| 8000 + ((i % 128) * 100) as u16)
        .collect();
    let px3: Vec<u16> = (0..128 * 128)
        .map(|i| 12000 + ((i / 128) * 80) as u16)
        .collect();
    GeoTiffBuilder::new(128, 128)
        .geo_bbox(3857, bbox)
        .pixels_u16(&px4)
        .write(&b4_path);
    GeoTiffBuilder::new(128, 128)
        .geo_bbox(3857, bbox)
        .pixels_u16(&px3)
        .write(&b3_path);
    let (b4, b3) = (
        b4_path.to_string_lossy().to_string(),
        b3_path.to_string_lossy().to_string(),
    );
    let srv = TestServer::with_cache(128 * 1024 * 1024).await;
    for key in ["max_size", "max%5Fsize", "max%5fsize"] {
        let (w, h) = png_dims(
            &srv.get_png(&format!(
                "/cog/preview.png?url={b4}&{key}=64&rescale=0,30000"
            ))
            .await,
        );
        assert_eq!(w.max(h), 64, "{key}");
    }
    let tile = |q: &str| {
        format!(
            "/mosaic/tiles/WebMercatorQuad/12/653/1583.png?url={b4}&url={b3}&rescale=0,30000{q}"
        )
    };
    for q in ["", "&resampling=bilinear"] {
        assert!(matches!(srv.get_png(&tile(q)).await[25], 0 | 4));
    }
    assert!(matches!(
        srv.get_png(&tile("&colormap_name=viridis")).await[25],
        2 | 3 | 6
    ));
    let jpg = srv.get_bytes(&tile("").replace(".png", ".jpg")).await;
    let sof = jpg
        .windows(2)
        .position(|w| w[0] == 0xFF && matches!(w[1], 0xC0..=0xC2))
        .unwrap();
    assert_eq!(jpg[sof + 9], 1, "a grey JPEG");
}

#[tokio::test]
async fn ogc_wms_getcapabilities_and_getmap_end_to_end() {
    let tmp = TempDir::new("ogc_wms");
    let sat_path = tmp.path("synth_rgb.tif");
    let mut rgb = Vec::with_capacity(128 * 128 * 3);
    for y in 0..128u32 {
        for x in 0..128u32 {
            rgb.extend_from_slice(&[(x * 2) as u8, (y * 2) as u8, ((x + y) % 256) as u8]);
        }
    }
    GeoTiffBuilder::new(128, 128)
        .bands(3)
        .photometric(2)
        .geo_4326_bbox([-122.9, 37.5, -122.4, 37.9])
        .pixels_u8(&rgb)
        .write(&sat_path);
    let sat_url = sat_path.to_string_lossy().to_string();
    let srv = TestServer::start().await;
    let cap_xml = srv
        .get_text(&format!(
            "/cog/wms?url={sat_url}&SERVICE=WMS&REQUEST=GetCapabilities&VERSION=1.3.0"
        ))
        .await;
    assert!(
        cap_xml.contains("<WMS_Capabilities version=\"1.3.0\"")
            && !cap_xml.contains("REQUEST=GetCapabilities")
    );

    let b_4326 = srv.get_png(&format!("/cog/wms?url={sat_url}&SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=EPSG:4326&BBOX=37.6,-122.8,37.8,-122.5&WIDTH=64&HEIGHT=64&FORMAT=image/png")).await;
    let b_crs84 = srv.get_png(&format!("/cog/wms?url={sat_url}&SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=-122.8,37.6,-122.5,37.8&WIDTH=64&HEIGHT=64&FORMAT=image/png")).await;
    assert_eq!(b_4326, b_crs84);
    assert_eq!(srv.get_png(&format!("/cog/wms?url={sat_url}&SERVICE=WMS&REQUEST=GetMap&VERSION=1.1.1&LAYERS=cog&STYLES=&SRS=EPSG:4326&BBOX=-122.8,37.6,-122.5,37.8&WIDTH=64&HEIGHT=64&FORMAT=image/png")).await, b_crs84);
    srv.get_status(&format!("/cog/wms?url={sat_url}&REQUEST=GetMap&LAYERS=cog&STYLES=&CRS=CRS:84&BBOX=-122.8,37.6,-122.5,37.8&WIDTH=64&HEIGHT=64&TRANSPARENT=maybe"), 400).await;
}

fn npy_middle_bands(npy: &NpyArray) -> Vec<f64> {
    let vals = npy.as_f64();
    let plane = npy.shape[1] * npy.shape[2];
    (0..npy.shape[0] - 1)
        .map(|k| vals[k * plane + plane / 2])
        .collect()
}

#[tokio::test]
async fn stac_stacks_every_band_of_several_assets() {
    let tmp = TempDir::new("stac_stack");
    let bounds = [10.0, 40.0, 10.64, 40.64];
    let (a, b, coarse) = (tmp.path("a.tif"), tmp.path("b.tif"), tmp.path("coarse.tif"));
    write_synthetic_u16_2band_4326_geotiff(&a, 64, 64, bounds, 3, 5, None);
    write_synthetic_u16_2band_4326_geotiff(&b, 64, 64, bounds, 11, 13, None);
    write_synthetic_u16_2band_4326_geotiff(&coarse, 32, 32, bounds, 7, 9, None);
    let asset = |p: &PathBuf| json!({"href": p.to_string_lossy(), "type": "image/tiff; application=geotiff", "roles": ["data"]});
    let item_path = tmp.write_json(
        "item.json",
        &stac_item(
            "two",
            bounds,
            json!({"a": asset(&a), "b": asset(&b), "b2": asset(&b), "SR-B5": asset(&a)}),
        ),
    );
    let mixed_path = tmp.write_json(
        "mixed.json",
        &stac_item(
            "mixed",
            bounds,
            json!({"a": asset(&a), "c": asset(&coarse)}),
        ),
    );

    let srv = TestServer::start().await;
    let url = item_path.to_string_lossy();
    let described = |pairs: &[(f64, &str)]| {
        pairs
            .iter()
            .map(|&(m, d)| (m, d.to_string()))
            .collect::<Vec<_>>()
    };
    let stats_pairs = |doc: &Value, round6: bool| -> Vec<(f64, String)> {
        (1..=doc.as_object().unwrap().len())
            .map(|k| {
                let band = &doc[format!("b{k}")];
                let m = band["mean"].as_f64().unwrap();
                (
                    if round6 { (m * 1e6).round() / 1e6 } else { m },
                    band["description"].as_str().unwrap().to_string(),
                )
            })
            .collect()
    };

    for (q, expected) in [
        ("&assets=a&assets=b", vec![3.0, 5.0, 11.0, 13.0]),
        (
            "&assets=a&assets=b&expression=b2;b3*2;b4",
            vec![5.0, 22.0, 13.0],
        ),
        ("&assets=a%7Cbidx%3D2&assets=b", vec![5.0, 11.0, 13.0]),
        (
            "&assets=a%7Cexpression%3Db1%2Bb2&assets=b",
            vec![8.0, 11.0, 13.0],
        ),
        (
            "&assets=a%7Cexpression%3Db1%2Bb2&assets=b&expression=b1*b3",
            vec![104.0],
        ),
        ("&assets=a&algorithm=terrarium", vec![128.0, 3.0, 0.0]),
        (
            "&assets=a&expression=b2*2&algorithm=terrarium",
            vec![128.0, 10.0, 0.0],
        ),
        (
            "&assets=a&assets=b&expression=b3-b1;b1&algorithm=terrarium",
            vec![128.0, 8.0, 0.0],
        ),
        (
            "&assets=a&expression=ndvi&algorithm=terrarium",
            vec![128.0, 3.0, 0.0],
        ),
        ("&assets=a&assets=b&expression=b_b1-a_b1", vec![8.0]),
        ("&assets=a&assets=b&expression=b_b1%2Bb2", vec![16.0]),
        ("&assets=a&assets=b2&expression=b2", vec![11.0]),
        (
            "&assets=a&assets=a%7Cexpression%3Db1*2",
            vec![3.0, 5.0, 6.0],
        ),
        (
            "&assets=a%7Cexpression%3Db1*2&assets=a",
            vec![6.0, 3.0, 5.0],
        ),
        ("&assets=a%7Cbidx%3D2&assets=a%7Cbidx%3D1", vec![5.0, 3.0]),
        (
            "&assets=a%7Cbidx%3D2&assets=b&asset_bidx=b%7C2",
            vec![5.0, 13.0],
        ),
        (
            "&assets=a%7Cbidx%3D1&assets=b%7Cexpression%3Db2&asset_as_band=true",
            vec![3.0, 13.0],
        ),
    ] {
        assert_eq!(
            npy_middle_bands(
                &srv.get_npy(&format!("/stac/preview.npy?url={url}&max_size=16{q}"))
                    .await
            ),
            expected,
            "{q}"
        );
    }

    for q in [
        "&assets=a&assets=b&expression=b3-b1",
        "&assets=a&assets=b&expression=b_b1-a_b1",
        "&assets=a%7Cexpression%3Db1%2Bb2",
    ] {
        assert_eq!(
            srv.get_json(&format!(
                "/stac/statistics?url={url}&max_size=16&algorithm=terrarium{q}"
            ))
            .await["b2"]["mean"]
                .as_f64(),
            Some(8.0),
            "{q}"
        );
    }
    srv.get_status(
        &format!("/stac/preview.png?url={url}&max_size=16&assets=a&expression=ndvi&algorithm=cast"),
        200,
    )
    .await;
    assert_eq!(
        srv.get_json(&format!(
            "/stac/statistics?url={url}&max_size=16&assets=a&expression=ndvi&algorithm=terrarium"
        ))
        .await["b2"]["mean"]
            .as_f64(),
        Some(3.0)
    );
    srv.get_status(
        &format!("/stac/preview.png?url={url}&assets=a&expression=42&algorithm=hillshade"),
        400,
    )
    .await;
    assert!(srv.get_status(&format!("/stac/preview.png?url={}&max_size=16&assets=a&assets=c&asset_bidx=a%7C1&asset_bidx=c%7C1&expression=b1%2Bb2&algorithm=slope", mixed_path.display()), 400).await.text().await.unwrap().contains("one grid"));
    assert_eq!(
        srv.get_npy(&format!(
            "/stac/preview.npy?url={url}&max_size=16&assets=:all:&assets=b%7Cexpression%3Db1*2"
        ))
        .await
        .descr,
        "<i4"
    );

    for (q, expected) in [
        (
            "&assets=a&assets=b&expression=b2;b3*2",
            described(&[(5.0, "a_b2"), (22.0, "b_b1*2")]),
        ),
        (
            "&assets=a%7Cexpression%3Db1%2Bb2&assets=b&expression=b1*b3",
            described(&[(104.0, "a_b1+b2*b_b2")]),
        ),
        (
            "&assets=a%7Cbidx%3D2&assets=b&expression=b1%2Bb3",
            described(&[(18.0, "a_b2+b_b2")]),
        ),
        (
            "&assets=a&assets=b",
            described(&[(3.0, "a_b1"), (5.0, "a_b2"), (11.0, "b_b1"), (13.0, "b_b2")]),
        ),
        (
            "&assets=a%7Cbidx%3D2&expression=b1",
            described(&[(5.0, "a_b2")]),
        ),
        (
            "&assets=a%7Cbidx%3D2,1&expression=b1;b2*2",
            described(&[(5.0, "a_b2"), (6.0, "a_b1*2")]),
        ),
        (
            "&assets=a%7Cbidx%3D2&bidx=1&expression=b1",
            described(&[(5.0, "a_b2")]),
        ),
        (
            "&assets=a%7Cbidx%3D2,1&expression=a_b2%2Bb1",
            described(&[(10.0, "a_b2+a_b2")]),
        ),
    ] {
        assert_eq!(
            stats_pairs(
                &srv.get_json(&format!("/stac/statistics?url={url}&max_size=16{q}"))
                    .await,
                false
            ),
            expected,
            "{q}"
        );
    }
    assert_eq!(stats_pairs(&srv.get_json(&format!("/stac/statistics?url={url}&max_size=16&assets=SR-B5%7Cbidx%3D2,1&expression=SR-B5%2Bb1")).await, false)[0].0, 10.0);
    assert_eq!(stats_pairs(&srv.get_json(&format!("/stac/statistics?url={url}&max_size=16&assets=b2%7Cbidx%3D2,1&expression=b2_b2%2Bb1")).await, false)[0].0, 26.0);
    srv.get_status(
        &format!("/stac/statistics?url={url}&assets=a%7Cbidx%3D2&expression=b2"),
        400,
    )
    .await;
    assert_eq!(
        stats_pairs(
            &srv.get_json(&format!(
                "/stac/statistics?url={url}&max_size=16&assets=a&assets=b2&expression=b2%2B1"
            ))
            .await,
            false
        )[0]
        .1,
        "b2+1"
    );

    for (q, expected) in [
        (
            "&assets=a&assets=b&expression=b2;b3*2",
            described(&[(5.0, "a_b2"), (22.0, "b_b1*2")]),
        ),
        (
            "&assets=a%7Cexpression%3Db1%2Bb2&assets=b&expression=b1*b3",
            described(&[(104.0, "a_b1+b2*b_b2")]),
        ),
        (
            "&assets=a%7Cexpression%3Db1*2;b2&expression=b1%2Bb2",
            described(&[(11.0, "a_b1*2+a_b2")]),
        ),
        (
            "&assets=a%7Cbidx%3D2&expression=b1",
            described(&[(5.0, "a_b2")]),
        ),
        (
            "&assets=a%7Cbidx%3D2&expression=a_b2",
            described(&[(5.0, "a_b2")]),
        ),
        (
            "&assets=a%7Cbidx%3D2,1&expression=a_b1;b1",
            described(&[(3.0, "a_b1"), (5.0, "a_b2")]),
        ),
        (
            "&assets=a%7Cbidx%3D2&asset_as_band=true&expression=b1",
            described(&[(5.0, "a")]),
        ),
    ] {
        let doc = srv
            .get_json(&format!("/stac/point/10.3,40.3?url={url}{q}"))
            .await;
        let got: Vec<(f64, String)> = doc["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .zip(
                doc["band_descriptions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| d.as_str().unwrap().to_string()),
            )
            .collect();
        assert_eq!(got, expected, "point {q}");
    }

    let feature = json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[10.1,40.1],[10.5,40.1],[10.5,40.5],[10.1,40.5],[10.1,40.1]]]}});
    for (q, expected) in [
        (
            "&assets=a&assets=b&expression=b2;b3*2",
            described(&[(5.0, "a_b2"), (22.0, "b_b1*2")]),
        ),
        (
            "&assets=a%7Cexpression%3Db1%2Bb2&assets=b&expression=b1*b3",
            described(&[(104.0, "a_b1+b2*b_b2")]),
        ),
        (
            "&assets=a&assets=b&expression=b2;b3*2&width=8&height=8",
            described(&[(5.0, "a_b2"), (22.0, "b_b1*2")]),
        ),
    ] {
        let doc = srv
            .post_json_ok(
                &format!("/stac/statistics?url={url}&max_size=16{q}"),
                &feature,
            )
            .await;
        assert_eq!(
            stats_pairs(&doc["properties"]["statistics"], true),
            expected,
            "posted {q}"
        );
    }

    let sixteen = "&assets=a".repeat(8);
    assert_eq!(
        npy_middle_bands(
            &srv.get_npy(&format!("/stac/preview.npy?url={url}&max_size=16{sixteen}"))
                .await
        ),
        [3.0, 5.0].repeat(8)
    );
    assert_eq!(
        npy_middle_bands(
            &srv.get_npy(&format!(
                "/stac/preview.npy?url={url}&max_size=16{sixteen}&expression=b1%2Bb16"
            ))
            .await
        ),
        [8.0]
    );
    assert_eq!(
        npy_middle_bands(
            &srv.get_npy(&format!(
                "/stac/preview.npy?url={url}&max_size=16{sixteen}&bidx=16"
            ))
            .await
        ),
        [5.0]
    );
    for q in [
        "&assets=a&assets=b",
        "&assets=a%7Cexpression%3Db1;b2&assets=b%7Cbidx%3D1",
        "&assets=a%7Cbidx%3D1,2&assets=b%7Cbidx%3D1",
        "&assets=a",
    ] {
        srv.get_status(
            &format!("/stac/preview.npy?url={url}{q}&asset_as_band=true"),
            400,
        )
        .await;
    }
}

#[tokio::test]
async fn an_algorithm_works_over_band_math_results() {
    let tmp = TempDir::new("alg_over_math");
    let cog = tmp.path("ab.tif");
    write_synthetic_u16_2band_4326_geotiff(&cog, 64, 64, [10.0, 40.0, 10.64, 40.64], 3, 5, None);
    let srv = TestServer::start().await;
    let url = cog.to_string_lossy();

    let npy = srv
        .get_npy(&format!(
            "/cog/preview.npy?url={url}&max_size=16&expression=b1*101/2;b2*100&algorithm=floor"
        ))
        .await;
    assert_eq!(npy.descr, "|u1");
    assert_eq!(npy_middle_bands(&npy), [151.0, 244.0]);
    assert_eq!(
        npy_middle_bands(
            &srv.get_npy(&format!(
                "/cog/preview.npy?url={url}&max_size=16&expression=b1/2;b2&algorithm=max"
            ))
            .await
        ),
        [5.0]
    );
    let stats = srv
        .get_json(&format!(
            "/cog/statistics?url={url}&expression=b1;b2*3&algorithm=normalizedIndex"
        ))
        .await;
    assert!((stats["b1"]["mean"].as_f64().unwrap() - 2.0 / 3.0).abs() < 1e-6);
    assert_eq!(stats["b1"]["description"], "(b2*3 - b1) / (b2*3 + b1)");
}

#[tokio::test]
async fn unsupported_tiff_compression_returns_501_across_cog_stac_and_mosaicjson() {
    let tmp = TempDir::new("unsupported_comp_556");
    let cog = tmp.path("jp2_unsupported.tif");
    GeoTiffBuilder::new(64, 64)
        .bands(2)
        .compression(34712)
        .geo_4326(10.0, 40.64, 0.01)
        .pixels_u16(&vec![3u16; 64 * 64 * 2])
        .write(&cog);
    let stac_path = tmp.write_json(
        "item.json",
        &stac_item(
            "jp2-item",
            [10.0, 40.0, 10.64, 40.64],
            json!({"data": stac_asset(&cog)}),
        ),
    );
    let mosaic_path = tmp.write_json("mosaic.json", &json!({"mosaicjson":"0.0.3","minzoom":6,"maxzoom":10,"quadkey_zoom":6,"bounds":[10.0,40.0,10.64,40.64],"tiles":{"122001":[cog.to_string_lossy()]}}));

    let srv = TestServer::start().await;
    for path in [
        format!("/cog/info?url={}", cog.display()),
        format!("/stac/info?url={}&assets=data", stac_path.display()),
        format!(
            "/mosaicjson/tiles/WebMercatorQuad/6/33/24.png?url={}",
            mosaic_path.display()
        ),
    ] {
        let body = srv.get_status(&path, 501).await.text().await.unwrap();
        assert!(body.contains("34712"), "{path}: {body}");
    }
}

#[tokio::test]
async fn multi_url_cog_point_stacks_bands_and_evaluates_expression() {
    let tmp = TempDir::new("multiurl_pt");
    let (cog1, cog2, cog_far) = (tmp.path("b1.tif"), tmp.path("b2.tif"), tmp.path("far.tif"));
    write_synthetic_u16_2band_4326_geotiff(&cog1, 32, 32, [10.0, 40.0, 11.0, 41.0], 100, 999, None);
    write_synthetic_u16_2band_4326_geotiff(&cog2, 32, 32, [10.0, 40.0, 11.0, 41.0], 300, 888, None);
    write_synthetic_u16_2band_4326_geotiff(
        &cog_far,
        32,
        32,
        [20.0, 50.0, 21.0, 51.0],
        500,
        777,
        None,
    );

    let srv = TestServer::start().await;
    let j1 = srv
        .get_json(&format!(
            "/cog/point/10.5,40.5?url={}&url={}",
            cog1.display(),
            cog2.display()
        ))
        .await;
    assert_eq!(
        (&j1["band_names"], &j1["values"]),
        (&json!(["b1", "b2"]), &json!([100.0, 300.0]))
    );
    let j2 = srv
        .get_json(&format!(
            "/cog/point/10.5,40.5?url={}&url={}&expression=(b2-b1)/(b2%2Bb1)",
            cog1.display(),
            cog2.display()
        ))
        .await;
    assert!((j2["values"][0].as_f64().unwrap() - 0.5).abs() < 1e-6);
    assert_eq!(
        srv.get_json(&format!(
            "/cog/point/10.5,40.5?url={}&url={}",
            cog1.display(),
            cog_far.display()
        ))
        .await["values"],
        json!([100.0, null])
    );
    srv.get_status(
        &format!(
            "/cog/point/0.0,0.0?url={}&url={}",
            cog1.display(),
            cog2.display()
        ),
        404,
    )
    .await;
}

#[tokio::test]
async fn rgba_and_gray_alpha_preserve_continuous_alpha_across_png_and_npy() {
    let tmp = TempDir::new("cont_alpha");
    let rgba_px: Vec<u8> = (0..16)
        .flat_map(|y| {
            (0..16).flat_map(move |x| {
                [
                    200u8,
                    100,
                    50,
                    if y < 8 {
                        128
                    } else if x < 8 {
                        0
                    } else {
                        255
                    },
                ]
            })
        })
        .collect();
    let rgba_path = tmp.path("translucent_rgba.tif");
    GeoTiffBuilder::new(16, 16)
        .bands(4)
        .photometric(2)
        .extra_samples(2)
        .geo_4326_xy(5.0, 42.0, 7.0 / 16.0, 6.0 / 16.0)
        .pixels_u8(&rgba_px)
        .write(&rgba_path);

    let ga_px: Vec<u8> = [180u8, 64].repeat(16 * 16);
    let ga_path = tmp.path("translucent_ga.tif");
    GeoTiffBuilder::new(16, 16)
        .bands(2)
        .extra_samples(2)
        .geo_4326_xy(5.0, 42.0, 7.0 / 16.0, 6.0 / 16.0)
        .pixels_u8(&ga_px)
        .write(&ga_path);

    let srv = TestServer::start().await;
    let (tw, th, tile_alphas) = decode_png_alpha(
        &srv.get_png(&format!(
            "/cog/tiles/WebMercatorQuad/6/33/24.png?url={}&resampling=nearest",
            rgba_path.display()
        ))
        .await,
    );
    assert_eq!((tw, th), (256, 256));
    assert!(tile_alphas.contains(&128) && tile_alphas.contains(&0) && tile_alphas.contains(&255));

    let npy = srv
        .get_npy(&format!(
            "/cog/tiles/WebMercatorQuad/6/33/24.npy?url={}&resampling=nearest",
            rgba_path.display()
        ))
        .await;
    assert_eq!((npy.descr.as_str(), npy.data.len()), ("|u1", 4 * 256 * 256));
    let mask_plane = &npy.data[3 * 256 * 256..];
    assert!(mask_plane.contains(&128) && mask_plane.contains(&0) && mask_plane.contains(&255));

    let (_, _, prev_alphas) = decode_png_alpha(
        &srv.get_png(&format!(
            "/cog/preview.png?url={}&resampling=nearest",
            rgba_path.display()
        ))
        .await,
    );
    assert!(prev_alphas.contains(&128) && prev_alphas.contains(&0) && prev_alphas.contains(&255));

    let (_, _, ga_alphas) = decode_png_alpha(
        &srv.get_png(&format!(
            "/cog/preview.png?url={}&resampling=nearest",
            ga_path.display()
        ))
        .await,
    );
    assert!(ga_alphas.iter().all(|&a| a == 64));

    let stats = srv
        .get_json(&format!("/cog/statistics?url={}", rgba_path.display()))
        .await;
    assert_eq!(
        (
            stats["b1"]["count"].as_f64().unwrap(),
            stats["b1"]["mean"].as_f64().unwrap()
        ),
        (192.0, 200.0)
    );
}

#[tokio::test]
async fn rgb_scalar_nodata_masks_only_when_all_bands_match_gdal_dataset_mask() {
    let tmp = TempDir::new("rgb_nodata");
    let rgb_px: Vec<u8> = (0..16)
        .flat_map(|y| {
            (0..16).flat_map(move |x| match (y < 8, x < 8) {
                (true, true) => [0u8, 0, 0],
                (true, false) => [0u8, 120, 200],
                (false, true) => [255u8, 255, 255],
                (false, false) => [255u8, 120, 200],
            })
        })
        .collect();
    let write_rgb = |name: &str, nd: Option<&str>| -> PathBuf {
        let p = tmp.path(name);
        let mut b = GeoTiffBuilder::new(16, 16)
            .bands(3)
            .photometric(2)
            .geo_4326_xy(5.0, 42.0, 7.0 / 16.0, 6.0 / 16.0)
            .pixels_u8(&rgb_px);
        if let Some(s) = nd {
            b = b.nodata(s);
        }
        b.write(&p);
        p
    };
    let (rgb_no_nd, rgb_nd0, rgb_nd255) = (
        write_rgb("rgb_plain.tif", None),
        write_rgb("rgb_nd0.tif", Some("0")),
        write_rgb("rgb_nd255.tif", Some("255")),
    );

    let srv = TestServer::start().await;
    for (url_q, valid_px) in [
        (
            format!("url={}&nodata=0&resampling=nearest", rgb_no_nd.display()),
            [0, 120, 200, 255],
        ),
        (
            format!("url={}&resampling=nearest", rgb_nd0.display()),
            [0, 120, 200, 255],
        ),
        (
            format!("url={}&nodata=255&resampling=nearest", rgb_no_nd.display()),
            [255, 120, 200, 255],
        ),
        (
            format!("url={}&resampling=nearest", rgb_nd255.display()),
            [255, 120, 200, 255],
        ),
    ] {
        let (_, _, px) = decode_png_rgba(
            &srv.get_png(&format!("/cog/tiles/WebMercatorQuad/6/33/24.png?{url_q}"))
                .await,
        );
        assert!(
            px.contains(&valid_px) && px.contains(&[0, 0, 0, 0]),
            "{url_q}"
        );
    }
    let (_, _, prev_px) = decode_png_rgba(
        &srv.get_png(&format!(
            "/cog/preview.png?url={}&nodata=255&resampling=nearest",
            rgb_no_nd.display()
        ))
        .await,
    );
    assert!(prev_px.contains(&[255, 120, 200, 255]) && prev_px.contains(&[0, 0, 0, 0]));
}

#[tokio::test]
async fn multiband_npy_preserves_file_nodata_on_partially_valid_pixels() {
    let tmp = TempDir::new("multiband_nd");
    let pixels: Vec<f32> = (0..16)
        .flat_map(|y| {
            (0..16).flat_map(move |_| [-9999.0f32, -9999.0, if y < 8 { 154.2 } else { -9999.0 }])
        })
        .collect();
    let path = tmp.path("asym_f32_nd9999.tif");
    GeoTiffBuilder::new(16, 16)
        .bands(3)
        .geo_4326_xy(5.0, 42.0, 7.0 / 16.0, 6.0 / 16.0)
        .nodata("-9999.0")
        .pixels_f32(&pixels)
        .write(&path);

    let srv = TestServer::start().await;
    let npy = srv
        .get_npy(&format!(
            "/cog/preview.npy?url={}&resampling=nearest",
            path.display()
        ))
        .await;
    assert_eq!(
        (npy.descr.as_str(), npy.shape.as_slice()),
        ("<f4", &[4, 16, 16][..])
    );
    let vals = npy.as_f32();
    let npix = 16 * 16;
    assert_eq!(
        (
            vals[0],
            vals[npix],
            vals[3 * npix],
            vals[3 * npix + 15 * 16]
        ),
        (-9999.0, -9999.0, f32::MAX, f32::MIN)
    );
    assert!((vals[2 * npix] - 154.2).abs() < 1e-4);
}

#[tokio::test]
async fn multi_cog_and_mosaic_preserve_exact_float64_precision() {
    let tmp = TempDir::new("f64_multi");
    let (v_a, v_b) = (1_000_000_000.125f64, 1_000_000_000.375f64);
    let write_f64 = |name: &str, l: f64, r: f64| -> PathBuf {
        let p = tmp.path(name);
        let px: Vec<f64> = (0..16)
            .flat_map(|_| (0..16).map(move |x| if x < 8 { l } else { r }))
            .collect();
        GeoTiffBuilder::new(16, 16)
            .geo_4326_xy(5.0, 42.0, 7.0 / 16.0, 6.0 / 16.0)
            .pixels_f64(&px)
            .write(&p);
        p
    };
    let (cog_a, cog_b) = (
        write_f64("f64_a.tif", v_a, f64::NAN),
        write_f64("f64_b.tif", v_b, v_b),
    );
    let mosaic_path = tmp.write_json("f64_mosaic.json", &json!({"mosaicjson":"0.0.3","minzoom":0,"maxzoom":12,"bounds":[5.0,36.0,12.0,42.0],"center":[8.5,39.0,6],"quadkey_zoom":6,"tiles":{"122001":[cog_a.to_string_lossy(),cog_b.to_string_lossy()]}}));
    let stac_path = tmp.write_json(
        "stac_f64.json",
        &stac_item(
            "f64-pair",
            [5.625, 36.597889, 11.25, 40.979898],
            json!({"a": stac_asset(&cog_a), "b": stac_asset(&cog_b)}),
        ),
    );

    let srv = TestServer::start().await;
    let npix = 256 * 256;
    for (path, pix) in [
        (
            format!(
                "/cog/tiles/WebMercatorQuad/6/33/24.npy?url={}&url={}&resampling=nearest",
                cog_a.display(),
                cog_b.display()
            ),
            npix,
        ),
        (
            format!(
                "/stac/tiles/WebMercatorQuad/6/33/24.npy?url={}&assets=a&assets=b&resampling=nearest",
                stac_path.display()
            ),
            npix,
        ),
        (
            format!(
                "/stac/bbox/6.0,37.0,10.5,40.5/16x16.npy?url={}&assets=a&assets=b&resampling=nearest",
                stac_path.display()
            ),
            16 * 16,
        ),
    ] {
        let npy = srv.get_npy(&path).await;
        assert_eq!(npy.descr, "<f8");
        let vals = npy.as_f64();
        assert_eq!(vals.len(), 3 * pix);
        assert!(
            vals[..pix].contains(&v_a) && vals[pix..2 * pix].contains(&v_b),
            "{path}"
        );
    }
    let mos = srv
        .get_npy(&format!(
            "/mosaicjson/tiles/WebMercatorQuad/6/33/24.npy?url={}&resampling=nearest",
            mosaic_path.display()
        ))
        .await;
    assert_eq!(mos.descr, "<f8");
    let mos_vals = mos.as_f64();
    assert!(
        mos_vals.len() == 2 * npix
            && mos_vals[..npix].contains(&v_a)
            && mos_vals[..npix].contains(&v_b)
    );
}

#[tokio::test]
async fn return_mask_false_preserves_raw_rgb_behind_alpha_zero() {
    let tmp = TempDir::new("rmf_rgba");
    let pixels: Vec<u8> = (0..16)
        .flat_map(|y| {
            (0..16).flat_map(move |_| {
                if y < 8 {
                    [200u8, 100, 50, 0]
                } else {
                    [10, 20, 30, 255]
                }
            })
        })
        .collect();
    let path = tmp.path("rgba_collar.tif");
    GeoTiffBuilder::new(16, 16)
        .bands(4)
        .photometric(2)
        .extra_samples(2)
        .geo_4326_xy(-122.5, 38.0, 0.5 / 16.0, 0.5 / 16.0)
        .pixels_u8(&pixels)
        .write(&path);

    let srv = TestServer::start().await;
    let (_, _, ct_m, buf_m) = decode_png(
        &srv.get_png(&format!(
            "/cog/preview.png?url={}&resampling=nearest&return_mask=true",
            path.display()
        ))
        .await,
    );
    assert_eq!(
        (ct_m, &buf_m[0..4], &buf_m[12 * 16 * 4..12 * 16 * 4 + 4]),
        (6, &[0, 0, 0, 0][..], &[10, 20, 30, 255][..])
    );

    let (_, _, ct_u, buf_u) = decode_png(
        &srv.get_png(&format!(
            "/cog/preview.png?url={}&resampling=nearest&return_mask=false",
            path.display()
        ))
        .await,
    );
    assert_eq!(
        (ct_u, &buf_u[0..3], &buf_u[12 * 16 * 3..12 * 16 * 3 + 3]),
        (2, &[200, 100, 50][..], &[10, 20, 30][..])
    );
}

/// Issue #728: cloud-resistant percentiles (p10..p90, percentile_<N>, p25 vs median)
/// and floating-point IQR over a 10-scene stack, plus single-asset statistics IQR == 0.0
/// and dynamic memory budget errors naming `pixel_selection=p25`.
#[tokio::test]
async fn issue_728_mosaic_percentiles_and_iqr_end_to_end() {
    let tmp = TempDir::new("728");
    let bounds = [
        -122.6953125,
        37.71859032558816,
        -122.34375,
        37.996162679728116,
    ];
    let vals = [120u16, 9600, 1450, 9400, 140, 1550, 9800, 1500, 9200, 1400];
    let paths: Vec<String> = vals
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let p = tmp.path(&format!("s{i}.tif"));
            write_synthetic_u16_2band_4326_geotiff(
                &p,
                32,
                32,
                bounds,
                v,
                v.saturating_add(1),
                None,
            );
            p.to_string_lossy().into_owned()
        })
        .collect();
    let mj_path = tmp.write_json("m10.json", &json!({"mosaicjson":"0.0.3","minzoom":8,"maxzoom":12,"quadkey_zoom":10,"bounds":bounds,"center":[(bounds[0]+bounds[2])/2.0,(bounds[1]+bounds[3])/2.0,10],"tiles":{"0230102033":paths}}));
    let single_mj = tmp.write_json("m1.json", &json!({"mosaicjson":"0.0.3","minzoom":8,"maxzoom":12,"quadkey_zoom":10,"bounds":bounds,"center":[(bounds[0]+bounds[2])/2.0,(bounds[1]+bounds[3])/2.0,10],"tiles":{"0230102033":[paths[2]]}}));

    let srv = TestServer::with_cache(16 * 1024 * 1024).await;
    let (mp, mp1) = (mj_path.to_string_lossy(), single_mj.to_string_lossy());
    let bbox_str = format!("{},{},{},{}", bounds[0], bounds[1], bounds[2], bounds[3]);

    let b_p50 = srv
        .get_bytes(&format!(
            "/mosaicjson/bbox/{bbox_str}/32x32.npy?url={mp}&pixel_selection=p50&return_mask=false"
        ))
        .await;
    let b_med = srv.get_bytes(&format!("/mosaicjson/bbox/{bbox_str}/32x32.npy?url={mp}&pixel_selection=median&return_mask=false")).await;
    assert_eq!(
        b_p50, b_med,
        "p50 must be canonicalized identically to median"
    );

    for (ps, expected) in [
        ("p10", 138.0),
        ("p25", 1412.0),
        ("median", 1525.0),
        ("p90", 9620.0),
    ] {
        let v = srv.get_npy(&format!("/mosaicjson/bbox/{bbox_str}/32x32.npy?url={mp}&pixel_selection={ps}&return_mask=false")).await.as_f64()[0];
        assert_eq!(v, expected, "10-scene {ps}");
    }
    let iqr = srv
        .get_npy(&format!(
            "/mosaicjson/bbox/{bbox_str}/32x32.npy?url={mp}&pixel_selection=iqr&return_mask=false"
        ))
        .await;
    assert_eq!(iqr.descr, "<f4");
    assert!((iqr.as_f64()[0] - 7937.5).abs() < 1e-3);

    let tb = srv.get_bytes(&format!("/mosaicjson/tiles/WebMercatorQuad/10/163/395.f32?url={mp}&pixel_selection=percentile_25")).await;
    assert_eq!(f32::from_le_bytes(tb[..4].try_into().unwrap()), 1412.0);
    let over = srv.get_status(&format!("/mosaicjson/tiles/WebMercatorQuad/10/163/395.f32?url={mp}&pixel_selection=p25&tilesize=2048"), 400).await.text().await.unwrap();
    assert!(
        over.contains("pixel_selection=p25 exceeds memory budget (64 MiB limit)"),
        "{over:?}"
    );

    let poly = json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[bounds[0]+0.05,bounds[1]+0.05],[bounds[2]-0.05,bounds[1]+0.05],[bounds[2]-0.05,bounds[3]-0.05],[bounds[0]+0.05,bounds[3]-0.05],[bounds[0]+0.05,bounds[1]+0.05]]]}});
    assert_eq!(
        srv.post_json_ok(
            &format!("/mosaicjson/statistics?url={mp1}&pixel_selection=iqr"),
            &poly
        )
        .await["properties"]["statistics"]["b1"]["mean"]
            .as_f64()
            .unwrap(),
        0.0
    );
}

#[tokio::test]
async fn qa_bitmask_bitwise_shifts_and_in_end_to_end() {
    let tmp = TempDir::new("qa_mask");
    let bounds = [-122.5f64, 37.5, -122.0, 38.0];
    let (w, h) = (4u32, 4u32);
    let pixels: Vec<u16> = (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| {
                let sr = 10000u16 + ((y * w + x) * 100) as u16;
                let qa = match (x, y) {
                    (0 | 1, _) => 21824,
                    (2, _) => 21832,
                    (3, 0 | 1) => 21840,
                    _ => 10,
                };
                [sr, qa]
            })
        })
        .collect();
    let (sx, sy) = (
        (bounds[2] - bounds[0]) / w as f64,
        (bounds[3] - bounds[1]) / h as f64,
    );
    let path = tmp.path("qa_mix.tif");
    GeoTiffBuilder::new(w, h)
        .bands(2)
        .geo_4326_xy(bounds[0], bounds[3], sx, sy)
        .pixels_u16(&pixels)
        .write(&path);

    let srv = TestServer::start().await;
    let p = path.display();
    let (clear_lon, cloud_lon, cirr_lon, top_lat, bot_lat) = (
        bounds[0] + 0.5 * sx,
        bounds[0] + 2.5 * sx,
        bounds[0] + 3.5 * sx,
        bounds[3] - 0.5 * sy,
        bounds[3] - 3.5 * sy,
    );

    assert_eq!(srv.get_json(&format!("/cog/point/{clear_lon},{top_lat}?url={p}&expression=(b2%20%26%2024)==0;~bit(b2,3);shr(b2,8)%20%26%203;xor(b2,24);bitand(b2,24)==0")).await["values"], json!([1.0, 1.0, 1.0, 21824.0 + 24.0, 1.0]));
    assert_eq!(
        srv.get_json(&format!(
            "/cog/point/{cloud_lon},{top_lat}?url={p}&expression=~bit(b2,3);bitand(b2,24)==0"
        ))
        .await["values"],
        json!([0.0, 0.0])
    );
    assert_eq!(
        srv.get_json(&format!(
            "/cog/point/{cirr_lon},{bot_lat}?url={p}&expression=in(b2,3,8,9,10);~in(b2,3,8,9,10)"
        ))
        .await["values"],
        json!([1.0, 0.0])
    );

    let stats_json = srv.get_json(&format!("/cog/statistics?url={p}&expression=where(~bit(b2,3)%20%26%20~bit(b2,4)%20%26%20~in(b2,3,8,9,10),b1,0/0)")).await;
    let bs = stats_json.as_object().unwrap().values().next().unwrap();
    assert_eq!(
        (
            bs["valid_pixels"].as_u64().unwrap(),
            bs["masked_pixels"].as_u64().unwrap()
        ),
        (8, 8)
    );

    for expr in [
        "bitand(b2,24)",
        "xor(b1,b2)",
        "b2%3C%3C2",
        "bit(b2,3)",
        "in(b2,3,8,9,10)",
    ] {
        assert_eq!(
            srv.get_npy(&format!(
                "/cog/bbox/{},{},{},{}/4x4.npy?url={p}&expression={expr}&resampling=nearest",
                bounds[0], bounds[1], bounds[2], bounds[3]
            ))
            .await
            .descr,
            "<i4",
            "{expr}"
        );
    }
    srv.get_status(&format!("/cog/bbox/{},{},{},{}/4x4.npy?url={p}&expression=where((b2+%26+24)+%3D%3D+0,b1,0)&resampling=nearest", bounds[0], bounds[1], bounds[2], bounds[3]), 200).await;
}

#[tokio::test]
async fn issue_727_mosaic_medoid_and_quality_expr_end_to_end() {
    let tmp = TempDir::new("727");
    let bounds = [
        -122.6953125,
        37.71859032558816,
        -122.34375,
        37.996162679728116,
    ];
    let rgb_tuples: [[u16; 3]; 6] = [
        [900, 910, 920],
        [52, 152, 15],
        [50, 900, 10],
        [10, 150, 900],
        [15, 20, 15],
        [50, 152, 0],
    ];
    let rgb_paths: Vec<String> = rgb_tuples
        .iter()
        .enumerate()
        .map(|(i, &rgb)| {
            let p = tmp.path(&format!("rgb_{i}.tif"));
            GeoTiffBuilder::new(32, 32)
                .bands(3)
                .geo_4326_xy(
                    bounds[0],
                    bounds[3],
                    (bounds[2] - bounds[0]) / 32.0,
                    (bounds[3] - bounds[1]) / 32.0,
                )
                .nodata("0")
                .pixels_u16(&rgb.repeat(32 * 32))
                .write(&p);
            p.to_string_lossy().into_owned()
        })
        .collect();
    let rgb_mj = tmp.write_json("rgb_mosaic.json", &json!({"mosaicjson":"0.0.3","minzoom":8,"maxzoom":12,"quadkey_zoom":10,"bounds":bounds,"center":[(bounds[0]+bounds[2])/2.0,(bounds[1]+bounds[3])/2.0,10],"tiles":{"0230102033":rgb_paths}}));

    let ndvi_paths: Vec<String> = [(900, 900), (100, 500), (200, 250)]
        .iter()
        .enumerate()
        .map(|(i, &(r, nir))| {
            let p = tmp.path(&format!("rn_{i}.tif"));
            write_synthetic_u16_2band_4326_geotiff(&p, 32, 32, bounds, r, nir, None);
            p.to_string_lossy().into_owned()
        })
        .collect();
    let ndvi_mj = tmp.write_json("ndvi_mosaic.json", &json!({"mosaicjson":"0.0.3","minzoom":8,"maxzoom":12,"quadkey_zoom":10,"bounds":bounds,"center":[(bounds[0]+bounds[2])/2.0,(bounds[1]+bounds[3])/2.0,10],"tiles":{"0230102033":ndvi_paths}}));

    let srv = TestServer::with_cache(16 * 1024 * 1024).await;
    let (rgb_mp, ndvi_mp) = (rgb_mj.to_string_lossy(), ndvi_mj.to_string_lossy());
    let bbox_str = format!("{},{},{},{}", bounds[0], bounds[1], bounds[2], bounds[3]);

    let v_med = srv.get_npy(&format!("/mosaicjson/bbox/{bbox_str}/32x32.npy?url={rgb_mp}&pixel_selection=median&return_mask=false")).await.as_f64();
    let med_tuple = [v_med[0] as u16, v_med[1024] as u16, v_med[2048] as u16];
    let v_medoid = srv.get_npy(&format!("/mosaicjson/bbox/{bbox_str}/32x32.npy?url={rgb_mp}&pixel_selection=medoid&return_mask=false")).await.as_f64();
    let medoid_tuple = [
        v_medoid[0] as u16,
        v_medoid[1024] as u16,
        v_medoid[2048] as u16,
    ];
    assert_eq!(medoid_tuple, [52, 152, 15]);
    assert!(!rgb_tuples[..5].contains(&med_tuple) && rgb_tuples[..5].contains(&medoid_tuple));

    let tb = srv
        .get_bytes(&format!(
            "/mosaicjson/tiles/WebMercatorQuad/10/163/395.f32?url={rgb_mp}&pixel_selection=medoid"
        ))
        .await;
    let np = 256 * 256 * 4;
    assert_eq!(
        [
            f32::from_le_bytes(tb[0..4].try_into().unwrap()) as u16,
            f32::from_le_bytes(tb[np..np + 4].try_into().unwrap()) as u16,
            f32::from_le_bytes(tb[2 * np..2 * np + 4].try_into().unwrap()) as u16
        ],
        [52, 152, 15]
    );

    for q in [
        "pixel_selection=quality_high&quality_expr=(b2-b1)/(b2%2Bb1)",
        "pixel_selection=quality_low&quality_expr=b1",
    ] {
        let v = srv
            .get_npy(&format!(
                "/mosaicjson/bbox/{bbox_str}/32x32.npy?url={ndvi_mp}&{q}&return_mask=false"
            ))
            .await
            .as_f64();
        assert_eq!([v[0] as u16, v[1024] as u16], [100, 500], "{q}");
    }
    for bad in [
        format!("/mosaicjson/bbox/{bbox_str}/32x32.npy?url={ndvi_mp}&pixel_selection=quality_high"),
        format!(
            "/mosaicjson/bbox/{bbox_str}/32x32.npy?url={ndvi_mp}&pixel_selection=mean&quality_expr=b1"
        ),
        format!("/cog/info?url={}&quality_expr=b1", ndvi_paths[0]),
    ] {
        srv.get_status(&bad, 400).await;
    }
}

#[tokio::test]
async fn sar_speckle_lee_and_gamma_map_opera_rtc_and_stac_sar_rgb() {
    let tmp = TempDir::new("sar_speckle");
    let (vv_path, vh_path) = (tmp.path("synth_vv.tif"), tmp.path("synth_vh.tif"));
    let mut vv_px = Vec::with_capacity(128 * 128);
    let mut vh_px = Vec::with_capacity(128 * 128);
    for y in 0..128u32 {
        for x in 0..128u32 {
            // Deterministic zero-mean multiplicative speckle so Lee & Gamma-MAP reduce std while preserving mean.
            let h = x
                .wrapping_mul(374_761_393)
                .wrapping_add(y.wrapping_mul(668_265_263));
            let h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
            let u = ((h ^ (h >> 16)) & 0xFFFF) as f32 / 65535.0; // [0, 1]
            let speckle = 0.6 + 0.8 * u; // mean 1.0, range [0.6, 1.4]
            vv_px.push(0.15 * speckle);
            vh_px.push(0.04 * speckle);
        }
    }
    let sar_bbox = [-122.5, 37.5, -122.1, 37.9];
    GeoTiffBuilder::new(128, 128)
        .geo_4326_bbox(sar_bbox)
        .pixels_f32(&vv_px)
        .write(&vv_path);
    GeoTiffBuilder::new(128, 128)
        .geo_4326_bbox(sar_bbox)
        .pixels_f32(&vh_px)
        .write(&vh_path);
    let (vv_url, vh_url) = (
        vv_path.to_string_lossy().to_string(),
        vh_path.to_string_lossy().to_string(),
    );
    let srv = TestServer::with_cache(128 * 1024 * 1024).await;

    let info = srv.get_json(&format!("/cog/bounds?url={vv_url}")).await;
    let b = info["bounds"].as_array().unwrap();
    let (minx, miny, maxx, maxy) = (
        b[0].as_f64().unwrap(),
        b[1].as_f64().unwrap(),
        b[2].as_f64().unwrap(),
        b[3].as_f64().unwrap(),
    );
    let stac_path = tmp.write_json(
        "opera_rtc_item.json",
        &stac_item(
            "opera-rtc-s1-test",
            [minx, miny, maxx, maxy],
            json!({
                "vv": {"href": vv_url, "type": "image/tiff; application=geotiff"},
                "vh": {"href": vh_url, "type": "image/tiff; application=geotiff"}
            }),
        ),
    );

    srv.get_status(
        &format!(
            "/cog/preview.png?url={vv_url}&algorithm=lee&algorithm_params=%7B%22window%22%3A6%7D"
        ),
        400,
    )
    .await;

    let s_raw = srv.get_json(&format!("/cog/statistics?url={vv_url}")).await;
    let s_lee = srv.get_json(&format!("/cog/statistics?url={vv_url}&algorithm=lee&algorithm_params=%7B%22window%22%3A7%2C%22looks%22%3A4.0%7D")).await;
    let s_gamma = srv.get_json(&format!("/cog/statistics?url={vv_url}&algorithm=gamma_map&algorithm_params=%7B%22window%22%3A7%2C%22looks%22%3A4.0%7D")).await;
    assert!(s_lee["b1"]["std"].as_f64().unwrap() < s_raw["b1"]["std"].as_f64().unwrap());
    assert!(s_gamma["b1"]["std"].as_f64().unwrap() < s_raw["b1"]["std"].as_f64().unwrap());
    assert!(
        (s_lee["b1"]["mean"].as_f64().unwrap() - s_raw["b1"]["mean"].as_f64().unwrap()).abs()
            < 0.02
    );

    srv.get_png(&format!(
        "/cog/preview.png?url={vv_url}&algorithm=lee&expression=db&max_size=128"
    ))
    .await;
    assert_eq!(srv.get_npy(&format!("/cog/preview.npy?url={vv_url}&algorithm=gamma_map&algorithm_params=%7B%22window%22%3A5%2C%22looks%22%3A4%2C%22to_db%22%3Atrue%7D&max_size=64")).await.descr, "<f4");

    let (cx, cy, dx, dy) = (
        0.5 * (minx + maxx),
        0.5 * (miny + maxy),
        (maxx - minx) * 0.25,
        (maxy - miny) * 0.25,
    );
    srv.get_png(&format!("/stac/bbox/{},{},{},{}/64x64.png?url={}&assets=vv&assets=vh&algorithm=lee&expression=sar_rgb", cx - dx, cy - dy, cx + dx, cy + dy, stac_path.display())).await;
    assert_eq!(srv.get_npy(&format!("/stac/bbox/{},{},{},{}/64x64.npy?url={}&assets=vv&assets=vh&algorithm=lee&expression=sar_rgb", cx - dx, cy - dy, cx + dx, cy + dy, stac_path.display())).await.shape, vec![4, 64, 64]);
    let stac_stats = srv.get_json(&format!("/stac/statistics?url={}&assets=vv&assets=vh&algorithm=lee&expression=sar_rgb&max_size=128", stac_path.display())).await;
    assert!(stac_stats.get("b1").is_some() && stac_stats.get("b3").is_some());
}

#[tokio::test]
async fn lupton_rgb_highlight_preservation_and_spectral_presets() {
    let tmp = TempDir::new("lupton_spec");
    let bounds = [-122.5f64, 37.5, -122.0, 38.0];
    let write_u16_tif = |name: &str, w: u32, h: u32, nb: u16, photometric: u16, data: &[u16]| {
        let sx = (bounds[2] - bounds[0]) / f64::from(w);
        let sy = (bounds[3] - bounds[1]) / f64::from(h);
        let p = tmp.path(name);
        GeoTiffBuilder::new(w, h)
            .bands(nb)
            .bps(16)
            .photometric(photometric)
            .geo_4326_xy(bounds[0], bounds[3], sx, sy)
            .pixels_u16(data)
            .write(&p);
        p
    };

    // 1. High-dynamic-range 3-band uint16 RGB scene: dark water -> vegetation -> bright cloud glint (3:2:1).
    let (w, h) = (96u32, 64u32);
    let npix = (w * h) as usize;
    let mut hdr_rgb = Vec::with_capacity(npix * 3);
    for y in 0..h {
        let wave = ((y % 8) as u16) * 20;
        for x in 0..w {
            let (r, g, b) = if x < 32 {
                (300 + wave, 220 + wave / 2, 160 + wave / 2)
            } else if x < 64 {
                (1200 + wave * 3, 2100 + wave * 4, 900 + wave * 2)
            } else {
                (15_100, 10_100, 5_100)
            };
            hdr_rgb.extend_from_slice(&[r, g, b]);
        }
    }
    let hdr_path = write_u16_tif("hdr_rgb.tif", w, h, 3, 2, &hdr_rgb);

    // 2. 4-band uint16 scene for BSI, EVI2, MSAVI, RVI, MNDWI, NDMI, NDBI, GNDVI, NDRE, RFDI.
    let mut ms4 = Vec::with_capacity(npix * 4);
    for _y in 0..h {
        for x in 0..w {
            let px = if x < 48 {
                [4500u16, 3200, 1800, 1400]
            } else {
                [1200, 1100, 6200, 800]
            };
            ms4.extend_from_slice(&px);
        }
    }
    let ms4_path = write_u16_tif("ms4.tif", w, h, 4, 1, &ms4);
    let one_path = write_u16_tif("one.tif", 16, 16, 1, 1, &vec![500u16; 256]);

    let srv = TestServer::with_cache(64 * 1024 * 1024).await;

    // Verify /algorithms/lupton_rgb metadata + 400 validations.
    let meta = srv.get_json("/algorithms/lupton_rgb").await;
    assert_eq!(meta["outputs"]["nbands"], 3);
    assert_eq!(meta["outputs"]["dtype"], "uint8");

    for q in [
        format!(
            "/cog/preview.png?url={}&algorithm=lupton_rgb&algorithm_params=%7B%22q%22%3A-1%7D",
            hdr_path.display()
        ),
        format!(
            "/cog/preview.png?url={}&algorithm=lupton_rgb",
            one_path.display()
        ),
        format!("/cog/preview.png?url={}&expression=bsi", hdr_path.display()),
    ] {
        srv.get_status(&q, 400).await;
    }

    // Compare clipped linear rescale=0,3000 vs Lupton asinh RGB on HDR bright cloud & dark water.
    let lin = srv
        .get_npy(&format!(
            "/cog/preview.npy?url={}&bidx=1&bidx=2&bidx=3&rescale=0,3000&max_size=0&resampling=nearest",
            hdr_path.display()
        ))
        .await;
    assert!(
        lin.header.contains("'|u1'"),
        "expected uint8 npy, got {}",
        lin.header
    );
    let lup = srv
        .get_npy(&format!(
            "/cog/preview.npy?url={}&algorithm=lupton_rgb&algorithm_params=%7B%22q%22%3A8%2C%22stretch%22%3A2000%2C%22minimum%22%3A%5B100%2C100%2C100%5D%7D&max_size=0&resampling=nearest",
            hdr_path.display()
        ))
        .await;
    assert!(
        lup.header.contains("'|u1'") && lup.header.contains("(4, 64, 96)"),
        "got {}",
        lup.header
    );

    let (lin_u8, lup_u8) = (lin.as_u8(), lup.as_u8());
    let (bright_idx, dark_idx) = (32 * (w as usize) + 80, 32 * (w as usize) + 10);
    let lin_bright = [
        lin_u8[bright_idx],
        lin_u8[npix + bright_idx],
        lin_u8[2 * npix + bright_idx],
    ];
    let lup_bright = [
        lup_u8[bright_idx],
        lup_u8[npix + bright_idx],
        lup_u8[2 * npix + bright_idx],
    ];
    let lup_dark = [
        lup_u8[dark_idx],
        lup_u8[npix + dark_idx],
        lup_u8[2 * npix + dark_idx],
    ];
    assert_eq!(lin_bright, [255, 255, 255]);
    assert!(lup_bright[0] > lup_bright[1] && lup_bright[1] > lup_bright[2]);
    let rg = f32::from(lup_bright[0]) / f32::from(lup_bright[1]);
    let rb = f32::from(lup_bright[0]) / f32::from(lup_bright[2]);
    assert!(
        (rg - 1.5).abs() < 0.04,
        "R/G ratio shifted: {rg} ({lup_bright:?})"
    );
    assert!(
        (rb - 3.0).abs() < 0.08,
        "R/B ratio shifted: {rb} ({lup_bright:?})"
    );
    assert!(
        lup_dark[0] >= 12 && lup_dark[0] > lup_dark[1],
        "dark water crushed: {lup_dark:?}"
    );

    // Test Lupton + ColorFormula composition & PNG output on real Landsat C2 STAC fixture (or synthetic).
    let landsat_fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benches/fixtures/landsat_c2_stac.json");
    let landsat_stac = if landsat_fixture.exists() {
        landsat_fixture
    } else {
        let r_path = write_u16_tif("stac_red.tif", w, h, 1, 1, &vec![14_000u16; npix]);
        let g_path = write_u16_tif("stac_green.tif", w, h, 1, 1, &vec![11_000u16; npix]);
        let b_path = write_u16_tif("stac_blue.tif", w, h, 1, 1, &vec![8_500u16; npix]);
        tmp.write_json(
            "synthetic_landsat_stac.json",
            &stac_item(
                "synthetic-landsat",
                [-122.0, 46.0, -121.0, 47.0],
                serde_json::json!({
                    "red": stac_asset(&r_path),
                    "green": stac_asset(&g_path),
                    "blue": stac_asset(&b_path),
                }),
            ),
        )
    };
    let stac_lin_bytes = srv
        .get_png(&format!(
            "/stac/preview.png?url={}&assets=red&assets=green&assets=blue&rescale=7500,14500&max_size=256",
            landsat_stac.display()
        ))
        .await;
    let stac_lup_bytes = srv
        .get_png(&format!(
            "/stac/preview.png?url={}&assets=red&assets=green&assets=blue&algorithm=lupton_rgb&algorithm_params=%7B%22q%22%3A8%2C%22stretch%22%3A6500%2C%22minimum%22%3A7000%7D&color_formula=Saturation%201.15&max_size=256",
            landsat_stac.display()
        ))
        .await;
    let hdr_lin_png = srv
        .get_png(&format!(
            "/cog/preview.png?url={}&bidx=1&bidx=2&bidx=3&rescale=0,3000&max_size=256&resampling=nearest",
            hdr_path.display()
        ))
        .await;
    let hdr_lup_png = srv
        .get_png(&format!(
            "/cog/preview.png?url={}&algorithm=lupton_rgb&algorithm_params=%7B%22q%22%3A8%2C%22stretch%22%3A2000%2C%22minimum%22%3A%5B100%2C100%2C100%5D%7D&max_size=256&resampling=nearest",
            hdr_path.display()
        ))
        .await;

    // Verify Landsat STAC statistics with algorithm=lupton_rgb.
    let stac_stats_json = srv
        .get_json(&format!(
            "/stac/statistics?url={}&assets=red&assets=green&assets=blue&algorithm=lupton_rgb&algorithm_params=%7B%22q%22%3A8%2C%22stretch%22%3A6500%2C%22minimum%22%3A7000%7D&max_size=128",
            landsat_stac.display()
        ))
        .await;
    assert!(stac_stats_json.get("b1").is_some() && stac_stats_json.get("b3").is_some());

    // Verify all new SpectralExpr presets match explicit expression= to < 1e-5 on .npy.
    let cases = [
        ("mndwi", "bidx=1&bidx=2", "(b1-b2)/(b1+b2)"),
        ("Mndwi", "bidx=1&bidx=2", "(b1-b2)/(b1+b2)"),
        ("ndmi", "bidx=1&bidx=2", "(b1-b2)/(b1+b2)"),
        ("ndbi", "bidx=1&bidx=2", "(b1-b2)/(b1+b2)"),
        ("gndvi", "bidx=1&bidx=2", "(b1-b2)/(b1+b2)"),
        ("ndre", "bidx=1&bidx=2", "(b1-b2)/(b1+b2)"),
        ("rfdi", "bidx=1&bidx=2", "(b1-b2)/(b1+b2)"),
        ("EVI2", "bidx=3&bidx=2", "2.5*(b3-b2)/(b3+2.4*b2+1)"),
        (
            "msavi",
            "bidx=3&bidx=2",
            "4*(b3-b2)/(2*b3+1+sqrt((2*b3+1)*(2*b3+1)-8*(b3-b2)))",
        ),
        ("rvi", "bidx=1&bidx=2", "4*b2/(b1+b2)"),
        (
            "BSI",
            "bidx=1&bidx=2&bidx=3&bidx=4",
            "((b1+b2)-(b3+b4))/((b1+b2)+(b3+b4))",
        ),
    ];
    for (preset, bidx_q, explicit) in cases {
        let enc_exp = explicit.replace('+', "%2B");
        let p_npy = srv
            .get_npy(&format!(
                "/cog/preview.npy?url={}&{bidx_q}&expression={preset}&max_size=0&resampling=nearest",
                ms4_path.display()
            ))
            .await;
        let e_npy = srv
            .get_npy(&format!(
                "/cog/preview.npy?url={}&expression={enc_exp}&max_size=0&resampling=nearest",
                ms4_path.display()
            ))
            .await;
        assert!(
            p_npy.descr == "<f8" || p_npy.descr == "<f4",
            "unexpected descr {}",
            p_npy.descr
        );
        assert!(
            e_npy.descr == "<f8" || e_npy.descr == "<f4",
            "unexpected descr {}",
            e_npy.descr
        );
        let pv = p_npy.as_f32();
        let ev = e_npy.as_f32();
        let max_diff = pv[..npix]
            .iter()
            .zip(&ev[..npix])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "{preset} vs {explicit}: max_diff={max_diff}"
        );
    }

    // Verify OPERA RTC-S1 real COGs (or synthetic VV/VH COGs in CI) with expression=rvi & expression=rfdi.
    let vv_fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benches/fixtures/opera_rtc_s1_VV.tif");
    let vh_fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benches/fixtures/opera_rtc_s1_VH.tif");
    let (vv, vh) = if vv_fixture.exists() && vh_fixture.exists() {
        (vv_fixture, vh_fixture)
    } else {
        (
            write_u16_tif("sar_vv.tif", w, h, 1, 1, &vec![3000u16; npix]),
            write_u16_tif("sar_vh.tif", w, h, 1, 1, &vec![1000u16; npix]),
        )
    };
    let info_vv = srv
        .get_json(&format!("/cog/bounds?url={}", vv.display()))
        .await;
    let b = info_vv["bounds"].as_array().unwrap();
    let sar_bbox = [
        b[0].as_f64().unwrap(),
        b[1].as_f64().unwrap(),
        b[2].as_f64().unwrap(),
        b[3].as_f64().unwrap(),
    ];
    let sar_stac = tmp.write_json(
        "sar_stac.json",
        &stac_item(
            "opera-sar",
            sar_bbox,
            serde_json::json!({"vv": stac_asset(&vv), "vh": stac_asset(&vh)}),
        ),
    );
    let rvi_stats = srv
        .get_json(&format!(
            "/stac/statistics?url={}&assets=vv&assets=vh&expression=rvi&max_size=128",
            sar_stac.display()
        ))
        .await;
    let rfdi_stats = srv
        .get_json(&format!(
            "/stac/statistics?url={}&assets=vv&assets=vh&expression=rfdi&max_size=128",
            sar_stac.display()
        ))
        .await;
    assert!(rvi_stats["b1"]["mean"].as_f64().unwrap() > 0.0);
    assert!(rfdi_stats["b1"]["mean"].as_f64().unwrap() > 0.0);

    if let Ok(dir) = std::env::var("COGZILLA_WRITE_DEMO_DIR") {
        let out_dir = std::path::Path::new(&dir);
        std::fs::create_dir_all(out_dir).unwrap();
        let opera_rvi = srv
            .get_bytes(&format!(
                "/stac/preview.png?url={}&assets=vv&assets=vh&expression=rvi&rescale=0.68,0.78&colormap_name=viridis&max_size=256",
                sar_stac.display()
            ))
            .await;
        for (name, bytes) in [
            ("landsat_linear.png", stac_lin_bytes.as_slice()),
            ("landsat_lupton.png", stac_lup_bytes.as_slice()),
            ("opera_rvi.png", opera_rvi.as_slice()),
            ("hdr_linear.png", hdr_lin_png.as_slice()),
            ("hdr_lupton.png", hdr_lup_png.as_slice()),
        ] {
            std::fs::write(out_dir.join(name), bytes).unwrap();
        }
    }
}

#[tokio::test]
async fn stac_multi_res_pansharpening_and_strip_chunking() {
    let tmp = TempDir::new("pansharpen_726");
    let (pan_w, pan_h, ms_w, ms_h) = (128usize, 128usize, 64usize, 64usize);
    let (ox, oy) = (500_000.0f64, 4_180_000.0f64);

    let mut truth_r = vec![0.0f64; pan_w * pan_h];
    let mut truth_g = vec![0.0f64; pan_w * pan_h];
    let mut truth_b = vec![0.0f64; pan_w * pan_h];
    let mut truth_nir = vec![0.0f64; pan_w * pan_h];
    let mut pan_u16 = vec![0u16; pan_w * pan_h];

    for y in 0..pan_h {
        for x in 0..pan_w {
            let idx = y * pan_w + x;
            let coast_x = 34.0 + 10.0 * (y as f64 / 18.0).sin();
            let (mut r, mut g, mut b, mut nir) = if (x as f64) < coast_x {
                if (54..=56).contains(&y) && (14..=38).contains(&x) {
                    (19_500.0, 18_500.0, 17_000.0, 18_000.0)
                } else {
                    (2_400.0, 4_900.0, 8_400.0, 1_400.0)
                }
            } else if x < 84 {
                if y % 12 <= 2 || x % 12 <= 2 {
                    (5_500.0, 5_700.0, 6_100.0, 6_000.0)
                } else {
                    let shade = (((x / 12) * 3 + (y / 12) * 5) % 4) as f64;
                    (
                        14_000.0 + shade * 2_200.0,
                        12_800.0 + shade * 1_900.0,
                        11_500.0 + shade * 1_600.0,
                        14_500.0,
                    )
                }
            } else {
                let diag = (x as isize - (y as isize / 2 + 76)).abs();
                if diag <= 1 {
                    (20_500.0, 19_800.0, 18_800.0, 19_500.0)
                } else if (28..=46).contains(&y) && (94..=114).contains(&x) {
                    (16_500.0, 9_500.0, 7_200.0, 21_000.0)
                } else {
                    (
                        4_800.0 + ((y % 16) as f64) * 180.0,
                        11_800.0 + ((x % 16) as f64) * 220.0,
                        4_200.0,
                        25_000.0,
                    )
                }
            };
            if (72..=96).contains(&y) && (48..=76).contains(&x) && ((x + y) % 4 == 0) {
                r += 3_200.0;
                g += 3_200.0;
                b += 3_200.0;
                nir += 3_200.0;
            }
            truth_r[idx] = r;
            truth_g[idx] = g;
            truth_b[idx] = b;
            truth_nir[idx] = nir;
            pan_u16[idx] = ((r + g + b) / 3.0).round().clamp(1.0, 65_000.0) as u16;
        }
    }

    let downsample_2x = |src: &[f64]| -> Vec<u16> {
        (0..ms_h)
            .flat_map(|my| {
                (0..ms_w).map(move |mx| {
                    let s = src[my * 2 * pan_w + mx * 2]
                        + src[my * 2 * pan_w + mx * 2 + 1]
                        + src[(my * 2 + 1) * pan_w + mx * 2]
                        + src[(my * 2 + 1) * pan_w + mx * 2 + 1];
                    (s * 0.25).round().clamp(1.0, 65_000.0) as u16
                })
            })
            .collect()
    };

    let write_u16_utm = |name: &str, w: usize, h: usize, px: f64, data: &[u16]| {
        let p = tmp.path(name);
        GeoTiffBuilder::new(w as u32, h as u32)
            .bps(16)
            .sample_format(1)
            .geo_projected(32610, ox, oy, px)
            .pixels_u16(data)
            .write(&p);
        p
    };
    let red_p = write_u16_utm("red_30m.tif", ms_w, ms_h, 30.0, &downsample_2x(&truth_r));
    let green_p = write_u16_utm("green_30m.tif", ms_w, ms_h, 30.0, &downsample_2x(&truth_g));
    let blue_p = write_u16_utm("blue_30m.tif", ms_w, ms_h, 30.0, &downsample_2x(&truth_b));
    let nir_p = write_u16_utm("nir_30m.tif", ms_w, ms_h, 30.0, &downsample_2x(&truth_nir));
    let pan_p = write_u16_utm("pan_15m.tif", pan_w, pan_h, 15.0, &pan_u16);

    let engine = Arc::new(TileEngine::new(64 * 1024 * 1024));
    let pan_cog = engine
        .store
        .open_uri(&pan_p.to_string_lossy())
        .await
        .unwrap();
    let pan_crs = engine.get_or_build_crs(&pan_cog).unwrap();
    let pan_full = pan_cog.index.full_res();
    let wgs_bounds = pan_crs
        .wgs84_bounds(
            &pan_full.pixel_to_crs,
            None,
            pan_full.width,
            pan_full.height,
        )
        .to_unwrapped_bounds()
        .to_array();

    let item_p = tmp.write_json(
        "item.json",
        &stac_item(
            "pansharpen-2x-32610",
            wgs_bounds,
            serde_json::json!({
                "red": stac_asset(&red_p),
                "green": stac_asset(&green_p),
                "blue": stac_asset(&blue_p),
                "nir": stac_asset(&nir_p),
                "pan": stac_asset(&pan_p),
                "extra": stac_asset(&red_p),
            }),
        ),
    );
    let item_url = item_p.to_string_lossy().to_string();
    let srv = TestServer::with_engine(engine).await;

    // 1. Metadata endpoint & validation rejections.
    assert_eq!(
        srv.get_json("/algorithms/pansharpen").await["title"],
        "Pansharpening"
    );
    for bad_q in [
        format!(
            "/stac/preview.png?url={item_url}&assets=red&assets=green&assets=blue&algorithm=pansharpen"
        ),
        format!(
            "/stac/preview.png?url={item_url}&assets=red&assets=green&assets=blue&assets=nir&assets=pan&assets=extra&algorithm=pansharpen"
        ),
    ] {
        srv.get_status(&bad_q, 400).await;
    }
    for invalid_params in [
        r#"{"method":"invalid"}"#,
        r#"{"weights":[0,0,0]}"#,
        r#"{"weights":[1,-2,0.5]}"#,
    ] {
        let r = srv
            .get_status(
                &format!(
                    "/stac/preview.png?url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen&algorithm_params={invalid_params}"
                ),
                400,
            )
            .await;
        assert!(r.text().await.unwrap().contains("Pansharpen"));
    }
    srv.get_status(
        &format!(
            "/stac/preview.png?url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen&algorithm_params=not_json"
        ),
        422,
    )
    .await;

    // 2. Unsized preview anchors onto the 128x128 PAN grid (both /stac and /cog).
    assert_eq!(
        png_dims(
            &srv.get_png(&format!(
                "/stac/preview.png?url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen&rescale=0,25000"
            ))
            .await
        ),
        (128, 128)
    );
    assert_eq!(
        png_dims(
            &srv.get_png(&format!(
                "/cog/preview.png?url={}&url={}&url={}&url={}&algorithm=pansharpen&rescale=0,25000",
                red_p.display(),
                green_p.display(),
                blue_p.display(),
                pan_p.display(),
            ))
            .await
        ),
        (128, 128)
    );

    // 3. Spatial sharpness PSNR recovery against 15 m ground truth across brovey / ihs / weighted / vey.
    let mut truth_flat = Vec::with_capacity(3 * pan_w * pan_h);
    truth_flat.extend_from_slice(&truth_r);
    truth_flat.extend_from_slice(&truth_g);
    truth_flat.extend_from_slice(&truth_b);
    let psnr_vs_truth = |vals: &[f64]| -> f64 {
        let npix = pan_w * pan_h;
        assert_eq!(vals.len(), 4 * npix);
        assert!(
            vals[3 * npix..].iter().all(|&m| m == 65_535.0),
            "valid mask must be full"
        );
        let mse = vals[..3 * npix]
            .iter()
            .zip(&truth_flat)
            .map(|(&a, &b)| (a - b).powi(2))
            .sum::<f64>()
            / ((3 * npix) as f64);
        10.0 * ((25_000.0f64 * 25_000.0) / mse.max(1e-12)).log10()
    };

    let ms = srv
        .get_npy(&format!(
            "/stac/preview.npy?url={item_url}&assets=red&assets=green&assets=blue&width=128&height=128&resampling=bilinear"
        ))
        .await;
    assert_eq!(ms.shape, vec![4, 128, 128]);
    let psnr_coarse = psnr_vs_truth(&ms.as_f64());

    let brovey = srv
        .get_npy(&format!(
            "/stac/preview.npy?url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen"
        ))
        .await;
    assert!(
        brovey.header.contains("'<u2'"),
        "uint16 inputs should preserve <u2 .npy dtype: {}",
        brovey.header
    );
    assert_eq!(brovey.shape, vec![4, 128, 128]);
    let vals_brovey = brovey.as_f64();
    let psnr_brovey = psnr_vs_truth(&vals_brovey);

    let vals_ihs = srv
        .get_npy(&format!(
            "/stac/preview.npy?url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen&algorithm_params=%7B%22method%22:%22ihs%22%7D"
        ))
        .await
        .as_f64();
    let psnr_ihs = psnr_vs_truth(&vals_ihs);

    let vals_weighted = srv
        .get_npy(&format!(
            "/stac/preview.npy?url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen&algorithm_params=%7B%22method%22:%22weighted%22,%22weights%22:[0.34,0.33,0.33]%7D"
        ))
        .await
        .as_f64();
    let psnr_weighted = psnr_vs_truth(&vals_weighted);

    let vals_vey = srv
        .get_npy(&format!(
            "/stac/preview.npy?url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen&algorithm_params=%7B%22method%22:%22vey%22,%22weights%22:[0.34,0.33,0.33]%7D"
        ))
        .await
        .as_f64();
    assert_eq!(
        vals_weighted, vals_vey,
        "vey alias must match weighted bit-for-bit"
    );

    let vals_explicit_bilinear = srv
        .get_npy(&format!(
            "/stac/preview.npy?url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen&resampling=bilinear"
        ))
        .await
        .as_f64();
    assert_eq!(vals_brovey, vals_explicit_bilinear);

    let gain_db = psnr_brovey - psnr_coarse;
    assert!(
        psnr_brovey > 33.0,
        "brovey PSNR {psnr_brovey:.2} dB <= 33 dB"
    );
    assert!(psnr_ihs > 33.0, "ihs PSNR {psnr_ihs:.2} dB <= 33 dB");
    assert!(
        psnr_weighted > 33.0,
        "weighted PSNR {psnr_weighted:.2} dB <= 33 dB"
    );
    assert!(
        gain_db > 8.0,
        "expected >8 dB sharpness gain over bilinear MS, got {gain_db:.2} dB"
    );

    // 4. 5-band [R, G, B, NIR, PAN] with 4 weights.
    let npy_5b = srv
        .get_npy(&format!(
            "/stac/preview.npy?url={item_url}&assets=red&assets=green&assets=blue&assets=nir&assets=pan&algorithm=pansharpen&algorithm_params=%7B%22method%22:%22weighted%22,%22weights%22:[0.25,0.25,0.25,0.25]%7D"
        ))
        .await;
    assert_eq!(npy_5b.shape, vec![4, 128, 128]);
    assert!(npy_5b.as_f64().iter().any(|&v| v > 5_000.0));

    // 5. Statistics, GeoTIFF, WebMercatorQuad tile, and 600x600 strip-chunked bbox render (> 512x512).
    let stats_json = srv
        .get_json(&format!(
            "/stac/statistics?url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen"
        ))
        .await;
    for b in ["b1", "b2", "b3"] {
        assert!(stats_json[b]["mean"].as_f64().is_some());
    }

    let tif_resp = srv
        .get(&format!(
            "/stac/preview.tif?url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen"
        ))
        .await;
    assert_eq!(tif_resp.status().as_u16(), 200);
    assert!(
        tif_resp.headers()["content-type"]
            .to_str()
            .unwrap()
            .contains("image/tiff")
    );

    let (cx, cy) = (
        0.5 * (wgs_bounds[0] + wgs_bounds[2]),
        0.5 * (wgs_bounds[1] + wgs_bounds[3]),
    );
    let z = 14u32;
    let n = (1u64 << z) as f64;
    let tx = (((cx + 180.0) / 360.0) * n).floor() as u32;
    let lat_rad = cy.to_radians();
    let ty = (((1.0 - (lat_rad.tan() + 1.0 / lat_rad.cos()).ln() / std::f64::consts::PI) / 2.0) * n)
        .floor() as u32;
    assert_eq!(
        png_dims(
            &srv.get_png(&format!(
                "/stac/tiles/WebMercatorQuad/{z}/{tx}/{ty}.png?url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen&rescale=0,25000"
            ))
            .await
        ),
        (256, 256)
    );

    // Strip-chunked render (> 512x512 = 600x600 across row 256 & 512 seams)
    let bbox_str = format!(
        "{:.8},{:.8},{:.8},{:.8}",
        ox + 60.0,
        oy - 1860.0,
        ox + 1860.0,
        oy - 60.0
    );
    let npy_600 = srv
        .get_npy(&format!(
            "/stac/bbox/{bbox_str}/600x600.npy?coord_crs=EPSG:32610&dst_crs=EPSG:32610&url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen"
        ))
        .await;
    assert_eq!(npy_600.shape, vec![4, 600, 600]);
    assert!(
        npy_600.as_f64()[3 * 600 * 600..]
            .iter()
            .all(|&m| m == 65_535.0)
    );

    // HPM pansharpening: preview + strip-chunked 600x600 vs sub-strip around row 256 seam.
    let npy_hpm = srv
        .get_npy(&format!(
            "/stac/preview.npy?url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen&algorithm_params=%7B%22method%22:%22hpm%22%7D"
        ))
        .await;
    assert_eq!(npy_hpm.shape, vec![4, 128, 128]);
    assert!(
        npy_hpm.as_f64()[3 * 128 * 128..]
            .iter()
            .all(|&m| m == 65_535.0)
    );

    let npy_hpm_600 = srv
        .get_npy(&format!(
            "/stac/bbox/{bbox_str}/600x600.npy?coord_crs=EPSG:32610&dst_crs=EPSG:32610&url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen&algorithm_params=%7B%22method%22:%22hpm%22%7D"
        ))
        .await;
    assert_eq!(npy_hpm_600.shape, vec![4, 600, 600]);
    let vals_hpm_600 = npy_hpm_600.as_f64();

    let dly = 1800.0 / 600.0;
    let seam_bbox = format!(
        "{:.8},{:.8},{:.8},{:.8}",
        ox + 60.0,
        (oy - 60.0) - 288.0 * dly,
        ox + 1860.0,
        (oy - 60.0) - 224.0 * dly
    );
    let npy_seam = srv
        .get_npy(&format!(
            "/stac/bbox/{seam_bbox}/600x64.npy?coord_crs=EPSG:32610&dst_crs=EPSG:32610&url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen&algorithm_params=%7B%22method%22:%22hpm%22%7D"
        ))
        .await;
    assert_eq!(npy_seam.shape, vec![4, 64, 600]);
    let vals_seam = npy_seam.as_f64();
    for c in 0..3 {
        let p600 = &vals_hpm_600[c * 600 * 600 + 224 * 600..c * 600 * 600 + 288 * 600];
        let pseam = &vals_seam[c * 600 * 64..(c + 1) * 600 * 64];
        for (idx, (&a, &b)) in p600.iter().zip(pseam.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1.0,
                "HPM 256-row strip seam mismatch on band {c} at idx={idx} (row={}, col={}): 600x600={a} vs 600x64={b}",
                224 + idx / 600,
                idx % 600
            );
        }
    }

    if let Some(dir) = std::env::var_os("COGZILLA_WRITE_DEMO_DIR") {
        let out_dir = PathBuf::from(dir);
        std::fs::create_dir_all(&out_dir).unwrap();
        for (name, query) in [
            (
                "coarse_ms.png",
                format!(
                    "/stac/preview.png?url={item_url}&assets=red&assets=green&assets=blue&width=128&height=128&resampling=bilinear&rescale=2000,22000"
                ),
            ),
            (
                "pan.png",
                format!("/stac/preview.png?url={item_url}&assets=pan&rescale=2000,22000"),
            ),
            (
                "brovey.png",
                format!(
                    "/stac/preview.png?url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen&rescale=2000,22000"
                ),
            ),
            (
                "ihs.png",
                format!(
                    "/stac/preview.png?url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen&algorithm_params=%7B%22method%22:%22ihs%22%7D&rescale=2000,22000"
                ),
            ),
            (
                "weighted.png",
                format!(
                    "/stac/preview.png?url={item_url}&assets=red&assets=green&assets=blue&assets=pan&algorithm=pansharpen&algorithm_params=%7B%22method%22:%22weighted%22,%22weights%22:[0.34,0.33,0.33]%7D&rescale=2000,22000"
                ),
            ),
        ] {
            std::fs::write(out_dir.join(name), srv.get_bytes(&query).await).unwrap();
        }
    }
}

#[tokio::test]
async fn cog_tiles_bbox_point_support_omerc_and_krovak_5514() {
    let tmp = TempDir::new("792_cog");
    let (w, h) = (64u32, 64u32);
    let data: Vec<f32> = (0..(w * h)).map(|i| (i as f32) + 1.0).collect();

    let make_proj = |epsg: u16, name: &str, lon: f64, lat: f64| {
        let crs = cogzilla_proj::CrsModel::from_epsg(u32::from(epsg)).unwrap();
        let (cx, cy) = crs.from_lonlat_deg(lon, lat);
        let p = tmp.path(name);
        write_synthetic_f32_projected_geotiff(
            &p,
            &ProjectedGrid {
                width: w,
                height: h,
                epsg,
                origin_x: cx - 32.0 * 500.0,
                origin_y: cy + 32.0 * 500.0,
                pixel_size: 500.0,
            },
            &data,
        );
        p
    };
    let p_26931 = make_proj(26931, "alaska_26931.tif", -134.42, 58.30);
    let p_5514 = make_proj(5514, "prague_5514.tif", 14.42, 50.08);
    let srv = TestServer::with_cache(32 * 1024 * 1024).await;

    for (epsg, path, lon_c, lat_c, expected_val) in [
        (
            26931u16,
            &p_26931,
            -134.42_f64,
            58.30_f64,
            (32 * w + 32 + 1) as f32,
        ),
        (
            5514u16,
            &p_5514,
            14.42_f64,
            50.08_f64,
            (32 * w + 32 + 1) as f32,
        ),
    ] {
        let u = path.to_string_lossy();
        srv.get_status(&format!("/cog/info?url={u}"), 200).await;
        let info = srv.get_json(&format!("/cog/bounds?url={u}")).await;
        let bounds = info["bounds"].as_array().unwrap();
        assert!(bounds[0].as_f64().unwrap() < lon_c && bounds[2].as_f64().unwrap() > lon_c);
        assert!(bounds[1].as_f64().unwrap() < lat_c && bounds[3].as_f64().unwrap() > lat_c);

        let pt = srv
            .get_json(&format!("/cog/point/{lon_c},{lat_c}?url={u}"))
            .await;
        let got_pt = pt["values"][0].as_f64().unwrap() as f32;
        assert!(
            (got_pt - expected_val).abs() < 1e-3,
            "EPSG:{epsg} point got {got_pt}, expected {expected_val}"
        );

        let bbox_str = format!(
            "{:.5},{:.5},{:.5},{:.5}",
            lon_c - 0.05,
            lat_c - 0.05,
            lon_c + 0.05,
            lat_c + 0.05
        );
        let bbox_vals = srv
            .get_npy(&format!(
                "/cog/bbox/{bbox_str}/32x32.npy?url={u}&return_mask=false"
            ))
            .await
            .as_f32();
        assert_eq!(bbox_vals.len(), 32 * 32);
        assert!(bbox_vals.iter().all(|v| v.is_finite() && *v > 0.0));

        let z = 10u32;
        let n = (1u64 << z) as f64;
        let tx = (((lon_c + 180.0) / 360.0) * n).floor() as u32;
        let lr = lat_c.to_radians();
        let ty = (((1.0 - (lr.tan() + 1.0 / lr.cos()).ln() / std::f64::consts::PI) / 2.0) * n)
            .floor() as u32;
        let tile_vals = srv
            .get_npy(&format!(
                "/cog/tiles/WebMercatorQuad/{z}/{tx}/{ty}.npy?url={u}&return_mask=false"
            ))
            .await
            .as_f32();
        assert_eq!(tile_vals.len(), 256 * 256);
        assert!(tile_vals.iter().any(|v| v.is_finite() && *v > 0.0));
    }
}

#[tokio::test]
async fn complex_sar_cog_cint16_cfloat32_phase_coherence_refined_lee_and_void_501() {
    let tmp = TempDir::new("complex_sar");
    let (w, h) = (64u32, 64u32);
    let write_tiled = |name: &str, bands: u16, bps: u16, sf: u16, bytes: &[u8]| {
        let p = tmp.path(name);
        GeoTiffBuilder::new(w, h)
            .bands(bands)
            .bps(bps)
            .sample_format(sf)
            .tiled(w, h)
            .geo_4326(0.0, 3.2, 0.05)
            .pixels_bytes(bytes.to_vec())
            .write(&p);
        p
    };

    let mut cint16_bytes = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..w * h {
        cint16_bytes.extend_from_slice(&3i16.to_le_bytes());
        cint16_bytes.extend_from_slice(&4i16.to_le_bytes());
    }
    let cint16_path = write_tiled("slc_cint16.tif", 1, 32, 5, &cint16_bytes);

    let mut cf32_bytes = Vec::with_capacity((w * h * 2 * 8) as usize);
    let (cos45, sin45) = (
        std::f32::consts::FRAC_1_SQRT_2,
        std::f32::consts::FRAC_1_SQRT_2,
    );
    for _r in 0..h {
        for c in 0..w {
            let (re1, im1) = (-1.0f32, if c < w / 2 { 0.01f32 } else { -0.01f32 });
            let (re2, im2) = (re1 * cos45 - im1 * sin45, re1 * sin45 + im1 * cos45);
            for v in [re1, im1, re2, im2] {
                cf32_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let cf32_path = write_tiled("slc_cf32.tif", 2, 64, 6, &cf32_bytes);
    let void_path = write_tiled("void_sf4.tif", 1, 32, 4, &vec![0u8; (w * h * 4) as usize]);

    let srv = TestServer::with_cache(64 * 1024 * 1024).await;

    for (mode, expected) in [
        ("amplitude", 5.0f64),
        ("intensity", 25.0),
        ("real", 3.0),
        ("imag", 4.0),
    ] {
        let vals = srv
            .get_npy(&format!(
                "/cog/preview.npy?url={}&complex_mode={mode}",
                cint16_path.display()
            ))
            .await
            .as_f64();
        let center = vals[32 * 64 + 32];
        assert!(
            (center - expected).abs() < 1e-3,
            "CInt16 {mode} expected {expected}, got {center}"
        );
    }

    let rvals = srv
        .get_npy(&format!(
            "/cog/preview.npy?url={}&algorithm=refined_lee&algorithm_params=%7B%22window%22:5,%22looks%22:4%7D",
            cint16_path.display()
        ))
        .await
        .as_f64();
    assert!((rvals[32 * 64 + 32] - 25.0).abs() < 1e-2);

    let ph = srv
        .get_npy(&format!(
            "/cog/bbox/1.525,1.5,1.675,1.7/3x2.npy?coord_crs=EPSG:4326&dst_crs=EPSG:4326&url={}&complex_mode=phase&resampling=bilinear",
            cf32_path.display()
        ))
        .await;
    assert_eq!(ph.shape, vec![2, 2, 3]);
    let mid_phase = ph.as_f64()[1];
    assert!(
        mid_phase.abs() > 3.1,
        "phase branch-cut bilinear midpoint must stay near ±π, got {mid_phase}"
    );

    let png_b = srv
        .get_png(&format!(
            "/cog/preview.png?url={}&complex_mode=phase&resampling=bilinear",
            cf32_path.display()
        ))
        .await;
    assert_eq!(png_dims(&png_b), (64, 64));

    let cvals = srv
        .get_npy(&format!(
            "/cog/preview.npy?url={}&complex_mode=coherence&bidx=1,2",
            cf32_path.display()
        ))
        .await
        .as_f64();
    assert!(
        cvals[32 * 64 + 16] > 0.99,
        "correlated 2-band CFloat32 coherence expected ~1.0, got {}",
        cvals[32 * 64 + 16]
    );

    srv.get_status(
        &format!("/cog/preview.npy?url={}", void_path.display()),
        501,
    )
    .await;
}

#[tokio::test]
async fn geographic_dem_slope_bbox_and_tms_1823() {
    let tmp = TempDir::new("geo_dem_1823");
    let (w, h) = (128u32, 128u32);
    let src_bbox = [9.5, 59.5, 10.9, 60.9];
    let dx_deg = (src_bbox[2] - src_bbox[0]) / w as f64;
    let dy_deg = (src_bbox[3] - src_bbox[1]) / h as f64;
    let cos60 = 60.0_f64.to_radians().cos();

    let mut east_px = vec![0.0f32; (w * h) as usize];
    let mut north_px = vec![0.0f32; (w * h) as usize];
    for row in 0..h {
        let lat = src_bbox[3] - (row as f64 + 0.5) * dy_deg;
        for col in 0..w {
            let lon = src_bbox[0] + (col as f64 + 0.5) * dx_deg;
            let i = (row * w + col) as usize;
            east_px[i] = (0.5 * (lon - 10.0) * 111_320.0 * cos60) as f32;
            north_px[i] = (0.5 * (lat - 60.0) * 111_320.0) as f32;
        }
    }
    let east_path = tmp.path("east_60n.tif");
    let north_path = tmp.path("north_60n.tif");
    GeoTiffBuilder::new(w, h)
        .geo_4326_bbox(src_bbox)
        .pixels_f32(&east_px)
        .write(&east_path);
    GeoTiffBuilder::new(w, h)
        .geo_4326_bbox(src_bbox)
        .pixels_f32(&north_px)
        .write(&north_path);

    let srv = TestServer::with_cache(16 * 1024 * 1024).await;
    let expected = 0.5_f32.atan().to_degrees(); // 26.565°

    for (label, path) in [("east", &east_path), ("north", &north_path)] {
        let u = path.display();
        for (route_name, url, dim) in [
            (
                "bbox",
                format!(
                    "/cog/bbox/9.84375,59.765625,10.546875,60.46875/64x64.npy?url={u}&algorithm=slope&coord_crs=EPSG:4326&resampling=bilinear&return_mask=false"
                ),
                64usize,
            ),
            (
                "WorldCRS84Quad",
                format!(
                    "/cog/tiles/WorldCRS84Quad/8/270/42.npy?url={u}&algorithm=slope&resampling=bilinear&return_mask=false"
                ),
                256usize,
            ),
            (
                "WGS1984Quad",
                format!(
                    "/cog/tiles/WGS1984Quad/8/270/42.npy?url={u}&algorithm=slope&resampling=bilinear&return_mask=false"
                ),
                256usize,
            ),
        ] {
            let vals = srv.get_npy(&url).await.as_f32();
            assert_eq!(vals.len(), dim * dim, "{label}/{route_name} length");
            let mid = vals[(dim / 2) * dim + (dim / 2)];
            assert!(
                (mid - expected).abs() < 0.3,
                "{label}/{route_name}: expected ~{expected:.3}°, got {mid:.4}°"
            );
        }
    }

    // Hillshade on east-facing geographic plane at 60°N must not saturate to 0 or 255
    let hs_vals = srv
        .get_npy(&format!(
            "/cog/bbox/9.84375,59.765625,10.546875,60.46875/64x64.npy?url={}&algorithm=hillshade&coord_crs=EPSG:4326&resampling=bilinear&return_mask=false",
            east_path.display()
        ))
        .await
        .as_f32();
    let mid_hs = hs_vals[32 * 64 + 32];
    assert!(
        mid_hs > 20.0 && mid_hs < 240.0,
        "geographic hillshade at 60N should be intermediate, got {mid_hs:.2}"
    );
}

mod mosaic_selection;
