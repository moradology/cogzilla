//! Integration tests for `/pmtiles/*` cloud-native Raster & Terrain PMTiles v3 routes (#718).

mod common;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_codec::{
    AlignedF32Slab, BandData, BlockStats, DecodedBand, ImageFormatHint, TerrainEncoding,
    decode_image, decode_terrain_tile,
};
use cogzilla_kernel::jpeg_fast::encode_jpeg_rgba;
use cogzilla_kernel::png_fast::encode_filtered_png;
use cogzilla_kernel::webp_fast::encode_webp_rgba;
use cogzilla_kernel::{
    BandSource, ColormapName, OutputFormat, ResampleMode, SingleBandStyle, encode_terrain_rgb,
    encode_terrarium_rgb, render_dem_algorithm, render_terrain_tile,
};
use cogzilla_pmtiles::{Compression, PmTilesBuilder, TileType};
use cogzilla_proj::{CoordPlan, TileCoord, tile_bounds_3857};
use cogzilla_raster::DemAlgorithm;
use cogzilla_server::engine::TileEngine;
use common::{get, get_hdrs, get_ok_json, send};
use http_body_util::Full;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use hyper_util::server::conn::auto::Builder as ConnBuilder;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::RwLock;

/// Serializes `POST /admin/clear-cache` against parallel tests measuring HTTP request counts.
static CACHE_GUARD: tokio::sync::RwLock<()> = tokio::sync::RwLock::const_new(());

#[derive(Clone)]
struct MockFile {
    data: Vec<u8>,
    etag: String,
}

#[derive(Default)]
struct MockRangeStats {
    get_requests: AtomicU64,
    head_requests: AtomicU64,
    bytes_sent: AtomicU64,
    requests: tokio::sync::Mutex<Vec<(String, String, Option<(u64, u64)>)>>,
}

impl MockRangeStats {
    async fn reset(&self) {
        self.get_requests.store(0, Ordering::SeqCst);
        self.head_requests.store(0, Ordering::SeqCst);
        self.bytes_sent.store(0, Ordering::SeqCst);
        self.requests.lock().await.clear();
    }
}

struct MockHttpRangeServer {
    base_url: String,
    files: Arc<RwLock<HashMap<String, MockFile>>>,
    stats: Arc<MockRangeStats>,
}

impl MockHttpRangeServer {
    async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let files: Arc<RwLock<HashMap<String, MockFile>>> = Arc::new(RwLock::new(HashMap::new()));
        let stats = Arc::new(MockRangeStats::default());
        let (f_c, s_c) = (Arc::clone(&files), Arc::clone(&stats));

        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let (files, stats) = (Arc::clone(&f_c), Arc::clone(&s_c));
                tokio::spawn(async move {
                    let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                        let (files, stats) = (Arc::clone(&files), Arc::clone(&stats));
                        async move {
                            let method = req.method().as_str().to_string();
                            let path = req.uri().path().to_string();
                            let hdr = |k: &str| req.headers().get(k).and_then(|v| v.to_str().ok()).map(str::to_string);
                            let (range_h, if_range_h, inm_h) = (hdr("range"), hdr("if-range"), hdr("if-none-match"));
                            if req.method() == Method::HEAD {
                                stats.head_requests.fetch_add(1, Ordering::SeqCst);
                            } else {
                                stats.get_requests.fetch_add(1, Ordering::SeqCst);
                            }
                            let Some(entry) = files.read().await.get(&path).cloned() else {
                                stats.requests.lock().await.push((method, path, None));
                                return Ok::<_, std::convert::Infallible>(
                                    Response::builder().status(StatusCode::NOT_FOUND).body(Full::new(Bytes::new())).unwrap(),
                                );
                            };
                            let total = entry.data.len() as u64;
                            if req.method() == Method::GET && inm_h.as_deref().is_some_and(|v| v.trim() == entry.etag) {
                                stats.requests.lock().await.push((method, path, None));
                                return Ok(Response::builder().status(StatusCode::NOT_MODIFIED).header("etag", &entry.etag).body(Full::new(Bytes::new())).unwrap());
                            }
                            if req.method() == Method::HEAD {
                                stats.requests.lock().await.push((method, path, None));
                                return Ok(Response::builder()
                                    .status(StatusCode::OK)
                                    .header("content-length", total.to_string())
                                    .header("accept-ranges", "bytes")
                                    .header("etag", &entry.etag)
                                    .body(Full::new(Bytes::new()))
                                    .unwrap());
                            }
                            let parsed_range = range_h.as_deref().and_then(|r| {
                                let (a, b) = r.strip_prefix("bytes=")?.split_once('-')?;
                                let s = a.parse::<u64>().ok()?;
                                let e = if b.is_empty() { total.saturating_sub(1) } else { b.parse::<u64>().ok()?.min(total.saturating_sub(1)) };
                                (s <= e && s < total).then_some((s, e))
                            });
                            let mismatch = if_range_h.as_deref().is_some_and(|ir| ir.trim() != entry.etag);
                            if let Some((s, e)) = parsed_range && !mismatch {
                                stats.requests.lock().await.push((method, path, Some((s, e))));
                                let slice = Bytes::copy_from_slice(&entry.data[s as usize..=e as usize]);
                                stats.bytes_sent.fetch_add(slice.len() as u64, Ordering::SeqCst);
                                return Ok(Response::builder()
                                    .status(StatusCode::PARTIAL_CONTENT)
                                    .header("content-range", format!("bytes {s}-{e}/{total}"))
                                    .header("content-length", slice.len().to_string())
                                    .header("accept-ranges", "bytes")
                                    .header("etag", &entry.etag)
                                    .body(Full::new(slice))
                                    .unwrap());
                            }
                            stats.requests.lock().await.push((method, path, None));
                            if range_h.is_some() && !mismatch && total > 0 {
                                return Ok(Response::builder()
                                    .status(StatusCode::RANGE_NOT_SATISFIABLE)
                                    .header("content-range", format!("bytes */{total}"))
                                    .header("etag", &entry.etag)
                                    .body(Full::new(Bytes::new()))
                                    .unwrap());
                            }
                            stats.bytes_sent.fetch_add(total, Ordering::SeqCst);
                            Ok(Response::builder()
                                .status(StatusCode::OK)
                                .header("content-length", total.to_string())
                                .header("accept-ranges", "bytes")
                                .header("etag", &entry.etag)
                                .body(Full::new(Bytes::from(entry.data)))
                                .unwrap())
                        }
                    });
                    let _ = ConnBuilder::new(hyper_util::rt::TokioExecutor::new())
                        .serve_connection(TokioIo::new(stream), svc)
                        .await;
                });
            }
        });
        Self { base_url: format!("http://{addr}"), files, stats }
    }

    async fn put(&self, path: &str, data: Vec<u8>, etag: &str) -> String {
        self.files.write().await.insert(path.into(), MockFile { data, etag: etag.into() });
        format!("{}{path}", self.base_url)
    }

    async fn put_tiles(&self, path: &str, ty: TileType, meta: Option<Value>, tiles: &[(u8, u32, u32, Vec<u8>)], etag: &str) -> String {
        let mut b = PmTilesBuilder::new(ty);
        if let Some(m) = meta {
            b = b.with_metadata(m);
        }
        for (z, x, y, data) in tiles {
            b.add_tile(*z, *x, *y, data.clone()).unwrap();
        }
        self.put(path, b.build().unwrap(), etag).await
    }
}

fn test_engine() -> Arc<TileEngine> {
    Arc::new(TileEngine::with_store_and_tile_cache(
        Arc::new(cogzilla_io::CogStore::new(64 * 1024 * 1024)),
        32 * 1024 * 1024,
    ))
}

fn make_png<const C: usize>(w: u32, h: u32, color_type: u8, f: impl Fn(u32, u32) -> [u8; C]) -> Vec<u8> {
    let stride = 1 + (w as usize) * C;
    let mut raw = vec![0u8; (h as usize) * stride];
    for y in 0..h {
        let row = &mut raw[(y as usize) * stride..((y + 1) as usize) * stride];
        for x in 0..w {
            let off = 1 + (x as usize) * C;
            row[off..off + C].copy_from_slice(&f(x, y));
        }
    }
    encode_filtered_png(w, h, color_type, &raw).to_vec()
}

fn make_png_rgb(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> Vec<u8> {
    make_png(w, h, 2, f)
}

fn make_terrain_png(w: u32, h: u32, enc: TerrainEncoding, elev_fn: impl Fn(u32, u32) -> f32) -> Vec<u8> {
    make_png_rgb(w, h, |x, y| match enc {
        TerrainEncoding::Terrarium => encode_terrarium_rgb(elev_fn(x, y)),
        TerrainEncoding::TerrainRgb => encode_terrain_rgb(elev_fn(x, y)),
    })
}

fn to_rgba(img: &cogzilla_codec::DecodedImage) -> Vec<u8> {
    match img.channels {
        4 => img.pixels.clone(),
        c => img.pixels.chunks_exact(c as usize).flat_map(|p| match c {
            1 => [p[0], p[0], p[0], 255],
            2 => [p[0], p[0], p[0], p[1]],
            _ => [p[0], p[1], p[2], 255],
        }).collect(),
    }
}

fn pixel_center_lonlat(z: u8, tx: u32, ty: u32, tw: u32, th: u32, px: u32, py: u32) -> (f64, f64) {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(TileCoord { z, x: tx, y: ty });
    let mx = min_x + ((px as f64) + 0.5) / (tw as f64) * (max_x - min_x);
    let my = max_y - ((py as f64) + 0.5) / (th as f64) * (max_y - min_y);
    cogzilla_proj::mercator_to_lonlat_deg(mx, my)
}

async fn run_self_child(test_name: &str, envs: Vec<(&str, String)>) {
    let exe = std::env::current_exe().unwrap();
    let name = test_name.to_string();
    let owned: Vec<(String, String)> = envs.into_iter().map(|(k, v)| (k.into(), v)).collect();
    let out = tokio::task::spawn_blocking(move || {
        let mut cmd = std::process::Command::new(exe);
        cmd.args(["--exact", &name, "--nocapture"]);
        for (k, v) in owned {
            cmd.env(k, v);
        }
        cmd.output()
    })
    .await
    .unwrap()
    .unwrap();
    assert!(
        out.status.success(),
        "{test_name} child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[tokio::test]
async fn pmtiles_speculative_open_zero_decode_passthrough_and_reencode() {
    let _g = CACHE_GUARD.read().await;
    let srv = MockHttpRangeServer::start().await;
    let engine = test_engine();

    let png_tile = make_png_rgb(64, 64, |x, y| [(x * 3) as u8, (y * 3) as u8, 200]);
    let png_tile_2 = make_png_rgb(64, 64, |x, y| [20, (x * 2) as u8, (y * 2) as u8]);
    let mut b_png = PmTilesBuilder::new(TileType::Png)
        .with_metadata(json!({"name": "small-png-demo", "attribution": "cogzilla test"}));
    b_png.add_tile(2, 1, 1, png_tile.clone()).unwrap();
    b_png.add_tile(2, 3, 1, png_tile_2).unwrap();
    let png_archive = b_png.build().unwrap();
    assert!(png_archive.len() < 16_384, "expected small archive < 16 KiB, got {}", png_archive.len());
    let png_url = srv.put("/small_png.pmtiles", png_archive, "\"v1-png\"").await;

    let rgba_src: Vec<u8> = (0..64u32)
        .flat_map(|y| (0..64u32).flat_map(move |x| [(x * 4) as u8, (y * 4) as u8, 128, 255]))
        .collect();
    let jpg_tile = encode_jpeg_rgba(64, 64, &rgba_src, 92).to_vec();
    let jpg_url = srv.put_tiles("/small_jpg.pmtiles", TileType::Jpeg, None, &[(2, 1, 1, jpg_tile.clone())], "\"v1-jpg\"").await;
    let webp_tile = encode_webp_rgba(64, 64, &rgba_src, Some(92.0)).to_vec();
    let webp_url = srv.put_tiles("/small_webp.pmtiles", TileType::Webp, None, &[(2, 1, 1, webp_tile.clone())], "\"v1-webp\"").await;

    // 1. Cold open `/pmtiles/info` issues strictly 1 HTTP GET (speculative 0..16383).
    srv.stats.reset().await;
    let info = get_ok_json(&engine, &format!("/pmtiles/info?url={png_url}")).await;
    assert_eq!((&info["tile_type"], &info["minzoom"], &info["maxzoom"], &info["metadata"]["name"]),
        (&json!("png"), &json!(2), &json!(2), &json!("small-png-demo")));
    assert_eq!((srv.stats.get_requests.load(Ordering::SeqCst), srv.stats.head_requests.load(Ordering::SeqCst)), (1, 0));

    // 2. Warm zero-decode pass-through PNG takes strictly 1 GET and returns exact bytes.
    srv.stats.reset().await;
    let r1 = get(&engine, &format!("/pmtiles/tiles/2/1/1.png?url={png_url}")).await;
    assert_eq!((r1.status, r1.content_type()), (StatusCode::OK, Some("image/png")));
    let etag1 = r1.etag().unwrap().to_string();
    assert!(etag1.starts_with("W/\"cgz-"), "expected W/\"cgz-...\" ETag, got {etag1}");
    assert_eq!(r1.body.as_ref(), png_tile.as_slice(), "PNG pass-through must be byte-identical");
    assert_eq!(srv.stats.get_requests.load(Ordering::SeqCst), 1);

    // 3. ETag If-None-Match -> 304 Not Modified with empty body & zero upstream reads.
    srv.stats.reset().await;
    let r_304 = get_hdrs(&engine, &format!("/pmtiles/tiles/2/1/1.png?url={png_url}"), &[("If-None-Match", &etag1)]).await;
    assert_eq!(r_304.status, StatusCode::NOT_MODIFIED);
    assert!(r_304.body.is_empty());
    assert_eq!(srv.stats.get_requests.load(Ordering::SeqCst), 0);

    // 4. Explicit WebMercatorQuad + auto extension, sparse 204, OOB 404.
    let r_tms = get(&engine, &format!("/pmtiles/tiles/WebMercatorQuad/2/1/1?url={png_url}")).await;
    assert_eq!((r_tms.status, r_tms.body.as_ref()), (StatusCode::OK, png_tile.as_slice()));
    for (path, status) in [
        ("2/2/1.png", StatusCode::NO_CONTENT),
        ("1/0/0.png", StatusCode::NOT_FOUND),
        ("2/0/3.png", StatusCode::NOT_FOUND),
    ] {
        assert_eq!(get(&engine, &format!("/pmtiles/tiles/{path}?url={png_url}")).await.status, status, "{path}");
    }

    // 5. Format conversion `.webp` & `@2x` (64px * 2 = 128px) from TileType::Png.
    let r_webp = get(&engine, &format!("/pmtiles/tiles/2/1/1.webp?url={png_url}")).await;
    assert_eq!((r_webp.status, r_webp.content_type(), &r_webp.body[..4]), (StatusCode::OK, Some("image/webp"), b"RIFF".as_slice()));
    let r_2x = get(&engine, &format!("/pmtiles/tiles/2/1/1@2x.png?url={png_url}")).await;
    assert_eq!(r_2x.status, StatusCode::OK);
    let dec_2x = decode_image(&r_2x.body, ImageFormatHint::Png).unwrap();
    assert_eq!((dec_2x.width, dec_2x.height), (128, 128));

    // 6. Byte-identical JPEG and WebP zero-decode pass-through.
    for (url, ct, expected) in [(&jpg_url, "image/jpeg", &jpg_tile), (&webp_url, "image/webp", &webp_tile)] {
        let r = get(&engine, &format!("/pmtiles/tiles/2/1/1?url={url}")).await;
        assert_eq!((r.status, r.content_type(), r.body.as_ref()), (StatusCode::OK, Some(ct), expected.as_slice()));
    }

    // 7. Continuous semi-transparent alpha PNG preserved non-binary when re-encoded.
    let semi_png = make_png(64, 64, 6, |x, _| [200, 100, 50, ((x * 4) & 0xff) as u8]);
    let alpha_url = srv.put_tiles("/alpha.pmtiles", TileType::Png, None, &[(2, 1, 1, semi_png)], "\"v1-alpha\"").await;
    let r_alpha = get(&engine, &format!("/pmtiles/tiles/2/1/1.png?url={alpha_url}&tilesize=128")).await;
    assert_eq!(r_alpha.status, StatusCode::OK);
    let dec_a = decode_image(&r_alpha.body, ImageFormatHint::Png).unwrap();
    assert_eq!((dec_a.width, dec_a.height, dec_a.channels), (128, 128, 4));
    let mid_alphas = dec_a.pixels.chunks_exact(4).filter(|p| p[3] > 0 && p[3] < 255).count();
    assert!(mid_alphas > 100, "expected preserved continuous semi-transparent alpha pixels, got {mid_alphas}");
}

#[tokio::test]
async fn pmtiles_leaf_directories_and_all_compressions() {
    let _g = CACHE_GUARD.read().await;
    let srv = MockHttpRangeServer::start().await;
    let engine = test_engine();

    for (name, comp) in [("gzip", Compression::Gzip), ("brotli", Compression::Brotli), ("zstd", Compression::Zstd)] {
        let mut builder = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(comp)
            .with_tile_compression(comp)
            .with_max_root_bytes(64)
            .with_deduplicate(false);

        let (mut expected_a, mut expected_b, mut count) = (Vec::new(), Vec::new(), 0u32);
        'outer: for ty in 4..19u32 {
            for tx in 4..19u32 {
                if count >= 220 {
                    break 'outer;
                }
                let png = make_png_rgb(16, 16, |px, py| [(tx * 11 + px) as u8, (ty * 13 + py) as u8, (count & 0xff) as u8]);
                if count == 10 { expected_a = png.clone(); } else if count == 11 { expected_b = png.clone(); }
                builder.add_tile(5, tx, ty, png).unwrap();
                count += 1;
            }
        }
        let url = srv.put(&format!("/leaf_{name}.pmtiles"), builder.build().unwrap(), &format!("\"v1-{name}\"")).await;

        srv.stats.reset().await;
        let _ = get_ok_json(&engine, &format!("/pmtiles/info?url={url}")).await;
        assert!(srv.stats.get_requests.load(Ordering::SeqCst) <= 2, "cold open on {name} leaf archive exceeded 2 GETs");

        srv.stats.reset().await;
        let r1 = get(&engine, &format!("/pmtiles/tiles/5/14/4.png?url={url}")).await;
        assert_eq!((r1.status, r1.body.as_ref()), (StatusCode::OK, expected_a.as_slice()));
        assert!(srv.stats.get_requests.load(Ordering::SeqCst) <= 2, "cold leaf tile GET exceeded 2 for {name}");

        srv.stats.reset().await;
        let r2 = get(&engine, &format!("/pmtiles/tiles/5/15/4.png?url={url}")).await;
        assert_eq!((r2.status, r2.body.as_ref()), (StatusCode::OK, expected_b.as_slice()));
        assert_eq!(srv.stats.get_requests.load(Ordering::SeqCst), 1, "warm leaf dir lookup for {name} must take 1 GET");
    }
}

#[tokio::test]
async fn pmtiles_mvt_serving_compression_tilejson_and_error_status_table() {
    let _g = CACHE_GUARD.read().await;
    let srv = MockHttpRangeServer::start().await;
    let engine = test_engine();

    let mut layer = cogzilla_raster::MvtLayer::new("roads", 4096);
    for i in 0..40 {
        let y = 100.0 + (i as f64) * 90.0;
        layer.add_lines_clipped(
            Some((i + 1) as u64),
            &[vec![[50.0, y], [1200.0, y + 30.0], [3500.0, y + 10.0]]],
            64,
            &[
                ("class", cogzilla_raster::MvtValue::String("primary".into())),
                ("lanes", cogzilla_raster::MvtValue::Int(2 + (i % 3))),
            ],
        );
    }
    let mvt_payload = cogzilla_raster::encode_mvt_tile(&[layer]);
    assert!(mvt_payload.len() >= 500);
    let vector_layers = json!([{"id": "roads", "fields": {"class": "String", "lanes": "Number"}, "minzoom": 0, "maxzoom": 2}]);

    for (idx, comp) in [Compression::None, Compression::Gzip, Compression::Brotli, Compression::Zstd].into_iter().enumerate() {
        let mut b_mvt = PmTilesBuilder::new(TileType::Mvt)
            .with_tile_compression(comp)
            .with_metadata(json!({"name": format!("vec-{idx}"), "format": "pbf", "vector_layers": vector_layers}));
        b_mvt.add_tile(1, 0, 0, mvt_payload.clone()).unwrap();
        b_mvt.add_tile(1, 1, 1, mvt_payload.clone()).unwrap();
        let mvt_url = srv.put(&format!("/vector_{idx}.pmtiles"), b_mvt.build().unwrap(), &format!("\"mvt-{idx}\"")).await;

        let info = get_ok_json(&engine, &format!("/pmtiles/info?url={mvt_url}")).await;
        assert_eq!((&info["tile_type"], &info["vector_layers"]), (&json!("mvt"), &vector_layers));
        assert_eq!(get_ok_json(&engine, &format!("/pmtiles/info.geojson?url={mvt_url}")).await["properties"]["vector_layers"], vector_layers);
        let tj = get_ok_json(&engine, &format!("/pmtiles/tilejson.json?url={mvt_url}")).await;
        assert_eq!(tj["vector_layers"], vector_layers);
        assert!(tj["tiles"][0].as_str().unwrap().contains("/pmtiles/tiles/WebMercatorQuad/{z}/{x}/{y}.mvt"));

        for tile_path in [
            format!("/pmtiles/tiles/1/0/0.mvt?url={mvt_url}"),
            format!("/pmtiles/tiles/1/0/0.pbf?url={mvt_url}"),
            format!("/pmtiles/tiles/WebMercatorQuad/1/0/0.mvt?url={mvt_url}"),
            format!("/pmtiles/tiles/1/0/0?url={mvt_url}"),
        ] {
            let r_id = get_hdrs(&engine, &tile_path, &[("Accept-Encoding", "identity")]).await;
            assert_eq!((r_id.status, r_id.content_type(), r_id.header("content-encoding"), r_id.body.as_ref()),
                (StatusCode::OK, Some("application/vnd.mapbox-vector-tile"), None, mvt_payload.as_slice()));

            let r_gz = get_hdrs(&engine, &tile_path, &[("Accept-Encoding", "gzip")]).await;
            assert_eq!((r_gz.status, r_gz.header("content-encoding")), (StatusCode::OK, Some("gzip")));
            assert_eq!(cogzilla_codec::decompress_gzip_limited(&r_gz.body, 1024 * 1024).unwrap(), mvt_payload);

            let r_br = get_hdrs(&engine, &tile_path, &[("Accept-Encoding", "br")]).await;
            assert_eq!((r_br.status, r_br.header("content-encoding")), (StatusCode::OK, Some("br")));
            assert_eq!(cogzilla_codec::decompress_brotli_limited(&r_br.body, 1024 * 1024).unwrap(), mvt_payload);
        }

        let etag = get(&engine, &format!("/pmtiles/tiles/1/0/0.mvt?url={mvt_url}")).await.etag().unwrap().to_string();
        assert_eq!(get_hdrs(&engine, &format!("/pmtiles/tiles/1/0/0.mvt?url={mvt_url}"), &[("If-None-Match", &etag)]).await.status, StatusCode::NOT_MODIFIED);
        assert_eq!(get(&engine, &format!("/pmtiles/tiles/1/1/0.mvt?url={mvt_url}")).await.status, StatusCode::NO_CONTENT);
        assert_eq!(get(&engine, &format!("/pmtiles/tiles/5/0/0.mvt?url={mvt_url}")).await.status, StatusCode::NOT_FOUND);

        for bad in [
            format!("/pmtiles/point/0,0?url={mvt_url}"),
            format!("/pmtiles/tiles/1/0/0.mvt?url={mvt_url}&algorithm=hillshade"),
            format!("/pmtiles/tiles/1/0/0.png?url={mvt_url}"),
            format!("/pmtiles/tiles/1/0/0.mvt?url={mvt_url}&rescale=0,100"),
            format!("/pmtiles/tiles/1/0/0.mvt?url={mvt_url}&tilesize=512"),
        ] {
            assert_eq!(get(&engine, &bad).await.status, StatusCode::BAD_REQUEST, "expected 400 for {bad}");
        }
    }

    let png = make_png_rgb(16, 16, |_, _| [10, 20, 30]);
    let nt_url = srv.put_tiles("/non_terrain.pmtiles", TileType::Png, None, &[(1, 0, 0, png)], "\"nt1\"").await;
    for (method, uri, status) in [
        ("GET", "/pmtiles/info".to_string(), StatusCode::BAD_REQUEST),
        ("GET", format!("/pmtiles/info?url={nt_url}&terrain_encoding=bogus"), StatusCode::BAD_REQUEST),
        ("GET", format!("/pmtiles/tiles/1/0/0.png?url={nt_url}&algorithm=hillshade"), StatusCode::BAD_REQUEST),
        ("GET", format!("/pmtiles/point/-45,45?url={nt_url}"), StatusCode::BAD_REQUEST),
        ("POST", format!("/pmtiles/info?url={nt_url}"), StatusCode::METHOD_NOT_ALLOWED),
        ("GET", format!("/pmtiles/WorldCRS84Quad/tilejson.json?url={nt_url}"), StatusCode::BAD_REQUEST),
    ] {
        assert_eq!(send(&engine, method, &uri, &[], None).await.status, status, "{method} {uri}");
    }
}

#[tokio::test]
async fn pmtiles_terrain_3x3_halo_seamless_algorithms_and_point_query() {
    let _g = CACHE_GUARD.read().await;
    let srv = MockHttpRangeServer::start().await;
    let engine = test_engine();

    let (z, base_tx, base_ty, tw) = (10u8, 163u32, 395u32, 256u32);
    let elev_at = |gx: u32, gy: u32| -> f32 {
        let (dx, dy) = ((gx as f64) - 256.0, (gy as f64) - 256.0);
        let peak = 3200.0 * (-(dx * dx + dy * dy) / (2.0 * 95.0 * 95.0)).exp();
        let ridge = 450.0 * ((gx as f64) * 0.035).sin() * ((gy as f64) * 0.025).cos();
        (800.0 + peak + ridge) as f32
    };

    for (name, enc, enc_meta) in [("terrarium", TerrainEncoding::Terrarium, "terrarium"), ("terrainrgb", TerrainEncoding::TerrainRgb, "terrainrgb")] {
        let mut builder = PmTilesBuilder::new(TileType::Png)
            .with_metadata(json!({"name": format!("synthetic-dem-{name}"), "encoding": enc_meta}));
        let mut mono = vec![0.0f32; 512 * 512];
        let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);

        for qy in 0..2u32 {
            for qx in 0..2u32 {
                let png = make_terrain_png(tw, tw, enc, |lx, ly| elev_at(qx * tw + lx, qy * tw + ly));
                let (_, _, dec_band) = decode_terrain_tile(&png, ImageFormatHint::Png, enc).unwrap();
                for ly in 0..tw {
                    for lx in 0..tw {
                        let v = dec_band.data.get_f32((ly * tw + lx) as usize);
                        min_v = min_v.min(v);
                        max_v = max_v.max(v);
                        mono[((qy * tw + ly) * 512 + (qx * tw + lx)) as usize] = v;
                    }
                }
                builder.add_tile(z, base_tx + qx, base_ty + qy, png).unwrap();
            }
        }
        let url = srv.put(&format!("/dem_{name}.pmtiles"), builder.build().unwrap(), &format!("\"dem-{name}\"")).await;

        let mut slab = AlignedF32Slab::new_uninit(512 * 512);
        slab.as_mut_slice().copy_from_slice(&mono);
        let mono_band = DecodedBand {
            width: 512, height: 512, data: BandData::F32(slab),
            stats: BlockStats { all_nodata: false, no_nodata: true, min: min_v, max: max_v },
        };
        let mono_refs = [Some(&mono_band)];
        let mono_src = BandSource::new(512, 512, 512, 512, 0, 0, 1, 1, &mono_refs);
        let (min_x, _, max_x, _) = tile_bounds_3857(TileCoord { z, x: base_tx, y: base_ty });
        let pixel_size_m = ((max_x - min_x) / 256.0) as f32;

        for (qx, qy) in [(0u32, 0u32), (1u32, 1u32)] {
            let (tx, ty) = (base_tx + qx, base_ty + qy);
            let u: [f32; 256] = std::array::from_fn(|i| (qx * 256 + i as u32) as f32);
            let v: [f32; 256] = std::array::from_fn(|i| (qy * 256 + i as u32) as f32);
            let plan = CoordPlan::<256>::Separable1D {
                u: Box::new(u), v: Box::new(v),
                src_min_col: (qx * 256) as i32, src_max_col: (qx * 256 + 255) as i32,
                src_min_row: (qy * 256) as i32, src_max_row: (qy * 256 + 255) as i32,
                all_in_bounds: true,
            };

            for (qs, alg, (r0, r1), cmap) in [
                ("algorithm=hillshade&azimuth=315&altitude=45&z_factor=1.5", DemAlgorithm::Hillshade { azimuth_deg: 315.0, altitude_deg: 45.0, z_factor: 1.5 }, (0.0, 255.0), ColormapName::Grayscale),
                ("algorithm=slope&z_factor=1.2&rescale=0,60&colormap_name=inferno", DemAlgorithm::Slope { z_factor: 1.2 }, (0.0, 60.0), ColormapName::Inferno),
                ("algorithm=aspect&colormap_name=viridis", DemAlgorithm::Aspect, (0.0, 360.0), ColormapName::Viridis),
                ("algorithm=contours&algorithm_params=%7B%22increment%22%3A100%2C%22thickness%22%3A2%2C%22minz%22%3A500%2C%22maxz%22%3A4500%7D", DemAlgorithm::Contours { increment: 100.0, thickness: 2, minz: 500.0, maxz: 4500.0 }, (0.0, 255.0), ColormapName::Grayscale),
            ] {
                let uri = format!("/pmtiles/tiles/{z}/{tx}/{ty}.png?url={url}&{qs}");
                let resp = get(&engine, &uri).await;
                assert_eq!(resp.status, StatusCode::OK, "failed {uri}");
                let got = decode_image(&resp.body, ImageFormatHint::Png).unwrap();
                let style = SingleBandStyle { rescale_min: r0, rescale_max: r1, colormap: cmap, resample: ResampleMode::Nearest, format: OutputFormat::Png };
                let ref_bytes = if matches!(alg, DemAlgorithm::Contours { .. }) {
                    render_terrain_tile::<256>(&plan, &mono_src, alg, ResampleMode::Nearest, OutputFormat::Png)
                } else {
                    render_dem_algorithm::<256>(&plan, &mono_src, alg, pixel_size_m, &style)
                };
                let expected = decode_image(&ref_bytes, ImageFormatHint::Png).unwrap();
                let max_abs = to_rgba(&got).iter().zip(to_rgba(&expected).iter())
                    .map(|(&g, &e)| (i32::from(g) - i32::from(e)).abs()).max().unwrap_or(0);
                assert!(max_abs <= 1, "DEM border/halo parity mismatch for {name} {qs} tile ({qx},{qy}): max_abs={max_abs}");
            }

            for h_qs in [
                "algorithm=svf&radius=16&directions=8&resampling=nearest",
                "algorithm=shadows&azimuth=315&altitude=25&radius=16&resampling=nearest",
                "algorithm=shaded_relief&cast_shadows=true&ambient_svf=0.4&shadow_radius=16&resampling=nearest",
            ] {
                let r = get(&engine, &format!("/pmtiles/tiles/{z}/{tx}/{ty}.png?url={url}&{h_qs}")).await;
                assert_eq!((r.status, &r.body[0..4]), (StatusCode::OK, b"\x89PNG".as_slice()), "{h_qs}");
            }
        }

        let (pt_lon, pt_lat) = pixel_center_lonlat(z, base_tx, base_ty, tw, tw, 255, 255);
        let pt_json = get_ok_json(&engine, &format!("/pmtiles/point/{pt_lon:.6},{pt_lat:.6}?url={url}")).await;
        let got_elev = pt_json["values"][0].as_f64().unwrap() as f32;
        assert!((got_elev - elev_at(255, 255)).abs() < 0.25, "{name} point elev {got_elev}");

        for (ext, magic) in [("tif", b"II\x2a\x00".as_slice()), ("npy", b"\x93NUMPY".as_slice())] {
            let r = get(&engine, &format!("/pmtiles/tiles/{z}/{base_tx}/{base_ty}.{ext}?url={url}")).await;
            assert_eq!((r.status, &r.body[..magic.len()]), (StatusCode::OK, magic));
        }
    }

    // Runtime `?terrain_encoding=terrarium` override on an unannotated PMTiles archive.
    let t = make_terrain_png(256, 256, TerrainEncoding::Terrarium, |x, y| 500.0 + (x + y) as f32);
    let u_url = srv.put_tiles("/unannotated.pmtiles", TileType::Png, Some(json!({"name": "no-enc-tag"})), &[(10, 163, 395, t)], "\"unann1\"").await;
    let (lp_lon, lp_lat) = pixel_center_lonlat(10, 163, 395, 256, 256, 10, 20);
    let pt_ov = get_ok_json(&engine, &format!("/pmtiles/point/{lp_lon:.6},{lp_lat:.6}?url={u_url}&terrain_encoding=terrarium")).await;
    assert!((pt_ov["values"][0].as_f64().unwrap() as f32 - 530.0).abs() < 0.05);
}

#[tokio::test]
async fn pmtiles_metadata_wmts_tilejson_map_html_and_validator_swap() {
    let _g = CACHE_GUARD.read().await;
    let srv = MockHttpRangeServer::start().await;
    let engine = test_engine();

    let v1_png = make_png_rgb(64, 64, |_, _| [10, 20, 30]);
    let url = srv.put_tiles(
        "/swap.pmtiles", TileType::Png,
        Some(json!({"name": "meta-test", "encoding": "terrarium"})),
        &[(4, 3, 5, v1_png.clone()), (4, 3, 7, v1_png.clone())],
        "\"v1-swap\"",
    ).await;

    assert_eq!(get_ok_json(&engine, &format!("/pmtiles/info.geojson?url={url}")).await["type"], "Feature");
    assert_eq!(get_ok_json(&engine, &format!("/pmtiles/bounds?url={url}")).await["bounds"].as_array().unwrap().len(), 4);
    let tj = get_ok_json(&engine, &format!("/pmtiles/tilejson.json?url={url}&algorithm=hillshade&azimuth=300")).await;
    let tmpl = tj["tiles"][0].as_str().unwrap();
    assert!(tmpl.contains("/pmtiles/tiles/WebMercatorQuad/{z}/{x}/{y}") && tmpl.contains("algorithm=hillshade") && tmpl.contains("azimuth=300"));

    for (uri, needle) in [
        (format!("/pmtiles/WebMercatorQuad/WMTSCapabilities.xml?url={url}"), "<Capabilities"),
        (format!("/pmtiles/map.html?url={url}"), "<!DOCTYPE html"),
    ] {
        let r = get(&engine, &uri).await;
        assert_eq!(r.status, StatusCode::OK);
        assert!(String::from_utf8_lossy(&r.body).contains(needle));
    }

    let r_v1 = get(&engine, &format!("/pmtiles/tiles/4/3/5.png?url={url}")).await;
    assert_eq!((r_v1.status, r_v1.body.as_ref()), (StatusCode::OK, v1_png.as_slice()));

    // Mutate upstream archive ETag & payload mid-flight; validator swap reloads v2 bytes.
    let v2_png = make_png_rgb(64, 64, |_, _| [200, 150, 100]);
    srv.put_tiles(
        "/swap.pmtiles", TileType::Png,
        Some(json!({"name": "meta-test-v2", "encoding": "terrarium"})),
        &[(4, 3, 5, v2_png.clone()), (4, 3, 6, v2_png.clone()), (4, 3, 7, v2_png.clone())],
        "\"v2-swap\"",
    ).await;
    for y in [7, 5] {
        let r = get(&engine, &format!("/pmtiles/tiles/4/3/{y}.png?url={url}")).await;
        assert_eq!((r.status, r.body.as_ref()), (StatusCode::OK, v2_png.as_slice()));
    }

    let stats = get_ok_json(&engine, "/stats").await;
    assert!(stats["pmtiles"]["archives_opened"].as_u64().unwrap() >= 1);
    assert!(stats["pmtiles"]["tiles_fetched"].as_u64().unwrap() >= 1);
}

#[tokio::test]
async fn pmtiles_admin_clear_cache_evicts_all_pmtiles_caches() {
    let _g = CACHE_GUARD.write().await;
    let srv = MockHttpRangeServer::start().await;
    let engine = test_engine();

    let png = make_png_rgb(32, 32, |_, _| [77, 88, 99]);
    let url = srv.put_tiles("/clear_me.pmtiles", TileType::Png, None, &[(2, 1, 1, png.clone())], "\"c1\"").await;
    assert_eq!(get(&engine, &format!("/pmtiles/tiles/2/1/1.png?url={url}")).await.status, StatusCode::OK);
    srv.stats.reset().await;
    assert_eq!(send(&engine, "POST", "/admin/clear-cache", &[], None).await.status, StatusCode::OK);

    let r2 = get(&engine, &format!("/pmtiles/tiles/2/1/1.png?url={url}")).await;
    assert_eq!((r2.status, r2.body.as_ref()), (StatusCode::OK, png.as_slice()));
    assert!(srv.stats.get_requests.load(Ordering::SeqCst) >= 2);
}

#[tokio::test]
async fn pmtiles_enforces_allowed_url_prefixes_403() {
    if std::env::var_os("COGZILLA_PMTILES_ALLOWLIST_CHILD").is_none() {
        let srv = MockHttpRangeServer::start().await;
        let png = make_png_rgb(32, 32, |_, _| [10, 20, 30]);
        let allowed_u = srv.put_tiles("/allowed/ok.pmtiles", TileType::Png, None, &[(2, 1, 1, png.clone())], "\"a1\"").await;
        let blocked_u = srv.put_tiles("/blocked/nope.pmtiles", TileType::Png, None, &[(2, 1, 1, png)], "\"b1\"").await;
        run_self_child(
            "pmtiles_enforces_allowed_url_prefixes_403",
            vec![
                ("COGZILLA_PMTILES_ALLOWLIST_CHILD", "1".into()),
                ("COGZILLA_ALLOWED_URL_PREFIXES", format!("{}/allowed/", srv.base_url)),
                ("COGZILLA_PMTILES_ALLOWED_URL", allowed_u),
                ("COGZILLA_PMTILES_BLOCKED_URL", blocked_u),
            ],
        )
        .await;
        return;
    }

    let engine = test_engine();
    let allowed_url = std::env::var("COGZILLA_PMTILES_ALLOWED_URL").unwrap();
    let blocked_url = std::env::var("COGZILLA_PMTILES_BLOCKED_URL").unwrap();
    for forbidden in ["https://evil.example.invalid/secret.pmtiles", "/etc/passwd", blocked_url.as_str()] {
        assert_eq!(get(&engine, &format!("/pmtiles/info?url={forbidden}")).await.status, StatusCode::FORBIDDEN, "{forbidden}");
    }
    assert_eq!(get(&engine, &format!("/pmtiles/info?url={allowed_url}")).await.status, StatusCode::OK);
}

#[tokio::test]
async fn pmtiles_ttl_zero_revalidation_invalidates_changed_remote_archive() {
    if std::env::var_os("COGZILLA_PMTILES_TTL_CHILD").is_none() {
        run_self_child(
            "pmtiles_ttl_zero_revalidation_invalidates_changed_remote_archive",
            vec![("COGZILLA_PMTILES_TTL_CHILD", "1".into()), ("COGZILLA_CACHE_TTL_SECS", "0".into())],
        )
        .await;
        return;
    }

    let srv = MockHttpRangeServer::start().await;
    let engine = test_engine();
    let v1 = make_png_rgb(32, 32, |_, _| [1, 2, 3]);
    let url = srv.put_tiles("/ttl.pmtiles", TileType::Png, None, &[(2, 1, 1, v1.clone())], "\"t1\"").await;
    let r1 = get(&engine, &format!("/pmtiles/tiles/2/1/1.png?url={url}")).await;
    assert_eq!((r1.status, r1.body.as_ref()), (StatusCode::OK, v1.as_slice()));

    srv.stats.reset().await;
    let v2 = make_png_rgb(32, 32, |_, _| [200, 210, 220]);
    srv.put_tiles("/ttl.pmtiles", TileType::Png, None, &[(2, 1, 1, v2.clone())], "\"t2\"").await;
    let r2 = get(&engine, &format!("/pmtiles/tiles/2/1/1.png?url={url}")).await;
    assert_eq!((r2.status, r2.body.as_ref()), (StatusCode::OK, v2.as_slice()));
    let reqs = srv.stats.requests.lock().await;
    assert!(reqs.iter().any(|(m, _, r)| m == "GET" && *r == Some((0, 0))), "TTL=0 must send Range: bytes=0-0 GET, got {reqs:?}");
}
