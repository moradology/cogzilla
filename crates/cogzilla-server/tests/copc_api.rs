//! End-to-end HTTP integration tests for `/copc/*` cloud-native COPC v1.0 LiDAR serving (#779).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use cogzilla_codec::{ImageFormatHint, decode_image};
use cogzilla_copc::{CopcBuilder, RawCopcPoint, VoxelKey};
use cogzilla_proj::CrsModel;
use cogzilla_proj::mercator::lonlat_deg_to_mercator;
use cogzilla_server::engine::TileEngine;
use cogzilla_server::http::handle_request;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, StatusCode};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::RwLock;

static CACHE_GUARD: tokio::sync::RwLock<()> = tokio::sync::RwLock::const_new(());

const USGS_FTUS_WKT: &str = r#"COMPD_CS["NAD83(2011) / UTM zone 10N + NAVD88 height (ftUS)",PROJCS["NAD83(2011) / UTM zone 10N",GEOGCS["NAD83(2011)",DATUM["NAD83_National_Spatial_Reference_System_2011",SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-123],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1],AUTHORITY["EPSG","6339"]],VERT_CS["NAVD88 height (ftUS)",VERT_DATUM["North American Vertical Datum 1988",2005],UNIT["US survey foot",0.3048006096012192,AUTHORITY["EPSG","9003"]],AXIS["Gravity-related height",UP],AUTHORITY["EPSG","6360"]]]"#;

#[derive(Clone)]
struct MockFile {
    data: Vec<u8>,
    etag: String,
}

#[derive(Default)]
struct MockRangeStats {
    get_requests: AtomicU64,
    ranges: tokio::sync::Mutex<Vec<(u64, u64)>>,
}

impl MockRangeStats {
    async fn reset(&self) {
        self.get_requests.store(0, Ordering::SeqCst);
        self.ranges.lock().await.clear();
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

        let f_clone = Arc::clone(&files);
        let s_clone = Arc::clone(&stats);
        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let files = Arc::clone(&f_clone);
                let stats = Arc::clone(&s_clone);
                tokio::spawn(async move {
                    let mut pending = Vec::new();
                    loop {
                        let end = loop {
                            if let Some(at) = pending.windows(4).position(|w| w == b"\r\n\r\n") {
                                break at + 4;
                            }
                            let mut chunk = [0u8; 4096];
                            match stream.read(&mut chunk).await {
                                Ok(n) if n > 0 => pending.extend_from_slice(&chunk[..n]),
                                _ => return,
                            }
                        };
                        let head = String::from_utf8_lossy(&pending[..end]).into_owned();
                        pending.drain(..end);

                        let mut lines = head.lines();
                        let req_line = lines.next().unwrap_or("");
                        let mut parts = req_line.split_whitespace();
                        let method = parts.next().unwrap_or("GET").to_string();
                        let raw_path = parts.next().unwrap_or("/");
                        let path = raw_path.split('?').next().unwrap_or("/").to_string();

                        let mut range_hdr: Option<String> = None;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("range")
                            {
                                range_hdr = Some(v.trim().to_string());
                            }
                        }

                        let file_opt = files.read().await.get(&path).cloned();
                        let Some(file) = file_opt else {
                            let _ = stream
                                .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")
                                .await;
                            continue;
                        };
                        let total = file.data.len() as u64;

                        if method == "HEAD" {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nETag: \"{}\"\r\nAccept-Ranges: bytes\r\n\r\n",
                                file.etag
                            );
                            let _ = stream.write_all(hdr.as_bytes()).await;
                            continue;
                        }

                        stats.get_requests.fetch_add(1, Ordering::SeqCst);
                        if let Some(ref rh) = range_hdr
                            && let Some(spec) = rh.strip_prefix("bytes=")
                            && let Some((s_str, e_str)) = spec.split_once('-')
                        {
                            let s = s_str.parse::<u64>().unwrap_or(0);
                            let e = e_str
                                .parse::<u64>()
                                .unwrap_or(total.saturating_sub(1))
                                .min(total.saturating_sub(1));
                            stats.ranges.lock().await.push((s, e));
                            let slice = &file.data[s as usize..=e as usize];
                            let hdr = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {s}-{e}/{total}\r\nETag: \"{}\"\r\nAccept-Ranges: bytes\r\n\r\n",
                                slice.len(),
                                file.etag
                            );
                            let _ = stream.write_all(hdr.as_bytes()).await;
                            let _ = stream.write_all(slice).await;
                        } else {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nETag: \"{}\"\r\nAccept-Ranges: bytes\r\n\r\n",
                                file.etag
                            );
                            let _ = stream.write_all(hdr.as_bytes()).await;
                            let _ = stream.write_all(&file.data).await;
                        }
                    }
                });
            }
        });

        Self {
            base_url: format!("http://{addr}"),
            files,
            stats,
        }
    }

    async fn put_file(&self, path: &str, data: Vec<u8>, etag: &str) -> String {
        self.files.write().await.insert(
            path.to_string(),
            MockFile {
                data,
                etag: etag.to_string(),
            },
        );
        format!("{}{}", self.base_url, path)
    }
}

async fn send(
    engine: &Arc<TileEngine>,
    method: Method,
    uri: &str,
    body: Bytes,
    accept: Option<&str>,
) -> (StatusCode, Bytes, String) {
    let mut b = Request::builder().method(method).uri(uri);
    if let Some(a) = accept {
        b = b.header("accept", a);
    }
    let req = b.body(Full::new(body)).unwrap();
    let resp = handle_request(Arc::clone(engine), req).await.unwrap();
    let status = resp.status();
    let ct = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, bytes, ct)
}

/// Build a multi-level COPC v1.0 fixture in EPSG:6339 + NAVD88 (US survey foot Z!)
/// centered at lon=-123.0, lat=44.2 (UTM 10N: x=500_000, y~4_894_100) spanning 256m x 256m
/// so it straddles a zoom-16 WebMercator tile boundary for seamlessness testing!
fn build_forest_copc_fixture() -> (Vec<u8>, f64, f64, u32, u32) {
    let crs = CrsModel::from_epsg(6339).unwrap();
    // Pick a WebMercator z=16 tile boundary near (-123.0, 44.2)
    let (mx, my) = lonlat_deg_to_mercator(-123.0, 44.2);
    let world = 2.0 * cogzilla_proj::ORIGIN_SHIFT;
    let n = 65536.0;
    let tx = (((mx + cogzilla_proj::ORIGIN_SHIFT) / world) * n).floor() as u32;
    let ty = (((cogzilla_proj::ORIGIN_SHIFT - my) / world) * n).floor() as u32;
    let (bx0, by0, bx1, by1) = cogzilla_proj::tile_bounds_3857(cogzilla_proj::TileCoord {
        z: 16,
        x: tx,
        y: ty,
    });
    // Center our COPC cloud right on the EASTERN boundary of tile (16, tx, ty) so
    // tile (16, tx, ty) and adjacent tile (16, tx + 1, ty) both cover it!
    let seam_mx = bx1;
    let seam_my = 0.5 * (by0 + by1);
    let (seam_lon, seam_lat) = cogzilla_proj::mercator_to_lonlat_deg(seam_mx, seam_my);
    let (cx, cy) = crs.from_lonlat_deg(seam_lon, seam_lat);
    let _ = bx0;

    let ft_us_per_m = 3937.0 / 1200.0;
    let ground_z_ft = 100.0 * ft_us_per_m; // 100.0 m exact
    let canopy_z_ft = 125.0 * ft_us_per_m; // 125.0 m exact (25.0 m canopy height)

    let halfsize = 200.0;
    let mut builder = CopcBuilder::new([cx, cy, ground_z_ft], halfsize, 16.0)
        .with_pdrf(7)
        .with_wkt(USGS_FTUS_WKT);

    // Level 0 root chunk: sloped ground (class 2) across [-160..+160] every 4 m
    let mut root_pts = Vec::new();
    for iy in (-160..=160).step_by(4) {
        for ix in (-160..=160).step_by(4) {
            let z_m = 100.0 + 0.05 * f64::from(ix);
            let mut pt = RawCopcPoint::new(
                cx + f64::from(ix),
                cy + f64::from(iy),
                z_m * ft_us_per_m,
                2,
                800,
            );
            pt.return_number = 2;
            pt.number_of_returns = 2;
            root_pts.push(pt);
        }
    }
    builder.add_chunk(VoxelKey::ROOT, root_pts);

    // Level 1 child page: dense vegetation canopy (class 5) in [-40..+40] every 1 m
    let mut veg_pts = Vec::new();
    for iy in -40..=40 {
        for ix in -40..=40 {
            let ground_m = 100.0 + 0.05 * f64::from(ix);
            let z_m = ground_m + 25.0;
            let mut pt = RawCopcPoint::new(
                cx + f64::from(ix),
                cy + f64::from(iy),
                z_m * ft_us_per_m,
                5,
                2400,
            );
            pt.return_number = 1;
            pt.number_of_returns = 2;
            veg_pts.push(pt);
        }
    }
    let _ = canopy_z_ft;
    builder.add_child_page(
        VoxelKey {
            level: 1,
            x: 0,
            y: 0,
            z: 0,
        },
        vec![(
            VoxelKey {
                level: 1,
                x: 1,
                y: 1,
                z: 0,
            },
            veg_pts,
        )],
    );

    (builder.build().unwrap(), seam_lon, seam_lat, tx, ty)
}

#[tokio::test]
async fn copc_e2e_1rtt_modes_seamless_tiles_analytics_and_caps() {
    let _guard = CACHE_GUARD.write().await;
    let engine = Arc::new(TileEngine::new(16 * 1024 * 1024));
    let server = MockHttpRangeServer::start().await;

    let (copc_bytes, seam_lon, seam_lat, tx_left, ty) = build_forest_copc_fixture();
    let tx_right = tx_left + 1;
    let url = server.put_file("/forest.copc.laz", copc_bytes, "v1").await;

    // Clear caches to measure cold 1-RTT speculative open
    let (st_clr, _, _) = send(&engine, Method::POST, "/admin/clear-cache", Bytes::new(), None).await;
    assert_eq!(st_clr, StatusCode::OK);
    server.stats.reset().await;

    // 1. Metadata & 1-RTT open check
    let (st, body, ct) = send(
        &engine,
        Method::GET,
        &format!("/copc/info?url={url}"),
        Bytes::new(),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ct, "application/json");
    assert_eq!(
        server.stats.get_requests.load(Ordering::SeqCst),
        1,
        "opening .copc.laz with inline root hierarchy must take exactly 1 GET"
    );
    let info: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(info["driver"], "COPC");
    assert_eq!(info["epsg"], 6339);
    assert_eq!(info["point_data_format"], 7);
    assert!((info["z_unit_metres"].as_f64().unwrap() - 1200.0 / 3937.0).abs() < 1e-12);

    // Discovery routes
    for path in [
        format!("/copc/info.geojson?url={url}"),
        format!("/copc/bounds?url={url}"),
        format!("/copc/tiles?url={url}"),
        format!("/copc/tiles/WebMercatorQuad?url={url}"),
        format!("/copc/tilejson.json?url={url}"),
        format!("/copc/WMTSCapabilities.xml?url={url}"),
        format!("/copc/map.html?url={url}"),
    ] {
        let (s, _, _) = send(&engine, Method::GET, &path, Bytes::new(), None).await;
        assert_eq!(s, StatusCode::OK, "expected 200 for {path}");
    }

    // 2. Point & Batch Points verifying foot->metre Z conversion and DSM/DTM/CHM/Intensity/Density
    let (st_pt, pt_body, _) = send(
        &engine,
        Method::GET,
        &format!("/copc/point/{seam_lon},{seam_lat}?url={url}&mode=chm"),
        Bytes::new(),
        None,
    )
    .await;
    assert_eq!(st_pt, StatusCode::OK);
    let pt_json: Value = serde_json::from_slice(&pt_body).unwrap();
    let chm_val = pt_json["values"][0].as_f64().unwrap();
    assert!(
        (chm_val - 25.0).abs() < 0.5,
        "expected CHM ~25.0 m at canopy center, got {chm_val}"
    );

    let pts_req = json!({
        "coordinates": [[seam_lon, seam_lat], [seam_lon + 0.001, seam_lat]]
    });
    for (mode, expected_center) in [
        ("dsm", 125.0),
        ("dtm", 100.0),
        ("chm", 25.0),
        ("intensity", 1600.0),
        ("intensity&intensity_stat=max", 2400.0),
    ] {
        let (sp, pb, _) = send(
            &engine,
            Method::POST,
            &format!("/copc/points?url={url}&mode={mode}"),
            Bytes::from(pts_req.to_string()),
            None,
        )
        .await;
        assert_eq!(sp, StatusCode::OK);
        let pj: Value = serde_json::from_slice(&pb).unwrap();
        let v = pj["values"][0][0].as_f64().unwrap();
        assert!(
            (v - expected_center).abs() < 2.0,
            "mode={mode}: expected ~{expected_center}, got {v}"
        );
    }

    // 3. Adjacent WebMercator tiles (seamless hillshade & terrarium)
    let _ = lonlat_deg_to_mercator(seam_lon, seam_lat);

    for query in [
        "mode=dtm&algorithm=hillshade&azimuth=315&altitude=45",
        "mode=dsm&algorithm=terrarium",
        "mode=chm&colormap_name=viridis&rescale=0,30",
        "mode=density&colormap_name=magma&rescale=0,2",
        "mode=dsm&classes=2",
    ] {
        let (sl, bl, _) = send(
            &engine,
            Method::GET,
            &format!("/copc/tiles/16/{tx_left}/{ty}.png?url={url}&{query}"),
            Bytes::new(),
            None,
        )
        .await;
        let (sr, br, _) = send(
            &engine,
            Method::GET,
            &format!("/copc/tiles/16/{tx_right}/{ty}.png?url={url}&{query}"),
            Bytes::new(),
            None,
        )
        .await;
        assert_eq!(sl, StatusCode::OK, "left tile failed for {query}");
        assert_eq!(sr, StatusCode::OK, "right tile failed for {query}");
        let dl = decode_image(&bl, ImageFormatHint::Png).unwrap();
        let dr = decode_image(&br, ImageFormatHint::Png).unwrap();
        assert_eq!(dl.width, 256);
        assert_eq!(dr.width, 256);
        // Check that boundary pixels along the seam are populated (non-transparent)
        let row = 128usize;
        let lc = dl.channels as usize;
        let rc = dr.channels as usize;
        let left_alpha = if lc == 2 || lc == 4 {
            dl.pixels[(row * 256 + 255) * lc + (lc - 1)]
        } else {
            255
        };
        let right_alpha = if rc == 2 || rc == 4 {
            dr.pixels[(row * 256) * rc + (rc - 1)]
        } else {
            255
        };
        assert_eq!(left_alpha, 255, "left seam pixel should be valid for {query}");
        assert_eq!(right_alpha, 255, "right seam pixel should be valid for {query}");
    }

    // 4. Preview & Bbox
    let (sprev, prev_bytes, prev_ct) = send(
        &engine,
        Method::GET,
        &format!("/copc/preview/64x64.png?url={url}&mode=chm"),
        Bytes::new(),
        None,
    )
    .await;
    assert_eq!(sprev, StatusCode::OK);
    assert_eq!(prev_ct, "image/png");
    let prev_dec = decode_image(&prev_bytes, ImageFormatHint::Png).unwrap();
    assert_eq!((prev_dec.width, prev_dec.height), (64, 64));

    let bbox_uri = format!(
        "/copc/bbox/{},{},{},{}/64x64.png?url={url}&mode=dsm",
        seam_lon - 0.001,
        seam_lat - 0.001,
        seam_lon + 0.001,
        seam_lat + 0.001
    );
    let (sbbox, _, _) = send(&engine, Method::GET, &bbox_uri, Bytes::new(), None).await;
    assert_eq!(sbbox, StatusCode::OK);

    // 5. Geodesic Profile
    let prof_body = json!({
        "type": "LineString",
        "coordinates": [[seam_lon - 0.001, seam_lat], [seam_lon + 0.001, seam_lat]]
    });
    let (sprof, prof_bytes, _) = send(
        &engine,
        Method::POST,
        &format!("/copc/profile?url={url}&mode=chm&samples=16"),
        Bytes::from(prof_body.to_string()),
        None,
    )
    .await;
    assert_eq!(sprof, StatusCode::OK);
    let prof_json: Value = serde_json::from_slice(&prof_bytes).unwrap();
    assert_eq!(prof_json["coordinates"].as_array().unwrap().len(), 16);
    assert!(prof_json["length_m"].as_f64().unwrap() > 100.0);

    // 6. Statistics (GET, POST FeatureCollection, return_geometry=false, NDJSON)
    let (sstat_get, stat_get_b, _) = send(
        &engine,
        Method::GET,
        &format!("/copc/statistics?url={url}&mode=chm"),
        Bytes::new(),
        None,
    )
    .await;
    assert_eq!(sstat_get, StatusCode::OK);
    let stat_get_json: Value = serde_json::from_slice(&stat_get_b).unwrap();
    assert!(stat_get_json["b1"]["max"].as_f64().unwrap() >= 20.0);

    let fc_body = json!({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "id": "z1",
            "properties": {"name": "canopy"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [seam_lon - 0.0005, seam_lat - 0.0005],
                    [seam_lon + 0.0005, seam_lat - 0.0005],
                    [seam_lon + 0.0005, seam_lat + 0.0005],
                    [seam_lon - 0.0005, seam_lat + 0.0005],
                    [seam_lon - 0.0005, seam_lat - 0.0005]
                ]]
            }
        }]
    });
    let (snd, nd_bytes, nd_ct) = send(
        &engine,
        Method::POST,
        &format!("/copc/statistics?url={url}&mode=dtm&return_geometry=false"),
        Bytes::from(fc_body.to_string()),
        Some("application/x-ndjson"),
    )
    .await;
    assert_eq!(snd, StatusCode::OK);
    assert_eq!(nd_ct, "application/x-ndjson");
    let nd_line: Value =
        serde_json::from_slice(nd_bytes.split(|&b| b == b'\n').next().unwrap()).unwrap();
    assert!(nd_line.get("geometry").is_none());
    assert!(nd_line["statistics"]["b1"]["mean"].as_f64().unwrap() > 90.0);

    // 7. Contours (GET /copc/contours & tile .geojson?algorithm=contours)
    let (scont, cont_bytes, cont_ct) = send(
        &engine,
        Method::GET,
        &format!("/copc/contours?url={url}&mode=dtm&increment=2&width=64&height=64"),
        Bytes::new(),
        None,
    )
    .await;
    assert_eq!(scont, StatusCode::OK);
    assert_eq!(cont_ct, "application/geo+json");
    let cont_json: Value = serde_json::from_slice(&cont_bytes).unwrap();
    assert_eq!(cont_json["type"], "FeatureCollection");
    assert!(!cont_json["features"].as_array().unwrap().is_empty());

    let (stcont, tcont_bytes, _) = send(
        &engine,
        Method::GET,
        &format!("/copc/tiles/16/{tx_right}/{ty}.geojson?url={url}&mode=dtm&algorithm=contours&increment=2&tilesize=32"),
        Bytes::new(),
        None,
    )
    .await;
    assert_eq!(stcont, StatusCode::OK);
    let tcont_json: Value = serde_json::from_slice(&tcont_bytes).unwrap();
    assert_eq!(tcont_json["type"], "FeatureCollection");

    // 8. Pre-flight DoS chunk & point cap checks (400 before fetching any LAZ chunk bytes!)
    let mut cap_builder = CopcBuilder::new([500_000.0, 4_900_000.0, 10.0], 1000.0, 100.0)
        .with_wkt(USGS_FTUS_WKT);
    // Add 300 tiny chunks at level 4 inside [0..16]^3 (> default COGZILLA_COPC_MAX_CHUNKS_PER_REQ = 256)
    // Include corner points on chunk 0 so native_bounds_xy spans the full 2000m octree root.
    for i in 0..300 {
        let mut pts = vec![RawCopcPoint::new(499_500.0, 4_899_500.0, 10.0, 2, 100)];
        if i == 0 {
            pts.push(RawCopcPoint::new(499_001.0, 4_899_001.0, 10.0, 2, 100));
            pts.push(RawCopcPoint::new(500_999.0, 4_900_999.0, 10.0, 2, 100));
        }
        cap_builder.add_chunk(
            VoxelKey {
                level: 4,
                x: i % 16,
                y: (i / 16) % 16,
                z: i / 256,
            },
            pts,
        );
    }
    let cap_bytes = cap_builder.build().unwrap();
    let cap_url = server.put_file("/oversized.copc.laz", cap_bytes, "v1").await;
    server.stats.reset().await;

    // 512x512 over 2000m => target_gsd ~= 3.9m => target_depth = ceil(log2(100 / 3.9)) = 5 >= 4
    let (scap, cap_body, _) = send(
        &engine,
        Method::GET,
        &format!("/copc/preview/512x512.png?url={cap_url}"),
        Bytes::new(),
        None,
    )
    .await;
    assert_eq!(scap, StatusCode::BAD_REQUEST);
    let cap_msg = String::from_utf8_lossy(&cap_body);
    assert!(
        cap_msg.contains("chunks cap exceeded"),
        "expected pre-flight chunk cap error, got: {cap_msg}"
    );
    // Only 1 speculative open GET should have been issued (0 chunk GETs!)
    assert_eq!(server.stats.get_requests.load(Ordering::SeqCst), 1);

    // Point-count pre-flight DoS check: overwrite root HierarchyEntry.point_count = 2_500_000
    // (> default COGZILLA_COPC_MAX_POINTS_PER_REQ = 2_000_000) without allocating millions of points.
    let mut pt_builder = CopcBuilder::new([500_000.0, 4_900_000.0, 10.0], 200.0, 16.0)
        .with_wkt(USGS_FTUS_WKT);
    pt_builder.add_chunk(
        VoxelKey::ROOT,
        vec![
            RawCopcPoint::new(499_801.0, 4_899_801.0, 10.0, 2, 100),
            RawCopcPoint::new(500_199.0, 4_900_199.0, 10.0, 2, 100),
        ],
    );
    let mut pt_bytes = pt_builder.build().unwrap();
    let meta = match cogzilla_copc::header::parse_copc_prefix(&pt_bytes).unwrap() {
        cogzilla_copc::PrefixParseResult::Parsed { meta, .. } => meta,
        _ => panic!("expected full prefix parse"),
    };
    let pc_off = meta.copc_info.root_hier_offset as usize + 28;
    pt_bytes[pc_off..pc_off + 4].copy_from_slice(&2_500_000_i32.to_le_bytes());
    let pt_url = server
        .put_file("/too_many_points.copc.laz", pt_bytes, "v1")
        .await;
    server.stats.reset().await;
    let (spcap, pcap_body, _) = send(
        &engine,
        Method::GET,
        &format!("/copc/preview/64x64.png?url={pt_url}"),
        Bytes::new(),
        None,
    )
    .await;
    assert_eq!(spcap, StatusCode::BAD_REQUEST);
    let pcap_msg = String::from_utf8_lossy(&pcap_body);
    assert!(
        pcap_msg.contains("points cap exceeded"),
        "expected pre-flight points cap error, got: {pcap_msg}"
    );
    assert_eq!(server.stats.get_requests.load(Ordering::SeqCst), 1);

    // 9. /stats, /metrics, and /admin/clear-cache
    let (sstats, stats_b, _) = send(&engine, Method::GET, "/stats", Bytes::new(), None).await;
    assert_eq!(sstats, StatusCode::OK);
    let stats_v: Value = serde_json::from_slice(&stats_b).unwrap();
    assert!(stats_v["copc"]["files_opened"].as_u64().unwrap() >= 2);
    assert!(stats_v["copc"]["preflight_rejects"].as_u64().unwrap() >= 1);

    let (smets, mets_b, _) = send(&engine, Method::GET, "/metrics", Bytes::new(), None).await;
    assert_eq!(smets, StatusCode::OK);
    let mets_s = String::from_utf8_lossy(&mets_b);
    assert!(mets_s.contains("cogzilla_copc_files_opened_total"));
    assert!(mets_s.contains("cogzilla_copc_preflight_rejections_total"));

    let (sclr2, _, _) = send(&engine, Method::POST, "/admin/clear-cache", Bytes::new(), None).await;
    assert_eq!(sclr2, StatusCode::OK);
    let (_, stats_after_b, _) = send(&engine, Method::GET, "/stats", Bytes::new(), None).await;
    let stats_after: Value = serde_json::from_slice(&stats_after_b).unwrap();
    assert_eq!(stats_after["copc"]["file_cache_entries"], 0);
    assert_eq!(stats_after["copc"]["decoded_chunk_cache_bytes"], 0);
}
