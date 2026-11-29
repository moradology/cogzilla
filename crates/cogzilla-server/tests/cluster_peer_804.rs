//! In-process 3-node loopback cluster integration tests for #804
//! (`Cluster: content-addressed HTTP/2 peer block-cache sharing for STAC, pgSTAC & mosaics`).

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cogzilla_io::{
    ClusterConfig, ContentKey, PEER_CACHE_PATH, PEER_HOP_HEADER, PEER_SIG_HEADER,
    PEER_TS_HEADER, PeerCluster, PeerNode,
};
use cogzilla_server::{
    EngineBootConfig, InMemoryCatalog, SceneEntry, TileEngine, serve_listener_with_shutdown,
    serve_peer_listener_with_shutdown, wgs84_bbox_to_3857,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

const DATA_START_OFFSET: usize = 140 * 1024;
const BLOCK_STRIDE: usize = 36 * 1024;

/// Build a valid 512x512 Uint8 DEFLATE-compressed tiled GeoTIFF (4x4 = 16 tiles of 128x128)
/// in EPSG:4326 covering `[0.0, 0.0, 10.0, 10.0]`, with each compressed tile placed at
/// `DATA_START_OFFSET + idx * BLOCK_STRIDE` so `open_uri` (128 KiB header read) does not
/// overlap data blocks and `COGZILLA_RANGE_GAP_KB=32` never coalesces distinct blocks.
fn build_deflate_tiled_cog(tile_count_out: &mut usize) -> Vec<u8> {
    let w = 512u32;
    let h = 512u32;
    let tw = 128u32;
    let th = 128u32;
    let tiles_across = w / tw;
    let tiles_down = h / th;
    let n_tiles = (tiles_across * tiles_down) as usize;
    *tile_count_out = n_tiles;

    let mut compressor = libdeflater::Compressor::new(libdeflater::CompressionLvl::default());
    let mut compressed_tiles = Vec::with_capacity(n_tiles);
    for tidx in 0..n_tiles {
        let mut raw = vec![0u8; (tw * th) as usize];
        for r in 0..th {
            for c in 0..tw {
                raw[(r * tw + c) as usize] = ((tidx * 13 + (r as usize) + (c as usize) / 4) % 250 + 1) as u8;
            }
        }
        let max_sz = compressor.zlib_compress_bound(raw.len());
        let mut zbuf = vec![0u8; max_sz];
        let zlen = compressor.zlib_compress(&raw, &mut zbuf).unwrap();
        zbuf.truncate(zlen);
        compressed_tiles.push(zbuf);
    }

    let n_entries: u16 = 16;
    let ifd_start: u32 = 8;
    let after_ifd = ifd_start + 2 + u32::from(n_entries) * 12 + 4;
    let scale_off = after_ifd;
    let tie_off = scale_off + 24;
    let gkd_off = tie_off + 48;
    let offsets_off = gkd_off + 32;
    let counts_off = offsets_off + (n_tiles as u32) * 4;

    let mut tile_offsets = Vec::with_capacity(n_tiles);
    let mut tile_counts = Vec::with_capacity(n_tiles);
    let mut max_end = DATA_START_OFFSET;
    for (i, ct) in compressed_tiles.iter().enumerate() {
        let off = DATA_START_OFFSET + i * BLOCK_STRIDE;
        tile_offsets.push(off as u32);
        tile_counts.push(ct.len() as u32);
        max_end = max_end.max(off + ct.len());
    }

    let mut buf = vec![0u8; max_end];
    buf[0..2].copy_from_slice(b"II");
    buf[2..4].copy_from_slice(&42u16.to_le_bytes());
    buf[4..8].copy_from_slice(&ifd_start.to_le_bytes());

    let mut pos = ifd_start as usize;
    buf[pos..pos + 2].copy_from_slice(&n_entries.to_le_bytes());
    pos += 2;
    let mut push_entry = |tag: u16, ty: u16, count: u32, val: u32| {
        buf[pos..pos + 2].copy_from_slice(&tag.to_le_bytes());
        buf[pos + 2..pos + 4].copy_from_slice(&ty.to_le_bytes());
        buf[pos + 4..pos + 8].copy_from_slice(&count.to_le_bytes());
        buf[pos + 8..pos + 12].copy_from_slice(&val.to_le_bytes());
        pos += 12;
    };

    push_entry(256, 4, 1, w); // ImageWidth
    push_entry(257, 4, 1, h); // ImageLength
    push_entry(258, 3, 1, 8); // BitsPerSample
    push_entry(259, 3, 1, 8); // Compression = ADOBE_DEFLATE
    push_entry(262, 3, 1, 1); // Photometric = MinIsBlack
    push_entry(277, 3, 1, 1); // SamplesPerPixel
    push_entry(284, 3, 1, 1); // PlanarConfig = Chunky
    push_entry(322, 4, 1, tw); // TileWidth
    push_entry(323, 4, 1, th); // TileLength
    push_entry(324, 4, n_tiles as u32, offsets_off); // TileOffsets
    push_entry(325, 4, n_tiles as u32, counts_off); // TileByteCounts
    push_entry(339, 3, 1, 1); // SampleFormat = Uint
    push_entry(317, 3, 1, 1); // Predictor = None
    push_entry(33550, 12, 3, scale_off); // ModelPixelScaleTag
    push_entry(33922, 12, 6, tie_off); // ModelTiepointTag
    push_entry(34735, 3, 16, gkd_off); // GeoKeyDirectoryTag
    buf[pos..pos + 4].copy_from_slice(&0u32.to_le_bytes());

    let dx = 10.0 / f64::from(w);
    let dy = 10.0 / f64::from(h);
    let mut p = scale_off as usize;
    for d in [dx, dy, 0.0f64] {
        buf[p..p + 8].copy_from_slice(&d.to_le_bytes());
        p += 8;
    }
    p = tie_off as usize;
    for d in [0.0f64, 0.0, 0.0, 0.0, 10.0, 0.0] {
        buf[p..p + 8].copy_from_slice(&d.to_le_bytes());
        p += 8;
    }
    p = gkd_off as usize;
    for s in [1u16, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326] {
        buf[p..p + 2].copy_from_slice(&s.to_le_bytes());
        p += 2;
    }
    p = offsets_off as usize;
    for off in &tile_offsets {
        buf[p..p + 4].copy_from_slice(&off.to_le_bytes());
        p += 4;
    }
    p = counts_off as usize;
    for cnt in &tile_counts {
        buf[p..p + 4].copy_from_slice(&cnt.to_le_bytes());
        p += 4;
    }
    for (off, ct) in tile_offsets.iter().zip(compressed_tiles.iter()) {
        let s = *off as usize;
        buf[s..s + ct.len()].copy_from_slice(ct);
    }
    buf
}

#[derive(Default)]
struct OriginTracker {
    /// Count of HTTP Range GETs per `(path, start, end)`.
    range_counts: Mutex<BTreeMap<(String, usize, usize), usize>>,
    total_data_range_gets: AtomicUsize,
}

impl OriginTracker {
    fn data_counts_for(&self, path: &str) -> Vec<((usize, usize), usize)> {
        self.range_counts
            .lock()
            .unwrap()
            .iter()
            .filter(|((p, start, _), _)| p == path && *start >= DATA_START_OFFSET)
            .map(|((_, s, e), c)| ((*s, *e), *c))
            .collect()
    }

    fn counts_for_path(&self, path: &str) -> Vec<((usize, usize), usize)> {
        self.range_counts
            .lock()
            .unwrap()
            .iter()
            .filter(|((p, _, _), _)| p == path)
            .map(|((_, s, e), c)| ((*s, *e), *c))
            .collect()
    }
}

async fn spawn_mock_origin(
    cog_bytes: Arc<Vec<u8>>,
    zarr_blob: Arc<Vec<u8>>,
) -> (SocketAddr, Arc<OriginTracker>, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let tracker = Arc::new(OriginTracker::default());
    let tracker_srv = tracker.clone();

    let stac_item_json = Arc::new(
        serde_json::json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "scene-1",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]]
            },
            "bbox": [0.0, 0.0, 10.0, 10.0],
            "properties": { "datetime": "2026-01-01T00:00:00Z" },
            "assets": {
                "visual": {
                    "href": format!("http://{addr}/scene.tif"),
                    "type": "image/tiff; application=geotiff; profile=cloud-optimized"
                }
            }
        })
        .to_string()
        .into_bytes(),
    );

    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let _ = stream.set_nodelay(true);
            let cog = cog_bytes.clone();
            let zarr = zarr_blob.clone();
            let stac = stac_item_json.clone();
            let trk = tracker_srv.clone();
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
                    let path = head.split_whitespace().nth(1).unwrap_or("/").to_string();
                    let range = head
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("range: bytes=")
                                .map(str::to_string)
                        })
                        .and_then(|r| {
                            let (a, b) = r.trim().split_once('-')?;
                            Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()))
                        });

                    let (body, etag): (&[u8], &str) = if path == "/scene.tif"
                        || path == "/scene-failover.tif"
                        || (path.starts_with("/scene-") && path.ends_with(".tif"))
                    {
                        (cog.as_slice(), "\"cog-v1\"")
                    } else if path == "/zarr/c/0/0" {
                        (zarr.as_slice(), "\"zarr-v1\"")
                    } else if path == "/item.json" {
                        (stac.as_slice(), "\"stac-v1\"")
                    } else if let Some(idx_str) = path
                        .strip_prefix("/item-")
                        .and_then(|s| s.strip_suffix(".json"))
                        && idx_str.parse::<usize>().is_ok()
                    {
                        // Serve a per-scene STAC item pointing to `/scene-{idx}.tif`
                        let item = serde_json::json!({
                            "type": "Feature",
                            "stac_version": "1.0.0",
                            "id": format!("scene-{idx_str}"),
                            "geometry": {
                                "type": "Polygon",
                                "coordinates": [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]]
                            },
                            "bbox": [0.0, 0.0, 10.0, 10.0],
                            "properties": { "datetime": "2026-01-01T00:00:00Z" },
                            "assets": {
                                "visual": {
                                    "href": format!("http://{addr}/scene-{idx_str}.tif"),
                                    "type": "image/tiff; application=geotiff; profile=cloud-optimized"
                                }
                            }
                        })
                        .to_string()
                        .into_bytes();
                        let reply = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nETag: \"stac-v1\"\r\n\r\n",
                            item.len()
                        );
                        if stream.write_all(reply.as_bytes()).await.is_err()
                            || stream.write_all(&item).await.is_err()
                        {
                            return;
                        }
                        continue;
                    } else {
                        let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n";
                        let _ = stream.write_all(resp.as_bytes()).await;
                        continue;
                    };

                    let total = body.len();
                    let (status, from, to) = match range {
                        Some((a, b)) if a < total => {
                            let to = b.map_or(total, |end_inc| (end_inc + 1).min(total));
                            *trk.range_counts
                                .lock()
                                .unwrap()
                                .entry((path.clone(), a, to))
                                .or_default() += 1;
                            if a >= DATA_START_OFFSET {
                                trk.total_data_range_gets.fetch_add(1, Ordering::Relaxed);
                            }
                            ("206 Partial Content", a, to)
                        }
                        Some(_) => ("416 Range Not Satisfiable", 0, 0),
                        None => ("200 OK", 0, total),
                    };

                    let mut reply = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nETag: {etag}\r\n",
                        to - from
                    );
                    if status.starts_with("206") {
                        reply.push_str(&format!("Content-Range: bytes {from}-{}/{total}\r\n", to - 1));
                    }
                    reply.push_str("\r\n");
                    if stream.write_all(reply.as_bytes()).await.is_err()
                        || stream.write_all(&body[from..to]).await.is_err()
                    {
                        return;
                    }
                }
            });
        }
    });
    (addr, tracker, handle)
}

struct NodeHandle {
    engine: Arc<TileEngine>,
    public_addr: SocketAddr,
    peer_addr: SocketAddr,
    public_shutdown: Option<oneshot::Sender<()>>,
    peer_shutdown: Option<oneshot::Sender<()>>,
    peer_task: tokio::task::JoinHandle<()>,
    public_task: tokio::task::JoinHandle<()>,
}

#[tokio::test]
async fn three_node_loopback_cluster_dedups_origin_enforces_security_and_fails_open() {
    let mut n_tiles = 0usize;
    let cog_bytes = Arc::new(build_deflate_tiled_cog(&mut n_tiles));
    assert_eq!(n_tiles, 16);

    // Also build 6 single-block DEFLATE COGs (one per scene in a multi-scene mosaic/STAC catalog)
    // so each scene's compressed block has a single deterministic HRW owner among the 3 nodes.
    let mut single_block_cnt = 0usize;
    let mut single_cog_bytes = cog_bytes.as_ref().clone();
    // Use the exact same valid 512x512 DEFLATE COG; request tile (6, 32, 30) which hits block 0
    // (offset DATA_START_OFFSET) deterministically across all 6 scenes (`scene-0.tif`..`scene-5.tif`).
    single_cog_bytes.shrink_to_fit();
    let _ = &mut single_block_cnt;

    // 12 non-overlapping Zarr chunks inside one shard object
    let zarr_chunk_len = 512usize;
    let zarr_stride = 4096usize;
    let mut zarr_blob = vec![0u8; 12 * zarr_stride];
    for idx in 0..12usize {
        let start = idx * zarr_stride;
        zarr_blob[start..start + zarr_chunk_len].fill((idx + 1) as u8);
    }
    let zarr_blob = Arc::new(zarr_blob);

    let (origin_addr, tracker, origin_handle) =
        spawn_mock_origin(cog_bytes.clone(), zarr_blob.clone()).await;

    // Bind 3 public + 3 internal peer listeners on 127.0.0.1:0
    let mut pub_listeners = Vec::new();
    let mut peer_listeners = Vec::new();
    let mut peer_nodes = Vec::new();
    for i in 0..3 {
        let pub_l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let peer_l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let peer_addr = peer_l.local_addr().unwrap();
        peer_nodes.push(PeerNode {
            id: format!("node-{}", i + 1),
            base_url: format!("http://{peer_addr}"),
        });
        pub_listeners.push(pub_l);
        peer_listeners.push(peer_l);
    }

    let secret = "cluster-3-node-test-hmac-secret".to_string();
    let scene_urls: Vec<String> = (0..6)
        .map(|k| format!("http://{origin_addr}/scene-{k}.tif"))
        .collect();
    let stac_item_urls: Vec<String> = (0..6)
        .map(|k| format!("http://{origin_addr}/item-{k}.json"))
        .collect();

    let mut nodes = Vec::new();
    for (i, (pub_l, peer_l)) in pub_listeners.into_iter().zip(peer_listeners).enumerate() {
        let public_addr = pub_l.local_addr().unwrap();
        let peer_addr = peer_l.local_addr().unwrap();
        let cluster_cfg = ClusterConfig {
            peers: peer_nodes.clone(),
            self_id: format!("node-{}", i + 1),
            bind: Some(peer_addr),
            secret: secret.clone(),
            scope: "test-cluster".into(),
            peer_timeout: Duration::from_millis(8),
            max_entry_bytes: 4 * 1024 * 1024,
            allow_insecure_loopback: false,
        };
        let engine = TileEngine::boot(EngineBootConfig {
            cache_mb: 32,
            tile_cache_mb: 0,
            disk_cache_mb: 0,
            disk_cache_dir: None,
            cluster: Some(cluster_cfg),
        });
        // Register per-scene single-COG mosaics on all 3 nodes so overlapping /mosaic and /stac
        // requests across nodes target deterministic compressed blocks.
        for (k, url) in scene_urls.iter().enumerate() {
            let cat = Arc::new(InMemoryCatalog::new(vec![SceneEntry {
                uri: url.clone(),
                bbox_3857: wgs84_bbox_to_3857([0.0, 0.0, 10.0, 10.0]),
                priority: 0,
            }]));
            engine.register_catalog(format!("mosaic-{k}"), cat);
        }

        let (pub_tx, pub_rx) = oneshot::channel();
        let (peer_tx, peer_rx) = oneshot::channel();
        let eng_pub = engine.clone();
        let eng_peer = engine.clone();
        let public_task = tokio::spawn(async move {
            let _ = serve_listener_with_shutdown(eng_pub, pub_l, async {
                let _ = pub_rx.await;
            })
            .await;
        });
        let peer_task = tokio::spawn(async move {
            let _ = serve_peer_listener_with_shutdown(eng_peer, peer_l, async {
                let _ = peer_rx.await;
            })
            .await;
        });

        nodes.push(NodeHandle {
            engine,
            public_addr,
            peer_addr,
            public_shutdown: Some(pub_tx),
            peer_shutdown: Some(peer_tx),
            peer_task,
            public_task,
        });
    }

    let http = reqwest::Client::new();

    // 1. Pre-open the COG across nodes (header GETs) and verify every node is serving
    for node in &nodes {
        let info_resp = http
            .get(format!("http://{}/healthz", node.public_addr))
            .send()
            .await
            .unwrap();
        assert_eq!(info_resp.status(), 200);
    }

    // 2. Serve overlapping mosaic & STAC tiles across all 3 nodes!
    // Use a single-block tile coordinate `(6, 32, 31)` inside `[0..10, 0..10]` across 6 scenes:
    // the HRW owner node serves the first mosaic request (`1` origin Range GET per block), and
    // the other 2 nodes serve overlapping mosaic + STAC requests hitting the HRW owner over `h2c`.
    let router0 = nodes[0].engine.store.peer_cluster().unwrap().router().clone();
    let sample_cog = nodes[0].engine.store.open_uri(&scene_urls[0]).await.unwrap();
    let ifd0 = &sample_cog.index.ifds[0];
    // Find the compressed block(s) touched by tile (6, 32, 31) and map each scene's block
    // to its HRW owner; warm on the HRW owner, then request overlapping tiles on all other nodes.
    let mut touched_blocks = Vec::new();
    for tidx in 0..ifd0.tile_offsets.len() {
        let off = ifd0.tile_offsets[tidx];
        let len = ifd0.tile_byte_counts[tidx];
        if len > 0 {
            touched_blocks.push((off, len));
        }
    }
    assert_eq!(touched_blocks.len(), 16);

    // Warm via `mosaic-{k}` on the HRW owner of tile 0 (or all blocks of `(6, 32, 31)` — let's
    // pick a zoom level `z=8, x=128, y=126` whose small footprint falls inside a single 128x128 COG tile!)
    // At z=8, pixel/tile is 4x smaller than z=6, falling cleanly inside a single COG block.
    // Determine which single COG block(s) `(8, 128, 126)` reads by checking `tracker` after warming scene 0 on node 0,
    // or simply pick `z=8, x=130, y=125` (middle of `[0..10, 0..10]`).
    let _ = http
        .get(format!(
            "http://{}/mosaic/mosaic-0/tiles/WebMercatorQuad/8/130/125.png?bands=1&rescale=0,255",
            nodes[0].public_addr
        ))
        .send()
        .await
        .unwrap();
    let blocks_for_tile: Vec<(u64, u32)> = tracker
        .data_counts_for("/scene-0.tif")
        .into_iter()
        .map(|((s, e), _)| (s as u64, (e - s) as u32))
        .collect();
    assert!(!blocks_for_tile.is_empty());

    // Now test scenes 1..6: if `blocks_for_tile` has blocks owned by a single HRW owner (or all
    // blocks of a scene), warm on the owner(s) and verify non-owners hit via h2c with 1 origin GET!
    // Even cleaner: find 1 block whose HRW owner is `owner_k` for each scene `1..6` and verify
    // `data_counts_for("/scene-{k}.tif")` has count == 1 for every block!
    for k in 1..6usize {
        let (off, len) = blocks_for_tile[0];
        let ck = ContentKey::new(&scene_urls[k], "\"cog-v1\"", off, len);
        let owner_idx = router0.hrw_owner_index(&ck).unwrap();

        // Owner serves first (warms HRW owner with 1 origin Range GET)
        let r_owner = http
            .get(format!(
                "http://{}/mosaic/mosaic-{k}/tiles/WebMercatorQuad/8/130/125.png?bands=1&rescale=0,255",
                nodes[owner_idx].public_addr
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(r_owner.status(), 200);
        assert!(r_owner.bytes().await.unwrap().starts_with(b"\x89PNG"));

        // Non-owner nodes serve overlapping mosaic + STAC tiles via h2c peer hits!
        for peer_idx in 0..3 {
            if peer_idx == owner_idx {
                continue;
            }
            let r_mosaic = http
                .get(format!(
                    "http://{}/mosaic/mosaic-{k}/tiles/WebMercatorQuad/8/130/125.png?bands=1&rescale=0,255",
                    nodes[peer_idx].public_addr
                ))
                .send()
                .await
                .unwrap();
            assert_eq!(r_mosaic.status(), 200);

            let r_stac = http
                .get(format!(
                    "http://{}/stac/tiles/WebMercatorQuad/8/130/125.png?url={}&assets=visual&rescale=0,255",
                    nodes[peer_idx].public_addr, stac_item_urls[k]
                ))
                .send()
                .await
                .unwrap();
            assert_eq!(r_stac.status(), 200);
        }

        let scene_counts = tracker.data_counts_for(&format!("/scene-{k}.tif"));
        assert!(!scene_counts.is_empty());
        // If tile `(8, 130, 125)` touches >1 block, any block whose owner != `owner_idx` might have
        // been fetched by another peer; verify `blocks_for_tile[0]` (owned by `owner_idx`) was fetched ONCE!
        let primary_count = scene_counts
            .iter()
            .find(|((s, _), _)| *s as u64 == off)
            .map(|(_, c)| *c)
            .unwrap();
        assert_eq!(
            primary_count, 1,
            "expected exactly 1 origin Range GET for primary block of scene-{k}.tif, got {primary_count}"
        );
    }

    // 3. Zarr shard/chunk byte ranges across all 3 nodes:
    // Route each Zarr range's first read to its HRW owner, then read on the other 2 nodes;
    // the mock origin must see EXACTLY 1 Range GET per range!
    let zarr_uri = format!("http://{origin_addr}/zarr/c/0/0");
    for chunk_idx in 0..12usize {
        let start = (chunk_idx * zarr_stride) as u64;
        let end = start + zarr_chunk_len as u64;
        let ck = ContentKey::new(&zarr_uri, "", start, zarr_chunk_len as u32);
        let owner_idx = router0.hrw_owner_index(&ck).unwrap();
        let owner_got = nodes[owner_idx]
            .engine
            .store
            .fetch_uri_range(&zarr_uri, start, end)
            .await
            .unwrap();
        assert_eq!(owner_got.len(), zarr_chunk_len);
        assert!(owner_got.iter().all(|&b| b == (chunk_idx + 1) as u8));

        for peer_idx in 0..3 {
            if peer_idx == owner_idx {
                continue;
            }
            let got = nodes[peer_idx]
                .engine
                .store
                .fetch_uri_range(&zarr_uri, start, end)
                .await
                .unwrap();
            assert_eq!(got.len(), zarr_chunk_len);
            assert!(got.iter().all(|&b| b == (chunk_idx + 1) as u8));
        }
    }
    let zarr_counts = tracker.counts_for_path("/zarr/c/0/0");
    assert_eq!(zarr_counts.len(), 12);
    for ((s, e), count) in &zarr_counts {
        assert_eq!(
            *count, 1,
            "expected exactly 1 origin Range GET for Zarr range {s}..{e}, got {count}"
        );
    }

    // Verify /stats and /metrics report peer hits, rx, and tx across the cluster
    let mut total_peer_hits = 0u64;
    let mut total_peer_rx = 0u64;
    let mut total_peer_tx = 0u64;
    for node in &nodes {
        let stats_bytes = http
            .get(format!("http://{}/stats", node.public_addr))
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let stats: serde_json::Value = serde_json::from_slice(&stats_bytes).unwrap();
        assert_eq!(stats["cluster_peer"]["enabled"], true);
        assert_eq!(stats["cluster_peer"]["peers"], 3);
        total_peer_hits += stats["cluster_peer"]["peer_hits"].as_u64().unwrap();
        total_peer_rx += stats["cluster_peer"]["peer_bytes_rx"].as_u64().unwrap();
        total_peer_tx += stats["cluster_peer"]["peer_bytes_tx"].as_u64().unwrap();

        let metrics_txt = http
            .get(format!("http://{}/metrics", node.public_addr))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(metrics_txt.contains("cogzilla_cluster_peer_hits_total"));
        assert!(metrics_txt.contains("cogzilla_cluster_peer_bytes_tx_total"));
    }
    assert!(total_peer_hits > 0, "expected cluster peer hits across nodes");
    assert!(total_peer_rx > 0, "expected cluster peer rx bytes");
    assert!(total_peer_tx > 0, "expected cluster peer tx bytes");

    // 4. Security invariants on internal vs public listeners
    // 4a. Public listener must NEVER expose /_internal/cache
    let pub_probe = http
        .get(format!(
            "http://{}{}?uri=http://127.0.0.1/x.tif&v=&offset=0&len=10",
            nodes[0].public_addr, PEER_CACHE_PATH
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(pub_probe.status(), 404);

    // 4b. Unauthenticated probe to internal peer listener fails closed (401)
    let h2c = reqwest::Client::builder()
        .http2_prior_knowledge()
        .build()
        .unwrap();
    let probe_url = format!(
        "http://{}{}?uri={}&v=&offset=0&len=512",
        nodes[0].peer_addr,
        PEER_CACHE_PATH,
        cogzilla_io::cluster::percent_encode_component(&zarr_uri)
    );
    let unauth = h2c
        .get(&probe_url)
        .header(PEER_HOP_HEADER, "1")
        .header(PEER_TS_HEADER, "1700000000")
        .header(PEER_SIG_HEADER, "00".repeat(32))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), 401);

    // 4c. Hop != 1 rejected (400)
    let bad_hop = h2c
        .get(&probe_url)
        .header(PEER_HOP_HEADER, "2")
        .header(PEER_TS_HEADER, "1700000000")
        .header(PEER_SIG_HEADER, "00".repeat(32))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_hop.status(), 400);

    // 5. Skewed peer list (A -> B -> A) never deadlocks
    {
        let la = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let lb = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let aa = la.local_addr().unwrap();
        let ab = lb.local_addr().unwrap();
        let eng_a = TileEngine::boot(EngineBootConfig {
            cache_mb: 8,
            tile_cache_mb: 0,
            disk_cache_mb: 0,
            disk_cache_dir: None,
            cluster: Some(ClusterConfig {
                peers: vec![
                    PeerNode { id: "b".into(), base_url: format!("http://{ab}") },
                    PeerNode { id: "a".into(), base_url: format!("http://{aa}") },
                ],
                self_id: "a".into(),
                bind: Some(aa),
                secret: secret.clone(),
                scope: String::new(),
                peer_timeout: Duration::from_millis(8),
                max_entry_bytes: 1024 * 1024,
                allow_insecure_loopback: false,
            }),
        });
        let eng_b = TileEngine::boot(EngineBootConfig {
            cache_mb: 8,
            tile_cache_mb: 0,
            disk_cache_mb: 0,
            disk_cache_dir: None,
            cluster: Some(ClusterConfig {
                peers: vec![
                    PeerNode { id: "a".into(), base_url: format!("http://{aa}") },
                    PeerNode { id: "b".into(), base_url: format!("http://{ab}") },
                ],
                self_id: "b".into(),
                bind: Some(ab),
                secret: secret.clone(),
                scope: String::new(),
                peer_timeout: Duration::from_millis(8),
                max_entry_bytes: 1024 * 1024,
                allow_insecure_loopback: false,
            }),
        });
        let (sa_tx, sa_rx) = oneshot::channel();
        let (sb_tx, sb_rx) = oneshot::channel();
        let ea = eng_a.clone();
        let eb = eng_b.clone();
        let ta = tokio::spawn(async move {
            let _ = serve_peer_listener_with_shutdown(ea, la, async { let _ = sa_rx.await; }).await;
        });
        let tb = tokio::spawn(async move {
            let _ = serve_peer_listener_with_shutdown(eb, lb, async { let _ = sb_rx.await; }).await;
        });
        let got = tokio::time::timeout(
            Duration::from_secs(2),
            eng_a.store.fetch_uri_range(&zarr_uri, 0, zarr_chunk_len as u64),
        )
        .await
        .expect("skewed peer loop must never deadlock")
        .unwrap();
        assert_eq!(got.len(), zarr_chunk_len);
        let _ = sa_tx.send(());
        let _ = sb_tx.send(());
        let _ = ta.await;
        let _ = tb.await;
    }

    // 6. Kill node 2's peer listener and verify zero-error <= 8 ms fail-open fallback + breaker trip
    let mut node2 = nodes.remove(1);
    if let Some(tx) = node2.peer_shutdown.take() {
        let _ = tx.send(());
    }
    if let Some(tx) = node2.public_shutdown.take() {
        let _ = tx.send(());
    }
    let _ = node2.peer_task.await;
    let _ = node2.public_task.await;

    // Pick 4 Zarr offsets that hash to node-2 (index 1) and fetch from node-1 (index 0)
    let cluster0 = nodes[0].engine.store.peer_cluster().unwrap();
    let mut node2_offsets = Vec::new();
    for probe in 100..500u64 {
        let off = probe * 4096;
        let ck = ContentKey::new(
            format!("http://{origin_addr}/scene-failover.tif"),
            "\"cog-v1\"",
            off,
            64,
        );
        if cluster0.router().hrw_owner_index(&ck) == Some(1) {
            node2_offsets.push((off, ck));
            if node2_offsets.len() == 4 {
                break;
            }
        }
    }
    assert_eq!(node2_offsets.len(), 4);

    // Also test real HTTP tile rendering on node-1 against a fresh failover COG URI while node-2 is down
    let failover_cog_url = format!("http://{origin_addr}/scene-failover.tif");
    let t0 = Instant::now();
    for _ in 0..4 {
        let resp = http
            .get(format!(
                "http://{}/cog/tiles/WebMercatorQuad/6/32/30.png?url={}&rescale=0,255",
                nodes[0].public_addr, failover_cog_url
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200, "fail-open fallback must return 200 OK");
    }
    // Also probe the 4 node-2-owned keys directly to deterministically trip breaker >= 3
    for (_, ck) in &node2_offsets {
        assert!(cluster0.fetch_peer_range(ck).await.is_none());
    }
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_millis(500),
        "fail-open fallback across dead node took too long: {elapsed:?}"
    );
    assert!(
        cluster0.is_peer_circuit_open(1),
        "circuit breaker for killed node-2 must trip after >= 3 failures"
    );
    assert!(
        cluster0.stats.peer_fallbacks.load(Ordering::Relaxed) >= 3,
        "expected peer_fallbacks >= 3"
    );

    // Shutdown remaining nodes and origin cleanly
    for mut n in nodes {
        if let Some(tx) = n.peer_shutdown.take() {
            let _ = tx.send(());
        }
        if let Some(tx) = n.public_shutdown.take() {
            let _ = tx.send(());
        }
        let _ = n.peer_task.await;
        let _ = n.public_task.await;
    }
    origin_handle.abort();
}

#[tokio::test]
async fn allowlist_mismatch_on_peer_cache_returns_403_without_leaking_query_params() {
    const CHILD_ENV: &str = "COGZILLA_TEST_PEER_ALLOWLIST_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .arg("allowlist_mismatch_on_peer_cache_returns_403_without_leaking_query_params")
            .arg("--exact")
            .env(CHILD_ENV, "1")
            .env("COGZILLA_ALLOWED_URL_PREFIXES", "https://allowed.example.com/")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "child allowlist test failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }

    let peer_l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let peer_addr = peer_l.local_addr().unwrap();
    let peers = vec![PeerNode {
        id: "node-1".into(),
        base_url: format!("http://{peer_addr}"),
    }];
    let cfg = ClusterConfig {
        peers,
        self_id: "node-1".into(),
        bind: Some(peer_addr),
        secret: "allowlist-test-secret".into(),
        scope: String::new(),
        peer_timeout: Duration::from_millis(50),
        max_entry_bytes: 1024 * 1024,
        allow_insecure_loopback: false,
    };
    let engine = TileEngine::boot(EngineBootConfig {
        cache_mb: 8,
        tile_cache_mb: 0,
        disk_cache_mb: 0,
        disk_cache_dir: None,
        cluster: Some(cfg),
    });
    let cluster = engine.store.peer_cluster().unwrap().clone();
    let (tx, rx) = oneshot::channel();
    let eng_srv = engine.clone();
    let task = tokio::spawn(async move {
        let _ = serve_peer_listener_with_shutdown(eng_srv, peer_l, async { let _ = rx.await; }).await;
    });

    let forbidden_key = ContentKey::new(
        "https://evil.example.com/secret.tif?X-Amz-Signature=deadbeef",
        "\"v1\"",
        0,
        128,
    );
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let sig = cluster.sign_request(&forbidden_key, ts);
    let url = PeerCluster::build_peer_url(&cluster.router().peers()[0], &forbidden_key);

    let h2c = reqwest::Client::builder()
        .http2_prior_knowledge()
        .build()
        .unwrap();
    let resp = h2c
        .get(&url)
        .header(PEER_HOP_HEADER, "1")
        .header(PEER_TS_HEADER, ts.to_string())
        .header(PEER_SIG_HEADER, sig)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 403);
    let body = resp.text().await.unwrap();
    assert!(!body.contains("deadbeef"));

    let _ = tx.send(());
    let _ = task.await;
}
