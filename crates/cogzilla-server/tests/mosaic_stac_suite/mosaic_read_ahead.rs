//! The scenes of a mosaic are read together, and composited in order.
//!
//! Storage is a local HTTP server that takes a fixed time over every request, serves one
//! synthetic Web Mercator fixture under any path, and records which paths were asked for and
//! how many of them had a request in flight at once.

use crate::common;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use common::{GeoTiffBuilder, decode_png_rgba};
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use cogzilla_server::engine::MOSAIC_SCENES_AHEAD;
use cogzilla_server::{BandRequest, TileEngine, TileRequest};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

const DELAY: Duration = Duration::from_millis(60);

#[derive(Default)]
struct Seen {
    /// Requests in flight, by path. A scene may have several; it is scenes that are counted.
    in_flight: Mutex<BTreeMap<String, usize>>,
    /// The most paths with a request in flight at one moment.
    peak: AtomicUsize,
    paths: Mutex<BTreeSet<String>>,
}

impl Seen {
    /// Forget what was seen, and return it: the peak and the paths.
    fn take(&self) -> (usize, BTreeSet<String>) {
        (self.peak.swap(0, Ordering::SeqCst), std::mem::take(&mut *self.paths.lock().unwrap()))
    }
}

/// Serve `body` under every path, with byte ranges, `DELAY` after each request arrives.
async fn slow_storage(body: Arc<Vec<u8>>, seen: Arc<Seen>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let (body, seen) = (body.clone(), seen.clone());
            tokio::spawn(async move {
                let mut pending = Vec::new();
                loop {
                    // One request head at a time; the client sends no bodies.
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
                        .find_map(|l| l.to_ascii_lowercase().strip_prefix("range: bytes=").map(str::to_string))
                        .and_then(|r| {
                            let (a, b) = r.trim().split_once('-')?;
                            Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()))
                        });
                    seen.paths.lock().unwrap().insert(path.clone());
                    {
                        let mut in_flight = seen.in_flight.lock().unwrap();
                        *in_flight.entry(path.clone()).or_default() += 1;
                        seen.peak.fetch_max(in_flight.len(), Ordering::SeqCst);
                    }
                    tokio::time::sleep(DELAY).await;
                    {
                        let mut in_flight = seen.in_flight.lock().unwrap();
                        let left = in_flight.get_mut(&path).map(|n| {
                            *n -= 1;
                            *n
                        });
                        if left == Some(0) {
                            in_flight.remove(&path);
                        }
                    }
                    let total = body.len();
                    let (status, from, to) = match range {
                        Some((a, b)) if a < total => ("206 Partial Content", a, b.map_or(total, |b| (b + 1).min(total))),
                        Some(_) => ("416 Range Not Satisfiable", 0, 0),
                        None => ("200 OK", 0, total),
                    };
                    let mut reply = format!(
                        "HTTP/1.1 {status}\r\ncontent-length: {}\r\naccept-ranges: bytes\r\n",
                        to - from
                    );
                    if status.starts_with("206") {
                        reply.push_str(&format!("content-range: bytes {from}-{}/{total}\r\n", to - 1));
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
    format!("http://{addr}")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mosaic_scenes_are_read_together_and_composited_in_order() {
    // Synthesize a tiled Web Mercator (EPSG:3857) COG whose extent reaches 14% into tile
    // (12, 652, 1580) (so that tile is never full) and wholly covers tile (12, 655, 1583).
    let (ex0, _ey0, ex1, ey1) = tile_bounds_3857(TileCoord { z: 12, x: 652, y: 1580 });
    let (_ix0, iy0, ix1, _iy1) = tile_bounds_3857(TileCoord { z: 12, x: 655, y: 1583 });
    let bbox = [ex1 - 0.14 * (ex1 - ex0), iy0 - 1000.0, ix1 + 1000.0, ey1 + 1000.0];
    let mut tiles = Vec::with_capacity(16);
    for ty in 0..4u32 {
        for tx in 0..4u32 {
            let mut tile = Vec::with_capacity(128 * 128 * 4);
            for py in 0..128u32 {
                for px in 0..128u32 {
                    let v = 500.0 + ((tx * 128 + px) + (ty * 128 + py)) as f32 * 2.0;
                    tile.extend_from_slice(&v.to_le_bytes());
                }
            }
            tiles.push(tile);
        }
    }
    let body = GeoTiffBuilder::new(512, 512)
        .bps(32)
        .sample_format(3)
        .tiled(128, 128)
        .geo_bbox(3857, bbox)
        .tiles_bytes(tiles)
        .build();
    let seen = Arc::new(Seen::default());
    let storage = slow_storage(Arc::new(body), seen.clone()).await;
    let engine = TileEngine::new(64 * 1024 * 1024);
    // The fixture covers 100 km in Web Mercator. At zoom 12 it reaches 14% of the way into
    // column 652, so that tile is never full; tile 655/1583 lies wholly inside it.
    let request = |x, y| TileRequest {
        tile: TileCoord { z: 12, x, y },
        tile_size: 256,
        bands: BandRequest::Single { band_1based: 1, rescale: (0.0, 2500.0), colormap: ColormapName::Viridis },
        resample: ResampleMode::Nearest,
        format: OutputFormat::Png,
        unscale: false,
    };
    let (edge, inside) = (request(652, 1580), request(655, 1583));
    // Six scenes that are the same picture under six names, so nothing is shared in a cache.
    let scenes = |set: &str| -> Vec<Vec<String>> { (0..6).map(|i| vec![format!("{storage}/{set}{i}.tif")]).collect() };

    // What one scene costs here.
    let started = Instant::now();
    let single = engine.tiler.render_mosaic_scenes_ahead(&scenes("one")[..1], &edge, 1).await.unwrap();
    let one_scene = started.elapsed();
    let (peak, paths) = seen.take();
    assert_eq!(paths.len(), 1);
    assert_eq!(peak, 1);

    // All six at once: about what one costs, and the server sees them in flight together.
    let started = Instant::now();
    let together = engine.tiler.render_mosaic_scenes_ahead(&scenes("all"), &edge, MOSAIC_SCENES_AHEAD).await.unwrap();
    let all_at_once = started.elapsed();
    let (peak_together, paths) = seen.take();
    assert_eq!(paths.len(), 6, "a tile no scene fills reads every scene");
    assert_eq!(peak_together, 6, "six scenes should be in flight together");

    // One, then two, then the rest: more waiting, the same picture.
    let started = Instant::now();
    let ramped = engine.tiler.render_mosaic_scenes(&scenes("ramp"), &edge).await.unwrap();
    let ramp = started.elapsed();
    let (peak_ramped, paths) = seen.take();
    assert_eq!(paths.len(), 6);
    // The window grows as each scene comes back, so the last three may start while the
    // third is still being read.
    assert!(matches!(peak_ramped, 3 | 4), "the ramp reads one scene, then two, then the rest: {peak_ramped} at once");
    assert_eq!(together, ramped, "how many scenes are read at once must not change the tile");
    // Every scene is the same picture, so six of them composite to what one gives: the same
    // pixels covered, and the same colours to within a step of the colour map, which is how
    // far the palette one scene is written with can sit from the mosaic's RGBA.
    let (six, one) = (decode_png_rgba(&together).2, decode_png_rgba(&single).2);
    assert_eq!(six.len(), one.len());
    for (at, (a, b)) in six.chunks_exact(4).zip(one.chunks_exact(4)).enumerate() {
        let near = a[3] == b[3] && a.iter().zip(b).all(|(p, q)| p.abs_diff(*q) <= 3);
        assert!(near, "pixel {},{}: six scenes drew {a:?}, one drew {b:?}", at % 256, at / 256);
    }

    eprintln!("one scene {one_scene:?}; six together {all_at_once:?}; six ramped {ramp:?}");
    // Generous bounds: read one after another, six scenes would take six times one.
    assert!(all_at_once < one_scene * 3, "six together took {all_at_once:?}, one took {one_scene:?}");
    assert!(ramp < one_scene * 5, "six ramped took {ramp:?}, one took {one_scene:?}");

    // A tile the first scene fills: read alone, it is the only scene asked for.
    let full = engine.tiler.render_mosaic_scenes(&scenes("first"), &inside).await.unwrap();
    let (_, paths) = seen.take();
    assert_eq!(paths.into_iter().collect::<Vec<_>>(), ["/first0.tif".to_string()]);
    // Read together, later scenes may be asked for, and the tile is the same.
    let eager = engine.tiler.render_mosaic_scenes_ahead(&scenes("eager"), &inside, MOSAIC_SCENES_AHEAD).await.unwrap();
    assert_eq!(full, eager);

    // That tile was full after its first scene, so the five behind it were dropped part way
    // through being read. Nothing they left behind may hold up the next tile to want them.
    seen.take();
    let again = tokio::time::timeout(
        Duration::from_secs(20),
        engine.tiler.render_mosaic_scenes_ahead(&scenes("eager"), &edge, MOSAIC_SCENES_AHEAD),
    )
    .await
    .expect("scenes dropped mid-read must be readable afterwards")
    .unwrap();
    assert_eq!(again, together);
    // And many tiles at once, each dropping scenes as it fills, all come back.
    let engine = Arc::new(engine);
    let mut tiles = tokio::task::JoinSet::new();
    for n in 0..16 {
        let (engine, scenes, inside, edge) = (engine.clone(), scenes(&format!("storm{}-", n % 4)), inside.clone(), edge.clone());
        tiles.spawn(async move {
            let req = if n % 2 == 0 { inside } else { edge };
            engine.tiler.render_mosaic_scenes_ahead(&scenes, &req, MOSAIC_SCENES_AHEAD).await.map(|b| (n % 2, b))
        });
    }
    let all = tokio::time::timeout(Duration::from_secs(60), tiles.join_all()).await.expect("no tile may hang");
    for result in all {
        let (kind, bytes) = result.unwrap();
        assert_eq!(bytes, if kind == 0 { full.clone() } else { together.clone() });
    }
}
