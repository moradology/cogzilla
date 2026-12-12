//! Native 4×4 WebMercator viewport trace. Metadata opens precede the timed
//! cold viewport. Pans and returns reuse the same reader and block caches.
//! Run with `cargo run --release -p cogmark -- --group viewport`. The origin
//! injects one RTT per request and caps each connection's body throughput.
//! TTFT ends at the first encoded PNG. Completion ends at the last of 16 tiles.
//! Wasted bytes count successful origin body writes for the discarded zoom/pan,
//! including writes already accepted by the socket before disconnect.
//! Byte amplification is reported against the encoded PNG bytes of each viewport.
use super::*;
use cogzilla_tiff::geotiff::{
    GeoTiffGridSpec, GeoTiffWriteOptions, try_write_geotiff_typed_f32_chw_affine_with_options,
};
use std::collections::HashMap;
use std::io;
use std::sync::atomic::AtomicUsize;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::oneshot;
use tokio::task::JoinSet;

type Objects = Arc<HashMap<String, Bytes>>;

#[derive(Default)]
struct Counters {
    gets: AtomicU64,
    bytes: AtomicU64,
}

const PHASES: [&str; 6] = ["cold", "pan1", "pan2", "return", "sparse", "cancelled"];

#[derive(Default)]
struct OriginStats {
    phase: AtomicUsize,
    // Slot zero covers opening metadata, which precedes the cold viewport.
    phases: [Counters; PHASES.len() + 1],
}

fn objects(kind: &str) -> Objects {
    if kind == "zarr" {
        return Arc::new(
            zarr::fixture_files(true)
                .into_iter()
                .map(|(key, value)| (format!("/trace.zarr/{key}"), value.into()))
                .collect(),
        );
    }
    const SIZE: u32 = 2048;
    let [w, s, e, n] = fixtures::BOUNDS;
    let (epsg, affine) = if kind == "rotated-utm" {
        let tile = TileCoord {
            z: 12,
            x: 657,
            y: 1582,
        };
        let (w, _, e, n) = cogzilla_proj::tile_bounds_3857(tile);
        let crs = cogzilla_proj::CrsModel::from_epsg(32610).expect("UTM zone 10");
        let (x, y) = crs.from_3857(w, n);
        let (x2, _) = crs.from_3857(w + 10. * (e - w), n);
        let scale = (x2 - x) / f64::from(SIZE);
        (
            32610,
            [
                scale,
                0.08 * scale,
                x - 128. * scale,
                0.08 * scale,
                -scale,
                y + 128. * scale,
            ],
        )
    } else {
        (
            4326,
            [
                (e - w) / f64::from(SIZE),
                0.,
                w,
                0.,
                (s - n) / f64::from(SIZE),
                n,
            ],
        )
    };
    let pixels: Vec<_> = (0..SIZE * SIZE)
        .flat_map(|i| {
            let (x, y) = ((i % SIZE) as f32, (i / SIZE) as f32);
            (128. + 55. * (x * 0.031).sin() + 43. * (y * 0.023).cos()).to_le_bytes()
        })
        .collect();
    let mask = (kind == "masked").then(|| {
        (0..SIZE * SIZE)
            .map(|i| if i % 5 == 0 { 0. } else { 255. })
            .collect::<Vec<_>>()
    });
    let grid = GeoTiffGridSpec {
        width: SIZE,
        height: SIZE,
        epsg,
        bbox: fixtures::BOUNDS,
        return_mask: mask.is_some(),
        options: GeoTiffWriteOptions {
            tile_size: Some(128),
            compression: cogzilla_tiff::Compression::Deflate,
            ..Default::default()
        },
    };
    let tiff = try_write_geotiff_typed_f32_chw_affine_with_options(
        &pixels,
        cogzilla_raster::SampleType::Float32,
        mask.as_deref(),
        None,
        |v| v,
        grid,
        affine,
    )
    .expect("write viewport COG");
    Arc::new(HashMap::from([("/trace.tif".into(), tiff)]))
}

// Half-open bounds, including suffix reads for sharding_indexed index footers.
fn bounds(header: &str, size: usize) -> Option<(usize, usize)> {
    let (first, last) = header.strip_prefix("bytes=")?.split_once('-')?;
    if first.is_empty() {
        let n = last.parse::<usize>().ok()?;
        return (n > 0).then_some((size.saturating_sub(n), size));
    }
    let start = first.parse().ok()?;
    let end = if last.is_empty() {
        size
    } else {
        last.parse::<usize>().ok()?.saturating_add(1).min(size)
    };
    (start < end).then_some((start, end))
}

async fn serve(
    socket: impl AsyncRead + AsyncWrite + Unpin,
    files: Objects,
    stats: Arc<OriginStats>,
    rtt: Duration,
    rate: u64,
) -> io::Result<()> {
    let mut stream = BufReader::new(socket);
    let mut line = String::new();
    stream.read_line(&mut line).await?;
    let mut words = line.split_whitespace();
    let method = words.next().unwrap_or("").to_owned();
    let path = words.next().unwrap_or("").to_owned();
    let mut range = None;
    loop {
        line.clear();
        if stream.read_line(&mut line).await? == 0 {
            return Ok(());
        }
        if line == "\r\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':')
            && name.eq_ignore_ascii_case("range")
        {
            range = Some(value.trim().to_owned());
        }
    }
    // Charge the entire transfer to the initiating phase, including writes that
    // finish after its tile tasks have completed or been cancelled.
    let stats = &stats.phases[stats.phase.load(Ordering::Acquire)];
    let socket = stream.get_mut();
    if method == "GET" {
        stats.gets.fetch_add(1, Ordering::Relaxed);
    }
    tokio::time::sleep(rtt).await;
    let Some(data) = files.get(&path) else {
        return socket
            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .await;
    };
    let (status, extra, start, end) = if let Some(header) = range {
        let Some((start, end)) = bounds(&header, data.len()) else {
            return socket.write_all(b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
        };
        (
            "206 Partial Content",
            format!(
                "Content-Range: bytes {start}-{}/{}\r\n",
                end - 1,
                data.len()
            ),
            start,
            end,
        )
    } else {
        ("200 OK", String::new(), 0, data.len())
    };
    let headers = format!(
        "HTTP/1.1 {status}\r\n{extra}Content-Length: {}\r\nETag: \"trace-v1\"\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
        end - start
    );
    socket.write_all(headers.as_bytes()).await?;
    if method != "HEAD" {
        let began = tokio::time::Instant::now();
        let mut sent = 0;
        for chunk in data[start..end].chunks(16 * 1024) {
            sent += chunk.len() as u64;
            tokio::time::sleep_until(began + Duration::from_secs_f64(sent as f64 / rate as f64))
                .await;
            let mut remaining = chunk;
            while !remaining.is_empty() {
                let n = socket.write(remaining).await?;
                if n == 0 {
                    return Err(io::ErrorKind::WriteZero.into());
                }
                stats.bytes.fetch_add(n as u64, Ordering::Relaxed);
                remaining = &remaining[n..];
            }
        }
    }
    Ok(())
}

#[derive(Default)]
struct Sample {
    first: f64,
    complete: f64,
    gets: u64,
    bytes: u64,
    rendered_bytes: u64,
    completed_tiles: usize,
}

async fn trace<R: DatasetReader + 'static>(
    reader: Arc<R>,
    stats: &OriginStats,
    rtt: u64,
    kind: &str,
) -> Vec<Sample> {
    // Center-out arrivals with deterministic sub-ms to 5 ms inter-tile jitter.
    const ORDER: [u32; 16] = [5, 6, 9, 10, 1, 2, 4, 7, 8, 11, 13, 14, 0, 3, 12, 15];
    const JITTER: [u64; 8] = [200, 1100, 500, 3200, 800, 5000, 400, 1700];
    let mut samples = Vec::new();
    for (phase, (x, y)) in [(16, 10), (17, 10), (19, 10), (16, 10), (16, 15), (22, 14)]
        .into_iter()
        .enumerate()
    {
        let sparse = phase == 4;
        let cancelled = phase == 5;
        if sparse {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        stats.phase.store(phase + 1, Ordering::Release);
        let start = tokio::time::Instant::now();
        let mut tasks = JoinSet::new();
        let mut delay = Duration::ZERO;
        let arrivals = if sparse { &[0][..] } else { &ORDER[..] };
        for (i, &idx) in arrivals.iter().enumerate() {
            let mut tile = if kind == "rotated-utm" {
                TileCoord {
                    z: 12,
                    x: 657 + x - 16,
                    y: 1582 + y - 10,
                }
            } else {
                TileCoord { z: 5, x, y }
            };
            if cancelled {
                tile = TileCoord {
                    z: tile.z + 1,
                    x: tile.x * 2,
                    y: tile.y * 2,
                };
            }
            tile.x += idx % 4;
            tile.y += idx / 4;
            let mut req = fixtures::tile(tile, 256, ResampleMode::Nearest);
            if matches!(kind, "hillshade" | "svf") {
                req.plan.style = RenderStyle::Dem {
                    band_1based: 1,
                    algorithm: if kind == "svf" {
                        cogzilla_kernel::DemAlgorithm::Svf {
                            radius: 16,
                            directions: 8,
                            z_factor: 1.,
                        }
                    } else {
                        cogzilla_kernel::DemAlgorithm::Hillshade {
                            azimuth_deg: 315.,
                            altitude_deg: 45.,
                            z_factor: 1.,
                        }
                    },
                    rescale: (0., if kind == "svf" { 1. } else { 255. }),
                    colormap: ColormapName::Viridis,
                    math: None,
                };
            }
            let reader = reader.clone();
            tasks.spawn(async move {
                tokio::time::sleep_until(start + delay).await;
                let tile = reader
                    .render(&req.geobox(), &req.plan)
                    .await
                    .expect("viewport render");
                assert!(tile.bytes.starts_with(b"\x89PNG"));
                (start.elapsed().as_secs_f64() * 1e6, tile.bytes.len() as u64)
            });
            delay += Duration::from_micros(JITTER[i % JITTER.len()]);
        }
        let mut times = Vec::new();
        let mut rendered_bytes = 0;
        if cancelled {
            // Discard this entire viewport, including already completed tiles.
            tokio::time::sleep_until(start + Duration::from_millis(rtt + 12)).await;
            tasks.abort_all();
        }
        while let Some(result) = tasks.join_next().await {
            match result {
                Ok((t, bytes)) => {
                    times.push(t);
                    rendered_bytes += bytes;
                }
                Err(e) if cancelled && e.is_cancelled() => (),
                Err(e) => panic!("viewport tile failed: {e}"),
            }
        }
        times.sort_by(f64::total_cmp);
        if !cancelled {
            assert_eq!(times.len(), arrivals.len());
        }
        samples.push(Sample {
            rendered_bytes,
            completed_tiles: times.len(),
            first: times.first().copied().unwrap_or(0.),
            complete: times.last().copied().unwrap_or(0.),
            ..Default::default()
        });
    }
    samples
}

fn check_connection(result: Result<io::Result<()>, tokio::task::JoinError>) {
    if let Err(error) = result.expect("origin task") {
        assert!(
            matches!(
                error.kind(),
                io::ErrorKind::BrokenPipe
                    | io::ErrorKind::ConnectionReset
                    | io::ErrorKind::ConnectionAborted
            ),
            "origin connection: {error}"
        );
    }
}

async fn trial(files: Objects, kind: &str, rtt: u64, window: u64, rate: u64) -> Vec<Sample> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind counting origin");
    let base = format!("http://{}", listener.local_addr().expect("origin address"));
    let (shutdown, mut stop) = oneshot::channel();
    let stats = Arc::new(OriginStats::default());
    let counters = stats.clone();
    let server = tokio::spawn(async move {
        let mut clients = JoinSet::new();
        loop {
            tokio::select! {
                _ = &mut stop => break,
                Some(result) = clients.join_next() => { check_connection(result); }
                incoming = listener.accept() => {
                    let (socket, _) = incoming.expect("origin accept");
                    clients.spawn(serve(socket, files.clone(), counters.clone(), Duration::from_millis(rtt), rate));
                }
            }
        }
        while let Some(result) = clients.join_next().await {
            check_connection(result);
        }
    });
    let window = Duration::from_millis(window);
    let store = CogStore::new(32 << 20).with_adaptive_range_coalescing(window, window);
    let ctx = Arc::new(TilerContext::new(store.clone(), 32 << 20));
    let mut samples = if kind == "zarr" {
        let reader = ctx
            .open_zarr(
                &format!("{base}/trace.zarr"),
                Some("elev"),
                None,
                &ZarrOpenOpts::default_pinned(),
            )
            .await
            .expect("open sharded Zarr");
        trace(reader, &stats, rtt, kind).await
    } else {
        let cog = store
            .open_uri(&format!("{base}/trace.tif"))
            .await
            .expect("open COG");
        trace(
            Arc::new(CogReader::from_opened(ctx, cog)),
            &stats,
            rtt,
            kind,
        )
        .await
    };
    // Include successful writes after cancellation until the origin observes disconnect.
    shutdown.send(()).expect("stop listener");
    server.await.expect("drain origin");
    for (sample, phase) in samples.iter_mut().zip(&stats.phases[1..]) {
        sample.bytes = phase.bytes.load(Ordering::Relaxed);
        sample.gets = phase.gets.load(Ordering::Relaxed);
    }
    samples
}

pub async fn run(args: &Args, metrics: &mut metrics::Metrics) {
    for kind in ["cog", "masked", "rotated-utm", "hillshade", "svf", "zarr"] {
        let files = objects(kind);
        for &rtt in &args.viewport_rtt_ms {
            for &window in &args.viewport_window_ms {
                let mut rounds = Vec::new();
                for _ in 0..args.viewport_rounds {
                    rounds.push(
                        trial(
                            files.clone(),
                            kind,
                            rtt,
                            window,
                            u64::from(args.viewport_mib_s) << 20,
                        )
                        .await,
                    );
                }
                for (i, phase) in PHASES.into_iter().enumerate() {
                    let id = format!("BM-22-{kind}-{phase}-{rtt}ms-window{window}");
                    let phase_samples: Vec<_> = rounds.iter().map(|r| &r[i]).collect();
                    let mean = |sum: u64| sum as f64 / rounds.len() as f64;
                    metrics.add(
                        &id,
                        "origin_gets",
                        mean(phase_samples.iter().map(|s| s.gets).sum()),
                        "requests",
                        false,
                    );
                    let bytes = mean(phase_samples.iter().map(|s| s.bytes).sum());
                    metrics.add(&id, "egress_bytes", bytes, "bytes", false);
                    if phase == "cancelled" {
                        metrics.add(&id, "wasted_bytes", bytes, "bytes", false);
                        metrics.add(
                            &id,
                            "aborted_tiles",
                            mean(
                                phase_samples
                                    .iter()
                                    .map(|s| 16 - s.completed_tiles as u64)
                                    .sum(),
                            ),
                            "tiles",
                            false,
                        );
                    } else {
                        let output_bytes =
                            mean(phase_samples.iter().map(|s| s.rendered_bytes).sum());
                        metrics.add(
                            &id,
                            "origin_bytes_per_rendered_png_byte",
                            bytes / output_bytes,
                            "ratio",
                            false,
                        );
                        metrics.time(
                            &format!("{id}-ttft"),
                            phase_samples.iter().map(|s| s.first).collect(),
                        );
                        let mut completion: Vec<_> =
                            phase_samples.iter().map(|s| s.complete).collect();
                        completion.sort_by(f64::total_cmp);
                        metrics.add(
                            &id,
                            "p95_us",
                            completion[(completion.len() * 95).div_ceil(100) - 1],
                            "us",
                            false,
                        );
                        metrics.time(&id, completion);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_io::{MemoryByteStore, OpenedCog};

    #[tokio::test]
    async fn origin_counts_shard_suffix_bytes_in_the_initiating_phase() {
        use tokio::io::AsyncReadExt;
        let stats = Arc::new(OriginStats::default());
        stats.phase.store(2, Ordering::Release);
        let files = Arc::new(HashMap::from([(
            "/shard".into(),
            Bytes::from_static(b"abcdefgh"),
        )]));
        let (mut client, server) = tokio::io::duplex(1024);
        let task = tokio::spawn(serve(server, files, stats.clone(), Duration::ZERO, 1 << 20));
        client
            .write_all(b"GET /shard HTTP/1.1\r\nHost: localhost\r\nRange: bytes=-3\r\n\r\n")
            .await
            .unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).await.unwrap();
        task.await.unwrap().unwrap();
        assert!(response.starts_with("HTTP/1.1 206"));
        assert!(response.contains("Content-Range: bytes 5-7/8\r\n"));
        assert!(response.ends_with("\r\n\r\nfgh"));
        assert_eq!(stats.phases[2].gets.load(Ordering::Relaxed), 1);
        assert_eq!(stats.phases[2].bytes.load(Ordering::Relaxed), 3);
    }

    #[tokio::test]
    async fn trace_fixtures_contain_real_pixels_in_the_viewport() {
        for kind in ["cog", "masked", "rotated-utm", "zarr"] {
            let files = objects(kind);
            let store = MemoryByteStore::new();
            for (name, data) in files.iter() {
                store.insert(format!("mem://origin{name}"), data.clone());
            }
            let ctx = Arc::new(TilerContext::new(store, 8 << 20));
            let coord = if kind == "rotated-utm" {
                TileCoord {
                    z: 12,
                    x: 659,
                    y: 1584,
                }
            } else {
                TileCoord { z: 5, x: 18, y: 12 }
            };
            let mut req = fixtures::tile(coord, 256, ResampleMode::Nearest);
            req.plan.format = TilerOutputFormat::Raster(OutputFormat::RawF32);
            let output = if kind == "zarr" {
                ctx.open_zarr(
                    "mem://origin/trace.zarr",
                    Some("elev"),
                    None,
                    &ZarrOpenOpts::default_pinned(),
                )
                .await
                .unwrap()
                .render(&req.geobox(), &req.plan)
                .await
                .unwrap()
            } else {
                let index = parse_cog(&files["/trace.tif"]).unwrap();
                assert_eq!(index.full_res().mask_ifd.is_some(), kind == "masked");
                if kind == "rotated-utm" {
                    assert_ne!(index.full_res().pixel_to_crs.b, 0.);
                }
                let cog = Arc::new(OpenedCog::from_index(1, "mem://origin/trace.tif", index));
                CogReader::from_opened(ctx, cog)
                    .render(&req.geobox(), &req.plan)
                    .await
                    .unwrap()
            };
            let values: Vec<_> = output
                .bytes
                .chunks_exact(4)
                .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
                .collect();
            assert!(
                values.iter().any(|v| *v > 100.),
                "{kind} must contain imagery"
            );
            assert_eq!(
                values.iter().any(|v| v.is_nan()),
                kind == "masked",
                "{kind}"
            );
        }
    }
}
