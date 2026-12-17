mod cache;
mod fixtures;
mod kernels;
mod metrics;
mod reproj;
mod routes;
mod viewport_trace;
mod zarr;

use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use clap::Parser;
use cogzilla_codec::decode_tile;
use cogzilla_io::CogStore;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode, SpectralExpr};
use cogzilla_proj::TileCoord;
use cogzilla_server::{TileEngine, serve_listener};
use cogzilla_tiff::parse_cog;
use cogzilla_tiler::{
    CogReader, DatasetReader, MultiCogReader, RenderPath, RenderPlan, RenderStyle, TilerContext,
    TilerOutputFormat, ZarrOpenOpts,
};
use cogzilla_tms::{GeoBox, lookup_tms};
use http_body_util::Full;
use hyper::body::Incoming;
use hyper::header::{ACCEPT_RANGES, CONTENT_LENGTH, CONTENT_RANGE, HeaderValue};
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder as ServerBuilder;
use serde::Serialize;
use tokio::net::TcpListener;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value = "benches/fixtures")]
    fixtures: PathBuf,
    #[arg(long, default_value = "benches/results")]
    results_dir: PathBuf,
    /// Select groups (repeatable). Default: all.
    #[arg(long, value_parser = ["cog","zarr","mosaic","stats","reproj","cache","gpu","kernels","viewport","all"])]
    group: Vec<String>,
    /// Origin round-trip delays for viewport traces, in milliseconds.
    #[arg(long, value_delimiter = ',', default_value = "5,25,80")]
    viewport_rtt_ms: Vec<u64>,
    /// Range batching windows to compare at each RTT.
    #[arg(long, value_delimiter = ',', default_value = "0,3,10,20")]
    viewport_window_ms: Vec<u64>,
    /// Per-connection body bandwidth cap in MiB/s.
    #[arg(long, default_value_t = 16, value_parser=clap::value_parser!(u32).range(1..))]
    viewport_mib_s: u32,
    /// Independent cold starts per viewport configuration.
    #[arg(long, default_value_t = 10, value_parser=clap::value_parser!(u32).range(1..))]
    viewport_rounds: u32,
    /// Resident block count for a targeted eviction-cardinality trial.
    #[arg(long, value_parser=clap::value_parser!(u32).range(4..=1000000))]
    cache_entries: Option<u32>,
    /// Mixed-load rounds per temperature in BM-19 (one round exercises four routes).
    #[arg(long,default_value_t=4,value_parser=clap::value_parser!(u32).range(1..))]
    soak_rounds: u32,
    /// Stop starting benchmark sections after this wall-clock budget.
    #[arg(long)]
    max_seconds: Option<u64>,
    #[arg(skip = Instant::now())]
    started: Instant,
    /// Run only fast, reproducible counter cases.
    #[arg(long)]
    deterministic_only: bool,
    /// Write unified metric records for the performance ratchet.
    #[arg(long)]
    schema_json: Option<PathBuf>,
    /// Optional directory to dump raw f32 + PNG tiles for GDAL pixel parity verification
    #[arg(long, conflicts_with = "deterministic_only")]
    dump_parity: Option<PathBuf>,
    /// Optional benchmark ID filter(s), e.g. `--only BM-13` or `--only BM-13,BM-14`
    #[arg(long, value_delimiter = ',')]
    only: Vec<String>,
}

impl Args {
    fn should_run(&self, section_id: &str) -> bool {
        let group = metrics::group(section_id);
        if self
            .max_seconds
            .is_some_and(|s| self.started.elapsed().as_secs() >= s)
            || (self.deterministic_only && !matches!(group, "zarr" | "cache"))
            || !(self.group.is_empty() || self.group.iter().any(|g| g == "all" || g == group))
        {
            return false;
        }
        if self.only.is_empty() {
            return true;
        }
        let sec = section_id.to_ascii_uppercase();
        self.only.iter().any(|raw| {
            let f = raw.trim().to_ascii_uppercase();
            !f.is_empty()
                && (sec == f
                    || sec.starts_with(&format!("{f}-"))
                    || f.starts_with(&format!("{sec}-")))
        })
    }
}

#[derive(Serialize)]
struct BenchResult {
    id: String,
    name: String,
    median_us: f64,
    p99_us: f64,
    throughput_note: String,
    extra: serde_json::Value,
}

fn summarize_us(mut samples: Vec<f64>) -> (f64, f64) {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    summarize_sorted_us(&samples)
}

fn summarize_sorted_us(samples: &[f64]) -> (f64, f64) {
    let n = samples.len();
    let median = if n.is_multiple_of(2) {
        (samples[n / 2 - 1] + samples[n / 2]) * 0.5
    } else {
        samples[n / 2]
    };
    let p99 = samples[((n as f64) * 0.99).min((n - 1) as f64) as usize];
    (median, p99)
}

#[derive(Clone)]
struct BenchTile {
    tile: TileCoord,
    tile_size: u32,
    plan: RenderPlan,
}

impl BenchTile {
    fn new(
        tile: TileCoord,
        tile_size: u32,
        style: RenderStyle,
        resample: ResampleMode,
        format: OutputFormat,
    ) -> Self {
        let mut plan = RenderPlan::new(style, TilerOutputFormat::Raster(format));
        plan.resample = resample;
        Self {
            tile,
            tile_size,
            plan,
        }
    }

    fn geobox(&self) -> GeoBox {
        let tms = lookup_tms("WebMercatorQuad").unwrap();
        GeoBox::from_tms_tile(
            tms,
            self.tile.z,
            self.tile.x,
            self.tile.y,
            Some(self.tile_size),
        )
        .unwrap()
    }
}

async fn bench_tile_sync(
    engine: &TileEngine,
    cog: &Arc<cogzilla_io::OpenedCog>,
    req: &BenchTile,
    iters: usize,
    clear_cache_each: bool,
) -> (f64, f64, usize) {
    let reader = CogReader::from_opened(Arc::clone(&engine.tiler), Arc::clone(cog));
    let geobox = req.geobox();
    // Warmup
    let mut last_len = 0usize;
    for _ in 0..5 {
        if clear_cache_each {
            engine.store.cache.clear();
        }
        let out = reader.render(&geobox, &req.plan).await.unwrap();
        assert_ne!(out.path, RenderPath::Generic);
        last_len = out.bytes.len();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        if clear_cache_each {
            engine.store.cache.clear();
        }
        let t0 = Instant::now();
        let out = reader.render(&geobox, &req.plan).await.unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6;
        last_len = out.bytes.len();
        samples.push(us);
    }
    let (med, p99) = summarize_us(samples);
    (med, p99, last_len)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PathExpectation {
    NonGeneric,
    Passthrough,
    NonPassthrough,
}

/// Benchmark `CogReader::render` on the exact same fixture/tile/style as `bench_tile_sync`,
/// asserting non-`Generic` execution path (or exact `Passthrough` / disqualified `NonPassthrough`)
/// on every timed render, and returning `(median_us, p99_us, last_len, path, timed_decodes)`.
#[allow(clippy::too_many_arguments)]
async fn bench_reader_route_with_ctx<S: cogzilla_tiler::CogBlockStore + 'static>(
    ctx: &Arc<cogzilla_tiler::TilerContext<S>>,
    clear_cache: &impl Fn(),
    cog: &Arc<cogzilla_io::OpenedCog>,
    req: &BenchTile,
    iters: usize,
    clear_cache_each: bool,
    expect: PathExpectation,
    expected_bytes: Option<&[u8]>,
) -> (f64, f64, usize, RenderPath, u64) {
    use std::sync::atomic::Ordering;

    let reader = CogReader::from_opened(Arc::clone(ctx), Arc::clone(cog));
    let geobox = req.geobox();

    let assert_path = |out: &cogzilla_tiler::EncodedOutput| {
        assert_ne!(
            out.path,
            RenderPath::Generic,
            "CogReader::render fell back to RenderPath::Generic"
        );
        match expect {
            PathExpectation::NonGeneric => {}
            PathExpectation::Passthrough => {
                assert_eq!(
                    out.path,
                    RenderPath::Passthrough,
                    "expected RenderPath::Passthrough for aligned JPEG/WebP tile"
                );
            }
            PathExpectation::NonPassthrough => {
                assert_ne!(
                    out.path,
                    RenderPath::Passthrough,
                    "expected disqualified JPEG/WebP tile to avoid RenderPath::Passthrough"
                );
            }
        }
        if let Some(expected) = expected_bytes {
            assert_eq!(
                out.bytes.as_ref(),
                expected,
                "passthrough bytes must match compressed source tile verbatim"
            );
        }
    };

    if clear_cache_each {
        clear_cache();
    }
    let first = reader.render(&geobox, &req.plan).await.unwrap();
    assert_path(&first);
    let path = first.path;

    // Warmup
    let mut last_len = first.bytes.len();
    for _ in 0..5 {
        if clear_cache_each {
            clear_cache();
        }
        let out = reader.render(&geobox, &req.plan).await.unwrap();
        assert_path(&out);
        last_len = out.bytes.len();
    }
    let decodes_before = ctx.block_cache.misses.load(Ordering::Relaxed);
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        if clear_cache_each {
            clear_cache();
        }
        let t0 = Instant::now();
        let out = reader.render(&geobox, &req.plan).await.unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6;
        assert_path(&out);
        last_len = out.bytes.len();
        samples.push(us);
    }
    let timed_decodes = ctx.block_cache.misses.load(Ordering::Relaxed) - decodes_before;
    let (med, p99) = summarize_us(samples);
    (med, p99, last_len, path, timed_decodes)
}

async fn bench_reader_route(
    engine: &Arc<TileEngine>,
    cog: &Arc<cogzilla_io::OpenedCog>,
    req: &BenchTile,
    iters: usize,
    clear_cache_each: bool,
    expect: PathExpectation,
) -> (f64, f64, usize, RenderPath) {
    let (med, p99, len, path, _decodes) = bench_reader_route_with_ctx(
        &engine.tiler,
        &|| {
            engine.store.cache.clear();
            engine.store.raw_cache.clear();
        },
        cog,
        req,
        iters,
        clear_cache_each,
        expect,
        None,
    )
    .await;
    (med, p99, len, path)
}

/// Mock HTTP Range server with injected per-request RTT for BM-08.
async fn start_delayed_range_server(
    file_bytes: Arc<Vec<u8>>,
    rtt_ms: u64,
) -> (String, Arc<AtomicU64>, Arc<AtomicU64>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let req_count = Arc::new(AtomicU64::new(0));
    let bytes_sent = Arc::new(AtomicU64::new(0));
    let rc = req_count.clone();
    let bs = bytes_sent.clone();

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let _ = stream.set_nodelay(true);
            let io = TokioIo::new(stream);
            let data = file_bytes.clone();
            let rc = rc.clone();
            let bs = bs.clone();
            tokio::spawn(async move {
                let svc = service_fn(move |req: Request<Incoming>| {
                    let data = data.clone();
                    let rc = rc.clone();
                    let bs = bs.clone();
                    async move {
                        rc.fetch_add(1, Ordering::Relaxed);
                        if rtt_ms > 0 {
                            tokio::time::sleep(Duration::from_millis(rtt_ms)).await;
                        }
                        let total = data.len();
                        let range = req
                            .headers()
                            .get("range")
                            .and_then(|v| v.to_str().ok())
                            .and_then(|s| s.strip_prefix("bytes="));
                        if let Some(r) = range
                            && let Some((a, b)) = r.split_once('-')
                        {
                            let start: usize = a.parse().unwrap_or(0);
                            let end_incl: usize = b.parse().unwrap_or(total - 1).min(total - 1);
                            let slice = if start <= end_incl && start < total {
                                &data[start..=end_incl]
                            } else {
                                &[]
                            };
                            bs.fetch_add(slice.len() as u64, Ordering::Relaxed);
                            let mut resp = Response::new(Full::new(Bytes::copy_from_slice(slice)));
                            *resp.status_mut() = StatusCode::PARTIAL_CONTENT;
                            resp.headers_mut()
                                .insert(ACCEPT_RANGES, HeaderValue::from_static("bytes"));
                            resp.headers_mut().insert(
                                CONTENT_RANGE,
                                HeaderValue::from_str(&format!("bytes {start}-{end_incl}/{total}"))
                                    .unwrap(),
                            );
                            resp.headers_mut().insert(
                                CONTENT_LENGTH,
                                HeaderValue::from_str(&slice.len().to_string()).unwrap(),
                            );
                            return Ok::<_, Infallible>(resp);
                        }
                        bs.fetch_add(total as u64, Ordering::Relaxed);
                        Ok::<_, Infallible>(Response::new(Full::new(Bytes::copy_from_slice(&data))))
                    }
                });
                let _ = ServerBuilder::new(TokioExecutor::new())
                    .serve_connection(io, svc)
                    .await;
            });
        }
    });

    (format!("http://{addr}/mercator.tif"), req_count, bytes_sent)
}

#[tokio::main]
async fn main() {
    let args = Args::parse();
    std::fs::create_dir_all(&args.results_dir).unwrap();
    let mut results: Vec<BenchResult> = Vec::new();

    println!("=== COGMark Benchmark Suite (cogzilla Rust+SIMD) ===");

    // ------------------------------------------------------------------------
    // BM-01: ColdHeader
    // ------------------------------------------------------------------------
    if args.should_run("BM-01") {
        let path = args.fixtures.join("mercator_4k_zstd_p3.tif");
        let bytes = std::fs::read(&path).unwrap();
        for _ in 0..20 {
            let _ = std::hint::black_box(parse_cog(&bytes).unwrap());
        }
        let mut samples = Vec::with_capacity(500);
        for _ in 0..500 {
            let t0 = Instant::now();
            let cog = parse_cog(&bytes).unwrap();
            std::hint::black_box(&cog);
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        let (med, p99) = summarize_us(samples);
        println!(
            "BM-01 ColdHeader (5 IFDs, in-memory header parse): median={med:.2} us  p99={p99:.2} us"
        );
        results.push(BenchResult {
            id: "BM-01".into(),
            name: "ColdHeader (in-memory header parse)".into(),
            median_us: med,
            p99_us: p99,
            throughput_note: format!("{:.0} parses/s", 1e6 / med),
            extra: serde_json::json!({"ifds": 5}),
        });
    }

    // ------------------------------------------------------------------------
    // BM-02: UnshufflePred3 (all 8 codec x predictor combinations, 512x512 f32 = 1 MiB)
    // ------------------------------------------------------------------------
    if args.should_run("BM-02") {
        let codecs = [
            ("NONE_P1", "codec_none_p1.tif"),
            ("DEFLATE_P1", "codec_deflate_p1.tif"),
            ("DEFLATE_P2", "codec_deflate_p2.tif"),
            ("DEFLATE_P3", "codec_deflate_p3.tif"),
            ("ZSTD_P1", "codec_zstd_p1.tif"),
            ("ZSTD_P3", "codec_zstd_p3.tif"),
            ("LZW_P1", "codec_lzw_p1.tif"),
            ("LZW_P3", "codec_lzw_p3.tif"),
        ];
        for (label, fname) in codecs {
            let bytes = std::fs::read(args.fixtures.join(fname)).unwrap();
            let cog = parse_cog(&bytes).unwrap();
            let ifd = cog.full_res();
            let (off, len) = ifd.tile_byte_range(0, 0, 0).unwrap();
            let slice = &bytes[off as usize..(off as usize + len as usize)];
            for _ in 0..10 {
                let _ = std::hint::black_box(decode_tile(slice, &ifd.layout, cog.nodata).unwrap());
            }
            let mut samples = Vec::with_capacity(200);
            for _ in 0..200 {
                let t0 = Instant::now();
                let d = decode_tile(slice, &ifd.layout, cog.nodata).unwrap();
                std::hint::black_box(&d);
                samples.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            let (med, p99) = summarize_us(samples);
            let gb_s = (1048576.0 / (med * 1e-6)) / 1e9;
            println!(
                "BM-02 UnshufflePred3 [{label:10}]: median={med:7.1} us  p99={p99:7.1} us  ({gb_s:.2} GB/s)"
            );
            results.push(BenchResult {
                id: format!("BM-02-{label}"),
                name: format!("UnshufflePred3 ({label})"),
                median_us: med,
                p99_us: p99,
                throughput_note: format!("{gb_s:.2} GB/s"),
                extra: serde_json::json!({"compressed_bytes": len, "raw_bytes": 1048576}),
            });
        }
    }

    // Shared TileEngine for BM-03..BM-07 and BM-09..BM-12
    let need_shared_engine = args.dump_parity.is_some()
        || [
            "BM-03", "BM-04", "BM-05", "BM-06", "BM-07", "BM-09", "BM-10", "BM-11", "BM-12",
        ]
        .iter()
        .any(|id| args.should_run(id));
    let shared = if need_shared_engine {
        let engine = Arc::new(TileEngine::new(512 * 1024 * 1024));
        let cog_merc = engine
            .store
            .register_local("mercator", args.fixtures.join("mercator_4k_zstd_p3.tif"))
            .unwrap();
        let cog_4326 = engine
            .store
            .register_local("geo4326", args.fixtures.join("geo4326_4k_deflate_p3.tif"))
            .unwrap();
        let cog_sat = engine
            .store
            .register_local(
                "sat_rgb",
                args.fixtures.join("satellite_utm10n_rgb_zstd_p3.tif"),
            )
            .unwrap();
        let cog_utm_lzw = engine
            .store
            .register_local("utm_lzw", args.fixtures.join("utm10n_2k_lzw_p3.tif"))
            .unwrap();
        let cog_albers = engine
            .store
            .register_local("albers", args.fixtures.join("albers5070_2k_zstd_p3.tif"))
            .unwrap();
        let cog_coast = engine
            .store
            .register_local(
                "coastal",
                args.fixtures.join("coastal_sparse_4k_zstd_p3.tif"),
            )
            .unwrap();
        Some((
            engine,
            cog_merc,
            cog_4326,
            cog_sat,
            cog_utm_lzw,
            cog_albers,
            cog_coast,
        ))
    } else {
        None
    };

    let merc_tile = TileCoord::new(12, 657, 1582);

    if let Some((engine, cog_merc, cog_4326, cog_sat, cog_utm_lzw, cog_albers, cog_coast)) =
        shared.clone()
    {
        // Optional parity dump for GDAL oracle comparison
        if let Some(dump_dir) = &args.dump_parity {
            std::fs::create_dir_all(dump_dir).unwrap();
            let dumps: Vec<(&str, &Arc<cogzilla_io::OpenedCog>, BenchTile)> = vec![
                (
                    "mercator_z12_f32.bin",
                    &cog_merc,
                    BenchTile::new(
                        TileCoord::new(12, 657, 1582),
                        256,
                        RenderStyle::SingleBand {
                            band_1based: 1,
                            rescale: (0.0, 1000.0),
                            colormap: ColormapName::Viridis,
                        },
                        ResampleMode::Bilinear,
                        OutputFormat::RawF32,
                    ),
                ),
                (
                    "mercator_z12.png",
                    &cog_merc,
                    BenchTile::new(
                        TileCoord::new(12, 657, 1582),
                        256,
                        RenderStyle::SingleBand {
                            band_1based: 1,
                            rescale: (0.0, 1000.0),
                            colormap: ColormapName::Viridis,
                        },
                        ResampleMode::Bilinear,
                        OutputFormat::Png,
                    ),
                ),
                (
                    "geo4326_z12_f32.bin",
                    &cog_4326,
                    BenchTile::new(
                        TileCoord::new(12, 657, 1583),
                        256,
                        RenderStyle::SingleBand {
                            band_1based: 1,
                            rescale: (0.0, 1000.0),
                            colormap: ColormapName::Viridis,
                        },
                        ResampleMode::Bilinear,
                        OutputFormat::RawF32,
                    ),
                ),
                (
                    "sat_utm10n_rgb_z12_f32.bin",
                    &cog_sat,
                    BenchTile::new(
                        TileCoord::new(12, 652, 1583),
                        256,
                        RenderStyle::Rgb {
                            require_all_valid: false,
                            bands_1based: [1, 2, 3],
                            rescale_min: [0.0; 3],
                            rescale_max: [0.35; 3],
                        },
                        ResampleMode::Bilinear,
                        OutputFormat::RawF32,
                    ),
                ),
                (
                    "sat_utm10n_ndvi_z12_f32.bin",
                    &cog_sat,
                    BenchTile::new(
                        TileCoord::new(12, 652, 1583),
                        256,
                        RenderStyle::Spectral {
                            expr: SpectralExpr::NormalizedDiff,
                            bands_1based: [1, 2, 3, 4],
                            rescale: (-0.5, 0.5),
                            colormap: ColormapName::Ndvi,
                        },
                        ResampleMode::Bilinear,
                        OutputFormat::RawF32,
                    ),
                ),
                (
                    "albers5070_z12_f32.bin",
                    &cog_albers,
                    BenchTile::new(
                        TileCoord::new(12, 662, 1595),
                        256,
                        RenderStyle::SingleBand {
                            band_1based: 1,
                            rescale: (0.0, 1000.0),
                            colormap: ColormapName::Viridis,
                        },
                        ResampleMode::Bilinear,
                        OutputFormat::RawF32,
                    ),
                ),
            ];
            for (fname, cog, treq) in dumps {
                let reader = CogReader::from_opened(Arc::clone(&engine.tiler), Arc::clone(cog));
                let out = reader.render(&treq.geobox(), &treq.plan).await.unwrap();
                std::fs::write(dump_dir.join(fname), &out.bytes).unwrap();
            }
            println!("Dumped parity tiles to {}", dump_dir.display());
        }

        // ------------------------------------------------------------------------
        // BM-03: NativeMercator (PNG, WebP lossy, WebP lossless, Raw f32 - warm & cold)
        // ------------------------------------------------------------------------
        if args.should_run("BM-03") {
            for (label, fmt) in [
                ("PNG", OutputFormat::Png),
                (
                    "WebP_Lossy82",
                    OutputFormat::Webp {
                        quality: Some(82.0),
                    },
                ),
                ("WebP_Lossless", OutputFormat::Webp { quality: None }),
                ("RawF32", OutputFormat::RawF32),
            ] {
                let req = BenchTile::new(
                    merc_tile,
                    256,
                    RenderStyle::SingleBand {
                        band_1based: 1,
                        rescale: (0.0, 1000.0),
                        colormap: ColormapName::Viridis,
                    },
                    ResampleMode::Bilinear,
                    fmt,
                );
                let (med_cold, p99_cold, bytes_len) =
                    bench_tile_sync(&engine, &cog_merc, &req, 80, true).await;
                let (med_warm, p99_warm, _) =
                    bench_tile_sync(&engine, &cog_merc, &req, 200, false).await;
                println!(
                    "BM-03 NativeMercator [{label:13}]: cold={med_cold:7.1} us  warm={med_warm:6.1} us  (size={bytes_len} B)"
                );
                results.push(BenchResult {
                    id: format!("BM-03-{label}-cold"),
                    name: format!("NativeMercator {label} (cold)"),
                    median_us: med_cold,
                    p99_us: p99_cold,
                    throughput_note: format!("{:.0} tiles/s/core", 1e6 / med_cold),
                    extra: serde_json::json!({"bytes": bytes_len}),
                });
                results.push(BenchResult {
                    id: format!("BM-03-{label}-warm"),
                    name: format!("NativeMercator {label} (warm)"),
                    median_us: med_warm,
                    p99_us: p99_warm,
                    throughput_note: format!("{:.0} tiles/s/core", 1e6 / med_warm),
                    extra: serde_json::json!({"bytes": bytes_len}),
                });
            }
        }

        // ------------------------------------------------------------------------
        // BM-04: Reproj4326 (EPSG:4326 DEFLATE+Pred3 -> Web Mercator PNG & RawF32)
        // ------------------------------------------------------------------------
        if args.should_run("BM-04") {
            let req = BenchTile::new(
                TileCoord::new(12, 657, 1583),
                256,
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 1000.0),
                    colormap: ColormapName::Viridis,
                },
                ResampleMode::Bilinear,
                OutputFormat::Png,
            );
            let (med_cold, p99_cold, sz) =
                bench_tile_sync(&engine, &cog_4326, &req, 60, true).await;
            let (med_warm, p99_warm, _) =
                bench_tile_sync(&engine, &cog_4326, &req, 200, false).await;
            println!(
                "BM-04 Reproj4326 [PNG]: cold={med_cold:7.1} us  warm={med_warm:6.1} us  (size={sz} B)"
            );
            results.push(BenchResult {
                id: "BM-04-cold".into(),
                name: "Reproj4326 PNG (cold)".into(),
                median_us: med_cold,
                p99_us: p99_cold,
                throughput_note: format!("{:.0} tiles/s/core", 1e6 / med_cold),
                extra: serde_json::json!({"bytes": sz}),
            });
            results.push(BenchResult {
                id: "BM-04-warm".into(),
                name: "Reproj4326 PNG (warm)".into(),
                median_us: med_warm,
                p99_us: p99_warm,
                throughput_note: format!("{:.0} tiles/s/core", 1e6 / med_warm),
                extra: serde_json::json!({"bytes": sz}),
            });
        }

        // ------------------------------------------------------------------------
        // BM-05: ReprojProjected (Satellite 3-band UTM 10N RGB, UTM LZW, Albers 5070)
        // ------------------------------------------------------------------------
        if args.should_run("BM-05") {
            let req_sat_png = BenchTile::new(
                TileCoord::new(12, 652, 1583),
                256,
                RenderStyle::Rgb {
                    require_all_valid: false,
                    bands_1based: [1, 2, 3],
                    rescale_min: [0.0; 3],
                    rescale_max: [0.35; 3],
                },
                ResampleMode::Bilinear,
                OutputFormat::Png,
            );
            let (mc, pc, sz) = bench_tile_sync(&engine, &cog_sat, &req_sat_png, 50, true).await;
            let (mw, pw, _) = bench_tile_sync(&engine, &cog_sat, &req_sat_png, 150, false).await;
            println!(
                "BM-05a Satellite UTM10N 3-band RGB [PNG]: cold={mc:7.1} us  warm={mw:6.1} us  (size={sz} B)"
            );
            results.push(BenchResult {
                id: "BM-05a-SatRGB-PNG-cold".into(),
                name: "Satellite UTM10N RGB PNG (cold)".into(),
                median_us: mc,
                p99_us: pc,
                throughput_note: format!("{:.0} tiles/s/core", 1e6 / mc),
                extra: serde_json::json!({"bytes": sz}),
            });
            results.push(BenchResult {
                id: "BM-05a-SatRGB-PNG-warm".into(),
                name: "Satellite UTM10N RGB PNG (warm)".into(),
                median_us: mw,
                p99_us: pw,
                throughput_note: format!("{:.0} tiles/s/core", 1e6 / mw),
                extra: serde_json::json!({"bytes": sz}),
            });

            let req_utm_lzw = BenchTile::new(
                TileCoord::new(12, 652, 1583),
                256,
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 0.35),
                    colormap: ColormapName::Viridis,
                },
                ResampleMode::Bilinear,
                OutputFormat::Png,
            );
            let (mc, pc, sz) = bench_tile_sync(&engine, &cog_utm_lzw, &req_utm_lzw, 50, true).await;
            let (mw, pw, _) =
                bench_tile_sync(&engine, &cog_utm_lzw, &req_utm_lzw, 150, false).await;
            println!(
                "BM-05b UTM10N LZW+Pred3 [PNG]:            cold={mc:7.1} us  warm={mw:6.1} us  (size={sz} B)"
            );
            results.push(BenchResult {
                id: "BM-05b-UTM-LZW-cold".into(),
                name: "UTM10N LZW+Pred3 PNG (cold)".into(),
                median_us: mc,
                p99_us: pc,
                throughput_note: format!("{:.0} tiles/s/core", 1e6 / mc),
                extra: serde_json::json!({"bytes": sz}),
            });
            results.push(BenchResult {
                id: "BM-05b-UTM-LZW-warm".into(),
                name: "UTM10N LZW+Pred3 PNG (warm)".into(),
                median_us: mw,
                p99_us: pw,
                throughput_note: format!("{:.0} tiles/s/core", 1e6 / mw),
                extra: serde_json::json!({"bytes": sz}),
            });

            let req_alb = BenchTile::new(
                TileCoord::new(12, 662, 1595),
                256,
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 1000.0),
                    colormap: ColormapName::Viridis,
                },
                ResampleMode::Bilinear,
                OutputFormat::Png,
            );
            let (mc, pc, sz) = bench_tile_sync(&engine, &cog_albers, &req_alb, 50, true).await;
            let (mw, pw, _) = bench_tile_sync(&engine, &cog_albers, &req_alb, 150, false).await;
            println!(
                "BM-05c Albers EPSG:5070 [PNG]:            cold={mc:7.1} us  warm={mw:6.1} us  (size={sz} B)"
            );
            results.push(BenchResult {
                id: "BM-05c-Albers-cold".into(),
                name: "Albers 5070 PNG (cold)".into(),
                median_us: mc,
                p99_us: pc,
                throughput_note: format!("{:.0} tiles/s/core", 1e6 / mc),
                extra: serde_json::json!({"bytes": sz}),
            });
            results.push(BenchResult {
                id: "BM-05c-Albers-warm".into(),
                name: "Albers 5070 PNG (warm)".into(),
                median_us: mw,
                p99_us: pw,
                throughput_note: format!("{:.0} tiles/s/core", 1e6 / mw),
                extra: serde_json::json!({"bytes": sz}),
            });

            let req_ndvi = BenchTile::new(
                TileCoord::new(12, 652, 1583),
                256,
                RenderStyle::Spectral {
                    expr: SpectralExpr::NormalizedDiff,
                    bands_1based: [1, 2, 3, 4],
                    rescale: (-0.5, 0.5),
                    colormap: ColormapName::Ndvi,
                },
                ResampleMode::Bilinear,
                OutputFormat::Png,
            );
            let (mc, pc, sz) = bench_tile_sync(&engine, &cog_sat, &req_ndvi, 50, true).await;
            let (mw, pw, _) = bench_tile_sync(&engine, &cog_sat, &req_ndvi, 150, false).await;
            println!(
                "BM-05d Satellite Fused NDVI [PNG]:        cold={mc:7.1} us  warm={mw:6.1} us  (size={sz} B)"
            );
            results.push(BenchResult {
                id: "BM-05d-FusedNDVI-cold".into(),
                name: "Satellite Fused NDVI PNG (cold)".into(),
                median_us: mc,
                p99_us: pc,
                throughput_note: format!("{:.0} tiles/s/core", 1e6 / mc),
                extra: serde_json::json!({"bytes": sz}),
            });
            results.push(BenchResult {
                id: "BM-05d-FusedNDVI-warm".into(),
                name: "Satellite Fused NDVI PNG (warm)".into(),
                median_us: mw,
                p99_us: pw,
                throughput_note: format!("{:.0} tiles/s/core", 1e6 / mw),
                extra: serde_json::json!({"bytes": sz}),
            });
        }

        // ------------------------------------------------------------------------
        // BM-06: SparseCoastline (32-tile mixed 50% NaN ocean + 50% land viewport)
        // ------------------------------------------------------------------------
        if args.should_run("BM-06") {
            engine.store.cache.clear();
            let mut tiles = Vec::with_capacity(32);
            for y in 1581..1585 {
                for x in 654..662 {
                    tiles.push(TileCoord::new(12, x, y));
                }
            }
            let coast_reader =
                CogReader::from_opened(Arc::clone(&engine.tiler), Arc::clone(&cog_coast));
            let coast_plan = RenderPlan::new(
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 1000.0),
                    colormap: ColormapName::Viridis,
                },
                TilerOutputFormat::Raster(OutputFormat::Png),
            );
            let tms = lookup_tms("WebMercatorQuad").unwrap();
            let geoboxes: Vec<GeoBox> = tiles
                .iter()
                .map(|t| GeoBox::from_tms_tile(tms, t.z, t.x, t.y, Some(256)).unwrap())
                .collect();
            // Warmup once
            for gb in &geoboxes {
                let _ = coast_reader.render(gb, &coast_plan).await.unwrap();
            }
            let mut samples = Vec::with_capacity(60);
            for _ in 0..60 {
                let t0 = Instant::now();
                for gb in &geoboxes {
                    let out = coast_reader.render(gb, &coast_plan).await.unwrap();
                    std::hint::black_box(&out.bytes);
                }
                samples.push(t0.elapsed().as_secs_f64() * 1e6 / 32.0);
            }
            let (med, p99) = summarize_us(samples);
            println!(
                "BM-06 SparseCoastline (50% empty, avg/tile): median={med:6.1} us  p99={p99:6.1} us"
            );
            results.push(BenchResult {
                id: "BM-06".into(),
                name: "SparseCoastline (avg/tile)".into(),
                median_us: med,
                p99_us: p99,
                throughput_note: format!("{:.0} tiles/s/core", 1e6 / med),
                extra: serde_json::json!({"tiles": 32}),
            });
        }

        // ------------------------------------------------------------------------
        // BM-07: PanBurst32 (End-to-End HTTP server, 32 concurrent tiles across all cores)
        // ------------------------------------------------------------------------
        if args.should_run("BM-07") {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let srv_eng = engine.clone();
            tokio::spawn(async move {
                let _ = serve_listener(srv_eng, listener).await;
            });

            let client = reqwest::Client::builder()
                .pool_max_idle_per_host(64)
                .tcp_nodelay(true)
                .build()
                .unwrap();

            let mut urls_merc = Vec::with_capacity(32);
            for y in 1581..1585 {
                for x in 654..662 {
                    urls_merc.push(format!(
                    "http://{addr}/tiles/mercator/12/{x}/{y}.png?rescale=0,1000&colormap=viridis&resampling=bilinear"
                ));
                }
            }

            // Cold burst (tests singleflight deduplication + parallel decode!)
            engine.store.cache.clear();
            let t0 = Instant::now();
            let mut js = tokio::task::JoinSet::new();
            for u in &urls_merc {
                let c = client.clone();
                let u = u.clone();
                js.spawn(async move {
                    let r = c.get(&u).send().await.unwrap();
                    assert_eq!(r.status().as_u16(), 200);
                    r.bytes().await.unwrap().len()
                });
            }
            while js.join_next().await.is_some() {}
            let cold_burst_ms = t0.elapsed().as_secs_f64() * 1e3;

            // Warm sustained HTTP burst: 50 rounds of 32 concurrent requests = 1,600 tiles
            let rounds = 50usize;
            let t_start = Instant::now();
            for _ in 0..rounds {
                let mut js = tokio::task::JoinSet::new();
                for u in &urls_merc {
                    let c = client.clone();
                    let u = u.clone();
                    js.spawn(async move {
                        let r = c.get(&u).send().await.unwrap();
                        r.bytes().await.unwrap().len()
                    });
                }
                while js.join_next().await.is_some() {}
            }
            let elapsed_s = t_start.elapsed().as_secs_f64();
            let qps = ((rounds * 32) as f64) / elapsed_s;
            let avg_burst_ms = (elapsed_s * 1e3) / (rounds as f64);
            println!(
                "BM-07 PanBurst32 HTTP [Mercator PNG]: cold_32={cold_burst_ms:.2} ms  warm_32={avg_burst_ms:.2} ms  ({qps:.0} tiles/sec)"
            );
            results.push(BenchResult {
            id: "BM-07-HTTP-Mercator".into(),
            name: "PanBurst32 HTTP Mercator PNG".into(),
            median_us: avg_burst_ms * 1000.0,
            p99_us: cold_burst_ms * 1000.0,
            throughput_note: format!("{qps:.0} tiles/sec"),
            extra: serde_json::json!({"cold_32_ms": cold_burst_ms, "warm_32_ms": avg_burst_ms, "qps": qps}),
        });

            // Satellite 3-band UTM10N RGB HTTP burst
            let mut urls_sat = Vec::with_capacity(32);
            for y in 3164..3168 {
                for x in 1301..1309 {
                    urls_sat.push(format!(
                    "http://{addr}/tiles/sat_rgb/13/{x}/{y}.png?bidx=1,2,3&rescale=0,0.35&resampling=bilinear"
                ));
                }
            }
            engine.store.cache.clear();
            let t0 = Instant::now();
            let mut js = tokio::task::JoinSet::new();
            for u in &urls_sat {
                let c = client.clone();
                let u = u.clone();
                js.spawn(async move {
                    let r = c.get(&u).send().await.unwrap();
                    assert_eq!(r.status().as_u16(), 200);
                    r.bytes().await.unwrap().len()
                });
            }
            while js.join_next().await.is_some() {}
            let sat_cold_ms = t0.elapsed().as_secs_f64() * 1e3;

            let rounds_sat = 30usize;
            let t_start = Instant::now();
            for _ in 0..rounds_sat {
                let mut js = tokio::task::JoinSet::new();
                for u in &urls_sat {
                    let c = client.clone();
                    let u = u.clone();
                    js.spawn(async move {
                        let r = c.get(&u).send().await.unwrap();
                        r.bytes().await.unwrap().len()
                    });
                }
                while js.join_next().await.is_some() {}
            }
            let elapsed_s = t_start.elapsed().as_secs_f64();
            let sat_qps = ((rounds_sat * 32) as f64) / elapsed_s;
            let sat_warm_ms = (elapsed_s * 1e3) / (rounds_sat as f64);
            println!(
                "BM-07 PanBurst32 HTTP [Sat RGB PNG]:  cold_32={sat_cold_ms:.2} ms  warm_32={sat_warm_ms:.2} ms  ({sat_qps:.0} tiles/sec)"
            );
            results.push(BenchResult {
            id: "BM-07-HTTP-SatRGB".into(),
            name: "PanBurst32 HTTP Satellite UTM10N RGB PNG".into(),
            median_us: sat_warm_ms * 1000.0,
            p99_us: sat_cold_ms * 1000.0,
            throughput_note: format!("{sat_qps:.0} tiles/sec"),
            extra: serde_json::json!({"cold_32_ms": sat_cold_ms, "warm_32_ms": sat_warm_ms, "qps": sat_qps}),
        });
        }
    }

    // ------------------------------------------------------------------------
    // BM-08: RemoteRangeRTT (Injected 20ms per HTTP Range RTT)
    // ------------------------------------------------------------------------
    if args.should_run("BM-08") {
        let file_bytes =
            Arc::new(std::fs::read(args.fixtures.join("mercator_4k_zstd_p3.tif")).unwrap());
        let (url, req_count, bytes_sent) = start_delayed_range_server(file_bytes, 20).await;
        let remote_eng = TileEngine::new(128 * 1024 * 1024);

        let t0 = Instant::now();
        let cog = remote_eng.store.open_uri(&url).await.unwrap();
        let open_ms = t0.elapsed().as_secs_f64() * 1e3;
        let open_reqs = req_count.load(Ordering::Relaxed);

        let reader = CogReader::from_opened(Arc::clone(&remote_eng.tiler), Arc::clone(&cog));
        let req = BenchTile::new(
            TileCoord::new(12, 657, 1582),
            256,
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 1000.0),
                colormap: ColormapName::Viridis,
            },
            ResampleMode::Bilinear,
            OutputFormat::Png,
        );
        let geobox = req.geobox();
        let t1 = Instant::now();
        let _ = reader.render(&geobox, &req.plan).await.unwrap();
        let first_tile_ms = t1.elapsed().as_secs_f64() * 1e3;
        let total_reqs = req_count.load(Ordering::Relaxed);
        let total_bytes = bytes_sent.load(Ordering::Relaxed);

        let t2 = Instant::now();
        let _ = reader.render(&geobox, &req.plan).await.unwrap();
        let warm_tile_us = t2.elapsed().as_secs_f64() * 1e6;

        println!(
            "BM-08 RemoteRangeRTT (20ms RTT): open={open_ms:.1}ms ({open_reqs} RTT)  cold_tile={first_tile_ms:.1}ms ({} tile RTTs, total_reqs={total_reqs}, {:.1} KB)  warm={warm_tile_us:.1} us",
            total_reqs - open_reqs,
            total_bytes as f64 / 1024.0
        );
        results.push(BenchResult {
            id: "BM-08".into(),
            name: "RemoteRangeRTT (20ms RTT)".into(),
            median_us: (open_ms + first_tile_ms) * 1000.0,
            p99_us: warm_tile_us,
            throughput_note: format!("{total_reqs} HTTP Range requests total"),
            extra: serde_json::json!({
                "open_ms": open_ms,
                "open_reqs": open_reqs,
                "cold_tile_ms": first_tile_ms,
                "tile_reqs": total_reqs - open_reqs,
                "total_reqs": total_reqs,
                "total_bytes": total_bytes,
                "warm_tile_us": warm_tile_us,
            }),
        });
    }

    // ------------------------------------------------------------------------
    // BM-09: Landsat C2 Level-2 (3 separate uint16 DEFLATE+Pred2 COGs -> RGB PNG)
    // BM-10: OPERA RTC-S1 Dual-Pol SAR (2 separate f32 linear COGs -> fused SAR-RGB PNG & dB PNG)
    // BM-11: Multi-Zoom Pyramid (z=5, 8, 10, 12, 14, 16 across overviews & deep over-zoom)
    // ------------------------------------------------------------------------
    if let Some((engine, cog_merc, cog_4326, cog_sat, _, _, _)) = shared {
        let run_landsat_sar = args.dump_parity.is_some()
            || args.should_run("BM-09")
            || args.should_run("BM-10")
            || args.should_run("BM-11");
        let lsat_b4 = args.fixtures.join("landsat_c2_B4.tif");
        if run_landsat_sar && lsat_b4.exists() {
            let landsat_scene = engine
                .register_local_scene(
                    "landsat_c2",
                    &[
                        args.fixtures.join("landsat_c2_B4.tif"),
                        args.fixtures.join("landsat_c2_B3.tif"),
                        args.fixtures.join("landsat_c2_B2.tif"),
                    ],
                )
                .unwrap();
            let sar_scene = engine
                .register_local_scene(
                    "opera_sar",
                    &[
                        args.fixtures.join("opera_rtc_s1_VV.tif"),
                        args.fixtures.join("opera_rtc_s1_VH.tif"),
                    ],
                )
                .unwrap();

            let landsat_reader =
                MultiCogReader::new(Arc::clone(&engine.tiler), landsat_scene.clone());
            let sar_reader = MultiCogReader::new(Arc::clone(&engine.tiler), sar_scene.clone());
            let lsat_req = BenchTile::new(
                TileCoord::new(12, 652, 1583),
                256,
                RenderStyle::Rgb {
                    require_all_valid: false,
                    bands_1based: [1, 2, 3],
                    rescale_min: [7500.0; 3],
                    rescale_max: [22500.0; 3],
                },
                ResampleMode::Bilinear,
                OutputFormat::Png,
            );
            let lsat_geobox = lsat_req.geobox();
            if args.should_run("BM-09") {
                // Cold + Warm BM-09
                let mut cold_s = Vec::new();
                for _ in 0..30 {
                    engine.store.cache.clear();
                    let t0 = Instant::now();
                    let out = landsat_reader
                        .render(&lsat_geobox, &lsat_req.plan)
                        .await
                        .unwrap();
                    assert_ne!(out.path, RenderPath::Generic);
                    std::hint::black_box(&out.bytes);
                    cold_s.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                let mut warm_s = Vec::new();
                let mut lsat_sz = 0;
                for _ in 0..100 {
                    let t0 = Instant::now();
                    let out = landsat_reader
                        .render(&lsat_geobox, &lsat_req.plan)
                        .await
                        .unwrap();
                    lsat_sz = out.bytes.len();
                    warm_s.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                let (mc, pc) = summarize_us(cold_s);
                let (mw, pw) = summarize_us(warm_s);
                println!(
                    "BM-09 Landsat C2 3-File uint16 RGB [PNG]: cold={mc:7.1} us  warm={mw:6.1} us  (size={lsat_sz} B)"
                );
                results.push(BenchResult {
                    id: "BM-09-LandsatC2-cold".into(),
                    name: "Landsat C2 3-File uint16 RGB PNG (cold)".into(),
                    median_us: mc,
                    p99_us: pc,
                    throughput_note: format!("{:.0} tiles/s/core", 1e6 / mc),
                    extra: serde_json::json!({"bytes": lsat_sz}),
                });
                results.push(BenchResult {
                    id: "BM-09-LandsatC2-warm".into(),
                    name: "Landsat C2 3-File uint16 RGB PNG (warm)".into(),
                    median_us: mw,
                    p99_us: pw,
                    throughput_note: format!("{:.0} tiles/s/core", 1e6 / mw),
                    extra: serde_json::json!({"bytes": lsat_sz}),
                });
            }

            // BM-10: OPERA RTC-S1 Dual-Pol SAR False-Color RGB ([VV_dB, VH_dB, VV_dB - VH_dB])
            let sar_req = BenchTile::new(
                TileCoord::new(12, 652, 1583),
                256,
                RenderStyle::SarRgb {
                    bands_1based: [1, 2],
                    rescale_min: [-20.0, -25.0, 0.0],
                    rescale_max: [0.0, -5.0, 15.0],
                },
                ResampleMode::Bilinear,
                OutputFormat::Png,
            );
            let sar_geobox = sar_req.geobox();
            if args.should_run("BM-10") {
                let mut cold_s = Vec::new();
                for _ in 0..30 {
                    engine.store.cache.clear();
                    let t0 = Instant::now();
                    let out = sar_reader.render(&sar_geobox, &sar_req.plan).await.unwrap();
                    assert_ne!(out.path, RenderPath::Generic);
                    std::hint::black_box(&out.bytes);
                    cold_s.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                let mut warm_s = Vec::new();
                let mut sar_sz = 0;
                for _ in 0..100 {
                    let t0 = Instant::now();
                    let out = sar_reader.render(&sar_geobox, &sar_req.plan).await.unwrap();
                    sar_sz = out.bytes.len();
                    warm_s.push(t0.elapsed().as_secs_f64() * 1e6);
                }
                let (mc, pc) = summarize_us(cold_s);
                let (mw, pw) = summarize_us(warm_s);
                println!(
                    "BM-10 OPERA RTC-S1 Dual-Pol SAR-RGB [PNG]: cold={mc:7.1} us  warm={mw:6.1} us  (size={sar_sz} B)"
                );
                results.push(BenchResult {
                    id: "BM-10-OperaSAR-RGB-cold".into(),
                    name: "OPERA RTC-S1 Dual-Pol SAR-RGB PNG (cold)".into(),
                    median_us: mc,
                    p99_us: pc,
                    throughput_note: format!("{:.0} tiles/s/core", 1e6 / mc),
                    extra: serde_json::json!({"bytes": sar_sz}),
                });
                results.push(BenchResult {
                    id: "BM-10-OperaSAR-RGB-warm".into(),
                    name: "OPERA RTC-S1 Dual-Pol SAR-RGB PNG (warm)".into(),
                    median_us: mw,
                    p99_us: pw,
                    throughput_note: format!("{:.0} tiles/s/core", 1e6 / mw),
                    extra: serde_json::json!({"bytes": sar_sz}),
                });
            }

            // BM-11: Multi-Zoom Pyramid across z = 5, 8, 10, 12, 14, 16 on Landsat C2 3-file RGB!
            // Center lon=-122.650, lat=37.773 mapped down/up the XYZ pyramid:
            if args.should_run("BM-11") {
                let zoom_tiles = [
                    (5u8, 5u32, 12u32),
                    (8, 40, 98),
                    (10, 163, 395),
                    (12, 652, 1583),
                    (14, 2608, 6332),
                    (16, 10432, 25328),
                ];
                println!("BM-11 Multi-Zoom Pyramid (Landsat C2 uint16 3-File RGB PNG):");
                for (z, x, y) in zoom_tiles {
                    let zreq = BenchTile::new(
                        TileCoord::new(z, x, y),
                        256,
                        RenderStyle::Rgb {
                            require_all_valid: false,
                            bands_1based: [1, 2, 3],
                            rescale_min: [7500.0; 3],
                            rescale_max: [22500.0; 3],
                        },
                        ResampleMode::Bilinear,
                        OutputFormat::Png,
                    );
                    let zgb = zreq.geobox();
                    // Warmup + measure warm
                    let b0 = landsat_reader.render(&zgb, &zreq.plan).await.unwrap().bytes;
                    let mut zs = Vec::with_capacity(50);
                    for _ in 0..50 {
                        let t0 = Instant::now();
                        let b = landsat_reader.render(&zgb, &zreq.plan).await.unwrap().bytes;
                        std::hint::black_box(&b);
                        zs.push(t0.elapsed().as_secs_f64() * 1e6);
                    }
                    let (mz, pz) = summarize_us(zs);
                    println!(
                        "  z={z:2} ({x:5},{y:5}): warm={mz:7.1} us  p99={pz:7.1} us  (size={} B)",
                        b0.len()
                    );
                    results.push(BenchResult {
                        id: format!("BM-11-z{z}"),
                        name: format!("MultiZoom Landsat C2 RGB z={z}"),
                        median_us: mz,
                        p99_us: pz,
                        throughput_note: format!("{:.0} tiles/s/core", 1e6 / mz),
                        extra: serde_json::json!({"z": z, "x": x, "y": y, "bytes": b0.len()}),
                    });
                }
            }

            // Dump parity tiles for Landsat uint16 RGB, OPERA SAR-RGB, and multi-zoom z=8 & z=14!
            if let Some(dump_dir) = &args.dump_parity {
                let mut lsat_f32_plan = lsat_req.plan.clone();
                lsat_f32_plan.format = TilerOutputFormat::Raster(OutputFormat::RawF32);
                let lsat_f32 = landsat_reader
                    .render(&lsat_geobox, &lsat_f32_plan)
                    .await
                    .unwrap()
                    .bytes;
                std::fs::write(dump_dir.join("landsat_c2_rgb_z12_f32.bin"), &lsat_f32).unwrap();

                let mut sar_f32_plan = sar_req.plan.clone();
                sar_f32_plan.format = TilerOutputFormat::Raster(OutputFormat::RawF32);
                let sar_f32 = sar_reader
                    .render(&sar_geobox, &sar_f32_plan)
                    .await
                    .unwrap()
                    .bytes;
                std::fs::write(dump_dir.join("opera_sar_rgb_z12_f32.bin"), &sar_f32).unwrap();

                for (z, x, y) in [(8u8, 40u32, 98u32), (10, 163, 395), (14, 2608, 6332)] {
                    let zreq = BenchTile::new(
                        TileCoord::new(z, x, y),
                        256,
                        RenderStyle::Rgb {
                            require_all_valid: false,
                            bands_1based: [1, 2, 3],
                            rescale_min: [7500.0; 3],
                            rescale_max: [22500.0; 3],
                        },
                        ResampleMode::Bilinear,
                        OutputFormat::RawF32,
                    );
                    let z_f32 = landsat_reader
                        .render(&zreq.geobox(), &zreq.plan)
                        .await
                        .unwrap()
                        .bytes;
                    std::fs::write(dump_dir.join(format!("landsat_c2_z{z}_f32.bin")), &z_f32)
                        .unwrap();
                }
            }
        }

        // ------------------------------------------------------------------------
        // BM-12: Reader-Route (`CogReader::render` fast-path verification, #871)
        // ------------------------------------------------------------------------
        if args.should_run("BM-12") {
            let reader_cases: Vec<(&str, &Arc<cogzilla_io::OpenedCog>, BenchTile)> = vec![
                (
                    "NativeMercator-PNG",
                    &cog_merc,
                    BenchTile::new(
                        merc_tile,
                        256,
                        RenderStyle::SingleBand {
                            band_1based: 1,
                            rescale: (0.0, 1000.0),
                            colormap: ColormapName::Viridis,
                        },
                        ResampleMode::Bilinear,
                        OutputFormat::Png,
                    ),
                ),
                (
                    "Reproj4326-PNG",
                    &cog_4326,
                    BenchTile::new(
                        TileCoord::new(12, 657, 1583),
                        256,
                        RenderStyle::SingleBand {
                            band_1based: 1,
                            rescale: (0.0, 1000.0),
                            colormap: ColormapName::Viridis,
                        },
                        ResampleMode::Bilinear,
                        OutputFormat::Png,
                    ),
                ),
                (
                    "SatUTM10N-RGB-PNG",
                    &cog_sat,
                    BenchTile::new(
                        TileCoord::new(12, 652, 1583),
                        256,
                        RenderStyle::Rgb {
                            require_all_valid: false,
                            bands_1based: [1, 2, 3],
                            rescale_min: [0.0; 3],
                            rescale_max: [0.35; 3],
                        },
                        ResampleMode::Bilinear,
                        OutputFormat::Png,
                    ),
                ),
            ];
            for (label, cog, req) in reader_cases {
                let (med_cold, p99_cold, sz_cold, path_cold) =
                    bench_reader_route(&engine, cog, &req, 60, true, PathExpectation::NonGeneric)
                        .await;
                let (med_warm, p99_warm, sz_warm, path_warm) =
                    bench_reader_route(&engine, cog, &req, 200, false, PathExpectation::NonGeneric)
                        .await;
                println!(
                    "BM-12 ReaderRoute [{label:18}] (cold={path_cold:?} warm={path_warm:?}): cold={med_cold:7.1} us  warm={med_warm:6.1} us  (size={sz_cold} B)"
                );
                results.push(BenchResult {
                    id: format!("BM-12-{label}-cold"),
                    name: format!("ReaderRoute {label} (cold)"),
                    median_us: med_cold,
                    p99_us: p99_cold,
                    throughput_note: format!("{:.0} tiles/s/core", 1e6 / med_cold),
                    extra: serde_json::json!({"bytes": sz_cold, "path": format!("{path_cold:?}")}),
                });
                results.push(BenchResult {
                    id: format!("BM-12-{label}-warm"),
                    name: format!("ReaderRoute {label} (warm)"),
                    median_us: med_warm,
                    p99_us: p99_warm,
                    throughput_note: format!("{:.0} tiles/s/core", 1e6 / med_warm),
                    extra: serde_json::json!({"bytes": sz_warm, "path": format!("{path_warm:?}")}),
                });
            }

            // Aligned WebMercatorQuad JPEG & WebP passthrough + disqualifier verification (#3359).
            {
                use cogzilla_io::MemoryByteStore;
                use cogzilla_raster::Affine2D;
                use cogzilla_tiff::Compression;

                let tile = TileCoord::new(12, 655, 1583);
                let tile_size = 256u32;
                let [min_x, min_y, max_x, max_y] =
                    cogzilla_raster::tile_bounds_3857(tile).to_array();
                let res_x = (max_x - min_x) / tile_size as f64;
                let res_y = (max_y - min_y) / tile_size as f64;
                // Anchor the synthetic 2x2-tile COG 1 tile west and 1 tile north so `tile`
                // (z12/655/1583) aligns 1:1 with internal tile (1, 1) (index 3 in offsets_and_counts).
                let pixel_to_crs = Affine2D {
                    a: res_x,
                    b: 0.0,
                    c: min_x - (max_x - min_x),
                    d: 0.0,
                    e: -res_y,
                    f: max_y + (max_y - min_y),
                };
                let mut rgb = vec![0u8; (tile_size * tile_size * 3) as usize];
                for y in 0..tile_size {
                    for x in 0..tile_size {
                        let i = ((y * tile_size + x) * 3) as usize;
                        rgb[i] = (x & 0xff) as u8;
                        rgb[i + 1] = (y & 0xff) as u8;
                        rgb[i + 2] = ((x ^ y) & 0xff) as u8;
                    }
                }
                let jpeg_bytes =
                    cogzilla_kernel::jpeg_fast::encode_jpeg_rgb(tile_size, tile_size, &rgb, 85);
                let webp_bytes = cogzilla_kernel::webp_fast::encode_webp_rgb(
                    tile_size,
                    tile_size,
                    &rgb,
                    Some(82.0),
                );

                let mem_store = MemoryByteStore::new();
                mem_store.insert("mem://bm12_aligned_jpeg.tif", jpeg_bytes.to_vec());
                mem_store.insert("mem://bm12_aligned_webp.tif", webp_bytes.to_vec());
                let mem_ctx = Arc::new(cogzilla_tiler::TilerContext::new(
                    mem_store,
                    16 * 1024 * 1024,
                ));

                let make_aligned_cog =
                    |id: u64, uri: &str, compression: Compression, photometric: u16, len: u32| {
                        let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(
                            tile_size * 2,
                            tile_size * 2,
                        )
                        .tile_size(tile_size, tile_size)
                        .bands(3)
                        .compression(compression)
                        .photometric(photometric)
                        .pixel_to_crs(pixel_to_crs)
                        .offsets_and_counts(vec![0, 0, 0, 0], vec![0, 0, 0, len])
                        .build();
                        let index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
                            .epsg(3857)
                            .build();
                        Arc::new(cogzilla_io::OpenedCog::from_index(id, uri, index))
                    };

                let cog_jpeg = make_aligned_cog(
                    900_001,
                    "mem://bm12_aligned_jpeg.tif",
                    Compression::Jpeg,
                    6,
                    jpeg_bytes.len() as u32,
                );
                let cog_webp = make_aligned_cog(
                    900_002,
                    "mem://bm12_aligned_webp.tif",
                    Compression::Webp,
                    2,
                    webp_bytes.len() as u32,
                );

                let identity_rgb = RenderStyle::Rgb {
                    require_all_valid: false,
                    bands_1based: [1, 2, 3],
                    rescale_min: [0.0; 3],
                    rescale_max: [255.0; 3],
                };
                let rescaled_rgb = RenderStyle::Rgb {
                    require_all_valid: false,
                    bands_1based: [1, 2, 3],
                    rescale_min: [10.0; 3],
                    rescale_max: [240.0; 3],
                };

                let passthrough_cases = [
                    (
                        "AlignedJPEG-Passthrough",
                        &cog_jpeg,
                        BenchTile::new(
                            tile,
                            tile_size,
                            identity_rgb.clone(),
                            ResampleMode::Bilinear,
                            OutputFormat::Jpeg { quality: 85 },
                        ),
                        PathExpectation::Passthrough,
                        Some(jpeg_bytes.as_ref()),
                    ),
                    (
                        "AlignedJPEG-Disqualified",
                        &cog_jpeg,
                        BenchTile::new(
                            tile,
                            tile_size,
                            rescaled_rgb.clone(),
                            ResampleMode::Bilinear,
                            OutputFormat::Jpeg { quality: 85 },
                        ),
                        PathExpectation::NonPassthrough,
                        None,
                    ),
                    (
                        "AlignedWebP-Passthrough",
                        &cog_webp,
                        BenchTile::new(
                            tile,
                            tile_size,
                            identity_rgb,
                            ResampleMode::Bilinear,
                            OutputFormat::Webp {
                                quality: Some(82.0),
                            },
                        ),
                        PathExpectation::Passthrough,
                        Some(webp_bytes.as_ref()),
                    ),
                    (
                        "AlignedWebP-Disqualified",
                        &cog_webp,
                        BenchTile::new(
                            tile,
                            tile_size,
                            rescaled_rgb,
                            ResampleMode::Bilinear,
                            OutputFormat::Webp {
                                quality: Some(82.0),
                            },
                        ),
                        PathExpectation::NonPassthrough,
                        None,
                    ),
                ];

                let clear_mem = || {
                    mem_ctx.block_cache.clear();
                    mem_ctx.raw_block_cache.clear();
                };
                for (label, cog, req, expect, expected_bytes) in passthrough_cases {
                    let (med_cold, p99_cold, sz_cold, path_cold, timed_cold_decodes) =
                        bench_reader_route_with_ctx(
                            &mem_ctx,
                            &clear_mem,
                            cog,
                            &req,
                            40,
                            true,
                            expect,
                            expected_bytes,
                        )
                        .await;
                    if expect == PathExpectation::Passthrough {
                        assert_eq!(
                            timed_cold_decodes, 0,
                            "{label}: zero-decode passthrough must incur 0 block decodes"
                        );
                    }
                    let (med_warm, p99_warm, sz_warm, path_warm, timed_warm_decodes) =
                        bench_reader_route_with_ctx(
                            &mem_ctx,
                            &clear_mem,
                            cog,
                            &req,
                            100,
                            false,
                            expect,
                            expected_bytes,
                        )
                        .await;
                    assert_eq!(
                        timed_warm_decodes, 0,
                        "{label}: warm run must incur 0 block decodes"
                    );
                    println!(
                        "BM-12 ReaderRoute [{label:24}] (cold={path_cold:?} warm={path_warm:?}): cold={med_cold:7.1} us  warm={med_warm:6.1} us  (size={sz_cold} B, timed_cold_decodes={timed_cold_decodes})"
                    );
                    results.push(BenchResult {
                        id: format!("BM-12-{label}-cold"),
                        name: format!("ReaderRoute {label} (cold)"),
                        median_us: med_cold,
                        p99_us: p99_cold,
                        throughput_note: format!("{:.0} tiles/s/core", 1e6 / med_cold),
                        extra: serde_json::json!({
                            "bytes": sz_cold,
                            "path": format!("{path_cold:?}"),
                            "timed_cold_decodes": timed_cold_decodes,
                        }),
                    });
                    results.push(BenchResult {
                        id: format!("BM-12-{label}-warm"),
                        name: format!("ReaderRoute {label} (warm)"),
                        median_us: med_warm,
                        p99_us: p99_warm,
                        throughput_note: format!("{:.0} tiles/s/core", 1e6 / med_warm),
                        extra: serde_json::json!({
                            "bytes": sz_warm,
                            "path": format!("{path_warm:?}"),
                            "timed_warm_decodes": timed_warm_decodes,
                        }),
                    });
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // BM-13: CogRouteWarm (HTTP GET /cog/tiles/WebMercatorQuad/... warm & cold bursts, #945)
    // ------------------------------------------------------------------------
    if args.should_run("BM-13") {
        let cog_engine = Arc::new(TileEngine::new(512 * 1024 * 1024));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_eng = cog_engine.clone();
        tokio::spawn(async move {
            let _ = serve_listener(srv_eng, listener).await;
        });

        let client = reqwest::Client::builder()
            .pool_max_idle_per_host(64)
            .tcp_nodelay(true)
            .build()
            .unwrap();

        let sat_path = args.fixtures.join("satellite_utm10n_rgb_zstd_p3.tif");
        let sat_url_param = std::fs::canonicalize(&sat_path)
            .unwrap_or(sat_path)
            .to_string_lossy()
            .into_owned();
        let mut urls_cog_sat = Vec::with_capacity(32);
        for y in 3164..3168 {
            for x in 1301..1309 {
                let u = reqwest::Url::parse_with_params(
                    &format!("http://{addr}/cog/tiles/WebMercatorQuad/13/{x}/{y}.png"),
                    &[
                        ("url", sat_url_param.as_str()),
                        ("bidx", "1,2,3"),
                        ("rescale", "0,0.35"),
                        ("resampling", "bilinear"),
                    ],
                )
                .unwrap();
                urls_cog_sat.push(u.to_string());
            }
        }

        // Cold 32-tile burst on /cog/tiles (Sat UTM10N RGB)
        cog_engine.store.cache.clear();
        let t0 = Instant::now();
        let mut js = tokio::task::JoinSet::new();
        for u in &urls_cog_sat {
            let c = client.clone();
            let u = u.clone();
            js.spawn(async move {
                let r = c.get(&u).send().await.unwrap();
                assert_eq!(r.status().as_u16(), 200, "GET {u} failed");
                let body = r.bytes().await.unwrap();
                assert!(!body.is_empty(), "empty PNG body for {u}");
                body.len()
            });
        }
        while js.join_next().await.is_some() {}
        let sat_cold_ms = t0.elapsed().as_secs_f64() * 1e3;

        // Warm sustained HTTP burst: 30 rounds of 32 concurrent requests = 960 tiles
        let rounds_sat = 30usize;
        let t_start = Instant::now();
        for _ in 0..rounds_sat {
            let mut js = tokio::task::JoinSet::new();
            for u in &urls_cog_sat {
                let c = client.clone();
                let u = u.clone();
                js.spawn(async move {
                    let r = c.get(&u).send().await.unwrap();
                    assert_eq!(r.status().as_u16(), 200);
                    r.bytes().await.unwrap().len()
                });
            }
            while js.join_next().await.is_some() {}
        }
        let elapsed_s = t_start.elapsed().as_secs_f64();
        let sat_qps = ((rounds_sat * 32) as f64) / elapsed_s;
        let sat_warm_ms = (elapsed_s * 1e3) / (rounds_sat as f64);
        println!(
            "BM-13 CogRouteWarm HTTP [/cog/tiles Sat RGB PNG]: cold_32={sat_cold_ms:.2} ms  warm_32={sat_warm_ms:.2} ms  ({sat_qps:.0} tiles/sec)"
        );
        results.push(BenchResult {
            id: "BM-13-CogRouteWarm-SatRGB".into(),
            name: "CogRouteWarm HTTP /cog/tiles Satellite UTM10N RGB PNG".into(),
            median_us: sat_warm_ms * 1000.0,
            p99_us: sat_cold_ms * 1000.0,
            throughput_note: format!("{sat_qps:.0} tiles/sec"),
            extra: serde_json::json!({
                "route": "/cog/tiles/WebMercatorQuad/13/{x}/{y}.png",
                "cold_32_ms": sat_cold_ms,
                "warm_32_ms": sat_warm_ms,
                "qps": sat_qps,
            }),
        });

        // Also benchmark single-band-with-colormap on /cog/tiles (Mercator PNG)
        let merc_path = args.fixtures.join("mercator_4k_zstd_p3.tif");
        let merc_url_param = std::fs::canonicalize(&merc_path)
            .unwrap_or(merc_path)
            .to_string_lossy()
            .into_owned();
        let mut urls_cog_merc = Vec::with_capacity(32);
        for y in 1581..1585 {
            for x in 654..662 {
                let u = reqwest::Url::parse_with_params(
                    &format!("http://{addr}/cog/tiles/WebMercatorQuad/12/{x}/{y}.png"),
                    &[
                        ("url", merc_url_param.as_str()),
                        ("rescale", "0,1000"),
                        ("colormap_name", "viridis"),
                        ("resampling", "bilinear"),
                    ],
                )
                .unwrap();
                urls_cog_merc.push(u.to_string());
            }
        }

        cog_engine.store.cache.clear();
        let t0 = Instant::now();
        let mut js = tokio::task::JoinSet::new();
        for u in &urls_cog_merc {
            let c = client.clone();
            let u = u.clone();
            js.spawn(async move {
                let r = c.get(&u).send().await.unwrap();
                assert_eq!(r.status().as_u16(), 200, "GET {u} failed");
                let body = r.bytes().await.unwrap();
                assert!(!body.is_empty(), "empty PNG body for {u}");
                body.len()
            });
        }
        while js.join_next().await.is_some() {}
        let merc_cold_ms = t0.elapsed().as_secs_f64() * 1e3;

        let rounds_merc = 50usize;
        let t_start = Instant::now();
        for _ in 0..rounds_merc {
            let mut js = tokio::task::JoinSet::new();
            for u in &urls_cog_merc {
                let c = client.clone();
                let u = u.clone();
                js.spawn(async move {
                    let r = c.get(&u).send().await.unwrap();
                    assert_eq!(r.status().as_u16(), 200);
                    r.bytes().await.unwrap().len()
                });
            }
            while js.join_next().await.is_some() {}
        }
        let elapsed_s = t_start.elapsed().as_secs_f64();
        let merc_qps = ((rounds_merc * 32) as f64) / elapsed_s;
        let merc_warm_ms = (elapsed_s * 1e3) / (rounds_merc as f64);
        println!(
            "BM-13 CogRouteWarm HTTP [/cog/tiles Mercator PNG]: cold_32={merc_cold_ms:.2} ms  warm_32={merc_warm_ms:.2} ms  ({merc_qps:.0} tiles/sec)"
        );
        results.push(BenchResult {
            id: "BM-13-CogRouteWarm-Mercator".into(),
            name: "CogRouteWarm HTTP /cog/tiles Mercator PNG".into(),
            median_us: merc_warm_ms * 1000.0,
            p99_us: merc_cold_ms * 1000.0,
            throughput_note: format!("{merc_qps:.0} tiles/sec"),
            extra: serde_json::json!({
                "route": "/cog/tiles/WebMercatorQuad/12/{x}/{y}.png",
                "cold_32_ms": merc_cold_ms,
                "warm_32_ms": merc_warm_ms,
                "qps": merc_qps,
            }),
        });
    }

    // ------------------------------------------------------------------------
    // BM-14: CogReaderRender (Direct `CogReader::render` over standalone `TilerContext`, #945)
    // ------------------------------------------------------------------------
    if args.should_run("BM-14") {
        let ctx = Arc::new(TilerContext::from_cog_store(CogStore::new(
            512 * 1024 * 1024,
        )));
        let merc_path = args.fixtures.join("mercator_4k_zstd_p3.tif");
        let sat_path = args.fixtures.join("satellite_utm10n_rgb_zstd_p3.tif");
        let merc_uri = std::fs::canonicalize(&merc_path)
            .unwrap_or(merc_path)
            .to_string_lossy()
            .into_owned();
        let sat_uri = std::fs::canonicalize(&sat_path)
            .unwrap_or(sat_path)
            .to_string_lossy()
            .into_owned();

        let direct_cases = vec![
            (
                "Mercator-PNG",
                merc_uri,
                BenchTile::new(
                    merc_tile,
                    256,
                    RenderStyle::SingleBand {
                        band_1based: 1,
                        rescale: (0.0, 1000.0),
                        colormap: ColormapName::Viridis,
                    },
                    ResampleMode::Bilinear,
                    OutputFormat::Png,
                ),
            ),
            (
                "SatRGB-z13-PNG",
                sat_uri,
                BenchTile::new(
                    TileCoord::new(13, 1304, 3166),
                    256,
                    RenderStyle::Rgb {
                        require_all_valid: false,
                        bands_1based: [1, 2, 3],
                        rescale_min: [0.0; 3],
                        rescale_max: [0.35; 3],
                    },
                    ResampleMode::Bilinear,
                    OutputFormat::Png,
                ),
            ),
        ];

        for (label, uri, req) in direct_cases {
            let reader = ctx.open_cog_reader(&uri).await.unwrap();
            let geobox = req.geobox();
            let first = reader.render(&geobox, &req.plan).await.unwrap();
            assert_ne!(
                first.path,
                RenderPath::Generic,
                "BM-14 CogReader::render fell back to RenderPath::Generic for {label}"
            );
            let path = first.path;
            let bytes_len = first.bytes.len();

            // Cold iterations (clearing block cache before each render)
            for _ in 0..5 {
                ctx.store.cache.clear();
                let _ = reader.render(&geobox, &req.plan).await.unwrap();
            }
            let mut cold_samples = Vec::with_capacity(50);
            for _ in 0..50 {
                ctx.store.cache.clear();
                let t0 = Instant::now();
                let out = reader.render(&geobox, &req.plan).await.unwrap();
                std::hint::black_box(&out.bytes);
                cold_samples.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            let (med_cold, p99_cold) = summarize_us(cold_samples);

            // Warm iterations (block cache hot)
            for _ in 0..5 {
                let _ = reader.render(&geobox, &req.plan).await.unwrap();
            }
            let mut warm_samples = Vec::with_capacity(200);
            for _ in 0..200 {
                let t0 = Instant::now();
                let out = reader.render(&geobox, &req.plan).await.unwrap();
                std::hint::black_box(&out.bytes);
                warm_samples.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            let (med_warm, p99_warm) = summarize_us(warm_samples);

            println!(
                "BM-14 CogReaderRender [{label:14}] ({path:?}): cold={med_cold:7.1} us  warm={med_warm:6.1} us  (size={bytes_len} B)"
            );
            results.push(BenchResult {
                id: format!("BM-14-CogReaderRender-{label}-cold"),
                name: format!("CogReaderRender {label} (cold)"),
                median_us: med_cold,
                p99_us: p99_cold,
                throughput_note: format!("{:.0} tiles/s/core", 1e6 / med_cold),
                extra: serde_json::json!({"bytes": bytes_len, "path": format!("{path:?}")}),
            });
            results.push(BenchResult {
                id: format!("BM-14-CogReaderRender-{label}-warm"),
                name: format!("CogReaderRender {label} (warm)"),
                median_us: med_warm,
                p99_us: p99_warm,
                throughput_note: format!("{:.0} tiles/s/core", 1e6 / med_warm),
                extra: serde_json::json!({"bytes": bytes_len, "path": format!("{path:?}")}),
            });
        }
    }

    // ------------------------------------------------------------------------
    let mut metrics = metrics::Metrics::default();
    metrics.legacy(&results);
    for &(id, group) in metrics::GROUPS {
        if !args.should_run(id) {
            continue;
        }
        println!("Running {id} {group}");
        match group {
            "viewport" => viewport_trace::run(&args, &mut metrics).await,
            "zarr" => zarr::run(&args, &mut metrics).await,
            "mosaic" => routes::mosaic(&mut metrics).await,
            "stats" => routes::stats(&mut metrics).await,
            "reproj" => reproj::run(&mut metrics).await,
            "cache" => cache::run(&args, &mut metrics).await,
            "gpu" => kernels::gpu(&mut metrics),
            "kernels" => kernels::horizon(&mut metrics),
            _ => unreachable!(),
        }
    }
    results.extend(metrics.finish(&args));
    if results.is_empty() {
        return;
    }
    let out_json = args.results_dir.join("cogzilla_results.json");
    std::fs::write(&out_json, serde_json::to_string_pretty(&results).unwrap()).unwrap();
    println!("Saved results to {}", out_json.display());
}

#[cfg(test)]
mod tests;
