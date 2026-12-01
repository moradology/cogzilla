use std::{
    env, error::Error, fs, hint::black_box, path::PathBuf, sync::Arc, sync::OnceLock,
    thread::available_parallelism, time::Duration, time::Instant,
};

use cogzilla_zarr::{ArrayMeta, MemoryStore, ZarrError, read_chunk_window_for_band};
use tokio::{runtime::Builder, sync::Barrier, task::JoinSet};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const PASS_DURATION: Duration = Duration::from_secs(8);
const ARRAY_SIDE: u32 = 4096;
const CHUNK_SIDE: u32 = 512;

async fn bench_pass(
    store: &Arc<MemoryStore>,
    meta: &Arc<ArrayMeta>,
    pass: &str,
    side: u32,
    concurrent_reads: usize,
) -> Result<()> {
    let ready = Arc::new(Barrier::new(concurrent_reads + 1));
    let start = Arc::new(OnceLock::new());
    let mut tasks = JoinSet::new();
    for _ in 0..concurrent_reads {
        let store = Arc::clone(store);
        let meta = Arc::clone(meta);
        let ready = Arc::clone(&ready);
        let start = Arc::clone(&start);
        tasks.spawn(async move {
            ready.wait().await;
            let deadline = *start.get_or_init(Instant::now) + PASS_DURATION;
            let mut latencies = Vec::new();
            loop {
                let read_start = Instant::now();
                if read_start >= deadline {
                    break;
                }
                drop(black_box(
                    read_chunk_window_for_band(&*store, "", &meta, None, 0, 0, side, side, 8)
                        .await?,
                ));
                latencies.push(read_start.elapsed());
                // In-memory reads can finish without yielding to the other tasks.
                tokio::task::yield_now().await;
            }
            Ok::<_, ZarrError>(latencies)
        });
    }

    ready.wait().await;
    let start = *start.get_or_init(Instant::now);
    let mut latencies = Vec::new();
    while let Some(task) = tasks.join_next().await {
        latencies.extend(task??);
    }
    let elapsed = start.elapsed().as_secs_f64();
    if latencies.is_empty() {
        return Err("no reads completed".into());
    }
    latencies.sort_unstable();
    let reads_per_s = latencies.len() as f64 / elapsed;
    let output_bytes = (side as usize).pow(2) * size_of::<f32>();
    let mb_per_s = reads_per_s * output_bytes as f64 / 1_000_000.0;
    let [p50, p95, p99] = [50, 95, 99].map(|percentile| {
        let index = (latencies.len() * percentile).div_ceil(100) - 1;
        latencies[index].as_secs_f64() * 1000.0
    });
    println!(
        "{pass}\t{concurrent_reads}\t{reads_per_s:.3}\t{mb_per_s:.3}\t{p50:.3}\t{p95:.3}\t{p99:.3}"
    );
    Ok(())
}

fn main() -> Result<()> {
    let fixtures = PathBuf::from(
        env::args_os()
            .nth(1)
            .ok_or("usage: bench_load <fixtures>")?,
    );
    let dir = fixtures.join("f32_smooth__whole_array.zarr");
    let meta = Arc::new(ArrayMeta::from_v3(&fs::read(dir.join("zarr.json"))?)?);
    if meta.shape != [u64::from(ARRAY_SIDE); 2] || meta.chunk_shape != [u64::from(CHUNK_SIDE); 2] {
        return Err("expected a 4096×4096 array with 512×512 chunks".into());
    }
    let mut store = MemoryStore::new();
    let chunks_per_axis = u64::from(ARRAY_SIDE / CHUNK_SIDE);
    for y in 0..chunks_per_axis {
        for x in 0..chunks_per_axis {
            let key = meta.chunk_key(&[y, x]);
            store.insert(&key, fs::read(dir.join(&key))?);
        }
    }
    let store = Arc::new(store);
    let workers = available_parallelism()?.get();
    let runtime = Builder::new_multi_thread()
        .worker_threads(workers)
        .build()?;
    eprintln!("worker_threads={workers}");
    println!("pass\tK\treads/s\tMB/s\tp50_ms\tp95_ms\tp99_ms");
    runtime.block_on(async {
        for (pass, side) in [("whole_array", ARRAY_SIDE), ("one_chunk", CHUNK_SIDE)] {
            for concurrent_reads in [1, workers / 2, workers, 4 * workers] {
                bench_pass(&store, &meta, pass, side, concurrent_reads).await?;
            }
        }
        Ok(())
    })
}
