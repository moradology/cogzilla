use super::*;
use cogzilla_io::cache::{BlockKey, LookupResult, SingleflightBlockCache};
use cogzilla_raster::{BandData, BlockStats, DecodedBand, DecodedTile};

struct Trial {
    us: f64,
    evicted: u64,
    hits: u64,
    misses: u64,
}
const INSERTS: u32 = 128;

fn trial(size: usize, capacity: u32, full: bool) -> Trial {
    // Share immutable bytes to isolate ByteBudget and map work from slab allocation.
    let tile = Arc::new(DecodedTile {
        bands: vec![DecodedBand {
            data: BandData::U8 {
                data: vec![1; size].into_boxed_slice(),
                nodata: None,
            },
            width: size as u32,
            height: 1,
            stats: BlockStats {
                all_nodata: false,
                no_nodata: true,
                min: 1.,
                max: 1.,
            },
        }],
    });
    let entries = if full { capacity } else { capacity + INSERTS };
    let budget_bytes = (entries as usize)
        .checked_mul(size)
        .expect("BM-19 cache budget exceeds usize::MAX");
    let cache = Arc::new(SingleflightBlockCache::new(budget_bytes));
    let key = |tile_idx| BlockKey {
        dataset_id: 1,
        ifd_idx: 0,
        tile_idx,
    };
    for i in 0..capacity {
        cache.insert_ready(key(i), tile.clone());
    }
    let start = Instant::now();
    for i in capacity..capacity + INSERTS {
        let k = key(i);
        let LookupResult::Owner(flight) = cache.acquire(k) else {
            panic!("fresh key was present")
        };
        cache.guard(k, flight).complete(tile.clone());
        assert!(cache.try_get_fast(&k).is_some());
    }
    let us = fixtures::elapsed_us(start);
    let retained = cache.current_bytes() / size;
    let evicted = (capacity + INSERTS) as u64 - retained as u64;
    assert_eq!(evicted > 0, full);
    Trial {
        us,
        evicted,
        hits: cache.hits.load(Ordering::Relaxed),
        misses: cache.misses.load(Ordering::Relaxed),
    }
}

#[cfg(target_os = "macos")]
fn rss() -> Option<u64> {
    let mut info = std::mem::MaybeUninit::<libc::proc_taskinfo>::uninit();
    let len = size_of::<libc::proc_taskinfo>() as i32;
    // SAFETY: proc_pidinfo writes at most len bytes into a suitably aligned output.
    let read = unsafe {
        libc::proc_pidinfo(
            std::process::id() as i32,
            libc::PROC_PIDTASKINFO,
            0,
            info.as_mut_ptr().cast(),
            len,
        )
    };
    // SAFETY: Only a full proc_taskinfo write reaches the closure.
    (read == len).then(|| unsafe { info.assume_init() }.pti_resident_size)
}
#[cfg(target_os = "linux")]
fn rss() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn rss() -> Option<u64> {
    None
}

pub async fn run(args: &Args, metrics: &mut metrics::Metrics) {
    let capacities = if let Some(n) = args.cache_entries {
        vec![n]
    } else if args.deterministic_only {
        vec![8]
    } else {
        #[cfg(target_pointer_width = "64")]
        {
            vec![8, 4096]
        }
        #[cfg(not(target_pointer_width = "64"))]
        {
            vec![8, 1024]
        }
    };
    for capacity in capacities {
        let mut samples = [const { Vec::new() }; 4];
        let run_case = |i: usize| trial([1024, 1 << 20][i / 2], capacity, i % 2 == 1);
        if args.deterministic_only {
            for i in metrics::balanced(4) {
                samples[i].push(run_case(i));
            }
        } else {
            for i in 0..4 {
                run_case(i);
            }
            for i in metrics::timings(4) {
                samples[i].push(run_case(i));
            }
        }
        for (i, rows) in samples.into_iter().enumerate() {
            let size = [1024, 1 << 20][i / 2];
            let state = if i % 2 == 0 {
                "headroom-control"
            } else {
                "full"
            };
            let id = format!("BM-19-block-{size}B-{capacity}entries-{state}");
            let first = &rows[0];
            for row in &rows {
                assert_eq!(
                    (row.hits, row.misses),
                    (u64::from(INSERTS), u64::from(INSERTS))
                );
            }
            // At eight or fewer equal-size entries the sampled eviction target is one block.
            let stable = capacity <= 8 || i % 2 == 0;
            if stable {
                assert!(rows.iter().all(|r| r.evicted == first.evicted));
            }
            if stable || !args.deterministic_only {
                metrics.add(
                    &id,
                    "evicted_entries",
                    first.evicted as f64,
                    "entries",
                    stable,
                );
            }
            metrics.add(&id, "hits", first.hits as f64, "lookups", true);
            metrics.add(&id, "misses", first.misses as f64, "lookups", true);
            if !args.deterministic_only {
                let us = metrics.time(&id, rows.iter().map(|r| r.us).collect());
                metrics.add(
                    &id,
                    "inserts_per_second",
                    f64::from(INSERTS) * 1e6 / us,
                    "entries/s",
                    false,
                );
            }
        }
    }
    if args.deterministic_only || args.cache_entries.is_some() {
        return;
    }
    let initial_rss = rss();
    let routes = routes::Routes::new(1);
    let requests = routes.mixed_requests();
    let mut timings = [Vec::new(), Vec::new()];
    let mut memory = [Vec::new(), Vec::new()];
    for i in metrics::balanced(2) {
        for req in &requests {
            routes::measure(&routes.engine, req).await;
        }
        for _ in 0..args.soak_rounds {
            let mut total = 0.;
            for req in &requests {
                if i == 1 {
                    routes.engine.clear_caches();
                }
                total += routes::measure(&routes.engine, req).await;
            }
            timings[i].push(total);
            if let Some(bytes) = rss() {
                memory[i].push(bytes as f64);
            }
        }
    }
    for (i, times) in timings.into_iter().enumerate() {
        let id = ["BM-19-mixed-warm-control", "BM-19-mixed-cold"][i];
        metrics.add(
            id,
            "requests_per_second",
            requests.len() as f64 * times.len() as f64 * 1e6 / times.iter().sum::<f64>(),
            "requests/s",
            false,
        );
        metrics.time(id, times);
        if !memory[i].is_empty() {
            let resident = summarize_us(std::mem::take(&mut memory[i])).0;
            metrics.add(id, "median_resident_bytes", resident, "bytes", false);
            if let Some(start) = initial_rss {
                metrics.add(
                    id,
                    "rss_delta_bytes",
                    resident - start as f64,
                    "bytes",
                    false,
                );
            }
        }
    }
}
