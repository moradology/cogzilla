use super::*;
use serde_json::json;
use std::{ops::Not, sync::LazyLock};

pub const GROUPS: &[(&str, &str)] = &[
    ("BM-15", "zarr"),
    ("BM-16", "mosaic"),
    ("BM-17", "stats"),
    ("BM-18", "reproj"),
    ("BM-19", "cache"),
    ("BM-20", "gpu"),
    ("BM-21", "kernels"),
    ("BM-22", "viewport"),
];

pub fn group(id: &str) -> &'static str {
    GROUPS
        .iter()
        .find(|(prefix, _)| id.starts_with(prefix))
        .map_or("cog", |(_, group)| group)
}

/// Forward and reverse passes place each case equally far from the start on average.
pub fn balanced(n: usize) -> impl Iterator<Item = usize> + Clone {
    (0..n).chain((0..n).rev())
}

pub fn timings(n: usize) -> impl Iterator<Item = usize> {
    balanced(n).cycle().take(10 * n)
}

static MACHINE: LazyLock<String> = LazyLock::new(|| {
    let host = std::env::var("COGZILLA_BENCH_MACHINE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            let out = std::process::Command::new("hostname").output().ok()?;
            let name = String::from_utf8(out.stdout).ok()?.trim().to_owned();
            (out.status.success() && !name.is_empty()).then_some(name)
        })
        .expect("set COGZILLA_BENCH_MACHINE when hostname is unavailable");
    format!(
        "{host}-{}-{}-{}cpu",
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::thread::available_parallelism().map_or(1, usize::from)
    )
});

#[derive(Serialize)]
struct Measurement {
    metric: String,
    value: f64,
    unit: String,
}

#[derive(Serialize)]
struct MetricRecord {
    schema_version: u32,
    benchmark_id: String,
    group: &'static str,
    #[serde(flatten)]
    measurement: Option<Measurement>,
    deterministic: bool,
    commit: &'static str,
    machine: &'static str,
    build_flags: &'static str,
    #[serde(skip_serializing_if = "Not::not")]
    skipped: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    skip_reason: Option<String>,
}

#[derive(Default)]
pub struct Metrics {
    records: Vec<MetricRecord>,
    timings: Vec<BenchResult>,
}

impl Metrics {
    fn record(
        &mut self,
        id: &str,
        measurement: Option<Measurement>,
        deterministic: bool,
        reason: Option<String>,
    ) {
        self.records.push(MetricRecord {
            schema_version: 1,
            benchmark_id: id.into(),
            group: group(id),
            measurement,
            deterministic,
            commit: env!("BENCH_COMMIT"),
            machine: &MACHINE,
            build_flags: env!("BENCH_FLAGS"),
            skipped: reason.is_some(),
            skip_reason: reason,
        });
    }

    pub fn add(&mut self, id: &str, metric: &str, value: f64, unit: &str, deterministic: bool) {
        assert!(value.is_finite());
        println!("{id} {metric} = {value} {unit}");
        self.record(
            id,
            Some(Measurement {
                metric: metric.into(),
                value,
                unit: unit.into(),
            }),
            deterministic,
            None,
        );
    }

    pub fn skipped(&mut self, id: &str, reason: &str) {
        println!("{id} skipped ({reason})");
        self.record(id, None, false, Some(reason.into()));
    }

    pub fn time(&mut self, id: &str, mut samples: Vec<f64>) -> f64 {
        samples.sort_by(f64::total_cmp);
        let (median_us, p99_us) = summarize_sorted_us(&samples);
        let percentile = |fraction: f64| {
            let pos = (samples.len() - 1) as f64 * fraction;
            let lo = samples[pos.floor() as usize];
            lo + (samples[pos.ceil() as usize] - lo) * pos.fract()
        };
        let p25 = percentile(0.25);
        let p75 = percentile(0.75);
        self.add(id, "median_us", median_us, "us", false);
        self.add(id, "p25_us", p25, "us", false);
        self.add(id, "p75_us", p75, "us", false);
        self.add(id, "sample_count", samples.len() as f64, "samples", false);
        self.timings.push(BenchResult {
            id: id.into(),
            name: id.splitn(3, '-').nth(2).unwrap_or(id).replace('-', " "),
            median_us,
            p99_us,
            throughput_note: String::new(),
            extra: json!({"p25_us": p25, "p75_us": p75, "sample_count": samples.len()}),
        });
        median_us
    }

    pub fn legacy(&mut self, results: &[BenchResult]) {
        for row in results {
            if matches!(row.id.get(..5), Some("BM-07" | "BM-08" | "BM-13")) {
                for (key, value) in row.extra.as_object().unwrap() {
                    if let Some(n) = value.as_f64() {
                        let unit = if key.ends_with("_ms") {
                            "ms"
                        } else if key.ends_with("_us") {
                            "us"
                        } else if key == "qps" {
                            "tiles/s"
                        } else if key.ends_with("bytes") {
                            "bytes"
                        } else {
                            "requests"
                        };
                        self.add(&row.id, key, n, unit, false);
                    }
                }
            } else {
                self.add(&row.id, "median_us", row.median_us, "us", false);
                self.add(&row.id, "p99_us", row.p99_us, "us", false);
            }
        }
    }

    pub fn finish(self, args: &Args) -> Vec<BenchResult> {
        let path = args
            .schema_json
            .clone()
            .unwrap_or_else(|| args.results_dir.join("cogmark_metrics.json"));
        std::fs::write(&path, serde_json::to_vec_pretty(&self.records).unwrap()).unwrap();
        println!("Saved {} metrics to {}", self.records.len(), path.display());
        self.timings
    }
}
