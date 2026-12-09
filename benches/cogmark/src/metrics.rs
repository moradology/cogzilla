use super::*;
use serde_json::{Value, json};

pub const GROUPS: &[(&str, &str)] = &[
    ("BM-15", "zarr"),
    ("BM-16", "mosaic"),
    ("BM-17", "stats"),
    ("BM-18", "reproj"),
    ("BM-19", "cache"),
    ("BM-20", "gpu"),
    ("BM-21", "kernels"),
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

#[derive(Default)]
pub struct Metrics(Vec<Value>);

impl Metrics {
    pub fn add(&mut self, id: &str, metric: &str, value: f64, unit: &str, deterministic: bool) {
        assert!(value.is_finite());
        println!("{id} {metric} = {value} {unit}");
        self.0.push(json!({"benchmark_id":id,"group":group(id),"metric":metric,"value":value,"unit":unit,"deterministic":deterministic,
            "commit":env!("BENCH_COMMIT"),"machine":format!("{}-{}-{}cpu",std::env::consts::OS,std::env::consts::ARCH,std::thread::available_parallelism().map_or(1,usize::from)),
            "build_flags":env!("BENCH_FLAGS")}));
    }

    pub fn skipped(&mut self, id: &str, reason: &str) {
        println!("{id} skipped ({reason})");
        self.add(id, "skipped", 1.0, "boolean", false);
    }

    pub fn time(&mut self, id: &str, samples: Vec<f64>) -> f64 {
        let max = samples.iter().copied().reduce(f64::max).unwrap();
        let (med, _) = summarize_us(samples);
        self.add(id, "median_us", med, "us", false);
        self.add(id, "max_us", max, "us", false);
        med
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

    pub fn finish(&self, args: &Args) {
        let path = args
            .schema_json
            .clone()
            .unwrap_or_else(|| args.results_dir.join("cogmark_metrics.json"));
        std::fs::write(&path, serde_json::to_vec_pretty(&self.0).unwrap()).unwrap();
        println!("Saved {} metrics to {}", self.0.len(), path.display());
    }
}
