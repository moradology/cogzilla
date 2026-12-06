//! `cogzilla-ml stats` — streaming Welford corpus normalization & class-weight calculator.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use cogzilla_tiler::{
    BurnedLabels, ByteStore, CogBlockStore, TilerContext, ZarrByteStore, ZarrCaches,
    quantile_linear_type7_f32,
};
use futures_util::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};

use crate::MlError;
use crate::chip::{EvaluatedPatch, evaluate_patch, preload_labels};
use crate::manifest::{ManifestPatch, write_atomic};
use crate::morton::SplitMix64;
use crate::recipe::DatasetRecipe;

const RESERVOIR_CAP: usize = 32_768;

/// Configuration for `cogzilla-ml stats`.
#[derive(Debug, Clone)]
pub struct StatsConfig {
    pub recipe: DatasetRecipe,
    pub max_patches: Option<usize>,
    pub seed: u64,
    pub concurrency: usize,
    pub out: Option<PathBuf>,
}

impl Default for StatsConfig {
    fn default() -> Self {
        Self {
            recipe: DatasetRecipe::default(),
            max_patches: None,
            seed: 42,
            concurrency: 16,
            out: None,
        }
    }
}

/// Per-channel streaming Welford summary emitted in `stats.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelStatsReport {
    pub band: String,
    pub count: u64,
    pub total_pixels: u64,
    pub nodata_fraction: f64,
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub max: f64,
    pub p02: Option<f64>,
    pub p50: Option<f64>,
    pub p98: Option<f64>,
}

/// Per-class label counts and training weights emitted in `stats.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabelStatsReport {
    pub total_pixels: u64,
    pub class_counts: BTreeMap<i64, u64>,
    pub inverse_frequency_weights: BTreeMap<i64, f64>,
    pub median_frequency_weights: BTreeMap<i64, f64>,
}

/// Complete `stats.json` report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusStatsReport {
    pub patches_sampled: usize,
    pub modalities: BTreeMap<String, Vec<ChannelStatsReport>>,
    pub labels: Option<LabelStatsReport>,
}

/// Exact streaming Welford accumulator with bounded deterministic reservoir sampling for quantiles.
#[derive(Debug, Clone)]
pub struct WelfordChannel {
    pub band: String,
    pub count: u64,
    pub total_pixels: u64,
    pub mean: f64,
    pub m2: f64,
    pub min: f64,
    pub max: f64,
    reservoir: Vec<f32>,
    seen_for_reservoir: u64,
}

impl WelfordChannel {
    pub fn new(band: String) -> Self {
        Self {
            band,
            count: 0,
            total_pixels: 0,
            mean: 0.0,
            m2: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            reservoir: Vec::new(),
            seen_for_reservoir: 0,
        }
    }

    pub fn update_slice(&mut self, values: &[f32], mask: &[u8], rng: &mut SplitMix64) {
        for (&v, &m) in values.iter().zip(mask.iter()) {
            self.total_pixels += 1;
            if m == 0 || !v.is_finite() {
                continue;
            }
            let x = f64::from(v);
            self.count += 1;
            let delta = x - self.mean;
            self.mean += delta / (self.count as f64);
            let delta2 = x - self.mean;
            self.m2 += delta * delta2;
            if x < self.min {
                self.min = x;
            }
            if x > self.max {
                self.max = x;
            }

            // Algorithm R reservoir sampling for quantiles.
            self.seen_for_reservoir += 1;
            if self.reservoir.len() < RESERVOIR_CAP {
                self.reservoir.push(v);
            } else {
                let j = rng.gen_range(self.seen_for_reservoir as usize);
                if j < RESERVOIR_CAP {
                    self.reservoir[j] = v;
                }
            }
        }
    }

    pub fn finalize(mut self) -> ChannelStatsReport {
        let nodata_fraction = if self.total_pixels == 0 {
            1.0
        } else {
            ((self.total_pixels - self.count) as f64) / (self.total_pixels as f64)
        };
        let std = if self.count > 0 {
            (self.m2 / (self.count as f64)).max(0.0).sqrt()
        } else {
            0.0
        };
        let (p02, p50, p98) = if self.reservoir.is_empty() {
            (None, None, None)
        } else {
            self.reservoir.sort_by(|a, b| a.total_cmp(b));
            (
                Some(quantile_linear_type7_f32(&self.reservoir, 0.02)),
                Some(quantile_linear_type7_f32(&self.reservoir, 0.50)),
                Some(quantile_linear_type7_f32(&self.reservoir, 0.98)),
            )
        };
        ChannelStatsReport {
            band: self.band,
            count: self.count,
            total_pixels: self.total_pixels,
            nodata_fraction,
            mean: if self.count > 0 { self.mean } else { 0.0 },
            std,
            min: if self.count > 0 { self.min } else { 0.0 },
            max: if self.count > 0 { self.max } else { 0.0 },
            p02,
            p50,
            p98,
        }
    }
}

/// Compute streaming Welford normalization statistics and label class weights across `patches`.
pub async fn run_stats_with_store<S>(
    store: S,
    patches: &[ManifestPatch],
    cfg: &StatsConfig,
) -> Result<CorpusStatsReport, MlError>
where
    S: CogBlockStore + ByteStore + ZarrByteStore + Clone + 'static,
{
    let mut selected = patches.to_vec();
    let mut rng = SplitMix64::new(cfg.seed);
    if let Some(max_n) = cfg.max_patches
        && selected.len() > max_n
    {
        rng.shuffle(&mut selected);
        selected.truncate(max_n);
    }

    let ctx = Arc::new(TilerContext::new(store.clone(), 64 * 1024 * 1024));
    let zarr_caches = Arc::new(ZarrCaches::default());
    let loaded_labels = preload_labels(store, &cfg.recipe).await?;
    let recipe = Arc::new(cfg.recipe.clone());

    let mut mod_accs: BTreeMap<String, Vec<WelfordChannel>> = BTreeMap::new();
    let mut labels = LabelCounts::default();
    let mut patches_sampled = 0usize;

    let mut st = stream::iter(selected.into_iter().map(move |patch| {
        let ctx_c = ctx.clone();
        let zc = zarr_caches.clone();
        let rec = recipe.clone();
        let lbl = loaded_labels.clone();
        async move { evaluate_patch(ctx_c, zc, &patch, &rec, lbl.as_ref(), 0.0).await }
    }))
    .buffered(cfg.concurrency.max(1));

    while let Some(res) = st.next().await {
        let Some(ep) = res? else {
            continue;
        };
        patches_sampled += 1;
        accumulate_patch(&ep, &mut mod_accs, &mut labels, &mut rng)?;
    }

    let modalities: BTreeMap<String, Vec<ChannelStatsReport>> = mod_accs
        .into_iter()
        .map(|(k, chs)| (k, chs.into_iter().map(WelfordChannel::finalize).collect()))
        .collect();

    let labels = (!labels.counts.is_empty()).then(|| labels.finalize());

    let report = CorpusStatsReport {
        patches_sampled,
        modalities,
        labels,
    };

    if let Some(ref out_path) = cfg.out {
        let json_bytes = serde_json::to_vec_pretty(&report)?;
        write_atomic(out_path, &json_bytes)?;
    }

    Ok(report)
}

fn accumulate_patch(
    ep: &EvaluatedPatch,
    mod_accs: &mut BTreeMap<String, Vec<WelfordChannel>>,
    labels: &mut LabelCounts,
    rng: &mut SplitMix64,
) -> Result<(), MlError> {
    for m in &ep.modalities {
        let pixels = m.width * m.height;
        let band_name = |c: usize| m.band_names.get(c).cloned().unwrap_or_else(|| format!("b{}", c + 1));
        let entry = mod_accs
            .entry(m.name.clone())
            .or_insert_with(|| (0..m.channels).map(|c| WelfordChannel::new(band_name(c))).collect());
        if entry.len() != m.channels || entry.iter().enumerate().any(|(c, ch)| ch.band != band_name(c)) {
            return Err(MlError::InvalidArgument(format!(
                "patch {:?}, modality {:?}: band count or names differ from earlier patches",
                ep.patch.patch_id, m.name
            )));
        }
        for (c, channel) in entry.iter_mut().enumerate() {
            let slice = &m.data_f32[c * pixels..(c + 1) * pixels];
            channel.update_slice(slice, &m.valid_mask, rng);
        }
    }

    if let Some(ref lbl) = ep.label {
        match lbl {
            BurnedLabels::I32 { data, .. } => labels.add_patch(data),
            BurnedLabels::U32 { data, .. } => labels.add_patch(data),
            BurnedLabels::FractionalF32 { .. } => {}
        }
    }
    Ok(())
}

#[derive(Default)]
struct LabelCounts {
    counts: BTreeMap<i64, u64>,
    pixels_in_containing_patches: BTreeMap<i64, u64>,
}

impl LabelCounts {
    fn add_patch<T: Copy + Into<i64>>(&mut self, data: &[T]) {
        let mut patch_counts = BTreeMap::<_, u64>::new();
        for &value in data {
            *patch_counts.entry(value.into()).or_default() += 1;
        }
        for (class, count) in patch_counts {
            *self.counts.entry(class).or_default() += count;
            *self.pixels_in_containing_patches.entry(class).or_default() += data.len() as u64;
        }
    }

    fn finalize(self) -> LabelStatsReport {
        let class_counts = self.counts;
        let total_pixels = class_counts.values().sum::<u64>();
        let n_classes = class_counts.len().max(1) as f64;
        let frequency =
            |cls: &i64, count: u64| count as f64 / self.pixels_in_containing_patches[cls].max(1) as f64;
        let mut freqs: Vec<_> = class_counts.iter().map(|(cls, &cnt)| frequency(cls, cnt)).collect();
        freqs.sort_by(|a, b| a.total_cmp(b));
        let median_freq = if freqs.is_empty() {
            1.0
        } else if freqs.len() % 2 == 1 {
            freqs[freqs.len() / 2]
        } else {
            0.5 * (freqs[freqs.len() / 2 - 1] + freqs[freqs.len() / 2])
        };

        let mut inv = BTreeMap::new();
        let mut med = BTreeMap::new();
        for (&cls, &cnt) in &class_counts {
            let freq = frequency(&cls, cnt);
            let inv_w = if cnt > 0 { (total_pixels as f64) / (n_classes * (cnt as f64)) } else { 0.0 };
            let med_w = if freq > 0.0 { median_freq / freq } else { 0.0 };
            inv.insert(cls, inv_w);
            med.insert(cls, med_w);
        }

        LabelStatsReport {
            total_pixels,
            class_counts,
            inverse_frequency_weights: inv,
            median_frequency_weights: med,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn welford_matches_analytical_mean_std() {
        let vals = [2.0f32, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0, f32::NAN];
        let mask = [1u8, 1, 1, 1, 1, 1, 1, 1, 0];
        let mut ch = WelfordChannel::new("b1".into());
        let mut rng = SplitMix64::new(1);
        ch.update_slice(&vals, &mask, &mut rng);
        let rep = ch.finalize();
        assert_eq!(rep.count, 8);
        assert_eq!(rep.total_pixels, 9);
        assert!((rep.mean - 5.0).abs() < 1e-12);
        assert!((rep.std - 2.0).abs() < 1e-12);
        assert!((rep.min - 2.0).abs() < 1e-12);
        assert!((rep.max - 9.0).abs() < 1e-12);
    }

    #[test]
    fn welford_excludes_nodata_nan_and_inf_and_handles_empty() {
        // Empty channel
        let empty = WelfordChannel::new("empty".into()).finalize();
        assert_eq!(empty.count, 0);
        assert_eq!(empty.total_pixels, 0);
        assert_eq!(empty.nodata_fraction, 1.0);
        assert_eq!(empty.mean, 0.0);
        assert_eq!(empty.std, 0.0);
        assert_eq!(empty.min, 0.0);
        assert_eq!(empty.max, 0.0);
        assert!(empty.p02.is_none() && empty.p50.is_none() && empty.p98.is_none());

        // Mixed valid, masked, NaN, +Inf, -Inf
        let vals = [10.0f32, 20.0, 30.0, 999.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        let mask = [1u8, 1, 1, 0, 1, 1, 1];
        let mut ch = WelfordChannel::new("b2".into());
        let mut rng = SplitMix64::new(7);
        ch.update_slice(&vals, &mask, &mut rng);
        let rep = ch.finalize();
        assert_eq!(rep.count, 3);
        assert_eq!(rep.total_pixels, 7);
        assert!((rep.nodata_fraction - (4.0 / 7.0)).abs() < 1e-12);
        assert!((rep.mean - 20.0).abs() < 1e-12);
        let expected_std = (200.0f64 / 3.0).sqrt();
        assert!((rep.std - expected_std).abs() < 1e-12);
        assert_eq!(rep.min, 10.0);
        assert_eq!(rep.max, 30.0);
        assert!((rep.p50.unwrap() - 20.0).abs() < 1e-6);
    }

    #[test]
    fn welford_numerical_stability_with_large_offset() {
        // Large offset where naive E[X^2] - E[X]^2 suffers catastrophic cancellation.
        let base = 10_000_000.0f32;
        let vals: Vec<f32> = [1.0, 2.0, 3.0, 4.0, 5.0].iter().map(|&d| base + d).collect();
        let mask = vec![1u8; vals.len()];
        let mut ch = WelfordChannel::new("stable".into());
        let mut rng = SplitMix64::new(42);
        ch.update_slice(&vals, &mask, &mut rng);
        let rep = ch.finalize();
        assert_eq!(rep.count, 5);
        assert!((rep.mean - (f64::from(base) + 3.0)).abs() < 1e-9);
        assert!((rep.std - 2.0f64.sqrt()).abs() < 1e-9);
    }

    #[test]
    fn welford_streaming_multi_chunk_and_reservoir_bound() {
        let n = RESERVOIR_CAP + 4_000;
        let vals: Vec<f32> = (0..n).map(|i| (i % 100) as f32).collect();
        let mask = vec![1u8; n];

        let mut single = WelfordChannel::new("s".into());
        let mut rng_s = SplitMix64::new(11);
        single.update_slice(&vals, &mask, &mut rng_s);

        let mut chunked = WelfordChannel::new("c".into());
        let mut rng_c = SplitMix64::new(11);
        for chunk in vals.chunks(1024) {
            chunked.update_slice(chunk, &vec![1u8; chunk.len()], &mut rng_c);
        }
        assert_eq!(chunked.reservoir.len(), RESERVOIR_CAP);

        let rep_s = single.finalize();
        let rep_c = chunked.finalize();
        assert_eq!(rep_s.count, n as u64);
        assert_eq!(rep_c.count, n as u64);
        assert!((rep_s.mean - rep_c.mean).abs() < 1e-10);
        assert!((rep_s.std - rep_c.std).abs() < 1e-10);
        assert_eq!(rep_s.p50, rep_c.p50);
    }

    #[test]
    fn finalize_label_weights_inverse_and_median_frequency() {
        // Odd number of classes: counts 10, 30, 60 (total 100), freqs 0.1, 0.3, 0.6 -> median 0.3
        let mut counts = BTreeMap::new();
        counts.insert(0, 60);
        counts.insert(1, 30);
        counts.insert(2, 10);
        let rep = LabelCounts {
            pixels_in_containing_patches: counts.keys().map(|&c| (c, 100)).collect(),
            counts,
        }
        .finalize();
        assert_eq!(rep.total_pixels, 100);
        assert!((rep.inverse_frequency_weights[&0] - (100.0 / 180.0)).abs() < 1e-12);
        assert!((rep.inverse_frequency_weights[&1] - (100.0 / 90.0)).abs() < 1e-12);
        assert!((rep.inverse_frequency_weights[&2] - (100.0 / 30.0)).abs() < 1e-12);
        assert!((rep.median_frequency_weights[&0] - 0.5).abs() < 1e-12);
        assert!((rep.median_frequency_weights[&1] - 1.0).abs() < 1e-12);
        assert!((rep.median_frequency_weights[&2] - 3.0).abs() < 1e-12);

        // Even number of classes (including a zero-count class): counts 0, 20, 30, 50 (total 100)
        // sorted freqs: 0.0, 0.2, 0.3, 0.5 -> median = 0.25
        let mut even_counts = BTreeMap::new();
        even_counts.insert(0, 0);
        even_counts.insert(1, 20);
        even_counts.insert(2, 30);
        even_counts.insert(3, 50);
        let rep_even = LabelCounts {
            pixels_in_containing_patches: even_counts.keys().map(|&c| (c, 100)).collect(),
            counts: even_counts,
        }
        .finalize();
        assert_eq!(rep_even.inverse_frequency_weights[&0], 0.0);
        assert_eq!(rep_even.median_frequency_weights[&0], 0.0);
        assert!((rep_even.median_frequency_weights[&1] - (0.25 / 0.2)).abs() < 1e-12);
        assert!((rep_even.median_frequency_weights[&3] - (0.25 / 0.5)).abs() < 1e-12);
    }

    #[test]
    fn median_frequency_uses_only_patches_containing_the_class() {
        let mut labels = LabelCounts::default();
        for patch in [[0, 0], [0, 0], [1, 1]] {
            labels.add_patch(&patch);
        }
        let report = labels.finalize();
        assert_eq!(report.median_frequency_weights, BTreeMap::from([(0, 1.0), (1, 1.0)]));
        assert_eq!(report.inverse_frequency_weights, BTreeMap::from([(0, 0.75), (1, 1.5)]));
    }

    #[test]
    fn accumulate_patch_tracks_modalities_and_label_variants() {
        use crate::chip::EvaluatedModality;

        let patch = ManifestPatch {
            patch_id: "p0".into(),
            epsg: 32610,
            affine: [10.0, 0.0, 500_000.0, 0.0, -10.0, 4_200_000.0],
            width: 2,
            height: 2,
            bbox: [-122.5, 37.7, -122.4, 37.8],
            scene_ids: vec![],
            timestamp: None,
        };
        let ep_i32 = EvaluatedPatch {
            patch: patch.clone(),
            modalities: vec![EvaluatedModality {
                name: "rgb".into(),
                channels: 2,
                width: 2,
                height: 2,
                data_f32: vec![1.0, 2.0, 3.0, 4.0, 10.0, 10.0, 10.0, 10.0],
                valid_mask: vec![1, 1, 1, 0],
                band_names: vec!["red".into()], // second band should fall back to "b2"
                nodata: None,
            }],
            label: Some(BurnedLabels::I32 {
                data: vec![0, 1, 1, 2],
                width: 2,
                height: 2,
            }),
        };
        let ep_u32 = EvaluatedPatch {
            patch: patch.clone(),
            modalities: vec![],
            label: Some(BurnedLabels::U32 {
                data: vec![1, 2, 2, 2],
                width: 2,
                height: 2,
            }),
        };
        let ep_frac = EvaluatedPatch {
            patch,
            modalities: vec![],
            label: Some(BurnedLabels::FractionalF32 {
                data: vec![0.5; 4],
                classes: 1,
                width: 2,
                height: 2,
            }),
        };

        let mut mod_accs = BTreeMap::new();
        let mut labels = LabelCounts::default();
        let mut rng = SplitMix64::new(5);

        accumulate_patch(&ep_i32, &mut mod_accs, &mut labels, &mut rng).unwrap();
        accumulate_patch(&ep_u32, &mut mod_accs, &mut labels, &mut rng).unwrap();
        accumulate_patch(&ep_frac, &mut mod_accs, &mut labels, &mut rng).unwrap();

        let mut single = ep_i32.clone();
        let m = &mut single.modalities[0];
        (m.width, m.height, m.channels) = (1, 1, 1);
        m.data_f32 = vec![2.0];
        m.valid_mask = vec![1];
        let mut schema = BTreeMap::new();
        let mut unused = LabelCounts::default();
        accumulate_patch(&single, &mut schema, &mut unused, &mut rng).unwrap();
        let m = &mut single.modalities[0];
        m.channels = 2;
        m.data_f32 = vec![4.0, 10.0];
        m.band_names.push("nir".into());
        assert!(accumulate_patch(&single, &mut schema, &mut unused, &mut rng).is_err());
        single.modalities[0].channels = 1;
        single.modalities[0].band_names = vec!["nir".into()];
        assert!(accumulate_patch(&single, &mut schema, &mut unused, &mut rng).is_err());

        let rgb = mod_accs.remove("rgb").unwrap();
        assert_eq!(rgb.len(), 2);
        assert_eq!(rgb[0].band, "red");
        assert_eq!(rgb[1].band, "b2");
        let r0 = rgb[0].clone().finalize();
        assert_eq!(r0.count, 3);
        assert!((r0.mean - 2.0).abs() < 1e-12);
        let report = labels.finalize();
        let class_counts = report.class_counts;
        assert_eq!(report.total_pixels, 8);
        assert_eq!(class_counts[&0], 1);
        assert_eq!(class_counts[&1], 3);
        assert_eq!(class_counts[&2], 4);
    }
}
