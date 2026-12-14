//! `cogzilla-ml stats` — streaming Welford corpus normalization & class-weight calculator.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use cogzilla_tiler::{
    BurnedLabels, ByteStore, CogBlockStore, TilerContext, ZarrCaches, quantile_linear_type7_f32,
};
use futures_util::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};

use crate::MlError;
use crate::chip::{EvaluatedPatch, MosaicCatalogCache, evaluate_patch_inner, preload_labels};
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
    /// Fraction of nodata/masked pixels in `[0.0, 1.0]` (`1.0 - valid_fraction`).
    pub nodata_fraction: f64,
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub max: f64,
    pub p02: Option<f64>,
    pub p50: Option<f64>,
    pub p98: Option<f64>,
}

impl ChannelStatsReport {
    /// Percentage of valid pixels on the `0.0..=100.0` scale, matching `BandStats::valid_percent`.
    #[inline]
    pub fn valid_percent(&self) -> f64 {
        (1.0 - self.nodata_fraction).clamp(0.0, 1.0) * 100.0
    }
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
    S: CogBlockStore + ByteStore + Clone + 'static,
{
    crate::chip::validate_modality_names(cfg.recipe.modalities.iter().map(|m| m.name.as_str()))?;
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
    let mosaic_catalogs = Arc::new(MosaicCatalogCache::default());
    let loaded_labels = preload_labels(store, &cfg.recipe).await?;
    let recipe = Arc::new(cfg.recipe.clone());

    let mut mod_accs: BTreeMap<String, Vec<WelfordChannel>> = BTreeMap::new();
    let mut labels = LabelCounts::default();
    let mut patches_sampled = 0usize;

    let mut st =
        stream::iter(selected.into_iter().map(move |patch| {
            let ctx_c = ctx.clone();
            let zc = zarr_caches.clone();
            let mc = mosaic_catalogs.clone();
            let rec = recipe.clone();
            let lbl = loaded_labels.clone();
            async move {
                evaluate_patch_inner(ctx_c, zc, Some(mc), &patch, &rec, lbl.as_ref(), 0.0).await
            }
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
        let band_name = |c: usize| {
            m.band_names
                .get(c)
                .cloned()
                .unwrap_or_else(|| format!("b{}", c + 1))
        };
        let entry = mod_accs.entry(m.name.clone()).or_insert_with(|| {
            (0..m.channels)
                .map(|c| WelfordChannel::new(band_name(c)))
                .collect()
        });
        if entry.len() != m.channels
            || entry
                .iter()
                .enumerate()
                .any(|(c, ch)| ch.band != band_name(c))
        {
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
        let frequency = |cls: &i64, count: u64| {
            count as f64 / self.pixels_in_containing_patches[cls].max(1) as f64
        };
        let mut freqs: Vec<_> = class_counts
            .iter()
            .map(|(cls, &cnt)| frequency(cls, cnt))
            .collect();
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
            let inv_w = if cnt > 0 {
                (total_pixels as f64) / (n_classes * (cnt as f64))
            } else {
                0.0
            };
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
mod tests;
