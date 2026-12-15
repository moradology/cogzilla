//! Cogzilla's statistics options, TiTiler-shaped band statistics, and `BandData` / `SampleType`
//! bridges over the `exactcover` band-statistics engine.
//!
//! [`StatsOptions`] here is a superset of the engine's options: it also carries the dataset-read
//! parameters (band selection, band-math expressions, preview size, resampling) the tiler needs.
//! [`StatsOptions::core`] projects it onto [`exactcover::StatsOptions`].
//!
//! The engine returns typed [`exactcover::BandStats`]; [`BandStats`] here is the response shape
//! Cogzilla serves (TiTiler-compatible JSON through [`BandStats::to_json`]), built from an engine
//! result with [`BandStats::from_engine`] / [`to_titiler_json`].

use std::borrow::Cow;
use std::num::NonZeroUsize;

use cogzilla_kernel::ResampleMode;
use cogzilla_raster::{BandData, SampleType};
use exactcover::histogram::HistDtype;
use exactcover::{GeomMeasure, Histogram, HistogramSpec, TileRegion, ValueTransform, Weighting};

use crate::error::ZonalError;

pub use exactcover::StatsOptions as CoreStatsOptions;
pub use exactcover::{StatCount, StatScalar};

/// Statistics and raster sampling options. For an in-memory band, start with
/// [`StatsOptions::default`] and set only the desired percentiles or histogram options.
#[derive(Debug, Clone)]
pub struct StatsOptions {
    /// Requested percentiles on the `0.0..=100.0` percentage scale (default `[2.0, 98.0]`).
    pub percentiles: Vec<f64>,
    /// Number of equal-width numeric bins (default 10, clamped to 1 through 1000).
    pub histogram_bins: usize,
    /// Explicit numeric bin edges, overriding the bin count and range.
    pub histogram_edges: Option<Vec<f64>>,
    /// Lower and upper limits for equal-width bins. Defaults to the observed range.
    pub histogram_range: Option<(f64, f64)>,
    /// Count occurrences of individual values instead of grouping them into numeric bins.
    pub categorical: bool,
    /// Values to include in a categorical histogram, in output order.
    pub categories: Option<Vec<f64>>,
    /// One-based band indices for dataset reads.
    pub bidx: Option<Vec<u16>>,
    /// Named expressions to evaluate on dataset bands before computing statistics.
    pub expressions: Option<Vec<(String, cogzilla_kernel::Program)>>,
    /// Destination grid for masked dataset reads. None allows native coverage.
    pub dst_crs: Option<cogzilla_proj::CrsModel>,
    /// Requested sampling width in pixels for dataset reads.
    pub width: Option<u32>,
    /// Requested sampling height in pixels for dataset reads.
    pub height: Option<u32>,
    /// Whether the caller supplied a maximum preview size for dataset sampling.
    pub max_size_explicit: bool,
    /// Weight zonal statistics by covered area.
    pub area_weighted: bool,
    /// The type numpy builds the histogram's bin edges in, for paths that only see `f32` values;
    /// `None` infers it from the values (see [`HistDtype::infer`]).
    pub hist_dtype: Option<HistDtype>,
    /// `resampling`: how a whole raster's statistics read it at a size between its levels
    /// (rio-tiler reads its preview with it). Nearest picks the pixel under each centre.
    pub resample: ResampleMode,
}

impl Default for StatsOptions {
    fn default() -> Self {
        Self {
            percentiles: vec![2.0, 98.0],
            histogram_bins: 10,
            histogram_edges: None,
            histogram_range: None,
            categorical: false,
            categories: None,
            bidx: None,
            expressions: None,
            dst_crs: None,
            width: None,
            height: None,
            max_size_explicit: false,
            area_weighted: true,
            hist_dtype: None,
            resample: ResampleMode::Nearest,
        }
    }
}

impl StatsOptions {
    /// The engine-level options (percentiles, histogram, weighting) of this request, for
    /// unweighted (dense / tiled) statistics: a categorical histogram only when `categorical`.
    pub fn core(&self) -> exactcover::StatsOptions {
        self.core_with(self.categorical, self.hist_dtype)
    }

    /// [`Self::core`] for zonal (coverage-weighted) statistics, where a non-empty `categories`
    /// list also selects a categorical histogram.
    pub fn zonal_core(&self) -> exactcover::StatsOptions {
        self.core_with(self.is_zonal_categorical(), self.hist_dtype)
    }

    /// Whether a coverage-weighted request needs a categorical histogram.
    pub fn is_zonal_categorical(&self) -> bool {
        self.categorical || self.categories.as_ref().is_some_and(|c| !c.is_empty())
    }

    /// [`Self::core`] with the numeric-bin edge precision forced to `dtype`.
    pub fn core_with_dtype(&self, dtype: Option<HistDtype>) -> exactcover::StatsOptions {
        self.core_with(self.categorical, dtype)
    }

    fn core_with(&self, categorical: bool, dtype: Option<HistDtype>) -> exactcover::StatsOptions {
        let histogram = if categorical {
            HistogramSpec::Categorical {
                categories: self.categories.clone(),
            }
        } else if let Some(edges) = self.histogram_edges.as_ref().filter(|e| e.len() >= 2) {
            HistogramSpec::Edges(edges.clone())
        } else {
            HistogramSpec::Bins {
                count: self.histogram_bins,
                range: self.histogram_range,
                dtype,
            }
        };
        exactcover::StatsOptions::new()
            .with_percentiles(self.percentiles.clone())
            .with_histogram(histogram)
            .with_weighting(if self.area_weighted {
                Weighting::Area
            } else {
                Weighting::Coverage
            })
    }

    /// numpy's histogram bin edges for this request over data spanning `min_max`.
    pub fn histogram_bin_edges(
        &self,
        min_max: Option<(f64, f64)>,
        dtype: HistDtype,
    ) -> Result<Vec<f64>, ZonalError> {
        exactcover::histogram::bin_edges(
            self.histogram_bins.clamp(1, 1000),
            self.histogram_edges.as_deref(),
            self.histogram_range,
            min_max,
            dtype,
        )
    }
}

impl From<&StatsOptions> for exactcover::StatsOptions {
    fn from(opts: &StatsOptions) -> Self {
        opts.core()
    }
}

// ---------------------------------------------------------------------------------------------
// TiTiler-shaped band statistics
// ---------------------------------------------------------------------------------------------

fn stat_scalar_json(v: Option<StatScalar>) -> serde_json::Value {
    match v {
        Some(StatScalar::F32(v)) => serde_json::json!(v),
        Some(StatScalar::F64(v)) => serde_json::json!(v),
        None => serde_json::Value::Null,
    }
}

fn stat_count_json(c: StatCount) -> serde_json::Value {
    match c {
        StatCount::Int(v) => serde_json::json!(v),
        StatCount::Float(v) => serde_json::json!(v),
    }
}

/// Band histogram payload for [`BandStats`].
#[derive(Debug, Clone)]
pub enum BandHistogram {
    /// Integer bin counts and their numeric edges.
    NumericInt(Vec<u64>, Vec<f64>),
    /// Coverage-weighted bin totals and their numeric edges.
    NumericFloat(Vec<f64>, Vec<f64>),
    /// Category counts and labels in their serialized representation.
    Categorical(serde_json::Value),
    /// The requested numeric bins cannot be represented at the selected precision.
    Error(String),
}

impl BandHistogram {
    /// Build a numeric histogram, retaining an edge error alongside other valid band statistics.
    pub fn from_edges(
        edges: Result<Vec<f64>, ZonalError>,
        build: impl FnOnce(Vec<f64>) -> Self,
    ) -> Self {
        match edges {
            Ok(edges) => build(edges),
            Err(err) => Self::Error(err.to_string()),
        }
    }

    fn to_json(&self) -> serde_json::Value {
        match self {
            Self::Error(message) => serde_json::json!({"error": message}),
            Self::NumericInt(counts, edges) => serde_json::json!([counts, edges]),
            Self::NumericFloat(counts, edges) => serde_json::json!([counts, edges]),
            Self::Categorical(val) => val.clone(),
        }
    }
}

/// Which reducer produced an [`exactcover::BandStats`]; selects the TiTiler wire formatting of
/// its counts and category labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatsFlavor {
    /// Unweighted dense / tiled statistics: integer counts, integral labels as JSON integers.
    Dense,
    /// rio-tiler weighted-step statistics: integer histogram counts; integral labels as JSON
    /// integers when every valid value is integral (`integral_values`).
    WeightedStep {
        /// Whether every valid sample is a whole number.
        integral_values: bool,
    },
    /// Exact coverage-weighted zonal statistics: coverage-sum counts, float labels, and the
    /// zone's `area` / `length` / `category_areas`.
    Zonal,
}

impl StatsFlavor {
    /// The flavor of an engine result: zonal when it carries a geometry measure, dense when its
    /// count is an exact integer, weighted-step otherwise.
    pub fn infer(stats: &exactcover::BandStats) -> Self {
        if !matches!(stats.measure, GeomMeasure::None) {
            Self::Zonal
        } else if matches!(stats.count, StatCount::Int(_)) {
            Self::Dense
        } else {
            Self::WeightedStep {
                integral_values: false,
            }
        }
    }
}

/// Unified typed representation of a single band's statistics response, serialised through a
/// single [`BandStats::to_json`] implementation.
#[derive(Debug, Clone)]
pub struct BandStats {
    /// Smallest valid sample.
    pub min: Option<StatScalar>,
    /// Largest valid sample.
    pub max: Option<StatScalar>,
    /// Mean of valid samples.
    pub mean: Option<f64>,
    /// Valid sample count or summed coverage weight.
    pub count: StatCount,
    /// Sum of valid sample values, weighted for zonal statistics.
    pub sum: f64,
    /// Population standard deviation.
    pub std: Option<f64>,
    /// Median valid value.
    pub median: Option<StatScalar>,
    /// Most frequent valid value.
    pub majority: Option<StatScalar>,
    /// Least frequent observed value.
    pub minority: Option<StatScalar>,
    /// Number of distinct valid values.
    pub unique: StatCount,
    /// Percentage of valid pixels on the `0.0..=100.0` scale (TiTiler `valid_percent` wire field).
    pub valid_percent: f64,
    /// Masked pixel count or equivalent coverage.
    pub masked_pixels: StatCount,
    /// Valid pixel count or equivalent coverage.
    pub valid_pixels: StatCount,
    /// Requested percentages paired with their quantiles.
    pub percentiles: Vec<(f64, Option<StatScalar>)>,
    /// Histogram counts and bin edges or category labels.
    pub histogram: BandHistogram,
    /// Per-category counts when categorical output is enabled.
    pub categories: Option<serde_json::Map<String, serde_json::Value>>,
    /// Per-category covered areas when available.
    pub category_areas: Option<serde_json::Map<String, serde_json::Value>>,
    /// `None` omits the key (non-zonal); `Some(None)` emits `"area": null` (Point/Line);
    /// `Some(Some(m2))` emits `"area": m2` (Polygon).
    pub area: Option<Option<f64>>,
    /// Length of a sampled line in meters, when available.
    pub length: Option<f64>,
    /// Band description supplied by the caller.
    pub description: Option<String>,
}

impl BandStats {
    /// Fraction of valid pixels normalized to `[0.0, 1.0]` (`valid_percent / 100.0`, clamped).
    #[inline]
    pub fn valid_fraction(&self) -> f64 {
        (self.valid_percent / 100.0).clamp(0.0, 1.0)
    }

    /// Construct an empty (all-masked / zero-valid-pixel) band statistics struct.
    pub fn empty(
        masked_pixels: StatCount,
        description: Option<String>,
        opts: &StatsOptions,
        dtype: HistDtype,
    ) -> Self {
        let histogram = if opts.categorical {
            BandHistogram::Categorical(serde_json::json!([[], []]))
        } else {
            let edges = opts.histogram_bin_edges(None, dtype);
            BandHistogram::from_edges(edges, |edges| {
                BandHistogram::NumericInt(vec![0; edges.len() - 1], edges)
            })
        };
        Self {
            min: None,
            max: None,
            mean: None,
            count: StatCount::Int(0),
            sum: 0.0,
            std: None,
            median: None,
            majority: None,
            minority: None,
            unique: StatCount::Int(0),
            valid_percent: 0.0,
            masked_pixels,
            valid_pixels: StatCount::Int(0),
            percentiles: opts.percentiles.iter().map(|&p| (p, None)).collect(),
            histogram,
            categories: opts.categorical.then(serde_json::Map::new),
            category_areas: None,
            area: None,
            length: None,
            description,
        }
    }

    /// Shape an engine result as Cogzilla's TiTiler response. `opts` (with the edge `dtype` the
    /// engine used, when known) only reproduces the message of an unrepresentable histogram.
    pub fn from_engine(
        stats: exactcover::BandStats,
        description: &str,
        flavor: StatsFlavor,
        opts: &exactcover::StatsOptions,
        dtype: Option<HistDtype>,
    ) -> Self {
        let empty = matches!(stats.count, StatCount::Int(0)) && stats.min.is_none();
        let int_counts = !matches!(flavor, StatsFlavor::Zonal);
        let label = |v: f64| -> serde_json::Value {
            let as_int = match flavor {
                StatsFlavor::Dense => {
                    v.fract() == 0.0 && v >= (i64::MIN as f64) && v < (i64::MAX as f64)
                }
                StatsFlavor::WeightedStep { integral_values } => {
                    integral_values && v.fract() == 0.0 && v.abs() < 9.0e15
                }
                StatsFlavor::Zonal => false,
            };
            if as_int {
                serde_json::json!(v as i64)
            } else {
                serde_json::json!(v)
            }
        };
        let count = |c: f64| -> serde_json::Value {
            if int_counts {
                serde_json::json!(c as u64)
            } else {
                serde_json::json!(c)
            }
        };
        let histogram = match stats.histogram {
            Some(Histogram::Numeric { counts, edges }) => {
                if int_counts {
                    BandHistogram::NumericInt(counts.iter().map(|&c| c as u64).collect(), edges)
                } else {
                    BandHistogram::NumericFloat(counts, edges)
                }
            }
            Some(Histogram::Categorical(pairs)) => BandHistogram::Categorical(serde_json::json!([
                pairs.iter().map(|&(_, c)| count(c)).collect::<Vec<_>>(),
                pairs.iter().map(|&(v, _)| label(v)).collect::<Vec<_>>(),
            ])),
            // `Histogram` is non-exhaustive; a missing histogram is an unrepresentable bin
            // request (or a reducer that does not build one).
            _ => match &opts.histogram {
                HistogramSpec::Categorical { .. } => {
                    BandHistogram::Categorical(serde_json::json!([[], []]))
                }
                HistogramSpec::Bins {
                    count: bins,
                    range,
                    dtype: spec_dtype,
                } => {
                    let min_max = stats
                        .min
                        .zip(stats.max)
                        .map(|(a, b)| (a.as_f64(), b.as_f64()));
                    let dt = spec_dtype.or(dtype).unwrap_or(HistDtype::Float64);
                    let msg = exactcover::histogram::bin_edges(
                        (*bins).clamp(1, 1000),
                        None,
                        *range,
                        min_max,
                        dt,
                    )
                    .err()
                    .map_or_else(
                        || "histogram bins cannot be represented".to_string(),
                        |e| e.to_string(),
                    );
                    BandHistogram::Error(msg)
                }
                _ => BandHistogram::Error("histogram bins cannot be represented".to_string()),
            },
        };
        let (categories, category_areas) = match (&stats.categories, flavor) {
            (_, StatsFlavor::WeightedStep { .. }) | (None, _) => (None, None),
            (Some(cats), StatsFlavor::Dense) => (
                Some(
                    cats.iter()
                        .map(|c| (format_category_key(c.value), count(c.count)))
                        .collect(),
                ),
                None,
            ),
            (Some(cats), StatsFlavor::Zonal) => {
                let counts = cats
                    .iter()
                    .map(|c| (format_category_key(c.value), serde_json::json!(c.count)))
                    .collect();
                let polygon = matches!(stats.measure, GeomMeasure::Polygon { .. });
                let areas = (!empty
                    && polygon
                    && (cats.is_empty() || cats.iter().any(|c| c.area_m2.is_some())))
                .then(|| {
                    cats.iter()
                        .map(|c| {
                            (
                                format_category_key(c.value),
                                serde_json::json!(c.area_m2.unwrap_or(0.0)),
                            )
                        })
                        .collect()
                });
                (Some(counts), areas)
            }
        };
        let (area, length) = match stats.measure {
            GeomMeasure::Polygon { area_m2 } => (Some(area_m2), None),
            GeomMeasure::Line { length_m } => (Some(None), Some(length_m)),
            GeomMeasure::Point => (Some(None), None),
            _ => (None, None),
        };
        let description = match flavor {
            StatsFlavor::Zonal if !empty => {
                (!description.is_empty()).then(|| description.to_string())
            }
            _ => Some(description.to_string()),
        };
        Self {
            min: stats.min,
            max: stats.max,
            mean: stats.mean,
            count: stats.count,
            sum: stats.sum,
            std: stats.std,
            median: stats.median,
            majority: stats.majority,
            minority: stats.minority,
            unique: stats.unique.unwrap_or(StatCount::Int(0)),
            valid_percent: valid_percent_half_even(
                stats.valid_percent,
                stats.valid_pixels,
                stats.masked_pixels,
            ),
            masked_pixels: stats.masked_pixels,
            valid_pixels: stats.valid_pixels,
            percentiles: stats.percentiles,
            histogram,
            categories,
            category_areas,
            area,
            length,
            description,
        }
    }

    /// Convert an engine [`exactcover::BandStats`] into TiTiler response shape without cloning
    /// the whole engine result.
    pub fn from_engine_ref(
        stats: &exactcover::BandStats,
        description: &str,
        flavor: StatsFlavor,
        opts: &exactcover::StatsOptions,
        dtype: Option<HistDtype>,
    ) -> Self {
        let empty = matches!(stats.count, StatCount::Int(0)) && stats.min.is_none();
        let int_counts = !matches!(flavor, StatsFlavor::Zonal);
        let label = |v: f64| -> serde_json::Value {
            let as_int = match flavor {
                StatsFlavor::Dense => {
                    v.fract() == 0.0 && v >= (i64::MIN as f64) && v <= (i64::MAX as f64)
                }
                StatsFlavor::WeightedStep { integral_values } => {
                    integral_values && v.fract() == 0.0 && v.abs() < 9.0e15
                }
                StatsFlavor::Zonal => false,
            };
            if as_int {
                serde_json::json!(v as i64)
            } else {
                serde_json::json!(v)
            }
        };
        let count = |c: f64| -> serde_json::Value {
            if int_counts {
                serde_json::json!(c as u64)
            } else {
                serde_json::json!(c)
            }
        };
        let histogram = match &stats.histogram {
            Some(Histogram::Numeric { counts, edges }) => {
                if int_counts {
                    BandHistogram::NumericInt(
                        counts.iter().map(|&c| c as u64).collect(),
                        edges.clone(),
                    )
                } else {
                    BandHistogram::NumericFloat(counts.clone(), edges.clone())
                }
            }
            Some(Histogram::Categorical(pairs)) => BandHistogram::Categorical(serde_json::json!([
                pairs.iter().map(|&(_, c)| count(c)).collect::<Vec<_>>(),
                pairs.iter().map(|&(v, _)| label(v)).collect::<Vec<_>>(),
            ])),
            // `Histogram` is non-exhaustive; a missing histogram is an unrepresentable bin
            // request (or a reducer that does not build one).
            _ => match &opts.histogram {
                HistogramSpec::Categorical { .. } => {
                    BandHistogram::Categorical(serde_json::json!([[], []]))
                }
                HistogramSpec::Bins {
                    count: bins,
                    range,
                    dtype: spec_dtype,
                } => {
                    let min_max = stats
                        .min
                        .zip(stats.max)
                        .map(|(a, b)| (a.as_f64(), b.as_f64()));
                    let dt = spec_dtype.or(dtype).unwrap_or(HistDtype::Float64);
                    let msg = exactcover::histogram::bin_edges(
                        (*bins).clamp(1, 1000),
                        None,
                        *range,
                        min_max,
                        dt,
                    )
                    .err()
                    .map_or_else(
                        || "histogram bins cannot be represented".to_string(),
                        |e| e.to_string(),
                    );
                    BandHistogram::Error(msg)
                }
                _ => BandHistogram::Error("histogram bins cannot be represented".to_string()),
            },
        };
        let (categories, category_areas) = match (&stats.categories, flavor) {
            (_, StatsFlavor::WeightedStep { .. }) | (None, _) => (None, None),
            (Some(cats), StatsFlavor::Dense) => (
                Some(
                    cats.iter()
                        .map(|c| (format_category_key(c.value), count(c.count)))
                        .collect(),
                ),
                None,
            ),
            (Some(cats), StatsFlavor::Zonal) => {
                let counts = cats
                    .iter()
                    .map(|c| (format_category_key(c.value), serde_json::json!(c.count)))
                    .collect();
                let polygon = matches!(stats.measure, GeomMeasure::Polygon { .. });
                let areas = (!empty
                    && polygon
                    && (cats.is_empty() || cats.iter().any(|c| c.area_m2.is_some())))
                .then(|| {
                    cats.iter()
                        .map(|c| {
                            (
                                format_category_key(c.value),
                                serde_json::json!(c.area_m2.unwrap_or(0.0)),
                            )
                        })
                        .collect()
                });
                (Some(counts), areas)
            }
        };
        let (area, length) = match stats.measure {
            GeomMeasure::Polygon { area_m2 } => (Some(area_m2), None),
            GeomMeasure::Line { length_m } => (Some(None), Some(length_m)),
            GeomMeasure::Point => (Some(None), None),
            _ => (None, None),
        };
        let description = match flavor {
            StatsFlavor::Zonal if !empty => {
                (!description.is_empty()).then(|| description.to_string())
            }
            _ => Some(description.to_string()),
        };
        Self {
            min: stats.min,
            max: stats.max,
            mean: stats.mean,
            count: stats.count,
            sum: stats.sum,
            std: stats.std,
            median: stats.median,
            majority: stats.majority,
            minority: stats.minority,
            unique: stats.unique.unwrap_or(StatCount::Int(0)),
            valid_percent: valid_percent_half_even(
                stats.valid_percent,
                stats.valid_pixels,
                stats.masked_pixels,
            ),
            masked_pixels: stats.masked_pixels,
            valid_pixels: stats.valid_pixels,
            percentiles: stats.percentiles.clone(),
            histogram,
            categories,
            category_areas,
            area,
            length,
            description,
        }
    }

    /// Serialise into the TiTiler-compatible JSON object.
    pub fn to_json(&self) -> serde_json::Value {
        let mut obj = serde_json::Map::new();
        obj.insert("min".into(), stat_scalar_json(self.min));
        obj.insert("max".into(), stat_scalar_json(self.max));
        obj.insert("mean".into(), serde_json::json!(self.mean));
        obj.insert("count".into(), stat_count_json(self.count));
        obj.insert("sum".into(), serde_json::json!(self.sum));
        obj.insert("std".into(), serde_json::json!(self.std));
        obj.insert("median".into(), stat_scalar_json(self.median));
        obj.insert("majority".into(), stat_scalar_json(self.majority));
        obj.insert("minority".into(), stat_scalar_json(self.minority));
        obj.insert("unique".into(), stat_count_json(self.unique));
        obj.insert(
            "valid_percent".into(),
            serde_json::json!(self.valid_percent),
        );
        obj.insert("masked_pixels".into(), stat_count_json(self.masked_pixels));
        obj.insert("valid_pixels".into(), stat_count_json(self.valid_pixels));
        for &(p, val) in &self.percentiles {
            obj.insert(percentile_key(p), stat_scalar_json(val));
        }
        obj.insert("histogram".into(), self.histogram.to_json());
        if let Some(ref cats) = self.categories {
            obj.insert("categories".into(), serde_json::Value::Object(cats.clone()));
        }
        if let Some(ref cat_areas) = self.category_areas {
            obj.insert(
                "category_areas".into(),
                serde_json::Value::Object(cat_areas.clone()),
            );
        }
        if let Some(area_opt) = self.area {
            obj.insert("area".into(), serde_json::json!(area_opt));
        }
        if let Some(len) = self.length {
            obj.insert("length".into(), serde_json::json!(len));
        }
        if let Some(ref desc) = self.description {
            obj.insert("description".into(), serde_json::json!(desc));
        }
        serde_json::Value::Object(obj)
    }
}

/// TiTiler-compatible JSON for an engine result, with the reducer inferred from the result
/// (see [`StatsFlavor::infer`]).
pub fn to_titiler_json(stats: &exactcover::BandStats, description: &str) -> serde_json::Value {
    let flavor = StatsFlavor::infer(stats);
    BandStats::from_engine_ref(
        stats,
        description,
        flavor,
        &exactcover::StatsOptions::new(),
        None,
    )
    .to_json()
}

/// The reduced JSON object of a [`exactcover::StreamingZonalAcc`] result (datacube time
/// series): `min`, `max`, `mean`, `count`, `sum`, `std`, validity, and the zone's measure.
pub fn streaming_stats_json(stats: &exactcover::BandStats, description: &str) -> serde_json::Value {
    let mut obj = serde_json::Map::new();
    let empty = stats.mean.is_none();
    if empty {
        obj.insert("min".into(), serde_json::Value::Null);
        obj.insert("max".into(), serde_json::Value::Null);
        obj.insert("mean".into(), serde_json::Value::Null);
        obj.insert("count".into(), serde_json::json!(0));
        obj.insert("sum".into(), serde_json::json!(0.0));
        obj.insert("std".into(), serde_json::Value::Null);
        obj.insert("valid_percent".into(), serde_json::json!(0.0));
        obj.insert(
            "masked_pixels".into(),
            serde_json::json!(stats.masked_pixels.as_f64()),
        );
        obj.insert("valid_pixels".into(), serde_json::json!(0));
    } else {
        let scalar = |v: Option<StatScalar>| serde_json::json!(v.map(StatScalar::as_f64));
        obj.insert("min".into(), scalar(stats.min));
        obj.insert("max".into(), scalar(stats.max));
        obj.insert("mean".into(), serde_json::json!(stats.mean));
        obj.insert("count".into(), serde_json::json!(stats.count.as_f64()));
        obj.insert("sum".into(), serde_json::json!(stats.sum));
        obj.insert("std".into(), serde_json::json!(stats.std));
        obj.insert(
            "valid_percent".into(),
            serde_json::json!(stats.valid_percent),
        );
        obj.insert(
            "masked_pixels".into(),
            serde_json::json!(stats.masked_pixels.as_f64()),
        );
        obj.insert(
            "valid_pixels".into(),
            serde_json::json!(stats.valid_pixels.as_f64()),
        );
    }
    match stats.measure {
        GeomMeasure::Polygon { area_m2 } => {
            obj.insert("area".into(), serde_json::json!(area_m2.unwrap_or(0.0)));
        }
        GeomMeasure::Line { length_m } => {
            obj.insert("area".into(), serde_json::Value::Null);
            obj.insert("length".into(), serde_json::json!(length_m));
        }
        GeomMeasure::Point => {
            obj.insert("area".into(), serde_json::Value::Null);
        }
        _ => {}
    }
    if !description.is_empty() {
        obj.insert("description".into(), serde_json::json!(description));
    }
    serde_json::Value::Object(obj)
}

/// Format a requested percentile as a statistics object key.
pub fn percentile_key(p: f64) -> String {
    if p.fract() == 0.0 {
        format!("percentile_{}", p as i64)
    } else {
        format!("percentile_{p}")
    }
}

/// Format a numeric category as a statistics object key.
pub fn format_category_key(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

/// Serialize an empty band with the requested percentile and histogram layout.
pub fn empty_band_stats_json(
    masked_px: usize,
    description: &str,
    opts: &StatsOptions,
    dtype: HistDtype,
) -> serde_json::Value {
    BandStats::empty(
        StatCount::Int(masked_px),
        Some(description.to_string()),
        opts,
        dtype,
    )
    .to_json()
}

// ---------------------------------------------------------------------------------------------
// Quantile helpers (re-exported from `exactcover::support`)
// ---------------------------------------------------------------------------------------------

pub use exactcover::support::{quantile_linear_type7, quantile_linear_type7_f32, quantile_rank};

/// `valid_percent` rounded half to even at two decimals, as Python's `round(x, 2)` (TiTiler).
///
/// `exactcover` rounds half away from zero (`78.125 -> 78.13`). Where whole pixel counts
/// reproduce its figure, the percentage is rounded again from them; a coverage-weighted
/// figure, which the counts do not reproduce, is kept as it is.
fn valid_percent_half_even(reported: f64, valid: StatCount, masked: StatCount) -> f64 {
    if let (StatCount::Int(valid), StatCount::Int(masked)) = (valid, masked)
        && valid + masked > 0
    {
        let hundredths = (valid as f64 / (valid + masked) as f64) * 100.0 * 100.0;
        if hundredths.round() / 100.0 == reported {
            return hundredths.round_ties_even() / 100.0;
        }
    }
    reported
}

// ---------------------------------------------------------------------------------------------
// Dense / weighted-step entry points
// ---------------------------------------------------------------------------------------------

fn dense_typed<T: exactcover::Sample>(
    pixels: &[T],
    description: &str,
    opts: &StatsOptions,
) -> BandStats {
    let core = opts.core();
    match exactcover::dense_stats(pixels, &core) {
        Ok(stats) => BandStats::from_engine(
            stats,
            description,
            StatsFlavor::Dense,
            &core,
            opts.hist_dtype,
        ),
        Err(err) => invalid_request_stats(pixels.len(), description, opts, &err),
    }
}

/// Statistics of a request the engine rejected up front (an invalid histogram request): an empty
/// band whose histogram carries the error.
fn invalid_request_stats(
    masked: usize,
    description: &str,
    opts: &StatsOptions,
    err: &ZonalError,
) -> BandStats {
    let mut stats = BandStats::empty(
        StatCount::Int(masked),
        Some(description.to_string()),
        opts,
        HistDtype::Float64,
    );
    stats.histogram = BandHistogram::Error(err.to_string());
    stats
}

/// Unweighted statistics of an `f32` band (non-finite samples are masked) as TiTiler JSON.
pub fn compute_f32_band_stats(
    pixels: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    dense_typed(pixels, description, opts).to_json()
}

/// Typed [`compute_f32_band_stats`].
pub fn compute_f32_band_stats_typed(
    pixels: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> BandStats {
    dense_typed(pixels, description, opts)
}

/// Unweighted statistics of an `f64` band (non-finite samples are masked) as TiTiler JSON.
pub fn compute_f64_band_stats(
    pixels: &[f64],
    description: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    dense_typed(pixels, description, opts).to_json()
}

/// Coverage-weighted band statistics using rio-tiler's weighted-step quantile rule
/// (`numpy.searchsorted(cumsum(weights), q * total)`); see [`exactcover::weighted_step_stats`].
pub fn compute_weighted_step_band_stats(
    values: &[f64],
    coverage: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> BandStats {
    // rio-tiler builds weighted-step bin edges in float64.
    let core = opts.core_with_dtype(None);
    let integral_values = values
        .iter()
        .filter(|v| v.is_finite())
        .all(|v| v.fract() == 0.0);
    match exactcover::weighted_step_stats(values, coverage, &core) {
        Ok(stats) => BandStats::from_engine(
            stats,
            description,
            StatsFlavor::WeightedStep { integral_values },
            &core,
            Some(HistDtype::Float64),
        ),
        Err(err) => invalid_request_stats(values.len(), description, opts, &err),
    }
}

// ---------------------------------------------------------------------------------------------
// Tile accumulator
// ---------------------------------------------------------------------------------------------

/// Stored-value transform applied while accumulating tiles.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TileTransformParams {
    /// Apply scale and offset to stored sample values.
    pub unscale: bool,
    /// Multiplicative scale factor.
    pub scale: f64,
    /// Additive offset after scaling.
    pub offset: f64,
    /// Stored sample value to exclude.
    pub nodata_override: Option<f64>,
}

impl TileTransformParams {
    /// The engine's [`ValueTransform`] for these parameters (identity scale when the scale or
    /// offset is not finite).
    pub fn value_transform(&self) -> ValueTransform {
        let mut t = ValueTransform::IDENTITY;
        if self.unscale
            && let Ok(scaled) = t.with_scale_offset(self.scale, self.offset)
        {
            t = scaled;
        }
        if let Some(nd) = self.nodata_override {
            t = t.with_nodata(nd);
        }
        t
    }
}

/// A strided sampling window over a decoded tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileStrideWindow {
    /// Number of samples per row in the decoded tile.
    pub tile_width: usize,
    /// Exclusive local column bound.
    pub x_max: usize,
    /// Exclusive local row bound.
    pub y_max: usize,
    /// First sampled column within the tile.
    pub lx0: usize,
    /// First sampled row within the tile.
    pub ly0: usize,
    /// Spacing between successive samples along each axis.
    pub step: usize,
}

/// Parameters for [`BandStatsAcc::finalize`].
#[derive(Debug)]
pub struct BandStatsFinalize<'a> {
    /// Total sampled pixels, including masked pixels, for the validity percentage.
    pub denom_pixels: usize,
    /// Apply scale and offset to stored values.
    pub unscale: bool,
    /// Multiplicative scale factor for stored values.
    pub scale: f64,
    /// Additive offset after scaling.
    pub offset: f64,
    /// Stored value to exclude.
    pub nodata_override: Option<f64>,
    /// Description included with the band results.
    pub description: &'a str,
    /// Percentile, histogram and category options.
    pub opts: &'a StatsOptions,
    /// Precision used to compute numeric bin edges (`None`: from the sample type, or inferred
    /// from collected `f32` values).
    pub dtype: Option<HistDtype>,
}

impl BandStatsFinalize<'_> {
    fn transform(&self) -> TileTransformParams {
        TileTransformParams {
            unscale: self.unscale,
            scale: self.scale,
            offset: self.offset,
            nodata_override: self.nodata_override,
        }
    }
}

#[derive(Debug)]
enum AccState {
    /// No tile pushed yet: the engine accumulator binds its transform on the first push.
    Pending {
        sample: exactcover::SampleType,
        capacity: usize,
    },
    /// Tile accumulator whose transform was bound when the first tile was pushed.
    Engine(exactcover::BandStatsAcc),
    /// Raw 8- or 16-bit integer histogram accumulated with [`ValueTransform::IDENTITY`];
    /// the finalization transform is bound once in [`BandStatsAcc::finalize_typed`].
    RawHistogram(exactcover::BandStatsAcc),
    /// Already-transformed `f32` values.
    Floats(Vec<f32>),
    /// Already-transformed `f64` values.
    Floats64(Vec<f64>),
}

/// Per-band statistics accumulator over decoded tiles, finished into TiTiler [`BandStats`].
///
/// Wraps [`exactcover::BandStatsAcc`], binding the tile transform on the first push, or holds
/// already-transformed values ([`Self::from_f32_values`] / [`Self::from_f64_values`]).
#[derive(Debug)]
pub struct BandStatsAcc {
    state: AccState,
}

impl BandStatsAcc {
    /// Accumulator for samples of the engine type `st`.
    pub fn for_sample_type(st: exactcover::SampleType, capacity_hint: usize) -> Self {
        Self {
            state: AccState::Pending {
                sample: st,
                capacity: capacity_hint,
            },
        }
    }

    /// Accumulator collecting samples in `f64` (wide integers, `float64`, or an `f64` unscale).
    pub fn f64_with_capacity(capacity_hint: usize) -> Self {
        Self::for_sample_type(exactcover::SampleType::Float64, capacity_hint)
    }

    /// Accumulator over already-transformed finite `f32` values.
    pub fn from_f32_values(values: Vec<f32>) -> Self {
        Self {
            state: AccState::Floats(values),
        }
    }

    /// Accumulator over already-transformed finite `f64` values.
    pub fn from_f64_values(values: Vec<f64>) -> Self {
        Self {
            state: AccState::Floats64(values),
        }
    }

    /// Stream a `u8` slice (with optional alpha mask) directly into a 256-bin histogram accumulator.
    pub fn from_u8_slice(slice: &[u8], alpha: Option<&[u8]>) -> Self {
        let mut acc = exactcover::BandStatsAcc::new(
            exactcover::SampleType::Uint8,
            ValueTransform::IDENTITY,
            slice.len(),
        );
        let n = alpha.map_or(slice.len(), |a| slice.len().min(a.len()));
        if n > 0 {
            let data = exactcover::BandData::U8 {
                data: std::borrow::Cow::Borrowed(&slice[..n]),
                nodata: None,
            };
            let region = TileRegion::new(n, n, 1);
            let _ = match alpha {
                None => acc.push_tile(&data, region),
                Some(a) => acc.push_tile_masked(&data, region, &a[..n]),
            };
        }
        Self {
            state: AccState::RawHistogram(acc),
        }
    }

    /// Stream a boolean byte slice (`0` -> `0`, non-zero -> `1`, with optional alpha mask)
    /// directly into a 256-bin histogram accumulator without heap allocation.
    pub fn from_bool_slice(slice: &[u8], alpha: Option<&[u8]>) -> Self {
        let mut acc = exactcover::BandStatsAcc::new(
            exactcover::SampleType::Uint8,
            ValueTransform::IDENTITY,
            slice.len(),
        );
        let n = alpha.map_or(slice.len(), |a| slice.len().min(a.len()));
        if n > 0 {
            let mut buf = [0u8; 4096];
            let mut offset = 0;
            while offset < n {
                let len = (n - offset).min(buf.len());
                for (dst, &src) in buf[..len].iter_mut().zip(&slice[offset..offset + len]) {
                    *dst = u8::from(src != 0);
                }
                let data = exactcover::BandData::U8 {
                    data: std::borrow::Cow::Borrowed(&buf[..len]),
                    nodata: None,
                };
                let region = TileRegion::new(len, len, 1);
                let _ = match alpha {
                    None => acc.push_tile(&data, region),
                    Some(a) => acc.push_tile_masked(&data, region, &a[offset..offset + len]),
                };
                offset += len;
            }
        }
        Self {
            state: AccState::RawHistogram(acc),
        }
    }

    /// Stream a `u16` slice (with optional alpha mask) directly into a 65,536-bin histogram
    /// accumulator.
    pub fn from_u16_slice(slice: &[u16], alpha: Option<&[u8]>) -> Self {
        let mut acc = exactcover::BandStatsAcc::new(
            exactcover::SampleType::Uint16,
            ValueTransform::IDENTITY,
            slice.len(),
        );
        let n = alpha.map_or(slice.len(), |a| slice.len().min(a.len()));
        if n > 0 {
            let data = exactcover::BandData::U16 {
                data: std::borrow::Cow::Borrowed(&slice[..n]),
                nodata: None,
            };
            let region = TileRegion::new(n, n, 1);
            let _ = match alpha {
                None => acc.push_tile(&data, region),
                Some(a) => acc.push_tile_masked(&data, region, &a[..n]),
            };
        }
        Self {
            state: AccState::RawHistogram(acc),
        }
    }

    /// The collected `f32` values, when this accumulator holds them directly.
    pub fn f32_values(&self) -> Option<&[f32]> {
        match &self.state {
            AccState::Floats(v) => Some(v),
            _ => None,
        }
    }

    fn engine(
        &mut self,
        transform: TileTransformParams,
    ) -> Result<&mut exactcover::BandStatsAcc, ZonalError> {
        if let AccState::Pending { sample, capacity } = self.state {
            self.state = AccState::Engine(exactcover::BandStatsAcc::new(
                sample,
                transform.value_transform(),
                capacity,
            ));
        }
        match &mut self.state {
            AccState::Engine(acc) => Ok(acc),
            _ => Err(ZonalError::InvalidInput(
                "tiles cannot be pushed into a value accumulator".into(),
            )),
        }
    }

    /// Accumulate the `x_max × y_max` top-left block of a tile `tw` samples wide.
    pub fn push_tile_unmasked(
        &mut self,
        data: &exactcover::BandData<'_>,
        tw: usize,
        x_max: usize,
        y_max: usize,
        transform: TileTransformParams,
    ) -> Result<(), ZonalError> {
        if x_max == 0 || y_max == 0 {
            return Ok(());
        }
        self.engine(transform)?
            .push_tile(data, TileRegion::new(tw, x_max, y_max))
    }

    /// [`Self::push_tile_unmasked`] keeping only pixels whose mask byte (`x_max` per row) is
    /// non-zero.
    pub fn push_tile_masked(
        &mut self,
        data: &exactcover::BandData<'_>,
        tw: usize,
        x_max: usize,
        y_max: usize,
        mask_bits: &[u8],
        transform: TileTransformParams,
    ) -> Result<(), ZonalError> {
        if x_max == 0 || y_max == 0 {
            return Ok(());
        }
        self.engine(transform)?
            .push_tile_masked(data, TileRegion::new(tw, x_max, y_max), mask_bits)
    }

    /// Accumulate every `step`-th pixel of a tile window, optionally masked by one byte per
    /// sampled pixel (missing mask bytes count as masked).
    pub fn push_tile_strided_with(
        &mut self,
        data: &exactcover::BandData<'_>,
        window: TileStrideWindow,
        mask_bits: Option<&[u8]>,
        transform: TileTransformParams,
    ) -> Result<(), ZonalError> {
        let step = NonZeroUsize::new(window.step).ok_or_else(|| {
            ZonalError::InvalidInput("push_tile_strided requires step >= 1".to_string())
        })?;
        if window.lx0 >= window.x_max || window.ly0 >= window.y_max {
            return Ok(());
        }
        let region = TileRegion::new(window.tile_width, window.x_max, window.y_max)
            .strided(window.lx0, window.ly0, step);
        let acc = self.engine(transform)?;
        match mask_bits {
            None => acc.push_tile(data, region),
            Some(bits) => {
                let n = |lo: usize, hi: usize| hi.saturating_sub(lo).div_ceil(window.step);
                let needed = n(window.lx0, window.x_max) * n(window.ly0, window.y_max);
                if bits.len() >= needed {
                    acc.push_tile_masked(data, region, bits)
                } else {
                    let mut padded = bits.to_vec();
                    padded.resize(needed, 0);
                    acc.push_tile_masked(data, region, &padded)
                }
            }
        }
    }

    /// Accumulate the Cartesian product of local columns `xs` and rows `ys` of a tile `tw`
    /// samples wide.
    pub fn push_tile_coords(
        &mut self,
        data: &exactcover::BandData<'_>,
        tw: usize,
        xs: &[usize],
        ys: &[usize],
        transform: TileTransformParams,
    ) -> Result<(), ZonalError> {
        if xs.is_empty() || ys.is_empty() {
            return Ok(());
        }
        self.engine(transform)?.push_tile_coords(data, tw, xs, ys)
    }

    /// Finish accumulation as TiTiler JSON.
    #[inline(never)]
    pub fn finalize(self, params: &BandStatsFinalize<'_>) -> serde_json::Value {
        self.finalize_typed(params).to_json()
    }

    /// Finish accumulation and return the statistics for this band.
    pub fn finalize_typed(self, params: &BandStatsFinalize<'_>) -> BandStats {
        let opts = params.opts;
        let (result, core, dtype) = match self.state {
            AccState::RawHistogram(acc) => {
                let dtype = params.dtype;
                let core = opts.core_with_dtype(dtype);
                let result = acc.finish_raw_histogram(
                    params.transform().value_transform(),
                    params.denom_pixels,
                    &core,
                );
                (result, core, dtype)
            }
            state => {
                let (acc, dtype) = match state {
                    AccState::Pending { sample, capacity } => (
                        exactcover::BandStatsAcc::new(
                            sample,
                            params.transform().value_transform(),
                            capacity,
                        ),
                        params.dtype,
                    ),
                    AccState::Engine(acc) => (acc, params.dtype),
                    AccState::Floats(vals) => {
                        let dtype = params.dtype.unwrap_or_else(|| {
                            if vals.is_empty() {
                                HistDtype::Float64
                            } else {
                                HistDtype::infer(vals.iter().copied())
                            }
                        });
                        (
                            exactcover::BandStatsAcc::from_f32_vec(vals, ValueTransform::IDENTITY),
                            Some(dtype),
                        )
                    }
                    AccState::Floats64(vals) => (
                        exactcover::BandStatsAcc::from_f64_vec(vals, ValueTransform::IDENTITY),
                        Some(params.dtype.unwrap_or(HistDtype::Float64)),
                    ),
                    AccState::RawHistogram(_) => unreachable!(),
                };
                let core = opts.core_with_dtype(dtype);
                let result = acc.finish(params.denom_pixels, &core);
                (result, core, dtype)
            }
        };
        match result {
            Ok(stats) => {
                BandStats::from_engine(stats, params.description, StatsFlavor::Dense, &core, dtype)
            }
            Err(err) => invalid_request_stats(params.denom_pixels, params.description, opts, &err),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Codec bridges
// ---------------------------------------------------------------------------------------------

/// Map a Cogzilla [`SampleType`] onto the engine's descriptor. Complex samples are summarised by
/// magnitude in `f32` / `f64`, matching [`band_data`].
pub fn sample_type(st: SampleType) -> exactcover::SampleType {
    use exactcover::SampleType as E;
    match st {
        SampleType::Bool => E::Bool,
        SampleType::Uint1 => E::Uint1,
        SampleType::Uint4 => E::Uint4,
        SampleType::Uint8 => E::Uint8,
        SampleType::Int8 => E::Int8,
        SampleType::Uint12 => E::Uint12,
        SampleType::Uint16 => E::Uint16,
        SampleType::Int16 => E::Int16,
        SampleType::Uint32 => E::Uint32,
        SampleType::Int32 => E::Int32,
        SampleType::Uint64 => E::Uint64,
        SampleType::Int64 => E::Int64,
        SampleType::Float16 => E::Float16,
        SampleType::Float32 | SampleType::CInt16 | SampleType::CFloat32 => E::Float32,
        SampleType::Float64 | SampleType::CInt32 | SampleType::CFloat64 => E::Float64,
    }
}

/// A fresh [`BandStatsAcc`] sized for samples of type `st`.
pub fn band_stats_acc_for(st: SampleType, capacity_hint: usize) -> BandStatsAcc {
    BandStatsAcc::for_sample_type(sample_type(st), capacity_hint)
}

/// The [`HistDtype`] numpy would build bin edges in for samples of type `st`.
pub fn hist_dtype_for(st: SampleType, unscale: bool) -> HistDtype {
    HistDtype::for_sample_type(sample_type(st), unscale)
}

/// Borrow a decoded Cogzilla [`BandData`] as the engine's [`exactcover::BandData`] (zero-copy,
/// except complex bands, which are reduced to their magnitude).
pub fn band_data(data: &BandData) -> exactcover::BandData<'_> {
    use exactcover::BandData as E;
    match data {
        BandData::F32(slab) => E::F32(Cow::Borrowed(slab.as_slice())),
        BandData::F64(s) => E::F64(Cow::Borrowed(s)),
        BandData::U16 { data, nodata } => E::U16 {
            data: Cow::Borrowed(data),
            nodata: *nodata,
        },
        BandData::U8 { data, nodata } => E::U8 {
            data: Cow::Borrowed(data),
            nodata: *nodata,
        },
        BandData::I64 {
            data,
            nodata,
            valid,
        } => E::I64 {
            data: Cow::Borrowed(data),
            nodata: *nodata,
            valid: valid.as_deref().map(Cow::Borrowed),
        },
        BandData::U64 {
            data,
            nodata,
            valid,
        } => E::U64 {
            data: Cow::Borrowed(data),
            nodata: *nodata,
            valid: valid.as_deref().map(Cow::Borrowed),
        },
        BandData::RgbU8Channel {
            rgb,
            channel,
            nodata,
        } => E::RgbU8Channel {
            rgb: Cow::Borrowed(rgb),
            channel: *channel,
            nodata: *nodata,
        },
        BandData::ComplexF32 { re, im } => E::F32(Cow::Owned(
            re.as_slice()
                .iter()
                .zip(im.as_slice())
                .map(|(&r, &i)| {
                    if r.is_finite() && i.is_finite() {
                        r.hypot(i)
                    } else {
                        f32::NAN
                    }
                })
                .collect(),
        )),
        BandData::ComplexF64 { re, im } => E::F64(Cow::Owned(
            re.iter()
                .zip(im.iter())
                .map(|(&r, &i)| {
                    if r.is_finite() && i.is_finite() {
                        r.hypot(i)
                    } else {
                        f64::NAN
                    }
                })
                .collect(),
        )),
    }
}

#[cfg(test)]
mod tests;
