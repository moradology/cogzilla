//! Cogzilla's statistics options and `BandData` / `SampleType` bridges over the `exactcover`
//! band-statistics engine.
//!
//! [`StatsOptions`] here is a superset of [`exactcover::StatsOptions`]: it also carries the
//! dataset-read parameters (band selection, band-math expressions, preview size, resampling) that
//! the tiler needs. [`StatsOptions::core`] projects it onto the engine's options.

use std::borrow::Cow;

use cogzilla_kernel::ResampleMode;
use cogzilla_raster::{BandData, SampleType};
use exactcover::HistDtype;

use crate::error::ZonalError;

pub use exactcover::band_stats::{
    BandHistogram, BandStatsFinalize, StatCount, StatScalar, TileStrideWindow, TileTransformParams,
    empty_band_stats_json, format_category_key, percentile_key, quantile_linear_type7,
    quantile_linear_type7_f32, quantile_rank, sort_f32_radix, sort_f64_radix,
};
pub use exactcover::StatsOptions as CoreStatsOptions;
pub use exactcover::{BandStats, BandStatsAcc};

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
    pub expressions: Option<Vec<(String, cogzilla_kernel::ExprProgram)>>,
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
        let core = exactcover::StatsOptions::default();
        Self {
            percentiles: core.percentiles,
            histogram_bins: core.histogram_bins,
            histogram_edges: core.histogram_edges,
            histogram_range: core.histogram_range,
            categorical: core.categorical,
            categories: core.categories,
            bidx: None,
            expressions: None,
            width: None,
            height: None,
            max_size_explicit: false,
            area_weighted: core.area_weighted,
            hist_dtype: core.hist_dtype,
            resample: ResampleMode::Nearest,
        }
    }
}

impl StatsOptions {
    /// The engine-level options (percentiles, histogram, categories, weighting) of this request.
    pub fn core(&self) -> exactcover::StatsOptions {
        exactcover::StatsOptions {
            percentiles: self.percentiles.clone(),
            histogram_bins: self.histogram_bins,
            histogram_edges: self.histogram_edges.clone(),
            histogram_range: self.histogram_range,
            categorical: self.categorical,
            categories: self.categories.clone(),
            area_weighted: self.area_weighted,
            hist_dtype: self.hist_dtype,
        }
    }

    /// numpy's histogram bin edges for this request over data spanning `min_max`.
    pub fn histogram_bin_edges(
        &self,
        min_max: Option<(f64, f64)>,
        dtype: HistDtype,
    ) -> Result<Vec<f64>, ZonalError> {
        self.core().histogram_bin_edges(min_max, dtype)
    }
}

impl From<&StatsOptions> for exactcover::StatsOptions {
    fn from(opts: &StatsOptions) -> Self {
        opts.core()
    }
}

/// [`exactcover::compute_f32_band_stats`] taking Cogzilla [`StatsOptions`].
pub fn compute_f32_band_stats(
    pixels: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    exactcover::compute_f32_band_stats(pixels, description, &opts.core())
}

/// [`exactcover::compute_f32_band_stats_typed`] taking Cogzilla [`StatsOptions`].
pub fn compute_f32_band_stats_typed(
    pixels: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> BandStats {
    exactcover::compute_f32_band_stats_typed(pixels, description, &opts.core())
}

/// [`exactcover::compute_f64_band_stats`] taking Cogzilla [`StatsOptions`].
pub fn compute_f64_band_stats(
    pixels: &[f64],
    description: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    exactcover::compute_f64_band_stats(pixels, description, &opts.core())
}

/// [`exactcover::compute_weighted_step_band_stats`] taking Cogzilla [`StatsOptions`].
pub fn compute_weighted_step_band_stats(
    values: &[f64],
    coverage: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> BandStats {
    exactcover::compute_weighted_step_band_stats(values, coverage, description, &opts.core())
}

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
        BandData::U16 { data, nodata } => E::U16 { data: Cow::Borrowed(data), nodata: *nodata },
        BandData::U8 { data, nodata } => E::U8 { data: Cow::Borrowed(data), nodata: *nodata },
        BandData::I64 { data, nodata, valid } => E::I64 {
            data: Cow::Borrowed(data),
            nodata: *nodata,
            valid: valid.as_deref().map(Cow::Borrowed),
        },
        BandData::U64 { data, nodata, valid } => E::U64 {
            data: Cow::Borrowed(data),
            nodata: *nodata,
            valid: valid.as_deref().map(Cow::Borrowed),
        },
        BandData::RgbU8Channel { rgb, channel, nodata } => E::RgbU8Channel {
            rgb: Cow::Borrowed(rgb),
            channel: *channel,
            nodata: *nodata,
        },
        BandData::ComplexF32 { re, im } => E::F32(Cow::Owned(
            re.as_slice()
                .iter()
                .zip(im.as_slice())
                .map(|(&r, &i)| if r.is_finite() && i.is_finite() { r.hypot(i) } else { f32::NAN })
                .collect(),
        )),
        BandData::ComplexF64 { re, im } => E::F64(Cow::Owned(
            re.iter()
                .zip(im.iter())
                .map(|(&r, &i)| if r.is_finite() && i.is_finite() { r.hypot(i) } else { f64::NAN })
                .collect(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::*;
    use crate::error::{ErrorKind, ZonalError, ZonalErrorExt};

    #[test]
    fn band_data_borrows_real_bands_and_reduces_complex_to_magnitude() {
        let real = BandData::U8 { data: vec![1, 2, 3].into_boxed_slice(), nodata: Some(2) };
        match band_data(&real) {
            exactcover::BandData::U8 { data, nodata } => {
                assert!(matches!(data, Cow::Borrowed(_)));
                assert_eq!((&*data, nodata), (&[1u8, 2, 3][..], Some(2)));
            }
            other => panic!("unexpected {other:?}"),
        }
        let cplx = BandData::ComplexF64 {
            re: vec![3.0, f64::NAN].into_boxed_slice(),
            im: vec![4.0, 1.0].into_boxed_slice(),
        };
        match band_data(&cplx) {
            exactcover::BandData::F64(m) => {
                assert_eq!(m[0], 5.0);
                assert!(m[1].is_nan(), "non-finite component is nodata");
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn stats_options_core_carries_engine_fields() {
        let opts = StatsOptions {
            percentiles: vec![10.0, 90.0],
            histogram_bins: 7,
            categorical: true,
            ..Default::default()
        };
        let core = opts.core();
        assert_eq!(core.percentiles, vec![10.0, 90.0]);
        assert_eq!(core.histogram_bins, 7);
        assert!(core.categorical);
        assert_eq!(exactcover::StatsOptions::from(&opts).histogram_bins, 7);
        let stats = compute_f32_band_stats(&[1.0, 2.0, 3.0], "b1", &opts);
        assert_eq!(stats["count"], 3.0);
    }

    #[test]
    fn sample_type_helpers_dispatch_to_engine() {
        assert_eq!(hist_dtype_for(SampleType::Float64, false), HistDtype::Float64);
        assert!(matches!(
            band_stats_acc_for(SampleType::Float32, 4),
            BandStatsAcc::Floats(_)
        ));
    }

    #[test]
    fn zonal_error_ext_maps_kinds() {
        assert_eq!(ZonalError::BadRequest("x".into()).error_kind(), ErrorKind::InvalidInput);
        assert_eq!(
            ZonalError::AllocationLimitExceeded { requested_bytes: 2, max_bytes: 1 }.error_kind(),
            ErrorKind::LimitExceeded
        );
    }
}
