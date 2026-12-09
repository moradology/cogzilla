#![warn(missing_docs)]

//! Per-band statistics accumulators, histogram builders, and TiTiler `BandStats` serialization.

use cogzilla_kernel::ResampleMode;

use crate::error::ZonalError;
use crate::histogram::{AscendingBins, HistDtype, bin_of, sorted_bin_ranges};

/// Value scaling and nodata-override parameters for accumulating tile pixels into [`BandStatsAcc`].
#[derive(Debug, Clone, Copy)]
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

impl Default for TileTransformParams {
    fn default() -> Self {
        Self {
            unscale: false,
            scale: 1.0,
            offset: 0.0,
            nodata_override: None,
        }
    }
}

/// Strided sub-window of a decoded tile for [`BandStatsAcc::push_tile_strided_with`].
#[derive(Debug, Clone, Copy)]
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

trait PixelIndices {
    fn for_each_idx(self, f: impl FnMut(usize));
}

struct UnmaskedRect {
    tw: usize,
    x_max: usize,
    y_max: usize,
}

impl PixelIndices for UnmaskedRect {
    #[inline(always)]
    fn for_each_idx(self, mut f: impl FnMut(usize)) {
        for ly in 0..self.y_max {
            let base = ly * self.tw;
            for lx in 0..self.x_max {
                f(base + lx);
            }
        }
    }
}

struct MaskedRect<'a> {
    tw: usize,
    x_max: usize,
    y_max: usize,
    mask_bits: &'a [u8],
}

impl PixelIndices for MaskedRect<'_> {
    #[inline(always)]
    fn for_each_idx(self, mut f: impl FnMut(usize)) {
        for ly in 0..self.y_max {
            let mrow = &self.mask_bits[ly * self.x_max..(ly + 1) * self.x_max];
            let base = ly * self.tw;
            for lx in 0..self.x_max {
                if mrow[lx] != 0 {
                    f(base + lx);
                }
            }
        }
    }
}

struct StridedGrid<'a> {
    win: TileStrideWindow,
    mask_bits: Option<&'a [u8]>,
}

impl PixelIndices for StridedGrid<'_> {
    #[inline(always)]
    fn for_each_idx(self, mut f: impl FnMut(usize)) {
        let mut mi = 0usize;
        let mut ly = self.win.ly0;
        while ly < self.win.y_max {
            let base = ly * self.win.tile_width;
            let mut lx = self.win.lx0;
            while lx < self.win.x_max {
                let keep = match self.mask_bits {
                    Some(bits) => {
                        let k = bits.get(mi).copied().unwrap_or(0) != 0;
                        mi += 1;
                        k
                    }
                    None => true,
                };
                if keep {
                    f(base + lx);
                }
                lx += self.win.step;
            }
            ly += self.win.step;
        }
    }
}

struct CoordGrid<'a> {
    tw: usize,
    xs: &'a [usize],
    ys: &'a [usize],
}

impl PixelIndices for CoordGrid<'_> {
    #[inline(always)]
    fn for_each_idx(self, mut f: impl FnMut(usize)) {
        for &ly in self.ys {
            let base = ly * self.tw;
            for &lx in self.xs {
                f(base + lx);
            }
        }
    }
}

#[inline(always)]
fn push_hist_unmasked_slice<T: Copy + PartialEq + Into<usize>>(
    hist: &mut [u64],
    slice: &[T],
    nodata: Option<T>,
    tw: usize,
    x_max: usize,
    y_max: usize,
) {
    if let Some(nd) = nodata {
        for ly in 0..y_max {
            for &v in &slice[ly * tw..ly * tw + x_max] {
                if v != nd {
                    hist[v.into()] += 1;
                }
            }
        }
    } else {
        for ly in 0..y_max {
            for &v in &slice[ly * tw..ly * tw + x_max] {
                hist[v.into()] += 1;
            }
        }
    }
}

#[inline(always)]
fn push_hist_masked_slice<T: Copy + PartialEq + Into<usize>>(
    hist: &mut [u64],
    slice: &[T],
    nodata: Option<T>,
    tw: usize,
    x_max: usize,
    y_max: usize,
    mask_bits: &[u8],
) {
    for ly in 0..y_max {
        let mrow = &mask_bits[ly * x_max..(ly + 1) * x_max];
        let row = &slice[ly * tw..ly * tw + x_max];
        for lx in 0..x_max {
            if mrow[lx] != 0 {
                let v = row[lx];
                if nodata != Some(v) {
                    hist[v.into()] += 1;
                }
            }
        }
    }
}

#[inline(always)]
fn push_hist_f32<const CHECK_ND_OV: bool>(
    hist: &mut [u64],
    max_val: f32,
    v: f32,
    nd_ov: Option<f64>,
) {
    if v.is_finite() && (!CHECK_ND_OV || nd_ov != Some(f64::from(v))) {
        hist[v.clamp(0.0, max_val) as usize] += 1;
    }
}

/// Validate once up front that `data` has at least `required` readable pixels (and valid RGB channel).
fn validate_band_len(data: &cogzilla_raster::BandData, required: usize) -> Result<(), ZonalError> {
    use cogzilla_raster::BandData;
    if required == 0 {
        return Ok(());
    }
    let ok = match data {
        BandData::F32(slab) => required <= slab.len(),
        BandData::F64(slice) => required <= slice.len(),
        BandData::I64 { data: slice, valid, .. } => {
            required <= valid.as_ref().map_or(slice.len(), |v| slice.len().min(v.len()))
        }
        BandData::U64 { data: slice, valid, .. } => {
            required <= valid.as_ref().map_or(slice.len(), |v| slice.len().min(v.len()))
        }
        BandData::U16 { data: slice, .. } => required <= slice.len(),
        BandData::U8 { data: slice, .. } => required <= slice.len(),
        BandData::RgbU8Channel { rgb, channel, .. } => {
            (*channel as usize) < 3 && required.checked_mul(3).is_some_and(|n| n <= rgb.len())
        }
        BandData::ComplexF32 { re, im } => required <= re.len().min(im.len()),
        BandData::ComplexF64 { re, im } => required <= re.len().min(im.len()),
    };
    if ok {
        Ok(())
    } else {
        Err(ZonalError::BadRequest(format!(
            "tile band buffer too short for required {required} pixels (len={})",
            data.len()
        )))
    }
}

/// Validate once up front that the rectangle `[0..x_max) x [0..y_max)` with row stride `tw`
/// fits within `data` without overflow.
fn validate_tile_rect(
    data: &cogzilla_raster::BandData,
    tw: usize,
    x_max: usize,
    y_max: usize,
) -> Result<(), ZonalError> {
    if x_max == 0 || y_max == 0 {
        return Ok(());
    }
    let required = (y_max - 1)
        .checked_mul(tw)
        .and_then(|r| r.checked_add(x_max))
        .ok_or_else(|| {
            ZonalError::BadRequest(format!(
                "tile dimensions overflow: tw={tw}, x_max={x_max}, y_max={y_max}"
            ))
        })?;
    validate_band_len(data, required)
}

/// Per-band statistics accumulator: uses exact O(1)-memory counting histograms for `U8`/`U16`
/// bands (zero sort, zero per-pixel enum dispatch) and O(N) radix sort for `F32` bands.
#[allow(clippy::large_enum_variant)] // Inline 2 KiB U8 histogram avoids a heap alloc per band
pub enum BandStatsAcc {
    /// Frequency table for unsigned 8-bit samples.
    HistU8([u64; 256]),
    /// Frequency table for unsigned 16-bit samples.
    HistU16(Vec<u64>),
    /// Collected single-precision samples.
    Floats(Vec<f32>),
    /// Collected double-precision samples.
    Floats64(Vec<f64>),
}

impl std::fmt::Debug for BandStatsAcc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HistU8(_) => f.debug_struct("BandStatsAcc::HistU8").finish_non_exhaustive(),
            Self::HistU16(v) => f
                .debug_struct("BandStatsAcc::HistU16")
                .field("bins", &v.len())
                .finish_non_exhaustive(),
            Self::Floats(v) => f
                .debug_struct("BandStatsAcc::Floats")
                .field("len", &v.len())
                .finish_non_exhaustive(),
            Self::Floats64(v) => f
                .debug_struct("BandStatsAcc::Floats64")
                .field("len", &v.len())
                .finish_non_exhaustive(),
        }
    }
}

impl BandStatsAcc {
    /// Choose an accumulator that preserves the sample precision.
    pub fn for_sample_type(st: cogzilla_raster::SampleType, capacity_hint: usize) -> Self {
        match st {
            cogzilla_raster::SampleType::Uint1
            | cogzilla_raster::SampleType::Uint4
            | cogzilla_raster::SampleType::Uint8 => Self::HistU8([0u64; 256]),
            cogzilla_raster::SampleType::Uint12
            | cogzilla_raster::SampleType::Uint16 => Self::HistU16(vec![0u64; 65_536]),
            s if s.needs_f64() => Self::Floats64(Vec::with_capacity(capacity_hint)),
            _ => Self::Floats(Vec::with_capacity(capacity_hint)),
        }
    }

    #[inline]
    fn validate_hist_cap(&self) -> Result<(), ZonalError> {
        if let Self::HistU16(hist) = self
            && hist.len() < 65_536
        {
            return Err(ZonalError::BadRequest(format!(
                "HistU16 accumulator requires 65536 bins, got {}",
                hist.len()
            )));
        }
        Ok(())
    }

    #[inline(always)]
    fn push_from_indices<const CHECK_HIST_ND_OV: bool>(
        &mut self,
        data: &cogzilla_raster::BandData,
        params: TileTransformParams,
        indices: impl PixelIndices,
    ) {
        let nd_ov = params.nodata_override.filter(|v| !v.is_nan());
        match self {
            Self::Floats64(vals) => indices.for_each_idx(|idx| {
                let mut v = data.get_f64(idx);
                if v.is_finite() && nd_ov != Some(v) {
                    if params.unscale {
                        v = v * params.scale + params.offset;
                    }
                    vals.push(v);
                }
            }),
            Self::HistU8(hist) => indices.for_each_idx(|idx| {
                push_hist_f32::<CHECK_HIST_ND_OV>(hist, 255.0, data.get_f32(idx), nd_ov);
            }),
            Self::HistU16(hist) => indices.for_each_idx(|idx| {
                push_hist_f32::<CHECK_HIST_ND_OV>(hist, 65535.0, data.get_f32(idx), nd_ov);
            }),
            Self::Floats(vals) => {
                let sc = params.scale as f32;
                let off = params.offset as f32;
                indices.for_each_idx(|idx| {
                    let mut v = data.get_f32(idx);
                    if v.is_finite() && nd_ov != Some(f64::from(v)) {
                        if params.unscale {
                            v = v * sc + off;
                        }
                        vals.push(v);
                    }
                });
            }
        }
    }

    /// Accumulate an unmasked tile region `[0..x_max) x [0..y_max)` directly from `BandData`.
    pub fn push_tile_unmasked(
        &mut self,
        data: &cogzilla_raster::BandData,
        tw: usize,
        x_max: usize,
        y_max: usize,
        transform: TileTransformParams,
    ) -> Result<(), ZonalError> {
        use cogzilla_raster::BandData;
        if x_max == 0 || y_max == 0 {
            return Ok(());
        }
        self.validate_hist_cap()?;
        validate_tile_rect(data, tw, x_max, y_max)?;
        match (self, data) {
            (Self::HistU8(hist), BandData::U8 { data: slice, nodata }) => {
                push_hist_unmasked_slice(hist, slice, *nodata, tw, x_max, y_max);
            }
            (
                Self::HistU8(hist),
                BandData::RgbU8Channel {
                    rgb,
                    channel,
                    nodata,
                },
            ) => {
                let ch = *channel as usize;
                if let Some(nd) = *nodata {
                    for ly in 0..y_max {
                        let base = ly * tw * 3 + ch;
                        for lx in 0..x_max {
                            let v = rgb[base + lx * 3];
                            if v != nd {
                                hist[v as usize] += 1;
                            }
                        }
                    }
                } else {
                    for ly in 0..y_max {
                        let base = ly * tw * 3 + ch;
                        for lx in 0..x_max {
                            hist[rgb[base + lx * 3] as usize] += 1;
                        }
                    }
                }
            }
            (Self::HistU16(hist), BandData::U16 { data: slice, nodata }) => {
                push_hist_unmasked_slice(hist, slice, *nodata, tw, x_max, y_max);
            }
            (Self::Floats(vals), BandData::F32(slab)) => {
                let slice = slab.as_slice();
                let nd_ov = transform.nodata_override.filter(|v| !v.is_nan());
                if transform.unscale {
                    let sc = transform.scale as f32;
                    let off = transform.offset as f32;
                    for ly in 0..y_max {
                        for &v in &slice[ly * tw..ly * tw + x_max] {
                            if v.is_finite() && nd_ov != Some(f64::from(v)) {
                                vals.push(v * sc + off);
                            }
                        }
                    }
                } else {
                    for ly in 0..y_max {
                        for &v in &slice[ly * tw..ly * tw + x_max] {
                            if v.is_finite() && nd_ov != Some(f64::from(v)) {
                                vals.push(v);
                            }
                        }
                    }
                }
            }
            // Fallback if tile storage variant differs from IFD sample type
            (acc, _) => {
                acc.push_from_indices::<false>(data, transform, UnmaskedRect { tw, x_max, y_max });
            }
        }
        Ok(())
    }

    /// Accumulate masked pixels from a tile where `mask_bits[ly * x_max + lx] != 0`.
    pub fn push_tile_masked(
        &mut self,
        data: &cogzilla_raster::BandData,
        tw: usize,
        x_max: usize,
        y_max: usize,
        mask_bits: &[u8],
        transform: TileTransformParams,
    ) -> Result<(), ZonalError> {
        use cogzilla_raster::BandData;
        if x_max == 0 || y_max == 0 {
            return Ok(());
        }
        self.validate_hist_cap()?;
        validate_tile_rect(data, tw, x_max, y_max)?;
        let mask_needed = y_max.checked_mul(x_max).ok_or_else(|| {
            ZonalError::BadRequest(format!(
                "mask dimensions overflow: x_max={x_max}, y_max={y_max}"
            ))
        })?;
        if mask_bits.len() < mask_needed {
            return Err(ZonalError::BadRequest(format!(
                "mask_bits length {} is smaller than required {} ({}x{})",
                mask_bits.len(),
                mask_needed,
                x_max,
                y_max
            )));
        }
        match (self, data) {
            (Self::HistU8(hist), BandData::U8 { data: slice, nodata }) => {
                push_hist_masked_slice(hist, slice, *nodata, tw, x_max, y_max, mask_bits);
            }
            (
                Self::HistU8(hist),
                BandData::RgbU8Channel {
                    rgb,
                    channel,
                    nodata,
                },
            ) => {
                let ch = *channel as usize;
                for ly in 0..y_max {
                    let mrow = &mask_bits[ly * x_max..(ly + 1) * x_max];
                    let base = ly * tw * 3 + ch;
                    for lx in 0..x_max {
                        if mrow[lx] != 0 {
                            let v = rgb[base + lx * 3];
                            if *nodata != Some(v) {
                                hist[v as usize] += 1;
                            }
                        }
                    }
                }
            }
            (Self::HistU16(hist), BandData::U16 { data: slice, nodata }) => {
                push_hist_masked_slice(hist, slice, *nodata, tw, x_max, y_max, mask_bits);
            }
            (Self::Floats(vals), BandData::F32(slab)) => {
                let slice = slab.as_slice();
                let nd_ov = transform.nodata_override.filter(|v| !v.is_nan());
                let sc = transform.scale as f32;
                let off = transform.offset as f32;
                for ly in 0..y_max {
                    let mrow = &mask_bits[ly * x_max..(ly + 1) * x_max];
                    let row = &slice[ly * tw..ly * tw + x_max];
                    for lx in 0..x_max {
                        if mrow[lx] != 0 {
                            let mut v = row[lx];
                            if v.is_finite() && nd_ov != Some(f64::from(v)) {
                                if transform.unscale {
                                    v = v * sc + off;
                                }
                                vals.push(v);
                            }
                        }
                    }
                }
            }
            (acc, _) => {
                acc.push_from_indices::<true>(
                    data,
                    transform,
                    MaskedRect {
                        tw,
                        x_max,
                        y_max,
                        mask_bits,
                    },
                );
            }
        }
        Ok(())
    }

    /// Accumulate strided pixels (`lx0, lx0+step, ...` × `ly0, ly0+step, ...`) when an overview-less
    /// IFD exceeds `max_size`. `mask_bits`, when present, is compact (`nx * ny` bytes matching the
    /// strided grid).
    pub fn push_tile_strided_with(
        &mut self,
        data: &cogzilla_raster::BandData,
        window: TileStrideWindow,
        mask_bits: Option<&[u8]>,
        params: TileTransformParams,
    ) -> Result<(), ZonalError> {
        if window.step == 0 {
            return Err(ZonalError::BadRequest(
                "push_tile_strided requires step >= 1".to_string(),
            ));
        }
        if window.lx0 >= window.x_max || window.ly0 >= window.y_max {
            return Ok(());
        }
        self.validate_hist_cap()?;
        validate_tile_rect(data, window.tile_width, window.x_max, window.y_max)?;
        self.push_from_indices::<true>(
            data,
            params,
            StridedGrid {
                win: window,
                mask_bits,
            },
        );
        Ok(())
    }

    /// Accumulate the Cartesian product of local column and row indices.
    pub fn push_tile_coords(
        &mut self,
        data: &cogzilla_raster::BandData,
        tw: usize,
        xs: &[usize],
        ys: &[usize],
        transform: TileTransformParams,
    ) -> Result<(), ZonalError> {
        if xs.is_empty() || ys.is_empty() {
            return Ok(());
        }
        self.validate_hist_cap()?;
        let max_x = xs.iter().copied().max().unwrap_or(0);
        let max_y = ys.iter().copied().max().unwrap_or(0);
        let required = max_y
            .checked_mul(tw)
            .and_then(|row| row.checked_add(max_x))
            .and_then(|idx| idx.checked_add(1))
            .ok_or_else(|| {
                ZonalError::BadRequest(format!(
                    "tile coordinate index overflow: tw={tw}, max_x={max_x}, max_y={max_y}"
                ))
            })?;
        validate_band_len(data, required)?;
        self.push_from_indices::<true>(data, transform, CoordGrid { tw, xs, ys });
        Ok(())
    }
}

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

impl StatsOptions {
    /// numpy's histogram bin edges for this request over data spanning `min_max`.
    pub fn histogram_bin_edges(&self, min_max: Option<(f64, f64)>, dtype: HistDtype) -> Result<Vec<f64>, ZonalError> {
        crate::histogram::bin_edges(
            self.histogram_bins.clamp(1, 1000),
            self.histogram_edges.as_deref(),
            self.histogram_range,
            min_max,
            dtype,
        )
    }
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
            width: None,
            height: None,
            max_size_explicit: false,
            area_weighted: true,
            hist_dtype: None,
            resample: ResampleMode::Nearest,
        }
    }
}

fn build_categorical_histogram(
    observed: &[(f64, u64)],
    req_cats: &Option<Vec<f64>>,
) -> serde_json::Value {
    let val_json = |v: f64| -> serde_json::Value {
        if v.fract() == 0.0 && v >= (i64::MIN as f64) && v <= (i64::MAX as f64) {
            serde_json::json!(v as i64)
        } else {
            serde_json::json!(v)
        }
    };
    if let Some(req) = req_cats {
        let mut counts = Vec::with_capacity(req.len());
        let mut vals = Vec::with_capacity(req.len());
        for &c in req {
            let cnt = observed
                .iter()
                .find(|(v, _)| (v - c).abs() <= 1e-6)
                .map(|(_, n)| *n)
                .unwrap_or(0);
            counts.push(cnt);
            vals.push(val_json(c));
        }
        serde_json::json!([counts, vals])
    } else {
        let counts: Vec<u64> = observed.iter().map(|(_, n)| *n).collect();
        let vals: Vec<serde_json::Value> = observed.iter().map(|(v, _)| val_json(*v)).collect();
        serde_json::json!([counts, vals])
    }
}

fn finalize_dense_acc(
    acc: BandStatsAcc,
    denom_pixels: usize,
    description: &str,
    opts: &StatsOptions,
) -> BandStats {
    acc.finalize_typed(&BandStatsFinalize {
        denom_pixels,
        unscale: false,
        scale: 1.0,
        offset: 0.0,
        nodata_override: None,
        description,
        opts,
        dtype: opts.hist_dtype,
    })
}

/// Compute TiTiler-compatible band statistics from a dense `f32` slice where `NaN` marks masked pixels.
pub fn compute_f32_band_stats(
    pixels: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    compute_f32_band_stats_typed(pixels, description, opts).to_json()
}

/// Summarize one dense band, counting all non-finite samples as masked.
///
/// ```
/// use cogzilla_zonal::{compute_f32_band_stats_typed, StatsOptions};
/// let stats = compute_f32_band_stats_typed(&[1.0, f32::NAN, 3.0], "red", &StatsOptions::default());
/// assert_eq!(stats.mean, Some(2.0));
/// ```
pub fn compute_f32_band_stats_typed(
    pixels: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> BandStats {
    let valid: Vec<f32> = pixels.iter().copied().filter(|v| v.is_finite()).collect();
    finalize_dense_acc(BandStatsAcc::Floats(valid), pixels.len(), description, opts)
}

/// Exact 64-bit `f64` variant of [`compute_f32_band_stats`] preserving >24-bit integer and
/// double-precision values (`Int32`/`Uint32`/`Int64`/`Uint64`/`Float64`) on CPU.
pub fn compute_f64_band_stats(
    pixels: &[f64],
    description: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    let valid: Vec<f64> = pixels.iter().copied().filter(|v| v.is_finite()).collect();
    finalize_dense_acc(BandStatsAcc::Floats64(valid), pixels.len(), description, opts).to_json()
}

/// Scalar band-statistic value preserving native `f32` vs `f64` JSON formatting.
#[derive(Debug, Clone, Copy)]
pub enum StatScalar {
    /// Single-precision sample.
    F32(f32),
    /// Double-precision sample.
    F64(f64),
}

impl From<f32> for StatScalar {
    fn from(v: f32) -> Self {
        Self::F32(v)
    }
}

impl From<f64> for StatScalar {
    fn from(v: f64) -> Self {
        Self::F64(v)
    }
}

impl StatScalar {
    fn to_json(self) -> serde_json::Value {
        match self {
            Self::F32(v) => serde_json::json!(v),
            Self::F64(v) => serde_json::json!(v),
        }
    }
}

/// Count or pixel-total field: exact integer on regular raster stats, coverage float on zonal stats.
#[derive(Debug, Clone, Copy)]
pub enum StatCount {
    /// Exact count of pixels or distinct values.
    Int(usize),
    /// Fractional count for coverage-weighted statistics.
    Float(f64),
}

impl StatCount {
    fn to_json(self) -> serde_json::Value {
        match self {
            Self::Int(v) => serde_json::json!(v),
            Self::Float(v) => serde_json::json!(v),
        }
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

/// Unified typed representation of a single band's statistics response (#416).
///
/// Constructed from the CPU accumulator, the GPU reduction, or the coverage-weighted zonal pass,
/// and serialised through a single [`BandStats::to_json`] implementation.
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
    /// Use [`Self::valid_fraction`] for the normalized `[0.0, 1.0]` fraction.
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

    /// Serialise into the TiTiler-compatible JSON object.
    pub fn to_json(&self) -> serde_json::Value {
        let opt_scalar = |v: Option<StatScalar>| match v {
            Some(s) => s.to_json(),
            None => serde_json::Value::Null,
        };
        let mut obj = serde_json::Map::new();
        obj.insert("min".into(), opt_scalar(self.min));
        obj.insert("max".into(), opt_scalar(self.max));
        obj.insert("mean".into(), serde_json::json!(self.mean));
        obj.insert("count".into(), self.count.to_json());
        obj.insert("sum".into(), serde_json::json!(self.sum));
        obj.insert("std".into(), serde_json::json!(self.std));
        obj.insert("median".into(), opt_scalar(self.median));
        obj.insert("majority".into(), opt_scalar(self.majority));
        obj.insert("minority".into(), opt_scalar(self.minority));
        obj.insert("unique".into(), self.unique.to_json());
        obj.insert("valid_percent".into(), serde_json::json!(self.valid_percent));
        obj.insert("masked_pixels".into(), self.masked_pixels.to_json());
        obj.insert("valid_pixels".into(), self.valid_pixels.to_json());
        for &(p, val) in &self.percentiles {
            obj.insert(percentile_key(p), opt_scalar(val));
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

/// Parameters for [`BandStatsAcc::finalize`].
#[derive(Debug)]
pub struct BandStatsFinalize<'a> {
    /// Total sampled pixels, including masked pixels, for the validity percentage.
    pub denom_pixels: usize,
    /// Apply scale and offset to stored histogram values.
    pub unscale: bool,
    /// Multiplicative scale factor for stored values.
    pub scale: f64,
    /// Additive offset after scaling.
    pub offset: f64,
    /// Stored histogram value to exclude.
    pub nodata_override: Option<f64>,
    /// Description included with the band results.
    pub description: &'a str,
    /// Percentile, histogram and category options.
    pub opts: &'a StatsOptions,
    /// Precision used to compute numeric bin edges.
    pub dtype: Option<HistDtype>,
}

/// Zero-based rank of a quantile fraction (0 to 1 inclusive) among `n` sorted values.
/// With unit pixel weights, rio-tiler selects the first value whose cumulative count
/// reaches `quantile_fraction * n`. An even count's median is the lower middle value.
///
/// See [`quantile_linear_type7`] for the full table of quantile rules used across the workspace.
pub fn quantile_rank(n: usize, quantile_fraction: f64) -> usize {
    let target = quantile_fraction * n as f64;
    (target.ceil() as usize).saturating_sub(1).min(n.saturating_sub(1))
}

/// Linear-interpolated quantile (NumPy default / Hyndman-Fan type 7) on a sorted non-empty
/// slice of finite values, with probability `p` clamped to `[0.0, 1.0]`.
///
/// For 0–100 percentage inputs, use [`cogzilla_raster::quantile_linear_type7_percent`].
///
/// # Quantile rules across the workspace
///
/// | Rule | Location | Used by |
/// | --- | --- | --- |
/// | Lower nearest rank (rio-tiler unweighted) | [`quantile_rank`] | CPU `/statistics` (COG, Zarr, STAC, Mosaic) |
/// | Weighted step (rio-tiler weighted) | [`compute_weighted_step_band_stats`] | pgSTAC `/statistics` (`cogzilla-tiler/src/zonal_grid.rs`) |
/// | Weighted midpoint-CDF interpolation | `cogzilla_zonal::reducers` | Exact analytical zonal statistics (`exactextract`-style) |
/// | 1,024-bin CDF interpolation | `cogzilla_gpu::stats` | GPU-accelerated `/statistics` |
/// | NumPy linear (Hyndman-Fan type 7) | [`quantile_linear_type7`] / [`quantile_linear_type7_f32`] | `rescale=auto` / `rescale=p<lo>,p<hi>` (`cogzilla-tiler`) and ML corpus stats (`cogzilla-ml`) |
#[inline]
pub fn quantile_linear_type7(sorted: &[f64], p: f64) -> f64 {
    cogzilla_raster::quantile_linear_type7(sorted, p)
}

/// `f32` wrapper for [`quantile_linear_type7`], promoting endpoints to `f64` before interpolating.
#[inline]
pub fn quantile_linear_type7_f32(sorted: &[f32], p: f64) -> f64 {
    cogzilla_raster::quantile_linear_type7(sorted, p)
}

/// Coverage-weighted band statistics using rio-tiler's weighted-step quantile rule
/// (`numpy.searchsorted(cumsum(weights), q * total)`).
///
/// Used by pgSTAC `/statistics` (`cogzilla_tiler::zonal_grid::band_statistics`) for rio-tiler
/// parity over a polygon's sub-pixel coverage grid.
pub fn compute_weighted_step_band_stats(
    values: &[f64],
    coverage: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> BandStats {
    let mut pairs: Vec<(f64, f32)> = values
        .iter()
        .zip(coverage)
        .filter(|(v, _)| v.is_finite())
        .map(|(&v, &w)| (if v == 0.0 { 0.0 } else { v }, w))
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let valid = pairs.len();
    let covered = coverage.iter().filter(|&&c| c != 0.0).count();
    let valid_percent = if covered == 0 {
        0.0
    } else {
        ((valid as f64 / covered as f64).min(1.0) * 100.0 * 100.0).round() / 100.0
    };

    let mut keys: Vec<f64> = Vec::new();
    let mut key_counts: Vec<u64> = Vec::new();
    for &(v, _) in &pairs {
        if keys.last() == Some(&v) {
            *key_counts.last_mut().unwrap_or(&mut 0) += 1;
        } else {
            keys.push(v);
            key_counts.push(1);
        }
    }

    let histogram = if opts.categorical {
        let integral = pairs.iter().all(|(v, _)| v.fract() == 0.0);
        let wanted: &[f64] = match opts.categories.as_deref() {
            Some(cats) if !cats.is_empty() => cats,
            _ => &keys,
        };
        let counts: Vec<u64> = wanted
            .iter()
            .map(|c| {
                let c = if *c == 0.0 { 0.0 } else { *c };
                keys.binary_search_by(|k| k.total_cmp(&c)).map_or(0, |i| key_counts[i])
            })
            .collect();
        let labels: Vec<serde_json::Value> = wanted
            .iter()
            .map(|&v| {
                if integral && v.fract() == 0.0 && v.abs() < 9.0e15 {
                    serde_json::json!(v as i64)
                } else {
                    serde_json::json!(v)
                }
            })
            .collect();
        BandHistogram::Categorical(serde_json::json!([counts, labels]))
    } else {
        let min_max = pairs.first().zip(pairs.last()).map(|(a, b)| (a.0, b.0));
        let edges = match &opts.histogram_edges {
            Some(edges) => Ok(edges.clone()),
            None => crate::histogram::bin_edges(
                opts.histogram_bins, None, opts.histogram_range, min_max, HistDtype::Float64,
            ),
        };
        BandHistogram::from_edges(edges, |edges| {
            let mut counts = vec![0; edges.len().saturating_sub(1)];
            let mut binner = AscendingBins::new(&edges);
            for &(v, _) in &pairs {
                if let Some(bin) = binner.bin_of(v) {
                    counts[bin] += 1;
                }
            }
            BandHistogram::NumericInt(counts, edges)
        })
    };

    let mut stats = BandStats {
        min: None,
        max: None,
        mean: None,
        count: StatCount::Float(0.0),
        sum: 0.0,
        std: None,
        median: None,
        majority: None,
        minority: None,
        unique: StatCount::Float(0.0),
        valid_percent,
        masked_pixels: StatCount::Float((values.len() - valid) as f64),
        valid_pixels: StatCount::Float(valid as f64),
        percentiles: opts.percentiles.iter().map(|&p| (p, None)).collect(),
        histogram,
        categories: None,
        category_areas: None,
        area: None,
        length: None,
        description: Some(description.to_string()),
    };
    if valid == 0 {
        return stats;
    }

    let count: f64 = pairs.iter().map(|p| f64::from(p.1)).sum();
    let sum: f64 = pairs.iter().map(|p| p.0 * f64::from(p.1)).sum();
    let mean = sum / count;
    let variance =
        pairs.iter().map(|p| f64::from(p.1) * (p.0 - mean).powi(2)).sum::<f64>() / count;

    let mut running = Vec::with_capacity(valid);
    let mut acc = 0f64;
    for p in &pairs {
        acc += f64::from(p.1);
        running.push(acc);
    }
    let total = acc;
    let quantile = |q: f64| -> f64 {
        if q >= 1.0 {
            return pairs
                .iter()
                .rposition(|p| p.1 > 0.0)
                .map_or(pairs[valid - 1].0, |i| pairs[i].0);
        }
        let target = q * total;
        let at = running.partition_point(|c| *c < target).min(valid - 1);
        pairs[at].0
    };

    let most = key_counts.iter().copied().max().unwrap_or(0);
    let least = key_counts.iter().copied().min().unwrap_or(0);
    let first_with = |n: u64| keys[key_counts.iter().position(|c| *c == n).unwrap_or(0)];

    stats.min = Some(StatScalar::F64(pairs[0].0));
    stats.max = Some(StatScalar::F64(pairs[valid - 1].0));
    stats.mean = Some(mean);
    stats.count = StatCount::Float(count);
    stats.sum = sum;
    stats.std = Some(variance.sqrt());
    stats.median = Some(StatScalar::F64(quantile(0.5)));
    stats.majority = Some(StatScalar::F64(first_with(most)));
    stats.minority = Some(StatScalar::F64(first_with(least)));
    stats.unique = StatCount::Float(keys.len() as f64);
    stats.percentiles = opts
        .percentiles
        .iter()
        .map(|&p| (p, Some(StatScalar::F64(quantile(p / 100.0)))))
        .collect();
    stats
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

fn matches_category_filter(v: f64, filter: &Option<Vec<f64>>) -> bool {
    match filter {
        None => true,
        Some(list) => list.iter().any(|&c| (c - v).abs() <= 1e-6),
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

#[derive(Clone, Copy)]
struct HistFinalizeParams<'a> {
    denom_pixels: usize,
    unscale: bool,
    scale: f64,
    offset: f64,
    description: &'a str,
    opts: &'a StatsOptions,
    dtype: HistDtype,
}

impl BandStatsAcc {
    fn finalize_hist_with_opts(hist: &[u64], params: HistFinalizeParams<'_>) -> BandStats {
        let HistFinalizeParams {
            denom_pixels,
            unscale,
            scale,
            offset,
            description,
            opts,
            dtype,
        } = params;
        let valid_px: usize = hist.iter().map(|&c| c as usize).sum();
        let masked_px = denom_pixels.saturating_sub(valid_px);
        let valid_pct = if denom_pixels > 0 {
            (valid_px as f64 / denom_pixels as f64) * 100.0
        } else {
            0.0
        };
        if valid_px == 0 {
            return BandStats::empty(StatCount::Int(masked_px), Some(description.to_owned()), opts, dtype);
        }
        let reverse = unscale && scale < 0.0;
        let to_val = |k: usize| -> f64 {
            if unscale {
                (k as f64) * scale + offset
            } else {
                k as f64
            }
        };
        let rank_med = quantile_rank(valid_px, 0.5);
        let p_ranks: Vec<usize> = opts
            .percentiles
            .iter()
            .map(|&p| quantile_rank(valid_px, p.clamp(0.0, 100.0) / 100.0))
            .collect();
        let mut p_vals: Vec<f64> = vec![f64::NAN; p_ranks.len()];

        let mut min = f64::NAN;
        let mut max = f64::NAN;
        let mut median = f64::NAN;
        let mut sum = 0.0f64;
        let mut cum = 0usize;
        let mut unique = 0usize;
        let mut maj_val = f64::NAN;
        let mut maj_cnt = 0usize;
        let mut min_val = f64::NAN;
        let mut min_cnt = usize::MAX;
        let mut categories = if opts.categorical {
            Some(serde_json::Map::new())
        } else {
            None
        };
        let mut cat_observed: Vec<(f64, u64)> = Vec::new();

        let mut flush_run = |v: f64, c: usize| {
            unique += 1;
            if let Some(ref mut cats) = categories {
                cat_observed.push((v, c as u64));
                if matches_category_filter(v, &opts.categories) {
                    cats.insert(format_category_key(v), serde_json::json!(c));
                }
            }
            if c > maj_cnt {
                maj_cnt = c;
                maj_val = v;
            }
            if c < min_cnt {
                min_cnt = c;
                min_val = v;
            }
            if min.is_nan() {
                min = v;
            }
            max = v;
            let prev = cum;
            cum += c;
            if prev <= rank_med && rank_med < cum {
                median = v;
            }
            for (idx, &rk) in p_ranks.iter().enumerate() {
                if prev <= rk && rk < cum {
                    p_vals[idx] = v;
                }
            }
            sum += v * (c as f64);
        };

        // Coalesce adjacent histogram buckets whose scaled `f64` values collide (e.g. distinct
        // raw integers with tiny `scale` rounding to the same `offset`) so `unique`, categorical
        // counts, majority, and minority reflect the post-unscale distribution.
        let mut pending: Option<(f64, usize)> = None;
        let n = hist.len();
        for step in 0..n {
            let k = if reverse { n - 1 - step } else { step };
            let c = hist[k] as usize;
            if c == 0 {
                continue;
            }
            let raw_v = to_val(k);
            let v = if raw_v == 0.0 { 0.0 } else { raw_v };
            match pending {
                Some((pv, ref mut pc)) if pv.to_bits() == v.to_bits() => {
                    *pc += c;
                }
                Some((pv, pc)) => {
                    flush_run(pv, pc);
                    pending = Some((v, c));
                }
                None => {
                    pending = Some((v, c));
                }
            }
        }
        if let Some((pv, pc)) = pending {
            flush_run(pv, pc);
        }

        let mean = sum / (valid_px as f64);
        let mut var_sum = 0.0f64;
        // Each distinct value goes to numpy's bin with its whole count.
        let edges = opts.histogram_bin_edges(Some((min, max)), dtype);
        let bins = edges.as_deref().unwrap_or_default();
        let mut counts = vec![0; bins.len().saturating_sub(1)];
        let mut ascending = AscendingBins::new(bins);
        for (k, &c) in hist.iter().enumerate() {
            if c == 0 {
                continue;
            }
            let v = to_val(k);
            let d = v - mean;
            var_sum += d * d * (c as f64);
            let bin = if reverse { bin_of(bins, v) } else { ascending.bin_of(v) };
            if let Some(bin) = bin {
                counts[bin] += c;
            }
        }
        let std = (var_sum / (valid_px as f64)).sqrt();
        let histogram = if categories.is_some() {
            BandHistogram::Categorical(build_categorical_histogram(&cat_observed, &opts.categories))
        } else {
            BandHistogram::from_edges(edges, |edges| BandHistogram::NumericInt(counts, edges))
        };
        BandStats {
            min: Some(StatScalar::from(min)),
            max: Some(StatScalar::from(max)),
            mean: Some(mean),
            count: StatCount::Int(valid_px),
            sum,
            std: Some(std),
            median: Some(StatScalar::from(median)),
            majority: Some(StatScalar::from(maj_val)),
            minority: Some(StatScalar::from(min_val)),
            unique: StatCount::Int(unique),
            valid_percent: (valid_pct * 100.0).round() / 100.0,
            masked_pixels: StatCount::Int(masked_px),
            valid_pixels: StatCount::Int(valid_px),
            percentiles: opts
                .percentiles
                .iter()
                .zip(p_vals.iter())
                .map(|(&p, &pv)| (p, Some(StatScalar::from(pv))))
                .collect(),
            histogram,
            categories,
            category_areas: None,
            area: None,
            length: None,
            description: Some(description.to_string()),
        }
    }

    fn finalize_sorted<T>(
        mut vals: Vec<T>,
        denom_pixels: usize,
        description: &str,
        opts: &StatsOptions,
        dtype: HistDtype,
        sort_vals: impl FnOnce(&mut [T]),
    ) -> BandStats
    where
        T: Copy + PartialEq + Into<f64> + Into<StatScalar>,
        f64: From<T>,
    {
        let valid_px = vals.len();
        let masked_px = denom_pixels.saturating_sub(valid_px);
        let valid_pct = if denom_pixels > 0 {
            (valid_px as f64 / denom_pixels as f64) * 100.0
        } else {
            0.0
        };
        if valid_px == 0 {
            return BandStats::empty(StatCount::Int(masked_px), Some(description.to_owned()), opts, dtype);
        }
        sort_vals(&mut vals);
        let min = vals[0];
        let max = vals[valid_px - 1];
        let min_f: f64 = min.into();
        let max_f: f64 = max.into();
        // Centering variance around the median removes DC offset in one pass (avoiding a
        // second full DRAM scan over `vals` while preserving numerical stability).
        let anchor_f: f64 = vals[valid_px / 2].into();
        // Scale variance accumulation when values exceed ~1e150 (avoiding overflow to +inf)
        // or when deviations are below ~1e-150 (avoiding squared-residual underflow to 0).
        let max_abs = min_f.abs().max(max_f.abs());
        let scale_overflow = max_abs > 1e150;
        let max_diff = if scale_overflow {
            0.0
        } else {
            (max_f - anchor_f).abs().max((min_f - anchor_f).abs())
        };
        let var_scale = if scale_overflow {
            max_abs
        } else if max_diff > 0.0 && max_diff < 1e-150 {
            max_diff
        } else {
            1.0
        };
        let inv_var_scale = 1.0 / var_scale;
        let anchor_scaled = anchor_f * inv_var_scale;
        let mut unique = 0usize;
        let mut maj_val = min;
        let mut maj_cnt = 0usize;
        let mut min_val = min;
        let mut min_cnt = usize::MAX;
        let mut run_val = min;
        let mut run_cnt = 0usize;
        let mut categories = if opts.categorical {
            Some(serde_json::Map::new())
        } else {
            None
        };
        let mut cat_observed: Vec<(f64, u64)> = Vec::new();
        // Process in L1-resident 256-element blocks (identical sum/variance arithmetic
        // whether `categorical` is true or false):
        // (1) 4-way unrolled sum/variance loop auto-vectorizes cleanly with AVX2/NEON FMAs,
        // (2) run-length scan reuses the hot L1 block with zero extra DRAM traffic.
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        let mut s3 = 0.0f64;
        let mut d0 = 0.0f64;
        let mut d1 = 0.0f64;
        let mut d2 = 0.0f64;
        let mut d3 = 0.0f64;
        let mut q0 = 0.0f64;
        let mut q1 = 0.0f64;
        let mut q2 = 0.0f64;
        let mut q3 = 0.0f64;
        let diff_scaled = |vf: f64| -> f64 {
            if scale_overflow {
                vf * inv_var_scale - anchor_scaled
            } else {
                (vf - anchor_f) * inv_var_scale
            }
        };
        let mut flush_run = |val: T, cnt: usize| {
            unique += 1;
            if let Some(ref mut cats) = categories {
                let rf: f64 = val.into();
                cat_observed.push((rf, cnt as u64));
                if matches_category_filter(rf, &opts.categories) {
                    cats.insert(format_category_key(rf), serde_json::json!(cnt));
                }
            }
            if cnt > maj_cnt {
                maj_cnt = cnt;
                maj_val = val;
            }
            if cnt < min_cnt {
                min_cnt = cnt;
                min_val = val;
            }
        };
        for block in vals.chunks(256) {
            let mut chunks = block.chunks_exact(4);
            for c in &mut chunks {
                let v0 = f64::from(c[0]);
                let v1 = f64::from(c[1]);
                let v2 = f64::from(c[2]);
                let v3 = f64::from(c[3]);
                s0 += v0;
                s1 += v1;
                s2 += v2;
                s3 += v3;
                let x0 = diff_scaled(v0);
                let x1 = diff_scaled(v1);
                let x2 = diff_scaled(v2);
                let x3 = diff_scaled(v3);
                d0 += x0;
                d1 += x1;
                d2 += x2;
                d3 += x3;
                q0 += x0 * x0;
                q1 += x1 * x1;
                q2 += x2 * x2;
                q3 += x3 * x3;
            }
            for &v in chunks.remainder() {
                let vf = f64::from(v);
                s0 += vf;
                let x = diff_scaled(vf);
                d0 += x;
                q0 += x * x;
            }
            // Fast O(1) skip when the entire sorted block is a single constant run.
            let first = block[0];
            if first == block[block.len() - 1] {
                if first == run_val {
                    run_cnt += block.len();
                } else {
                    flush_run(run_val, run_cnt);
                    run_val = first;
                    run_cnt = block.len();
                }
            } else {
                for &v in block {
                    if v == run_val {
                        run_cnt += 1;
                    } else {
                        flush_run(run_val, run_cnt);
                        run_val = v;
                        run_cnt = 1;
                    }
                }
            }
        }
        let sum = (s0 + s1) + (s2 + s3);
        let sum_d = (d0 + d1) + (d2 + d3);
        let sum_d2 = (q0 + q1) + (q2 + q3);
        flush_run(run_val, run_cnt);
        let n_f = valid_px as f64;
        let mean = if sum.is_finite() {
            sum / n_f
        } else {
            vals.iter().map(|&v| f64::from(v) / n_f).sum::<f64>()
        };
        let mean_d = sum_d / n_f;
        let var_scaled = (sum_d2 / n_f - mean_d * mean_d).max(0.0);
        let edges = opts.histogram_bin_edges(Some((min_f, max_f)), dtype);
        let std = var_scaled.sqrt() * var_scale;
        let median = vals[quantile_rank(valid_px, 0.5)];
        let p_vals: Vec<T> = opts
            .percentiles
            .iter()
            .map(|&p| vals[quantile_rank(valid_px, p.clamp(0.0, 100.0) / 100.0)])
            .collect();
        let histogram = if categories.is_some() {
            BandHistogram::Categorical(build_categorical_histogram(&cat_observed, &opts.categories))
        } else {
            BandHistogram::from_edges(edges, |edges| {
                let counts = sorted_bin_ranges(&vals, &edges, |&v| v.into())
                    .iter().map(|r| r.len() as u64).collect();
                BandHistogram::NumericInt(counts, edges)
            })
        };
        BandStats {
            min: Some(min.into()),
            max: Some(max.into()),
            mean: Some(mean),
            count: StatCount::Int(valid_px),
            sum,
            std: Some(std),
            median: Some(median.into()),
            majority: Some(maj_val.into()),
            minority: Some(min_val.into()),
            unique: StatCount::Int(unique),
            valid_percent: (valid_pct * 100.0).round() / 100.0,
            masked_pixels: StatCount::Int(masked_px),
            valid_pixels: StatCount::Int(valid_px),
            percentiles: opts
                .percentiles
                .iter()
                .zip(p_vals.iter())
                .map(|(&p, &pv)| (p, Some(pv.into())))
                .collect(),
            histogram,
            categories,
            category_areas: None,
            area: None,
            length: None,
            description: Some(description.to_string()),
        }
    }

    /// The band's statistics. `dtype` is the type numpy would build the histogram's edges in;
    /// `None` takes it from the accumulator (integer bands, or float32 when unscaled) or, for
    /// `f32` values of unknown source, infers it from the values.
    // Runs once per band: keep it out of the caller that holds the per-tile accumulation loops.
    #[inline(never)]
    pub fn finalize(self, params: &BandStatsFinalize<'_>) -> serde_json::Value {
        self.finalize_typed(params).to_json()
    }

    /// Finish accumulation and return the statistics for this band.
    pub fn finalize_typed(self, params: &BandStatsFinalize<'_>) -> BandStats {
        let BandStatsFinalize {
            denom_pixels,
            unscale,
            scale,
            offset,
            nodata_override,
            description,
            opts,
            dtype,
        } = *params;
        let finalize_hist = |hist: &mut [u64]| {
            if let Some(nd) = nodata_override
                && nd.is_finite()
                && (0.0..=(hist.len().saturating_sub(1) as f64)).contains(&nd)
                && nd.fract() == 0.0
            {
                hist[nd as usize] = 0;
            }
            Self::finalize_hist_with_opts(
                hist,
                HistFinalizeParams {
                    denom_pixels,
                    unscale,
                    scale,
                    offset,
                    description,
                    opts,
                    dtype: dtype.unwrap_or(HistDtype::for_sample_type(
                        cogzilla_raster::SampleType::Uint16,
                        unscale,
                    )),
                },
            )
        };
        match self {
            Self::HistU8(mut hist) => finalize_hist(&mut hist),
            Self::HistU16(mut hist) => finalize_hist(&mut hist),
            Self::Floats(vals) => {
                let eff_dtype = if vals.is_empty() {
                    dtype.unwrap_or(HistDtype::Float64)
                } else {
                    dtype.unwrap_or_else(|| HistDtype::infer(vals.iter().copied()))
                };
                Self::finalize_sorted(
                    vals,
                    denom_pixels,
                    description,
                    opts,
                    eff_dtype,
                    sort_f32_radix,
                )
            }
            Self::Floats64(vals) => Self::finalize_sorted(
                vals,
                denom_pixels,
                description,
                opts,
                dtype.unwrap_or(HistDtype::Float64),
                sort_f64_radix,
            ),
        }
    }
}

#[inline(always)]
pub(crate) fn f32_to_sortable_u32(v: f32) -> u32 {
    let bits = (v + 0.0).to_bits();
    let mask = ((bits as i32) >> 31) as u32 | 0x8000_0000;
    bits ^ mask
}

#[inline(always)]
pub(crate) fn sortable_u32_to_f32(k: u32) -> f32 {
    let mask = (((k ^ 0x8000_0000) as i32) >> 31) as u32 | 0x8000_0000;
    f32::from_bits(k ^ mask)
}

#[inline(always)]
pub(crate) fn f64_to_sortable_u64(v: f64) -> u64 {
    let bits = (v + 0.0).to_bits();
    let mask = ((bits as i64) >> 63) as u64 | 0x8000_0000_0000_0000;
    bits ^ mask
}

#[inline(always)]
fn scatter_pass<T: Copy>(
    data: &mut [T],
    tmp: &mut [T],
    in_tmp: &mut bool,
    counts: &mut [usize],
    bucket: impl Fn(&T) -> usize,
) {
    let mut sum = 0usize;
    for c in counts.iter_mut() {
        let v = *c;
        *c = sum;
        sum += v;
    }
    let (src, dst): (&[T], &mut [T]) = if *in_tmp {
        (tmp, data)
    } else {
        (data, tmp)
    };
    for &item in src {
        let b = bucket(&item);
        let pos = counts[b];
        counts[b] = pos + 1;
        dst[pos] = item;
    }
    *in_tmp = !*in_tmp;
}

/// Fused-histogram 3-pass `11 + 11 + 10`-bit LSD radix sort keyed by an order-preserving `u32`:
/// computes all 3 histograms in ONE sequential read pass, skips uniform passes (e.g. narrow-range
/// floats where the top 10 bits are constant), and uses `O(N)` sequential-read scatter passes.
#[inline]
pub(crate) fn radix_sort_by_u32<T: Copy + Default>(data: &mut [T], key: impl Fn(&T) -> u32) {
    let n = data.len();
    if n < 512 {
        data.sort_unstable_by_key(|x| key(x));
        return;
    }

    // For >8 MiB slices (>2M elements), 2048-bucket 11-bit scatters exceed the 2048-entry
    // L2 sTLB and cause hardware page-table walks on every write. Using 256-bucket 8-bit
    // passes keeps all scatter streams well inside the L2 sTLB.
    if n > 2_097_152 {
        let mut c0 = [0usize; 256];
        let mut c1 = [0usize; 256];
        let mut c2 = [0usize; 256];
        let mut c3 = [0usize; 256];
        for item in data.iter() {
            let k = key(item);
            c0[(k & 0xFF) as usize] += 1;
            c1[((k >> 8) & 0xFF) as usize] += 1;
            c2[((k >> 16) & 0xFF) as usize] += 1;
            c3[(k >> 24) as usize] += 1;
        }
        return run_radix_passes(data, |v| u64::from(key(v)), [
            (0, 0xFF, &mut c0), (8, 0xFF, &mut c1),
            (16, 0xFF, &mut c2), (24, 0xFF, &mut c3),
        ]);
    }

    let mut c0 = [0usize; 2048];
    let mut c1 = [0usize; 2048];
    let mut c2 = [0usize; 1024];
    for item in data.iter() {
        let k = key(item);
        c0[(k & 0x7FF) as usize] += 1;
        c1[((k >> 11) & 0x7FF) as usize] += 1;
        c2[(k >> 22) as usize] += 1;
    }

    run_radix_passes(data, |v| u64::from(key(v)), [
        (0, 0x7FF, &mut c0), (11, 0x7FF, &mut c1), (22, 0x3FF, &mut c2),
    ]);
}

/// Sort finite `f32` slices in ascending numerical order using fused-histogram 3-pass
/// `11 + 11 + 10`-bit LSD radix sort (`O(N)`).
pub fn sort_f32_radix(data: &mut [f32]) {
    radix_sort_by_u32(data, |&v| f32_to_sortable_u32(v));
}

/// Sort finite `f64` slices in ascending numerical order using fused-histogram 6-pass
/// `11 + 11 + 11 + 11 + 10 + 10`-bit LSD radix sort (`O(N)`), skipping uniform passes
/// (e.g. `f32`-promoted or integer-valued `f64` rasters skip the bottom 2–3 passes).
pub fn sort_f64_radix(data: &mut [f64]) {
    let n = data.len();
    if n < 512 {
        data.sort_unstable_by(f64::total_cmp);
        return;
    }

    let mut c0 = [0usize; 2048];
    let mut c1 = [0usize; 2048];
    let mut c2 = [0usize; 2048];
    let mut c3 = [0usize; 2048];
    let mut c4 = [0usize; 1024];
    let mut c5 = [0usize; 1024];
    for &v in data.iter() {
        let k = f64_to_sortable_u64(v);
        c0[(k & 0x7FF) as usize] += 1;
        c1[((k >> 11) & 0x7FF) as usize] += 1;
        c2[((k >> 22) & 0x7FF) as usize] += 1;
        c3[((k >> 33) & 0x7FF) as usize] += 1;
        c4[((k >> 44) & 0x3FF) as usize] += 1;
        c5[(k >> 54) as usize] += 1;
    }

    run_radix_passes(data, |&v| f64_to_sortable_u64(v), [
        (0, 0x7FF, &mut c0),
        (11, 0x7FF, &mut c1),
        (22, 0x7FF, &mut c2),
        (33, 0x7FF, &mut c3),
        (44, 0x3FF, &mut c4),
        (54, 0x3FF, &mut c5),
    ]);
}

fn run_radix_passes<T: Copy + Default, const N: usize>(
    data: &mut [T],
    key: impl Fn(&T) -> u64,
    passes: [(u32, u64, &mut [usize]); N],
) {
    let first = key(&data[0]);
    let n = data.len();
    let mut active = passes.into_iter().filter(|(shift, mask, counts)| {
        counts[((first >> shift) & mask) as usize] != n
    }).peekable();
    if active.peek().is_none() {
        return;
    }
    let mut tmp = vec![T::default(); n];
    let mut in_tmp = false;
    for (shift, mask, counts) in active {
        scatter_pass(data, &mut tmp, &mut in_tmp, counts, |item| {
            ((key(item) >> shift) & mask) as usize
        });
    }
    if in_tmp {
        data.copy_from_slice(&tmp);
    }
}

#[cfg(test)]
mod quantile_rank_tests;

#[cfg(test)]
mod band_stats_unit_tests;
