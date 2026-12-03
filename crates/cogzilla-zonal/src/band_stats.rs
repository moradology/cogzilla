//! Per-band statistics accumulators, histogram builders, and TiTiler `BandStats` serialization.

use cogzilla_kernel::ResampleMode;

use crate::error::ZonalError;
use crate::histogram::{AscendingBins, HistDtype, bin_of, sorted_bin_ranges};

/// Value scaling and nodata-override parameters for accumulating tile pixels into [`BandStatsAcc`].
#[derive(Debug, Clone, Copy)]
pub struct TileTransformParams {
    pub unscale: bool,
    pub scale: f64,
    pub offset: f64,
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
    pub tile_width: usize,
    pub x_max: usize,
    pub y_max: usize,
    pub lx0: usize,
    pub ly0: usize,
    pub step: usize,
}

#[inline]
fn for_each_strided_idx(
    win: TileStrideWindow,
    mask_bits: Option<&[u8]>,
    mut visit: impl FnMut(usize),
) {
    let mut mi = 0usize;
    let mut ly = win.ly0;
    while ly < win.y_max {
        let base = ly * win.tile_width;
        let mut lx = win.lx0;
        while lx < win.x_max {
            let keep = match mask_bits {
                Some(bits) => {
                    let k = bits.get(mi).copied().unwrap_or(0) != 0;
                    mi += 1;
                    k
                }
                None => true,
            };
            if keep {
                visit(base + lx);
            }
            lx += win.step;
        }
        ly += win.step;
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
    HistU8([u64; 256]),
    HistU16(Vec<u64>),
    Floats(Vec<f32>),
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
        let TileTransformParams {
            unscale,
            scale,
            offset,
            nodata_override,
        } = transform;
        if x_max == 0 || y_max == 0 {
            return Ok(());
        }
        self.validate_hist_cap()?;
        validate_tile_rect(data, tw, x_max, y_max)?;
        match (self, data) {
            (Self::HistU8(hist), BandData::U8 { data: slice, nodata }) => {
                if let Some(nd) = *nodata {
                    for ly in 0..y_max {
                        let row = &slice[ly * tw..ly * tw + x_max];
                        for &v in row {
                            if v != nd {
                                hist[v as usize] += 1;
                            }
                        }
                    }
                } else {
                    for ly in 0..y_max {
                        let row = &slice[ly * tw..ly * tw + x_max];
                        for &v in row {
                            hist[v as usize] += 1;
                        }
                    }
                }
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
                if let Some(nd) = *nodata {
                    for ly in 0..y_max {
                        let row = &slice[ly * tw..ly * tw + x_max];
                        for &v in row {
                            if v != nd {
                                hist[v as usize] += 1;
                            }
                        }
                    }
                } else {
                    for ly in 0..y_max {
                        let row = &slice[ly * tw..ly * tw + x_max];
                        for &v in row {
                            hist[v as usize] += 1;
                        }
                    }
                }
            }
            (Self::Floats(vals), BandData::F32(slab)) => {
                let slice = slab.as_slice();
                let nd_ov = nodata_override.filter(|v| !v.is_nan());
                if unscale {
                    let sc = scale as f32;
                    let off = offset as f32;
                    for ly in 0..y_max {
                        let row = &slice[ly * tw..ly * tw + x_max];
                        for &v in row {
                            if v.is_finite() && nd_ov != Some(f64::from(v)) {
                                vals.push(v * sc + off);
                            }
                        }
                    }
                } else {
                    for ly in 0..y_max {
                        let row = &slice[ly * tw..ly * tw + x_max];
                        for &v in row {
                            if v.is_finite() && nd_ov != Some(f64::from(v)) {
                                vals.push(v);
                            }
                        }
                    }
                }
            }
            (Self::Floats64(vals), other) => {
                let nd_ov = nodata_override.filter(|v| !v.is_nan());
                for ly in 0..y_max {
                    let base = ly * tw;
                    for lx in 0..x_max {
                        let mut v = other.get_f64(base + lx);
                        if v.is_finite() && nd_ov != Some(v) {
                            if unscale {
                                v = v * scale + offset;
                            }
                            vals.push(v);
                        }
                    }
                }
            }
            // Fallback if tile storage variant differs from IFD sample type
            (Self::Floats(vals), other) => {
                let nd_ov = nodata_override.filter(|v| !v.is_nan());
                let sc = scale as f32;
                let off = offset as f32;
                for ly in 0..y_max {
                    let base = ly * tw;
                    for lx in 0..x_max {
                        let mut v = other.get_f32(base + lx);
                        if v.is_finite() && nd_ov != Some(f64::from(v)) {
                            if unscale {
                                v = v * sc + off;
                            }
                            vals.push(v);
                        }
                    }
                }
            }
            (Self::HistU8(hist), other) => {
                for ly in 0..y_max {
                    let base = ly * tw;
                    for lx in 0..x_max {
                        let v = other.get_f32(base + lx);
                        if v.is_finite() {
                            hist[(v.clamp(0.0, 255.0)) as usize] += 1;
                        }
                    }
                }
            }
            (Self::HistU16(hist), other) => {
                for ly in 0..y_max {
                    let base = ly * tw;
                    for lx in 0..x_max {
                        let v = other.get_f32(base + lx);
                        if v.is_finite() {
                            hist[(v.clamp(0.0, 65535.0)) as usize] += 1;
                        }
                    }
                }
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
        let TileTransformParams {
            unscale,
            scale,
            offset,
            nodata_override,
        } = transform;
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
                for ly in 0..y_max {
                    let mrow = &mask_bits[ly * x_max..(ly + 1) * x_max];
                    let row = &slice[ly * tw..ly * tw + x_max];
                    for lx in 0..x_max {
                        if mrow[lx] != 0 {
                            let v = row[lx];
                            if *nodata != Some(v) {
                                hist[v as usize] += 1;
                            }
                        }
                    }
                }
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
                for ly in 0..y_max {
                    let mrow = &mask_bits[ly * x_max..(ly + 1) * x_max];
                    let row = &slice[ly * tw..ly * tw + x_max];
                    for lx in 0..x_max {
                        if mrow[lx] != 0 {
                            let v = row[lx];
                            if *nodata != Some(v) {
                                hist[v as usize] += 1;
                            }
                        }
                    }
                }
            }
            (Self::Floats(vals), BandData::F32(slab)) => {
                let slice = slab.as_slice();
                let nd_ov = nodata_override.filter(|v| !v.is_nan());
                let sc = scale as f32;
                let off = offset as f32;
                for ly in 0..y_max {
                    let mrow = &mask_bits[ly * x_max..(ly + 1) * x_max];
                    let row = &slice[ly * tw..ly * tw + x_max];
                    for lx in 0..x_max {
                        if mrow[lx] != 0 {
                            let mut v = row[lx];
                            if v.is_finite() && nd_ov != Some(f64::from(v)) {
                                if unscale {
                                    v = v * sc + off;
                                }
                                vals.push(v);
                            }
                        }
                    }
                }
            }
            (Self::Floats64(vals), other) => {
                let nd_ov = nodata_override.filter(|v| !v.is_nan());
                for ly in 0..y_max {
                    let mrow = &mask_bits[ly * x_max..(ly + 1) * x_max];
                    let base = ly * tw;
                    for lx in 0..x_max {
                        if mrow[lx] != 0 {
                            let mut v = other.get_f64(base + lx);
                            if v.is_finite() && nd_ov != Some(v) {
                                if unscale {
                                    v = v * scale + offset;
                                }
                                vals.push(v);
                            }
                        }
                    }
                }
            }
            (Self::HistU8(hist), other) => {
                let nd_ov = nodata_override.filter(|v| !v.is_nan());
                for ly in 0..y_max {
                    let mrow = &mask_bits[ly * x_max..(ly + 1) * x_max];
                    let base = ly * tw;
                    for lx in 0..x_max {
                        if mrow[lx] != 0 {
                            let v = other.get_f32(base + lx);
                            if v.is_finite() && nd_ov != Some(f64::from(v)) {
                                hist[(v.clamp(0.0, 255.0)) as usize] += 1;
                            }
                        }
                    }
                }
            }
            (Self::HistU16(hist), other) => {
                let nd_ov = nodata_override.filter(|v| !v.is_nan());
                for ly in 0..y_max {
                    let mrow = &mask_bits[ly * x_max..(ly + 1) * x_max];
                    let base = ly * tw;
                    for lx in 0..x_max {
                        if mrow[lx] != 0 {
                            let v = other.get_f32(base + lx);
                            if v.is_finite() && nd_ov != Some(f64::from(v)) {
                                hist[(v.clamp(0.0, 65535.0)) as usize] += 1;
                            }
                        }
                    }
                }
            }
            (Self::Floats(vals), other) => {
                let nd_ov = nodata_override.filter(|v| !v.is_nan());
                let sc = scale as f32;
                let off = offset as f32;
                for ly in 0..y_max {
                    let mrow = &mask_bits[ly * x_max..(ly + 1) * x_max];
                    let base = ly * tw;
                    for lx in 0..x_max {
                        if mrow[lx] != 0 {
                            let mut v = other.get_f32(base + lx);
                            if v.is_finite() && nd_ov != Some(f64::from(v)) {
                                if unscale {
                                    v = v * sc + off;
                                }
                                vals.push(v);
                            }
                        }
                    }
                }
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
        let nd_ov = params.nodata_override.filter(|v| !v.is_nan());
        match self {
            Self::Floats64(vals) => {
                for_each_strided_idx(window, mask_bits, |idx| {
                    let mut v = data.get_f64(idx);
                    if v.is_finite() && nd_ov != Some(v) {
                        if params.unscale {
                            v = v * params.scale + params.offset;
                        }
                        vals.push(v);
                    }
                });
            }
            Self::HistU8(hist) => {
                for_each_strided_idx(window, mask_bits, |idx| {
                    let v = data.get_f32(idx);
                    if v.is_finite() && nd_ov != Some(f64::from(v)) {
                        hist[(v.clamp(0.0, 255.0)) as usize] += 1;
                    }
                });
            }
            Self::HistU16(hist) => {
                for_each_strided_idx(window, mask_bits, |idx| {
                    let v = data.get_f32(idx);
                    if v.is_finite() && nd_ov != Some(f64::from(v)) {
                        hist[(v.clamp(0.0, 65535.0)) as usize] += 1;
                    }
                });
            }
            Self::Floats(vals) => {
                let sc = params.scale as f32;
                let off = params.offset as f32;
                for_each_strided_idx(window, mask_bits, |idx| {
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
        Ok(())
    }

    pub fn push_tile_coords(
        &mut self,
        data: &cogzilla_raster::BandData,
        tw: usize,
        xs: &[usize],
        ys: &[usize],
        transform: TileTransformParams,
    ) -> Result<(), ZonalError> {
        let TileTransformParams {
            unscale,
            scale,
            offset,
            nodata_override,
        } = transform;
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

        let nd_ov = nodata_override.filter(|v| !v.is_nan());
        match self {
            Self::Floats64(vals) => {
                for &ly in ys {
                    let base = ly * tw;
                    for &lx in xs {
                        let mut v = data.get_f64(base + lx);
                        if v.is_finite() && nd_ov != Some(v) {
                            if unscale {
                                v = v * scale + offset;
                            }
                            vals.push(v);
                        }
                    }
                }
            }
            Self::HistU8(hist) => {
                for &ly in ys {
                    let base = ly * tw;
                    for &lx in xs {
                        let v = data.get_f32(base + lx);
                        if v.is_finite() && nd_ov != Some(f64::from(v)) {
                            hist[(v.clamp(0.0, 255.0)) as usize] += 1;
                        }
                    }
                }
            }
            Self::HistU16(hist) => {
                for &ly in ys {
                    let base = ly * tw;
                    for &lx in xs {
                        let v = data.get_f32(base + lx);
                        if v.is_finite() && nd_ov != Some(f64::from(v)) {
                            hist[(v.clamp(0.0, 65535.0)) as usize] += 1;
                        }
                    }
                }
            }
            Self::Floats(vals) => {
                let sc = scale as f32;
                let off = offset as f32;
                for &ly in ys {
                    let base = ly * tw;
                    for &lx in xs {
                        let mut v = data.get_f32(base + lx);
                        if v.is_finite() && nd_ov != Some(f64::from(v)) {
                            if unscale {
                                v = v * sc + off;
                            }
                            vals.push(v);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Optional statistics customization matching TiTiler's `/statistics` query parameters.
#[derive(Debug, Clone)]
pub struct StatsOptions {
    pub percentiles: Vec<f64>,
    pub histogram_bins: usize,
    pub histogram_edges: Option<Vec<f64>>,
    pub histogram_range: Option<(f64, f64)>,
    pub categorical: bool,
    pub categories: Option<Vec<f64>>,
    pub bidx: Option<Vec<u16>>,
    pub expressions: Option<Vec<(String, cogzilla_kernel::ExprProgram)>>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub max_size_explicit: bool,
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
    pub fn histogram_bin_edges(&self, min_max: Option<(f64, f64)>, dtype: HistDtype) -> Vec<f64> {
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

/// Compute TiTiler-compatible band statistics from a dense `f32` slice where `NaN` marks masked pixels.
pub fn compute_f32_band_stats(
    pixels: &[f32],
    description: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    let denom = pixels.len();
    let valid: Vec<f32> = pixels.iter().copied().filter(|v| v.is_finite()).collect();
    BandStatsAcc::Floats(valid).finalize(&BandStatsFinalize {
        denom_pixels: denom,
        unscale: false,
        scale: 1.0,
        offset: 0.0,
        nodata_override: None,
        description,
        opts,
        dtype: opts.hist_dtype,
    })
}

/// Exact 64-bit `f64` variant of [`compute_f32_band_stats`] preserving >24-bit integer and
/// double-precision values (`Int32`/`Uint32`/`Int64`/`Uint64`/`Float64`) on CPU.
pub fn compute_f64_band_stats(
    pixels: &[f64],
    description: &str,
    opts: &StatsOptions,
) -> serde_json::Value {
    let denom = pixels.len();
    let valid: Vec<f64> = pixels.iter().copied().filter(|v| v.is_finite()).collect();
    BandStatsAcc::Floats64(valid).finalize(&BandStatsFinalize {
        denom_pixels: denom,
        unscale: false,
        scale: 1.0,
        offset: 0.0,
        nodata_override: None,
        description,
        opts,
        dtype: opts.hist_dtype,
    })
}

/// Scalar band-statistic value preserving native `f32` vs `f64` JSON formatting.
#[derive(Debug, Clone, Copy)]
pub enum StatScalar {
    F32(f32),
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
    Int(usize),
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
    NumericInt(Vec<u64>, Vec<f64>),
    NumericFloat(Vec<f64>, Vec<f64>),
    Categorical(serde_json::Value),
}

impl BandHistogram {
    fn to_json(&self) -> serde_json::Value {
        match self {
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
    pub min: Option<StatScalar>,
    pub max: Option<StatScalar>,
    pub mean: Option<f64>,
    pub count: StatCount,
    pub sum: f64,
    pub std: Option<f64>,
    pub median: Option<StatScalar>,
    pub majority: Option<StatScalar>,
    pub minority: Option<StatScalar>,
    pub unique: StatCount,
    pub valid_percent: f64,
    pub masked_pixels: StatCount,
    pub valid_pixels: StatCount,
    pub percentiles: Vec<(f64, Option<StatScalar>)>,
    pub histogram: BandHistogram,
    pub categories: Option<serde_json::Map<String, serde_json::Value>>,
    pub category_areas: Option<serde_json::Map<String, serde_json::Value>>,
    /// `None` omits the key (non-zonal); `Some(None)` emits `"area": null` (Point/Line);
    /// `Some(Some(m2))` emits `"area": m2` (Polygon).
    pub area: Option<Option<f64>>,
    pub length: Option<f64>,
    pub description: Option<String>,
}

impl BandStats {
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
            let counts = vec![0u64; edges.len().saturating_sub(1)];
            BandHistogram::NumericInt(counts, edges)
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
    pub denom_pixels: usize,
    pub unscale: bool,
    pub scale: f32,
    pub offset: f32,
    pub nodata_override: Option<f64>,
    pub description: &'a str,
    pub opts: &'a StatsOptions,
    pub dtype: Option<HistDtype>,
}

/// The rank rio-tiler takes a quantile `q` (0 to 1) at among `n` sorted values: with every
/// pixel's weight 1, `numpy.searchsorted(cumsum, q * n)` is the first value whose count reaches
/// `q * n`, so an even count's median is the lower of its two middle values.
///
/// See [`quantile_linear_type7`] for the full table of quantile rules used across the workspace.
pub fn quantile_rank(n: usize, q: f64) -> usize {
    let target = q * n as f64;
    (target.ceil() as usize).saturating_sub(1).min(n.saturating_sub(1))
}

#[inline]
fn linear_type7_interp(n: usize, p: f64, at: impl Fn(usize) -> f64) -> f64 {
    debug_assert!(n > 0);
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return at(0);
    }
    let pos = p.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    let a = at(lo);
    a + frac * (at(hi) - a)
}

/// Linear-interpolated quantile (NumPy default / Hyndman-Fan type 7) on a sorted non-empty
/// slice of finite values, with probability `p` clamped to `[0.0, 1.0]`.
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
    linear_type7_interp(sorted.len(), p, |i| sorted[i])
}

/// `f32` wrapper for [`quantile_linear_type7`], promoting endpoints to `f64` before interpolating.
#[inline]
pub fn quantile_linear_type7_f32(sorted: &[f32], p: f64) -> f64 {
    linear_type7_interp(sorted.len(), p, |i| f64::from(sorted[i]))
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
        .map(|(&v, &w)| (v, w))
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
            .map(|c| keys.binary_search_by(|k| k.total_cmp(c)).map_or(0, |i| key_counts[i]))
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
        let edges = if let Some(ref e) = opts.histogram_edges {
            e.clone()
        } else {
            let min_max = pairs.first().zip(pairs.last()).map(|(a, b)| (a.0, b.0));
            crate::histogram::bin_edges(
                opts.histogram_bins,
                None,
                opts.histogram_range,
                min_max,
                HistDtype::Float64,
            )
        };
        let mut counts = vec![0u64; edges.len().saturating_sub(1)];
        if !counts.is_empty() {
            let mut binner = AscendingBins::new(&edges);
            for &(v, _) in &pairs {
                if let Some(bin) = binner.bin_of(v) {
                    counts[bin] += 1;
                }
            }
        }
        BandHistogram::NumericInt(counts, edges)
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
    let mut acc = 0f32;
    for p in &pairs {
        acc += p.1;
        running.push(acc);
    }
    let total = f64::from(acc);
    let quantile = |q: f64| -> f64 {
        let target = q * total;
        let at = running.partition_point(|c| f64::from(*c) < target).min(valid - 1);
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

pub fn percentile_key(p: f64) -> String {
    if p.fract() == 0.0 {
        format!("percentile_{}", p as i64)
    } else {
        format!("percentile_{p}")
    }
}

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
    scale: f32,
    offset: f32,
    description: &'a str,
    opts: &'a StatsOptions,
    dtype: HistDtype,
}

impl BandStatsAcc {
    fn finalize_hist_with_opts(hist: &[u64], params: HistFinalizeParams<'_>) -> serde_json::Value {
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
            return empty_band_stats_json(masked_px, description, opts, dtype);
        }
        let reverse = unscale && scale < 0.0;
        let to_val = |k: usize| -> f32 {
            if unscale {
                (k as f32) * scale + offset
            } else {
                k as f32
            }
        };
        let rank_med = quantile_rank(valid_px, 0.5);
        let p_ranks: Vec<usize> = opts
            .percentiles
            .iter()
            .map(|&p| quantile_rank(valid_px, p.clamp(0.0, 100.0) / 100.0))
            .collect();
        let mut p_vals: Vec<f32> = vec![f32::NAN; p_ranks.len()];

        let mut min = f32::NAN;
        let mut max = f32::NAN;
        let mut median = f32::NAN;
        let mut sum = 0.0f64;
        let mut cum = 0usize;
        let mut unique = 0usize;
        let mut maj_val = f32::NAN;
        let mut maj_cnt = 0usize;
        let mut min_val = f32::NAN;
        let mut min_cnt = usize::MAX;
        let mut categories = if opts.categorical {
            Some(serde_json::Map::new())
        } else {
            None
        };
        let mut cat_observed: Vec<(f64, u64)> = Vec::new();

        let mut flush_run = |v: f32, c: usize| {
            unique += 1;
            if let Some(ref mut cats) = categories {
                let vf = v as f64;
                cat_observed.push((vf, c as u64));
                if matches_category_filter(vf, &opts.categories) {
                    cats.insert(format_category_key(vf), serde_json::json!(c));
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
            sum += (v as f64) * (c as f64);
        };

        // Coalesce adjacent histogram buckets whose scaled `f32` values collide (e.g. distinct
        // raw integers with tiny `scale` rounding to the same `offset`) so `unique`, categorical
        // counts, majority, and minority reflect the post-unscale distribution.
        let mut pending: Option<(f32, usize)> = None;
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
        let edges = opts.histogram_bin_edges(Some((min as f64, max as f64)), dtype);
        let mut counts = vec![0u64; edges.len() - 1];
        let mut ascending = AscendingBins::new(&edges);
        for (k, &c) in hist.iter().enumerate() {
            if c == 0 {
                continue;
            }
            let v = to_val(k) as f64;
            let d = v - mean;
            var_sum += d * d * (c as f64);
            let bin = if reverse { bin_of(&edges, v) } else { ascending.bin_of(v) };
            if let Some(bin) = bin {
                counts[bin] += c;
            }
        }
        let std = (var_sum / (valid_px as f64)).sqrt();
        let histogram = if categories.is_some() {
            BandHistogram::Categorical(build_categorical_histogram(&cat_observed, &opts.categories))
        } else {
            BandHistogram::NumericInt(counts, edges)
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
        .to_json()
    }

    fn finalize_sorted<T>(
        mut vals: Vec<T>,
        denom_pixels: usize,
        description: &str,
        opts: &StatsOptions,
        dtype: HistDtype,
        sort_vals: impl FnOnce(&mut [T]),
    ) -> serde_json::Value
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
            return empty_band_stats_json(masked_px, description, opts, dtype);
        }
        sort_vals(&mut vals);
        let min = vals[0];
        let max = vals[valid_px - 1];
        let min_f: f64 = min.into();
        let max_f: f64 = max.into();
        // Scale variance accumulation when values exceed ~1e150 so `(v - anchor)^2` never
        // overflows `f64::MAX` to `+inf` (which JSON serializes as `null`).
        let max_abs = min_f.abs().max(max_f.abs());
        let var_scale = if max_abs > 1e150 { max_abs } else { 1.0 };
        let inv_var_scale = 1.0 / var_scale;
        // Centering variance around the median removes DC offset in one pass (avoiding a
        // second full DRAM scan over `vals` while preserving numerical stability).
        let anchor_f: f64 = vals[valid_px / 2].into();
        let anchor_scaled = anchor_f * inv_var_scale;
        let mut sum = 0.0f64;
        let mut sum_d = 0.0f64;
        let mut sum_d2 = 0.0f64;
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
        if let Some(ref mut cats) = categories {
            for &v in &vals {
                let vf = f64::from(v);
                sum += vf;
                let d = vf * inv_var_scale - anchor_scaled;
                sum_d += d;
                sum_d2 += d * d;
                if v == run_val {
                    run_cnt += 1;
                } else {
                    unique += 1;
                    let rf: f64 = run_val.into();
                    cat_observed.push((rf, run_cnt as u64));
                    if matches_category_filter(rf, &opts.categories) {
                        cats.insert(format_category_key(rf), serde_json::json!(run_cnt));
                    }
                    if run_cnt > maj_cnt {
                        maj_cnt = run_cnt;
                        maj_val = run_val;
                    }
                    if run_cnt < min_cnt {
                        min_cnt = run_cnt;
                        min_val = run_val;
                    }
                    run_val = v;
                    run_cnt = 1;
                }
            }
        } else {
            // Process in L1-resident 256-element blocks:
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
                    let x0 = v0 * inv_var_scale - anchor_scaled;
                    let x1 = v1 * inv_var_scale - anchor_scaled;
                    let x2 = v2 * inv_var_scale - anchor_scaled;
                    let x3 = v3 * inv_var_scale - anchor_scaled;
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
                    let x = vf * inv_var_scale - anchor_scaled;
                    d0 += x;
                    q0 += x * x;
                }
                // Fast O(1) skip when the entire sorted block is a single constant run.
                let first = block[0];
                if first == block[block.len() - 1] {
                    if first == run_val {
                        run_cnt += block.len();
                    } else {
                        unique += 1;
                        if run_cnt > maj_cnt {
                            maj_cnt = run_cnt;
                            maj_val = run_val;
                        }
                        if run_cnt < min_cnt {
                            min_cnt = run_cnt;
                            min_val = run_val;
                        }
                        run_val = first;
                        run_cnt = block.len();
                    }
                } else {
                    for &v in block {
                        if v == run_val {
                            run_cnt += 1;
                        } else {
                            unique += 1;
                            if run_cnt > maj_cnt {
                                maj_cnt = run_cnt;
                                maj_val = run_val;
                            }
                            if run_cnt < min_cnt {
                                min_cnt = run_cnt;
                                min_val = run_val;
                            }
                            run_val = v;
                            run_cnt = 1;
                        }
                    }
                }
            }
            sum = (s0 + s1) + (s2 + s3);
            sum_d = (d0 + d1) + (d2 + d3);
            sum_d2 = (q0 + q1) + (q2 + q3);
        }
        unique += 1;
        if let Some(ref mut cats) = categories {
            let rf: f64 = run_val.into();
            cat_observed.push((rf, run_cnt as u64));
            if matches_category_filter(rf, &opts.categories) {
                cats.insert(format_category_key(rf), serde_json::json!(run_cnt));
            }
        }
        if run_cnt > maj_cnt {
            maj_val = run_val;
        }
        if run_cnt < min_cnt {
            min_val = run_val;
        }
        let n_f = valid_px as f64;
        let mean = if sum.is_finite() {
            sum / n_f
        } else {
            vals.iter().map(|&v| f64::from(v) / n_f).sum::<f64>()
        };
        let mean_d = sum_d / n_f;
        let var_scaled = (sum_d2 / n_f - mean_d * mean_d).max(0.0);
        let edges = opts.histogram_bin_edges(Some((min_f, max_f)), dtype);
        let counts: Vec<u64> = sorted_bin_ranges(&vals, &edges, |&v| v.into())
            .iter()
            .map(|r| r.len() as u64)
            .collect();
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
            BandHistogram::NumericInt(counts, edges)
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
        .to_json()
    }

    /// The band's statistics. `dtype` is the type numpy would build the histogram's edges in;
    /// `None` takes it from the accumulator (integer bands, or float32 when unscaled) or, for
    /// `f32` values of unknown source, infers it from the values.
    // Runs once per band: keep it out of the caller that holds the per-tile accumulation loops.
    #[inline(never)]
    pub fn finalize(self, params: &BandStatsFinalize<'_>) -> serde_json::Value {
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
        match self {
            Self::HistU8(mut hist) => {
                if let Some(nd) = nodata_override
                    && nd.is_finite()
                    && (0.0..=255.0).contains(&nd)
                    && nd.fract() == 0.0
                {
                    hist[nd as usize] = 0;
                }
                Self::finalize_hist_with_opts(
                    &hist,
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
            }
            Self::HistU16(mut hist) => {
                if let Some(nd) = nodata_override
                    && nd.is_finite()
                    && (0.0..=65535.0).contains(&nd)
                    && nd.fract() == 0.0
                {
                    hist[nd as usize] = 0;
                }
                Self::finalize_hist_with_opts(
                    &hist,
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
            }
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
fn f64_to_sortable_u64(v: f64) -> u64 {
    let bits = (v + 0.0).to_bits();
    let mask = ((bits as i64) >> 63) as u64 | 0x8000_0000_0000_0000;
    bits ^ mask
}

#[inline]
fn prefix_sum_in_place(counts: &mut [usize]) {
    let mut sum = 0usize;
    for c in counts {
        let v = *c;
        *c = sum;
        sum += v;
    }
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
        let k0 = key(&data[0]);
        let mut passes: [(u32, &mut [usize; 256]); 4] = [
            (0, &mut c0),
            (8, &mut c1),
            (16, &mut c2),
            (24, &mut c3),
        ];
        if !passes
            .iter()
            .any(|(sh, c)| c[((k0 >> sh) & 0xFF) as usize] != n)
        {
            return;
        }
        let mut tmp = vec![T::default(); n];
        let mut in_tmp = false;
        for (sh, counts) in &mut passes {
            let sh = *sh;
            if counts[((k0 >> sh) & 0xFF) as usize] == n {
                continue;
            }
            prefix_sum_in_place(&mut counts[..]);
            let (src, dst): (&[T], &mut [T]) = if in_tmp {
                (&tmp, data)
            } else {
                (data, &mut tmp)
            };
            for &item in src {
                let b = ((key(&item) >> sh) & 0xFF) as usize;
                let pos = counts[b];
                counts[b] = pos + 1;
                dst[pos] = item;
            }
            in_tmp = !in_tmp;
        }
        if in_tmp {
            data.copy_from_slice(&tmp);
        }
        return;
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

    let k0 = key(&data[0]);
    let a0 = c0[(k0 & 0x7FF) as usize] != n;
    let a1 = c1[((k0 >> 11) & 0x7FF) as usize] != n;
    let a2 = c2[(k0 >> 22) as usize] != n;
    if !a0 && !a1 && !a2 {
        return;
    }

    let mut tmp = vec![T::default(); n];
    let mut in_tmp = false;

    if a0 {
        prefix_sum_in_place(&mut c0);
        for &item in data.iter() {
            let b = (key(&item) & 0x7FF) as usize;
            let pos = c0[b];
            c0[b] = pos + 1;
            tmp[pos] = item;
        }
        in_tmp = true;
    }
    if a1 {
        prefix_sum_in_place(&mut c1);
        let (src, dst): (&[T], &mut [T]) = if in_tmp {
            (&tmp, data)
        } else {
            (data, &mut tmp)
        };
        for &item in src {
            let b = ((key(&item) >> 11) & 0x7FF) as usize;
            let pos = c1[b];
            c1[b] = pos + 1;
            dst[pos] = item;
        }
        in_tmp = !in_tmp;
    }
    if a2 {
        prefix_sum_in_place(&mut c2);
        let (src, dst): (&[T], &mut [T]) = if in_tmp {
            (&tmp, data)
        } else {
            (data, &mut tmp)
        };
        for &item in src {
            let b = (key(&item) >> 22) as usize;
            let pos = c2[b];
            c2[b] = pos + 1;
            dst[pos] = item;
        }
        in_tmp = !in_tmp;
    }

    if in_tmp {
        data.copy_from_slice(&tmp);
    }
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

    let k0 = f64_to_sortable_u64(data[0]);
    let passes: [(u32, u64, &mut [usize]); 6] = [
        (0, 0x7FF, &mut c0),
        (11, 0x7FF, &mut c1),
        (22, 0x7FF, &mut c2),
        (33, 0x7FF, &mut c3),
        (44, 0x3FF, &mut c4),
        (54, 0x3FF, &mut c5),
    ];
    let any_active = passes
        .iter()
        .any(|(sh, mask, counts)| counts[((k0 >> sh) & mask) as usize] != n);
    if !any_active {
        return;
    }

    let mut tmp = vec![0.0f64; n];
    let mut in_tmp = false;

    for (sh, mask, counts) in passes {
        if counts[((k0 >> sh) & mask) as usize] == n {
            continue;
        }
        prefix_sum_in_place(counts);
        let (src, dst): (&[f64], &mut [f64]) = if in_tmp {
            (&tmp, data)
        } else {
            (data, &mut tmp)
        };
        for &v in src {
            let b = ((f64_to_sortable_u64(v) >> sh) & mask) as usize;
            let pos = counts[b];
            counts[b] = pos + 1;
            dst[pos] = v;
        }
        in_tmp = !in_tmp;
    }

    if in_tmp {
        data.copy_from_slice(&tmp);
    }
}

#[cfg(test)]
mod quantile_rank_tests {
    use super::{quantile_linear_type7, quantile_linear_type7_f32, quantile_rank};

    #[test]
    fn ranks_are_rio_tilers() {
        // An even count's median is its lower middle value; an odd count's, its middle one.
        assert_eq!(quantile_rank(4, 0.5), 1);
        assert_eq!(quantile_rank(5, 0.5), 2);
        assert_eq!(quantile_rank(65536, 0.5), 32767);
        // A whole `q * n` is that many values in: the last of them.
        assert_eq!(quantile_rank(100, 0.02), 1);
        assert_eq!(quantile_rank(65536, 0.25), 16383);
        // Otherwise the value whose count first passes it.
        assert_eq!(quantile_rank(50577, 0.02), 1011);
        assert_eq!(quantile_rank(50577, 0.98), 49565);
        assert_eq!((quantile_rank(1, 0.5), quantile_rank(0, 0.5), quantile_rank(7, 0.0), quantile_rank(7, 1.0)), (0, 0, 0, 6));
    }

    #[test]
    fn linear_type7_matches_numpy() {
        let vals = [0.0f64, 10.0, 20.0, 30.0, 40.0];
        assert!((quantile_linear_type7(&vals, 0.0) - 0.0).abs() < 1e-12);
        assert!((quantile_linear_type7(&vals, 0.25) - 10.0).abs() < 1e-12);
        assert!((quantile_linear_type7(&vals, 0.5) - 20.0).abs() < 1e-12);
        assert!((quantile_linear_type7(&vals, 1.0) - 40.0).abs() < 1e-12);
        assert!((quantile_linear_type7(&vals, 0.125) - 5.0).abs() < 1e-12);
        assert!((quantile_linear_type7(&[42.0], 0.5) - 42.0).abs() < 1e-12);

        let vals32 = [0.0f32, 10.0, 20.0, 30.0, 40.0];
        assert!((quantile_linear_type7_f32(&vals32, 0.125) - 5.0).abs() < 1e-12);
        assert!((quantile_linear_type7_f32(&[7.5f32], 0.98) - 7.5).abs() < 1e-12);
    }

    #[test]
    fn push_tile_methods_guard_short_buffers_bad_coords_and_mismatched_variants() {
        use std::sync::Arc;
        use cogzilla_raster::{AlignedF32Slab, BandData};
        use super::BandStatsAcc;

        let short_u8 = BandData::U8 {
            data: vec![1u8, 2, 3].into_boxed_slice(),
            nodata: None,
        };
        let valid_u8 = BandData::U8 {
            data: vec![10u8, 20, 30, 40].into_boxed_slice(),
            nodata: None,
        };
        let valid_f64 = BandData::F64(vec![1.5, 2.5, 3.5, 4.5].into_boxed_slice());
        let mut slab = AlignedF32Slab::filled(4, 0.0);
        slab.as_mut_slice().copy_from_slice(&[5.0, 10.0, 15.0, 20.0]);
        let valid_f32 = BandData::F32(slab);
        let bad_rgb = BandData::RgbU8Channel {
            rgb: Arc::from([1u8; 12]),
            channel: 3,
            nodata: None,
        };

        let identity = super::TileTransformParams {
            unscale: false,
            scale: 1.0,
            offset: 0.0,
            nodata_override: None,
        };

        // push_tile_masked: short BandData, short mask_bits, short HistU16, bad RGB channel
        let mut acc_u8 = BandStatsAcc::HistU8([0; 256]);
        assert!(acc_u8.push_tile_masked(&short_u8, 2, 2, 2, &[1, 1, 1, 1], identity).is_err());
        assert!(acc_u8.push_tile_masked(&valid_u8, 2, 2, 2, &[1, 1], identity).is_err());
        assert!(acc_u8.push_tile_masked(&bad_rgb, 2, 2, 2, &[1, 1, 1, 1], identity).is_err());
        let mut short_hist16 = BandStatsAcc::HistU16(vec![0; 16]);
        assert!(short_hist16.push_tile_masked(&valid_u8, 2, 2, 2, &[1, 1, 1, 1], identity).is_err());

        // push_tile_coords: out-of-bounds coords, overflow, short HistU16
        let mut acc_f64 = BandStatsAcc::Floats64(Vec::new());
        assert!(acc_f64.push_tile_coords(&valid_f64, 2, &[0, 5], &[0], identity).is_err());
        assert!(acc_f64.push_tile_coords(&valid_f64, usize::MAX, &[0], &[2], identity).is_err());
        assert!(short_hist16.push_tile_coords(&valid_f32, 2, &[0], &[0], identity).is_err());

        // push_tile_strided_with: step == 0 returns Err instead of hanging
        assert!(
            acc_f64
                .push_tile_strided_with(
                    &valid_f64,
                    super::TileStrideWindow {
                        tile_width: 2,
                        x_max: 2,
                        y_max: 2,
                        lx0: 0,
                        ly0: 0,
                        step: 0,
                    },
                    None,
                    identity,
                )
                .is_err()
        );

        // push_tile_unmasked: short BandData returns Err
        assert!(acc_u8.push_tile_unmasked(&short_u8, 2, 2, 2, identity).is_err());

        // Valid mismatched accumulator/band combinations succeed without panicking
        let mut f64_from_u8 = BandStatsAcc::Floats64(Vec::new());
        f64_from_u8
            .push_tile_masked(&valid_u8, 2, 2, 2, &[1, 0, 1, 1], identity)
            .expect("Floats64 + U8 masked");
        assert!(matches!(f64_from_u8, BandStatsAcc::Floats64(ref v) if v == &[10.0, 30.0, 40.0]));

        let mut u8_from_f32 = BandStatsAcc::HistU8([0; 256]);
        u8_from_f32
            .push_tile_coords(&valid_f32, 2, &[0, 1], &[1], identity)
            .expect("HistU8 + F32 coords");
        assert!(matches!(u8_from_f32, BandStatsAcc::HistU8(h) if h[15] == 1 && h[20] == 1));
    }

    #[test]
    fn compute_weighted_step_band_stats_edge_cases() {
        use super::{StatsOptions, compute_weighted_step_band_stats};

        // 1. All-NaN / non-finite raster -> null summary stats, 0% valid.
        let opts = StatsOptions {
            percentiles: vec![0.0, 50.0, 100.0],
            ..Default::default()
        };
        let all_nan = compute_weighted_step_band_stats(
            &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
            &[1.0, 0.5, 0.25],
            "b1",
            &opts,
        )
        .to_json();
        assert!(all_nan["min"].is_null());
        assert!(all_nan["max"].is_null());
        assert!(all_nan["mean"].is_null());
        assert!(all_nan["std"].is_null());
        assert!(all_nan["median"].is_null());
        assert!(all_nan["percentile_0"].is_null());
        assert!(all_nan["percentile_50"].is_null());
        assert_eq!(all_nan["valid_pixels"].as_f64().unwrap(), 0.0);
        assert_eq!(all_nan["masked_pixels"].as_f64().unwrap(), 3.0);
        assert_eq!(all_nan["valid_percent"].as_f64().unwrap(), 0.0);

        // 2. Single-pixel raster with fractional weight.
        let single = compute_weighted_step_band_stats(&[42.25], &[0.5], "b1", &opts).to_json();
        assert_eq!(single["min"].as_f64().unwrap(), 42.25);
        assert_eq!(single["max"].as_f64().unwrap(), 42.25);
        assert_eq!(single["mean"].as_f64().unwrap(), 42.25);
        assert_eq!(single["median"].as_f64().unwrap(), 42.25);
        assert_eq!(single["std"].as_f64().unwrap(), 0.0);
        assert_eq!(single["count"].as_f64().unwrap(), 0.5);
        assert!((single["sum"].as_f64().unwrap() - 21.125).abs() < 1e-12);
        assert_eq!(single["unique"].as_f64().unwrap(), 1.0);
        assert_eq!(single["percentile_50"].as_f64().unwrap(), 42.25);

        // 3. Zero-weight pixels mixed with non-uniform weights: step quantiles follow cumulative weight.
        let weighted_opts = StatsOptions {
            percentiles: vec![10.0, 50.0, 90.0],
            ..Default::default()
        };
        let weighted = compute_weighted_step_band_stats(
            &[10.0, 20.0, 30.0, 40.0],
            &[0.0, 0.25, 0.75, 0.0],
            "b1",
            &weighted_opts,
        )
        .to_json();
        // count = 1.0, sum = 0.25*20 + 0.75*30 = 27.5, mean = 27.5
        assert!((weighted["count"].as_f64().unwrap() - 1.0).abs() < 1e-6);
        assert!((weighted["mean"].as_f64().unwrap() - 27.5).abs() < 1e-6);
        assert_eq!(weighted["percentile_10"].as_f64().unwrap(), 20.0);
        assert_eq!(weighted["percentile_50"].as_f64().unwrap(), 30.0);
        assert_eq!(weighted["percentile_90"].as_f64().unwrap(), 30.0);

        // 4. Categorical mode with explicit categories (including unseen category 99).
        let cat_opts = StatsOptions {
            categorical: true,
            categories: Some(vec![1.0, 2.0, 99.0]),
            ..Default::default()
        };
        let cat = compute_weighted_step_band_stats(
            &[2.0, 1.0, 2.0, 2.0, 3.0],
            &[1.0, 1.0, 1.0, 1.0, 1.0],
            "lc",
            &cat_opts,
        )
        .to_json();
        assert_eq!(cat["histogram"], serde_json::json!([[1, 3, 0], [1, 2, 99]]));
        assert_eq!(cat["majority"].as_f64().unwrap(), 2.0);
        assert_eq!(cat["minority"].as_f64().unwrap(), 1.0);
        assert_eq!(cat["unique"].as_f64().unwrap(), 3.0);
    }

    #[test]
    fn band_stats_acc_finalize_all_nan_single_pixel_extreme_and_categorical() {
        use super::{BandStatsAcc, BandStatsFinalize, StatsOptions, TileTransformParams};
        use cogzilla_raster::{AlignedF32Slab, BandData, SampleType};

        let opts = StatsOptions {
            percentiles: vec![0.0, 25.0, 50.0, 75.0, 100.0],
            ..Default::default()
        };

        // 1. All-NaN Floats and all-nodata HistU8 produce empty stats JSON.
        let mut nan_slab = AlignedF32Slab::filled(4, f32::NAN);
        nan_slab.as_mut_slice()[1] = f32::INFINITY;
        let mut f_acc = BandStatsAcc::for_sample_type(SampleType::Float32, 4);
        f_acc
            .push_tile_unmasked(&BandData::F32(nan_slab), 2, 2, 2, TileTransformParams::default())
            .unwrap();
        let empty_f = f_acc.finalize(&BandStatsFinalize {
            denom_pixels: 4,
            unscale: false,
            scale: 1.0,
            offset: 0.0,
            nodata_override: None,
            description: "f32",
            opts: &opts,
            dtype: None,
        });
        assert!(empty_f["min"].is_null());
        assert!(empty_f["mean"].is_null());
        assert_eq!(empty_f["valid_pixels"], 0);
        assert_eq!(empty_f["masked_pixels"], 4);

        let all_nd_u8 = BandData::U8 {
            data: vec![255u8; 4].into_boxed_slice(),
            nodata: Some(255),
        };
        let mut u8_acc = BandStatsAcc::for_sample_type(SampleType::Uint8, 4);
        u8_acc
            .push_tile_unmasked(&all_nd_u8, 2, 2, 2, TileTransformParams::default())
            .unwrap();
        let empty_u8 = u8_acc.finalize(&BandStatsFinalize {
            denom_pixels: 4,
            unscale: false,
            scale: 1.0,
            offset: 0.0,
            nodata_override: None,
            description: "u8",
            opts: &opts,
            dtype: None,
        });
        assert!(empty_u8["min"].is_null());
        assert_eq!(empty_u8["valid_pixels"], 0);

        // 2. Single-pixel Floats64 and extreme f64 values (> 1e150) keep finite mean & std.
        let single_f64 = BandStatsAcc::Floats64(vec![-7.5]).finalize(&BandStatsFinalize {
            denom_pixels: 1,
            unscale: false,
            scale: 1.0,
            offset: 0.0,
            nodata_override: None,
            description: "single",
            opts: &opts,
            dtype: None,
        });
        assert_eq!(single_f64["min"], -7.5);
        assert_eq!(single_f64["max"], -7.5);
        assert_eq!(single_f64["mean"], -7.5);
        assert_eq!(single_f64["std"], 0.0);
        assert_eq!(single_f64["unique"], 1);

        let extreme = BandStatsAcc::Floats64(vec![1e200, 3e200]).finalize(&BandStatsFinalize {
            denom_pixels: 2,
            unscale: false,
            scale: 1.0,
            offset: 0.0,
            nodata_override: None,
            description: "extreme",
            opts: &opts,
            dtype: None,
        });
        let ext_mean = extreme["mean"].as_f64().unwrap();
        let ext_std = extreme["std"].as_f64().unwrap();
        assert!(ext_mean.is_finite() && ((ext_mean - 2e200) / 2e200).abs() < 1e-12);
        assert!(ext_std.is_finite() && ((ext_std - 1e200) / 1e200).abs() < 1e-12);

        // 3. HistU8 with negative unscale, nodata_override, categorical filter, and percentiles.
        let mut h = [0u64; 256];
        h[1] = 2; // unscaled: 1 * -2 + 10 = 8
        h[2] = 5; // unscaled: 2 * -2 + 10 = 6
        h[3] = 1; // unscaled: 3 * -2 + 10 = 4
        h[9] = 4; // excluded via nodata_override = Some(9.0)
        let cat_opts = StatsOptions {
            categorical: true,
            categories: Some(vec![4.0, 6.0]),
            percentiles: vec![0.0, 50.0, 100.0],
            ..Default::default()
        };
        let cat_json = BandStatsAcc::HistU8(h).finalize(&BandStatsFinalize {
            denom_pixels: 12,
            unscale: true,
            scale: -2.0,
            offset: 10.0,
            nodata_override: Some(9.0),
            description: "neg_scale",
            opts: &cat_opts,
            dtype: None,
        });
        assert_eq!(cat_json["min"], 4.0);
        assert_eq!(cat_json["max"], 8.0);
        assert_eq!(cat_json["valid_pixels"], 8);
        assert_eq!(cat_json["masked_pixels"], 4);
        assert_eq!(cat_json["majority"], 6.0);
        assert_eq!(cat_json["minority"], 4.0);
        assert_eq!(cat_json["percentile_0"], 4.0);
        assert_eq!(cat_json["percentile_50"], 6.0);
        assert_eq!(cat_json["percentile_100"], 8.0);
        assert_eq!(cat_json["categories"]["4"], 1);
        assert_eq!(cat_json["categories"]["6"], 5);
        assert!(cat_json["categories"].get("8").is_none());

        // 4. Integer histogram collision: distinct raw values [1, 2] with tiny scale=1e-20 and
        //    offset=7 both round to 7.0f32 -> unique must be 1 and category "7" count must be 2.
        let mut h_collide = [0u64; 256];
        h_collide[1] = 1;
        h_collide[2] = 1;
        let collide_opts = StatsOptions {
            categorical: true,
            ..Default::default()
        };
        let collide_json = BandStatsAcc::HistU8(h_collide).finalize(&BandStatsFinalize {
            denom_pixels: 2,
            unscale: true,
            scale: 1e-20,
            offset: 7.0,
            nodata_override: None,
            description: "collide",
            opts: &collide_opts,
            dtype: None,
        });
        assert_eq!(collide_json["unique"], 1);
        assert_eq!(collide_json["categories"]["7"], 2);
        assert_eq!(collide_json["majority"], 7.0);
        assert_eq!(collide_json["minority"], 7.0);
        assert_eq!(collide_json["valid_pixels"], 2);
    }
}

#[cfg(test)]
mod band_stats_unit_tests {
    use std::sync::Arc;

    use cogzilla_raster::{AlignedF32Slab, BandData, SampleType};

    use super::{
        BandHistogram, BandStats, BandStatsAcc, BandStatsFinalize, StatCount, StatScalar,
        StatsOptions, TileStrideWindow, TileTransformParams, compute_f32_band_stats,
        compute_f64_band_stats, compute_weighted_step_band_stats, f32_to_sortable_u32,
        quantile_linear_type7, quantile_linear_type7_f32, sort_f32_radix, sort_f64_radix,
        sortable_u32_to_f32,
    };
    use crate::histogram::HistDtype;

    fn f32_slab(values: &[f32]) -> AlignedF32Slab {
        let mut slab = AlignedF32Slab::filled(values.len(), 0.0);
        slab.as_mut_slice().copy_from_slice(values);
        slab
    }

    fn finalize_default<'a>(denom_pixels: usize, opts: &'a StatsOptions) -> BandStatsFinalize<'a> {
        BandStatsFinalize {
            denom_pixels,
            unscale: false,
            scale: 1.0,
            offset: 0.0,
            nodata_override: None,
            description: "b1",
            opts,
            dtype: None,
        }
    }

    // -------------------------------------------------------------------------
    // Unweighted vs weighted summary statistics
    // -------------------------------------------------------------------------

    #[test]
    fn f32_unweighted_summary_statistics_match_analytical_values() {
        // Classic textbook dataset: n=8, sum=40, mean=5, var=4, std=2.
        // Sorted: [2, 4, 4, 4, 5, 5, 7, 9]; quantile_rank(8, 0.5) = 3 -> median = 4.
        let data = [7.0f32, 4.0, 2.0, 9.0, 5.0, 4.0, 5.0, 4.0];
        let stats = compute_f32_band_stats(&data, "elev", &StatsOptions::default());

        assert_eq!(stats["min"].as_f64().unwrap(), 2.0);
        assert_eq!(stats["max"].as_f64().unwrap(), 9.0);
        assert!((stats["sum"].as_f64().unwrap() - 40.0).abs() < 1e-12);
        assert!((stats["mean"].as_f64().unwrap() - 5.0).abs() < 1e-12);
        assert!((stats["std"].as_f64().unwrap() - 2.0).abs() < 1e-12);
        assert_eq!(stats["median"].as_f64().unwrap(), 4.0);
        assert_eq!(stats["majority"].as_f64().unwrap(), 4.0);
        assert_eq!(stats["minority"].as_f64().unwrap(), 2.0);
        assert_eq!(stats["unique"], 5);
        assert_eq!(stats["count"], 8);
        assert_eq!(stats["valid_pixels"], 8);
        assert_eq!(stats["masked_pixels"], 0);
        assert_eq!(stats["valid_percent"], 100.0);
        assert_eq!(stats["description"], "elev");
    }

    #[test]
    fn f64_unweighted_preserves_precision_beyond_f32_mantissa() {
        // Values above 2^24 (16_777_216) cannot be represented distinctly in f32.
        let data = [16_777_217.0f64, 16_777_218.0, 16_777_219.0];
        let stats = compute_f64_band_stats(&data, "wide", &StatsOptions::default());

        assert_eq!(stats["min"].as_f64().unwrap(), 16_777_217.0);
        assert_eq!(stats["max"].as_f64().unwrap(), 16_777_219.0);
        assert_eq!(stats["mean"].as_f64().unwrap(), 16_777_218.0);
        assert_eq!(stats["sum"].as_f64().unwrap(), 50_331_654.0);
        assert!((stats["std"].as_f64().unwrap() - (2.0f64 / 3.0).sqrt()).abs() < 1e-12);
        assert_eq!(stats["median"].as_f64().unwrap(), 16_777_218.0);
        assert_eq!(stats["unique"], 3);
    }

    #[test]
    fn weighted_step_summary_statistics_match_analytical_values() {
        // Weights [0.25, 0.25, 0.5] sum to 1.0 (exact in f32).
        // mean = 0.25*10 + 0.25*20 + 0.5*40 = 2.5 + 5 + 20 = 27.5
        // var  = 0.25*(17.5)^2 + 0.25*(7.5)^2 + 0.5*(12.5)^2
        //      = 76.5625 + 14.0625 + 78.125 = 168.75
        let values = [10.0, 20.0, 40.0];
        let coverage = [0.25f32, 0.25, 0.5];
        let stats =
            compute_weighted_step_band_stats(&values, &coverage, "w", &StatsOptions::default())
                .to_json();

        assert_eq!(stats["min"].as_f64().unwrap(), 10.0);
        assert_eq!(stats["max"].as_f64().unwrap(), 40.0);
        assert!((stats["count"].as_f64().unwrap() - 1.0).abs() < 1e-12);
        assert!((stats["sum"].as_f64().unwrap() - 27.5).abs() < 1e-12);
        assert!((stats["mean"].as_f64().unwrap() - 27.5).abs() < 1e-12);
        assert!((stats["std"].as_f64().unwrap() - 168.75f64.sqrt()).abs() < 1e-12);
        assert_eq!(stats["median"].as_f64().unwrap(), 20.0);
        assert_eq!(stats["unique"].as_f64().unwrap(), 3.0);
        assert_eq!(stats["valid_pixels"].as_f64().unwrap(), 3.0);
        assert_eq!(stats["masked_pixels"].as_f64().unwrap(), 0.0);
        assert_eq!(stats["valid_percent"].as_f64().unwrap(), 100.0);
    }

    #[test]
    fn band_stats_to_json_emits_optional_zonal_fields() {
        let mut cat_areas = serde_json::Map::new();
        cat_areas.insert("1".to_string(), serde_json::json!(250.0));
        let mut stats = BandStats::empty(
            StatCount::Float(0.0),
            None,
            &StatsOptions::default(),
            HistDtype::Float64,
        );
        stats.area = Some(Some(500.0));
        stats.length = Some(42.5);
        stats.category_areas = Some(cat_areas);
        stats.histogram = BandHistogram::NumericFloat(vec![1.5, 2.5], vec![0.0, 1.0, 2.0]);
        stats.min = Some(StatScalar::F64(0.5));

        let json = stats.to_json();
        assert_eq!(json["area"], 500.0);
        assert_eq!(json["length"], 42.5);
        assert_eq!(json["category_areas"]["1"], 250.0);
        assert_eq!(json["histogram"], serde_json::json!([[1.5, 2.5], [0.0, 1.0, 2.0]]));
        assert!(json.get("description").is_none());

        // `Some(None)` explicitly serialises `"area": null`, whereas `None` omits the key.
        stats.area = Some(None);
        assert!(stats.to_json()["area"].is_null());
        stats.area = None;
        assert!(stats.to_json().get("area").is_none());
    }

    // -------------------------------------------------------------------------
    // Percentiles
    // -------------------------------------------------------------------------

    #[test]
    fn default_percentiles_are_p2_and_p98() {
        let data: Vec<f32> = (1..=100).map(|i| i as f32).collect();
        let stats = compute_f32_band_stats(&data, "b1", &StatsOptions::default());

        // quantile_rank(100, 0.02) = 1 -> 2.0; quantile_rank(100, 0.98) = 97 -> 98.0.
        assert_eq!(stats["percentile_2"].as_f64().unwrap(), 2.0);
        assert_eq!(stats["percentile_98"].as_f64().unwrap(), 98.0);
        assert!(stats.get("percentile_50").is_none());
    }

    #[test]
    fn custom_and_fractional_percentiles_format_keys_and_clamp_bounds() {
        let data = [10.0f32, 20.0, 30.0, 40.0, 50.0];
        let opts = StatsOptions {
            percentiles: vec![-10.0, 0.0, 12.5, 50.0, 100.0, 150.0],
            ..Default::default()
        };
        let stats = compute_f32_band_stats(&data, "b1", &opts);

        assert_eq!(stats["percentile_-10"].as_f64().unwrap(), 10.0);
        assert_eq!(stats["percentile_0"].as_f64().unwrap(), 10.0);
        assert_eq!(stats["percentile_12.5"].as_f64().unwrap(), 10.0);
        assert_eq!(stats["percentile_50"].as_f64().unwrap(), 30.0);
        assert_eq!(stats["percentile_100"].as_f64().unwrap(), 50.0);
        assert_eq!(stats["percentile_150"].as_f64().unwrap(), 50.0);
    }

    #[test]
    fn single_element_percentiles_all_equal_the_element() {
        let opts = StatsOptions {
            percentiles: vec![0.0, 2.0, 50.0, 98.0, 100.0],
            ..Default::default()
        };
        let stats = compute_f32_band_stats(&[7.25f32], "b1", &opts);

        for key in [
            "percentile_0",
            "percentile_2",
            "percentile_50",
            "percentile_98",
            "percentile_100",
        ] {
            assert_eq!(stats[key].as_f64().unwrap(), 7.25, "mismatch at {key}");
        }
    }

    #[test]
    fn constant_value_percentiles_and_zero_std() {
        let data = [5.0f32; 20];
        let stats = compute_f32_band_stats(&data, "b1", &StatsOptions::default());

        assert_eq!(stats["min"].as_f64().unwrap(), 5.0);
        assert_eq!(stats["max"].as_f64().unwrap(), 5.0);
        assert_eq!(stats["mean"].as_f64().unwrap(), 5.0);
        assert_eq!(stats["median"].as_f64().unwrap(), 5.0);
        assert_eq!(stats["std"].as_f64().unwrap(), 0.0);
        assert_eq!(stats["unique"], 1);
        assert_eq!(stats["percentile_2"].as_f64().unwrap(), 5.0);
        assert_eq!(stats["percentile_98"].as_f64().unwrap(), 5.0);
    }

    #[test]
    fn weighted_step_percentiles_follow_cumulative_coverage() {
        // Exact dyadic weights -> cumulative [0.125, 0.375, 0.625, 1.0].
        let values = [100.0, 200.0, 300.0, 400.0];
        let coverage = [0.125f32, 0.25, 0.25, 0.375];
        let opts = StatsOptions {
            percentiles: vec![10.0, 12.5, 25.0, 50.0, 75.0],
            ..Default::default()
        };
        let stats = compute_weighted_step_band_stats(&values, &coverage, "w", &opts).to_json();

        assert_eq!(stats["percentile_10"].as_f64().unwrap(), 100.0);
        assert_eq!(stats["percentile_12.5"].as_f64().unwrap(), 100.0);
        assert_eq!(stats["percentile_25"].as_f64().unwrap(), 200.0);
        assert_eq!(stats["percentile_50"].as_f64().unwrap(), 300.0);
        assert_eq!(stats["percentile_75"].as_f64().unwrap(), 400.0);
    }

    #[test]
    fn quantile_linear_type7_clamps_out_of_range_probabilities() {
        let vals64 = [10.0f64, 20.0, 30.0];
        assert_eq!(quantile_linear_type7(&vals64, -0.5), 10.0);
        assert_eq!(quantile_linear_type7(&vals64, 1.5), 30.0);

        let vals32 = [10.0f32, 20.0, 30.0];
        assert_eq!(quantile_linear_type7_f32(&vals32, -0.25), 10.0);
        assert_eq!(quantile_linear_type7_f32(&vals32, 2.0), 30.0);
    }

    // -------------------------------------------------------------------------
    // Histograms
    // -------------------------------------------------------------------------

    #[test]
    fn histogram_default_auto_bins_counts_and_right_endpoint() {
        let data = [0.0f32, 1.0, 2.0, 5.0, 9.5, 10.0];
        let stats = compute_f32_band_stats(&data, "b1", &StatsOptions::default());

        let counts = stats["histogram"][0].as_array().unwrap();
        let edges = stats["histogram"][1].as_array().unwrap();
        assert_eq!(edges.len(), 11);
        assert_eq!(edges[0].as_f64().unwrap(), 0.0);
        assert_eq!(edges[10].as_f64().unwrap(), 10.0);
        assert_eq!(
            counts.iter().map(|v| v.as_u64().unwrap()).collect::<Vec<_>>(),
            vec![1, 1, 1, 0, 0, 1, 0, 0, 0, 2]
        );
    }

    #[test]
    fn histogram_explicit_bins_and_range_drops_out_of_range() {
        let data = [-5.0f32, 0.0, 1.5, 3.9, 4.0, 8.0, 12.0];
        let opts = StatsOptions {
            histogram_bins: 4,
            histogram_range: Some((0.0, 8.0)),
            ..Default::default()
        };
        let stats = compute_f32_band_stats(&data, "b1", &opts);

        assert_eq!(
            stats["histogram"],
            serde_json::json!([[2, 1, 1, 1], [0.0, 2.0, 4.0, 6.0, 8.0]])
        );
    }

    #[test]
    fn histogram_explicit_edges_ignores_range_and_uses_uneven_bins() {
        let data = [-1.0f32, 0.0, 0.5, 1.0, 4.9, 5.0, 10.0, 11.0];
        let opts = StatsOptions {
            histogram_edges: Some(vec![0.0, 1.0, 5.0, 10.0]),
            histogram_range: Some((100.0, 200.0)),
            ..Default::default()
        };
        let stats = compute_f32_band_stats(&data, "b1", &opts);

        assert_eq!(
            stats["histogram"],
            serde_json::json!([[2, 2, 2], [0.0, 1.0, 5.0, 10.0]])
        );
    }

    #[test]
    fn histogram_hist_dtype_controls_edge_precision() {
        let data = [0.0f32, 0.5, 1.0];
        let opts_f32 = StatsOptions {
            histogram_bins: 3,
            hist_dtype: Some(HistDtype::Float32),
            ..Default::default()
        };
        let opts_f64 = StatsOptions {
            histogram_bins: 3,
            hist_dtype: Some(HistDtype::Float64),
            ..Default::default()
        };
        let edges_f32: Vec<f64> = compute_f32_band_stats(&data, "b1", &opts_f32)["histogram"][1]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let edges_f64: Vec<f64> = compute_f32_band_stats(&data, "b1", &opts_f64)["histogram"][1]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();

        assert_eq!(edges_f32.len(), 4);
        assert_eq!(edges_f64.len(), 4);
        // Float32 rounds 1/3 to f32 precision; Float64 retains full f64 precision.
        assert_eq!(edges_f32[1], f64::from(1.0f32 / 3.0f32));
        assert_eq!(edges_f64[1], 1.0f64 / 3.0f64);
        assert_ne!(edges_f32[1], edges_f64[1]);
    }

    #[test]
    fn histogram_constant_values_widens_range_by_half() {
        let data = [5.0f32, 5.0, 5.0];
        let opts = StatsOptions {
            histogram_bins: 2,
            ..Default::default()
        };
        let stats = compute_f32_band_stats(&data, "b1", &opts);

        assert_eq!(
            stats["histogram"],
            serde_json::json!([[0, 3], [4.5, 5.0, 5.5]])
        );
    }

    #[test]
    fn weighted_step_histogram_supports_explicit_edges() {
        let opts = StatsOptions {
            histogram_edges: Some(vec![0.0, 10.0, 20.0]),
            ..Default::default()
        };
        let stats = compute_weighted_step_band_stats(
            &[5.0, 15.0, 20.0, 25.0],
            &[1.0, 1.0, 1.0, 1.0],
            "w",
            &opts,
        )
        .to_json();

        assert_eq!(
            stats["histogram"],
            serde_json::json!([[1, 2], [0.0, 10.0, 20.0]])
        );
    }

    // -------------------------------------------------------------------------
    // Categorical mode
    // -------------------------------------------------------------------------

    #[test]
    fn categorical_f32_unfiltered_reports_all_classes_and_histogram() {
        let data = [3.0f32, 1.0, 3.0, 2.0, 1.0, 3.0];
        let opts = StatsOptions {
            categorical: true,
            ..Default::default()
        };
        let stats = compute_f32_band_stats(&data, "lc", &opts);

        assert_eq!(stats["categories"], serde_json::json!({"1": 2, "2": 1, "3": 3}));
        assert_eq!(stats["histogram"], serde_json::json!([[2, 1, 3], [1, 2, 3]]));
        assert_eq!(stats["majority"].as_f64().unwrap(), 3.0);
        assert_eq!(stats["minority"].as_f64().unwrap(), 2.0);
        assert_eq!(stats["unique"], 3);
    }

    #[test]
    fn categorical_f32_filtered_includes_missing_zero_in_histogram_and_excludes_unlisted() {
        let data = [1.0f32, 2.0, 2.0, 3.0];
        let opts = StatsOptions {
            categorical: true,
            categories: Some(vec![2.0, 99.0]),
            ..Default::default()
        };
        let stats = compute_f32_band_stats(&data, "lc", &opts);

        assert_eq!(stats["categories"], serde_json::json!({"2": 2}));
        assert!(stats["categories"].get("1").is_none());
        assert!(stats["categories"].get("3").is_none());
        assert_eq!(stats["histogram"], serde_json::json!([[2, 0], [2, 99]]));
    }

    #[test]
    fn categorical_fractional_values_preserve_float_keys() {
        let data = [1.5f32, 2.5, 1.5];
        let opts = StatsOptions {
            categorical: true,
            ..Default::default()
        };
        let stats = compute_f32_band_stats(&data, "frac", &opts);

        assert_eq!(stats["categories"], serde_json::json!({"1.5": 2, "2.5": 1}));
        assert_eq!(
            stats["histogram"],
            serde_json::json!([[2, 1], [1.5, 2.5]])
        );
    }

    #[test]
    fn categorical_weighted_step_unfiltered_uses_sorted_observed_keys() {
        let opts = StatsOptions {
            categorical: true,
            ..Default::default()
        };
        let stats = compute_weighted_step_band_stats(&[3.0, 1.0, 3.0], &[0.5, 1.0, 0.5], "lc", &opts)
            .to_json();

        assert_eq!(stats["histogram"], serde_json::json!([[1, 2], [1, 3]]));
    }

    #[test]
    fn empty_categorical_band_stats_has_empty_categories_and_histogram() {
        let opts = StatsOptions {
            categorical: true,
            ..Default::default()
        };
        let stats = compute_f32_band_stats(&[], "lc", &opts);

        assert_eq!(stats["categories"], serde_json::json!({}));
        assert_eq!(stats["histogram"], serde_json::json!([[], []]));
        assert_eq!(stats["valid_pixels"], 0);
    }

    // -------------------------------------------------------------------------
    // Nodata / NaN / ±Inf / empty / masked edge cases
    // -------------------------------------------------------------------------

    #[test]
    fn empty_f32_and_f64_inputs_produce_null_stats() {
        let opts = StatsOptions::default();
        for stats in [
            compute_f32_band_stats(&[], "e32", &opts),
            compute_f64_band_stats(&[], "e64", &opts),
        ] {
            assert!(stats["min"].is_null());
            assert!(stats["max"].is_null());
            assert!(stats["mean"].is_null());
            assert!(stats["std"].is_null());
            assert!(stats["median"].is_null());
            assert!(stats["percentile_2"].is_null());
            assert!(stats["percentile_98"].is_null());
            assert_eq!(stats["count"], 0);
            assert_eq!(stats["sum"], 0.0);
            assert_eq!(stats["unique"], 0);
            assert_eq!(stats["valid_pixels"], 0);
            assert_eq!(stats["masked_pixels"], 0);
            assert_eq!(stats["valid_percent"], 0.0);
            assert_eq!(stats["histogram"][0].as_array().unwrap().len(), 10);
        }
    }

    #[test]
    fn empty_weighted_step_input_produces_null_stats() {
        let stats =
            compute_weighted_step_band_stats(&[], &[], "ew", &StatsOptions::default()).to_json();

        assert!(stats["min"].is_null());
        assert!(stats["mean"].is_null());
        assert_eq!(stats["valid_pixels"].as_f64().unwrap(), 0.0);
        assert_eq!(stats["masked_pixels"].as_f64().unwrap(), 0.0);
        assert_eq!(stats["valid_percent"].as_f64().unwrap(), 0.0);
    }

    #[test]
    fn non_finite_values_are_masked_and_valid_percent_is_rounded() {
        let stats32 = compute_f32_band_stats(
            &[1.0f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 3.0, 5.0],
            "b1",
            &StatsOptions::default(),
        );
        assert_eq!(stats32["valid_pixels"], 3);
        assert_eq!(stats32["masked_pixels"], 3);
        assert_eq!(stats32["valid_percent"], 50.0);
        assert_eq!(stats32["mean"].as_f64().unwrap(), 3.0);

        // 1 valid of 3 -> 33.333...% rounded to 2 decimal places.
        let stats64 = compute_f64_band_stats(
            &[10.0f64, f64::NAN, f64::INFINITY],
            "b1",
            &StatsOptions::default(),
        );
        assert_eq!(stats64["valid_pixels"], 1);
        assert_eq!(stats64["masked_pixels"], 2);
        assert_eq!(stats64["valid_percent"], 33.33);
        assert_eq!(stats64["mean"].as_f64().unwrap(), 10.0);
    }

    #[test]
    fn nodata_override_nan_does_not_mask_finite_values() {
        let band = BandData::F32(f32_slab(&[1.0, 2.0, 3.0, 4.0]));
        let mut acc = BandStatsAcc::for_sample_type(SampleType::Float32, 4);
        acc.push_tile_unmasked(
            &band,
            2,
            2,
            2,
            TileTransformParams {
                nodata_override: Some(f64::NAN),
                ..Default::default()
            },
        )
        .unwrap();
        let opts = StatsOptions::default();
        let stats = acc.finalize(&finalize_default(4, &opts));

        assert_eq!(stats["valid_pixels"], 4);
        assert_eq!(stats["masked_pixels"], 0);
        assert_eq!(stats["mean"].as_f64().unwrap(), 2.5);
    }

    #[test]
    fn hist_u8_nodata_override_ignores_fractional_and_out_of_range_values() {
        let opts = StatsOptions::default();
        for nd in [Some(5.5), Some(-1.0), Some(300.0), Some(f64::NAN)] {
            let mut h = [0u64; 256];
            h[5] = 2;
            h[10] = 3;
            let stats = BandStatsAcc::HistU8(h).finalize(&BandStatsFinalize {
                nodata_override: nd,
                ..finalize_default(5, &opts)
            });
            assert_eq!(stats["valid_pixels"], 5, "unexpected mask for nd={nd:?}");
        }

        let mut h = [0u64; 256];
        h[5] = 2;
        h[10] = 3;
        let masked = BandStatsAcc::HistU8(h).finalize(&BandStatsFinalize {
            nodata_override: Some(5.0),
            ..finalize_default(5, &opts)
        });
        assert_eq!(masked["valid_pixels"], 3);
        assert_eq!(masked["masked_pixels"], 2);
        assert_eq!(masked["min"].as_f64().unwrap(), 10.0);
    }

    // -------------------------------------------------------------------------
    // Typed fast paths, unscale, tile push modes, and radix sort
    // -------------------------------------------------------------------------

    #[test]
    fn for_sample_type_selects_expected_accumulator_variant() {
        assert!(matches!(
            BandStatsAcc::for_sample_type(SampleType::Uint1, 4),
            BandStatsAcc::HistU8(_)
        ));
        assert!(matches!(
            BandStatsAcc::for_sample_type(SampleType::Uint4, 4),
            BandStatsAcc::HistU8(_)
        ));
        assert!(matches!(
            BandStatsAcc::for_sample_type(SampleType::Uint8, 4),
            BandStatsAcc::HistU8(_)
        ));
        assert!(matches!(
            BandStatsAcc::for_sample_type(SampleType::Uint12, 4),
            BandStatsAcc::HistU16(ref h) if h.len() == 65_536
        ));
        assert!(matches!(
            BandStatsAcc::for_sample_type(SampleType::Uint16, 4),
            BandStatsAcc::HistU16(ref h) if h.len() == 65_536
        ));
        assert!(matches!(
            BandStatsAcc::for_sample_type(SampleType::Int16, 4),
            BandStatsAcc::Floats(_)
        ));
        assert!(matches!(
            BandStatsAcc::for_sample_type(SampleType::Float32, 4),
            BandStatsAcc::Floats(_)
        ));
        assert!(matches!(
            BandStatsAcc::for_sample_type(SampleType::Int32, 4),
            BandStatsAcc::Floats64(_)
        ));
        assert!(matches!(
            BandStatsAcc::for_sample_type(SampleType::Uint32, 4),
            BandStatsAcc::Floats64(_)
        ));
        assert!(matches!(
            BandStatsAcc::for_sample_type(SampleType::Float64, 4),
            BandStatsAcc::Floats64(_)
        ));
    }

    #[test]
    fn push_tile_unmasked_u8_respects_row_stride_and_nodata() {
        // 4x2 tile, reading only the left 2x2 sub-window; columns 2..4 hold sentinel 200.
        let band = BandData::U8 {
            data: vec![10, 0, 200, 200, 30, 50, 200, 200].into_boxed_slice(),
            nodata: Some(0),
        };
        let mut acc = BandStatsAcc::for_sample_type(SampleType::Uint8, 4);
        acc.push_tile_unmasked(&band, 4, 2, 2, TileTransformParams::default())
            .unwrap();
        let opts = StatsOptions::default();
        let stats = acc.finalize(&finalize_default(4, &opts));

        assert_eq!(stats["valid_pixels"], 3);
        assert_eq!(stats["masked_pixels"], 1);
        assert_eq!(stats["min"].as_f64().unwrap(), 10.0);
        assert_eq!(stats["max"].as_f64().unwrap(), 50.0);
        assert_eq!(stats["mean"].as_f64().unwrap(), 30.0);
    }

    #[test]
    fn push_tile_unmasked_rgb_u8_channel_selects_target_channel() {
        // 2x2 interleaved RGB; green channel is [10, 255 (nodata), 30, 50].
        let rgb: Arc<[u8]> = Arc::from([
            1, 10, 2, // (0,0)
            3, 255, 4, // (1,0)
            5, 30, 6, // (0,1)
            7, 50, 8, // (1,1)
        ]);
        let band = BandData::RgbU8Channel {
            rgb,
            channel: 1,
            nodata: Some(255),
        };
        let mut acc = BandStatsAcc::for_sample_type(SampleType::Uint8, 4);
        acc.push_tile_unmasked(&band, 2, 2, 2, TileTransformParams::default())
            .unwrap();
        let opts = StatsOptions::default();
        let stats = acc.finalize(&finalize_default(4, &opts));

        assert_eq!(stats["valid_pixels"], 3);
        assert_eq!(stats["masked_pixels"], 1);
        assert_eq!(stats["min"].as_f64().unwrap(), 10.0);
        assert_eq!(stats["max"].as_f64().unwrap(), 50.0);
        assert_eq!(stats["mean"].as_f64().unwrap(), 30.0);
    }

    #[test]
    fn push_tile_unmasked_u16_fast_path_above_u8_range() {
        let band = BandData::U16 {
            data: vec![1000, 2000, 3000, 65535].into_boxed_slice(),
            nodata: Some(65535),
        };
        let mut acc = BandStatsAcc::for_sample_type(SampleType::Uint16, 4);
        acc.push_tile_unmasked(&band, 2, 2, 2, TileTransformParams::default())
            .unwrap();
        let opts = StatsOptions::default();
        let stats = acc.finalize(&finalize_default(4, &opts));

        assert_eq!(stats["valid_pixels"], 3);
        assert_eq!(stats["masked_pixels"], 1);
        assert_eq!(stats["min"].as_f64().unwrap(), 1000.0);
        assert_eq!(stats["max"].as_f64().unwrap(), 3000.0);
        assert_eq!(stats["mean"].as_f64().unwrap(), 2000.0);
    }

    #[test]
    fn push_tile_unmasked_f32_applies_unscale_and_nodata_override() {
        let band = BandData::F32(f32_slab(&[10.0, 20.0, -9999.0, 30.0]));
        let mut acc = BandStatsAcc::for_sample_type(SampleType::Float32, 4);
        acc.push_tile_unmasked(
            &band,
            2,
            2,
            2,
            TileTransformParams {
                unscale: true,
                scale: 0.5,
                offset: 5.0,
                nodata_override: Some(-9999.0),
            },
        )
        .unwrap();
        let opts = StatsOptions::default();
        let stats = acc.finalize(&finalize_default(4, &opts));

        // Unscaled valid pixels: [10*0.5+5=10, 20*0.5+5=15, 30*0.5+5=20].
        assert_eq!(stats["valid_pixels"], 3);
        assert_eq!(stats["masked_pixels"], 1);
        assert_eq!(stats["min"].as_f64().unwrap(), 10.0);
        assert_eq!(stats["max"].as_f64().unwrap(), 20.0);
        assert_eq!(stats["mean"].as_f64().unwrap(), 15.0);
    }

    #[test]
    fn push_tile_unmasked_i64_with_valid_mask_and_unscale() {
        let band = BandData::I64 {
            data: vec![-10, 20, 30, 40].into_boxed_slice(),
            nodata: Some(-10),
            valid: Some(vec![1, 1, 0, 1].into_boxed_slice()),
        };
        let mut acc = BandStatsAcc::for_sample_type(SampleType::Int64, 4);
        acc.push_tile_unmasked(
            &band,
            2,
            2,
            2,
            TileTransformParams {
                unscale: true,
                scale: 2.0,
                offset: 1.0,
                nodata_override: None,
            },
        )
        .unwrap();
        let opts = StatsOptions::default();
        let stats = acc.finalize(&finalize_default(4, &opts));

        // Valid non-nodata values: 20 -> 41, 40 -> 81.
        assert_eq!(stats["valid_pixels"], 2);
        assert_eq!(stats["masked_pixels"], 2);
        assert_eq!(stats["min"].as_f64().unwrap(), 41.0);
        assert_eq!(stats["max"].as_f64().unwrap(), 81.0);
        assert_eq!(stats["mean"].as_f64().unwrap(), 61.0);
    }

    #[test]
    fn push_tile_masked_u16_respects_mask_bits_and_nodata() {
        // 3x2 tile, reading 2x2 sub-window; mask selects (0,0)=100, (0,1)=999(nodata), (1,1)=300.
        let band = BandData::U16 {
            data: vec![100, 200, 999, 999, 300, 999].into_boxed_slice(),
            nodata: Some(999),
        };
        let mut acc = BandStatsAcc::for_sample_type(SampleType::Uint16, 4);
        acc.push_tile_masked(&band, 3, 2, 2, &[1, 0, 1, 1], TileTransformParams::default())
            .unwrap();
        let opts = StatsOptions::default();
        let stats = acc.finalize(&finalize_default(4, &opts));

        assert_eq!(stats["valid_pixels"], 2);
        assert_eq!(stats["min"].as_f64().unwrap(), 100.0);
        assert_eq!(stats["max"].as_f64().unwrap(), 300.0);
        assert_eq!(stats["mean"].as_f64().unwrap(), 200.0);
    }

    #[test]
    fn push_tile_strided_with_unmasked_and_masked_sampling() {
        // 4x4 grid with values 0..16.
        let vals: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let band = BandData::F32(f32_slab(&vals));
        let win = TileStrideWindow {
            tile_width: 4,
            x_max: 4,
            y_max: 4,
            lx0: 1,
            ly0: 0,
            step: 2,
        };

        // Unmasked visits (1,0)=1, (3,0)=3, (1,2)=9, (3,2)=11.
        let mut acc_unmasked = BandStatsAcc::Floats(Vec::new());
        acc_unmasked
            .push_tile_strided_with(&band, win, None, TileTransformParams::default())
            .unwrap();
        assert!(
            matches!(acc_unmasked, BandStatsAcc::Floats(ref v) if v == &[1.0, 3.0, 9.0, 11.0])
        );

        // Masked keeps only (1,0)=1 and (1,2)=9.
        let mut acc_masked = BandStatsAcc::Floats(Vec::new());
        acc_masked
            .push_tile_strided_with(&band, win, Some(&[1, 0, 1, 0]), TileTransformParams::default())
            .unwrap();
        assert!(matches!(acc_masked, BandStatsAcc::Floats(ref v) if v == &[1.0, 9.0]));
    }

    #[test]
    fn push_tile_coords_samples_explicit_coordinates_with_unscale() {
        // 3x3 grid: row 0=[0,1,2], row 1=[3,4,5], row 2=[6,7,8].
        let band = BandData::F64((0..9).map(|i| i as f64).collect::<Vec<_>>().into_boxed_slice());
        let mut acc = BandStatsAcc::Floats64(Vec::new());
        acc.push_tile_coords(
            &band,
            3,
            &[0, 2],
            &[1, 2],
            TileTransformParams {
                unscale: true,
                scale: 10.0,
                offset: -1.0,
                nodata_override: None,
            },
        )
        .unwrap();

        // Visits (0,1)=3, (2,1)=5, (0,2)=6, (2,2)=8 -> unscaled [29, 49, 59, 79].
        assert!(
            matches!(acc, BandStatsAcc::Floats64(ref v) if v == &[29.0, 49.0, 59.0, 79.0])
        );
    }

    #[test]
    fn hist_u16_finalize_positive_unscale_transforms_stats() {
        let mut h = vec![0u64; 65_536];
        h[100] = 1;
        h[200] = 1;
        h[300] = 1;
        let opts = StatsOptions::default();
        let stats = BandStatsAcc::HistU16(h).finalize(&BandStatsFinalize {
            unscale: true,
            scale: 0.01,
            offset: -1.0,
            ..finalize_default(3, &opts)
        });

        // Raw [100, 200, 300] * 0.01 - 1.0 = [0.0, 1.0, 2.0].
        assert!((stats["min"].as_f64().unwrap() - 0.0).abs() < 1e-6);
        assert!((stats["max"].as_f64().unwrap() - 2.0).abs() < 1e-6);
        assert!((stats["mean"].as_f64().unwrap() - 1.0).abs() < 1e-6);
        assert!((stats["median"].as_f64().unwrap() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn sort_f32_radix_large_mixed_sign_matches_total_cmp() {
        // >= 512 elements exercises the 3-pass LSD radix sort path.
        let mut data: Vec<f32> = (0i32..600)
            .map(|i| {
                let signed = (i * 37 % 600) - 300;
                (signed as f32) * 0.125
            })
            .collect();
        data[0] = -0.0;
        data[1] = 0.0;
        data[2] = -f32::MIN_POSITIVE;
        data[3] = f32::MIN_POSITIVE;
        data[4] = -1e20;
        data[5] = 1e20;

        let mut expected = data.clone();
        expected.sort_by(f32::total_cmp);
        sort_f32_radix(&mut data);

        for (a, b) in data.iter().zip(expected.iter()) {
            assert_eq!(a, b);
        }
    }

    #[test]
    fn sort_f64_radix_large_mixed_sign_matches_total_cmp() {
        // >= 512 elements exercises the 6-pass LSD radix sort path.
        let mut data: Vec<f64> = (0..600)
            .map(|i| {
                let signed = (i as i64 * 73 % 600) - 300;
                (signed as f64) * 0.0625
            })
            .collect();
        data[0] = -0.0;
        data[1] = 0.0;
        data[2] = -f64::MIN_POSITIVE;
        data[3] = f64::MIN_POSITIVE;
        data[4] = -1e100;
        data[5] = 1e100;

        let mut expected = data.clone();
        expected.sort_by(f64::total_cmp);
        sort_f64_radix(&mut data);

        for (a, b) in data.iter().zip(expected.iter()) {
            assert_eq!(a, b);
        }
    }

    #[test]
    fn f32_sortable_u32_round_trips_and_preserves_order() {
        let ascending = [
            -1e30f32,
            -1.0,
            -f32::MIN_POSITIVE,
            0.0,
            f32::MIN_POSITIVE,
            1.0,
            1e30,
        ];
        let keys: Vec<u32> = ascending.iter().map(|&v| f32_to_sortable_u32(v)).collect();
        for w in keys.windows(2) {
            assert!(w[0] < w[1], "keys not strictly increasing: {:?}", w);
        }
        for (&v, &k) in ascending.iter().zip(&keys) {
            assert_eq!(sortable_u32_to_f32(k), v);
        }
    }

    #[test]
    fn finalize_sorted_handles_constant_256_block_fast_path() {
        // 260 copies of 10.0 and 40 copies of 20.0 (300 total) exercises the 256-element
        // constant-run fast path in `finalize_sorted`.
        let mut data = vec![10.0f32; 260];
        data.extend(std::iter::repeat_n(20.0f32, 40));
        let stats = compute_f32_band_stats(&data, "block", &StatsOptions::default());

        assert_eq!(stats["min"].as_f64().unwrap(), 10.0);
        assert_eq!(stats["max"].as_f64().unwrap(), 20.0);
        assert_eq!(stats["sum"].as_f64().unwrap(), 3400.0);
        assert!((stats["mean"].as_f64().unwrap() - (3400.0 / 300.0)).abs() < 1e-12);
        assert_eq!(stats["unique"], 2);
        assert_eq!(stats["majority"].as_f64().unwrap(), 10.0);
        assert_eq!(stats["minority"].as_f64().unwrap(), 20.0);
        assert_eq!(stats["valid_pixels"], 300);
    }
}
