use cogzilla_codec::{BandData, DecodedBand};
use cogzilla_proj::PlanOrigin;

#[inline(always)]
fn is_wide(data: &BandData) -> bool {
    matches!(
        data,
        BandData::F64(_)
            | BandData::I64 { .. }
            | BandData::U64 { .. }
            | BandData::ComplexF64 { .. }
    )
}

/// Every sample is present and finite, going by the block's stats: `no_nodata` alone still allows
/// infinities. Decoders clamp float64 extremes to `±f32::MAX`, so there that bound may stand for one.
fn block_all_finite(b: &DecodedBand) -> bool {
    let clamped = matches!(b.data, BandData::F64(_));
    let finite = |v: f32| v.is_finite() && !(clamped && v.abs() == f32::MAX);
    b.stats.no_nodata && finite(b.stats.min) && finite(b.stats.max)
}

// Test integer overrides before even converting to f64. Without scaling, cast
// directly to the destination to avoid double rounding at f32 midpoints.
// Outline on wasm32 to avoid duplicating the wide-dtype branches at every caller.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn native_sample<F: CopyFloat>(
    data: &BandData,
    idx: usize,
    nd: Option<cogzilla_raster::ScalarValue>,
    scale: Option<(f64, f64)>,
) -> F {
    let v = match data {
        BandData::I64 { .. } => {
            let Some(v) = data.get_i64(idx) else {
                return F::NAN;
            };
            if nd.and_then(cogzilla_raster::ScalarValue::exact_i64) == Some(v) {
                return F::NAN;
            }
            if let Some((s, o)) = scale {
                return F::from_f64(cogzilla_raster::unpack_int_f64(i128::from(v), s, o));
            }
            return F::from_i64(v);
        }
        BandData::U64 { .. } => {
            let Some(v) = data.get_u64(idx) else {
                return F::NAN;
            };
            if nd.and_then(cogzilla_raster::ScalarValue::exact_u64) == Some(v) {
                return F::NAN;
            }
            if let Some((s, o)) = scale {
                return F::from_f64(cogzilla_raster::unpack_int_f64(i128::from(v), s, o));
            }
            return F::from_u64(v);
        }
        _ => {
            let v = data.get_f64(idx);
            if nd.map(cogzilla_raster::ScalarValue::as_f64) == Some(v) {
                return F::NAN;
            }
            v
        }
    };
    F::from_f64(apply_float_transform(v, None, scale, false))
}

#[inline(always)]
pub(crate) fn transform_wide(
    v: f64,
    nd: Option<cogzilla_raster::ScalarValue>,
    scale: Option<(f64, f64)>,
) -> f32 {
    apply_float_transform(
        v,
        nd.map(cogzilla_raster::ScalarValue::as_f64),
        scale,
        false,
    ) as f32
}

#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub(crate) fn sample_at(
    data: &BandData,
    idx: usize,
    nd: Option<cogzilla_raster::ScalarValue>,
    scale: Option<(f64, f64)>,
) -> f32 {
    if is_wide(data) {
        native_sample(data, idx, nd, scale)
    } else {
        apply_float_transform(
            data.get_f32(idx),
            nd.map(cogzilla_raster::ScalarValue::as_f64),
            scale,
            false,
        )
    }
}

/// Validation error returned by [`BandSource::try_new`] when a block grid or
/// [`DecodedBand`] violates the layout invariants required for sound unchecked sampling.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BandSourceError {
    #[error("tile dimensions must be non-zero (got {tile_w}x{tile_h})")]
    ZeroTileDimensions { tile_w: u32, tile_h: u32 },
    #[error("grid_w * grid_h overflows ({grid_w} * {grid_h})")]
    GridOverflow { grid_w: u32, grid_h: u32 },
    #[error("blocks.len() ({actual}) != grid_w * grid_h ({grid_w} * {grid_h} = {expected})")]
    BlockCountMismatch {
        actual: usize,
        grid_w: u32,
        grid_h: u32,
        expected: usize,
    },
    #[error(
        "block {index} dimensions ({width}x{height}) exceed tile dimensions ({tile_w}x{tile_h})"
    )]
    BlockDimensionsExceedTile {
        index: usize,
        width: u32,
        height: u32,
        tile_w: u32,
        tile_h: u32,
    },
    #[error(
        "block {index} required buffer length overflows ({width}x{height} with stride {tile_w})"
    )]
    BlockSizeOverflow {
        index: usize,
        width: u32,
        height: u32,
        tile_w: u32,
    },
    #[error("block {index} has invalid RGB channel index {channel} (expected < 3)")]
    InvalidRgbChannel { index: usize, channel: u8 },
    #[error(
        "block {index} backing buffer too short: len {actual} < required {required} ({width}x{height} with stride {tile_w})"
    )]
    BlockBufferTooShort {
        index: usize,
        actual: usize,
        required: usize,
        width: u32,
        height: u32,
        tile_w: u32,
    },
}

/// Lightweight view over the small rectangular grid of decoded COG blocks (`tx0..=tx1`, `ty0..=ty1`)
/// needed to render a single output XYZ tile for one band.
///
/// # Soundness invariants (enforced once at construction in [`BandSource::try_new`])
/// - `tile_w > 0` and `tile_h > 0`.
/// - `blocks.len() == (grid_w as usize) * (grid_h as usize)` (without `u32` or `usize` overflow).
/// - For every `Some(blk)` in `blocks`:
///   - `blk.width <= tile_w` and `blk.height <= tile_h`.
///   - If `blk.width > 0 && blk.height > 0`, every backing buffer in `blk.data` has at least
///     `(blk.height - 1) * tile_w + blk.width` accessible samples (which is also `>= blk.width * blk.height`),
///     and `RgbU8Channel` has `channel < 3` with `rgb.len() / 3 >= required`.
pub struct BandSource<'a> {
    /// Stable identity of this immutable block grid, even after its address is reused.
    pub(crate) grid_id: u64,
    x_topology: cogzilla_raster::AxisTopology,
    org_x: i32,
    org_y: i32,
    x_limits: [f32; 2],
    y_limits: [f32; 2],
    ifd_w: i32,
    ifd_h: i32,
    tile_w: u32,
    tile_h: u32,
    tx0: u32,
    ty0: u32,
    grid_w: u32,
    grid_h: u32,
    /// `grid_w * grid_h` entries; `None` represents a sparse unwritten all-nodata block.
    blocks: &'a [Option<&'a DecodedBand>],
    all_nodata: bool,
    /// Every block is present and nodata-free, with no runtime nodata override.
    no_nodata: bool,
    /// Every block is present and holds only finite samples.
    all_finite: bool,
    /// Clean taps with enough f32 headroom to interpolate before applying the affine.
    clean_interpolation: bool,
    is_complex: bool,
    /// Optional runtime nodata override; when `Some(nd)`, values equal to `nd` become `NaN`.
    /// Stored as [`cogzilla_raster::ScalarValue`] so 64-bit integer overrides above `2^53` match
    /// exact pixels without `f64` narrowing (#3321).
    nodata_override: Option<cogzilla_raster::ScalarValue>,
    /// Single authoritative GDAL/CF `scale`/`offset` (`v * scale + offset`) stored in `f64`
    /// so scalar and complex `f64` paths preserve full double precision.
    scale_offset: Option<(f64, f64)>,
    /// Fast path when tile_w/tile_h are powers of two (e.g. 256 or 512).
    shift_x: Option<u32>,
    mask_x: u32,
    shift_y: Option<u32>,
    mask_y: u32,
}

impl std::fmt::Debug for BandSource<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BandSource")
            .field("origin", &self.origin())
            .field("ifd_w", &self.ifd_w)
            .field("ifd_h", &self.ifd_h)
            .field("tile_w", &self.tile_w)
            .field("tile_h", &self.tile_h)
            .field("tx0", &self.tx0)
            .field("ty0", &self.ty0)
            .field("grid_w", &self.grid_w)
            .field("grid_h", &self.grid_h)
            .field("all_nodata", &self.all_nodata)
            .field("no_nodata", &self.no_nodata())
            .field("is_complex", &self.is_complex)
            .finish_non_exhaustive()
    }
}

impl<'a> BandSource<'a> {
    /// Fallibly construct a [`BandSource`], validating the block grid and every present
    /// [`DecodedBand`]'s dimensions and backing buffer length up front (zero per-pixel cost).
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        ifd_w: u32,
        ifd_h: u32,
        tile_w: u32,
        tile_h: u32,
        tx0: u32,
        ty0: u32,
        grid_w: u32,
        grid_h: u32,
        blocks: &'a [Option<&'a DecodedBand>],
    ) -> Result<Self, BandSourceError> {
        if tile_w == 0 || tile_h == 0 {
            return Err(BandSourceError::ZeroTileDimensions { tile_w, tile_h });
        }
        let expected_blocks = grid_w
            .checked_mul(grid_h)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or(BandSourceError::GridOverflow { grid_w, grid_h })?;
        if blocks.len() != expected_blocks {
            return Err(BandSourceError::BlockCountMismatch {
                actual: blocks.len(),
                grid_w,
                grid_h,
                expected: expected_blocks,
            });
        }
        let mut all_nodata = true;
        let mut no_nodata = true;
        let mut all_finite = true;
        let mut is_complex = false;
        for (index, blk) in blocks.iter().enumerate() {
            match blk {
                Some(b) => {
                    if b.width > tile_w || b.height > tile_h {
                        return Err(BandSourceError::BlockDimensionsExceedTile {
                            index,
                            width: b.width,
                            height: b.height,
                            tile_w,
                            tile_h,
                        });
                    }
                    let required = if b.width > 0 && b.height > 0 {
                        let stride = usize::try_from(tile_w).map_err(|_| {
                            BandSourceError::BlockSizeOverflow {
                                index,
                                width: b.width,
                                height: b.height,
                                tile_w,
                            }
                        })?;
                        let w = usize::try_from(b.width).map_err(|_| {
                            BandSourceError::BlockSizeOverflow {
                                index,
                                width: b.width,
                                height: b.height,
                                tile_w,
                            }
                        })?;
                        let h = usize::try_from(b.height).map_err(|_| {
                            BandSourceError::BlockSizeOverflow {
                                index,
                                width: b.width,
                                height: b.height,
                                tile_w,
                            }
                        })?;
                        (h - 1)
                            .checked_mul(stride)
                            .and_then(|rows| rows.checked_add(w))
                            .ok_or(BandSourceError::BlockSizeOverflow {
                                index,
                                width: b.width,
                                height: b.height,
                                tile_w,
                            })?
                    } else {
                        0
                    };
                    let actual = match &b.data {
                        cogzilla_codec::BandData::F32(s) => s.len(),
                        cogzilla_codec::BandData::F64(s) => s.len(),
                        cogzilla_codec::BandData::I64 { data, valid, .. } => valid
                            .as_ref()
                            .map_or(data.len(), |v| data.len().min(v.len())),
                        cogzilla_codec::BandData::U64 { data, valid, .. } => valid
                            .as_ref()
                            .map_or(data.len(), |v| data.len().min(v.len())),
                        cogzilla_codec::BandData::U16 { data, .. } => data.len(),
                        cogzilla_codec::BandData::U8 { data, .. } => data.len(),
                        cogzilla_codec::BandData::RgbU8Channel { rgb, channel, .. } => {
                            if *channel >= 3 {
                                return Err(BandSourceError::InvalidRgbChannel {
                                    index,
                                    channel: *channel,
                                });
                            }
                            rgb.len() / 3
                        }
                        cogzilla_codec::BandData::ComplexF32 { re, im } => re.len().min(im.len()),
                        cogzilla_codec::BandData::ComplexF64 { re, im } => re.len().min(im.len()),
                    };
                    if actual < required {
                        return Err(BandSourceError::BlockBufferTooShort {
                            index,
                            actual,
                            required,
                            width: b.width,
                            height: b.height,
                            tile_w,
                        });
                    }
                    if !b.stats.all_nodata {
                        all_nodata = false;
                    }
                    if !b.stats.no_nodata {
                        no_nodata = false;
                    }
                    if !block_all_finite(b) {
                        all_finite = false;
                    }
                    if b.data.is_complex() {
                        is_complex = true;
                    }
                }
                None => {
                    no_nodata = false;
                    all_finite = false;
                }
            }
        }
        static NEXT_GRID_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        Ok(Self {
            x_topology: cogzilla_raster::AxisTopology::Bounded,
            grid_id: NEXT_GRID_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            org_x: 0,
            org_y: 0,
            x_limits: Self::limits(ifd_w as i32, 0),
            y_limits: Self::limits(ifd_h as i32, 0),
            ifd_w: ifd_w as i32,
            ifd_h: ifd_h as i32,
            tile_w,
            tile_h,
            tx0,
            ty0,
            grid_w,
            grid_h,
            blocks,
            all_nodata,
            no_nodata,
            all_finite,
            clean_interpolation: no_nodata,
            is_complex,
            nodata_override: None,
            scale_offset: None,
            shift_x: tile_w.is_power_of_two().then(|| tile_w.trailing_zeros()),
            mask_x: tile_w.wrapping_sub(1),
            shift_y: tile_h.is_power_of_two().then(|| tile_h.trailing_zeros()),
            mask_y: tile_h.wrapping_sub(1),
        })
    }

    /// Construct a [`BandSource`], panicking if any block or grid invariant is violated.
    ///
    /// Prefer [`BandSource::try_new`] when constructing from untrusted or externally-supplied
    /// [`DecodedBand`] blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ifd_w: u32,
        ifd_h: u32,
        tile_w: u32,
        tile_h: u32,
        tx0: u32,
        ty0: u32,
        grid_w: u32,
        grid_h: u32,
        blocks: &'a [Option<&'a DecodedBand>],
    ) -> Self {
        match Self::try_new(
            ifd_w, ifd_h, tile_w, tile_h, tx0, ty0, grid_w, grid_h, blocks,
        ) {
            Ok(src) => src,
            Err(err) => panic!("BandSource::new: {err}"),
        }
    }

    #[inline(always)]
    pub fn with_nodata_override(self, nodata: Option<f64>) -> Self {
        self.with_nodata_scalar(nodata.map(cogzilla_raster::ScalarValue::F64))
    }

    /// Set an exact [`cogzilla_raster::ScalarValue`] runtime nodata override so `Int64`/`UInt64`
    /// overrides above `2^53` (including `u64::MAX`) match exact pixels without `f64` rounding (#3321).
    #[inline(always)]
    pub fn with_nodata_scalar(mut self, nodata: Option<cogzilla_raster::ScalarValue>) -> Self {
        if let Some(nd) = nodata
            && !matches!(nd, cogzilla_raster::ScalarValue::F64(f) if f.is_nan())
        {
            self.nodata_override = Some(nd);
            self.no_nodata = false;
            self.clean_interpolation = false;
        }
        self
    }

    #[inline(always)]
    pub fn with_scale_offset(self, scale: f32, offset: f32) -> Self {
        self.with_scale_offset_f64(scale.into(), offset.into())
    }

    /// Set double-precision `scale`/`offset` coefficients (`v * scale + offset`), preserving
    /// full `f64` precision in [`Self::sample_f64_checked`] and [`Self::sample_complex_f64_checked`]
    /// and narrowing only the transformed value for `f32` output.
    #[inline(always)]
    pub fn with_scale_offset_f64(mut self, scale: f64, offset: f64) -> Self {
        if scale != 1.0 || offset != 0.0 {
            self.scale_offset = Some((scale, offset));
            let (sc, off) = (scale, offset);

            // Negative kernel lobes can overshoot. Bound both raw and transformed
            // absolute sums (including intermediate products) before deferring scale.
            let limit = f64::from(f32::MAX) / 16.0;
            self.clean_interpolation = self.no_nodata()
                && self.blocks.iter().flatten().all(|b| {
                    // Wide samples must be scaled before narrowing each tap.
                    if is_wide(&b.data) {
                        return false;
                    }
                    let (lo, hi) = (f64::from(b.stats.min), f64::from(b.stats.max));
                    let peak = lo.abs().max(hi.abs());
                    let scaled_peak = peak * sc.abs();
                    // If the offset cancels nearly the entire signal, interpolation
                    // in raw units would discard significant bits of the result.
                    let output_peak = (lo * sc + off).abs().max((hi * sc + off).abs());
                    lo.is_finite()
                        && hi.is_finite()
                        && peak <= limit
                        && scaled_peak + off.abs() <= limit
                        && scaled_peak <= 16.0 * output_peak
                });
        }
        self
    }

    #[inline(always)]
    pub fn without_scale_offset(mut self) -> Self {
        self.scale_offset = None;
        self.clean_interpolation = self.no_nodata();
        self
    }

    #[inline(always)]
    pub fn periodic_x(&self) -> bool {
        self.x_topology.unique_samples().is_some()
    }
    pub fn x_topology(&self) -> cogzilla_raster::AxisTopology {
        self.x_topology
    }

    /// Configure horizontal connectivity for checked sampling. A duplicate
    /// closing column is outside the logical raster width.
    pub fn with_x_topology(mut self, topology: cogzilla_raster::AxisTopology) -> Self {
        if let Some(n) = topology.unique_samples()
            && self.ifd_w > 0
            && n <= self.ifd_w as usize
        {
            self.ifd_w = n as i32;
            self.x_topology = topology;
        }
        self
    }

    #[inline(always)]
    fn sample_column(&self, col: i32) -> i32 {
        if self.periodic_x() && (col as u32) >= self.ifd_w as u32 {
            col.rem_euclid(self.ifd_w)
        } else {
            col
        }
    }

    #[inline]
    pub fn ifd_w(&self) -> i32 {
        self.ifd_w
    }

    #[inline(always)]
    pub fn ifd_h(&self) -> i32 {
        self.ifd_h
    }

    #[inline(always)]
    pub fn tile_w(&self) -> u32 {
        self.tile_w
    }

    #[inline(always)]
    pub fn tile_h(&self) -> u32 {
        self.tile_h
    }

    #[inline(always)]
    pub fn tx0(&self) -> u32 {
        self.tx0
    }

    #[inline(always)]
    pub fn ty0(&self) -> u32 {
        self.ty0
    }

    #[inline(always)]
    pub fn grid_w(&self) -> u32 {
        self.grid_w
    }

    #[inline(always)]
    pub fn grid_h(&self) -> u32 {
        self.grid_h
    }

    #[inline(always)]
    pub fn blocks(&self) -> &'a [Option<&'a DecodedBand>] {
        self.blocks
    }

    #[inline(always)]
    pub fn all_nodata(&self) -> bool {
        self.all_nodata
    }

    /// Every loaded block is present and reports no nodata, and there is no override.
    /// Independent of scale and offset. Infinities are allowed: this selects the sampling
    /// arithmetic, and an opaque image needs [`Self::all_finite`] too.
    #[inline(always)]
    pub fn no_nodata(&self) -> bool {
        self.no_nodata
    }

    /// Every loaded block is present and holds only finite samples, before any nodata override.
    #[inline(always)]
    pub fn all_finite(&self) -> bool {
        self.all_finite
    }

    #[inline(always)]
    pub(crate) fn is_unscaled_no_nodata(&self) -> bool {
        self.no_nodata() && self.scale_offset.is_none()
    }

    #[inline(always)]
    pub(crate) fn clean_interpolation(&self) -> bool {
        self.clean_interpolation
    }

    #[inline(always)]
    pub(crate) fn scale_interpolated(&self, value: f32) -> f32 {
        self.scale_offset
            .map_or(value, |(sc, off)| (f64::from(value) * sc + off) as f32)
    }

    #[inline(always)]
    pub fn nodata_override(&self) -> Option<f64> {
        self.nodata_override
            .map(cogzilla_raster::ScalarValue::as_f64)
    }

    #[inline(always)]
    pub fn nodata_override_scalar(&self) -> Option<cogzilla_raster::ScalarValue> {
        self.nodata_override
    }

    #[inline(always)]
    pub fn scale_offset(&self) -> Option<(f32, f32)> {
        self.scale_offset.map(|(s, o)| (s as f32, o as f32))
    }

    #[inline(always)]
    pub fn scale_offset_f64(&self) -> Option<(f64, f64)> {
        self.scale_offset
    }

    /// The scaled scalar nodata value for this band, used to restore a single band's
    /// sample when another band at the same pixel is valid (GDAL `GMF_PER_DATASET` /
    /// `dataset_mask()` semantics for multi-band RGB imagery). Returns `0.0` when no
    /// scalar nodata value is present.
    pub fn nodata_fill(&self) -> f32 {
        let raw = self.nodata_override().or_else(|| {
            self.blocks.iter().flatten().find_map(|b| match b.data {
                cogzilla_codec::BandData::U8 {
                    nodata: Some(nd), ..
                } => Some(f64::from(nd)),
                cogzilla_codec::BandData::U16 {
                    nodata: Some(nd), ..
                } => Some(f64::from(nd)),
                cogzilla_codec::BandData::RgbU8Channel {
                    nodata: Some(nd), ..
                } => Some(f64::from(nd)),
                _ => None,
            })
        });
        raw.map_or(0.0, |nd| transform_wide(nd, None, self.scale_offset))
    }

    // Round inward so these comparisons agree with absolute f64 bounds.
    pub(crate) fn limits(dim: i32, org: i32) -> [f32; 2] {
        let lo = -0.5 - f64::from(org);
        let hi = lo + f64::from(dim);
        let (a, b) = (lo as f32, hi as f32);
        [
            if f64::from(a) < lo { a.next_up() } else { a },
            if f64::from(b) > hi { b.next_down() } else { b },
        ]
    }

    /// Attach the origin of the plan supplying local f32 coordinates.
    pub fn with_origin(&self, origin: PlanOrigin) -> Self {
        Self {
            org_x: origin.col,
            org_y: origin.row,
            x_limits: Self::limits(self.ifd_w, origin.col),
            y_limits: Self::limits(self.ifd_h, origin.row),
            ..*self
        }
    }

    #[inline]
    pub fn origin(&self) -> PlanOrigin {
        PlanOrigin {
            col: self.org_x,
            row: self.org_y,
        }
    }

    // CLEAN callers have validated the absolute tap window, so neither sum can overflow.
    #[inline(always)]
    pub(crate) fn clean_floor(&self, u: f32, v: f32) -> ((i32, f32), (i32, f32)) {
        let (x, fx) = crate::render::fast_floor_i32(u);
        let (y, fy) = crate::render::fast_floor_i32(v);
        (
            (x.wrapping_add(self.org_x), fx),
            (y.wrapping_add(self.org_y), fy),
        )
    }

    #[inline(always)]
    pub(crate) fn clean_nearest(&self, u: f32, v: f32) -> (u32, u32) {
        (
            crate::render::nearest_index(u).wrapping_add(self.org_x) as u32,
            crate::render::nearest_index(v).wrapping_add(self.org_y) as u32,
        )
    }

    #[inline]
    pub fn floor_x(&self, c: f32) -> (i32, f32) {
        let (i, f) = crate::render::fast_floor_i32(c);
        (i.saturating_add(self.org_x), f)
    }
    #[inline]
    pub fn nearest_x(&self, c: f32) -> i32 {
        crate::render::nearest_index(c).saturating_add(self.org_x)
    }
    #[inline]
    pub(crate) fn contains_x(&self, c: f32) -> bool {
        c >= self.x_limits[0] && c <= self.x_limits[1]
    }

    #[inline]
    pub fn floor_y(&self, c: f32) -> (i32, f32) {
        let (i, f) = crate::render::fast_floor_i32(c);
        (i.saturating_add(self.org_y), f)
    }
    #[inline]
    pub fn nearest_y(&self, c: f32) -> i32 {
        crate::render::nearest_index(c).saturating_add(self.org_y)
    }
    #[inline]
    pub(crate) fn contains_y(&self, c: f32) -> bool {
        c >= self.y_limits[0] && c <= self.y_limits[1]
    }

    /// Whether 1D sample coordinate `c` lies inside the pixel-center extent
    /// `[-0.5, dim - 0.5]` (inclusive on both edges, finite only).
    ///
    /// Source pixels are indexed by pixel center (`0.0` = center of pixel 0,
    /// `dim - 1.0` = center of the last pixel), so the raster covers
    /// `[-0.5, dim - 0.5]` along each axis.
    #[inline(always)]
    pub fn axis_contains_sample(c: f32, dim: i32) -> bool {
        c.is_finite() && c >= -0.5 && c <= dim as f32 - 0.5
    }

    /// `f64` twin of [`Self::axis_contains_sample`].
    #[inline(always)]
    pub fn axis_contains_sample_f64(c: f64, dim: i32) -> bool {
        c.is_finite() && c >= -0.5 && c <= dim as f64 - 0.5
    }

    /// Whether 2D sample coordinate `(u, v)` lies inside the raster's
    /// `[-0.5, w - 0.5] × [-0.5, h - 0.5]` sample extent.
    #[inline(always)]
    pub fn dims_contain_sample(w: i32, h: i32, u: f32, v: f32) -> bool {
        Self::axis_contains_sample(u, w) && Self::axis_contains_sample(v, h)
    }

    /// Whether local coordinates fall inside the raster, including the half-pixel edges.
    #[inline(always)]
    pub fn contains_sample(&self, u: f32, v: f32) -> bool {
        self.contains_x(u) && self.contains_y(v)
    }

    /// Test absolute double-precision coordinates, independent of the plan origin.
    #[inline(always)]
    pub fn contains_sample_f64(&self, u: f64, v: f64) -> bool {
        Self::axis_contains_sample_f64(u, self.ifd_w)
            && Self::axis_contains_sample_f64(v, self.ifd_h)
    }

    /// Sample source pixel `(col, row)` with bounds check. Out-of-bounds returns `f32::NAN`.
    #[inline(always)]
    pub fn sample_checked(&self, col: i32, row: i32) -> f32 {
        let col = self.sample_column(col);
        if col < 0 || row < 0 || col >= self.ifd_w || row >= self.ifd_h {
            return f32::NAN;
        }
        self.sample_inbounds(col as u32, row as u32)
    }

    /// True if any loaded block stores scalar double-precision samples.
    pub fn has_f64_samples(&self) -> bool {
        self.blocks()
            .iter()
            .flatten()
            .any(|b| matches!(b.data, BandData::F64(_)))
    }

    /// True if any loaded block in this source stores paired `(re, im)` complex samples.
    #[inline(always)]
    pub fn is_complex(&self) -> bool {
        self.is_complex
    }

    /// Sample complex `(re, im)` pixel `(col, row)` with bounds check.
    #[inline(always)]
    pub fn sample_complex_checked(&self, col: i32, row: i32) -> (f32, f32) {
        let col = self.sample_column(col);
        if col < 0 || row < 0 || col >= self.ifd_w || row >= self.ifd_h {
            return (f32::NAN, f32::NAN);
        }
        self.sample_complex_inbounds(col as u32, row as u32)
    }

    /// A compact periodic block grid can start at the last few source chunks
    /// and continue at chunk zero. Partial final chunks still occupy one slot.
    #[inline(always)]
    fn grid_column(&self, tx: u32) -> u32 {
        if tx < self.tx0 && self.periodic_x() {
            let columns = (self.ifd_w as u32).div_ceil(self.tile_w);
            columns.wrapping_sub(self.tx0).wrapping_add(tx)
        } else {
            tx.wrapping_sub(self.tx0)
        }
    }

    /// Resolve a pixel to its block-grid index, decoded block, and linear index within the block.
    #[inline(always)]
    fn resolve_inbounds(&self, col: u32, row: u32) -> Option<(usize, &'a DecodedBand, usize)> {
        let (tx, lx) = match self.shift_x {
            Some(s) => (col >> s, col & self.mask_x),
            None => (col / self.tile_w, col % self.tile_w),
        };
        let (ty, ly) = match self.shift_y {
            Some(s) => (row >> s, row & self.mask_y),
            None => (row / self.tile_h, row % self.tile_h),
        };
        let gx = self.grid_column(tx);
        let gy = ty.wrapping_sub(self.ty0);
        if gx >= self.grid_w || gy >= self.grid_h {
            return None;
        }
        let bidx = (gy * self.grid_w + gx) as usize;
        // SAFETY: `BandSource::try_new` enforces `blocks.len() == grid_w * grid_h` without
        // overflow, and `gx < grid_w && gy < grid_h` guarantees `bidx < self.blocks.len()`.
        match unsafe { *self.blocks.get_unchecked(bidx) } {
            Some(blk) if ly < blk.height && lx < blk.width => Some((
                bidx,
                blk,
                (ly as usize) * (self.tile_w as usize) + (lx as usize),
            )),
            _ => None,
        }
    }

    #[inline(always)]
    fn resolve_checked(&self, col: i32, row: i32) -> Option<(&'a DecodedBand, usize)> {
        let col = self.sample_column(col);
        if col < 0 || row < 0 || col >= self.ifd_w || row >= self.ifd_h {
            return None;
        }
        self.resolve_inbounds(col as u32, row as u32)
            .map(|(_, blk, pidx)| (blk, pidx))
    }

    /// Sample complex `(re, im)` pixel `(col, row)` guaranteed in `[0..ifd_w, 0..ifd_h]`.
    #[inline(always)]
    pub fn sample_complex_inbounds(&self, col: u32, row: u32) -> (f32, f32) {
        let Some((_, blk, pidx)) = self.resolve_inbounds(col, row) else {
            return (f32::NAN, f32::NAN);
        };
        if matches!(blk.data, BandData::I64 { .. } | BandData::U64 { .. })
            && self.scale_offset.is_none()
        {
            let re: f32 = native_sample(&blk.data, pidx, self.nodata_override, None);
            return (re, if re.is_nan() { f32::NAN } else { 0.0 });
        }
        if is_wide(&blk.data) || self.scale_offset.is_some() {
            let (re, im) = self.complex_at(&blk.data, pidx);
            let (re, im) = (re as f32, im as f32);
            return if re.is_finite() && im.is_finite() {
                (re, im)
            } else {
                (f32::NAN, f32::NAN)
            };
        }
        let (re, im) = blk.data.get_complex_f32(pidx);
        if !re.is_finite() || !im.is_finite() {
            return (f32::NAN, f32::NAN);
        }
        if let Some(nd) = self.nodata_override()
            && f64::from(re) == nd
            && (im == 0.0 || f64::from(im) == nd)
        {
            return (f32::NAN, f32::NAN);
        }
        (re, im)
    }

    /// Exact `f64` complex `(re, im)` pixel read with bounds check.
    #[inline]
    pub fn sample_complex_f64_checked(&self, col: i32, row: i32) -> (f64, f64) {
        let Some((blk, pidx)) = self.resolve_checked(col, row) else {
            return (f64::NAN, f64::NAN);
        };
        self.complex_at(&blk.data, pidx)
    }

    #[inline]
    fn complex_at(&self, data: &BandData, pidx: usize) -> (f64, f64) {
        if !data.is_complex() {
            let re: f64 = native_sample(data, pidx, self.nodata_override, self.scale_offset);
            return if re.is_finite() {
                (re, 0.0)
            } else {
                (f64::NAN, f64::NAN)
            };
        }
        let (re, im) = data.get_complex_f64(pidx);
        if !re.is_finite() || !im.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        if let Some(nd) = self.nodata_override()
            && re == nd
            && (im == 0.0 || im == nd)
        {
            return (f64::NAN, f64::NAN);
        }
        match self.scale_offset {
            Some((sc, off)) => (re * sc + off, im * sc),
            None => (re, im),
        }
    }

    /// Sample source pixel `(col, row)` guaranteed in `[0..ifd_w, 0..ifd_h]`.
    #[inline(always)]
    pub fn sample_inbounds(&self, col: u32, row: u32) -> f32 {
        if self.nodata_override.is_none() && self.scale_offset.is_none() {
            return self.raw_inbounds(col, row);
        }
        let Some((_, blk, pidx)) = self.resolve_inbounds(col, row) else {
            return f32::NAN;
        };
        sample_at(&blk.data, pidx, self.nodata_override, self.scale_offset)
    }

    // Raw reads intentionally skip both override and scale for untransformed taps.
    #[inline(always)]
    fn raw_inbounds(&self, col: u32, row: u32) -> f32 {
        let Some((_, blk, pidx)) = self.resolve_inbounds(col, row) else {
            return f32::NAN;
        };
        // SAFETY: `resolve_inbounds` checks `ly < blk.height && lx < blk.width`, and
        // `BandSource::try_new` guarantees `pidx < blk.data.len()`.
        unsafe { blk.data.get_f32_unchecked(pidx) }
    }

    /// Exact `f64` bounds-checked pixel read (for wide dtypes `Uint32`/`Int32`/`Uint64`/`Int64`/`Float64`).
    #[inline]
    pub fn sample_f64_checked(&self, col: i32, row: i32) -> f64 {
        let Some((blk, pidx)) = self.resolve_checked(col, row) else {
            return f64::NAN;
        };
        native_sample(&blk.data, pidx, self.nodata_override, self.scale_offset)
    }

    /// Exact `i64` bounds-checked pixel read for `BandData::I64` (`None` if out of bounds,
    /// masked, nodata, or not `BandData::I64`).
    #[inline]
    pub fn sample_i64_checked(&self, col: i32, row: i32) -> Option<i64> {
        let (blk, pidx) = self.resolve_checked(col, row)?;
        // SAFETY: `resolve_checked` guarantees `pidx < blk.data.len()`.
        let v = unsafe { blk.data.get_i64_unchecked(pidx) }?;
        if let Some(nd) = self.nodata_override
            && nd.exact_i64() == Some(v)
        {
            return None;
        }
        Some(v)
    }

    /// Exact `u64` bounds-checked pixel read for `BandData::U64` (`None` if out of bounds,
    /// masked, nodata, or not `BandData::U64`).
    #[inline]
    pub fn sample_u64_checked(&self, col: i32, row: i32) -> Option<u64> {
        let (blk, pidx) = self.resolve_checked(col, row)?;
        // SAFETY: `resolve_checked` guarantees `pidx < blk.data.len()`.
        let v = unsafe { blk.data.get_u64_unchecked(pidx) }?;
        if let Some(nd) = self.nodata_override
            && nd.exact_u64() == Some(v)
        {
            return None;
        }
        Some(v)
    }

    /// Fast 2×2 bilinear quad fetch when all 4 taps `(ux0..=ux0+1, uy0..=uy0+1)` are in-bounds.
    /// For the 99.6% interior case where all 4 taps lie in the same internal COG block, performs
    /// only 1 block lookup and 1 `BandData` dispatch instead of 4!
    #[inline(always)]
    pub fn sample_quad_inbounds(&self, ux0: u32, uy0: u32) -> (f32, f32, f32, f32) {
        if self.scale_offset.is_some() || self.nodata_override.is_some() {
            return (
                self.sample_inbounds(ux0, uy0),
                self.sample_inbounds(ux0 + 1, uy0),
                self.sample_inbounds(ux0, uy0 + 1),
                self.sample_inbounds(ux0 + 1, uy0 + 1),
            );
        }
        self.raw_quad_inbounds(ux0, uy0)
    }

    #[inline(always)]
    pub(crate) fn raw_quad_inbounds(&self, ux0: u32, uy0: u32) -> (f32, f32, f32, f32) {
        let (tx, lx) = match self.shift_x {
            Some(s) => (ux0 >> s, ux0 & self.mask_x),
            None => (ux0 / self.tile_w, ux0 % self.tile_w),
        };
        let (ty, ly) = match self.shift_y {
            Some(s) => (uy0 >> s, uy0 & self.mask_y),
            None => (uy0 / self.tile_h, uy0 % self.tile_h),
        };
        if lx + 1 < self.tile_w && ly + 1 < self.tile_h {
            let gx = self.grid_column(tx);
            let gy = ty.wrapping_sub(self.ty0);
            if gx < self.grid_w && gy < self.grid_h {
                let bidx = (gy * self.grid_w + gx) as usize;
                // SAFETY: `BandSource::try_new` enforces `blocks.len() == grid_w * grid_h` without
                // overflow, and `gx < grid_w && gy < grid_h` guarantees `bidx < self.blocks.len()`.
                return match unsafe { *self.blocks.get_unchecked(bidx) } {
                    Some(blk) if ly + 1 < blk.height && lx + 1 < blk.width => {
                        let tw = self.tile_w as usize;
                        let p00 = (ly as usize) * tw + (lx as usize);
                        let p01 = p00 + tw;
                        // All four indices `p00 < p00 + 1 < p01 < p01 + 1` satisfy
                        // `p01 + 1 <= (blk.height - 1) * tile_w + (blk.width - 1) < required`,
                        // where `BandSource::try_new` enforces `actual >= required` for every
                        // `BandData` variant (and `channel < 3`, `rgb.len() / 3 >= required`
                        // for `RgbU8Channel`, and `re.len().min(im.len()) >= required` for complex).
                        match &blk.data {
                            cogzilla_codec::BandData::F32(s) => {
                                let sl = s.as_slice();
                                // SAFETY: `p00..=p01 + 1 < required <= sl.len()` by `BandSource::try_new`.
                                unsafe {
                                    (
                                        *sl.get_unchecked(p00),
                                        *sl.get_unchecked(p00 + 1),
                                        *sl.get_unchecked(p01),
                                        *sl.get_unchecked(p01 + 1),
                                    )
                                }
                            }
                            // SAFETY: `p00..=p01 + 1 < required <= s.len()` by `BandSource::try_new`.
                            cogzilla_codec::BandData::F64(s) => unsafe {
                                (
                                    *s.get_unchecked(p00) as f32,
                                    *s.get_unchecked(p00 + 1) as f32,
                                    *s.get_unchecked(p01) as f32,
                                    *s.get_unchecked(p01 + 1) as f32,
                                )
                            },
                            cogzilla_codec::BandData::I64 { .. }
                            | cogzilla_codec::BandData::U64 { .. } => {
                                // SAFETY: The interior quad fits the block, including the mask checked by BandSource::try_new.
                                unsafe {
                                    (
                                        blk.data.get_f32_unchecked(p00),
                                        blk.data.get_f32_unchecked(p00 + 1),
                                        blk.data.get_f32_unchecked(p01),
                                        blk.data.get_f32_unchecked(p01 + 1),
                                    )
                                }
                            }
                            // SAFETY: `p00..=p01 + 1 < required <= data.len()` by `BandSource::try_new`.
                            cogzilla_codec::BandData::U16 { data, nodata } => unsafe {
                                let a = *data.get_unchecked(p00);
                                let b = *data.get_unchecked(p00 + 1);
                                let c = *data.get_unchecked(p01);
                                let d = *data.get_unchecked(p01 + 1);
                                match *nodata {
                                    None => (a as f32, b as f32, c as f32, d as f32),
                                    Some(nd) => (
                                        if a == nd { f32::NAN } else { a as f32 },
                                        if b == nd { f32::NAN } else { b as f32 },
                                        if c == nd { f32::NAN } else { c as f32 },
                                        if d == nd { f32::NAN } else { d as f32 },
                                    ),
                                }
                            },
                            // SAFETY: `p00..=p01 + 1 < required <= data.len()` by `BandSource::try_new`.
                            cogzilla_codec::BandData::U8 { data, nodata } => unsafe {
                                let a = *data.get_unchecked(p00);
                                let b = *data.get_unchecked(p00 + 1);
                                let c = *data.get_unchecked(p01);
                                let d = *data.get_unchecked(p01 + 1);
                                match *nodata {
                                    None => (a as f32, b as f32, c as f32, d as f32),
                                    Some(nd) => (
                                        if a == nd { f32::NAN } else { a as f32 },
                                        if b == nd { f32::NAN } else { b as f32 },
                                        if c == nd { f32::NAN } else { c as f32 },
                                        if d == nd { f32::NAN } else { d as f32 },
                                    ),
                                }
                            },
                            cogzilla_codec::BandData::RgbU8Channel {
                                rgb,
                                channel,
                                nodata,
                            } => {
                                // SAFETY: BandSource validates the channel and all four RGB triplets fit the interior quad.
                                unsafe {
                                    let ch = *channel as usize;
                                    let a = *rgb.get_unchecked(p00 * 3 + ch);
                                    let b = *rgb.get_unchecked((p00 + 1) * 3 + ch);
                                    let c = *rgb.get_unchecked(p01 * 3 + ch);
                                    let d = *rgb.get_unchecked((p01 + 1) * 3 + ch);
                                    match *nodata {
                                        None => (a as f32, b as f32, c as f32, d as f32),
                                        Some(nd) => (
                                            if a == nd { f32::NAN } else { a as f32 },
                                            if b == nd { f32::NAN } else { b as f32 },
                                            if c == nd { f32::NAN } else { c as f32 },
                                            if d == nd { f32::NAN } else { d as f32 },
                                        ),
                                    }
                                }
                            }
                            cogzilla_codec::BandData::ComplexF32 { .. }
                            | cogzilla_codec::BandData::ComplexF64 { .. } => {
                                // SAFETY: Both complex components cover the block, including p01 + 1.
                                unsafe {
                                    (
                                        blk.data.get_f32_unchecked(p00),
                                        blk.data.get_f32_unchecked(p00 + 1),
                                        blk.data.get_f32_unchecked(p01),
                                        blk.data.get_f32_unchecked(p01 + 1),
                                    )
                                }
                            }
                        }
                    }
                    None => (f32::NAN, f32::NAN, f32::NAN, f32::NAN),
                    Some(_) => (
                        self.raw_inbounds(ux0, uy0),
                        self.raw_inbounds(ux0 + 1, uy0),
                        self.raw_inbounds(ux0, uy0 + 1),
                        self.raw_inbounds(ux0 + 1, uy0 + 1),
                    ),
                };
            }
            return (f32::NAN, f32::NAN, f32::NAN, f32::NAN);
        }
        (
            self.raw_inbounds(ux0, uy0),
            self.raw_inbounds(ux0 + 1, uy0),
            self.raw_inbounds(ux0, uy0 + 1),
            self.raw_inbounds(ux0 + 1, uy0 + 1),
        )
    }

    /// Fast-path check: true if all pixel bounds `(c0..=c1, r0..=r1)` lie strictly inside `[0..ifd_w, 0..ifd_h]`
    /// and every intersecting block has `no_nodata == true`.
    #[inline(always)]
    pub fn is_clean_inbounds(&self, c0: i32, c1: i32, r0: i32, r1: i32) -> bool {
        if !self.clean_interpolation
            || c0 < 0
            || r0 < 0
            || c1 >= self.ifd_w
            || r1 >= self.ifd_h
            || c1 < c0
            || r1 < r0
        {
            return false;
        }
        // A loaded grid can cover only part of the raster, and a block can be
        // shorter than its tile. Check the last required pixel of each block.
        let (x1, y1) = (c1 as u32, r1 as u32);
        for ty in r0 as u32 / self.tile_h..=y1 / self.tile_h {
            let y = y1.min((ty + 1).saturating_mul(self.tile_h) - 1);
            for tx in c0 as u32 / self.tile_w..=x1 / self.tile_w {
                let x = x1.min((tx + 1).saturating_mul(self.tile_w) - 1);
                if self.resolve_inbounds(x, y).is_none() {
                    return false;
                }
            }
        }
        true
    }
}

/// Full-opaque sample value for an `ExtraSamples` alpha band of `sample_type`.
#[inline]
pub fn alpha_full_opaque(sample_type: cogzilla_raster::SampleType) -> f32 {
    match sample_type {
        cogzilla_raster::SampleType::Uint16 => 65535.0,
        _ => 255.0,
    }
}

/// Returns `true` when any decoded block in `alpha_src` contains an intermediate
/// translucency sample strictly between `0` and `full_opaque` (e.g. `1..=254` for 8-bit
/// alpha, `1..=65534` for 16-bit alpha).
///
/// O(number of blocks) fast path for all-opaque (`min == max >= full_opaque`) and
/// all-transparent (`min == max <= 0`) tiles; scans pixels only on edge blocks whose
/// `[min, max]` spans `0..=full_opaque`.
pub fn has_intermediate_alpha(alpha_src: &BandSource<'_>, full_opaque: f32) -> bool {
    for blk in alpha_src.blocks.iter().flatten() {
        let s = blk.stats;
        if s.all_nodata {
            continue;
        }
        if s.min == s.max && (s.min <= 0.0 || s.min >= full_opaque) {
            continue;
        }
        if (s.min > 0.0 && s.min < full_opaque) || (s.max > 0.0 && s.max < full_opaque) {
            return true;
        }
        match &blk.data {
            cogzilla_codec::BandData::U8 { data, .. } => {
                let hi = full_opaque.clamp(0.0, 255.0) as u8;
                if data.iter().any(|&v| v > 0 && v < hi) {
                    return true;
                }
            }
            cogzilla_codec::BandData::U16 { data, .. } => {
                let hi = full_opaque.clamp(0.0, 65535.0) as u16;
                if data.iter().any(|&v| v > 0 && v < hi) {
                    return true;
                }
            }
            other => {
                for i in 0..other.len() {
                    let v = other.get_f32(i);
                    if v.is_finite() && v > 0.0 && v < full_opaque {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Resample one straight color channel through the same kernel as its alpha.
/// Temporary products leave cached blocks raw. Both alpha inputs use the same units.
pub fn sample_alpha_weighted(
    color: &BandSource<'_>,
    alpha: &BandSource<'_>,
    sampled_alpha: &[f32],
    mut sample: impl FnMut(&BandSource<'_>) -> Vec<f32>,
) -> Vec<f32> {
    use cogzilla_codec::{AlignedF32Slab, BlockStats};

    assert!(color.same_grid_as(alpha));
    let mut products: Vec<_> = color
        .blocks
        .iter()
        .zip(alpha.blocks)
        .map(|(&c, &a)| {
            let (c, a) = (c?, a?);
            if (c.width, c.height) != (a.width, a.height) {
                return None;
            }
            let mut data = AlignedF32Slab::new_uninit(c.width as usize * c.height as usize);
            let mut stats = BlockStats {
                min: f32::INFINITY,
                max: f32::NEG_INFINITY,
                all_nodata: true,
                no_nodata: true,
            };
            for (i, out) in data.as_mut_slice().iter_mut().enumerate() {
                let opacity = sample_at(&a.data, i, None, alpha.scale_offset);
                // Transparent colors may already be masked to NaN. Their product
                // must still contribute zero with the full spatial weight.
                *out = if opacity == 0.0 {
                    0.0
                } else {
                    sample_at(&c.data, i, color.nodata_override, color.scale_offset) * opacity
                };
                if out.is_finite() {
                    stats.min = stats.min.min(*out);
                    stats.max = stats.max.max(*out);
                    stats.all_nodata = false;
                } else {
                    stats.no_nodata = false;
                }
            }
            Some(DecodedBand {
                width: c.width,
                height: c.height,
                data: BandData::F32(data),
                stats,
            })
        })
        .collect();
    let mut sample_blocks = |products: &[Option<DecodedBand>]| {
        let refs: Vec<_> = products.iter().map(Option::as_ref).collect();
        let src = BandSource::new(
            color.ifd_w() as u32,
            color.ifd_h() as u32,
            color.tile_w(),
            color.tile_h(),
            color.tx0(),
            color.ty0(),
            color.grid_w(),
            color.grid_h(),
            &refs,
        );
        sample(&src)
    };
    let mut plane = sample_blocks(&products);
    // Kernels renormalize over valid taps. Only when the product loses taps
    // do we need a channel-specific denominator. Reuse the temporary slabs
    // and keep the shared output opacity unchanged.
    let masked = products
        .iter()
        .zip(alpha.blocks)
        .any(|(product, a)| match product {
            Some(block) => !block.stats.no_nodata,
            None => a.is_some(),
        });
    let channel_alpha = masked.then(|| {
        for (product, a) in products.iter_mut().zip(alpha.blocks) {
            let (Some(block), Some(a)) = (product, a) else {
                continue;
            };
            let BandData::F32(data) = &mut block.data else {
                unreachable!()
            };
            // Validity flags stay the same because we retain the product mask.
            block.stats.min = f32::INFINITY;
            block.stats.max = f32::NEG_INFINITY;
            for (i, value) in data.as_mut_slice().iter_mut().enumerate() {
                if value.is_finite() {
                    *value = sample_at(&a.data, i, None, alpha.scale_offset);
                    block.stats.min = block.stats.min.min(*value);
                    block.stats.max = block.stats.max.max(*value);
                }
            }
        }
        sample_blocks(&products)
    });
    let denominator = channel_alpha.as_deref().unwrap_or(sampled_alpha);
    assert_eq!(plane.len(), denominator.len());
    assert_eq!(plane.len(), sampled_alpha.len());
    for (value, &opacity) in plane.iter_mut().zip(denominator) {
        *value = if opacity > 0.0 {
            *value / opacity
        } else {
            f32::NAN
        };
    }
    plane
}

/// Apply a resampled continuous `0.0..=255.0` alpha plane onto an RGBA8 buffer in place.
///
/// Pixels already masked out (`px[3] == 0`, e.g. nodata, polygon mask, or out-of-bounds)
/// remain `0`; opaque pixels (`px[3] == 255`) take the rounded `alpha` directly; partially
/// translucent colormap pixels compose multiplicatively.
#[inline]
pub fn apply_continuous_alpha_to_rgba(rgba: &mut [u8], alpha: &[f32]) {
    for (px, &a) in rgba.chunks_exact_mut(4).zip(alpha.iter()) {
        if px[3] > 0 {
            let v = if a.is_finite() && a > 0.0 {
                a.round().clamp(0.0, 255.0) as u8
            } else {
                0
            };
            px[3] = if px[3] == 255 {
                v
            } else {
                ((u16::from(px[3]) * u16::from(v) + 127) / 255) as u8
            };
        }
    }
}

impl<'a> BandSource<'a> {
    #[inline(always)]
    fn single_block_base_exact(&self) -> Option<(i32, i32)> {
        let x = i64::from(self.tx0.checked_mul(self.tile_w)?) - i64::from(self.org_x);
        let y = i64::from(self.ty0.checked_mul(self.tile_h)?) - i64::from(self.org_y);
        (x.abs() < 1 << 24 && y.abs() < 1 << 24).then_some((x as i32, y as i32))
    }

    /// Block bases returned by these accessors are relative to [Self::origin].
    /// If the tile intersects a single decoded `f32` block (`grid_w == 1 && grid_h == 1`), return
    /// `(flat_slice, base_col, base_row, row_stride)` so hot scanline loops can hoist pointers
    /// and bypass per-pixel tile-grid indexing completely!
    #[inline(always)]
    pub fn single_block_flat(&self) -> Option<(&'a [f32], i32, i32, usize)> {
        if self.grid_w == 1
            && self.grid_h == 1
            && self.scale_offset.is_none()
            && self.nodata_override.is_none()
        {
            let (base_col, base_row) = self.single_block_base_exact()?;
            let blk = self.blocks[0]?;
            let stride = self.tile_w as usize;
            if blk.width < 2 || blk.height < 2 || stride < 2 || stride > i32::MAX as usize {
                return None;
            }
            let min_elems = (blk.height as usize).checked_mul(stride)?;
            let slice = blk.data.as_f32_slice()?;
            if slice.len() < min_elems || (slice.len() / stride) > i32::MAX as usize {
                return None;
            }
            Some((slice, base_col, base_row, stride))
        } else {
            None
        }
    }

    /// Single-block raw typed slice view for clean (`no_nodata`) `U8`/`U16`/`F32` bands.
    #[inline(always)]
    pub fn single_block_u16(&self) -> Option<(&'a [u16], i32, i32, usize)> {
        if self.grid_w == 1 && self.grid_h == 1 && self.is_unscaled_no_nodata() {
            let (base_col, base_row) = self.single_block_base_exact()?;
            let blk = self.blocks[0]?;
            let stride = self.tile_w as usize;
            if blk.width < 2 || blk.height < 2 || stride < 2 || stride > i32::MAX as usize {
                return None;
            }
            let min_elems = (blk.height as usize).checked_mul(stride)?;
            if let cogzilla_codec::BandData::U16 { data, .. } = &blk.data
                && data.len() >= min_elems
                && (data.len() / stride) <= i32::MAX as usize
            {
                return Some((data.as_ref(), base_col, base_row, stride));
            }
        }
        None
    }

    /// Single-block raw `u8` slice view for clean (`no_nodata`) `U8` bands.
    #[inline(always)]
    pub fn single_block_u8(&self) -> Option<(&'a [u8], i32, i32, usize)> {
        if self.grid_w == 1 && self.grid_h == 1 && self.is_unscaled_no_nodata() {
            let (base_col, base_row) = self.single_block_base_exact()?;
            let blk = self.blocks[0]?;
            let stride = self.tile_w as usize;
            if blk.width < 2 || blk.height < 2 || stride < 2 || stride > i32::MAX as usize {
                return None;
            }
            let min_elems = (blk.height as usize).checked_mul(stride)?;
            if let cogzilla_codec::BandData::U8 { data, .. } = &blk.data
                && data.len() >= min_elems
                && (data.len() / stride) <= i32::MAX as usize
            {
                return Some((data.as_ref(), base_col, base_row, stride));
            }
        }
        None
    }

    /// Single-block interleaved RGB8 view `(rgb_slice, channel, base_col, base_row, stride)`
    /// for clean chunky 3-band `uint8` COGs.
    #[inline(always)]
    pub fn single_block_rgb_u8(&self) -> Option<(&'a [u8], u8, i32, i32, usize)> {
        if self.grid_w == 1 && self.grid_h == 1 && self.is_unscaled_no_nodata() {
            let (base_col, base_row) = self.single_block_base_exact()?;
            let blk = self.blocks[0]?;
            let stride = self.tile_w as usize;
            if blk.width < 2 || blk.height < 2 || stride < 2 || stride > i32::MAX as usize {
                return None;
            }
            let stride3 = stride.checked_mul(3)?;
            let min_bytes = (blk.height as usize).checked_mul(stride3)?;
            if let cogzilla_codec::BandData::RgbU8Channel { rgb, channel, .. } = &blk.data
                && *channel < 3
                && rgb.len() >= min_bytes
                && (rgb.len() / stride3) <= i32::MAX as usize
            {
                return Some((rgb.as_ref(), *channel, base_col, base_row, stride));
            }
        }
        None
    }

    /// True if `other` shares the exact same tile grid geometry as `self`, allowing multi-band
    /// RGB kernels to compute tile/pixel indices once per pixel instead of 3×.
    #[inline(always)]
    pub fn same_grid_as(&self, other: &Self) -> bool {
        self.tile_w == other.tile_w
            && self.tile_h == other.tile_h
            && self.tx0 == other.tx0
            && self.ty0 == other.ty0
            && self.grid_w == other.grid_w
            && self.grid_h == other.grid_h
    }

    /// Compute `(bidx, p00, p01)` for a 2×2 quad whose top-left `(ux0, uy0)` stays strictly
    /// inside a single internal block (`lx + 1 < tile_w && ly + 1 < tile_h`).
    #[inline(always)]
    pub fn interior_quad_loc(&self, ux0: u32, uy0: u32) -> Option<(usize, usize, usize)> {
        let (tx, lx) = match self.shift_x {
            Some(s) => (ux0 >> s, ux0 & self.mask_x),
            None => (ux0 / self.tile_w, ux0 % self.tile_w),
        };
        let (ty, ly) = match self.shift_y {
            Some(s) => (uy0 >> s, uy0 & self.mask_y),
            None => (uy0 / self.tile_h, uy0 % self.tile_h),
        };
        if lx + 1 < self.tile_w && ly + 1 < self.tile_h {
            let gx = self.grid_column(tx);
            let gy = ty.wrapping_sub(self.ty0);
            if gx < self.grid_w && gy < self.grid_h {
                let bidx = (gy * self.grid_w + gx) as usize;
                // SAFETY: `BandSource::try_new` enforces `blocks.len() == grid_w * grid_h` without
                // overflow, and `gx < grid_w && gy < grid_h` guarantees `bidx < self.blocks.len()`.
                if let Some(blk) = unsafe { *self.blocks.get_unchecked(bidx) }
                    && ly + 1 < blk.height
                    && lx + 1 < blk.width
                {
                    let tw = self.tile_w as usize;
                    let p00 = (ly as usize) * tw + (lx as usize);
                    return Some((bidx, p00, p00 + tw));
                }
            }
        }
        None
    }

    /// Locate a single in-bounds pixel `(col, row)` in the block grid, returning `(bidx, pidx)`.
    /// Used by aligned multi-band nearest-neighbor fast paths to compute the tile lookup once for
    /// all 3 RGB bands.
    #[inline(always)]
    pub fn pixel_loc(&self, col: u32, row: u32) -> Option<(usize, usize)> {
        self.resolve_inbounds(col, row)
            .map(|(bidx, _, pidx)| (bidx, pidx))
    }

    /// The block holding the whole `w x h` pixel rectangle at `(x0, y0)` when it is in bounds and
    /// inside one decoded block: `(band, index_of_(x0, y0), row_stride)`. Raw block values: the
    /// caller applies `nodata_override` and `scale_offset` when present.
    #[inline(always)]
    pub fn rect_in_block(
        &self,
        x0: i32,
        y0: i32,
        w: u32,
        h: u32,
    ) -> Option<(&'a DecodedBand, usize, usize)> {
        if w == 0
            || h == 0
            || x0 < 0
            || y0 < 0
            || x0 as i64 + w as i64 > self.ifd_w as i64
            || y0 as i64 + h as i64 > self.ifd_h as i64
        {
            return None;
        }
        let (ux, uy) = (x0 as u32, y0 as u32);
        let (tx, lx) = match self.shift_x {
            Some(s) => (ux >> s, ux & self.mask_x),
            None => (ux / self.tile_w, ux % self.tile_w),
        };
        let (ty, ly) = match self.shift_y {
            Some(s) => (uy >> s, uy & self.mask_y),
            None => (uy / self.tile_h, uy % self.tile_h),
        };
        if lx + w > self.tile_w || ly + h > self.tile_h {
            return None;
        }
        let gx = self.grid_column(tx);
        let gy = ty.wrapping_sub(self.ty0);
        if gx >= self.grid_w || gy >= self.grid_h {
            return None;
        }
        // SAFETY: `BandSource::try_new` enforces `blocks.len() == grid_w * grid_h` without
        // overflow, and `gx < grid_w && gy < grid_h` guarantees `(gy * grid_w + gx) < blocks.len()`.
        let blk = unsafe { *self.blocks.get_unchecked((gy * self.grid_w + gx) as usize) }?;
        if lx + w > blk.width || ly + h > blk.height {
            return None;
        }
        let tw = self.tile_w as usize;
        Some((blk, ly as usize * tw + lx as usize, tw))
    }

    /// Zero-copy slice of `len` contiguous `f32` pixels starting at `(col0, row)` when the entire
    /// span lies within a single decoded `F32` block and has no nodata override or scale/offset.
    #[inline(always)]
    pub fn row_segment_f32_ref(&self, row: i32, col0: i32, len: usize) -> Option<&[f32]> {
        if self.nodata_override.is_some()
            || self.scale_offset.is_some()
            || row < 0
            || row >= self.ifd_h
            || col0 < 0
            || len == 0
        {
            return None;
        }
        let ux = col0 as u32;
        let uy = row as u32;
        let (tx, lx) = match self.shift_x {
            Some(s) => (ux >> s, ux & self.mask_x),
            None => (ux / self.tile_w, ux % self.tile_w),
        };
        let (ty, ly) = match self.shift_y {
            Some(s) => (uy >> s, uy & self.mask_y),
            None => (uy / self.tile_h, uy % self.tile_h),
        };
        let gx = self.grid_column(tx);
        let gy = ty.wrapping_sub(self.ty0);
        if gx >= self.grid_w || gy >= self.grid_h {
            return None;
        }
        // SAFETY: `BandSource::try_new` enforces `blocks.len() == grid_w * grid_h` without
        // overflow, and `gx < grid_w && gy < grid_h` guarantees `(gy * grid_w + gx) < blocks.len()`.
        let b = unsafe { *self.blocks.get_unchecked((gy * self.grid_w + gx) as usize) }?;
        if ly >= b.height || (lx as usize) + len > b.width as usize {
            return None;
        }
        let sl = b.data.as_f32_slice()?;
        let base = ly as usize * self.tile_w as usize + lx as usize;
        sl.get(base..base + len)
    }

    /// Fill `out[i]` with pixel `(col0 + i, row)`, `NaN` outside the raster or the fetched blocks
    /// and for nodata (same values as [`Self::sample_checked`], read a block run at a time).
    pub fn read_row_segment(&self, row: i32, col0: i32, out: &mut [f32]) {
        if row < 0 || row >= self.ifd_h {
            out.fill(f32::NAN);
            return;
        }
        let uy = row as u32;
        let (ty, ly) = match self.shift_y {
            Some(s) => (uy >> s, uy & self.mask_y),
            None => (uy / self.tile_h, uy % self.tile_h),
        };
        let gy = ty.wrapping_sub(self.ty0);
        let mut i = 0usize;
        while i < out.len() {
            let col = col0 + i as i32;
            if col < 0 || col >= self.ifd_w {
                out[i] = f32::NAN;
                i += 1;
                continue;
            }
            let ux = col as u32;
            let (tx, lx) = match self.shift_x {
                Some(s) => (ux >> s, ux & self.mask_x),
                None => (ux / self.tile_w, ux % self.tile_w),
            };
            let run = (out.len() - i)
                .min((self.tile_w - lx) as usize)
                .min((self.ifd_w - col) as usize);
            let dst = &mut out[i..i + run];
            let gx = self.grid_column(tx);
            let blk = if gx < self.grid_w && gy < self.grid_h {
                // SAFETY: `BandSource::try_new` enforces `blocks.len() == grid_w * grid_h` without
                // overflow, and `gx < grid_w && gy < grid_h` guarantees `(gy * grid_w + gx) < blocks.len()`.
                unsafe { *self.blocks.get_unchecked((gy * self.grid_w + gx) as usize) }
            } else {
                None
            };
            match blk {
                Some(b) if ly < b.height && lx < b.width => {
                    let base = ly as usize * self.tile_w as usize + lx as usize;
                    let valid = ((b.width - lx) as usize).min(run);
                    match b.data.as_f32_slice() {
                        Some(sl)
                            if self.nodata_override.is_none() && self.scale_offset.is_none() =>
                        {
                            dst[..valid].copy_from_slice(&sl[base..base + valid]);
                        }
                        _ => {
                            for (k, d) in dst[..valid].iter_mut().enumerate() {
                                *d = sample_at(
                                    &b.data,
                                    base + k,
                                    self.nodata_override,
                                    self.scale_offset,
                                );
                            }
                        }
                    }
                    dst[valid..].fill(f32::NAN);
                }
                _ => dst.fill(f32::NAN),
            }
            i += run;
        }
    }

    /// Fast pointer to the top-left `(x0 - 1, y0 - 1)` of a 4×4 Catmull-Rom cubic neighborhood
    /// when all 16 pixels live inside a clean `f32` block. Values are raw; apply
    /// the scale and offset once to the interpolated result.
    #[inline(always)]
    pub fn interior_4x4_f32(&self, x0: i32, y0: i32) -> Option<(*const f32, usize)> {
        if !self.clean_interpolation
            || x0 < 1
            || y0 < 1
            || x0 >= self.ifd_w.saturating_sub(2)
            || y0 >= self.ifd_h.saturating_sub(2)
        {
            return None;
        }
        let ux = x0 as u32;
        let uy = y0 as u32;
        let (tx, lx) = match self.shift_x {
            Some(s) => (ux >> s, ux & self.mask_x),
            None => (ux / self.tile_w, ux % self.tile_w),
        };
        let (ty, ly) = match self.shift_y {
            Some(s) => (uy >> s, uy & self.mask_y),
            None => (uy / self.tile_h, uy % self.tile_h),
        };
        if lx >= 1 && lx + 2 < self.tile_w && ly >= 1 && ly + 2 < self.tile_h {
            let gx = self.grid_column(tx);
            let gy = ty.wrapping_sub(self.ty0);
            if gx < self.grid_w && gy < self.grid_h {
                let bidx = (gy * self.grid_w + gx) as usize;
                // SAFETY: `BandSource::try_new` enforces `blocks.len() == grid_w * grid_h` without
                // overflow, and `gx < grid_w && gy < grid_h` guarantees `bidx < self.blocks.len()`.
                let blk = unsafe { *self.blocks.get_unchecked(bidx) }?;
                if ly + 2 >= blk.height || lx + 2 >= blk.width {
                    return None;
                }
                let sl = blk.data.as_f32_slice()?;
                let tw = self.tile_w as usize;
                let off = (ly as usize - 1) * tw + (lx as usize - 1);
                // SAFETY: `BandSource::try_new` enforces `sl.len() >= (blk.height - 1) * tw + blk.width`.
                // Since `ly + 2 < blk.height` and `lx + 2 < blk.width`, both `off` and the entire
                // 4×4 window ending at `(ly + 2) * tw + (lx + 2)` lie strictly within `sl`.
                return Some((unsafe { sl.as_ptr().add(off) }, tw));
            }
        }
        None
    }
}

/// Validate source and destination bounds once up front (O(1), zero per-pixel cost)
/// so malformed caller strides/offsets/slices never panic inside the row loops.
#[allow(clippy::too_many_arguments)]
fn validate_rect_copy_bounds(
    data: &cogzilla_codec::BandData,
    src_stride: usize,
    lx0: usize,
    ly0: usize,
    copy_w: usize,
    copy_h: usize,
    dst_len: usize,
    dst_stride: usize,
    dst_x0: usize,
    dst_y0: usize,
) -> bool {
    use cogzilla_codec::BandData;
    if copy_w == 0 || copy_h == 0 {
        return false;
    }
    let Some(src_end) = ly0
        .checked_add(copy_h - 1)
        .and_then(|y| y.checked_mul(src_stride))
        .and_then(|row| row.checked_add(lx0))
        .and_then(|off| off.checked_add(copy_w))
    else {
        return false;
    };
    let Some(dst_end) = dst_y0
        .checked_add(copy_h - 1)
        .and_then(|y| y.checked_mul(dst_stride))
        .and_then(|row| row.checked_add(dst_x0))
        .and_then(|off| off.checked_add(copy_w))
    else {
        return false;
    };
    if dst_end > dst_len {
        return false;
    }
    match data {
        BandData::F32(slab) => src_end <= slab.len(),
        BandData::F64(sdata) => src_end <= sdata.len(),
        BandData::I64 {
            data: sdata, valid, ..
        } => {
            src_end
                <= valid
                    .as_ref()
                    .map_or(sdata.len(), |v| sdata.len().min(v.len()))
        }
        BandData::U64 {
            data: sdata, valid, ..
        } => {
            src_end
                <= valid
                    .as_ref()
                    .map_or(sdata.len(), |v| sdata.len().min(v.len()))
        }
        BandData::U16 { data: sdata, .. } => src_end <= sdata.len(),
        BandData::U8 { data: sdata, .. } => src_end <= sdata.len(),
        BandData::RgbU8Channel { rgb, channel, .. } => {
            (*channel as usize) < 3 && src_end.checked_mul(3).is_some_and(|n| n <= rgb.len())
        }
        BandData::ComplexF32 { re, im } => src_end <= re.len().min(im.len()),
        BandData::ComplexF64 { re, im } => src_end <= re.len().min(im.len()),
    }
}

#[derive(Copy, Clone)]
struct RectCopyGeom {
    src_stride: usize,
    lx0: usize,
    ly0: usize,
    copy_w: usize,
    copy_h: usize,
    dst_stride: usize,
    dst_x0: usize,
    dst_y0: usize,
}

trait CopyFloat: Copy + From<u8> + From<u16> {
    const NAN: Self;
    const ZERO: Self;
    const MAX: Self;
    const MIN: Self;
    fn is_finite(self) -> bool;
    fn is_nan(self) -> bool;
    fn is_pos(self) -> bool;
    fn to_f64(self) -> f64;
    fn scale_add(self, sc: f64, off: f64) -> Self {
        Self::from_f64(self.to_f64() * sc + off)
    }
    fn get_band(data: &cogzilla_codec::BandData, idx: usize) -> Self;
    fn from_f64(v: f64) -> Self;
    fn from_i64(v: i64) -> Self;
    fn from_u64(v: u64) -> Self;
    fn copy_f32_rect(
        sdata: &[f32],
        g: RectCopyGeom,
        dst: &mut [Self],
        nd_ovr: Option<f64>,
        scale_offset: Option<(f64, f64)>,
        reject_non_finite: bool,
    );
    fn copy_f64_rect(
        sdata: &[f64],
        g: RectCopyGeom,
        dst: &mut [Self],
        nd_ovr: Option<f64>,
        scale_offset: Option<(f64, f64)>,
        reject_non_finite: bool,
    );
}

#[inline(always)]
fn apply_float_transform<F: CopyFloat>(
    v: F,
    nd_ovr: Option<f64>,
    scale_offset: Option<(f64, f64)>,
    reject_non_finite: bool,
) -> F {
    if reject_non_finite && !v.is_finite() {
        return F::NAN;
    }
    if let Some(nd) = nd_ovr
        && v.to_f64() == nd
    {
        return F::NAN;
    }
    match scale_offset {
        Some((sc, off)) if !v.is_nan() => v.scale_add(sc, off),
        _ => v,
    }
}

#[inline(always)]
fn copy_same_float_rect<F: CopyFloat>(
    sdata: &[F],
    g: RectCopyGeom,
    dst: &mut [F],
    nd_ovr: Option<f64>,
    scale_offset: Option<(f64, f64)>,
    reject_non_finite: bool,
) {
    let raw_copy = nd_ovr.is_none() && scale_offset.is_none() && !reject_non_finite;
    for dy in 0..g.copy_h {
        let srow = &sdata[(g.ly0 + dy) * g.src_stride + g.lx0..][..g.copy_w];
        let drow = &mut dst[(g.dst_y0 + dy) * g.dst_stride + g.dst_x0..][..g.copy_w];
        if raw_copy {
            drow.copy_from_slice(srow);
        } else {
            for (d, &v) in drow.iter_mut().zip(srow) {
                *d = apply_float_transform(v, nd_ovr, scale_offset, reject_non_finite);
            }
        }
    }
}

impl CopyFloat for f32 {
    const NAN: Self = f32::NAN;
    const ZERO: Self = 0.0;
    const MAX: Self = f32::MAX;
    const MIN: Self = f32::MIN;
    #[inline(always)]
    fn is_finite(self) -> bool {
        self.is_finite()
    }
    #[inline(always)]
    fn is_nan(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn is_pos(self) -> bool {
        self > 0.0
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline(always)]
    fn get_band(data: &cogzilla_codec::BandData, idx: usize) -> Self {
        data.get_f32(idx)
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn from_i64(v: i64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        v as f32
    }

    #[inline(always)]
    fn copy_f32_rect(
        sdata: &[f32],
        g: RectCopyGeom,
        dst: &mut [f32],
        nd_ovr: Option<f64>,
        scale_offset: Option<(f64, f64)>,
        reject_non_finite: bool,
    ) {
        copy_same_float_rect(sdata, g, dst, nd_ovr, scale_offset, reject_non_finite);
    }

    #[inline(always)]
    fn copy_f64_rect(
        sdata: &[f64],
        g: RectCopyGeom,
        dst: &mut [f32],
        nd_ovr: Option<f64>,
        scale_offset: Option<(f64, f64)>,
        reject_non_finite: bool,
    ) {
        for dy in 0..g.copy_h {
            let srow = &sdata[(g.ly0 + dy) * g.src_stride + g.lx0..][..g.copy_w];
            let drow = &mut dst[(g.dst_y0 + dy) * g.dst_stride + g.dst_x0..][..g.copy_w];
            for (d, &v64) in drow.iter_mut().zip(srow) {
                let value =
                    apply_float_transform(v64, nd_ovr, scale_offset, reject_non_finite) as f32;
                *d = if reject_non_finite && !value.is_finite() {
                    f32::NAN
                } else {
                    value
                };
            }
        }
    }
}

impl CopyFloat for f64 {
    const NAN: Self = f64::NAN;
    const ZERO: Self = 0.0;
    const MAX: Self = f64::MAX;
    const MIN: Self = f64::MIN;
    #[inline(always)]
    fn is_finite(self) -> bool {
        self.is_finite()
    }
    #[inline(always)]
    fn is_nan(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn is_pos(self) -> bool {
        self > 0.0
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn get_band(data: &cogzilla_codec::BandData, idx: usize) -> Self {
        data.get_f64(idx)
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn from_i64(v: i64) -> Self {
        v as f64
    }
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        v as f64
    }

    #[inline(always)]
    fn copy_f32_rect(
        sdata: &[f32],
        g: RectCopyGeom,
        dst: &mut [f64],
        nd_ovr: Option<f64>,
        scale_offset: Option<(f64, f64)>,
        reject_non_finite: bool,
    ) {
        // Inline body (not per-element helper): avoids 2.8x slowdown observed in generic
        // x86-64 fat-LTO builds on the zonal f64 path.
        for dy in 0..g.copy_h {
            let srow = &sdata[(g.ly0 + dy) * g.src_stride + g.lx0..][..g.copy_w];
            let drow = &mut dst[(g.dst_y0 + dy) * g.dst_stride + g.dst_x0..][..g.copy_w];
            for (d, &v32) in drow.iter_mut().zip(srow) {
                let v = f64::from(v32);
                if (reject_non_finite && !v.is_finite()) || nd_ovr == Some(v) {
                    *d = f64::NAN;
                    continue;
                }
                *d = match scale_offset {
                    Some((sc, off)) if !v.is_nan() => v * sc + off,
                    _ => v,
                };
            }
        }
    }

    #[inline(always)]
    fn copy_f64_rect(
        sdata: &[f64],
        g: RectCopyGeom,
        dst: &mut [f64],
        nd_ovr: Option<f64>,
        scale_offset: Option<(f64, f64)>,
        reject_non_finite: bool,
    ) {
        copy_same_float_rect(sdata, g, dst, nd_ovr, scale_offset, reject_non_finite);
    }
}

#[inline(always)]
fn copy_uint_slice_rect<T: Copy + PartialEq + Into<F>, F: CopyFloat>(
    sdata: &[T],
    nd_t: Option<T>,
    g: RectCopyGeom,
    dst: &mut [F],
    nd_ovr: Option<f64>,
    scale_offset: Option<(f64, f64)>,
) {
    let raw_copy = nd_t.is_none() && nd_ovr.is_none() && scale_offset.is_none();
    for dy in 0..g.copy_h {
        let srow = &sdata[(g.ly0 + dy) * g.src_stride + g.lx0..][..g.copy_w];
        let drow = &mut dst[(g.dst_y0 + dy) * g.dst_stride + g.dst_x0..][..g.copy_w];
        if raw_copy {
            for (d, &s) in drow.iter_mut().zip(srow) {
                *d = s.into();
            }
        } else {
            for (d, &s) in drow.iter_mut().zip(srow) {
                if nd_t == Some(s) {
                    *d = F::NAN;
                    continue;
                }
                let v: F = s.into();
                if nd_ovr == Some(v.to_f64()) {
                    *d = F::NAN;
                    continue;
                }
                *d = match scale_offset {
                    Some((sc, off)) => v.scale_add(sc, off),
                    None => v,
                };
            }
        }
    }
}

fn copy_band_data_rect<F: CopyFloat>(
    data: &cogzilla_codec::BandData,
    g: RectCopyGeom,
    dst: &mut [F],
    nodata_override: Option<cogzilla_raster::ScalarValue>,
    scale_offset: Option<(f64, f64)>,
    reject_non_finite: bool,
) {
    use cogzilla_codec::BandData;

    if !validate_rect_copy_bounds(
        data,
        g.src_stride,
        g.lx0,
        g.ly0,
        g.copy_w,
        g.copy_h,
        dst.len(),
        g.dst_stride,
        g.dst_x0,
        g.dst_y0,
    ) {
        return;
    }

    let nd_scalar = nodata_override.filter(|nd| !nd.as_f64().is_nan());
    let nd_ovr = nd_scalar.map(cogzilla_raster::ScalarValue::as_f64);

    match data {
        BandData::F32(slab) => F::copy_f32_rect(
            slab.as_slice(),
            g,
            dst,
            nd_ovr,
            scale_offset,
            reject_non_finite,
        ),
        BandData::F64(sdata) => {
            F::copy_f64_rect(sdata, g, dst, nd_ovr, scale_offset, reject_non_finite)
        }
        BandData::I64 { .. } | BandData::U64 { .. } | BandData::ComplexF64 { .. } => {
            for dy in 0..g.copy_h {
                let s0 = (g.ly0 + dy) * g.src_stride + g.lx0;
                let drow = &mut dst[(g.dst_y0 + dy) * g.dst_stride + g.dst_x0..][..g.copy_w];
                for (dx, d) in drow.iter_mut().enumerate() {
                    let value: F = native_sample(data, s0 + dx, nd_scalar, scale_offset);
                    *d = if reject_non_finite && !value.is_finite() {
                        F::NAN
                    } else {
                        value
                    };
                }
            }
        }
        BandData::U16 {
            data: sdata,
            nodata,
        } => copy_uint_slice_rect(sdata, *nodata, g, dst, nd_ovr, scale_offset),
        BandData::U8 {
            data: sdata,
            nodata,
        } => copy_uint_slice_rect(sdata, *nodata, g, dst, nd_ovr, scale_offset),
        BandData::RgbU8Channel {
            rgb,
            channel,
            nodata,
        } => {
            let ch = *channel as usize;
            let nd_u8 = *nodata;
            let raw: &[u8] = rgb;
            let raw_copy = nd_u8.is_none() && nd_ovr.is_none() && scale_offset.is_none();
            for dy in 0..g.copy_h {
                let s_base = ((g.ly0 + dy) * g.src_stride + g.lx0) * 3 + ch;
                let drow = &mut dst[(g.dst_y0 + dy) * g.dst_stride + g.dst_x0..][..g.copy_w];
                if raw_copy {
                    for (i, d) in drow.iter_mut().enumerate() {
                        *d = F::from(raw[s_base + i * 3]);
                    }
                } else {
                    for (i, d) in drow.iter_mut().enumerate() {
                        let s = raw[s_base + i * 3];
                        *d = if nd_u8 == Some(s) {
                            F::NAN
                        } else {
                            apply_float_transform(F::from(s), nd_ovr, scale_offset, false)
                        };
                    }
                }
            }
        }
        BandData::ComplexF32 { .. } => {
            for dy in 0..g.copy_h {
                let s0 = (g.ly0 + dy) * g.src_stride + g.lx0;
                let drow = &mut dst[(g.dst_y0 + dy) * g.dst_stride + g.dst_x0..][..g.copy_w];
                for (i, d) in drow.iter_mut().enumerate() {
                    *d = apply_float_transform(
                        F::get_band(data, s0 + i),
                        nd_ovr,
                        scale_offset,
                        reject_non_finite,
                    );
                }
            }
        }
    }
}

/// Copy a rectangular sub-region `(lx0..lx0+copy_w, ly0..ly0+copy_h)` from a decoded `BandData`
/// tile into a destination `f32` buffer at `(dst_x0, dst_y0)` with `dst_stride`, applying both
/// internal `GDAL_NODATA` and optional `nodata_override` + `(scale, offset)` using hoisted
/// dtype-specialized loops.
///
/// When `reject_non_finite` is `true`, `±Inf` values are masked to `f32::NAN` (used by zonal
/// statistics); otherwise `F32` tiles without overrides copy via fast `copy_from_slice`.
#[allow(clippy::too_many_arguments)]
pub fn copy_band_data_rect_to_f32(
    data: &cogzilla_codec::BandData,
    src_stride: usize,
    lx0: usize,
    ly0: usize,
    copy_w: usize,
    copy_h: usize,
    dst: &mut [f32],
    dst_stride: usize,
    dst_x0: usize,
    dst_y0: usize,
    nodata_override: Option<f64>,
    scale_offset: Option<(f32, f32)>,
    reject_non_finite: bool,
) {
    copy_band_data_rect_to_f32_with_f64_scale(
        data,
        src_stride,
        lx0,
        ly0,
        copy_w,
        copy_h,
        dst,
        dst_stride,
        dst_x0,
        dst_y0,
        nodata_override,
        scale_offset.map(|(sc, off)| (f64::from(sc), f64::from(off))),
        reject_non_finite,
    );
}

/// Like [`copy_band_data_rect_to_f32`], retaining f64 coefficients until the final cast.
#[allow(clippy::too_many_arguments)]
pub fn copy_band_data_rect_to_f32_with_f64_scale(
    data: &cogzilla_codec::BandData,
    src_stride: usize,
    lx0: usize,
    ly0: usize,
    copy_w: usize,
    copy_h: usize,
    dst: &mut [f32],
    dst_stride: usize,
    dst_x0: usize,
    dst_y0: usize,
    nodata_override: Option<f64>,
    scale_offset: Option<(f64, f64)>,
    reject_non_finite: bool,
) {
    copy_band_data_rect_to_f32_with_f64_scale_scalar(
        data,
        src_stride,
        lx0,
        ly0,
        copy_w,
        copy_h,
        dst,
        dst_stride,
        dst_x0,
        dst_y0,
        nodata_override.map(cogzilla_raster::ScalarValue::F64),
        scale_offset,
        reject_non_finite,
    );
}

/// Like [`copy_band_data_rect_to_f32_with_f64_scale`], accepting an exact [`cogzilla_raster::ScalarValue`]
/// nodata override without rounding 64-bit integers above `2^53` (#3321).
#[allow(clippy::too_many_arguments)]
pub fn copy_band_data_rect_to_f32_with_f64_scale_scalar(
    data: &cogzilla_codec::BandData,
    src_stride: usize,
    lx0: usize,
    ly0: usize,
    copy_w: usize,
    copy_h: usize,
    dst: &mut [f32],
    dst_stride: usize,
    dst_x0: usize,
    dst_y0: usize,
    nodata_override: Option<cogzilla_raster::ScalarValue>,
    scale_offset: Option<(f64, f64)>,
    reject_non_finite: bool,
) {
    let g = RectCopyGeom {
        src_stride,
        lx0,
        ly0,
        copy_w,
        copy_h,
        dst_stride,
        dst_x0,
        dst_y0,
    };
    copy_band_data_rect(
        data,
        g,
        dst,
        nodata_override,
        scale_offset,
        reject_non_finite,
    );
}

/// Copy a rectangle `[lx0..lx0+copy_w) x [ly0..ly0+copy_h)` from a decoded `BandData` tile into
/// an `f64` destination buffer at `(dst_x0, dst_y0)` with row stride `dst_stride`, preserving
/// full `f64` precision for wide sample types (`uint32`/`int32`/`uint64`/`int64`/`float64`) and
/// comparing `nodata_override` at `f64` source precision.
///
/// When `reject_non_finite` is `true`, `±Inf` values are masked to `f64::NAN` (used by zonal
/// statistics); otherwise `F64` tiles without overrides copy via fast `copy_from_slice`.
#[allow(clippy::too_many_arguments)]
pub fn copy_band_data_rect_to_f64(
    data: &cogzilla_codec::BandData,
    src_stride: usize,
    lx0: usize,
    ly0: usize,
    copy_w: usize,
    copy_h: usize,
    dst: &mut [f64],
    dst_stride: usize,
    dst_x0: usize,
    dst_y0: usize,
    nodata_override: Option<f64>,
    scale_offset: Option<(f64, f64)>,
    reject_non_finite: bool,
) {
    let g = RectCopyGeom {
        src_stride,
        lx0,
        ly0,
        copy_w,
        copy_h,
        dst_stride,
        dst_x0,
        dst_y0,
    };
    copy_band_data_rect(
        data,
        g,
        dst,
        nodata_override.map(cogzilla_raster::ScalarValue::F64),
        scale_offset,
        reject_non_finite,
    );
}

#[inline(always)]
fn band_math_nan_to_num_float<F: CopyFloat>(v: F) -> F {
    if v.is_finite() {
        v
    } else if v.is_nan() {
        F::ZERO
    } else if v.is_pos() {
        F::MAX
    } else {
        F::MIN
    }
}

/// A band math result where every band it reads has a value: a number all the same, as
/// rio-tiler passes it through numpy's `nan_to_num` (zero for `0/0`, the largest number of
/// either sign for a division by zero), so only a missing input leaves a pixel missing.
pub fn band_math_nan_to_num(v: f32) -> f32 {
    band_math_nan_to_num_float(v)
}

/// Double-precision twin of [`band_math_nan_to_num`] for `f64` band-math evaluators.
pub fn band_math_nan_to_num_f64(v: f64) -> f64 {
    band_math_nan_to_num_float(v)
}

/// Per-band input tuple for [`band_math_blocks`]: `(blocks, nodata, scale_offset)`.
#[cfg(feature = "expr-vm")]
pub type BandMathBlockInput<'a, T = f32> =
    (&'a [Option<&'a DecodedBand>], Option<f64>, Option<(T, T)>);

/// One band of band math, block by block: for a terrain algorithm (hillshade, slope, ...)
/// over an expression's first output, read like any one band. `inputs` are the blocks of
/// each band `prog` reads, in its slot order (`prog.bands()`), each with the request's
/// `nodata` and the band's scale and offset; a pixel missing in any band is missing in the
/// result (`NaN`), as rio-tiler masks band math. Blocks missing in every band stay missing.
/// A spatial program needs neighbouring blocks, so block by block every pixel is missing.
#[cfg(feature = "expr-vm")]
pub fn band_math_blocks(
    prog: &crate::expr_vm::Program,
    inputs: &[BandMathBlockInput<'_>],
) -> Vec<Option<DecodedBand>> {
    let inputs: Vec<_> = inputs
        .iter()
        .map(|&(blocks, nd, scale)| (blocks, nd, scale.map(|(s, o)| (f64::from(s), f64::from(o)))))
        .collect();
    band_math_blocks_with_f64_scale(prog, &inputs)
}

/// Like [`band_math_blocks`], retaining f64 scale and offset for each input.
#[cfg(feature = "expr-vm")]
pub fn band_math_blocks_with_f64_scale(
    prog: &crate::expr_vm::Program,
    inputs: &[BandMathBlockInput<'_, f64>],
) -> Vec<Option<DecodedBand>> {
    use crate::expr_vm::{Program, RowScratch};
    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats};
    const RUN: usize = 64;
    let pointwise = match prog {
        Program::Pointwise(p) => Some(p),
        Program::Spatial(_) => None,
    };
    let slots = prog.bands().len();
    let use_row_vm = pointwise.is_some() && inputs.len() == slots;
    let blocks = inputs.iter().map(|(b, _, _)| b.len()).max().unwrap_or(0);
    let mut planes: Vec<Vec<f32>> = vec![Vec::new(); inputs.len()];
    let mut vm_scratch = RowScratch::<RUN>::new();
    let mut vals = vec![f32::NAN; if use_row_vm { 0 } else { slots }];
    (0..blocks)
        .map(|i| {
            let shape = inputs
                .iter()
                .find_map(|(b, _, _)| b.get(i).copied().flatten())
                .map(|band| (band.width, band.height))?;
            let (w, h) = (shape.0 as usize, shape.1 as usize);
            let n = w * h;
            let mut out = AlignedF32Slab::new_uninit(n);
            if use_row_vm
                && !inputs.is_empty()
                && inputs.iter().any(|(b, _, _)| {
                    b.get(i)
                        .copied()
                        .flatten()
                        .is_none_or(|band| band.stats.all_nodata)
                })
            {
                out.as_mut_slice().fill(f32::NAN);
                return Some(DecodedBand {
                    width: shape.0,
                    height: shape.1,
                    data: BandData::F32(out),
                    stats: BlockStats::ALL_NODATA,
                });
            }
            for (plane, (b, nodata, scale_offset)) in planes.iter_mut().zip(inputs) {
                plane.clear();
                plane.resize(n, f32::NAN);
                if let Some(band) = b.get(i).copied().flatten() {
                    let (bw, bh) = (band.width as usize, band.height as usize);
                    copy_band_data_rect_to_f32_with_f64_scale(
                        &band.data,
                        bw,
                        0,
                        0,
                        bw.min(w),
                        bh.min(h),
                        plane,
                        w,
                        0,
                        0,
                        *nodata,
                        *scale_offset,
                        true,
                    );
                }
            }
            let (mut min, mut max, mut any, mut all) =
                (f32::INFINITY, f32::NEG_INFINITY, false, true);
            let dst_all = out.as_mut_slice();
            if let (true, Some(prog)) = (use_row_vm, pointwise) {
                let plane_slices: Vec<&[f32]> = planes.iter().map(Vec::as_slice).collect();
                if prog
                    .eval_slices(&plane_slices, &mut vm_scratch, dst_all)
                    .is_err()
                {
                    dst_all.fill(f32::NAN);
                    all = false;
                } else {
                    for (px, o) in dst_all.iter_mut().enumerate() {
                        let v = if plane_slices.iter().any(|p| p[px].is_nan()) {
                            f32::NAN
                        } else {
                            band_math_nan_to_num(*o)
                        };
                        *o = v;
                        if v.is_nan() {
                            all = false;
                        } else {
                            any = true;
                            min = min.min(v);
                            max = max.max(v);
                        }
                    }
                }
            } else {
                for (px, o) in dst_all.iter_mut().enumerate() {
                    let missing = planes.iter().any(|plane| plane[px].is_nan());
                    for (v, plane) in vals.iter_mut().zip(&planes) {
                        *v = plane[px];
                    }
                    *o = match pointwise {
                        Some(prog) if !missing => band_math_nan_to_num(prog.eval(&vals)),
                        _ => f32::NAN,
                    };
                    if o.is_nan() {
                        all = false;
                    } else {
                        any = true;
                        min = min.min(*o);
                        max = max.max(*o);
                    }
                }
            }
            Some(DecodedBand {
                width: shape.0,
                height: shape.1,
                data: BandData::F32(out),
                stats: if any {
                    BlockStats {
                        all_nodata: false,
                        no_nodata: all,
                        min,
                        max,
                    }
                } else {
                    BlockStats::ALL_NODATA
                },
            })
        })
        .collect()
}

#[cfg(test)]
mod tests;
