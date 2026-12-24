//! Checked raster block decoding with typed nodata and 1-based band access.

use std::ops::Range;

use cogzilla_raster::{BandIndex, Sample, SampleType, SampleValue, Size};

use crate::{
    BlockLayout, CodecError, DecodedBand, DecodedTile, PlanarConfig, TileDecodeMode, TileNodata,
    alpha_channel_index, alpha_masked_bands, decode_tile_rows_exact_impl,
};

/// Options for [`decode_block`], carrying the actual stored row count, optional typed nodata,
/// and whether chunky `ExtraSamples` alpha masking should be applied to color bands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockDecodeOptions {
    actual_rows: u32,
    nodata: Option<SampleValue>,
    apply_alpha_mask: bool,
}

impl BlockDecodeOptions {
    /// Construct decode options for a block storing `actual_rows` rows.
    ///
    /// For a full tile or strip this equals `layout.tile_height`; for the final partial strip of
    /// a stripped TIFF it is `< layout.tile_height`.
    #[inline]
    pub const fn new(actual_rows: u32) -> Self {
        Self {
            actual_rows,
            nodata: None,
            apply_alpha_mask: true,
        }
    }

    /// Configure a typed nodata sentinel value for this block.
    #[inline]
    pub const fn with_nodata(mut self, nodata: SampleValue) -> Self {
        self.nodata = Some(nodata);
        self
    }

    /// Control whether a chunky `ExtraSamples` alpha band masks the bands it governs
    /// ([`alpha_masked_bands`]; `alpha <= 0` or `NaN` -> `valid: false`). Defaults to `true`; set
    /// to `false` when an internal transparency mask IFD has precedence over alpha. A nodata
    /// sentinel replaces alpha in any case, as in GDAL.
    #[inline]
    pub const fn with_apply_alpha_mask(mut self, apply_alpha_mask: bool) -> Self {
        self.apply_alpha_mask = apply_alpha_mask;
        self
    }

    /// Return the configured actual stored row count.
    #[inline]
    pub const fn actual_rows(&self) -> u32 {
        self.actual_rows
    }

    /// Return the configured typed nodata sentinel, if any.
    #[inline]
    pub const fn nodata(&self) -> Option<SampleValue> {
        self.nodata
    }

    /// Return whether chunky `ExtraSamples` alpha masking is enabled.
    #[inline]
    pub const fn apply_alpha_mask(&self) -> bool {
        self.apply_alpha_mask
    }
}

/// Decoded raster tile or strip returned by [`decode_block`], providing block-local 1-based
/// [`BandIndex`] access and native typed [`Sample`] reads with preserved nodata values.
#[derive(Debug)]
pub struct DecodedBlock {
    tile: DecodedTile,
    sample_type: SampleType,
    nodata: Option<SampleValue>,
    alpha_band: Option<usize>,
    alpha_masked: Range<usize>,
}

impl DecodedBlock {
    /// Number of decoded bands stored in this block.
    #[inline]
    pub fn band_count(&self) -> usize {
        self.tile.bands.len()
    }

    /// Native [`SampleType`] of this block's samples.
    #[inline]
    pub const fn sample_type(&self) -> SampleType {
        self.sample_type
    }

    /// Borrow a single band by 1-based block-local [`BandIndex`], or `None` if out of range.
    #[inline]
    pub fn band(&self, index: BandIndex) -> Option<DecodedBlockBand<'_>> {
        let zero_idx = usize::from(index.zero_based());
        let band = self.tile.bands.get(zero_idx)?;
        let is_alpha_band = self.alpha_band == Some(zero_idx);
        let nodata = if is_alpha_band { None } else { self.nodata };
        let alpha = if self.alpha_masked.contains(&zero_idx) {
            self.alpha_band.and_then(|ai| self.tile.bands.get(ai))
        } else {
            None
        };
        Some(DecodedBlockBand {
            band,
            alpha,
            sample_type: self.sample_type,
            nodata,
        })
    }
}

/// Borrowed view of one band inside a [`DecodedBlock`], exposing its decoded [`Size`] and
/// checked native typed [`Sample`] reads.
#[derive(Debug, Clone, Copy)]
pub struct DecodedBlockBand<'a> {
    band: &'a DecodedBand,
    alpha: Option<&'a DecodedBand>,
    sample_type: SampleType,
    nodata: Option<SampleValue>,
}

impl<'a> DecodedBlockBand<'a> {
    /// Decoded dimensions `(width, height)` of this band in pixels.
    #[inline]
    pub fn size(&self) -> Size {
        Size::new(self.band.width, self.band.height)
    }

    /// Number of pixels in this band (`size().width * size().height`).
    #[inline]
    pub fn len(&self) -> usize {
        self.band.data.len()
    }

    /// Returns `true` when this band contains zero pixels.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.band.data.is_empty()
    }

    /// Native [`SampleType`] of this band's samples.
    #[inline]
    pub const fn sample_type(&self) -> SampleType {
        self.sample_type
    }

    /// Checked native typed read of pixel `index`, returning its [`SampleValue`] and separate
    /// validity flag, or `None` if `index` is out of bounds.
    ///
    /// Samples matching the configured typed nodata sentinel or masked by an active chunky alpha
    /// channel preserve their exact underlying [`SampleValue`] with `valid: false`.
    #[inline]
    pub fn sample(&self, index: usize) -> Option<Sample> {
        let raw = self.band.data.sample(index)?;
        let (value, base_valid) = to_native_sample(self.sample_type, raw);
        let alpha_valid = match self.alpha {
            Some(alpha_band) => alpha_band.data.get_f64(index) > 0.0,
            None => true,
        };
        let valid = base_valid
            && alpha_valid
            && !self
                .nodata
                .is_some_and(|nd| sample_matches_nodata(value, nd));
        Some(Sample { value, valid })
    }

    /// Returns `Some(true)` if pixel `index` is valid, `Some(false)` if it is nodata, masked, or
    /// non-finite, or `None` if `index` is out of bounds.
    #[inline]
    pub fn is_valid(&self, index: usize) -> Option<bool> {
        self.sample(index).map(|s| s.valid)
    }
}

/// Decompress and decode a single raster tile or strip described by `layout` using checked
/// [`BlockDecodeOptions`].
///
/// Unlike [`crate::decode_tile_rows`], this API preserves the exact native [`SampleValue`] for
/// every sample type (including values on either side of the `f32` precision boundary, transparent
/// alpha pixels, and the configured typed nodata sentinel) and returns a [`DecodedBlock`] with
/// 1-based [`BandIndex`] access.
pub fn decode_block(
    bytes: &[u8],
    layout: &BlockLayout,
    opts: &BlockDecodeOptions,
) -> Result<DecodedBlock, CodecError> {
    if layout.sample_type == SampleType::Bool {
        return Err(CodecError::Unsupported(
            "Bool sample type is not supported by TIFF block decoding".into(),
        ));
    }
    if opts.actual_rows == 0 || opts.actual_rows > layout.tile_height {
        return Err(CodecError::SizeMismatch {
            expected: layout.tile_height as usize,
            got: opts.actual_rows as usize,
        });
    }

    // Decode without substituting nodata or zero-alpha values with NaN so
    // `DecodedBlockBand::sample` preserves the exact native SampleValue while reporting
    // `valid: false` separately, while preserving intrinsic LERC validity bitmaps.
    let tile = decode_tile_rows_exact_impl(
        bytes,
        layout,
        TileNodata::default(),
        opts.actual_rows,
        TileDecodeMode::Native,
    )?;
    let alpha_band = if layout.planar_config == PlanarConfig::Chunky {
        alpha_channel_index(tile.bands.len(), &layout.extra_samples)
    } else {
        None
    };

    let nodata_replaces_alpha = opts
        .nodata
        .is_some_and(|nd| nodata_matches_sample_type(nd, layout.sample_type));
    let alpha_masked = if opts.apply_alpha_mask && !nodata_replaces_alpha && alpha_band.is_some() {
        alpha_masked_bands(tile.bands.len(), &layout.extra_samples)
    } else {
        0..0
    };

    Ok(DecodedBlock {
        tile,
        sample_type: layout.sample_type,
        nodata: opts.nodata,
        alpha_band,
        alpha_masked,
    })
}

#[inline]
fn to_native_sample(sample_type: SampleType, raw: Sample) -> (SampleValue, bool) {
    match sample_type {
        SampleType::Bool | SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint8 => {
            match raw.value {
                SampleValue::U8(v) => (SampleValue::U8(v), raw.valid),
                SampleValue::F32(v) if v.is_nan() => (SampleValue::U8(0), false),
                SampleValue::F32(v) => (SampleValue::U8(v as u8), raw.valid),
                other => (other, raw.valid),
            }
        }
        SampleType::Int8 => match raw.value {
            SampleValue::I8(v) => (SampleValue::I8(v), raw.valid),
            SampleValue::F32(v) if v.is_nan() => (SampleValue::I8(0), false),
            SampleValue::F32(v) => (SampleValue::I8(v as i8), raw.valid),
            other => (other, raw.valid),
        },
        SampleType::Uint12 | SampleType::Uint16 => match raw.value {
            SampleValue::U16(v) => (SampleValue::U16(v), raw.valid),
            SampleValue::F32(v) if v.is_nan() => (SampleValue::U16(0), false),
            SampleValue::F32(v) => (SampleValue::U16(v as u16), raw.valid),
            other => (other, raw.valid),
        },
        SampleType::Int16 => match raw.value {
            SampleValue::I16(v) => (SampleValue::I16(v), raw.valid),
            SampleValue::F32(v) if v.is_nan() => (SampleValue::I16(0), false),
            SampleValue::F32(v) => (SampleValue::I16(v as i16), raw.valid),
            other => (other, raw.valid),
        },
        SampleType::Uint32 => match raw.value {
            SampleValue::U32(v) => (SampleValue::U32(v), raw.valid),
            SampleValue::F64(v) if v.is_nan() => (SampleValue::U32(0), false),
            SampleValue::F64(v) => (SampleValue::U32(v as u32), raw.valid),
            SampleValue::F32(v) if v.is_nan() => (SampleValue::U32(0), false),
            SampleValue::F32(v) => (SampleValue::U32(v as u32), raw.valid),
            other => (other, raw.valid),
        },
        SampleType::Int32 => match raw.value {
            SampleValue::I32(v) => (SampleValue::I32(v), raw.valid),
            SampleValue::F64(v) if v.is_nan() => (SampleValue::I32(0), false),
            SampleValue::F64(v) => (SampleValue::I32(v as i32), raw.valid),
            SampleValue::F32(v) if v.is_nan() => (SampleValue::I32(0), false),
            SampleValue::F32(v) => (SampleValue::I32(v as i32), raw.valid),
            other => (other, raw.valid),
        },
        SampleType::Uint64
        | SampleType::Int64
        | SampleType::Float16
        | SampleType::Float32
        | SampleType::Float64
        | SampleType::CInt16
        | SampleType::CInt32
        | SampleType::CFloat32
        | SampleType::CFloat64 => (raw.value, raw.valid),
    }
}

#[inline]
fn nodata_matches_sample_type(nodata: SampleValue, sample_type: SampleType) -> bool {
    match sample_type {
        SampleType::Bool | SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint8 => {
            matches!(nodata, SampleValue::U8(_))
        }
        SampleType::Int8 => matches!(nodata, SampleValue::I8(_)),
        SampleType::Uint12 | SampleType::Uint16 => matches!(nodata, SampleValue::U16(_)),
        SampleType::Int16 => matches!(nodata, SampleValue::I16(_)),
        SampleType::Uint32 => matches!(nodata, SampleValue::U32(_)),
        SampleType::Int32 => matches!(nodata, SampleValue::I32(_)),
        SampleType::Uint64 => matches!(nodata, SampleValue::U64(_)),
        SampleType::Int64 => matches!(nodata, SampleValue::I64(_)),
        SampleType::Float16 | SampleType::Float32 => matches!(nodata, SampleValue::F32(_)),
        SampleType::Float64 => matches!(nodata, SampleValue::F64(_)),
        SampleType::CInt16 => matches!(
            nodata,
            SampleValue::ComplexF32(re, im)
                if re.is_finite()
                    && im.is_finite()
                    && re.fract() == 0.0
                    && im.fract() == 0.0
                    && (f32::from(i16::MIN)..=f32::from(i16::MAX)).contains(&re)
                    && (f32::from(i16::MIN)..=f32::from(i16::MAX)).contains(&im)
        ),
        SampleType::CInt32 => matches!(
            nodata,
            SampleValue::ComplexF64(re, im)
                if re.is_finite()
                    && im.is_finite()
                    && re.fract() == 0.0
                    && im.fract() == 0.0
                    && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&re)
                    && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&im)
        ),
        SampleType::CFloat32 => matches!(nodata, SampleValue::ComplexF32(_, _)),
        SampleType::CFloat64 => matches!(nodata, SampleValue::ComplexF64(_, _)),
    }
}

#[inline]
fn sample_matches_nodata(value: SampleValue, nodata: SampleValue) -> bool {
    match (value, nodata) {
        (SampleValue::U8(a), SampleValue::U8(b)) => a == b,
        (SampleValue::I8(a), SampleValue::I8(b)) => a == b,
        (SampleValue::U16(a), SampleValue::U16(b)) => a == b,
        (SampleValue::I16(a), SampleValue::I16(b)) => a == b,
        (SampleValue::U32(a), SampleValue::U32(b)) => a == b,
        (SampleValue::I32(a), SampleValue::I32(b)) => a == b,
        (SampleValue::U64(a), SampleValue::U64(b)) => a == b,
        (SampleValue::I64(a), SampleValue::I64(b)) => a == b,
        (SampleValue::F32(a), SampleValue::F32(b)) => (a.is_nan() && b.is_nan()) || a == b,
        (SampleValue::F64(a), SampleValue::F64(b)) => (a.is_nan() && b.is_nan()) || a == b,
        (SampleValue::ComplexF32(ar, ai), SampleValue::ComplexF32(br, bi)) => {
            ((ar.is_nan() && br.is_nan()) || ar == br) && ((ai.is_nan() && bi.is_nan()) || ai == bi)
        }
        (SampleValue::ComplexF64(ar, ai), SampleValue::ComplexF64(br, bi)) => {
            ((ar.is_nan() && br.is_nan()) || ar == br) && ((ai.is_nan() && bi.is_nan()) || ai == bi)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests;
