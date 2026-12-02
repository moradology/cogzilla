//! Checked raster block decoding with typed nodata and 1-based band access.

use cogzilla_raster::{BandIndex, Sample, SampleType, SampleValue, Size};

use crate::{
    BlockLayout, CodecError, DecodedBand, DecodedTile, PlanarConfig, TileNodata,
    alpha_channel_index, decode_tile_rows_with_nodata,
};

/// Options for [`decode_block`], carrying the actual stored row count and optional typed nodata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockDecodeOptions {
    actual_rows: u32,
    nodata: Option<SampleValue>,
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
        }
    }

    /// Configure a typed nodata sentinel value for this block.
    #[inline]
    pub const fn with_nodata(mut self, nodata: SampleValue) -> Self {
        self.nodata = Some(nodata);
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
}

/// Decoded raster tile or strip returned by [`decode_block`], providing block-local 1-based
/// [`BandIndex`] access and native typed [`Sample`] reads with preserved nodata values.
#[derive(Debug)]
pub struct DecodedBlock {
    tile: DecodedTile,
    sample_type: SampleType,
    nodata: Option<SampleValue>,
    alpha_band: Option<usize>,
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
        let nodata = if self.alpha_band == Some(zero_idx) {
            None
        } else {
            self.nodata
        };
        Some(DecodedBlockBand {
            band,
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
    /// Samples matching the configured typed nodata sentinel preserve their exact underlying
    /// [`SampleValue`] with `valid: false`.
    #[inline]
    pub fn sample(&self, index: usize) -> Option<Sample> {
        let raw = self.band.data.sample(index)?;
        let (value, base_valid) = to_native_sample(self.sample_type, raw);
        let valid = base_valid && !self.nodata.is_some_and(|nd| sample_matches_nodata(value, nd));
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
/// every sample type (including values on either side of the `f32` precision boundary and the
/// configured typed nodata sentinel) and returns a [`DecodedBlock`] with 1-based [`BandIndex`]
/// access.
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

    // Decode without substituting nodata values with NaN so `DecodedBlockBand::sample` preserves
    // the exact typed nodata sentinel while reporting `valid: false`.
    let tile = decode_tile_rows_with_nodata(bytes, layout, TileNodata::default(), opts.actual_rows)?;
    let alpha_band = if layout.planar_config == PlanarConfig::Chunky {
        alpha_channel_index(tile.bands.len(), &layout.extra_samples)
    } else {
        None
    };

    Ok(DecodedBlock {
        tile,
        sample_type: layout.sample_type,
        nodata: opts.nodata,
        alpha_band,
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
            ((ar.is_nan() && br.is_nan()) || ar == br)
                && ((ai.is_nan() && bi.is_nan()) || ai == bi)
        }
        (SampleValue::ComplexF64(ar, ai), SampleValue::ComplexF64(br, bi)) => {
            ((ar.is_nan() && br.is_nan()) || ar == br)
                && ((ai.is_nan() && bi.is_nan()) || ai == bi)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ByteOrder, Compression, Predictor};

    fn make_layout(
        width: u32,
        height: u32,
        sample_type: SampleType,
        samples_per_pixel: u16,
    ) -> BlockLayout {
        BlockLayout {
            tile_width: width,
            tile_height: height,
            sample_type,
            samples_per_pixel,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: 1,
            extra_samples: vec![],
            jpeg_tables: None,
            is_stripped: true,
        }
    }

    #[test]
    fn decode_block_rejects_invalid_actual_rows_and_out_of_range_band() {
        let layout = make_layout(2, 2, SampleType::Uint16, 1);
        let bytes: Vec<u8> = [10u16, 20].into_iter().flat_map(u16::to_le_bytes).collect();

        assert!(matches!(
            decode_block(&bytes, &layout, &BlockDecodeOptions::new(0)),
            Err(CodecError::SizeMismatch { expected: 2, got: 0 })
        ));
        assert!(matches!(
            decode_block(&bytes, &layout, &BlockDecodeOptions::new(3)),
            Err(CodecError::SizeMismatch { expected: 2, got: 3 })
        ));

        let block = decode_block(&bytes, &layout, &BlockDecodeOptions::new(1)).unwrap();
        assert_eq!(block.band_count(), 1);
        assert_eq!(block.sample_type(), SampleType::Uint16);
        assert!(block.band(BandIndex::new(1).unwrap()).is_some());
        assert!(block.band(BandIndex::new(2).unwrap()).is_none());
    }

    #[test]
    fn decode_block_preserves_typed_nodata_across_integer_and_float_dtypes() {
        // Int8
        let layout_i8 = make_layout(2, 1, SampleType::Int8, 1);
        let bytes_i8 = vec![(-128i8) as u8, 42u8];
        let opts_i8 = BlockDecodeOptions::new(1).with_nodata(SampleValue::I8(-128));
        let block_i8 = decode_block(&bytes_i8, &layout_i8, &opts_i8).unwrap();
        let b_i8 = block_i8.band(BandIndex::new(1).unwrap()).unwrap();
        assert_eq!(
            b_i8.sample(0),
            Some(Sample {
                value: SampleValue::I8(-128),
                valid: false
            })
        );
        assert_eq!(
            b_i8.sample(1),
            Some(Sample {
                value: SampleValue::I8(42),
                valid: true
            })
        );
        assert_eq!(b_i8.sample(2), None);

        // Int16
        let layout_i16 = make_layout(2, 1, SampleType::Int16, 1);
        let bytes_i16: Vec<u8> = [-9999i16, 0]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        let opts_i16 = BlockDecodeOptions::new(1).with_nodata(SampleValue::I16(-9999));
        let block_i16 = decode_block(&bytes_i16, &layout_i16, &opts_i16).unwrap();
        let b_i16 = block_i16.band(BandIndex::new(1).unwrap()).unwrap();
        assert_eq!(
            b_i16.sample(0),
            Some(Sample {
                value: SampleValue::I16(-9999),
                valid: false
            })
        );
        assert_eq!(
            b_i16.sample(1),
            Some(Sample {
                value: SampleValue::I16(0),
                valid: true
            })
        );

        // Int32 beyond f32 precision boundary
        let layout_i32 = make_layout(2, 1, SampleType::Int32, 1);
        let bytes_i32: Vec<u8> = [-16_777_216i32, -16_777_217]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let opts_i32 = BlockDecodeOptions::new(1).with_nodata(SampleValue::I32(-16_777_217));
        let block_i32 = decode_block(&bytes_i32, &layout_i32, &opts_i32).unwrap();
        let b_i32 = block_i32.band(BandIndex::new(1).unwrap()).unwrap();
        assert_eq!(
            b_i32.sample(0),
            Some(Sample {
                value: SampleValue::I32(-16_777_216),
                valid: true
            })
        );
        assert_eq!(
            b_i32.sample(1),
            Some(Sample {
                value: SampleValue::I32(-16_777_217),
                valid: false
            })
        );

        // Uint64 beyond f64 precision boundary
        let layout_u64 = make_layout(2, 1, SampleType::Uint64, 1);
        let bytes_u64: Vec<u8> = [9_007_199_254_740_992u64, 9_007_199_254_740_993]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
        let opts_u64 =
            BlockDecodeOptions::new(1).with_nodata(SampleValue::U64(9_007_199_254_740_993));
        let block_u64 = decode_block(&bytes_u64, &layout_u64, &opts_u64).unwrap();
        let b_u64 = block_u64.band(BandIndex::new(1).unwrap()).unwrap();
        assert_eq!(
            b_u64.sample(0),
            Some(Sample {
                value: SampleValue::U64(9_007_199_254_740_992),
                valid: true
            })
        );
        assert_eq!(
            b_u64.sample(1),
            Some(Sample {
                value: SampleValue::U64(9_007_199_254_740_993),
                valid: false
            })
        );

        // Float32 sentinel + NaN
        let layout_f32 = make_layout(3, 1, SampleType::Float32, 1);
        let bytes_f32: Vec<u8> = [-9999.0f32, 0.0, f32::NAN]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let opts_f32 = BlockDecodeOptions::new(1).with_nodata(SampleValue::F32(-9999.0));
        let block_f32 = decode_block(&bytes_f32, &layout_f32, &opts_f32).unwrap();
        let b_f32 = block_f32.band(BandIndex::new(1).unwrap()).unwrap();
        assert_eq!(
            b_f32.sample(0),
            Some(Sample {
                value: SampleValue::F32(-9999.0),
                valid: false
            })
        );
        assert_eq!(
            b_f32.sample(1),
            Some(Sample {
                value: SampleValue::F32(0.0),
                valid: true
            })
        );
        let nan_sample = b_f32.sample(2).unwrap();
        assert!(!nan_sample.valid);
        assert!(matches!(nan_sample.value, SampleValue::F32(v) if v.is_nan()));
    }

    #[test]
    fn decode_block_multiband_partial_strip_and_validity() {
        let layout = make_layout(2, 4, SampleType::Uint8, 3);
        // 2x2 partial strip, 3 chunky bands (RGB): 4 pixels * 3 = 12 bytes
        let bytes = vec![10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255];
        let opts = BlockDecodeOptions::new(2).with_nodata(SampleValue::U8(255));
        let block = decode_block(&bytes, &layout, &opts).unwrap();
        assert_eq!(block.band_count(), 3);

        let b1 = block.band(BandIndex::new(1).unwrap()).unwrap();
        let b2 = block.band(BandIndex::new(2).unwrap()).unwrap();
        let b3 = block.band(BandIndex::new(3).unwrap()).unwrap();
        assert_eq!(b1.size(), Size::new(2, 2));
        assert_eq!(b2.size(), Size::new(2, 2));
        assert_eq!(b3.size(), Size::new(2, 2));
        assert_eq!(b1.len(), 4);
        assert!(!b1.is_empty());

        assert_eq!(
            b1.sample(1),
            Some(Sample {
                value: SampleValue::U8(255),
                valid: false
            })
        );
        assert_eq!(b1.is_valid(1), Some(false));
        assert_eq!(b2.is_valid(2), Some(false));
        assert_eq!(b3.is_valid(3), Some(false));
        assert_eq!(b3.is_valid(0), Some(true));
        assert_eq!(b3.is_valid(4), None);
        assert!(block.band(BandIndex::new(4).unwrap()).is_none());
    }
}
