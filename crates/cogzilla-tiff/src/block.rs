//! Checked TIFF block descriptors and typed band decoding.

use cogzilla_codec::{
    BlockDecodeOptions, BlockLayout, CodecError, DecodedBlock, MaskBlockLayout, PlanarConfig,
    decode_block, decode_mask_tile_rows,
};
use cogzilla_raster::{BandIndex, ByteRange, Sample, SampleType, SampleValue, Size};

use crate::{CogIndex, TiffError, TileLocation};

/// Checked descriptor for a single band of a populated TIFF tile or strip, produced by
/// [`CogIndex::block`].
///
/// Carries the block's byte range, optional internal transparency mask range, codec layout,
/// actual stored row count (which may be less than `layout.tile_height` on the final partial
/// strip of a stripped TIFF), and exact typed nodata sentinel so callers can fetch byte ranges
/// using any I/O strategy and decode with [`Self::decode`] or [`Self::decode_from_slice`].
#[derive(Debug, Clone, Copy)]
pub struct TiffBlock<'a> {
    ifd_index: usize,
    coord: (u32, u32),
    band: BandIndex,
    range: ByteRange,
    mask_range: Option<ByteRange>,
    layout: &'a BlockLayout,
    mask_layout: Option<&'a MaskBlockLayout>,
    stored_rows: u32,
    mask_rows: u32,
    sparse_mask: bool,
    nodata: Option<SampleValue>,
}

impl<'a> TiffBlock<'a> {
    /// Zero-based IFD index in the parent [`CogIndex`].
    #[inline]
    pub const fn ifd_index(&self) -> usize {
        self.ifd_index
    }

    /// Block grid coordinate `(tx, ty)` within the IFD.
    #[inline]
    pub const fn coord(&self) -> (u32, u32) {
        self.coord
    }

    /// Selected 1-based image [`BandIndex`].
    #[inline]
    pub const fn band(&self) -> BandIndex {
        self.band
    }

    /// Half-open byte range `[start, end)` of the compressed tile or strip payload in the TIFF stream.
    #[inline]
    pub const fn range(&self) -> ByteRange {
        self.range
    }

    /// Half-open byte range of the corresponding internal transparency mask tile or strip, if any.
    #[inline]
    pub const fn mask_range(&self) -> Option<ByteRange> {
        self.mask_range
    }

    /// Codec layout of this tile or strip.
    #[inline]
    pub const fn layout(&self) -> &'a BlockLayout {
        self.layout
    }

    /// Codec layout of the paired internal transparency mask IFD, if any.
    #[inline]
    pub const fn mask_layout(&self) -> Option<&'a MaskBlockLayout> {
        self.mask_layout
    }

    /// Actual number of rows stored in this block (`< layout.tile_height` on a partial final strip).
    #[inline]
    pub const fn stored_rows(&self) -> u32 {
        self.stored_rows
    }

    /// Exact typed nodata sentinel resolved from the parent [`CogIndex`], if any.
    #[inline]
    pub const fn nodata(&self) -> Option<SampleValue> {
        self.nodata
    }

    /// Build the [`BlockDecodeOptions`] passed to [`cogzilla_codec::decode_block`].
    #[inline]
    pub const fn decode_options(&self) -> BlockDecodeOptions {
        let opts = BlockDecodeOptions::new(self.stored_rows);
        match self.nodata {
            Some(nd) => opts.with_nodata(nd),
            None => opts,
        }
    }

    /// Decode this block from externally fetched `sample_bytes` (for [`Self::range`]) and optional
    /// `mask_bytes` (for [`Self::mask_range`]).
    ///
    /// Returns [`CodecError::Unsupported`] if this block has an internal transparency mask range
    /// (`self.mask_range().is_some()`) and `mask_bytes` is `None`.
    pub fn decode(
        &self,
        sample_bytes: &[u8],
        mask_bytes: Option<&[u8]>,
    ) -> Result<DecodedTiffBand, CodecError> {
        let opts = self.decode_options();
        let decoded = decode_block(sample_bytes, self.layout, &opts)?;
        let mask = match (self.mask_layout, self.mask_range, mask_bytes) {
            (Some(mask_layout), Some(_), Some(mbytes)) => {
                Some(decode_mask_tile_rows(mbytes, mask_layout, self.mask_rows)?)
            }
            (Some(_), Some(_), None) => {
                return Err(CodecError::Unsupported(
                    "block has an internal transparency mask; pass mask bytes from mask_range()"
                        .into(),
                ));
            }
            _ => None,
        };
        let block_band = match self.layout.planar_config {
            PlanarConfig::Chunky => self.band,
            PlanarConfig::Planar => BandIndex::new(1).ok_or_else(|| {
                CodecError::Unsupported("invalid planar block band index".into())
            })?,
        };
        Ok(DecodedTiffBand {
            block: decoded,
            block_band,
            mask,
            all_masked: self.sparse_mask,
        })
    }

    /// Resolve [`Self::range`] (and [`Self::mask_range`] when present) from a contiguous in-memory
    /// TIFF buffer and decode via [`Self::decode`].
    ///
    /// Returns [`TiffError::NeedMoreBytes`] if `bytes` is truncated before the end of the sample
    /// or mask byte range.
    pub fn decode_from_slice(&self, bytes: &[u8]) -> Result<DecodedTiffBand, TiffError> {
        let sample_bytes = self.range.slice(bytes).ok_or(TiffError::NeedMoreBytes {
            required: self.range.end,
            available: bytes.len() as u64,
        })?;
        let mask_bytes = match self.mask_range {
            Some(mrange) => Some(mrange.slice(bytes).ok_or(TiffError::NeedMoreBytes {
                required: mrange.end,
                available: bytes.len() as u64,
            })?),
            None => None,
        };
        self.decode(sample_bytes, mask_bytes).map_err(TiffError::from)
    }
}

/// Decoded single band of a TIFF tile or strip returned by [`TiffBlock::decode`] and
/// [`TiffBlock::decode_from_slice`].
///
/// Exposes checked native typed [`Sample`] reads that preserve exact sample precision (including
/// 32-bit and 64-bit integer values beyond the `f32`/`f64` significand boundary) alongside
/// combined nodata, alpha, and internal-mask validity.
#[derive(Debug)]
pub struct DecodedTiffBand {
    block: DecodedBlock,
    block_band: BandIndex,
    mask: Option<Vec<u8>>,
    all_masked: bool,
}

impl DecodedTiffBand {
    /// Decoded dimensions `(width, height)` of this band in pixels.
    #[inline]
    pub fn size(&self) -> Size {
        self.block
            .band(self.block_band)
            .map_or(Size::new(0, 0), |b| b.size())
    }

    /// Number of pixels in this decoded band (`size().width * size().height`).
    #[inline]
    pub fn len(&self) -> usize {
        self.block.band(self.block_band).map_or(0, |b| b.len())
    }

    /// Returns `true` when this band contains zero pixels.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Native [`SampleType`] of this band's samples.
    #[inline]
    pub const fn sample_type(&self) -> SampleType {
        self.block.sample_type()
    }

    /// Checked native typed read of pixel `index`, returning its exact [`SampleValue`] and
    /// combined validity flag, or `None` if `index` is out of bounds.
    ///
    /// Samples matching the configured typed nodata sentinel or masked by an internal transparency
    /// mask IFD preserve their underlying [`SampleValue`] with `valid: false`.
    #[inline]
    pub fn sample(&self, index: usize) -> Option<Sample> {
        let mut sample = self.block.band(self.block_band)?.sample(index)?;
        if self.all_masked {
            sample.valid = false;
        } else if let Some(ref mask) = self.mask
            && mask.get(index).copied().unwrap_or(0) == 0
        {
            sample.valid = false;
        }
        Some(sample)
    }

    /// Returns `Some(true)` if pixel `index` is valid, `Some(false)` if it is nodata, masked, or
    /// non-finite, or `None` if `index` is out of bounds.
    #[inline]
    pub fn is_valid(&self, index: usize) -> Option<bool> {
        self.sample(index).map(|s| s.valid)
    }
}

impl CogIndex {
    /// Resolve the `GDAL_NODATA` sentinel as an exact typed [`SampleValue`] for `sample_type`,
    /// preserving full integer precision without lossy `f32` rounding.
    pub fn typed_nodata(&self, sample_type: SampleType) -> Option<SampleValue> {
        match sample_type {
            SampleType::Bool | SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint8 => {
                let v = self
                    .nodata_u64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_u64_from_f64))?;
                u8::try_from(v).ok().map(SampleValue::U8)
            }
            SampleType::Int8 => {
                let v = self
                    .nodata_i64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_i64_from_f64))?;
                i8::try_from(v).ok().map(SampleValue::I8)
            }
            SampleType::Uint12 | SampleType::Uint16 => {
                let v = self
                    .nodata_u64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_u64_from_f64))?;
                u16::try_from(v).ok().map(SampleValue::U16)
            }
            SampleType::Int16 => {
                let v = self
                    .nodata_i64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_i64_from_f64))?;
                i16::try_from(v).ok().map(SampleValue::I16)
            }
            SampleType::Uint32 => {
                let v = self
                    .nodata_u64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_u64_from_f64))?;
                u32::try_from(v).ok().map(SampleValue::U32)
            }
            SampleType::Int32 => {
                let v = self
                    .nodata_i64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_i64_from_f64))?;
                i32::try_from(v).ok().map(SampleValue::I32)
            }
            SampleType::Uint64 => {
                let v = self
                    .nodata_u64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_u64_from_f64))?;
                Some(SampleValue::U64(v))
            }
            SampleType::Int64 => {
                let v = self
                    .nodata_i64
                    .or_else(|| self.nodata_f64.and_then(cogzilla_raster::exact_i64_from_f64))?;
                Some(SampleValue::I64(v))
            }
            SampleType::Float16 => self
                .nodata
                .or_else(|| self.nodata_f64.map(|v| v as f32))
                .map(|v| SampleValue::F32(cogzilla_codec::quantize_f16_nodata(v))),
            SampleType::Float32 => self
                .nodata
                .or_else(|| self.nodata_f64.map(|v| v as f32))
                .map(SampleValue::F32),
            SampleType::Float64 => self
                .nodata_f64
                .or_else(|| self.nodata.map(f64::from))
                .map(SampleValue::F64),
            SampleType::CInt16 | SampleType::CFloat32 => self
                .nodata
                .or_else(|| self.nodata_f64.map(|v| v as f32))
                .map(|v| SampleValue::ComplexF32(v, 0.0)),
            SampleType::CInt32 | SampleType::CFloat64 => self
                .nodata_f64
                .or_else(|| self.nodata.map(f64::from))
                .map(|v| SampleValue::ComplexF64(v, 0.0)),
        }
    }

    /// Look up a checked [`TiffBlock`] descriptor for IFD `ifd_index`, tile/strip coordinate
    /// `(tx, ty)`, and 1-based image [`BandIndex`].
    ///
    /// Returns:
    /// - `Ok(Some(block))` when the coordinates and band are in range and the block has stored bytes,
    /// - `Ok(None)` when the coordinates and band are valid but the block is sparse (`byte_count == 0`),
    /// - `Err(TiffError::TileOutOfRange { .. })` when `ifd_index`, `(tx, ty)`, or `band` is out of range.
    pub fn block(
        &self,
        ifd_index: usize,
        coord: (u32, u32),
        band: BandIndex,
    ) -> Result<Option<TiffBlock<'_>>, TiffError> {
        let (tx, ty) = coord;
        let band_zero = band.zero_based();
        let Some(ifd) = self.ifds.get(ifd_index) else {
            return Err(TiffError::TileOutOfRange {
                tx,
                ty,
                band: band_zero,
                tiles_across: 0,
                tiles_down: 0,
                bands: 0,
            });
        };

        let (offset, len) = match ifd.tile(tx, ty, band_zero)? {
            TileLocation::Sparse => return Ok(None),
            TileLocation::Data { offset, len } => (offset, len),
        };
        let range = ByteRange::from_offset_len(offset, u64::from(len))
            .ok_or(TiffError::Corrupt("tile byte range overflows u64"))?;

        let tile_idx = ifd.tile_index(tx, ty, band_zero) as u32;
        let stored_rows = ifd.block_height(tile_idx);

        let (mask_range, mask_layout, mask_rows, sparse_mask) =
            if let Some(mask_ifd) = ifd.mask_ifd.as_deref()
                && mask_ifd.tile_width == ifd.tile_width
                && mask_ifd.tile_height == ifd.tile_height
            {
                let mask_idx = (ty as usize) * (ifd.tiles_across as usize) + (tx as usize);
                match mask_ifd.tile_byte_counts.get(mask_idx).copied() {
                    Some(0) => (
                        None,
                        Some(&mask_ifd.layout),
                        mask_ifd.block_height(mask_idx),
                        true,
                    ),
                    Some(mlen) => {
                        let moff = mask_ifd
                            .tile_offsets
                            .get(mask_idx)
                            .copied()
                            .ok_or(TiffError::Corrupt("mask tile offset table truncated"))?;
                        let mrange = ByteRange::from_offset_len(moff, u64::from(mlen))
                            .ok_or(TiffError::Corrupt("mask tile byte range overflows u64"))?;
                        (
                            Some(mrange),
                            Some(&mask_ifd.layout),
                            mask_ifd.block_height(mask_idx),
                            false,
                        )
                    }
                    None => (None, None, 0, false),
                }
            } else {
                (None, None, 0, false)
            };

        Ok(Some(TiffBlock {
            ifd_index,
            coord,
            band,
            range,
            mask_range,
            layout: &ifd.layout,
            mask_layout,
            stored_rows,
            mask_rows,
            sparse_mask,
            nodata: self.typed_nodata(ifd.sample_type),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geotiff::{
        BigTiffMode, GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec,
        GeoTiffWriteOptions, try_write_geotiff_with_options,
    };
    use crate::parse_cog;
    use bytes::BufMut;

    #[test]
    fn cog_index_block_out_of_range_and_truncated_slice_errors() {
        let spec = GeoTiffSpec {
            width: 32,
            height: 32,
            bands: 2,
            sample: GeoTiffSample::U16,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[0],
            bbox: [0.0, 0.0, 32.0, 32.0],
            epsg: 3857,
            nodata: Some("0"),
        };
        let opts = GeoTiffWriteOptions {
            tile_size: Some(16),
            ..Default::default()
        };
        let bytes = try_write_geotiff_with_options(&spec, opts, |buf| {
            for i in 0..(32 * 32 * 2) {
                buf.put_u16_le((i % 1000) as u16);
            }
        })
        .unwrap();

        let index = parse_cog(&bytes).unwrap();
        let b1 = BandIndex::new(1).unwrap();
        let b3 = BandIndex::new(3).unwrap();

        // Out-of-range IFD, tx, ty, and band all return TileOutOfRange.
        assert!(matches!(
            index.block(99, (0, 0), b1),
            Err(TiffError::TileOutOfRange {
                tiles_across: 0,
                tiles_down: 0,
                bands: 0,
                ..
            })
        ));
        assert!(matches!(
            index.block(0, (2, 0), b1),
            Err(TiffError::TileOutOfRange { tx: 2, ty: 0, .. })
        ));
        assert!(matches!(
            index.block(0, (0, 2), b1),
            Err(TiffError::TileOutOfRange { tx: 0, ty: 2, .. })
        ));
        assert!(matches!(
            index.block(0, (0, 0), b3),
            Err(TiffError::TileOutOfRange { band: 2, .. })
        ));

        // Valid block accessors + truncated buffer triggers NeedMoreBytes.
        let blk = index.block(0, (1, 1), b1).unwrap().expect("populated tile");
        assert_eq!(blk.ifd_index(), 0);
        assert_eq!(blk.coord(), (1, 1));
        assert_eq!(blk.band(), b1);
        assert_eq!(blk.stored_rows(), 16);
        assert_eq!(blk.nodata(), Some(SampleValue::U16(0)));
        assert_eq!(blk.layout().tile_width, 16);
        assert_eq!(blk.decode_options().actual_rows(), 16);
        assert_eq!(blk.decode_options().nodata(), Some(SampleValue::U16(0)));

        let truncated = &bytes[..(blk.range().end as usize - 1)];
        assert!(matches!(
            blk.decode_from_slice(truncated),
            Err(TiffError::NeedMoreBytes { required, available })
                if required == blk.range().end && available == truncated.len() as u64
        ));
    }

    #[test]
    fn cog_index_block_decodes_classic_and_bigtiff_chunky_and_planar_with_nodata() {
        for bigtiff in [BigTiffMode::Auto, BigTiffMode::Force] {
            for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
                let spec = GeoTiffSpec {
                    width: 16,
                    height: 16,
                    bands: 2,
                    sample: GeoTiffSample::I16,
                    sample_format_tag: true,
                    layout,
                    photometric: GeoTiffPhotometric::MinIsBlack,
                    extra_samples: &[0],
                    bbox: [-10.0, -5.0, 6.0, 11.0],
                    epsg: 4326,
                    nodata: Some("-9999"),
                };
                let opts = GeoTiffWriteOptions {
                    tile_size: Some(16),
                    bigtiff,
                    ..Default::default()
                };
                let band0_vals: Vec<i16> = (0..256)
                    .map(|i| if i % 17 == 0 { -9999 } else { (i as i16) - 100 })
                    .collect();
                let band1_vals: Vec<i16> = (0..256)
                    .map(|i| if i % 19 == 0 { -9999 } else { (i as i16) * 3 })
                    .collect();

                let tiff = try_write_geotiff_with_options(&spec, opts, |buf| match layout {
                    GeoTiffLayout::Chunky => {
                        for i in 0..256 {
                            buf.put_i16_le(band0_vals[i]);
                            buf.put_i16_le(band1_vals[i]);
                        }
                    }
                    GeoTiffLayout::Planar => {
                        for &v in &band0_vals {
                            buf.put_i16_le(v);
                        }
                        for &v in &band1_vals {
                            buf.put_i16_le(v);
                        }
                    }
                })
                .unwrap();

                let index = parse_cog(&tiff).unwrap();
                assert_eq!(index.is_bigtiff, bigtiff == BigTiffMode::Force);
                assert_eq!(index.epsg(), Some(4326));

                for (b_idx, expected) in [(1u16, &band0_vals), (2u16, &band1_vals)] {
                    let blk = index
                        .block(0, (0, 0), BandIndex::new(b_idx).unwrap())
                        .unwrap()
                        .expect("tile");
                    let decoded = blk.decode_from_slice(&tiff).unwrap();
                    assert_eq!(decoded.size(), Size::new(16, 16));
                    assert_eq!(decoded.len(), 256);
                    assert!(!decoded.is_empty());
                    assert_eq!(decoded.sample_type(), SampleType::Int16);
                    assert_eq!(decoded.sample(256), None);
                    assert_eq!(decoded.is_valid(256), None);

                    for (p, &want) in expected.iter().enumerate() {
                        assert_eq!(
                            decoded.sample(p),
                            Some(Sample {
                                value: SampleValue::I16(want),
                                valid: want != -9999,
                            }),
                            "bigtiff={bigtiff:?} layout={layout:?} band={b_idx} p={p}"
                        );
                    }
                }
            }
        }
    }
}
