use cogzilla_raster::{BandIndex, ByteRange, Sample, SampleValue, Size};
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, GeoTiffWriteOptions,
    try_write_geotiff, try_write_geotiff_with_options,
};
use cogzilla_tiff::{CodecError, Compression, TiffError, parse_cog};

// ---------------------------------------------------------------------------
// Verbatim Rust acceptance test from GitHub issue #1229
// ---------------------------------------------------------------------------

#[test]
fn read_typed_tiff_samples_and_validate_write_size() {
    use cogzilla_raster::{BandIndex, ByteRange, Sample, SampleValue};
    use cogzilla_tiff::geotiff::{GeoTiffWriteOptions, try_write_geotiff_with_options};
    use cogzilla_tiff::{CodecError, Compression, TiffError, parse_cog};

    let file = tiff_fixture();
    let index = parse_cog(&file).unwrap();
    let block = index
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .unwrap();
    let band = block.decode_from_slice(&file).unwrap();
    let fetch = |r: ByteRange| r.slice(&file).unwrap();
    let ranged = block
        .decode(fetch(block.range()), block.mask_range().map(fetch))
        .unwrap();
    for index in [0, 1, 2] {
        assert_eq!(band.sample(index), ranged.sample(index));
    }
    let truncated = &file[..usize::try_from(block.range().start).unwrap()];
    assert!(block.decode_from_slice(truncated).is_err());
    assert_eq!(
        band.sample(0),
        Some(Sample {
            value: SampleValue::U32(16_777_216),
            valid: true
        })
    );
    assert_eq!(
        band.sample(1),
        Some(Sample {
            value: SampleValue::U32(16_777_217),
            valid: false
        })
    );
    assert!(matches!(
        index.block(0, (0, 0), BandIndex::new(2).unwrap()),
        Err(TiffError::TileOutOfRange { .. })
    ));

    let opts = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        ..Default::default()
    };
    for len in [4, 16] {
        let bad = try_write_geotiff_with_options(&tiff_spec(), opts, |w| {
            w.extend_from_slice(&[0; 16][..len])
        });
        #[cfg(feature = "deflate")]
        assert!(matches!(bad, Err(CodecError::SizeMismatch { expected: 12, got }) if got == len));
        #[cfg(not(feature = "deflate"))]
        assert!(matches!(bad, Err(CodecError::Unsupported(_))));
    }
}

fn tiff_spec() -> cogzilla_tiff::geotiff::GeoTiffSpec<'static> {
    use cogzilla_tiff::geotiff::*;

    GeoTiffSpec {
        width: 3,
        height: 1,
        bands: 1,
        sample: GeoTiffSample::U32,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        nodata: Some("16777217"),
        bbox: [0., 0., 3., 1.],
        epsg: 4326,
    }
}

fn tiff_fixture() -> Vec<u8> {
    use cogzilla_tiff::geotiff::{GeoTiffWriteOptions, try_write_geotiff_with_options};

    try_write_geotiff_with_options(&tiff_spec(), GeoTiffWriteOptions::default(), |bytes| {
        for v in [16_777_216_u32, 16_777_217, 16_777_218] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    })
    .unwrap()
    .to_vec()
}

// ---------------------------------------------------------------------------
// Minimal Classic TIFF builder helpers for edge-case fixtures
// ---------------------------------------------------------------------------

/// Build a 3×3 UInt32 stripped TIFF with `RowsPerStrip = 2` (strip 0 = 2 rows, strip 1 = 1 row)
/// and `GDAL_NODATA = "16777217"`.
fn build_partial_final_strip_tiff() -> Vec<u8> {
    let strip0: Vec<u8> = [16_777_216u32, 16_777_217, 16_777_218, 10, 20, 30]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let strip1: Vec<u8> = [16_777_217u32, 16_777_218, 42]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    cogzilla_tiff::fixture::RawTiffBuilder::new(3, 3)
        .bps(32)
        .sample_format(1)
        .rows_per_strip(2)
        .nodata("16777217")
        .tiles_bytes(vec![strip0, strip1])
        .build()
}

/// Build a 3×1 UInt32 single-strip TIFF with a paired 1-bit internal transparency mask IFD
/// (`NewSubfileType = 4`, `Photometric = 4`): pixel 0 valid (bit 7 = 1), pixel 1 valid (bit 6 = 1),
/// pixel 2 masked (bit 5 = 0).
fn build_tiff_with_internal_mask() -> Vec<u8> {
    let data: Vec<u8> = [16_777_216u32, 16_777_217, 16_777_218]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    cogzilla_tiff::fixture::RawTiffBuilder::new(3, 1)
        .bps(32)
        .sample_format(1)
        .nodata("16777217")
        .pixels_bytes(data)
        .page(
            cogzilla_tiff::fixture::RawTiffBuilder::new(3, 1)
                .new_subfile_type(4)
                .bps(1)
                .photometric(4)
                .pixels_bytes(vec![0b1100_0000]),
        )
        .build()
}

/// Build a 32×16 UInt16 tiled TIFF with `TileWidth = TileLength = 16` (2×1 tiles) where
/// tile `(0, 0)` has stored data and tile `(1, 0)` is sparse (`offset = 0, byte_count = 0`).
fn build_sparse_tiled_tiff() -> Vec<u8> {
    let tile0: Vec<u8> = (0u16..256).flat_map(u16::to_le_bytes).collect();
    cogzilla_tiff::fixture::RawTiffBuilder::new(32, 16)
        .bps(16)
        .tiled(16, 16)
        .tiles_bytes(vec![tile0, Vec::new()])
        .build()
}

// ---------------------------------------------------------------------------
// Additional edge-case tests required by #1229
// ---------------------------------------------------------------------------

#[test]
fn partial_final_strip_preserves_stored_rows_and_typed_nodata() {
    let file = build_partial_final_strip_tiff();
    let index = parse_cog(&file).unwrap();
    let band1 = BandIndex::new(1).unwrap();

    // Strip 0: full 2 rows (6 samples)
    let strip0 = index.block(0, (0, 0), band1).unwrap().unwrap();
    assert_eq!(strip0.stored_rows(), 2);
    let dec0 = strip0.decode_from_slice(&file).unwrap();
    assert_eq!(dec0.size(), Size::new(3, 2));
    assert_eq!(dec0.len(), 6);
    assert_eq!(
        dec0.sample(0),
        Some(Sample {
            value: SampleValue::U32(16_777_216),
            valid: true,
        })
    );
    assert_eq!(
        dec0.sample(1),
        Some(Sample {
            value: SampleValue::U32(16_777_217),
            valid: false,
        })
    );

    // Strip 1: partial final strip (1 row, 3 samples)
    let strip1 = index.block(0, (0, 1), band1).unwrap().unwrap();
    assert_eq!(strip1.stored_rows(), 1);
    assert_eq!(strip1.layout().tile_height, 2);
    let dec1 = strip1.decode_from_slice(&file).unwrap();
    let ranged1 = strip1
        .decode(strip1.range().slice(&file).unwrap(), None)
        .unwrap();
    assert_eq!(dec1.size(), Size::new(3, 1));
    assert_eq!(dec1.len(), 3);
    assert_eq!(dec1.sample(3), None);
    for px in 0..3 {
        assert_eq!(dec1.sample(px), ranged1.sample(px));
    }
    assert_eq!(
        dec1.sample(0),
        Some(Sample {
            value: SampleValue::U32(16_777_217),
            valid: false,
        })
    );
    assert_eq!(
        dec1.sample(1),
        Some(Sample {
            value: SampleValue::U32(16_777_218),
            valid: true,
        })
    );
    assert_eq!(
        dec1.sample(2),
        Some(Sample {
            value: SampleValue::U32(42),
            valid: true,
        })
    );
}

#[test]
fn internal_transparency_mask_applies_to_slice_and_ranged_decode() {
    let file = build_tiff_with_internal_mask();
    let index = parse_cog(&file).unwrap();
    let block = index
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .unwrap();

    let mask_range = block
        .mask_range()
        .expect("internal mask range must be present");
    assert!(block.mask_layout().is_some());

    let from_slice = block.decode_from_slice(&file).unwrap();
    let fetch = |r: ByteRange| r.slice(&file).unwrap();
    let from_ranges = block
        .decode(fetch(block.range()), block.mask_range().map(fetch))
        .unwrap();

    // Pixel 0: valid data (16_777_216) & mask=1 -> valid
    // Pixel 1: GDAL_NODATA value (16_777_217) & mask=1 -> valid (#3109: internal mask IFD
    // takes exclusive precedence over dataset GDAL_NODATA, matching GDAL RFC 15)
    // Pixel 2: valid data (16_777_218) & mask=0 -> invalid with exact value preserved
    let expected = [
        Sample {
            value: SampleValue::U32(16_777_216),
            valid: true,
        },
        Sample {
            value: SampleValue::U32(16_777_217),
            valid: true,
        },
        Sample {
            value: SampleValue::U32(16_777_218),
            valid: false,
        },
    ];
    for (px, exp) in expected.into_iter().enumerate() {
        assert_eq!(from_slice.sample(px), Some(exp));
        assert_eq!(from_ranges.sample(px), Some(exp));
    }

    // Omitting mask bytes when mask_range() is Some must fail instead of silently dropping mask.
    assert!(block.decode(fetch(block.range()), None).is_err());

    // Truncating before the end of mask_range must fail in decode_from_slice.
    let truncated = &file[..usize::try_from(mask_range.start).unwrap()];
    assert!(matches!(
        block.decode_from_slice(truncated),
        Err(TiffError::NeedMoreBytes { .. })
    ));
}

#[test]
fn sparse_block_returns_ok_none_and_invalid_band_or_coords_error() {
    let file = build_sparse_tiled_tiff();
    let index = parse_cog(&file).unwrap();
    let band1 = BandIndex::new(1).unwrap();

    // Populated tile (0, 0)
    let populated = index.block(0, (0, 0), band1).unwrap().unwrap();
    let decoded = populated.decode_from_slice(&file).unwrap();
    assert_eq!(
        decoded.sample(0),
        Some(Sample {
            value: SampleValue::U16(0),
            valid: true,
        })
    );
    assert_eq!(
        decoded.sample(255),
        Some(Sample {
            value: SampleValue::U16(255),
            valid: true,
        })
    );

    // Sparse tile (1, 0)
    assert!(index.block(0, (1, 0), band1).unwrap().is_none());

    // Out-of-range band on both CogIndex::block and IfdMeta::tile_byte_range
    let ifd = index.full_res();
    assert_eq!(ifd.tile_byte_range(0, 0, 7), None);
    assert!(matches!(
        index.block(0, (0, 0), BandIndex::new(7).unwrap()),
        Err(TiffError::TileOutOfRange {
            band: 6,
            bands: 1,
            ..
        })
    ));

    // Out-of-range tile coordinates and IFD index
    assert!(matches!(
        index.block(0, (2, 0), band1),
        Err(TiffError::TileOutOfRange { tx: 2, .. })
    ));
    assert!(matches!(
        index.block(1, (0, 0), band1),
        Err(TiffError::TileOutOfRange { .. })
    ));
}

#[test]
fn multiband_chunky_and_planar_block_reads_select_requested_band() {
    for layout in [GeoTiffLayout::Chunky, GeoTiffLayout::Planar] {
        let spec = GeoTiffSpec {
            width: 2,
            height: 1,
            bands: 2,
            sample: GeoTiffSample::U16,
            sample_format_tag: true,
            layout,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[0],
            nodata: Some("999"),
            bbox: [0., 0., 2., 1.],
            epsg: 4326,
        };
        let file = try_write_geotiff(&spec, |w| match layout {
            GeoTiffLayout::Chunky => {
                // px0=(10, 100), px1=(999, 200)
                for v in [10u16, 100, 999, 200] {
                    w.extend_from_slice(&v.to_le_bytes());
                }
            }
            GeoTiffLayout::Planar => {
                // band1=[10, 999], band2=[100, 200]
                for v in [10u16, 999, 100, 200] {
                    w.extend_from_slice(&v.to_le_bytes());
                }
            }
        })
        .unwrap();

        let index = parse_cog(&file).unwrap();
        let b1 = index
            .block(0, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .unwrap()
            .decode_from_slice(&file)
            .unwrap();
        let b2 = index
            .block(0, (0, 0), BandIndex::new(2).unwrap())
            .unwrap()
            .unwrap()
            .decode_from_slice(&file)
            .unwrap();

        assert_eq!(
            b1.sample(0),
            Some(Sample {
                value: SampleValue::U16(10),
                valid: true
            })
        );
        assert_eq!(
            b1.sample(1),
            Some(Sample {
                value: SampleValue::U16(999),
                valid: false
            })
        );
        assert_eq!(
            b2.sample(0),
            Some(Sample {
                value: SampleValue::U16(100),
                valid: true
            })
        );
        assert_eq!(
            b2.sample(1),
            Some(Sample {
                value: SampleValue::U16(200),
                valid: true
            })
        );
        assert!(matches!(
            index.block(0, (0, 0), BandIndex::new(3).unwrap()),
            Err(TiffError::TileOutOfRange {
                band: 2,
                bands: 2,
                ..
            })
        ));
    }
}

#[test]
fn fallible_writer_validates_uncompressed_and_compressed_roundtrips() {
    let spec = tiff_spec();

    // Uncompressed fast path (`try_write_geotiff`) rejects short and long payloads too.
    for len in [0, 4, 16] {
        let bad = try_write_geotiff(&spec, |w| w.extend_from_slice(&[0u8; 16][..len]));
        assert!(matches!(
            bad,
            Err(CodecError::SizeMismatch { expected: 12, got }) if got == len
        ));
    }

    // Valid Deflate round-trip when deflate is enabled, or explicit Unsupported when disabled.
    let deflate_opts = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        ..Default::default()
    };
    let deflate_res = try_write_geotiff_with_options(&spec, deflate_opts, |w| {
        for v in [16_777_216_u32, 16_777_217, 16_777_218] {
            w.extend_from_slice(&v.to_le_bytes());
        }
    });
    #[cfg(feature = "deflate")]
    {
        let deflate_file = deflate_res.unwrap();
        let deflate_index = parse_cog(&deflate_file).unwrap();
        assert_eq!(deflate_index.full_res().compression, Compression::Deflate);
        let deflate_band = deflate_index
            .block(0, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .unwrap()
            .decode_from_slice(&deflate_file)
            .unwrap();
        assert_eq!(
            deflate_band.sample(0),
            Some(Sample {
                value: SampleValue::U32(16_777_216),
                valid: true
            })
        );
        assert_eq!(
            deflate_band.sample(1),
            Some(Sample {
                value: SampleValue::U32(16_777_217),
                valid: false
            })
        );
        assert_eq!(
            deflate_band.sample(2),
            Some(Sample {
                value: SampleValue::U32(16_777_218),
                valid: true
            })
        );
    }
    #[cfg(not(feature = "deflate"))]
    {
        assert!(matches!(deflate_res, Err(CodecError::Unsupported(_))));
    }

    // Zstd round-trip when zstd + c-codecs (non-wasm32) are enabled, or explicit Unsupported when disabled.
    let zstd_opts = GeoTiffWriteOptions {
        compression: Compression::Zstd,
        ..Default::default()
    };
    let zstd_res = try_write_geotiff_with_options(&spec, zstd_opts, |w| {
        for v in [16_777_216_u32, 16_777_217, 16_777_218] {
            w.extend_from_slice(&v.to_le_bytes());
        }
    });
    #[cfg(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32")))]
    {
        let zstd_file = zstd_res.unwrap();
        let zstd_index = parse_cog(&zstd_file).unwrap();
        assert_eq!(zstd_index.full_res().compression, Compression::Zstd);
        let zstd_band = zstd_index
            .block(0, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .unwrap()
            .decode_from_slice(&zstd_file)
            .unwrap();
        assert_eq!(
            zstd_band.sample(1),
            Some(Sample {
                value: SampleValue::U32(16_777_217),
                valid: false
            })
        );
    }
    #[cfg(not(all(feature = "zstd", feature = "c-codecs", not(target_arch = "wasm32"))))]
    {
        assert!(matches!(zstd_res, Err(CodecError::Unsupported(_))));
    }
}
