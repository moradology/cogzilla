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
        assert!(matches!(bad, Err(CodecError::SizeMismatch { expected: 12, got }) if got == len));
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

fn push_ifd_entry(buf: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val_or_off: u32) {
    buf.extend_from_slice(&tag.to_le_bytes());
    buf.extend_from_slice(&ty.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
    buf.extend_from_slice(&val_or_off.to_le_bytes());
}

/// Build a 3×3 UInt32 stripped TIFF with `RowsPerStrip = 2` (strip 0 = 2 rows, strip 1 = 1 row)
/// and `GDAL_NODATA = "16777217"`.
fn build_partial_final_strip_tiff() -> Vec<u8> {
    let strip0_vals: [u32; 6] = [16_777_216, 16_777_217, 16_777_218, 10, 20, 30];
    let strip1_vals: [u32; 3] = [16_777_217, 16_777_218, 42];
    let strip0_bytes: Vec<u8> = strip0_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let strip1_bytes: Vec<u8> = strip1_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let nodata_ascii = b"16777217\0";

    // Header (8) + IFD (2 + 12*12 + 4 = 150) = 158
    let ifd_offset = 8u32;
    let num_entries = 12u16;
    let after_ifd = ifd_offset + 2 + u32::from(num_entries) * 12 + 4;
    let offsets_off = after_ifd;
    let counts_off = offsets_off + 8;
    let nodata_off = counts_off + 8;
    let strip0_off = nodata_off + nodata_ascii.len() as u32;
    let strip1_off = strip0_off + strip0_bytes.len() as u32;

    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&ifd_offset.to_le_bytes());

    out.extend_from_slice(&num_entries.to_le_bytes());
    push_ifd_entry(&mut out, 256, 4, 1, 3); // ImageWidth = 3
    push_ifd_entry(&mut out, 257, 4, 1, 3); // ImageLength = 3
    push_ifd_entry(&mut out, 258, 3, 1, 32); // BitsPerSample = 32
    push_ifd_entry(&mut out, 259, 3, 1, 1); // Compression = None
    push_ifd_entry(&mut out, 262, 3, 1, 1); // Photometric = MinIsBlack
    push_ifd_entry(&mut out, 273, 4, 2, offsets_off); // StripOffsets (2 strips)
    push_ifd_entry(&mut out, 277, 3, 1, 1); // SamplesPerPixel = 1
    push_ifd_entry(&mut out, 278, 4, 1, 2); // RowsPerStrip = 2
    push_ifd_entry(&mut out, 279, 4, 2, counts_off); // StripByteCounts (2 strips)
    push_ifd_entry(&mut out, 284, 3, 1, 1); // PlanarConfiguration = Chunky
    push_ifd_entry(&mut out, 339, 3, 1, 1); // SampleFormat = Unsigned
    push_ifd_entry(&mut out, 42113, 2, nodata_ascii.len() as u32, nodata_off); // GDAL_NODATA
    out.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0

    out.extend_from_slice(&strip0_off.to_le_bytes());
    out.extend_from_slice(&strip1_off.to_le_bytes());
    out.extend_from_slice(&(strip0_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&(strip1_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(nodata_ascii);
    out.extend_from_slice(&strip0_bytes);
    out.extend_from_slice(&strip1_bytes);
    out
}

/// Build a 3×1 UInt32 single-strip TIFF with a paired 1-bit internal transparency mask IFD
/// (`NewSubfileType = 4`, `Photometric = 4`): pixel 0 valid (bit 7 = 1), pixel 1 valid (bit 6 = 1),
/// pixel 2 masked (bit 5 = 0).
fn build_tiff_with_internal_mask() -> Vec<u8> {
    let data_vals: [u32; 3] = [16_777_216, 16_777_217, 16_777_218];
    let data_bytes: Vec<u8> = data_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    // 1-bit MSB-first mask for 3 pixels: 1, 1, 0 -> 0b1100_0000 = 0xC0
    let mask_bytes: [u8; 1] = [0b1100_0000];
    let nodata_ascii = b"16777217\0";

    let ifd0_off = 8u32;
    let ifd0_entries = 12u16;
    let ifd0_size = 2 + u32::from(ifd0_entries) * 12 + 4;
    let ifd1_off = ifd0_off + ifd0_size;
    let ifd1_entries = 11u16;
    let ifd1_size = 2 + u32::from(ifd1_entries) * 12 + 4;

    let nodata_off = ifd1_off + ifd1_size;
    let data_off = nodata_off + nodata_ascii.len() as u32;
    let mask_off = data_off + data_bytes.len() as u32;

    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&ifd0_off.to_le_bytes());

    // IFD 0: main 3×1 UInt32 image
    out.extend_from_slice(&ifd0_entries.to_le_bytes());
    push_ifd_entry(&mut out, 256, 4, 1, 3);
    push_ifd_entry(&mut out, 257, 4, 1, 1);
    push_ifd_entry(&mut out, 258, 3, 1, 32);
    push_ifd_entry(&mut out, 259, 3, 1, 1);
    push_ifd_entry(&mut out, 262, 3, 1, 1);
    push_ifd_entry(&mut out, 273, 4, 1, data_off);
    push_ifd_entry(&mut out, 277, 3, 1, 1);
    push_ifd_entry(&mut out, 278, 4, 1, 1);
    push_ifd_entry(&mut out, 279, 4, 1, data_bytes.len() as u32);
    push_ifd_entry(&mut out, 284, 3, 1, 1);
    push_ifd_entry(&mut out, 339, 3, 1, 1);
    push_ifd_entry(&mut out, 42113, 2, nodata_ascii.len() as u32, nodata_off);
    out.extend_from_slice(&ifd1_off.to_le_bytes());

    // IFD 1: internal 1-bit transparency mask (`NewSubfileType = 4`, `Photometric = 4`)
    out.extend_from_slice(&ifd1_entries.to_le_bytes());
    push_ifd_entry(&mut out, 254, 4, 1, 4); // NewSubfileType = TransparencyMask
    push_ifd_entry(&mut out, 256, 4, 1, 3);
    push_ifd_entry(&mut out, 257, 4, 1, 1);
    push_ifd_entry(&mut out, 258, 3, 1, 1); // BitsPerSample = 1
    push_ifd_entry(&mut out, 259, 3, 1, 1); // Compression = None
    push_ifd_entry(&mut out, 262, 3, 1, 4); // Photometric = TransparencyMask
    push_ifd_entry(&mut out, 273, 4, 1, mask_off);
    push_ifd_entry(&mut out, 277, 3, 1, 1);
    push_ifd_entry(&mut out, 278, 4, 1, 1);
    push_ifd_entry(&mut out, 279, 4, 1, mask_bytes.len() as u32);
    push_ifd_entry(&mut out, 284, 3, 1, 1);
    out.extend_from_slice(&0u32.to_le_bytes());

    out.extend_from_slice(nodata_ascii);
    out.extend_from_slice(&data_bytes);
    out.extend_from_slice(&mask_bytes);
    out
}

/// Build a 32×16 UInt16 tiled TIFF with `TileWidth = TileLength = 16` (2×1 tiles) where
/// tile `(0, 0)` has stored data and tile `(1, 0)` is sparse (`offset = 0, byte_count = 0`).
fn build_sparse_tiled_tiff() -> Vec<u8> {
    let tile0_bytes: Vec<u8> = (0u16..256).flat_map(u16::to_le_bytes).collect();

    let ifd_offset = 8u32;
    let num_entries = 11u16;
    let after_ifd = ifd_offset + 2 + u32::from(num_entries) * 12 + 4;
    let offsets_off = after_ifd;
    let counts_off = offsets_off + 8;
    let tile0_off = counts_off + 8;

    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&ifd_offset.to_le_bytes());

    out.extend_from_slice(&num_entries.to_le_bytes());
    push_ifd_entry(&mut out, 256, 4, 1, 32); // ImageWidth = 32
    push_ifd_entry(&mut out, 257, 4, 1, 16); // ImageLength = 16
    push_ifd_entry(&mut out, 258, 3, 1, 16); // BitsPerSample = 16
    push_ifd_entry(&mut out, 259, 3, 1, 1); // Compression = None
    push_ifd_entry(&mut out, 262, 3, 1, 1); // Photometric = MinIsBlack
    push_ifd_entry(&mut out, 277, 3, 1, 1); // SamplesPerPixel = 1
    push_ifd_entry(&mut out, 284, 3, 1, 1); // PlanarConfiguration = Chunky
    push_ifd_entry(&mut out, 322, 4, 1, 16); // TileWidth = 16
    push_ifd_entry(&mut out, 323, 4, 1, 16); // TileLength = 16
    push_ifd_entry(&mut out, 324, 4, 2, offsets_off); // TileOffsets
    push_ifd_entry(&mut out, 325, 4, 2, counts_off); // TileByteCounts
    out.extend_from_slice(&0u32.to_le_bytes());

    // TileOffsets: [tile0_off, 0]
    out.extend_from_slice(&tile0_off.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    // TileByteCounts: [tile0_bytes.len(), 0]
    out.extend_from_slice(&(tile0_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&tile0_bytes);
    out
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

    let mask_range = block.mask_range().expect("internal mask range must be present");
    assert!(block.mask_layout().is_some());

    let from_slice = block.decode_from_slice(&file).unwrap();
    let fetch = |r: ByteRange| r.slice(&file).unwrap();
    let from_ranges = block
        .decode(fetch(block.range()), block.mask_range().map(fetch))
        .unwrap();

    // Pixel 0: valid data (16_777_216) & mask=1 -> valid
    // Pixel 1: nodata sentinel (16_777_217) & mask=1 -> invalid with exact value preserved
    // Pixel 2: valid data (16_777_218) & mask=0 -> invalid with exact value preserved
    let expected = [
        Sample {
            value: SampleValue::U32(16_777_216),
            valid: true,
        },
        Sample {
            value: SampleValue::U32(16_777_217),
            valid: false,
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
        Err(TiffError::TileOutOfRange { band: 6, bands: 1, .. })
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
            Err(TiffError::TileOutOfRange { band: 2, bands: 2, .. })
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

    // Valid Deflate round-trip verifies compression tag is actually Compression::Deflate.
    let deflate_opts = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        ..Default::default()
    };
    let deflate_file = try_write_geotiff_with_options(&spec, deflate_opts, |w| {
        for v in [16_777_216_u32, 16_777_217, 16_777_218] {
            w.extend_from_slice(&v.to_le_bytes());
        }
    })
    .unwrap();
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

    // Zstd round-trip when c-codecs is enabled, or explicit Unsupported when disabled.
    let zstd_opts = GeoTiffWriteOptions {
        compression: Compression::Zstd,
        ..Default::default()
    };
    let zstd_res = try_write_geotiff_with_options(&spec, zstd_opts, |w| {
        for v in [16_777_216_u32, 16_777_217, 16_777_218] {
            w.extend_from_slice(&v.to_le_bytes());
        }
    });
    #[cfg(feature = "c-codecs")]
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
    #[cfg(not(feature = "c-codecs"))]
    {
        assert!(matches!(zstd_res, Err(CodecError::Unsupported(_))));
    }
}
