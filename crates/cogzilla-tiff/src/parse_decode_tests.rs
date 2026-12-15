//! Parse + block-decode integration tests (the header parser itself is tested in `cog-header`;
//! these exercise cogzilla's converted [`CogIndex`] through the codec decode path).

use crate::tags::*;
use crate::{ByteOrder, Compression, SampleType, TiffError, parse_cog};

#[test]
fn parse_cog_big_endian_classic_and_bigtiff_decode_blocks() {
    use cogzilla_raster::{BandIndex, SampleValue};

    // 1. Classic Big-Endian ("MM") 4x2 Uint16 stripped TIFF with GDAL_NODATA = "0"
    let u16_pixels: [u16; 8] = [100, 0, 300, 400, 500, 600, 700, 0];
    let mut be_classic = Vec::new();
    be_classic.extend_from_slice(b"MM");
    be_classic.extend_from_slice(&42u16.to_be_bytes());
    be_classic.extend_from_slice(&8u32.to_be_bytes());
    let num_entries: u16 = 11;
    let pixel_off = (8 + 2 + usize::from(num_entries) * 12 + 4) as u32;
    let nodata_inline = u32::from_be_bytes([b'0', 0, 0, 0]);
    let entries: &[(u16, u16, u32, u32)] = &[
        (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4),
        (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 2),
        (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 16 << 16),
        (TAG_COMPRESSION, TYPE_SHORT, 1, 1 << 16),
        (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1 << 16),
        (TAG_STRIP_OFFSETS, TYPE_LONG, 1, pixel_off),
        (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1 << 16),
        (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 2),
        (
            TAG_STRIP_BYTE_COUNTS,
            TYPE_LONG,
            1,
            (u16_pixels.len() * 2) as u32,
        ),
        (TAG_SAMPLE_FORMAT, TYPE_SHORT, 1, 1 << 16),
        (TAG_GDAL_NODATA, TYPE_ASCII, 2, nodata_inline),
    ];
    be_classic.extend_from_slice(&num_entries.to_be_bytes());
    for &(tag, typ, cnt, val) in entries {
        be_classic.extend_from_slice(&tag.to_be_bytes());
        be_classic.extend_from_slice(&typ.to_be_bytes());
        be_classic.extend_from_slice(&cnt.to_be_bytes());
        be_classic.extend_from_slice(&val.to_be_bytes());
    }
    be_classic.extend_from_slice(&0u32.to_be_bytes()); // next IFD = 0
    for px in u16_pixels {
        be_classic.extend_from_slice(&px.to_be_bytes());
    }

    let idx = parse_cog(&be_classic).expect("parse BE classic TIFF");
    assert_eq!(idx.byte_order, ByteOrder::Big);
    assert!(!idx.is_bigtiff);
    assert_eq!(
        idx.typed_nodata(SampleType::Uint16),
        Some(SampleValue::U16(0))
    );
    let blk = idx
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .expect("populated strip");
    let band = blk.decode_from_slice(&be_classic).unwrap();
    assert_eq!(band.len(), 8);
    for (i, &want) in u16_pixels.iter().enumerate() {
        let s = band.sample(i).unwrap();
        assert_eq!(s.value, SampleValue::U16(want));
        assert_eq!(s.valid, want != 0);
    }

    // 2. Big-Endian ("MM") BigTIFF (magic=43) 4x2 Float32 stripped TIFF with GDAL_NODATA = "-9999"
    let f32_pixels: [f32; 8] = [1.5, -9999.0, 2.25, -0.5, 42.0, 0.0, -9999.0, 100.75];
    let mut be_big = Vec::new();
    be_big.extend_from_slice(b"MM");
    be_big.extend_from_slice(&43u16.to_be_bytes());
    be_big.extend_from_slice(&8u16.to_be_bytes()); // offset byte size
    be_big.extend_from_slice(&0u16.to_be_bytes()); // reserved
    be_big.extend_from_slice(&16u64.to_be_bytes()); // first IFD offset
    let big_entries_count: u64 = 11;
    let big_pixel_off = 16 + 8 + big_entries_count * 20 + 8;
    let nodata_big = u64::from_be_bytes([b'-', b'9', b'9', b'9', b'9', 0, 0, 0]);
    let big_entries: &[(u16, u16, u64, u64)] = &[
        (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4u64 << 32),
        (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 2u64 << 32),
        (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 32u64 << 48),
        (TAG_COMPRESSION, TYPE_SHORT, 1, 1u64 << 48),
        (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1u64 << 48),
        (TAG_STRIP_OFFSETS, TYPE_LONG8, 1, big_pixel_off),
        (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1u64 << 48),
        (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 2u64 << 32),
        (
            TAG_STRIP_BYTE_COUNTS,
            TYPE_LONG8,
            1,
            (f32_pixels.len() * 4) as u64,
        ),
        (TAG_SAMPLE_FORMAT, TYPE_SHORT, 1, 3u64 << 48),
        (TAG_GDAL_NODATA, TYPE_ASCII, 6, nodata_big),
    ];
    be_big.extend_from_slice(&big_entries_count.to_be_bytes());
    for &(tag, typ, cnt, val) in big_entries {
        be_big.extend_from_slice(&tag.to_be_bytes());
        be_big.extend_from_slice(&typ.to_be_bytes());
        be_big.extend_from_slice(&cnt.to_be_bytes());
        be_big.extend_from_slice(&val.to_be_bytes());
    }
    be_big.extend_from_slice(&0u64.to_be_bytes()); // next IFD = 0
    for px in f32_pixels {
        be_big.extend_from_slice(&px.to_be_bytes());
    }

    let big_idx = parse_cog(&be_big).expect("parse BE BigTIFF");
    assert_eq!(big_idx.byte_order, ByteOrder::Big);
    assert!(big_idx.is_bigtiff);
    assert_eq!(
        big_idx.typed_nodata(SampleType::Float32),
        Some(SampleValue::F32(-9999.0))
    );
    let big_blk = big_idx
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .expect("populated BigTIFF strip");
    let big_band = big_blk.decode_from_slice(&be_big).unwrap();
    assert_eq!(big_band.sample_type(), SampleType::Float32);
    for (i, &want) in f32_pixels.iter().enumerate() {
        let s = big_band.sample(i).unwrap();
        assert_eq!(s.value, SampleValue::F32(want));
        assert_eq!(s.valid, want != -9999.0);
    }
}

#[test]
fn uncompressed_ycbcr_1x1_decodes_bt601_and_rejects_unsupported_subsampling_1698() {
    use cogzilla_raster::{BandIndex, SampleValue};

    fn build_ycbcr_tiff(compression: u16, subsampling: Option<[u16; 2]>, pixels: &[u8]) -> Vec<u8> {
        let mut b = crate::fixture::RawTiffBuilder::new(2, 1)
            .bands(3)
            .compression(compression)
            .photometric(6)
            .sample_format(1)
            .tiled(2, 1)
            .pixels_bytes(pixels.to_vec());
        if let Some(sub) = subsampling {
            b = b.extra_tag(
                TAG_YCBCR_SUBSAMPLING,
                TYPE_SHORT,
                2,
                sub.iter().flat_map(|v| v.to_le_bytes()).collect(),
            );
        }
        b.build()
    }

    // 1. 1x1 uncompressed YCbCr:
    //    Pixel 0: neutral chroma Y=100, Cb=128, Cr=128 -> R=100, G=100, B=100
    //    Pixel 1: red-ish Y=76, Cb=85, Cr=255 -> R=254, G=0, B=0 (ITU-R BT.601 / libtiff)
    let ycbcr_pixels = [100u8, 128, 128, 76, 85, 255];
    let tiff_1x1 = build_ycbcr_tiff(1, Some([1, 1]), &ycbcr_pixels);
    let idx = parse_cog(&tiff_1x1).expect("1x1 uncompressed YCbCr must parse");
    assert_eq!(idx.full_res().photometric, 6);

    let r = idx
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&tiff_1x1)
        .unwrap();
    let g = idx
        .block(0, (0, 0), BandIndex::new(2).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&tiff_1x1)
        .unwrap();
    let b = idx
        .block(0, (0, 0), BandIndex::new(3).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&tiff_1x1)
        .unwrap();

    // Neutral chroma pixel 0 -> R=G=B=Y=100 (NOT raw [100, 128, 128]!)
    assert_eq!(r.sample(0).unwrap().value, SampleValue::U8(100));
    assert_eq!(g.sample(0).unwrap().value, SampleValue::U8(100));
    assert_eq!(b.sample(0).unwrap().value, SampleValue::U8(100));

    // Chromatic pixel 1 -> R=254, G=0, B=0
    assert_eq!(r.sample(1).unwrap().value, SampleValue::U8(254));
    assert_eq!(g.sample(1).unwrap().value, SampleValue::U8(0));
    assert_eq!(b.sample(1).unwrap().value, SampleValue::U8(0));

    // 2. Uncompressed YCbCr with explicit 2x2 subsampling OR omitted tag (default [2, 2]) is rejected.
    let tiff_2x2 = build_ycbcr_tiff(1, Some([2, 2]), &ycbcr_pixels);
    assert!(matches!(
        parse_cog(&tiff_2x2),
        Err(TiffError::UnsupportedPhotometric { code: 6, .. })
    ));
    let tiff_default = build_ycbcr_tiff(1, None, &ycbcr_pixels);
    assert!(matches!(
        parse_cog(&tiff_default),
        Err(TiffError::UnsupportedPhotometric { code: 6, .. })
    ));

    // 3. JPEG YCbCr with omitted/2x2 subsampling continues to parse cleanly.
    let tiff_jpeg = build_ycbcr_tiff(7, Some([2, 2]), &ycbcr_pixels);
    let idx_jpeg = parse_cog(&tiff_jpeg).expect("JPEG YCbCr with 2x2 subsampling must parse");
    assert_eq!(idx_jpeg.full_res().compression, Compression::Jpeg);
    assert_eq!(idx_jpeg.full_res().photometric, 6);
}

#[test]
fn uncompressed_ycbcr_1x1_respects_reference_black_white_and_coefficients_1698() {
    use cogzilla_raster::{BandIndex, SampleValue};

    fn build_ycbcr_with_tags(
        pixels: &[u8],
        coeffs: Option<[(u32, u32); 3]>,
        rbw: Option<[(u32, u32); 6]>,
    ) -> Vec<u8> {
        let rat_bytes = |pairs: &[(u32, u32)]| -> Vec<u8> {
            pairs
                .iter()
                .flat_map(|&(n, d)| [n.to_le_bytes(), d.to_le_bytes()])
                .flatten()
                .collect()
        };
        let mut b = crate::fixture::RawTiffBuilder::new(2, 1)
            .bands(3)
            .photometric(6)
            .sample_format(1)
            .tiled(2, 1)
            .pixels_bytes(pixels.to_vec())
            .extra_tag(
                TAG_YCBCR_SUBSAMPLING,
                TYPE_SHORT,
                2,
                [1u16, 1].iter().flat_map(|v| v.to_le_bytes()).collect(),
            );
        if let Some(c) = coeffs {
            b = b.extra_tag(TAG_YCBCR_COEFFICIENTS, TYPE_RATIONAL, 3, rat_bytes(&c));
        }
        if let Some(r) = rbw {
            b = b.extra_tag(TAG_REFERENCE_BLACK_WHITE, TYPE_RATIONAL, 6, rat_bytes(&r));
        }
        b.build()
    }

    // Studio-swing ReferenceBlackWhite = [16, 235, 128, 240, 128, 240]:
    // Pixel 0: [16, 128, 128] -> RGB [0, 0, 0]
    // Pixel 1: [235, 128, 128] -> RGB [255, 255, 255]
    let studio_rbw = [(16, 1), (235, 1), (128, 1), (240, 1), (128, 1), (240, 1)];
    let tiff = build_ycbcr_with_tags(&[16, 128, 128, 235, 128, 128], None, Some(studio_rbw));
    let idx = parse_cog(&tiff).expect("parse studio-swing YCbCr");
    let r = idx
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&tiff)
        .unwrap();
    let g = idx
        .block(0, (0, 0), BandIndex::new(2).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&tiff)
        .unwrap();
    let b = idx
        .block(0, (0, 0), BandIndex::new(3).unwrap())
        .unwrap()
        .unwrap()
        .decode_from_slice(&tiff)
        .unwrap();
    assert_eq!(r.sample(0).unwrap().value, SampleValue::U8(0));
    assert_eq!(g.sample(0).unwrap().value, SampleValue::U8(0));
    assert_eq!(b.sample(0).unwrap().value, SampleValue::U8(0));
    assert_eq!(r.sample(1).unwrap().value, SampleValue::U8(255));
    assert_eq!(g.sample(1).unwrap().value, SampleValue::U8(255));
    assert_eq!(b.sample(1).unwrap().value, SampleValue::U8(255));

    // Degenerate ReferenceBlackWhite (refWhite <= refBlack) is cleanly rejected.
    let bad_rbw = [(16, 1), (16, 1), (128, 1), (240, 1), (128, 1), (240, 1)];
    let bad_tiff = build_ycbcr_with_tags(&[16, 128, 128, 235, 128, 128], None, Some(bad_rbw));
    assert!(matches!(
        parse_cog(&bad_tiff),
        Err(TiffError::UnsupportedPhotometric { code: 6, .. })
    ));
}

#[test]
fn overview_masks_survive_header_conversion_and_block_decode() {
    use cog_header as ch;
    use cogzilla_raster::{BandIndex, SampleValue};

    // Classic little-endian TIFF, one strip per IFD. Masks follow both data
    // levels so adjacency alone cannot determine which image they belong to.
    let full = [11, 12, 13, 14, 21, 22, 23, 24];
    let reduced = [41, 42];
    let strips: [(u32, u32, u32, &[u8]); 4] = [
        (0, 4, 2, &full),
        (1, 2, 1, &reduced),
        (4, 4, 2, &[0xa0, 0x50]),
        (5, 2, 1, &[0x40]),
    ];
    const ENTRIES: u16 = 11;
    const IFD_SIZE: u32 = 2 + 12 * ENTRIES as u32 + 4;
    let mut bytes = b"II\x2a\0\x08\0\0\0".to_vec();
    let mut offset = 8 + strips.len() as u32 * IFD_SIZE;
    let mut offsets = Vec::new();
    for (i, (kind, w, h, data)) in strips.iter().copied().enumerate() {
        let mask = kind & 4 != 0;
        offsets.push(u64::from(offset));
        let tags = [
            (TAG_NEW_SUBFILE_TYPE, TYPE_LONG, kind),
            (TAG_IMAGE_WIDTH, TYPE_LONG, w),
            (TAG_IMAGE_LENGTH, TYPE_LONG, h),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, if mask { 1 } else { 8 }),
            (TAG_COMPRESSION, TYPE_SHORT, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, if mask { 4 } else { 1 }),
            (TAG_STRIP_OFFSETS, TYPE_LONG, offset),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, h),
            (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, data.len() as u32),
            (TAG_SAMPLE_FORMAT, TYPE_SHORT, 1),
        ];
        assert_eq!(tags.len(), ENTRIES as usize);
        bytes.extend(ENTRIES.to_le_bytes());
        for (tag, ty, value) in tags {
            bytes.extend(tag.to_le_bytes());
            bytes.extend(ty.to_le_bytes());
            bytes.extend(1u32.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        let next = if i + 1 == strips.len() {
            0
        } else {
            bytes.len() as u32 + 4
        };
        bytes.extend(next.to_le_bytes());
        offset += data.len() as u32;
    }
    for (_, _, _, data) in strips {
        bytes.extend(data);
    }

    // 1. Verify the standalone parser against the actual specimen layout.
    let header = ch::parse_cog(&bytes).unwrap();
    assert_eq!(header.overviews().len(), 1);
    let levels = [header.full_res(), &header.overviews()[0]];
    let range = |loc| match loc {
        ch::TileLocation::Data(r) => (r.start(), r.len() as u32),
        ch::TileLocation::Sparse => panic!("expected populated strip"),
    };
    for (i, image) in levels.iter().enumerate() {
        let (_, w, h, pixels) = strips[i];
        let mask = image.mask().unwrap();
        assert_eq!(image.size(), (w, h));
        assert_eq!(mask.size(), (w, h));
        assert_eq!(image.tile_grid(), (1, 1));
        assert_eq!(mask.tile_grid(), (1, 1));
        assert_eq!(image.layout().block_size(), (w, h));
        assert_eq!(mask.layout().block_size(), (w, h));
        assert_eq!(image.layout().sample_type(), ch::SampleType::Uint8);
        assert_eq!(mask.layout().bits_per_sample(), 1);
        assert_eq!(
            range(image.tile(0, 0, 0).unwrap()),
            (offsets[i], pixels.len() as u32)
        );
        assert_eq!(range(mask.tile(0, 0).unwrap()), (offsets[i + 2], h));
    }

    // 2. Check both edges of the converted mask graph and their block tables.
    let index = parse_cog(&bytes).unwrap();
    assert_eq!(index.ifds.len(), 2);
    for (image, ifd) in levels.iter().zip(index.ifds.iter()) {
        let source = image.mask().unwrap();
        let mask = ifd.mask_ifd.as_ref().unwrap();
        assert_eq!((ifd.width, ifd.height), image.size());
        assert_eq!(ifd.sample_type, SampleType::Uint8);
        assert_eq!((mask.width, mask.height), source.size());
        assert_eq!(
            (mask.tile_width, mask.tile_height),
            source.layout().block_size()
        );
        assert_eq!(mask.bits_per_sample, source.layout().bits_per_sample());
        assert!(ifd.is_stripped && mask.is_stripped);
        assert_eq!(
            (ifd.tile_offsets[0], ifd.tile_byte_counts[0]),
            range(image.tile(0, 0, 0).unwrap())
        );
        assert_eq!(
            (mask.tile_offsets[0], mask.tile_byte_counts[0]),
            range(source.tile(0, 0).unwrap())
        );
    }

    // 3. Decode sample and mask strips together, including row padding bits.
    let truth: [&[bool]; 2] = [
        &[true, false, true, false, false, true, false, true],
        &[false, true],
    ];
    for (level, validity) in truth.iter().enumerate() {
        let block = index
            .block(level, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .unwrap();
        let decoded = block.decode_from_slice(&bytes).unwrap();
        assert_eq!(decoded.len(), validity.len());
        for (i, &valid) in validity.iter().enumerate() {
            let sample = decoded.sample(i).unwrap();
            assert_eq!(sample.value, SampleValue::U8(strips[level].3[i]));
            assert_eq!(sample.valid, valid, "level {level}, pixel {i}");
        }
    }
}
