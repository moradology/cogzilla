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

/// Build a minimal 2x1 Planar Gray+Alpha uncompressed TIFF (`gray=[7,7]`, `alpha=[255,0]`)
/// with an optional internal 8-bit transparency mask IFD (`NewSubfileType = 4`).
fn build_planar_gray_alpha_tiff(gray: [u8; 2], alpha: [u8; 2], mask: Option<[u8; 2]>) -> Vec<u8> {
    use crate::fixture::RawTiffBuilder;
    let mut b = RawTiffBuilder::new(2, 1)
        .new_subfile_type(0)
        .bands(2)
        .planar(2)
        .extra_samples(2)
        .sample_format(1)
        .tiles_bytes(vec![gray.to_vec(), alpha.to_vec()]);
    if let Some(mask_bytes) = mask {
        b = b.page(
            RawTiffBuilder::new(2, 1)
                .new_subfile_type(4)
                .photometric(4)
                .pixels_bytes(mask_bytes.to_vec()),
        );
    }
    b.build()
}

#[test]
fn tiff_block_planar_gray_alpha_and_mask_ifd_precedence_1698() {
    // 1. Planar Gray+Alpha with NO mask IFD: gray=[7, 7], alpha=[255, 0].
    let tiff_no_mask = build_planar_gray_alpha_tiff([7, 7], [255, 0], None);
    let idx = parse_cog(&tiff_no_mask).expect("parse planar gray+alpha");
    let blk = idx
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .expect("gray block");
    assert!(matches!(
        blk.validity_sidecar(),
        ValiditySidecar::PlanarAlpha(1)
    ));
    assert_eq!(
        blk.mask_range(),
        None,
        "mask_range() is strictly for internal mask IFDs (matches mask_layout())"
    );
    assert!(blk.mask_layout().is_none());
    assert!(
        matches!(blk.sidecar_range(), SidecarTileRange::Present { .. }),
        "planar alpha sidecar exposes sidecar_range()"
    );
    let sample_bytes = blk.range().slice(&tiff_no_mask).unwrap();
    assert!(matches!(
        blk.decode(sample_bytes, None),
        Err(CodecError::Unsupported(_))
    ));
    assert!(matches!(
        blk.decode_with_mask_pieces(sample_bytes, &[]),
        Err(CodecError::Unsupported(_))
    ));
    let dec = blk.decode_from_slice(&tiff_no_mask).unwrap();
    assert_eq!(
        dec.sample(0),
        Some(Sample {
            value: SampleValue::U8(7),
            valid: true
        })
    );
    assert_eq!(
        dec.sample(1),
        Some(Sample {
            value: SampleValue::U8(7),
            valid: false
        })
    );

    // Reading the alpha band itself must not mask itself or require a sidecar fetch.
    let alpha_blk = idx
        .block(0, (0, 0), BandIndex::new(2).unwrap())
        .unwrap()
        .expect("alpha block");
    assert_eq!(alpha_blk.mask_range(), None);
    let alpha_dec = alpha_blk.decode_from_slice(&tiff_no_mask).unwrap();
    assert_eq!(
        alpha_dec.sample(0),
        Some(Sample {
            value: SampleValue::U8(255),
            valid: true
        })
    );
    assert_eq!(
        alpha_dec.sample(1),
        Some(Sample {
            value: SampleValue::U8(0),
            valid: true
        })
    );

    // 2. Planar Gray+Alpha WITH conflicting internal mask IFD:
    //    gray=[7, 7], alpha=[255, 0], mask=[0, 255] -> internal mask takes exclusive precedence!
    let tiff_with_mask = build_planar_gray_alpha_tiff([7, 7], [255, 0], Some([0, 255]));
    let idx_m = parse_cog(&tiff_with_mask).expect("parse planar gray+alpha with mask IFD");
    let blk_m = idx_m
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .expect("gray block with mask");
    assert!(matches!(blk_m.validity_sidecar(), ValiditySidecar::Mask(_)));
    assert!(blk_m.mask_range().is_some());
    assert!(blk_m.mask_layout().is_some());
    let dec_m = blk_m.decode_from_slice(&tiff_with_mask).unwrap();
    assert_eq!(
        dec_m.sample(0),
        Some(Sample {
            value: SampleValue::U8(7),
            valid: false
        }),
        "mask=0 must invalidate even when alpha=255"
    );
    assert_eq!(
        dec_m.sample(1),
        Some(Sample {
            value: SampleValue::U8(7),
            valid: true
        }),
        "mask=255 must keep pixel valid even when alpha=0"
    );
}

#[cfg(feature = "full-codecs")]
#[test]
fn tiff_block_decode_preserves_uint8_lerc_intrinsic_validity_1698() {
    // Build a minimal valid LERC2 v4 2x1 UInt8 blob where:
    //   pixel 0 = genuine 0 (valid)
    //   pixel 1 = LERC-masked (invalid)
    let mut lerc = Vec::new();
    lerc.extend_from_slice(b"Lerc2 ");
    lerc.extend_from_slice(&4i32.to_le_bytes()); // version = 4
    let csum_off = lerc.len();
    lerc.extend_from_slice(&0u32.to_le_bytes()); // Fletcher32 checksum placeholder
    lerc.extend_from_slice(&1i32.to_le_bytes()); // height = 1
    lerc.extend_from_slice(&2i32.to_le_bytes()); // width = 2
    lerc.extend_from_slice(&1i32.to_le_bytes()); // depth = 1
    lerc.extend_from_slice(&1i32.to_le_bytes()); // num_valid_pixels = 1
    lerc.extend_from_slice(&8i32.to_le_bytes()); // micro_block_size = 8
    let blob_size_off = lerc.len();
    lerc.extend_from_slice(&0i32.to_le_bytes()); // blob_size placeholder
    lerc.extend_from_slice(&1i32.to_le_bytes()); // data_type = 1 (Byte / u8)
    lerc.extend_from_slice(&0.0f64.to_le_bytes()); // max_z_error = 0.0
    lerc.extend_from_slice(&0.0f64.to_le_bytes()); // z_min = 0.0
    lerc.extend_from_slice(&0.0f64.to_le_bytes()); // z_max = 0.0
    // RLE bitset mask: 1 literal byte 0x80 (bit7=1 valid, bit6=0 invalid), then EOF -32768.
    let mask_rle: [u8; 5] = [1, 0, 0x80, 0x00, 0x80];
    lerc.extend_from_slice(&(mask_rle.len() as i32).to_le_bytes());
    lerc.extend_from_slice(&mask_rle);
    // Patch blob_size and Fletcher32 checksum (over bytes after checksum field).
    let total_len = lerc.len() as i32;
    lerc[blob_size_off..blob_size_off + 4].copy_from_slice(&total_len.to_le_bytes());
    let mut sum1: u32 = 0xffff;
    let mut sum2: u32 = 0xffff;
    let payload = &lerc[14..];
    let mut chunks = payload.chunks_exact(2);
    for pair in &mut chunks {
        sum1 += u32::from(pair[0]) << 8;
        sum1 += u32::from(pair[1]);
        sum2 += sum1;
    }
    if let Some(&last) = chunks.remainder().first() {
        sum1 += u32::from(last) << 8;
        sum2 += sum1;
    }
    sum1 = (sum1 & 0xffff) + (sum1 >> 16);
    sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    sum1 = (sum1 & 0xffff) + (sum1 >> 16);
    sum2 = (sum2 & 0xffff) + (sum2 >> 16);
    let checksum = (sum2 << 16) | sum1;
    lerc[csum_off..csum_off + 4].copy_from_slice(&checksum.to_le_bytes());

    // Wrap in a minimal 2x1 UInt8 LERC TIFF with no GDAL_NODATA.
    let tiff = crate::fixture::RawTiffBuilder::new(2, 1)
        .compression(34887)
        .sample_format(1)
        .pixels_bytes(lerc)
        .build();

    let idx = parse_cog(&tiff).expect("parse UInt8 LERC TIFF");
    let blk = idx
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .expect("populated LERC block");
    let dec = blk.decode_from_slice(&tiff).expect("decode LERC block");
    assert_eq!(
        dec.sample(0),
        Some(Sample {
            value: SampleValue::U8(0),
            valid: true
        }),
        "genuine 0 in UInt8 LERC tile must remain valid"
    );
    assert_eq!(
        dec.sample(1),
        Some(Sample {
            value: SampleValue::U8(0),
            valid: false
        }),
        "LERC-masked pixel in UInt8 LERC tile must be invalid"
    );
}

#[test]
#[allow(clippy::manual_is_multiple_of)]
fn tiff_block_mismatched_mask_grid_65x49_with_sparse_quadrant_and_edge_tiles() {
    use crate::fixture::RawTiffBuilder;

    // 65x49 UInt16 image with 32x32 data tiles (3x2 = 6 tiles) and 16x16 1-bit internal mask
    // tiles (5x4 = 20 tiles). Mask tile (mtx=1, mty=0) is sparse (byte_count == 0), covering
    // x in 16..32, y in 0..16 inside data tile (0, 0).
    // Valid pixels hold 7; masked pixels hold 900.
    let (w, h) = (65u32, 49u32);
    let (dtw, dth) = (32u32, 32u32);
    let (mtw, mth) = (16u32, 16u32);
    let (d_across, d_down) = (w.div_ceil(dtw), h.div_ceil(dth)); // 3 x 2 = 6
    let (m_across, m_down) = (w.div_ceil(mtw), h.div_ceil(mth)); // 5 x 4 = 20

    let expected_valid = |x: u32, y: u32| -> bool {
        if x >= w || y >= h {
            return false;
        }
        let mtx = x / mtw;
        let mty = y / mth;
        // Quadrant (1, 0) is sparse transparent (byte_count == 0).
        if mtx == 1 && mty == 0 {
            return false;
        }
        // Checkerboard per quadrant + edge pixels so every quadrant and edge tile is distinct.
        match (mtx % 2, mty % 2) {
            (0, 0) => (x + y) % 3 != 0,
            (1, 0) => false,
            (0, 1) => x % 2 == 0,
            (1, 1) => y % 2 == 0,
            _ => unreachable!(),
        }
    };

    // Build uncompressed data tiles (32x32 u16 = 2048 bytes each).
    let mut data_tiles: Vec<Vec<u8>> = Vec::with_capacity((d_across * d_down) as usize);
    for dty in 0..d_down {
        for dtx in 0..d_across {
            let mut tile = Vec::with_capacity((dtw * dth * 2) as usize);
            for ly in 0..dth {
                let y = dty * dth + ly;
                for lx in 0..dtw {
                    let x = dtx * dtw + lx;
                    let val: u16 = if expected_valid(x, y) { 7 } else { 900 };
                    tile.extend_from_slice(&val.to_le_bytes());
                }
            }
            data_tiles.push(tile);
        }
    }

    // Build 1-bit MSB-first uncompressed mask tiles (16x16 / 8 = 32 bytes each; sparse for (1,0)).
    let mut mask_tiles: Vec<Option<Vec<u8>>> = Vec::with_capacity((m_across * m_down) as usize);
    for mty in 0..m_down {
        for mtx in 0..m_across {
            if mtx == 1 && mty == 0 {
                mask_tiles.push(None);
                continue;
            }
            let row_bytes = mtw.div_ceil(8) as usize;
            let mut tile = vec![0u8; row_bytes * (mth as usize)];
            for ly in 0..mth {
                let y = mty * mth + ly;
                for lx in 0..mtw {
                    let x = mtx * mtw + lx;
                    if expected_valid(x, y) {
                        tile[(ly as usize) * row_bytes + (lx as usize) / 8] |=
                            1u8 << (7 - (lx % 8));
                    }
                }
            }
            mask_tiles.push(Some(tile));
        }
    }

    // Assemble standard little-endian TIFF with IFD0 (data) -> IFD1 (1-bit internal mask).
    let buf = RawTiffBuilder::new(w, h)
        .bps(16)
        .tiled(dtw, dth)
        .tiles_bytes(data_tiles)
        .page(
            RawTiffBuilder::new(w, h)
                .new_subfile_type(4)
                .bps(1)
                .photometric(4)
                .tiled(mtw, mth)
                .tiles_bytes(
                    mask_tiles
                        .into_iter()
                        .map(Option::unwrap_or_default)
                        .collect(),
                ),
        )
        .build();

    let idx = parse_cog(&buf).expect("parse 65x49 mismatched-grid masked TIFF");
    assert!(matches!(
        idx.ifds[0].validity_sidecar(true, idx.tile_nodata()),
        ValiditySidecar::Mask(_)
    ));

    // Verify single-arg decode() fails loud rather than silently dropping the mismatched mask.
    let blk00 = idx
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .expect("tile (0,0)");
    assert!(
        blk00
            .decode(blk00.range().slice(&buf).unwrap(), None)
            .is_err()
    );
    match blk00.mask_block_plan() {
        Some(MaskBlockPlan::Stitched { pieces, .. }) => {
            // 3 non-sparse 16x16 quadrants overlap tile (0,0); quadrant (1,0) is sparse and omitted.
            assert_eq!(
                pieces.len(),
                3,
                "expected 3 populated mask pieces for tile (0,0)"
            );
        }
        other => panic!("expected Stitched plan for tile (0,0), got {other:?}"),
    }

    // Verify EVERY pixel in all 6 data tiles (including partial edge tiles and sparse quadrant).
    let mut valid_count = 0usize;
    let mut masked_count = 0usize;
    for dty in 0..d_down {
        for dtx in 0..d_across {
            let blk = idx
                .block(0, (dtx, dty), BandIndex::new(1).unwrap())
                .unwrap()
                .expect("populated data tile");
            let dec = blk.decode_from_slice(&buf).expect("decode stitched tile");
            for ly in 0..dth {
                let y = dty * dth + ly;
                for lx in 0..dtw {
                    let x = dtx * dtw + lx;
                    let px = (ly * dtw + lx) as usize;
                    let sample = dec.sample(px).expect("pixel in tile");
                    let exp_valid = expected_valid(x, y);
                    assert_eq!(
                        sample.valid, exp_valid,
                        "validity mismatch at image ({x},{y}) in tile ({dtx},{dty})"
                    );
                    if x < w && y < h {
                        if exp_valid {
                            assert_eq!(sample.value, SampleValue::U16(7));
                            valid_count += 1;
                        } else {
                            assert_eq!(sample.value, SampleValue::U16(900));
                            masked_count += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(valid_count > 0 && masked_count > 0);
    assert_eq!(valid_count + masked_count, (w * h) as usize);
}

/// Planar files go through the alpha sidecar, chunky ones through the codec. Both have to hide
/// the same bands.
#[test]
fn zero_alpha_hides_the_same_bands_chunky_and_planar_3330() {
    const F: bool = false;
    const T: bool = true;
    type Case = (
        &'static [u16],
        Option<&'static str>,
        &'static [u8],
        &'static [bool],
    );
    let cases: &[Case] = &[
        (&[2], None, &[0, 0, 0, 0], &[F, F, F, T]),
        (&[0, 1], None, &[0, 0, 0, 79, 0], &[F, F, F, T, T]),
        (&[0, 2], None, &[0, 0, 0, 79, 0], &[F, F, F, T, T]),
        (&[1, 0], None, &[0, 0, 0, 0, 79], &[F, F, F, T, T]),
        (&[2, 0], None, &[0, 0, 0, 0, 79], &[F, F, F, T, T]),
        (&[1], Some("193"), &[0, 0, 0, 0], &[T; 4]),
        (&[2], Some("193"), &[0, 0, 0, 0], &[T; 4]),
        (&[2], Some("193"), &[193, 10, 20, 255], &[F, T, T, T]),
        (&[2], Some("193"), &[0, 0, 0, 193], &[T; 4]),
        (&[0, 2], Some("193"), &[0, 0, 0, 79, 0], &[T; 5]),
        // Fractional nodata on an integer type is unrepresentable, so alpha stays in charge.
        (&[2], Some("0.5"), &[0, 7, 9, 0], &[F, F, F, T]),
        (&[2], Some("256"), &[0, 0, 0, 0], &[F, F, F, T]),
        (&[2], Some("nan"), &[0, 0, 0, 0], &[F, F, F, T]),
    ];
    for (layout, planar) in [(GeoTiffLayout::Chunky, 1u16), (GeoTiffLayout::Planar, 2)] {
        for &(extra_samples, nodata, pixel, valid) in cases {
            let extra_bytes: Vec<u8> = extra_samples.iter().flat_map(|v| v.to_le_bytes()).collect();
            let tiles = if planar == 2 {
                pixel.iter().map(|&b| vec![b]).collect()
            } else {
                vec![pixel.to_vec()]
            };
            let mut tif = crate::fixture::RawTiffBuilder::new(1, 1)
                .bands(pixel.len() as u16)
                .photometric(2)
                .planar(planar)
                .extra_tag(338, 3, extra_samples.len() as u32, extra_bytes)
                .geo_4326(0.0, 1.0, 1.0)
                .tiles_bytes(tiles);
            if let Some(nodata) = nodata {
                tif = tif.nodata(nodata);
            }
            let bytes = tif.build();
            let index = parse_cog(&bytes).unwrap();
            for (band, (&raw, &valid)) in pixel.iter().zip(valid).enumerate() {
                let band_index = BandIndex::new(band as u16 + 1).unwrap();
                let block = index.block(0, (0, 0), band_index).unwrap().unwrap();
                let sample = block.decode_from_slice(&bytes).unwrap().sample(0).unwrap();
                assert_eq!(sample.value, SampleValue::U8(raw));
                assert_eq!(
                    sample.valid, valid,
                    "{layout:?} {extra_samples:?} nodata={nodata:?} {pixel:?} band {band}"
                );
            }
        }
    }
}

#[test]
fn complex_int_fractional_and_oob_nodata_agree_across_block_and_tile_3330() {
    for (bps, sample_format, px_bytes, valid_nd, bad_nds) in [
        (
            32u16,
            5u16,
            [10i16, 20, 0, 0]
                .into_iter()
                .flat_map(i16::to_le_bytes)
                .collect::<Vec<u8>>(),
            "193",
            ["0.5", "193.000001", "40000"],
        ),
        (
            64u16,
            5u16,
            [10i32, 20, 0, 0]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<u8>>(),
            "193",
            ["0.5", "193.000001", "3000000000"],
        ),
    ] {
        for (nd, want_valid) in [
            (valid_nd, true),
            (bad_nds[0], false),
            (bad_nds[1], false),
            (bad_nds[2], false),
        ] {
            let bytes = crate::fixture::RawTiffBuilder::new(1, 1)
                .bands(2)
                .bps(bps)
                .sample_format(sample_format)
                .photometric(1)
                .extra_samples(2)
                .nodata(nd)
                .geo_4326(0.0, 1.0, 1.0)
                .pixels_bytes(px_bytes.clone())
                .build();
            let index = parse_cog(&bytes).unwrap();
            let block = index
                .block(0, (0, 0), BandIndex::new(1).unwrap())
                .unwrap()
                .unwrap();
            let sample = block.decode_from_slice(&bytes).unwrap().sample(0).unwrap();
            assert_eq!(
                sample.valid, want_valid,
                "bps={bps} nd={nd} CogIndex::block"
            );

            let ifd = index.full_res();
            let (off, len) = ifd.tile_byte_range(0, 0, 0).unwrap();
            let tile = cogzilla_codec::decode_tile_rows_with_mode(
                &bytes[off as usize..(off + len as u64) as usize],
                &ifd.layout,
                index.tile_nodata(),
                1,
                cogzilla_codec::TileDecodeMode::Masked,
            )
            .unwrap();
            let tile_valid = !tile.bands[0].data.get_f32(0).is_nan();
            assert_eq!(tile_valid, want_valid, "bps={bps} nd={nd} decode_tile");
        }
    }
}

#[test]
fn int64_and_uint64_float_formatted_nodata_agree_across_block_and_tile_3330() {
    for (sample_format, px_bytes) in [
        (
            1u16,
            [7u64, 0]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<u8>>(),
        ),
        (
            2u16,
            [7i64, 0]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect::<Vec<u8>>(),
        ),
    ] {
        for nd in ["193", "193.0", "1.93e2"] {
            let bytes = crate::fixture::RawTiffBuilder::new(1, 1)
                .bands(2)
                .bps(64)
                .sample_format(sample_format)
                .photometric(1)
                .extra_samples(2)
                .nodata(nd)
                .geo_4326(0.0, 1.0, 1.0)
                .pixels_bytes(px_bytes.clone())
                .build();
            let index = parse_cog(&bytes).unwrap();
            let block = index
                .block(0, (0, 0), BandIndex::new(1).unwrap())
                .unwrap()
                .unwrap();
            let sample = block.decode_from_slice(&bytes).unwrap().sample(0).unwrap();
            assert!(sample.valid, "sf={sample_format} nd={nd} CogIndex::block");

            let ifd = index.full_res();
            let (off, len) = ifd.tile_byte_range(0, 0, 0).unwrap();
            let tile = cogzilla_codec::decode_tile_rows_with_mode(
                &bytes[off as usize..(off + len as u64) as usize],
                &ifd.layout,
                index.tile_nodata(),
                1,
                cogzilla_codec::TileDecodeMode::Masked,
            )
            .unwrap();
            assert!(
                !tile.bands[0].data.get_f32(0).is_nan(),
                "sf={sample_format} nd={nd} decode_tile"
            );
        }
    }
}

#[test]
fn complex_int_near_integer_nodata_does_not_mask_opaque_colliding_sample_3330() {
    for (bps, px_bytes) in [
        (
            32u16,
            [193i16, 0, 255, 0]
                .into_iter()
                .flat_map(i16::to_le_bytes)
                .collect::<Vec<u8>>(),
        ),
        (
            64u16,
            [193i32, 0, 255, 0]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<u8>>(),
        ),
    ] {
        let bytes = crate::fixture::RawTiffBuilder::new(1, 1)
            .bands(2)
            .bps(bps)
            .sample_format(5)
            .photometric(1)
            .extra_samples(2)
            .nodata("193.000001")
            .geo_4326(0.0, 1.0, 1.0)
            .pixels_bytes(px_bytes)
            .build();
        let index = parse_cog(&bytes).unwrap();
        let block = index
            .block(0, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .unwrap();
        let sample = block.decode_from_slice(&bytes).unwrap().sample(0).unwrap();
        assert!(sample.valid, "bps={bps} CogIndex::block");

        let ifd = index.full_res();
        let (off, len) = ifd.tile_byte_range(0, 0, 0).unwrap();
        let tile = cogzilla_codec::decode_tile_rows_with_mode(
            &bytes[off as usize..(off + len as u64) as usize],
            &ifd.layout,
            index.tile_nodata(),
            1,
            cogzilla_codec::TileDecodeMode::Masked,
        )
        .unwrap();
        assert!(
            !tile.bands[0].data.get_f32(0).is_nan(),
            "bps={bps} decode_tile must not mask (193,0) under fractional nodata 193.000001"
        );
    }
}

#[test]
fn tiff_block_internal_mask_replaces_gdal_nodata_3109() {
    use crate::fixture::RawTiffBuilder;

    let mask = RawTiffBuilder::new(2, 1)
        .photometric(4)
        .new_subfile_type(4)
        .pixels_u8(&[255, 0]);
    let tiff = RawTiffBuilder::new(2, 1)
        .nodata("0")
        .pixels_u8(&[0, 0])
        .page(mask)
        .build();
    let idx = parse_cog(&tiff).expect("parse masked TIFF");
    let decoded = idx
        .block(0, (0, 0), BandIndex::new(1).unwrap())
        .unwrap()
        .expect("populated block")
        .decode_from_slice(&tiff)
        .expect("decode masked block");
    assert_eq!(
        [0, 1].map(|i| decoded.is_valid(i)),
        [Some(true), Some(false)]
    );
}
