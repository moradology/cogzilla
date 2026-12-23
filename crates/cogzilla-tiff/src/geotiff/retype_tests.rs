use super::*;
use crate::fixture::RawTiffBuilder;
use cogzilla_raster::SampleType as T;

fn f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// [`retype_f32_geotiff_with_options`] with no nodata fill, preparation or write options.
pub(super) fn retype_f32_geotiff(tif: &[u8], kind: T, mask: bool) -> Option<Bytes> {
    retype_f32_geotiff_with_options(tif, kind, mask, None, |v| v, GeoTiffWriteOptions::default())
}

/// The file `write_geotiff` makes of these samples in this type, as the retyped one must be.
fn made(
    sample: GeoTiffSample,
    bands: u16,
    extra: &[u16],
    bbox: [f64; 4],
    epsg: u16,
    pixels: &[u8],
) -> Bytes {
    let photometric = if bands - extra.len() as u16 == 3 {
        GeoTiffPhotometric::Rgb
    } else {
        GeoTiffPhotometric::MinIsBlack
    };
    let spec = GeoTiffSpec {
        width: 2,
        height: 1,
        bands,
        sample,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric,
        extra_samples: extra,
        nodata: None,
        bbox,
        epsg,
    };
    write_geotiff(&spec, |buf| buf.put_slice(pixels))
}

#[test]
fn a_float32_geotiff_is_rewritten_in_another_type() {
    let bbox = [
        -13_580_000.123_456_7,
        4_540_000.987_654_3,
        -13_579_961.9,
        4_540_019.1,
    ];
    // One band and its mask: a value, then a pixel that is not there.
    let f32_tif = encode_geotiff_f32(2, 1, &f32s(&[1.9, f32::NAN]), bbox, 3857, true);
    let u16_tif = retype_f32_geotiff(&f32_tif, T::Uint16, true).unwrap();
    let pixels: Vec<u8> = [1u16, u16::MAX, 0, u16::MIN]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        u16_tif,
        made(GeoTiffSample::U16, 2, &[2], bbox, 3857, &pixels)
    );
    // Signed, and degrees: emits 1 data band + 1-bit internal transparency mask IFD (#1158).
    let f32_tif = encode_geotiff_f32(
        2,
        1,
        &f32s(&[-2.5, f32::NAN]),
        [10.0, 40.0, 10.5, 40.25],
        4326,
        true,
    );
    let i16_tif = retype_f32_geotiff(&f32_tif, T::Int16, true).unwrap();
    let i16_idx = crate::parse_cog(&i16_tif).unwrap();
    let i16_ifd = i16_idx.full_res();
    assert_eq!(i16_ifd.sample_type, T::Int16);
    assert_eq!(i16_ifd.samples_per_pixel, 1);
    assert!(i16_ifd.extra_samples.is_empty());
    let i16_off = i16_ifd.tile_offsets[0] as usize;
    let i16_cnt = i16_ifd.tile_byte_counts[0] as usize;
    assert_eq!(
        &i16_tif[i16_off..i16_off + i16_cnt],
        [-2i16, 0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
            .as_slice()
    );
    let i16_mask_ifd = i16_ifd.mask_ifd.as_ref().expect("Int16 internal mask IFD");
    assert_eq!(i16_mask_ifd.bits_per_sample, 1);
    let moff = i16_mask_ifd.tile_offsets[0] as usize;
    let mcnt = i16_mask_ifd.tile_byte_counts[0] as usize;
    let i16_mask =
        cogzilla_codec::decode_mask_tile_rows(&i16_tif[moff..moff + mcnt], &i16_mask_ifd.layout, 1)
            .unwrap();
    assert_eq!(i16_mask, vec![255, 0]);
    // Three bands and no mask: every band is data.
    let f32_tif = encode_geotiff_f32(
        2,
        1,
        &f32s(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        bbox,
        32610,
        false,
    );
    let u8_tif = retype_f32_geotiff(&f32_tif, T::Uint8, false).unwrap();
    assert_eq!(
        u8_tif,
        made(GeoTiffSample::U8, 3, &[], bbox, 32610, &[1, 3, 5, 2, 4, 6])
    );
    // float32 stays float32 and loses its `nan` no-data; validity lives in internal mask IFD (#1158).
    let f32_tif = encode_geotiff_f32(2, 1, &f32s(&[0.5, 7.0]), bbox, 3857, true);
    let again = retype_f32_geotiff(&f32_tif, T::Float32, true).unwrap();
    let again_idx = crate::parse_cog(&again).unwrap();
    let again_ifd = again_idx.full_res();
    assert_eq!(again_ifd.sample_type, T::Float32);
    assert_eq!(again_ifd.samples_per_pixel, 1);
    assert!(again_ifd.extra_samples.is_empty());
    assert!(again_idx.nodata.is_none());
    let aoff = again_ifd.tile_offsets[0] as usize;
    let acnt = again_ifd.tile_byte_counts[0] as usize;
    assert_eq!(&again[aoff..aoff + acnt], f32s(&[0.5, 7.0]).as_slice());
    let again_mask_ifd = again_ifd
        .mask_ifd
        .as_ref()
        .expect("Float32 internal mask IFD");
    let amoff = again_mask_ifd.tile_offsets[0] as usize;
    let amcnt = again_mask_ifd.tile_byte_counts[0] as usize;
    let again_mask = cogzilla_codec::decode_mask_tile_rows(
        &again[amoff..amoff + amcnt],
        &again_mask_ifd.layout,
        1,
    )
    .unwrap();
    assert_eq!(again_mask, vec![255, 255]);
    // NaN in the mask band maps to `<T>::MIN` (invalid), not `<T>::MAX`.
    let nan_mask_tif = made(
        GeoTiffSample::F32,
        2,
        &[2],
        bbox,
        3857,
        &f32s(&[5.0, f32::NAN, 6.0, 255.0]),
    );
    let u16_nan = retype_f32_geotiff(&nan_mask_tif, T::Uint16, true).unwrap();
    let px_u16: Vec<u8> = [5u16, u16::MIN, 6, u16::MAX]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        u16_nan,
        made(GeoTiffSample::U16, 2, &[2], bbox, 3857, &px_u16)
    );
}

#[test]
fn what_is_not_a_float32_geotiff_is_left_alone() {
    let rgba = encode_geotiff_rgba(
        2,
        1,
        &[1, 2, 3, 255, 4, 5, 6, 255],
        [0.0, 0.0, 2.0, 1.0],
        3857,
        true,
    );
    assert!(retype_f32_geotiff(&rgba, T::Uint16, true).is_none());
    let f32_tif = encode_geotiff_f32(2, 1, &f32s(&[1.0, 2.0]), [0.0, 0.0, 2.0, 1.0], 3857, false);
    assert!(retype_f32_geotiff(&f32_tif, T::Uint16, true).is_none());
    assert!(retype_f32_geotiff(&f32_tif[..f32_tif.len() - 1], T::Uint16, false).is_none());
    assert!(retype_f32_geotiff(b"II*\0 not a tiff at all", T::Uint16, false).is_none());
    assert!(retype_f32_geotiff(b"\x93NUMPY", T::Uint16, false).is_none());
}

#[test]
fn retype_f32_geotiff_replaces_nan_with_zero_on_valid_masked_pixels() {
    let bbox = [0.0, 0.0, 2.0, 1.0];
    // 2-band CHW + mask (2x1): pixel 0 has band0=NaN, band1=100.0 (valid); pixel 1 has both NaN (masked).
    let f32_tif = encode_geotiff_f32(
        2,
        1,
        &f32s(&[f32::NAN, f32::NAN, 100.0, f32::NAN]),
        bbox,
        3857,
        true,
    );
    let retyped = retype_f32_geotiff(&f32_tif, T::Float32, true).expect("retype f32 geotiff");
    let idx = crate::parse_cog(&retyped).unwrap();
    let ifd = idx.full_res();
    assert_eq!(ifd.samples_per_pixel, 2);
    assert_eq!(ifd.extra_samples, vec![0]);
    let off = ifd.tile_offsets[0] as usize;
    let cnt = ifd.tile_byte_counts[0] as usize;
    // Chunky data layout: [px0_b0, px0_b1, px1_b0, px1_b1]
    let got: Vec<f32> = retyped[off..off + cnt]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(got.len(), 4);
    assert_eq!(got[0], 0.0, "valid pixel band0 NaN must become 0.0");
    assert_eq!(got[1], 100.0);
    assert!(got[2].is_nan(), "masked pixel band0 stays NaN");
    assert!(got[3].is_nan(), "masked pixel band1 stays NaN");
    let mask_ifd = ifd.mask_ifd.as_ref().expect("Float32 internal mask IFD");
    let moff = mask_ifd.tile_offsets[0] as usize;
    let mcnt = mask_ifd.tile_byte_counts[0] as usize;
    let mask =
        cogzilla_codec::decode_mask_tile_rows(&retyped[moff..moff + mcnt], &mask_ifd.layout, 1)
            .unwrap();
    assert_eq!(mask, vec![255, 0]);
}

#[test]
fn retype_planar_float_uses_output_band_fills_before_casting() {
    // Two planar data strips and a mask. The last pixel is fully absent.
    let nan = f32::NAN;
    let input = RawTiffBuilder::new(3, 1)
        .geo_4326_bbox([0., 0., 3., 1.])
        .bands(3)
        .planar(2)
        .bps(32)
        .sample_format(3)
        .extra_samples(2)
        .tiles_bytes(vec![
            f32s(&[nan, 1., nan]),
            f32s(&[0., nan, nan]),
            f32s(&[255., 255., 0.]),
        ])
        .build();
    let out = retype_f32_geotiff_with_options(
        &input,
        T::Float32,
        true,
        NodataFill::PerBand(&[-20001., -99.99]),
        |v| v,
        Default::default(),
    )
    .unwrap();
    let idx = crate::parse_cog(&out).unwrap();
    let ifd = idx.full_res();
    assert!(idx.nodata_raw.is_none());
    assert_eq!(ifd.planar_config, crate::PlanarConfig::Planar);
    assert_eq!(
        decode_mask_ifd_pixels(&out, ifd.mask_ifd.as_ref().unwrap()).unwrap(),
        [255, 255, 0]
    );
    for (band, expected) in [[-20001., 1., nan], [0., -99.99, nan]].iter().enumerate() {
        let off = ifd.tile_offsets[band] as usize;
        assert_eq!(&out[off..off + 12], f32s(expected));
    }
}

#[test]
fn retype_npy_and_geotiff_agree_across_both_mask_conventions() {
    let bbox = [0.0, 0.0, 2.0, 1.0];
    // Both mask conventions: (255.0 / 0.0) and (f32::MAX / f32::MIN).
    for (valid_m, masked_m) in [(255.0f32, 0.0f32), (f32::MAX, f32::MIN)] {
        // 2-band 2x1 CHW + explicit mask plane:
        // px0: b0=NaN, b1=100.0, mask=valid_m -> b0 must become 0, b1=100, mask=valid
        // px1: b0=NaN, b1=NaN,   mask=masked_m -> b0/b1 stay absent (NaN for f32, 0 for int), mask=invalid
        // Chunky GeoTIFF with the exact same 2 pixels: [px0_b0, px0_b1, px0_m, px1_b0, px1_b1, px1_m].
        let chunky = [f32::NAN, 100.0, valid_m, f32::NAN, f32::NAN, masked_m];
        let tif_in = made(GeoTiffSample::F32, 3, &[0, 2], bbox, 3857, &f32s(&chunky));

        for kind in [T::Float32, T::Int16, T::Uint16] {
            let tif_out = retype_f32_geotiff(&tif_in, kind, true).expect("retype tif");
            let idx = crate::parse_cog(&tif_out).unwrap();
            let ifd = idx.full_res();
            let off = ifd.tile_offsets[0] as usize;
            let cnt = ifd.tile_byte_counts[0] as usize;
            let tif_body = &tif_out[off..off + cnt];

            match kind {
                T::Float32 => {
                    assert_eq!(ifd.samples_per_pixel, 2);
                    let tf_chunky: Vec<f32> = tif_body
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    assert_eq!(tf_chunky[0], 0.0);
                    assert_eq!(tf_chunky[1], 100.0);
                    assert!(
                        tf_chunky[2].is_nan(),
                        "masked px1 b0 must stay NaN under ({valid_m}, {masked_m})"
                    );
                    assert!(
                        tf_chunky[3].is_nan(),
                        "masked px1 b1 must stay NaN under ({valid_m}, {masked_m})"
                    );
                    let mask_ifd = ifd.mask_ifd.as_ref().expect("Float32 internal mask IFD");
                    let moff = mask_ifd.tile_offsets[0] as usize;
                    let mcnt = mask_ifd.tile_byte_counts[0] as usize;
                    let mask = cogzilla_codec::decode_mask_tile_rows(
                        &tif_out[moff..moff + mcnt],
                        &mask_ifd.layout,
                        1,
                    )
                    .unwrap();
                    assert_eq!(mask, vec![255, 0]);
                }
                T::Int16 => {
                    assert_eq!(ifd.samples_per_pixel, 2);
                    let tc: Vec<i16> = tif_body
                        .chunks_exact(2)
                        .map(|c| i16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    assert_eq!(
                        tc,
                        vec![0, 100, 0, 0],
                        "Int16 values must match under ({valid_m}, {masked_m})"
                    );
                    let mask_ifd = ifd.mask_ifd.as_ref().expect("Int16 internal mask IFD");
                    let moff = mask_ifd.tile_offsets[0] as usize;
                    let mcnt = mask_ifd.tile_byte_counts[0] as usize;
                    let mask = cogzilla_codec::decode_mask_tile_rows(
                        &tif_out[moff..moff + mcnt],
                        &mask_ifd.layout,
                        1,
                    )
                    .unwrap();
                    assert_eq!(mask, vec![255, 0]);
                }
                T::Uint16 => {
                    assert_eq!(ifd.samples_per_pixel, 2);
                    assert_eq!(ifd.extra_samples, [0]);
                    let mask =
                        decode_mask_ifd_pixels(&tif_out, ifd.mask_ifd.as_ref().unwrap()).unwrap();
                    assert_eq!(mask, [255, 0]);
                    let tc: Vec<_> = tif_body
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .copied()
                        .map(u16::from_le_bytes)
                        .collect();
                    assert_eq!(
                        tc,
                        [0, 100, 0, 0],
                        "Uint16 values under ({valid_m}, {masked_m})"
                    );
                }
                _ => unreachable!(),
            }
        }
    }
}

#[test]
fn retype_f32_geotiff_preserves_continuous_u8_and_u16_alpha() {
    let bbox = [0.0, 0.0, 6.0, 1.0];
    let u16_alphas: [u16; 6] = [0, 1, 16384, 32768, 65534, 65535];
    let f32_alpha: Vec<f32> = u16_alphas
        .iter()
        .map(|&a| f32::from(a) * (255.0 / 65535.0))
        .collect();
    let data_band: [f32; 6] = [f32::NAN, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0];
    let hdr = super::writer_tests::test_encode_npy_f32_header(2, 1, 6);
    let mut npy_in = Vec::with_capacity(hdr.len() + 12 * 4);
    npy_in.extend_from_slice(&hdr);
    for v in data_band.iter().chain(f32_alpha.iter()) {
        npy_in.extend_from_slice(&v.to_le_bytes());
    }
    let f32_tif =
        encode_geotiff_from_f32_npy(&npy_in, bbox, 4326, true).expect("encode from f32 npy");
    let staged = crate::parse_cog(&f32_tif).unwrap();
    let mask = staged.full_res().mask_ifd.as_ref().unwrap();
    assert_eq!(
        decode_mask_ifd_pixels(&f32_tif, mask).unwrap(),
        [0, 255, 255, 255, 255, 255]
    );
    let u16_tif = retype_f32_geotiff(&f32_tif, T::Uint16, true).expect("retype u16");
    let u16_body = &u16_tif[u16_tif.len() - 6 * 2 * 2..];
    let u16_samples: Vec<u16> = u16_body
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let got_u16_alpha: Vec<u16> = u16_samples.iter().skip(1).step_by(2).copied().collect();
    assert_eq!(
        got_u16_alpha, u16_alphas,
        "uint16 GeoTIFF must preserve continuous 0..=65535 alpha"
    );

    let u8_alphas: [u8; 6] = [0, 1, 64, 128, 254, 255];
    let f32_alpha_u8: Vec<f32> = u8_alphas.iter().map(|&a| f32::from(a)).collect();
    let mut npy_u8 = Vec::with_capacity(hdr.len() + 12 * 4);
    npy_u8.extend_from_slice(&hdr);
    for v in [f32::NAN, 10.0, 20.0, 30.0, 40.0, 50.0]
        .iter()
        .chain(f32_alpha_u8.iter())
    {
        npy_u8.extend_from_slice(&v.to_le_bytes());
    }
    let f32_tif_u8 =
        encode_geotiff_from_f32_npy(&npy_u8, bbox, 4326, true).expect("encode u8 from f32 npy");
    let u8_tif = retype_f32_geotiff(&f32_tif_u8, T::Uint8, true).expect("retype u8");
    let u8_body = &u8_tif[u8_tif.len() - 6 * 2..];
    let got_u8_alpha: Vec<u8> = u8_body.iter().skip(1).step_by(2).copied().collect();
    assert_eq!(
        got_u8_alpha, u8_alphas,
        "uint8 GeoTIFF must preserve continuous 0..=255 alpha"
    );
}

#[test]
fn reencode_staged_geotiff_handles_nan_overviews_and_mask_ifd() {
    let options = GeoTiffWriteOptions {
        compression: Compression::Deflate,
        tile_size: Some(16),
        overviews: true,
        ..Default::default()
    };
    // 32x32 f32 with NaN at (0,0) and 10.0 elsewhere: 2x overview pixel (0,0) must exclude NaN.
    let mut f32_vals = vec![10.0f32; 32 * 32];
    f32_vals[0] = f32::NAN;
    let staged_f32 = encode_geotiff_f32(
        32,
        32,
        &f32s(&f32_vals),
        [0.0, 0.0, 32.0, 32.0],
        3857,
        false,
    );
    let out_f32 = reencode_staged_geotiff_if_needed(staged_f32, options);
    let idx = crate::parse_cog(&out_f32).unwrap();
    assert_eq!(idx.ifds.len(), 2);
    let ovr = &idx.ifds[1];
    let (off, len) = ovr.tile_byte_range(0, 0, 0).unwrap();
    let tile = cogzilla_codec::decode_tile_rows_exact_unmasked(
        &out_f32[off as usize..off as usize + len as usize],
        &ovr.layout,
        None,
        16,
    )
    .unwrap();
    assert_eq!(tile.bands[0].data.get_f64(0), 10.0);

    // Int16 staged TIFF with 1-bit internal mask IFD preserves mask across re-encode.
    let staged_i16 = retype_f32_geotiff(
        &encode_geotiff_f32(
            2,
            1,
            &f32s(&[-2.5, f32::NAN]),
            [10.0, 40.0, 10.5, 40.25],
            4326,
            true,
        ),
        T::Int16,
        true,
    )
    .unwrap();
    let out_i16 = reencode_staged_geotiff_if_needed(staged_i16, options);
    let idx = crate::parse_cog(&out_i16).unwrap();
    let ifd = idx.full_res();
    assert_eq!(ifd.sample_type, T::Int16);
    assert_eq!(ifd.compression, Compression::Deflate);
    assert!(!ifd.is_stripped);
    let mask_ifd = ifd
        .mask_ifd
        .as_deref()
        .expect("preserved internal mask IFD");
    assert_eq!(
        decode_mask_ifd_pixels(&out_i16, mask_ifd).unwrap(),
        vec![255, 0]
    );
}

#[test]
fn retype_big_endian_single_strip_float() {
    for big in [false, true] {
        for bits in [32u32, 64] {
            let mut src = Vec::from(&b"MM"[..]);
            let offset = if big {
                16 + 8 + 11 * 20 + 8
            } else {
                8 + 2 + 11 * 12 + 4
            };
            let matrix_offset = offset + bits / 8;
            if big {
                src.put_u16(43);
                src.put_u16(8);
                src.put_u16(0);
                src.put_u64(16);
                src.put_u64(11);
            } else {
                src.put_u16(42);
                src.put_u32(8);
                src.put_u16(11);
            }
            for (tag, ty, count, value) in [
                (TAG_IMAGE_WIDTH, TYPE_LONG, 1u32, 1),
                (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 1),
                (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, bits),
                (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
                (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
                (TAG_STRIP_OFFSETS, TYPE_LONG, 1, offset),
                (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
                (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 1),
                (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, bits / 8),
                (TAG_SAMPLE_FORMAT, TYPE_SHORT, 1, 3),
                (TAG_MODEL_TRANSFORMATION, TYPE_DOUBLE, 16, matrix_offset),
            ] {
                src.put_u16(tag);
                src.put_u16(ty);
                if big {
                    src.put_u64(u64::from(count));
                } else {
                    src.put_u32(count);
                }
                if big {
                    if count > 1 {
                        src.put_u64(u64::from(value));
                    } else {
                        src.put_u32(if ty == TYPE_SHORT { value << 16 } else { value });
                        src.put_u32(0);
                    }
                } else {
                    src.put_u32(if ty == TYPE_SHORT { value << 16 } else { value });
                }
            }
            src.resize(offset as usize, 0); // null next IFD
            if bits == 32 {
                src.extend([0x3f, 0x80, 0, 0]);
            } else {
                src.put_f64(1.);
            }
            for v in [
                1.0_f64, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ] {
                src.put_f64(v);
            }
            let out = retype_f32_geotiff(&src, T::Uint8, false).unwrap();
            let index = crate::parse_cog(&out).unwrap();
            assert_eq!(out[index.full_res().tile_offsets[0] as usize], 1);
        }
    }
}

#[test]
fn staging_and_retyping_reject_unknown_or_custom_crs() {
    let options = GeoTiffWriteOptions {
        tile_size: Some(16),
        ..Default::default()
    };
    let source = encode_geotiff_f32(1, 1, &f32s(&[42.]), [0., 0., 1., 1.], 4326, false);
    let mut custom = source.to_vec();
    // Keep GeographicTypeGeoKey=4326 as a base datum but declare a projected model.
    let model = custom
        .windows(8)
        .position(|w| w == [0, 4, 0, 0, 1, 0, 2, 0])
        .unwrap();
    custom[model + 6] = 1;
    // A projection key without a model type also makes 4326 a base datum.
    let mut projection_only = custom.clone();
    projection_only[model..model + 2].copy_from_slice(&3074_u16.to_le_bytes());
    projection_only[model + 6..model + 8].copy_from_slice(&32767_u16.to_le_bytes());
    for data in [
        Bytes::from(custom),
        Bytes::from(projection_only),
        encode_geotiff_f32(1, 1, &f32s(&[42.]), [0., 0., 1., 1.], 32767, false),
    ] {
        assert!(retype_f32_geotiff(&data, T::Uint8, false).is_none());
        assert!(matches!(
            crate::try_reencode_staged_geotiff_if_needed(data.clone(), options),
            Err(TiffError::Unsupported(_))
        ));
        assert_eq!(
            crate::reencode_staged_geotiff_if_needed(data.clone(), options),
            data
        );
    }
    let truncated = source.slice(..source.len() - 1);
    assert!(crate::try_reencode_staged_geotiff_if_needed(truncated.clone(), options).is_err());
    assert_eq!(
        crate::reencode_staged_geotiff_if_needed(truncated.clone(), options),
        truncated
    );
    assert!(
        crate::try_reencode_staged_geotiff_if_needed(
            source,
            GeoTiffWriteOptions {
                tile_size: Some(7),
                ..options
            }
        )
        .is_err()
    );
}

#[test]
fn affine_without_crs_stays_untagged_through_retyping_and_fallback() {
    let source = Bytes::from(
        RawTiffBuilder::new(1, 1)
            .scale_tiepoint([2., 3., 0.], vec![0., 0., 0., 17., 23., 0.])
            .pixels_f32(&[42.5])
            .build(),
    );
    let transform = crate::parse_cog(&source).unwrap().full_res().pixel_to_crs;
    let options = GeoTiffWriteOptions {
        tile_size: Some(16),
        ..Default::default()
    };
    let typed =
        retype_f32_geotiff_with_options(&source, T::Uint8, false, None, |v| v, options).unwrap();
    let staged = try_reencode_staged_geotiff_if_needed(source.clone(), options).unwrap();
    assert_eq!(reencode_staged_geotiff_if_needed(source, options), staged);
    for (data, kind, value) in [(typed, T::Uint8, 42.), (staged, T::Float32, 42.5)] {
        let index = crate::parse_cog(&data).unwrap();
        let ifd = index.full_res();
        assert!(!ifd.is_stripped);
        assert_eq!(ifd.sample_type, kind);
        assert_eq!(ifd.pixel_to_crs, transform);
        assert_eq!(index.georef(), crate::Georef::Affine);
        assert_eq!(index.epsg(), None);
        let count = u16::from_le_bytes([data[8], data[9]]) as usize;
        assert!(
            !data[10..]
                .chunks_exact(12)
                .take(count)
                .any(|e| e[..2] == TAG_GEO_KEY_DIRECTORY.to_le_bytes())
        );
        let (off, len) = ifd.tile_byte_range(0, 0, 0).unwrap();
        let decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(
            &data[off as usize..off as usize + len as usize],
            &ifd.layout,
            None,
            16,
        )
        .unwrap();
        assert_eq!(decoded.bands[0].data.get_f64(0), value);
    }
}

#[test]
fn rewriting_requires_an_actual_affine_transform() {
    let options = GeoTiffWriteOptions {
        tile_size: Some(16),
        ..Default::default()
    };
    let gcps = [
        [0., 0., 0., 12., 45., 0.],
        [1., 0., 0., 13., 45., 0.],
        [0., 1., 0., 12., 44., 0.],
        [1., 1., 0., 13., 44., 0.],
    ];
    let mut rpc = vec![0.; 92];
    rpc[7..12].fill(1.);
    // Line = latitude, sample = longitude, both denominators = 1.
    for i in [14, 32, 53, 72] {
        rpc[i] = 1.;
    }
    let base = || RawTiffBuilder::new(2, 2).pixels_f32(&[1., 2., 3., 4.]);
    for (source, expected) in [
        (
            base().gcps_4326(&[]),
            crate::Georef::None {
                rpc_unusable: false,
            },
        ),
        (
            base().gcps_4326(&gcps),
            crate::Georef::Gcp { residual_px: 0. },
        ),
        (base().rpc(rpc), crate::Georef::RpcOnly),
    ] {
        let data = Bytes::from(source.build());
        let georef = crate::parse_cog(&data).unwrap().georef();
        assert_eq!(
            std::mem::discriminant(&georef),
            std::mem::discriminant(&expected),
            "{georef:?}"
        );
        assert!(retype_f32_geotiff(&data, T::Uint8, false).is_none());
        assert!(matches!(
            try_reencode_staged_geotiff_if_needed(data.clone(), options),
            Err(TiffError::Unsupported(_))
        ));
        assert_eq!(
            reencode_staged_geotiff_if_needed(data.clone(), options),
            data
        );
    }
}

#[test]
fn staging_rejects_samples_that_require_conversion() {
    let options = GeoTiffWriteOptions {
        tile_size: Some(16),
        ..Default::default()
    };
    for (bits, format, kind) in [
        (32, 5, T::CInt16),
        (64, 5, T::CInt32),
        (64, 6, T::CFloat32),
        (128, 6, T::CFloat64),
        (16, 3, T::Float16),
        (4, 1, T::Uint4),
    ] {
        let data = Bytes::from(
            RawTiffBuilder::new(1, 1)
                .geo_4326(3., 4., 1.)
                .bps(bits)
                .sample_format(format)
                .pixels_bytes(vec![1; usize::from(bits.div_ceil(8))])
                .build(),
        );
        assert_eq!(
            crate::parse_cog(&data).unwrap().full_res().sample_type,
            kind
        );
        assert!(matches!(
            try_reencode_staged_geotiff_if_needed(data.clone(), options),
            Err(TiffError::Unsupported(_))
        ));
        assert_eq!(
            reencode_staged_geotiff_if_needed(data.clone(), options),
            data
        );
    }
}

#[test]
fn predicted_strips_require_decoding_before_rewrite() {
    let mut pixels = f32s(&[42., 57.]);
    cogzilla_codec::predictor::encode_predictor3_f32(&mut pixels, 2, 1, 1).unwrap();
    let data = Bytes::from(
        RawTiffBuilder::new(2, 1)
            .geo_4326(3., 4., 1.)
            .bps(32)
            .sample_format(3)
            .predictor(3)
            .pixels_bytes(pixels)
            .build(),
    );
    let options = GeoTiffWriteOptions {
        tile_size: Some(16),
        ..Default::default()
    };
    assert!(matches!(
        try_reencode_staged_geotiff_if_needed(data.clone(), options),
        Err(TiffError::UnsupportedPredictor(3))
    ));
    assert_eq!(
        reencode_staged_geotiff_if_needed(data.clone(), options),
        data
    );
    let typed = retype_f32_geotiff(&data, T::Uint8, false).unwrap();
    let off = crate::parse_cog(&typed).unwrap().full_res().tile_offsets[0] as usize;
    assert_eq!(&typed[off..off + 2], &[42, 57]);
}

#[test]
fn staging_rejects_tiles_larger_than_vec_capacity() {
    let options = GeoTiffWriteOptions {
        tile_size: Some(u32::MAX - 15),
        ..Default::default()
    };
    let source = Bytes::from(
        RawTiffBuilder::new(1, 1)
            .geo_4326(3., 4., 1.)
            .pixels_u8(&[1])
            .build(),
    );
    assert!(matches!(
        try_reencode_staged_geotiff_if_needed(source.clone(), options),
        Err(TiffError::Codec(cogzilla_codec::CodecError::Unsupported(_)))
    ));
    assert_eq!(
        reencode_staged_geotiff_if_needed(source.clone(), options),
        source
    );
}
