use super::*;
use cogzilla_proj::CrsModel;

fn slab(vals: &[f32]) -> AlignedF32Slab {
    let mut s = AlignedF32Slab::new_uninit(vals.len());
    s.as_mut_slice().copy_from_slice(vals);
    s
}

fn sample_geobox(w: u32, h: u32) -> GeoBox {
    GeoBox::from_bbox(
        [0.0, 0.0, f64::from(w), f64::from(h)],
        CrsModel::WGS84,
        w,
        h,
    )
    .unwrap()
}

#[test]
fn raster_planes_sample_type_len_empty_and_slice_views() {
    let cases: Vec<(RasterPlanes, SampleType, usize, bool, bool)> = vec![
        (
            RasterPlanes::Bool(vec![0, 1, 2]),
            SampleType::Bool,
            3,
            false,
            true,
        ),
        (
            RasterPlanes::U8(vec![10, 20]),
            SampleType::Uint8,
            2,
            false,
            true,
        ),
        (
            RasterPlanes::I8(vec![-5, 5]),
            SampleType::Int8,
            2,
            false,
            false,
        ),
        (
            RasterPlanes::U16(vec![100]),
            SampleType::Uint16,
            1,
            false,
            false,
        ),
        (
            RasterPlanes::I16(vec![-100]),
            SampleType::Int16,
            1,
            false,
            false,
        ),
        (
            RasterPlanes::U32(vec![1000]),
            SampleType::Uint32,
            1,
            false,
            false,
        ),
        (
            RasterPlanes::I32(vec![-1000]),
            SampleType::Int32,
            1,
            false,
            false,
        ),
        (
            RasterPlanes::U64(vec![10_000]),
            SampleType::Uint64,
            1,
            false,
            false,
        ),
        (
            RasterPlanes::I64(vec![-10_000]),
            SampleType::Int64,
            1,
            false,
            false,
        ),
        (
            RasterPlanes::F16(vec![half::f16::from_f32(1.5)]),
            SampleType::Float16,
            1,
            false,
            false,
        ),
        (
            RasterPlanes::F32(slab(&[1.0, 2.0])),
            SampleType::Float32,
            2,
            true,
            false,
        ),
        (
            RasterPlanes::F64(vec![3.5]),
            SampleType::Float64,
            1,
            false,
            false,
        ),
        (
            RasterPlanes::ComplexF32(vec![[3.0, 4.0]]),
            SampleType::CFloat32,
            1,
            false,
            false,
        ),
        (
            RasterPlanes::ComplexF64(vec![[5.0, 12.0]]),
            SampleType::CFloat64,
            1,
            false,
            false,
        ),
    ];

    for (planes, expected_ty, expected_len, expect_f32, expect_u8) in cases {
        assert_eq!(planes.sample_type(), expected_ty);
        assert_eq!(planes.len(), expected_len);
        assert!(!planes.is_empty());
        assert_eq!(planes.as_f32_slice().is_some(), expect_f32);
        assert_eq!(planes.as_u8_slice().is_some(), expect_u8);
        let dbg = format!("{planes:?}");
        assert!(dbg.contains("RasterPlanes"));
        assert!(dbg.contains(&format!("len: {expected_len}")));
    }

    let empty = RasterPlanes::U8(Vec::new());
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
}

#[test]
fn raster_planes_band_to_f32_converts_all_variants_and_checks_bounds() {
    assert_eq!(
        RasterPlanes::Bool(vec![0, 1, 7, 0]).band_to_f32(1, 2),
        Some(vec![1.0, 0.0])
    );
    assert_eq!(
        RasterPlanes::U8(vec![1, 2, 3, 4]).band_to_f32(1, 2),
        Some(vec![3.0, 4.0])
    );
    assert_eq!(
        RasterPlanes::I8(vec![-2, 4]).band_to_f32(0, 2),
        Some(vec![-2.0, 4.0])
    );
    assert_eq!(
        RasterPlanes::U16(vec![500, 600]).band_to_f32(0, 2),
        Some(vec![500.0, 600.0])
    );
    assert_eq!(
        RasterPlanes::I16(vec![-500, 600]).band_to_f32(0, 2),
        Some(vec![-500.0, 600.0])
    );
    assert_eq!(
        RasterPlanes::U32(vec![12, 34]).band_to_f32(0, 2),
        Some(vec![12.0, 34.0])
    );
    assert_eq!(
        RasterPlanes::I32(vec![-12, 34]).band_to_f32(0, 2),
        Some(vec![-12.0, 34.0])
    );
    assert_eq!(
        RasterPlanes::U64(vec![100, 200]).band_to_f32(0, 2),
        Some(vec![100.0, 200.0])
    );
    assert_eq!(
        RasterPlanes::I64(vec![-100, 200]).band_to_f32(0, 2),
        Some(vec![-100.0, 200.0])
    );
    assert_eq!(
        RasterPlanes::F16(vec![half::f16::from_f32(2.5), half::f16::from_f32(-0.5)])
            .band_to_f32(0, 2),
        Some(vec![2.5, -0.5])
    );
    assert_eq!(
        RasterPlanes::F32(slab(&[1.25, 2.5, 3.75, 4.0])).band_to_f32(1, 2),
        Some(vec![3.75, 4.0])
    );
    assert_eq!(
        RasterPlanes::F64(vec![-1.5, 2.25]).band_to_f32(0, 2),
        Some(vec![-1.5, 2.25])
    );
    assert_eq!(
        RasterPlanes::ComplexF32(vec![[3.0, 4.0], [0.0, 0.0]]).band_to_f32(0, 2),
        Some(vec![5.0, 0.0])
    );
    assert_eq!(
        RasterPlanes::ComplexF64(vec![[5.0, 12.0], [8.0, 15.0]]).band_to_f32(0, 2),
        Some(vec![13.0, 17.0])
    );

    // Out-of-bounds and arithmetic overflow return None.
    let p = RasterPlanes::U8(vec![1, 2, 3, 4]);
    assert_eq!(p.band_to_f32(2, 2), None);
    assert_eq!(p.band_to_f32(0, 5), None);
    assert_eq!(p.band_to_f32(usize::MAX, 2), None);
}

#[test]
fn raster_planes_from_f32_planes_and_zero_copy_band_slice() {
    let b0 = [1.0f32, 2.0, 3.0];
    let b1 = [4.0f32, 5.0, 6.0];
    let packed = RasterPlanes::from_f32_planes(&[&b0, &b1]);
    assert_eq!(packed.len(), 6);
    assert_eq!(
        packed.as_f32_slice(),
        Some(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..])
    );
    assert_eq!(packed.band_f32_slice(0, 3), Some(&b0[..]));
    assert_eq!(packed.band_f32_slice(1, 3), Some(&b1[..]));
    assert_eq!(packed.band_f32_slice(2, 3), None);
    assert_eq!(packed.band_f32_slice(usize::MAX, 3), None);

    let non_f32 = RasterPlanes::U8(vec![1, 2, 3]);
    assert_eq!(non_f32.band_f32_slice(0, 3), None);

    let empty = RasterPlanes::from_f32_planes(&[]);
    assert!(empty.is_empty());
    assert_eq!(empty.as_f32_slice(), Some(&[][..]));
}

#[test]
fn band_buffer_magnitude_and_debug_formatting() {
    let scalar = BandBuffer::Scalar(RasterPlanes::I16(vec![-3, 4]));
    assert_eq!(scalar.to_f32_magnitude(), vec![-3.0, 4.0]);
    assert!(format!("{scalar:?}").contains("Scalar"));

    let c32 = BandBuffer::ComplexF32 {
        re: slab(&[3.0, 6.0]),
        im: slab(&[4.0, 8.0]),
    };
    assert_eq!(c32.to_f32_magnitude(), vec![5.0, 10.0]);
    assert!(format!("{c32:?}").contains("ComplexF32"));

    let c64 = BandBuffer::ComplexF64 {
        re: vec![5.0, 0.0],
        im: vec![12.0, -7.0],
    };
    assert_eq!(c64.to_f32_magnitude(), vec![13.0, 7.0]);
    assert!(format!("{c64:?}").contains("ComplexF64"));
}

#[test]
fn raster_storage_contiguous_and_heterogeneous_accessors() {
    let contig = RasterStorage::ContiguousChw {
        bands: 2,
        data: RasterPlanes::from_f32_planes(&[&[1.0, 2.0], &[3.0, 4.0]]),
    };
    assert_eq!(contig.bands(), 2);
    assert!(contig.is_contiguous_chw());
    assert_eq!(contig.contiguous_f32(), Some(&[1.0, 2.0, 3.0, 4.0][..]));
    assert_eq!(contig.band_f32_slice(0, 2), Some(&[1.0, 2.0][..]));
    assert_eq!(contig.band_f32_slice(1, 2), Some(&[3.0, 4.0][..]));
    assert_eq!(contig.band_to_f32(1, 2), Some(vec![3.0, 4.0]));
    assert_eq!(contig.band_to_f32(2, 2), None);

    let hetero = RasterStorage::Heterogeneous(vec![
        BandBuffer::Scalar(RasterPlanes::F32(slab(&[10.0, 20.0]))),
        BandBuffer::Scalar(RasterPlanes::U8(vec![5, 6])),
        BandBuffer::ComplexF32 {
            re: slab(&[3.0, 0.0]),
            im: slab(&[4.0, 9.0]),
        },
    ]);
    assert_eq!(hetero.bands(), 3);
    assert!(!hetero.is_contiguous_chw());
    assert_eq!(hetero.contiguous_f32(), None);
    assert_eq!(hetero.band_f32_slice(0, 2), Some(&[10.0, 20.0][..]));
    assert_eq!(hetero.band_f32_slice(1, 2), None);
    assert_eq!(hetero.band_f32_slice(2, 2), None);
    assert_eq!(hetero.band_f32_slice(3, 2), None);
    assert_eq!(hetero.band_to_f32(0, 2), Some(vec![10.0, 20.0]));
    assert_eq!(hetero.band_to_f32(1, 2), Some(vec![5.0, 6.0]));
    assert_eq!(hetero.band_to_f32(2, 2), Some(vec![5.0, 9.0]));
    assert_eq!(hetero.band_to_f32(3, 2), None);
}

#[test]
fn raster_mask_validity_and_alpha_helpers() {
    let all_valid = RasterMask::AllValid;
    assert!(all_valid.is_all_valid());
    assert_eq!(all_valid.as_alpha_slice(), None);
    assert_eq!(all_valid.to_alpha_vec(4), vec![255, 255, 255, 255]);

    let opaque = RasterMask::AlphaU8(vec![255, 255, 255]);
    assert!(opaque.is_all_valid());
    assert_eq!(opaque.as_alpha_slice(), Some(&[255, 255, 255][..]));
    assert_eq!(opaque.to_alpha_vec(3), vec![255, 255, 255]);

    let partial = RasterMask::AlphaU8(vec![255, 0, 255]);
    assert!(!partial.is_all_valid());
    assert_eq!(partial.as_alpha_slice(), Some(&[255, 0, 255][..]));
    assert_eq!(partial.to_alpha_vec(3), vec![255, 0, 255]);
}

#[test]
fn band_meta_default_and_raster_buffer_dimensions() {
    let meta = BandMeta::default();
    assert_eq!(meta.name, "");
    assert_eq!(meta.source_sample_type, SampleType::Float32);
    assert_eq!(meta.nodata, None);
    assert_eq!(meta.scale, 1.0);
    assert_eq!(meta.offset, 0.0);
    assert_eq!(meta.description, None);
    assert_eq!(meta.wavelength, None);
    assert_eq!(meta.colorinterp, None);

    let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 2.0], CrsModel::WGS84, 4, 2).unwrap();
    let buf = RasterBuffer::try_new(
        geobox,
        RasterStorage::ContiguousChw {
            bands: 2,
            data: RasterPlanes::from_f32_planes(&[
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            ]),
        },
        RasterMask::AllValid,
        vec![meta.clone(), meta],
    )
    .unwrap();
    assert_eq!(buf.width(), 4);
    assert_eq!(buf.height(), 2);
    assert_eq!(buf.pixels(), 8);
    assert_eq!(buf.bands(), 2);
    assert!(buf.is_contiguous_chw());
    assert_eq!(
        buf.band_f32_slice(0),
        Some(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0][..])
    );
    assert_eq!(
        buf.band_to_f32(1),
        Some(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
    );
    assert_eq!(buf.band_f32_slice(2), None);
}

#[test]
fn chw_shape_and_raw_chw_validate_and_widen() {
    let shape = ChwShape::new(2, 2, 3);
    assert_eq!(shape.pixels(), Some(6));
    assert_eq!(shape.samples(), Some(12));
    assert_eq!(shape.byte_len(4), Some(48));
    assert_eq!(shape.byte_len(8), Some(96));
    assert_eq!(shape.validate_byte_len(8, 96).unwrap(), 96);
    assert!(shape.validate_byte_len(8, 48).is_err());

    // Overflow must return None / Err rather than wrapping.
    let huge = ChwShape::new(usize::MAX, 2, 2);
    assert_eq!(huge.byte_len(8), None);
    assert!(huge.validate_byte_len(8, 0).is_err());

    let f32_vals: Vec<f32> = (1..=12).map(|v| v as f32 + 0.25).collect();
    let raw_f32 = Bytes::from_iter(f32_vals.iter().flat_map(|v| v.to_le_bytes()));
    let chw = RawChw::from_f32_bytes(shape, raw_f32).unwrap();
    let widened = chw.widen_f32_to_f64().unwrap();
    assert_eq!(widened.scalar_bytes, 8);
    assert_eq!(widened.bytes.len(), 96);
    let decoded: Vec<f64> = widened
        .bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect();
    let expected: Vec<f64> = f32_vals.iter().map(|&v| f64::from(v)).collect();
    assert_eq!(decoded, expected);

    // Continuous alpha mask preserved in widened <f8 NPY
    let alpha = [255.0f32, 128.0, 64.0, 0.0, 200.0, 10.0];
    let npy = chw
        .encode_npy_f64_with_alpha_mask(Some(&alpha), true)
        .unwrap();
    assert!(npy.starts_with(b"\x93NUMPY"));
    let hdr_len = u16::from_le_bytes([npy[8], npy[9]]) as usize;
    let hdr = std::str::from_utf8(&npy[10..10 + hdr_len]).unwrap();
    assert!(hdr.contains("<f8"), "expected <f8 header, got: {hdr}");
    assert!(hdr.contains("(3, 2, 3)"), "expected (3, 2, 3), got: {hdr}");
    let body = &npy[10 + hdr_len..];
    assert_eq!(body.len(), 3 * 6 * 8);
    let mask_vals: Vec<f64> = body[12 * 8..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect();
    assert_eq!(mask_vals, vec![255.0, 128.0, 64.0, 0.0, 200.0, 10.0]);
}

#[test]
fn band_to_f64_preserves_f64_precision_bit_exact() {
    let precise = 1.0_f64 + 2.0_f64.powi(-40);
    let planes = RasterPlanes::F64(vec![precise, -precise]);
    let got = planes.band_to_f64(0, 2).unwrap();
    assert_eq!(got[0].to_bits(), precise.to_bits());
    assert_eq!(got[1].to_bits(), (-precise).to_bits());
}

#[test]
fn band_as_f32_and_band_as_f64_zero_copy_borrowed_pointer_identity_and_owned_conversion() {
    use std::borrow::Cow;

    // Contiguous F32 -> band_as_f32 is Cow::Borrowed pointing directly into the slab;
    // band_as_f64 is Cow::Owned matching band_to_f64.
    let f32_buf = RasterBuffer::try_new(
        sample_geobox(2, 2),
        RasterStorage::ContiguousChw {
            bands: 2,
            data: RasterPlanes::F32(slab(&[1.0, 2.0, 3.0, 4.0, 5.5, 6.5, 7.5, 8.5])),
        },
        RasterMask::AllValid,
        vec![],
    )
    .unwrap();
    let b0_raw = f32_buf.band_f32_slice(0).unwrap();
    let b1_raw = f32_buf.band_f32_slice(1).unwrap();
    let c0 = f32_buf.band_as_f32(0).unwrap();
    let c1 = f32_buf.band_as_f32(1).unwrap();
    assert!(matches!(c0, Cow::Borrowed(_)));
    assert!(matches!(c1, Cow::Borrowed(_)));
    assert!(std::ptr::eq(c0.as_ptr(), b0_raw.as_ptr()));
    assert!(std::ptr::eq(c1.as_ptr(), b1_raw.as_ptr()));
    assert!(std::ptr::eq(
        f32_buf.contiguous_f32().unwrap().as_ptr(),
        b0_raw.as_ptr()
    ));
    assert!(f32_buf.contiguous_f64().is_none());
    let f64_conv = f32_buf.band_as_f64(1).unwrap();
    assert!(matches!(f64_conv, Cow::Owned(_)));
    assert_eq!(&*f64_conv, &[5.5_f64, 6.5, 7.5, 8.5]);
    assert!(f32_buf.band_as_f32(2).is_none());

    // Contiguous F64 -> band_as_f64 is Cow::Borrowed with bit-exact pointer identity;
    // band_as_f32 is Cow::Owned.
    let precise = 1.0_f64 + 2.0_f64.powi(-40);
    let f64_buf = RasterBuffer::try_new(
        sample_geobox(2, 1),
        RasterStorage::ContiguousChw {
            bands: 2,
            data: RasterPlanes::F64(vec![precise, -precise, 10.25, 20.5]),
        },
        RasterMask::AllValid,
        vec![],
    )
    .unwrap();
    let f64_raw = f64_buf.band_f64_slice(0).unwrap();
    let f64_cow = f64_buf.band_as_f64(0).unwrap();
    assert!(matches!(f64_cow, Cow::Borrowed(_)));
    assert!(std::ptr::eq(f64_cow.as_ptr(), f64_raw.as_ptr()));
    assert!(std::ptr::eq(
        f64_buf.contiguous_f64().unwrap().as_ptr(),
        f64_raw.as_ptr()
    ));
    let f32_conv = f64_buf.band_as_f32(1).unwrap();
    assert!(matches!(f32_conv, Cow::Owned(_)));
    assert_eq!(&*f32_conv, &[10.25_f32, 20.5]);

    // Heterogeneous storage: F32 band borrows, F64 band borrows for f64, U8/Complex own.
    let hetero = RasterBuffer::try_new(
        sample_geobox(2, 1),
        RasterStorage::Heterogeneous(vec![
            BandBuffer::Scalar(RasterPlanes::F32(slab(&[10.0, 20.0]))),
            BandBuffer::Scalar(RasterPlanes::F64(vec![precise, 42.0])),
            BandBuffer::Scalar(RasterPlanes::U8(vec![3, 4])),
            BandBuffer::ComplexF32 {
                re: slab(&[3.0, 0.0]),
                im: slab(&[4.0, 5.0]),
            },
        ]),
        RasterMask::AllValid,
        vec![],
    )
    .unwrap();
    let h0 = hetero.band_as_f32(0).unwrap();
    assert!(matches!(h0, Cow::Borrowed(_)));
    assert!(std::ptr::eq(
        h0.as_ptr(),
        hetero.band_f32_slice(0).unwrap().as_ptr()
    ));
    let h1 = hetero.band_as_f64(1).unwrap();
    assert!(matches!(h1, Cow::Borrowed(_)));
    assert!(std::ptr::eq(
        h1.as_ptr(),
        hetero.band_f64_slice(1).unwrap().as_ptr()
    ));
    assert!(matches!(hetero.band_as_f32(2).unwrap(), Cow::Owned(_)));
    assert_eq!(&*hetero.band_as_f32(2).unwrap(), &[3.0, 4.0]);
    assert!(matches!(hetero.band_as_f32(3).unwrap(), Cow::Owned(_)));
    assert_eq!(&*hetero.band_as_f32(3).unwrap(), &[5.0, 5.0]);
    assert!(hetero.band_as_f32(4).is_none());
}

#[test]
fn band_slice_and_typed_slice_views_cover_all_dtypes_and_bounds() {
    let cases: Vec<(RasterPlanes, SampleType)> = vec![
        (RasterPlanes::Bool(vec![0, 1]), SampleType::Bool),
        (RasterPlanes::U8(vec![7, 8]), SampleType::Uint8),
        (RasterPlanes::I8(vec![-1, 2]), SampleType::Int8),
        (RasterPlanes::U16(vec![300, 400]), SampleType::Uint16),
        (RasterPlanes::I16(vec![-300, 400]), SampleType::Int16),
        (RasterPlanes::U32(vec![10, 20]), SampleType::Uint32),
        (RasterPlanes::I32(vec![-10, 20]), SampleType::Int32),
        (RasterPlanes::U64(vec![100, 200]), SampleType::Uint64),
        (RasterPlanes::I64(vec![-100, 200]), SampleType::Int64),
        (
            RasterPlanes::F16(vec![half::f16::from_f32(1.0), half::f16::from_f32(2.0)]),
            SampleType::Float16,
        ),
        (RasterPlanes::F32(slab(&[1.5, 2.5])), SampleType::Float32),
        (RasterPlanes::F64(vec![1.25, 2.75]), SampleType::Float64),
        (
            RasterPlanes::ComplexF32(vec![[3.0, 4.0], [5.0, 12.0]]),
            SampleType::CFloat32,
        ),
        (
            RasterPlanes::ComplexF64(vec![[6.0, 8.0], [8.0, 15.0]]),
            SampleType::CFloat64,
        ),
    ];
    for (planes, expected_st) in cases {
        let slice = planes.band_slice(0, 2).unwrap();
        assert_eq!(slice.sample_type(), expected_st);
        assert_eq!(slice.len(), 2);
        assert!(!slice.is_empty());
        assert!(planes.band_slice(1, 2).is_none());
        assert!(planes.band_slice(usize::MAX, 2).is_none());
    }

    // Typed slice convenience methods on RasterBuffer.
    let u8_buf = RasterBuffer::try_new(
        sample_geobox(2, 1),
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::U8(vec![11, 22]),
        },
        RasterMask::AllValid,
        vec![],
    )
    .unwrap();
    assert_eq!(u8_buf.band_u8_slice(0), Some(&[11u8, 22][..]));
    assert!(u8_buf.band_u16_slice(0).is_none());

    let u16_buf = RasterBuffer::try_new(
        sample_geobox(2, 1),
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::U16(vec![1000, 2000]),
        },
        RasterMask::AllValid,
        vec![],
    )
    .unwrap();
    assert_eq!(u16_buf.band_u16_slice(0), Some(&[1000u16, 2000][..]));
    assert!(u16_buf.band_u8_slice(0).is_none());

    // Planar Complex SAR variants in Heterogeneous storage.
    let sar = RasterBuffer::try_new(
        sample_geobox(2, 1),
        RasterStorage::Heterogeneous(vec![
            BandBuffer::ComplexF32 {
                re: slab(&[1.0, 2.0]),
                im: slab(&[3.0, 4.0]),
            },
            BandBuffer::ComplexF64 {
                re: vec![5.0, 6.0],
                im: vec![7.0, 8.0],
            },
        ]),
        RasterMask::AllValid,
        vec![],
    )
    .unwrap();
    assert!(matches!(
        sar.band_slice(0),
        Some(BandSlice::ComplexF32Planar {
            re: &[1.0, 2.0],
            im: &[3.0, 4.0]
        })
    ));
    assert!(matches!(
        sar.band_slice(1),
        Some(BandSlice::ComplexF64Planar {
            re: &[5.0, 6.0],
            im: &[7.0, 8.0]
        })
    ));
    assert!(sar.band_slice(2).is_none());
}

/// GDAL masks `Float64` samples that are within `Float32` tolerance of the nodata tag, so such
/// valid samples need a dataset mask (#3088).
#[test]
fn f64_samples_near_nodata_need_a_dataset_mask_3088() {
    let grid = GeoBox::from_bbox([0., 0., 1., 1.], CrsModel::WGS84, 1, 1).unwrap();
    for (value, nodata, expected) in [
        (16_777_216.0, 16_777_217.0, true),
        (16_777_224.0, 16_777_217.0, true),
        (16_777_000.0, 16_777_217.0, false),
        (1e-8, 0.0, false),
        (0.0, 0.0, true),
    ] {
        let buf = RasterBuffer::try_new(
            grid.clone(),
            RasterStorage::ContiguousChw {
                bands: 1,
                data: RasterPlanes::F64(vec![value]),
            },
            RasterMask::AllValid,
            vec![BandMeta {
                nodata: Some(nodata),
                ..BandMeta::default()
            }],
        )
        .unwrap();
        assert_eq!(buf.needs_internal_geotiff_mask(), expected, "{value}");
    }
}
