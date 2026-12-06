use super::*;
use cogzilla_proj::CrsModel;

fn slab(vals: &[f32]) -> AlignedF32Slab {
    let mut s = AlignedF32Slab::new_uninit(vals.len());
    s.as_mut_slice().copy_from_slice(vals);
    s
}

#[test]
fn raster_planes_sample_type_len_empty_and_slice_views() {
    let cases: Vec<(RasterPlanes, SampleType, usize, bool, bool)> = vec![
        (RasterPlanes::Bool(vec![0, 1, 2]), SampleType::Bool, 3, false, true),
        (RasterPlanes::U8(vec![10, 20]), SampleType::Uint8, 2, false, true),
        (RasterPlanes::I8(vec![-5, 5]), SampleType::Int8, 2, false, false),
        (RasterPlanes::U16(vec![100]), SampleType::Uint16, 1, false, false),
        (RasterPlanes::I16(vec![-100]), SampleType::Int16, 1, false, false),
        (RasterPlanes::U32(vec![1000]), SampleType::Uint32, 1, false, false),
        (RasterPlanes::I32(vec![-1000]), SampleType::Int32, 1, false, false),
        (RasterPlanes::U64(vec![10_000]), SampleType::Uint64, 1, false, false),
        (RasterPlanes::I64(vec![-10_000]), SampleType::Int64, 1, false, false),
        (
            RasterPlanes::F16(vec![half::f16::from_f32(1.5)]),
            SampleType::Float16,
            1,
            false,
            false,
        ),
        (RasterPlanes::F32(slab(&[1.0, 2.0])), SampleType::Float32, 2, true, false),
        (RasterPlanes::F64(vec![3.5]), SampleType::Float64, 1, false, false),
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
    assert_eq!(packed.as_f32_slice(), Some(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..]));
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

    let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 2.0], CrsModel::Geographic, 4, 2).unwrap();
    let buf = RasterBuffer {
        geobox,
        storage: RasterStorage::ContiguousChw {
            bands: 2,
            data: RasterPlanes::from_f32_planes(&[
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            ]),
        },
        mask: RasterMask::AllValid,
        band_meta: vec![meta.clone(), meta],
    };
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
