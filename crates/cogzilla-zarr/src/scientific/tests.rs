use serde_json::json;

use super::*;

#[test]
fn bitround_config_validates_dtype_and_keepbits_bounds() {
    assert!(bitround_wire_dtype(&json!({"keepbits": 0}), SampleType::Float16, true, "c").is_ok());
    assert!(bitround_wire_dtype(&json!({"keepbits": 10}), SampleType::Float16, true, "c").is_ok());
    assert!(bitround_wire_dtype(&json!({"keepbits": 23}), SampleType::Float32, true, "c").is_ok());
    assert!(bitround_wire_dtype(&json!({"keepbits": 52}), SampleType::Float64, true, "c").is_ok());

    // Exceeding mantissa bits is rejected
    assert!(bitround_wire_dtype(&json!({"keepbits": 11}), SampleType::Float16, true, "c").is_err());
    assert!(bitround_wire_dtype(&json!({"keepbits": 24}), SampleType::Float32, true, "c").is_err());
    assert!(bitround_wire_dtype(&json!({"keepbits": 53}), SampleType::Float64, true, "c").is_err());

    // Missing / invalid keepbits or non-float dtype
    assert!(bitround_wire_dtype(&json!({}), SampleType::Float32, true, "c").is_err());
    assert!(bitround_wire_dtype(&json!({"keepbits": -1}), SampleType::Float32, true, "c").is_err());
    assert!(
        bitround_wire_dtype(&json!({"keepbits": "4"}), SampleType::Float32, true, "c").is_err()
    );
    assert!(bitround_wire_dtype(&json!({"keepbits": 4}), SampleType::Int32, true, "c").is_err());
    assert!(bitround_wire_dtype(&json!({"keepbits": 4}), SampleType::Bool, true, "c").is_err());
}

#[test]
fn quantize_config_parses_dtype_and_astype_and_rejects_invalid() {
    assert_eq!(
        parse_quantize_config(
            &json!({"digits": 3}),
            SampleType::Float64,
            Endianness::Little,
            "c"
        )
        .unwrap()
        .wire,
        (SampleType::Float64, Endianness::Little)
    );
    assert_eq!(
        parse_quantize_config(
            &json!({"digits": -2, "dtype": "<f8", "astype": ">f4"}),
            SampleType::Float64,
            Endianness::Little,
            "c",
        )
        .unwrap()
        .wire,
        (SampleType::Float32, Endianness::Big)
    );

    // Non-float logical, missing/non-int digits, mismatched dtype, non-float astype
    assert!(
        parse_quantize_config(
            &json!({"digits": 2}),
            SampleType::Int16,
            Endianness::Little,
            "c"
        )
        .is_err()
    );
    assert!(
        parse_quantize_config(&json!({}), SampleType::Float32, Endianness::Little, "c").is_err()
    );
    assert!(
        parse_quantize_config(
            &json!({"digits": 1.5}),
            SampleType::Float32,
            Endianness::Little,
            "c"
        )
        .is_err()
    );
    assert!(
        parse_quantize_config(
            &json!({"digits": 2, "dtype": "<f8"}),
            SampleType::Float32,
            Endianness::Little,
            "c",
        )
        .is_err()
    );
    assert!(
        parse_quantize_config(
            &json!({"digits": 2, "dtype": "<i4"}),
            SampleType::Float32,
            Endianness::Little,
            "c",
        )
        .is_err()
    );
    assert!(
        parse_quantize_config(
            &json!({"digits": 2, "astype": "<i2"}),
            SampleType::Float32,
            Endianness::Little,
            "c",
        )
        .is_err()
    );
}

#[test]
fn fixedscaleoffset_config_validates_scale_offset_and_dtypes() {
    let cfg = parse_fixedscaleoffset_config(
        &json!({"scale": 100.0, "offset": 273.15, "dtype": "<f8", "astype": ">i2"}),
        SampleType::Float64,
        Endianness::Little,
        "c",
    )
    .unwrap();
    assert_eq!(cfg.scale, 100.0);
    assert_eq!(cfg.offset, 273.15);
    assert_eq!(cfg.wire_dtype, SampleType::Int16);
    assert_eq!(cfg.wire_endian, Endianness::Big);

    // Without astype, inherits logical dtype/endian
    let cfg2 = parse_fixedscaleoffset_config(
        &json!({"scale": 10.0, "offset": 0.0}),
        SampleType::Float32,
        Endianness::Big,
        "c",
    )
    .unwrap();
    assert_eq!(
        (cfg2.wire_dtype, cfg2.wire_endian),
        (SampleType::Float32, Endianness::Big)
    );

    // Zero scale, missing offset, mismatched dtype, unsupported complex dtype
    assert!(
        parse_fixedscaleoffset_config(
            &json!({"scale": 0.0, "offset": 0.0}),
            SampleType::Float32,
            Endianness::Little,
            "c",
        )
        .is_err()
    );
    assert!(
        parse_fixedscaleoffset_config(
            &json!({"scale": 10.0}),
            SampleType::Float32,
            Endianness::Little,
            "c",
        )
        .is_err()
    );
    assert!(
        parse_fixedscaleoffset_config(
            &json!({"scale": 10.0, "offset": 0.0, "dtype": "<f4"}),
            SampleType::Float64,
            Endianness::Little,
            "c",
        )
        .is_err()
    );
    assert!(
        parse_fixedscaleoffset_config(
            &json!({"scale": 10.0, "offset": 0.0}),
            SampleType::CFloat32,
            Endianness::Little,
            "c",
        )
        .is_err()
    );
}

#[test]
fn delta_and_astype_configs_validate_dtypes_and_required_fields() {
    assert_eq!(
        parse_delta_config(
            &json!({"dtype": "<i4", "astype": ">i2"}),
            SampleType::Int32,
            Endianness::Little,
            "c"
        )
        .unwrap()
        .wire,
        (SampleType::Int16, Endianness::Big)
    );
    assert_eq!(
        parse_delta_config(&json!({}), SampleType::Uint8, Endianness::Little, "c")
            .unwrap()
            .wire,
        (SampleType::Uint8, Endianness::Little)
    );
    assert!(parse_delta_config(&json!({}), SampleType::Bool, Endianness::Little, "c").is_err());
    assert!(
        parse_delta_config(
            &json!({"dtype": "<i2"}),
            SampleType::Int32,
            Endianness::Little,
            "c"
        )
        .is_err()
    );

    assert_eq!(
        parse_astype_config(
            &json!({"encode_dtype": ">i2", "decode_dtype": "<f4"}),
            SampleType::Float32,
            "c"
        )
        .unwrap()
        .wire,
        (SampleType::Int16, Endianness::Big)
    );
    assert!(parse_astype_config(&json!({}), SampleType::Float32, "c").is_err());
    assert!(parse_astype_config(&json!({"encode_dtype": 123}), SampleType::Float32, "c").is_err());
    assert!(
        parse_astype_config(
            &json!({"encode_dtype": "<i2", "decode_dtype": "<f8"}),
            SampleType::Float32,
            "c",
        )
        .is_err()
    );
}

#[test]
fn fixedscaleoffset_casts_at_each_integer_width() {
    use SampleType::*;
    let cast = |dtype, value: f64| {
        decode_fixedscaleoffset(
            &value.to_le_bytes(),
            Float64,
            Endianness::Little,
            dtype,
            1.0,
            0.0,
            "c",
        )
        .unwrap()
    };
    assert_eq!(cast(Uint8, -1.125), [255]);
    assert_eq!(cast(Int8, 128.75), i8::MIN.to_ne_bytes());
    assert_eq!(cast(Uint16, -1.125), u16::MAX.to_ne_bytes());
    assert_eq!(cast(Int16, 32768.75), i16::MIN.to_ne_bytes());
    assert_eq!(
        cast(Uint32, 4_000_000_000.75),
        4_000_000_000u32.to_ne_bytes()
    );
    assert_eq!(
        cast(Int32, -2_000_000_000.75),
        (-2_000_000_000i32).to_ne_bytes()
    );
    assert_eq!(cast(Uint64, 2f64.powi(63)), (1u64 << 63).to_ne_bytes());
    assert_eq!(cast(Int64, -2f64.powi(55)), (-(1i64 << 55)).to_ne_bytes());
}

#[test]
fn decode_fixedscaleoffset_covers_int_f32_f16_endianness_and_errors() {
    // Big-endian i16 -> f64: (x / 10.0) + 100.0
    let raw_be: Vec<u8> = [0_i16, 25_i16, -50_i16]
        .into_iter()
        .flat_map(i16::to_be_bytes)
        .collect();
    let out = decode_fixedscaleoffset(
        &raw_be,
        SampleType::Int16,
        Endianness::Big,
        SampleType::Float64,
        10.0,
        100.0,
        "0.0",
    )
    .unwrap();
    let vals: Vec<f64> = out
        .chunks_exact(8)
        .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(vals, vec![100.0, 102.5, 95.0]);

    // Float32 wire promotion path
    let raw_f32: Vec<u8> = [2.0_f32, 6.0_f32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let out32 = decode_fixedscaleoffset(
        &raw_f32,
        SampleType::Float32,
        Endianness::Little,
        SampleType::Float32,
        2.0,
        10.0,
        "0.0",
    )
    .unwrap();
    let vals32: Vec<f32> = out32
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(vals32, vec![11.0, 13.0]);

    // Float16 wire promotion path
    let raw_f16: Vec<u8> = [f16::from_f32(4.0), f16::from_f32(-2.0)]
        .into_iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    let out16 = decode_fixedscaleoffset(
        &raw_f16,
        SampleType::Float16,
        Endianness::Little,
        SampleType::Float32,
        2.0,
        1.0,
        "0.0",
    )
    .unwrap();
    let vals16: Vec<f32> = out16
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(vals16, vec![3.0, 0.0]);

    // Empty input and error cases
    assert!(
        decode_fixedscaleoffset(
            &[],
            SampleType::Int16,
            Endianness::Little,
            SampleType::Float64,
            1.0,
            0.0,
            "0.0",
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        decode_fixedscaleoffset(
            &[0, 1, 2],
            SampleType::Int16,
            Endianness::Little,
            SampleType::Float64,
            1.0,
            0.0,
            "0.0",
        )
        .is_err()
    );
    assert!(
        decode_fixedscaleoffset(
            &[0, 0],
            SampleType::Int16,
            Endianness::Little,
            SampleType::Float64,
            0.0,
            0.0,
            "0.0",
        )
        .is_err()
    );
    assert!(
        decode_fixedscaleoffset(
            &[0, 0],
            SampleType::Int16,
            Endianness::Little,
            SampleType::Float64,
            1.0,
            f64::NAN,
            "0.0",
        )
        .is_err()
    );
}

#[test]
fn decode_delta_covers_wrapping_ints_floats_and_errors() {
    // Signed i8 wrapping cumsum: 100, +50 -> -106, -50 -> 100
    let out_i8 = decode_delta(
        &[100_i8 as u8, 50_i8 as u8, (-50_i8) as u8],
        SampleType::Int8,
        Endianness::Little,
        SampleType::Int8,
        "c",
    )
    .unwrap();
    let vals_i8: Vec<i8> = out_i8.into_iter().map(|b| b as i8).collect();
    assert_eq!(vals_i8, vec![100, -106, 100]);

    // Unsigned u8 wrapping cumsum: 250, +10 -> 4, +2 -> 6
    let out_u8 = decode_delta(
        &[250, 10, 2],
        SampleType::Uint8,
        Endianness::Little,
        SampleType::Uint8,
        "c",
    )
    .unwrap();
    assert_eq!(out_u8, vec![250, 4, 6]);

    // Cross-dtype BE i16 -> i32
    let raw_be: Vec<u8> = [10_i16, -3_i16, 5_i16]
        .into_iter()
        .flat_map(i16::to_be_bytes)
        .collect();
    let out_i32 = decode_delta(
        &raw_be,
        SampleType::Int16,
        Endianness::Big,
        SampleType::Int32,
        "c",
    )
    .unwrap();
    let vals_i32: Vec<i32> = out_i32
        .chunks_exact(4)
        .map(|c| i32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(vals_i32, vec![10, 7, 12]);

    // Float16, Float32, Float64 cumsum
    let raw_f32: Vec<u8> = [1.5_f32, 2.5_f32, -1.0_f32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let out_f32 = decode_delta(
        &raw_f32,
        SampleType::Float32,
        Endianness::Little,
        SampleType::Float32,
        "c",
    )
    .unwrap();
    let vals_f32: Vec<f32> = out_f32
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(vals_f32, vec![1.5, 4.0, 3.0]);

    let raw_f64: Vec<u8> = [0.25_f64, 0.75_f64]
        .into_iter()
        .flat_map(f64::to_be_bytes)
        .collect();
    let out_f64 = decode_delta(
        &raw_f64,
        SampleType::Float64,
        Endianness::Big,
        SampleType::Float64,
        "c",
    )
    .unwrap();
    let vals_f64: Vec<f64> = out_f64
        .chunks_exact(8)
        .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(vals_f64, vec![0.25, 1.0]);

    let raw_f16: Vec<u8> = [f16::from_f32(1.0), f16::from_f32(0.5)]
        .into_iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    let out_f16 = decode_delta(
        &raw_f16,
        SampleType::Float16,
        Endianness::Little,
        SampleType::Float16,
        "c",
    )
    .unwrap();
    let vals_f16: Vec<f32> = out_f16
        .chunks_exact(2)
        .map(|c| f16::from_bits(u16::from_ne_bytes(c.try_into().unwrap())).to_f32())
        .collect();
    assert_eq!(vals_f16, vec![1.0, 1.5]);

    // Empty and error cases
    assert!(
        decode_delta(
            &[],
            SampleType::Int32,
            Endianness::Little,
            SampleType::Int32,
            "c"
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        decode_delta(
            &[1],
            SampleType::Bool,
            Endianness::Little,
            SampleType::Bool,
            "c"
        )
        .is_err()
    );
    assert!(
        decode_delta(
            &[1, 2, 3],
            SampleType::Int32,
            Endianness::Little,
            SampleType::Int32,
            "c"
        )
        .is_err()
    );
}

#[test]
fn decode_delta_mixed_u64_and_signed_promotes_to_float64() {
    // NumPy promotes mixed Uint64 + signed integer pairs (e.g. i8/u8, u8/i8) to float64.
    // At 2^53, adding 1 in f64 rounds back to 2^53 (ties-to-even), matching numcodecs 0.17.1.
    let base_u64 = 1_u64 << 53;
    let raw_u64: Vec<u8> = [base_u64, 1_u64, 1_u64]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect();
    let out_i64 = decode_delta(
        &raw_u64,
        SampleType::Uint64,
        Endianness::Little,
        SampleType::Int64,
        "c",
    )
    .unwrap();
    let vals_i64: Vec<i64> = out_i64
        .chunks_exact(8)
        .map(|c| i64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(vals_i64, vec![1_i64 << 53, 1_i64 << 53, 1_i64 << 53]);

    // Reverse signedness pair: dtype=u8 (Uint64), astype=i8 (Int64).
    let base_i64 = 1_i64 << 53;
    let raw_i64: Vec<u8> = [base_i64, 1_i64, 1_i64]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let out_u64 = decode_delta(
        &raw_i64,
        SampleType::Int64,
        Endianness::Little,
        SampleType::Uint64,
        "c",
    )
    .unwrap();
    let vals_u64: Vec<u64> = out_u64
        .chunks_exact(8)
        .map(|c| u64::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(vals_u64, vec![base_u64, base_u64, base_u64]);
}

#[test]
fn decode_astype_casts_across_numeric_and_bool_types() {
    // BE u16 -> f32
    let raw_u16: Vec<u8> = [0_u16, 42_u16, 1000_u16]
        .into_iter()
        .flat_map(u16::to_be_bytes)
        .collect();
    let out_f32 = decode_astype(
        &raw_u16,
        SampleType::Uint16,
        Endianness::Big,
        SampleType::Float32,
        "c",
    )
    .unwrap();
    let vals: Vec<f32> = out_f32
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(vals, vec![0.0, 42.0, 1000.0]);

    // f16 (+0.0, -0.0, 1.5) -> Bool
    let raw_f16: Vec<u8> = [
        f16::from_f32(0.0).to_bits(),
        f16::from_f32(-0.0).to_bits(),
        f16::from_f32(1.5).to_bits(),
    ]
    .into_iter()
    .flat_map(u16::to_le_bytes)
    .collect();
    let out_bool = decode_astype(
        &raw_f16,
        SampleType::Float16,
        Endianness::Little,
        SampleType::Bool,
        "c",
    )
    .unwrap();
    assert_eq!(out_bool, vec![0, 0, 1]);

    // Empty & misaligned
    assert!(
        decode_astype(
            &[],
            SampleType::Uint8,
            Endianness::Little,
            SampleType::Float64,
            "c"
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        decode_astype(
            &[1, 2, 3],
            SampleType::Float32,
            Endianness::Little,
            SampleType::Float64,
            "c"
        )
        .is_err()
    );
}

#[cfg(feature = "pcodec")]
#[test]
fn pcodec_validates_dtypes_and_roundtrips_or_rejects_mismatches() {
    for ok in [
        SampleType::Uint16,
        SampleType::Uint32,
        SampleType::Uint64,
        SampleType::Int16,
        SampleType::Int32,
        SampleType::Int64,
        SampleType::Float16,
        SampleType::Float32,
        SampleType::Float64,
    ] {
        assert!(
            validate_pcodec_dtype(ok, "c").is_ok(),
            "expected {ok:?} valid"
        );
    }
    for bad in [
        SampleType::Uint8,
        SampleType::Int8,
        SampleType::Bool,
        SampleType::CFloat32,
    ] {
        assert!(
            validate_pcodec_dtype(bad, "c").is_err(),
            "expected {bad:?} invalid"
        );
    }

    // Round-trip f32
    let src_f32 = vec![1.25_f32, -3.5, 0.0, 42.75];
    let compressed = pco::standalone::simple_compress(&src_f32, &pco::ChunkConfig::default())
        .expect("pco compress f32");
    let decoded = decode_pcodec(&compressed, SampleType::Float32, src_f32.len(), "0.0").unwrap();
    let got_f32: Vec<f32> = decoded
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got_f32, src_f32);

    // Wrong expected_elems (too small and too large)
    assert!(decode_pcodec(&compressed, SampleType::Float32, 2, "0.0").is_err());
    assert!(decode_pcodec(&compressed, SampleType::Float32, 8, "0.0").is_err());

    // Mismatched dtype (f32 payload decoded as i32)
    assert!(decode_pcodec(&compressed, SampleType::Int32, src_f32.len(), "0.0").is_err());

    // Corrupt bytes
    assert!(decode_pcodec(&[0xde, 0xad, 0xbe, 0xef], SampleType::Float32, 4, "0.0").is_err());

    // Round-trip i16
    let src_i16 = vec![-1000_i16, 0, 123, 32767];
    let comp_i16 = pco::standalone::simple_compress(&src_i16, &pco::ChunkConfig::default())
        .expect("pco compress i16");
    let dec_i16 = decode_pcodec(&comp_i16, SampleType::Int16, src_i16.len(), "0.0").unwrap();
    let got_i16: Vec<i16> = dec_i16
        .chunks_exact(2)
        .map(|c| i16::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got_i16, src_i16);
}

#[cfg(not(feature = "pcodec"))]
#[test]
fn pcodec_reports_disabled_when_feature_off() {
    assert!(validate_pcodec_dtype(SampleType::Float32, "c").is_err());
    assert!(decode_pcodec(&[], SampleType::Float32, 0, "c").is_err());
}

#[test]
fn delta_preserves_leading_negative_zero() {
    for (dtype, bytes) in [
        (
            SampleType::Float16,
            [0x8000u16.to_ne_bytes(), 0x3c00u16.to_ne_bytes()].concat(),
        ),
        (
            SampleType::Float32,
            [(-0f32).to_ne_bytes(), 1f32.to_ne_bytes()].concat(),
        ),
        (
            SampleType::Float64,
            [(-0f64).to_ne_bytes(), 1f64.to_ne_bytes()].concat(),
        ),
    ] {
        assert_eq!(
            decode_delta(&bytes, dtype, native_endian(), dtype, "0").unwrap(),
            bytes
        );
    }
}
