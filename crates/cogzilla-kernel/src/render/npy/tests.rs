use super::*;

fn npy_body(bytes: &[u8]) -> &[u8] {
    assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
    let hdr_len = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    &bytes[10 + hdr_len..]
}

#[test]
fn float_dtypes_write_nan_for_absent_pixels_in_npy() {
    // Float16: absent pixel -> canonical binary16 quiet NaN (0x7E00); finite 1.0 -> 0x3C00.
    let f16_npy = encode_npy_typed_f64(&[1.0, f64::NAN], 1, 1, 2, SampleType::Float16, None, false);
    let body = npy_body(&f16_npy);
    assert_eq!(body.len(), 4);
    assert_eq!(u16::from_le_bytes([body[0], body[1]]), 0x3C00);
    let nan_bits = u16::from_le_bytes([body[2], body[3]]);
    assert_eq!(
        nan_bits & 0x7C00,
        0x7C00,
        "Float16 absent pixel must have NaN exponent"
    );
    assert_ne!(
        nan_bits & 0x03FF,
        0,
        "Float16 absent pixel must have non-zero mantissa (NaN, not Inf)"
    );

    // Float32: absent pixel -> NaN.
    let f32_npy = encode_npy_typed_f64(&[1.0, f64::NAN], 1, 1, 2, SampleType::Float32, None, false);
    let body = npy_body(&f32_npy);
    assert_eq!(f32::from_le_bytes(body[0..4].try_into().unwrap()), 1.0);
    assert!(f32::from_le_bytes(body[4..8].try_into().unwrap()).is_nan());

    // Float64: absent pixel -> NaN.
    let f64_npy = encode_npy_typed_f64(&[1.0, f64::NAN], 1, 1, 2, SampleType::Float64, None, false);
    let body = npy_body(&f64_npy);
    assert_eq!(f64::from_le_bytes(body[0..8].try_into().unwrap()), 1.0);
    assert!(f64::from_le_bytes(body[8..16].try_into().unwrap()).is_nan());

    // Integer/Bool dtypes: absent pixel -> 0.
    let u8_npy = encode_npy_typed_f64(&[7.0, f64::NAN], 1, 1, 2, SampleType::Uint8, None, false);
    assert_eq!(npy_body(&u8_npy), &[7u8, 0u8]);
    let bool_npy = encode_npy_typed_f64(&[1.0, f64::NAN], 1, 1, 2, SampleType::Bool, None, false);
    assert_eq!(npy_body(&bool_npy), &[1u8, 0u8]);
}

#[test]
fn retype_f32_npy_replaces_nan_with_zero_on_valid_masked_pixels() {
    // 2-band, 1x2 CHW float32 array + mask plane:
    // pixel 0: band0=NaN (nodata), band1=100.0 (valid) -> mask=255.0 (valid)
    // pixel 1: band0=NaN, band1=NaN -> mask=0.0 (masked)
    let raw_vals: [f32; 4] = [f32::NAN, f32::NAN, 100.0, f32::NAN];
    let mut raw_bytes = Vec::with_capacity(16);
    for v in raw_vals {
        raw_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let wrapped = wrap_raw_f32_as_npy_with_mask(Bytes::from(raw_bytes), 2, 1, 2, true);
    let retyped =
        retype_f32_npy_with(&wrapped, SampleType::Float32, true, None, |v| v).expect("retype f32");
    let body = npy_body(&retyped);
    let out: Vec<f32> = body
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // Band 0: pixel 0 (valid!) must be 0.0 (not NaN); pixel 1 (masked) stays NaN.
    assert_eq!(out[0], 0.0);
    assert!(out[1].is_nan());
    // Band 1: pixel 0 = 100.0, pixel 1 = NaN.
    assert_eq!(out[2], 100.0);
    assert!(out[3].is_nan());
    // Mask plane: pixel 0 = f32::MAX, pixel 1 = f32::MIN.
    assert_eq!(out[4], f32::MAX);
    assert_eq!(out[5], f32::MIN);
}

#[test]
fn continuous_alpha_mask_is_preserved_in_f32_and_retyped_u8_npy() {
    // 1-band, 1x4 CHW float32 array with continuous alpha [0, 64, 128, 255].
    let raw_vals: [f32; 4] = [f32::NAN, 10.0, 20.0, 30.0];
    let mut raw_bytes = Vec::with_capacity(16);
    for v in raw_vals {
        raw_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let alpha = [0.0f32, 64.0, 128.0, 255.0];
    let wrapped =
        wrap_raw_f32_as_npy_with_alpha_mask(Bytes::from(raw_bytes), 1, 1, 4, Some(&alpha), true);
    let f32_body = npy_body(&wrapped);
    let f32_out: Vec<f32> = f32_body
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(&f32_out[4..8], &[0.0, 64.0, 128.0, 255.0]);

    let u8_npy =
        retype_f32_npy_with(&wrapped, SampleType::Uint8, true, None, |v| v).expect("retype u8");
    let u8_body = npy_body(&u8_npy);
    assert_eq!(&u8_body[0..4], &[0u8, 10, 20, 30]);
    assert_eq!(&u8_body[4..8], &[0u8, 64, 128, 255]);

    // Verify continuous uint16 alpha round-trips bit-exactly through 0..=255 f32 scaling.
    let sample_u16s: [u16; 6] = [0, 1, 5000, 32768, 65534, 65535];
    let mut raw_u16_bytes = Vec::with_capacity(sample_u16s.len() * 4);
    let mut alpha_u16_f32 = Vec::with_capacity(sample_u16s.len());
    for (i, &a) in sample_u16s.iter().enumerate() {
        let v = if a == 0 {
            f32::NAN
        } else {
            (1000 + i * 500) as f32
        };
        raw_u16_bytes.extend_from_slice(&v.to_le_bytes());
        alpha_u16_f32.push(a as f32 * (255.0 / 65535.0));
    }
    let wrapped16 = wrap_raw_f32_as_npy_with_alpha_mask(
        Bytes::from(raw_u16_bytes),
        1,
        1,
        sample_u16s.len() as u32,
        Some(&alpha_u16_f32),
        true,
    );
    let u16_npy =
        retype_f32_npy_with(&wrapped16, SampleType::Uint16, true, None, |v| v).expect("retype u16");
    let u16_body = npy_body(&u16_npy);
    let u16_vals: Vec<u16> = u16_body
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(&u16_vals[..6], &[0, 1500, 2000, 2500, 3000, 3500]);
    assert_eq!(&u16_vals[6..], &sample_u16s);
}

#[test]
fn retype_f32_npy_preserves_file_nodata_sentinel_on_partially_valid_pixels() {
    // 3-band, 1x2 CHW float32:
    // pixel 0: b1=NaN, b2=NaN, b3=154.2 (partially valid -> mask valid, b1/b2 -> -9999.0)
    // pixel 1: b1=NaN, b2=NaN, b3=NaN   (fully masked -> mask MIN, bands stay NaN)
    let raw_vals: [f32; 6] = [f32::NAN, f32::NAN, f32::NAN, f32::NAN, 154.2, f32::NAN];
    let mut raw_bytes = Vec::with_capacity(24);
    for v in raw_vals {
        raw_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let wrapped = wrap_raw_f32_as_npy_with_mask(Bytes::from(raw_bytes), 3, 1, 2, true);
    let retyped = retype_f32_npy_with(&wrapped, SampleType::Float32, true, Some(-9999.0), |v| v)
        .expect("retype f32 with nodata");
    let body = npy_body(&retyped);
    let out: Vec<f32> = body
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(out[0], -9999.0);
    assert!(out[1].is_nan());
    assert_eq!(out[2], -9999.0);
    assert!(out[3].is_nan());
    assert!((out[4] - 154.2).abs() < 1e-4);
    assert!(out[5].is_nan());
    assert_eq!(out[6], f32::MAX);
    assert_eq!(out[7], f32::MIN);
}

#[test]
fn encode_npy_exact_i64_and_u64_preserve_absent_nodata_sentinel_1740() {
    let sentinel_i64 = (1i64 << 53) + 1;
    let val_i64 = (1i64 << 53) + 7;
    let npy_i = encode_npy_exact_i64(&[Some(val_i64), None], 1, 1, 2, Some(sentinel_i64), false);
    let body_i = npy_body(&npy_i);
    let out_i: Vec<i64> = body_i
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(out_i, vec![val_i64, sentinel_i64]);

    let sentinel_u64 = (1u64 << 53) + 1;
    let val_u64 = (1u64 << 53) + 9;
    let npy_u = encode_npy_exact_u64(&[Some(val_u64), None], 1, 1, 2, Some(sentinel_u64), false);
    let body_u = npy_body(&npy_u);
    let out_u: Vec<u64> = body_u
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(out_u, vec![val_u64, sentinel_u64]);
}

#[test]
fn retype_f32_npy_in_place_avoids_reallocation_and_matches_allocating_path_3352() {
    // 1. Uniquely owned `<f4` NPY with mask (`0.0`/`255.0`), partial NaN, and +inf:
    //    must mutate in place (exact same underlying buffer pointer) and match `retype_f32_npy_with`.
    let raw_vals: [f32; 6] = [f32::NAN, f32::NAN, f32::INFINITY, f32::NAN, 154.2, f32::NAN];
    let mut raw_bytes = Vec::with_capacity(24);
    for v in raw_vals {
        raw_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let wrapped = wrap_raw_f32_as_npy_with_mask(Bytes::from(raw_bytes.clone()), 3, 1, 2, true);
    let expected = retype_f32_npy_with(&wrapped, SampleType::Float32, true, Some(-9999.0), |v| v)
        .expect("allocating retype");
    let unique = wrap_raw_f32_as_npy_with_mask(Bytes::from(raw_bytes), 3, 1, 2, true);
    let orig_ptr = unique.as_ptr();
    let in_place = retype_f32_npy_in_place_with(unique, true, Some(-9999.0), |v| v)
        .expect("unique f32 npy must retype in place");
    assert_eq!(
        in_place.as_ptr(),
        orig_ptr,
        "unique f32 npy must not allocate a second buffer"
    );
    assert_eq!(in_place, expected);

    // 2. Shared (`refcount > 1`) `<f4` NPY that is already normalized (`f32::MIN`/`f32::MAX` mask):
    //    must return zero-copy with exact same pointer.
    let shared_keep = in_place.clone();
    let shared_ptr = in_place.as_ptr();
    let zero_copy = retype_f32_npy_in_place_with(in_place, true, Some(-9999.0), |v| v)
        .expect("already-normalized shared f32 npy must pass zero-copy");
    assert_eq!(zero_copy.as_ptr(), shared_ptr);
    drop(shared_keep);

    // 3. Shared `<f4` NPY whose mask is still `0.0`/`255.0` must return `Err(shared)` so caller
    //    falls back to allocating `retype_f32_npy_with`.
    let shared_other = wrapped.clone();
    assert!(retype_f32_npy_in_place_with(wrapped, true, Some(-9999.0), |v| v).is_err());
    drop(shared_other);
}
