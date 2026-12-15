//! 32-bit `u32::MAX` layout, offset, pixel-count, and numeric boundary tests.
//!
//! Runs natively and under `wasm32-unknown-unknown` (`usize::BITS == 32`) via
//! `wasm-bindgen-test-runner` to catch narrowing/overflow bugs before allocation
//! (moradology/cogzilla#3038).

use cogzilla_raster::{
    ByteRange, PixelWindow, SampleType, Size, exact_i64_from_f64, exact_u64_from_f64,
    f32_npy_shape, nearest_index_f64,
};

use crate::{ArrayEncoding, encode_f32_array};

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn wasm32_u32_max_pixel_count_and_byte_layout_overflow_without_allocating() {
    #[cfg(target_arch = "wasm32")]
    assert_eq!(
        usize::BITS,
        32,
        "wasm32 lane must execute with 32-bit usize"
    );

    // 2D pixel counts around u32::MAX must never wrap in u32.
    let two_rows = Size::new(u32::MAX, 2);
    assert_eq!(two_rows.pixel_count(), (u32::MAX as u64) * 2);
    assert!(two_rows.pixel_count() > u32::MAX as u64);

    let max_square = Size::new(u32::MAX, u32::MAX);
    assert_eq!(
        max_square.pixel_count(),
        (u32::MAX as u64) * (u32::MAX as u64)
    );

    // On 32-bit targets, converting > u32::MAX pixel counts or byte sizes to usize must fail.
    let overflow_cases: &[(u32, u32, SampleType)] = &[
        (65_536, 65_536, SampleType::Uint8), // 2^32 * 1 B = 2^32 > u32::MAX
        (65_536, 32_768, SampleType::Uint16), // 2^31 * 2 B = 2^32 > u32::MAX
        (32_768, 32_768, SampleType::Float32), // 2^30 * 4 B = 2^32 > u32::MAX
        (16_384, 32_768, SampleType::Float64), // 2^29 * 8 B = 2^32 > u32::MAX
        (u32::MAX, 2, SampleType::Uint8),
    ];

    for &(w, h, st) in overflow_cases {
        let pixels = Size::new(w, h).pixel_count();
        let bytes_u64 = pixels
            .checked_mul(st.bytes_per_sample() as u64)
            .expect("u64 byte count does not overflow for these dimensions");
        assert!(
            bytes_u64 > u32::MAX as u64,
            "case ({w}x{h}, {st:?}) must exceed u32::MAX bytes"
        );
        #[cfg(target_pointer_width = "32")]
        assert!(
            usize::try_from(bytes_u64).is_err(),
            "32-bit usize::try_from must reject {bytes_u64} bytes"
        );
    }

    // PixelWindow around u32::MAX preserves exact width without u32 wrap.
    let win = PixelWindow::new(0..u32::MAX, 0..2).expect("non-empty window");
    assert_eq!(win.width(), u32::MAX);
    assert_eq!(win.height(), 2);
    assert_eq!(win.size().pixel_count(), (u32::MAX as u64) * 2);
    assert!(PixelWindow::new(u32::MAX..u32::MAX, 0..1).is_none());
}

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn wasm32_u32_max_byte_range_and_npy_header_rejection() {
    let tiny = b"cogzilla";

    // Offsets/lengths crossing u32::MAX must never truncate to small 32-bit indices.
    let past_u32_max = ByteRange::from_offset_len(u32::MAX as u64, 1).expect("valid u64 range");
    assert_eq!(past_u32_max.end, (u32::MAX as u64) + 1);
    assert_eq!(past_u32_max.slice(tiny), None);

    let wrap_zero = ByteRange::from_start_end((u32::MAX as u64) + 1, (u32::MAX as u64) + 4)
        .expect("valid u64 range");
    assert_eq!(wrap_zero.slice(tiny), None);

    let straddle = ByteRange::from_offset_len((u32::MAX as u64) - 1, 2).expect("valid u64 range");
    assert_eq!(straddle.slice(tiny), None);

    assert_eq!(ByteRange::from_offset_len(u64::MAX, 1), None);

    // Crafted .npy header claiming huge dimensions whose product overflows u32 must parse
    // the shape metadata without allocating any payload, and its product overflows 32-bit usize.
    let header_dict = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': (2, {}), }}",
        u32::MAX
    );
    let mut pad_len = (10 + header_dict.len() + 1).div_ceil(64) * 64 - 10;
    let mut npy = Vec::with_capacity(10 + pad_len);
    npy.extend_from_slice(b"\x93NUMPY\x01\x00");
    npy.extend_from_slice(&(pad_len as u16).to_le_bytes());
    npy.extend_from_slice(header_dict.as_bytes());
    pad_len -= header_dict.len() + 1;
    npy.resize(npy.len() + pad_len, b' ');
    npy.push(b'\n');

    let (dims, data_offset) =
        f32_npy_shape(&npy).expect("valid .npy header parses without allocating");
    assert_eq!(dims, vec![2, u32::MAX as usize]);
    assert_eq!(data_offset, npy.len());
    let product = dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
    #[cfg(target_pointer_width = "32")]
    assert!(product.is_none(), "2 * u32::MAX must overflow 32-bit usize");
    #[cfg(not(target_pointer_width = "32"))]
    assert_eq!(product, Some(2usize * (u32::MAX as usize)));

    // encode_f32_array must reject overflowing (32-bit) / mismatched (64-bit) dimensions
    // before allocating an output buffer.
    let err = encode_f32_array(&[1.0, 2.0], Size::new(u32::MAX, 2), ArrayEncoding::RawF32);
    assert!(
        err.is_err(),
        "encode_f32_array must reject u32::MAX x 2 on a 2-element slice without allocating"
    );
}

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn wasm32_adversarial_numeric_and_strip_dimension_boundaries() {
    // Adversarial numeric edges: ±0.0, NaN, ±Inf, subnormals, 2^24±1, 2^53±1, u32::MAX.
    assert_eq!(exact_i64_from_f64(0.0), Some(0));
    assert_eq!(exact_i64_from_f64(-0.0), Some(0));
    assert_eq!(exact_u64_from_f64(-0.0), Some(0));
    assert_eq!(exact_i64_from_f64(f64::NAN), None);
    assert_eq!(exact_i64_from_f64(f64::INFINITY), None);
    assert_eq!(exact_i64_from_f64(f64::NEG_INFINITY), None);
    assert_eq!(exact_u64_from_f64(-1.0), None);
    assert_eq!(exact_i64_from_f64(f64::MIN_POSITIVE * 0.5), None);
    assert_eq!(
        exact_i64_from_f64(((1u64 << 24) + 1) as f64),
        Some((1i64 << 24) + 1)
    );
    assert_eq!(
        exact_i64_from_f64(((1u64 << 53) - 1) as f64),
        Some((1i64 << 53) - 1)
    );
    assert_eq!(exact_u64_from_f64(u32::MAX as f64), Some(u32::MAX as u64));

    assert_eq!(nearest_index_f64(0.5), 1);
    assert_eq!(nearest_index_f64(0.5_f64.next_down()), 0);
    assert_eq!(nearest_index_f64(-0.0), 0);

    // Degenerate 1xN and Nx1 strip shapes encode cleanly under wasm32.
    for &(w, h) in &[(1u32, 1u32), (1, 7), (7, 1), (1, 17), (17, 1)] {
        let count = (w * h) as usize;
        let vals: Vec<f32> = (0..count).map(|i| i as f32 * 0.5).collect();
        let raw = encode_f32_array(&vals, Size::new(w, h), ArrayEncoding::RawF32)
            .expect("valid strip dimensions encode");
        assert_eq!(raw.len(), count * 4);
    }
}
