//! SIMD-accelerated byte-plane unshuffling (`elem_size` 2, 4, and 8) for Blosc and Zarr
//! `shuffle`/`bitshuffle` codecs.

/// Interleave two byte planes (`p0`, `p1`) of length `count` into `dst[..count * 2]`.
#[inline]
pub fn unshuffle_planes_2(p0: &[u8], p1: &[u8], dst: &mut [u8]) {
    let count = p0.len().min(p1.len()).min(dst.len() / 2);
    #[cfg_attr(not(all(target_arch = "wasm32", target_feature = "simd128")), allow(unused_mut))]
    let mut i = 0usize;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let a_ptr = p0.as_ptr();
        let b_ptr = p1.as_ptr();
        let d_ptr = dst.as_mut_ptr();
        while i + 16 <= count {
            unsafe {
                let a = v128_load(a_ptr.add(i) as *const v128);
                let b = v128_load(b_ptr.add(i) as *const v128);
                let lo = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
                    a, b,
                );
                let hi =
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        a, b,
                    );
                v128_store(d_ptr.add(i * 2) as *mut v128, lo);
                v128_store(d_ptr.add(i * 2 + 16) as *mut v128, hi);
            }
            i += 16;
        }
    }

    for (j, out) in dst[i * 2..count * 2].chunks_exact_mut(2).enumerate() {
        let idx = i + j;
        out[0] = p0[idx];
        out[1] = p1[idx];
    }
}

/// Interleave four byte planes (`p0..p3`) of length `count` into `dst[..count * 4]`.
#[inline]
pub fn unshuffle_planes_4(p0: &[u8], p1: &[u8], p2: &[u8], p3: &[u8], dst: &mut [u8]) {
    let count = p0
        .len()
        .min(p1.len())
        .min(p2.len())
        .min(p3.len())
        .min(dst.len() / 4);
    #[cfg_attr(not(all(target_arch = "wasm32", target_feature = "simd128")), allow(unused_mut))]
    let mut i = 0usize;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let p0_ptr = p0.as_ptr();
        let p1_ptr = p1.as_ptr();
        let p2_ptr = p2.as_ptr();
        let p3_ptr = p3.as_ptr();
        let d_ptr = dst.as_mut_ptr();
        while i + 16 <= count {
            unsafe {
                let a = v128_load(p0_ptr.add(i) as *const v128);
                let b = v128_load(p1_ptr.add(i) as *const v128);
                let c = v128_load(p2_ptr.add(i) as *const v128);
                let d = v128_load(p3_ptr.add(i) as *const v128);

                let ab_lo =
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(a, b);
                let ab_hi =
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        a, b,
                    );
                let cd_lo =
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(c, d);
                let cd_hi =
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        c, d,
                    );

                let out0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(ab_lo, cd_lo);
                let out1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(ab_lo, cd_lo);
                let out2 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(ab_hi, cd_hi);
                let out3 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(ab_hi, cd_hi);

                let base = d_ptr.add(i * 4);
                v128_store(base as *mut v128, out0);
                v128_store(base.add(16) as *mut v128, out1);
                v128_store(base.add(32) as *mut v128, out2);
                v128_store(base.add(48) as *mut v128, out3);
            }
            i += 16;
        }
    }

    for (j, out) in dst[i * 4..count * 4].chunks_exact_mut(4).enumerate() {
        let idx = i + j;
        out[0] = p0[idx];
        out[1] = p1[idx];
        out[2] = p2[idx];
        out[3] = p3[idx];
    }
}

/// Interleave eight byte planes (`planes[0..8]`) of length `count` into `dst[..count * 8]`.
#[inline]
pub fn unshuffle_planes_8(planes: [&[u8]; 8], dst: &mut [u8]) {
    let mut count = dst.len() / 8;
    for p in &planes {
        count = count.min(p.len());
    }
    #[cfg_attr(not(all(target_arch = "wasm32", target_feature = "simd128")), allow(unused_mut))]
    let mut i = 0usize;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let d_ptr = dst.as_mut_ptr();
        while i + 16 <= count {
            unsafe {
                let p0 = v128_load(planes[0].as_ptr().add(i) as *const v128);
                let p1 = v128_load(planes[1].as_ptr().add(i) as *const v128);
                let p2 = v128_load(planes[2].as_ptr().add(i) as *const v128);
                let p3 = v128_load(planes[3].as_ptr().add(i) as *const v128);
                let p4 = v128_load(planes[4].as_ptr().add(i) as *const v128);
                let p5 = v128_load(planes[5].as_ptr().add(i) as *const v128);
                let p6 = v128_load(planes[6].as_ptr().add(i) as *const v128);
                let p7 = v128_load(planes[7].as_ptr().add(i) as *const v128);

                // Stage 1: zip bytes into 16-bit pairs
                let s01_lo =
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p0, p1);
                let s01_hi =
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        p0, p1,
                    );
                let s23_lo =
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p2, p3);
                let s23_hi =
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        p2, p3,
                    );
                let s45_lo =
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p4, p5);
                let s45_hi =
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        p4, p5,
                    );
                let s67_lo =
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p6, p7);
                let s67_hi =
                    i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                        p6, p7,
                    );

                // Stage 2: zip 16-bit pairs into 32-bit quads
                let q0_0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(s01_lo, s23_lo);
                let q0_1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(s01_lo, s23_lo);
                let q0_2 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(s01_hi, s23_hi);
                let q0_3 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(s01_hi, s23_hi);

                let q1_0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(s45_lo, s67_lo);
                let q1_1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(s45_lo, s67_lo);
                let q1_2 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(s45_hi, s67_hi);
                let q1_3 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(s45_hi, s67_hi);

                // Stage 3: zip 32-bit quads into 64-bit elements
                let base = d_ptr.add(i * 8);
                v128_store(base as *mut v128, i32x4_shuffle::<0, 4, 1, 5>(q0_0, q1_0));
                v128_store(
                    base.add(16) as *mut v128,
                    i32x4_shuffle::<2, 6, 3, 7>(q0_0, q1_0),
                );
                v128_store(
                    base.add(32) as *mut v128,
                    i32x4_shuffle::<0, 4, 1, 5>(q0_1, q1_1),
                );
                v128_store(
                    base.add(48) as *mut v128,
                    i32x4_shuffle::<2, 6, 3, 7>(q0_1, q1_1),
                );
                v128_store(
                    base.add(64) as *mut v128,
                    i32x4_shuffle::<0, 4, 1, 5>(q0_2, q1_2),
                );
                v128_store(
                    base.add(80) as *mut v128,
                    i32x4_shuffle::<2, 6, 3, 7>(q0_2, q1_2),
                );
                v128_store(
                    base.add(96) as *mut v128,
                    i32x4_shuffle::<0, 4, 1, 5>(q0_3, q1_3),
                );
                v128_store(
                    base.add(112) as *mut v128,
                    i32x4_shuffle::<2, 6, 3, 7>(q0_3, q1_3),
                );
            }
            i += 16;
        }
    }

    for (j, out) in dst[i * 8..count * 8].chunks_exact_mut(8).enumerate() {
        let idx = i + j;
        for b in 0..8 {
            out[b] = planes[b][idx];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unshuffle_planes_2_4_8_exact() {
        for count in [0usize, 1, 15, 16, 17, 33, 64] {
            let p0: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(3) + 1) as u8).collect();
            let p1: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(5) + 2) as u8).collect();
            let p2: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(7) + 3) as u8).collect();
            let p3: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(11) + 4) as u8).collect();
            let p4: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(13) + 5) as u8).collect();
            let p5: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(17) + 6) as u8).collect();
            let p6: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(19) + 7) as u8).collect();
            let p7: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(23) + 8) as u8).collect();

            let mut out2 = vec![0u8; count * 2];
            unshuffle_planes_2(&p0, &p1, &mut out2);
            for i in 0..count {
                assert_eq!(&out2[i * 2..i * 2 + 2], &[p0[i], p1[i]]);
            }

            let mut out4 = vec![0u8; count * 4];
            unshuffle_planes_4(&p0, &p1, &p2, &p3, &mut out4);
            for i in 0..count {
                assert_eq!(&out4[i * 4..i * 4 + 4], &[p0[i], p1[i], p2[i], p3[i]]);
            }

            let mut out8 = vec![0u8; count * 8];
            unshuffle_planes_8([&p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7], &mut out8);
            for i in 0..count {
                assert_eq!(
                    &out8[i * 8..i * 8 + 8],
                    &[p0[i], p1[i], p2[i], p3[i], p4[i], p5[i], p6[i], p7[i]]
                );
            }
        }
    }
}
