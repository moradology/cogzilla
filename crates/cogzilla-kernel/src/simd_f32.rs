//! Crate-internal portable `f32` SIMD primitives (`aarch64` NEON `f32x4`, `x86_64` AVX2 `f32x8`,
//! `wasm32` `simd128` `f32x4`).
//!
//! On `x86_64`, non-FMA primitives require only `#[target_feature(enable = "avx2")]` so AVX2-only
//! scans (e.g. `plane_diffs_finite`) never pull in FMA instructions, while `fma`, `fnmadd`, and
//! `sin_atan_nonneg` require `#[target_feature(enable = "avx2", enable = "fma")]`.

#[cfg(target_arch = "aarch64")]
pub(crate) mod ops {
    use std::arch::aarch64::*;

    pub(crate) const LANES: usize = 4;
    pub(crate) type V = float32x4_t;
    pub(crate) type Mask = uint32x4_t;

    #[inline(always)]
    pub(crate) unsafe fn splat(x: f32) -> V {
        unsafe { vdupq_n_f32(x) }
    }
    #[inline(always)]
    pub(crate) unsafe fn load(ptr: *const f32) -> V {
        unsafe { vld1q_f32(ptr) }
    }
    #[inline(always)]
    pub(crate) unsafe fn store(ptr: *mut f32, v: V) {
        unsafe { vst1q_f32(ptr, v) }
    }
    #[inline(always)]
    pub(crate) unsafe fn add(a: V, b: V) -> V {
        unsafe { vaddq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn sub(a: V, b: V) -> V {
        unsafe { vsubq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn mul(a: V, b: V) -> V {
        unsafe { vmulq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn div(a: V, b: V) -> V {
        unsafe { vdivq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn sqrt(a: V) -> V {
        unsafe { vsqrtq_f32(a) }
    }
    /// Computes `a * b + c`.
    #[inline(always)]
    pub(crate) unsafe fn fma(a: V, b: V, c: V) -> V {
        unsafe { vfmaq_f32(c, a, b) }
    }
    /// Computes `c - a * b`.
    #[inline(always)]
    pub(crate) unsafe fn fnmadd(a: V, b: V, c: V) -> V {
        unsafe { vfmsq_f32(c, a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn max(a: V, b: V) -> V {
        unsafe { vmaxq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn min(a: V, b: V) -> V {
        unsafe { vminq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn hsum(a: V) -> f32 {
        unsafe { vaddvq_f32(a) }
    }
    #[inline(always)]
    pub(crate) unsafe fn hmin(a: V) -> f32 {
        unsafe { vminvq_f32(a) }
    }
    #[inline(always)]
    pub(crate) unsafe fn hmax(a: V) -> f32 {
        unsafe { vmaxvq_f32(a) }
    }
    /// Target-pinned hillshade level rounding (truncation towards zero on NEON/AVX2).
    #[inline(always)]
    pub(crate) unsafe fn hillshade_round(a: V) -> V {
        unsafe { vrndq_f32(a) }
    }
    /// Narrow `LANES` clamped `[0.0, 255.0]` `f32` lanes to `u8` and write `LANES` bytes unaligned.
    #[inline(always)]
    pub(crate) unsafe fn store_u8_narrow(ptr: *mut u8, v: V) {
        unsafe {
            let u32_v = vcvtq_u32_f32(v);
            let u16_v = vmovn_u32(u32_v);
            let u8_v = vmovn_u16(vcombine_u16(u16_v, u16_v));
            let packed = vget_lane_u32::<0>(vreinterpret_u32_u8(u8_v));
            (ptr as *mut u32).write_unaligned(packed);
        }
    }
    #[inline(always)]
    pub(crate) unsafe fn abs_and_sign(x: V) -> (V, Mask) {
        unsafe {
            let sign = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x8000_0000));
            (vabsq_f32(x), sign)
        }
    }
    #[inline(always)]
    pub(crate) unsafe fn apply_sign(x: V, sign: Mask) -> V {
        unsafe { vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(x), sign)) }
    }
    #[inline(always)]
    pub(crate) unsafe fn gt(a: V, b: V) -> Mask {
        unsafe { vcgtq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn ge(a: V, b: V) -> Mask {
        unsafe { vcgeq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn le(a: V, b: V) -> Mask {
        unsafe { vcleq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn select(mask: Mask, if_true: V, if_false: V) -> V {
        unsafe { vbslq_f32(mask, if_true, if_false) }
    }
    #[inline(always)]
    pub(crate) unsafe fn all_true(mask: Mask) -> bool {
        unsafe { vminvq_u32(mask) != 0 }
    }
    /// `max_tan / sqrt(1 + max_tan^2)` using NEON `vrsqrteq_f32` + 2 Newton-Raphson steps (~24-bit).
    #[inline(always)]
    pub(crate) unsafe fn sin_atan_nonneg(max_tan: V) -> V {
        unsafe {
            let v_one = vdupq_n_f32(1.0);
            let x2_1 = vfmaq_f32(v_one, max_tan, max_tan);
            let r0 = vrsqrteq_f32(x2_1);
            let r1 = vmulq_f32(r0, vrsqrtsq_f32(vmulq_f32(x2_1, r0), r0));
            let r2 = vmulq_f32(r1, vrsqrtsq_f32(vmulq_f32(x2_1, r1), r1));
            let res = vmulq_f32(max_tan, r2);
            let huge = vcgtq_f32(max_tan, vdupq_n_f32(1e18));
            vbslq_f32(huge, v_one, res)
        }
    }
    /// Load 4 consecutive vectors and their +1-shifted right neighbors without reading past `p + 16`.
    #[inline(always)]
    pub(crate) unsafe fn load_horiz_4x(p: *const f32) -> ([V; 4], [V; 4]) {
        unsafe {
            let l0 = vld1q_f32(p);
            let l1 = vld1q_f32(p.add(4));
            let l2 = vld1q_f32(p.add(8));
            let l3 = vld1q_f32(p.add(12));
            let r0 = vextq_f32::<1>(l0, l1);
            let r1 = vextq_f32::<1>(l1, l2);
            let r2 = vextq_f32::<1>(l2, l3);
            let r3 = vld1q_f32(p.add(13));
            ([l0, l1, l2, l3], [r0, r1, r2, r3])
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod ops {
    use std::arch::x86_64::*;

    pub(crate) const LANES: usize = 8;
    pub(crate) type V = __m256;
    pub(crate) type Mask = __m256;

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn splat(x: f32) -> V {
        _mm256_set1_ps(x)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn load(ptr: *const f32) -> V {
        unsafe { _mm256_loadu_ps(ptr) }
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn store(ptr: *mut f32, v: V) {
        unsafe { _mm256_storeu_ps(ptr, v) }
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn add(a: V, b: V) -> V {
        _mm256_add_ps(a, b)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn sub(a: V, b: V) -> V {
        _mm256_sub_ps(a, b)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn mul(a: V, b: V) -> V {
        _mm256_mul_ps(a, b)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn div(a: V, b: V) -> V {
        _mm256_div_ps(a, b)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn sqrt(a: V) -> V {
        _mm256_sqrt_ps(a)
    }
    /// Computes `a * b + c`.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    pub(crate) unsafe fn fma(a: V, b: V, c: V) -> V {
        _mm256_fmadd_ps(a, b, c)
    }
    /// Computes `c - a * b`.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    pub(crate) unsafe fn fnmadd(a: V, b: V, c: V) -> V {
        _mm256_fnmadd_ps(a, b, c)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn max(a: V, b: V) -> V {
        _mm256_max_ps(a, b)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn min(a: V, b: V) -> V {
        _mm256_min_ps(a, b)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn hsum(a: V) -> f32 {
        let mut arr = [0.0f32; 8];
        unsafe { _mm256_storeu_ps(arr.as_mut_ptr(), a) };
        arr.iter().copied().sum()
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn hmin(a: V) -> f32 {
        let mut arr = [0.0f32; 8];
        unsafe { _mm256_storeu_ps(arr.as_mut_ptr(), a) };
        let mut lo = arr[0];
        for &v in &arr[1..] {
            if v < lo {
                lo = v;
            }
        }
        lo
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn hmax(a: V) -> f32 {
        let mut arr = [0.0f32; 8];
        unsafe { _mm256_storeu_ps(arr.as_mut_ptr(), a) };
        let mut hi = arr[0];
        for &v in &arr[1..] {
            if v > hi {
                hi = v;
            }
        }
        hi
    }
    /// Target-pinned hillshade level rounding (truncation towards zero on NEON/AVX2).
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn hillshade_round(a: V) -> V {
        _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(a)
    }
    /// Narrow `LANES` clamped `[0.0, 255.0]` `f32` lanes to `u8` and write `LANES` bytes unaligned.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn store_u8_narrow(ptr: *mut u8, v: V) {
        let i32_v = _mm256_cvttps_epi32(v);
        let lo128 = _mm256_castsi256_si128(i32_v);
        let hi128 = _mm256_extracti128_si256::<1>(i32_v);
        let u16_v = _mm_packus_epi32(lo128, hi128);
        let u8_v = _mm_packus_epi16(u16_v, u16_v);
        let packed = _mm_cvtsi128_si64(u8_v) as u64;
        unsafe { (ptr as *mut u64).write_unaligned(packed) };
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn abs_and_sign(x: V) -> (V, Mask) {
        let sign_mask = _mm256_set1_ps(-0.0);
        (_mm256_andnot_ps(sign_mask, x), _mm256_and_ps(x, sign_mask))
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn apply_sign(x: V, sign: Mask) -> V {
        _mm256_or_ps(x, sign)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn gt(a: V, b: V) -> Mask {
        _mm256_cmp_ps::<_CMP_GT_OQ>(a, b)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn ge(a: V, b: V) -> Mask {
        _mm256_cmp_ps::<_CMP_GE_OQ>(a, b)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn le(a: V, b: V) -> Mask {
        _mm256_cmp_ps::<_CMP_LE_OQ>(a, b)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn select(mask: Mask, if_true: V, if_false: V) -> V {
        _mm256_blendv_ps(if_false, if_true, mask)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn all_true(mask: Mask) -> bool {
        _mm256_movemask_ps(mask) == 0xff
    }
    /// `max_tan / sqrt(1 + max_tan^2)` using `_mm256_rsqrt_ps` + 1 Newton-Raphson step (~23-bit).
    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    pub(crate) unsafe fn sin_atan_nonneg(max_tan: V) -> V {
        let v_one = _mm256_set1_ps(1.0);
        let v_half = _mm256_set1_ps(0.5);
        let v_three_half = _mm256_set1_ps(1.5);
        let x2_1 = _mm256_fmadd_ps(max_tan, max_tan, v_one);
        let r0 = _mm256_rsqrt_ps(x2_1);
        let r = _mm256_mul_ps(
            r0,
            _mm256_fnmadd_ps(_mm256_mul_ps(v_half, x2_1), _mm256_mul_ps(r0, r0), v_three_half),
        );
        let res = _mm256_mul_ps(max_tan, r);
        let huge = _mm256_cmp_ps::<_CMP_GT_OQ>(max_tan, _mm256_set1_ps(1e18));
        _mm256_blendv_ps(res, v_one, huge)
    }
    /// Load 4 consecutive 8-lane vectors and their +1-shifted right neighbors.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn load_horiz_4x(p: *const f32) -> ([V; 4], [V; 4]) {
        unsafe {
            (
                [
                    _mm256_loadu_ps(p),
                    _mm256_loadu_ps(p.add(8)),
                    _mm256_loadu_ps(p.add(16)),
                    _mm256_loadu_ps(p.add(24)),
                ],
                [
                    _mm256_loadu_ps(p.add(1)),
                    _mm256_loadu_ps(p.add(9)),
                    _mm256_loadu_ps(p.add(17)),
                    _mm256_loadu_ps(p.add(25)),
                ],
            )
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) mod ops {
    use core::arch::wasm32::*;

    pub(crate) const LANES: usize = 4;
    pub(crate) type V = v128;
    pub(crate) type Mask = v128;

    #[inline(always)]
    pub(crate) unsafe fn splat(x: f32) -> V {
        f32x4_splat(x)
    }
    #[inline(always)]
    pub(crate) unsafe fn load(ptr: *const f32) -> V {
        unsafe { v128_load(ptr as *const v128) }
    }
    #[inline(always)]
    pub(crate) unsafe fn store(ptr: *mut f32, v: V) {
        unsafe { v128_store(ptr as *mut v128, v) }
    }
    #[inline(always)]
    pub(crate) unsafe fn add(a: V, b: V) -> V {
        f32x4_add(a, b)
    }
    #[inline(always)]
    pub(crate) unsafe fn sub(a: V, b: V) -> V {
        f32x4_sub(a, b)
    }
    #[inline(always)]
    pub(crate) unsafe fn mul(a: V, b: V) -> V {
        f32x4_mul(a, b)
    }
    #[inline(always)]
    pub(crate) unsafe fn div(a: V, b: V) -> V {
        f32x4_div(a, b)
    }
    #[inline(always)]
    pub(crate) unsafe fn sqrt(a: V) -> V {
        f32x4_sqrt(a)
    }
    /// Computes `a * b + c`.
    #[inline(always)]
    pub(crate) unsafe fn fma(a: V, b: V, c: V) -> V {
        f32x4_add(f32x4_mul(a, b), c)
    }
    /// Computes `c - a * b`.
    #[inline(always)]
    pub(crate) unsafe fn fnmadd(a: V, b: V, c: V) -> V {
        f32x4_sub(c, f32x4_mul(a, b))
    }
    #[inline(always)]
    pub(crate) unsafe fn max(a: V, b: V) -> V {
        f32x4_pmax(a, b)
    }
    #[inline(always)]
    pub(crate) unsafe fn min(a: V, b: V) -> V {
        f32x4_pmin(a, b)
    }
    #[inline(always)]
    pub(crate) unsafe fn hsum(a: V) -> f32 {
        let mut arr = [0.0f32; 4];
        unsafe { v128_store(arr.as_mut_ptr() as *mut v128, a) };
        arr[0] + arr[1] + arr[2] + arr[3]
    }
    #[inline(always)]
    pub(crate) unsafe fn hmin(a: V) -> f32 {
        let mut arr = [0.0f32; 4];
        unsafe { v128_store(arr.as_mut_ptr() as *mut v128, a) };
        arr[0].min(arr[1]).min(arr[2]).min(arr[3])
    }
    #[inline(always)]
    pub(crate) unsafe fn hmax(a: V) -> f32 {
        let mut arr = [0.0f32; 4];
        unsafe { v128_store(arr.as_mut_ptr() as *mut v128, a) };
        arr[0].max(arr[1]).max(arr[2]).max(arr[3])
    }
    /// Target-pinned hillshade level rounding (`floor(x + 0.5)` on WASM SIMD128).
    #[inline(always)]
    pub(crate) unsafe fn hillshade_round(a: V) -> V {
        f32x4_floor(f32x4_add(a, f32x4_splat(0.5)))
    }
    /// Narrow `LANES` clamped `[0.0, 255.0]` `f32` lanes to `u8` and write `LANES` bytes unaligned.
    #[inline(always)]
    pub(crate) unsafe fn store_u8_narrow(ptr: *mut u8, v: V) {
        let u32_v = u32x4_trunc_sat_f32x4(v);
        let u16_v = u16x8_narrow_i32x4(u32_v, u32_v);
        let u8_v = u8x16_narrow_i16x8(u16_v, u16_v);
        unsafe { v128_store32_lane::<0>(u8_v, ptr as *mut u32) };
    }
    #[inline(always)]
    pub(crate) unsafe fn abs_and_sign(x: V) -> (V, Mask) {
        let sign = v128_and(x, u32x4_splat(0x8000_0000));
        (f32x4_abs(x), sign)
    }
    #[inline(always)]
    pub(crate) unsafe fn apply_sign(x: V, sign: Mask) -> V {
        v128_or(x, sign)
    }
    #[inline(always)]
    pub(crate) unsafe fn gt(a: V, b: V) -> Mask {
        f32x4_gt(a, b)
    }
    #[inline(always)]
    pub(crate) unsafe fn ge(a: V, b: V) -> Mask {
        f32x4_ge(a, b)
    }
    #[inline(always)]
    pub(crate) unsafe fn le(a: V, b: V) -> Mask {
        f32x4_le(a, b)
    }
    #[inline(always)]
    pub(crate) unsafe fn select(mask: Mask, if_true: V, if_false: V) -> V {
        v128_bitselect(if_true, if_false, mask)
    }
    #[inline(always)]
    pub(crate) unsafe fn all_true(mask: Mask) -> bool {
        u32x4_all_true(mask)
    }
    /// `max_tan / sqrt(1 + max_tan^2)` using WASM SIMD128 `f32x4_sqrt` + `f32x4_div`.
    #[inline(always)]
    pub(crate) unsafe fn sin_atan_nonneg(max_tan: V) -> V {
        let v_one = f32x4_splat(1.0);
        let denom = f32x4_sqrt(f32x4_add(v_one, f32x4_mul(max_tan, max_tan)));
        let res = f32x4_div(max_tan, denom);
        let huge = f32x4_gt(max_tan, f32x4_splat(1e18));
        v128_bitselect(v_one, res, huge)
    }
    /// Load 4 consecutive vectors and their +1-shifted right neighbors without reading past `p + 16`.
    #[inline(always)]
    pub(crate) unsafe fn load_horiz_4x(p: *const f32) -> ([V; 4], [V; 4]) {
        unsafe {
            let l0 = v128_load(p as *const v128);
            let l1 = v128_load(p.add(4) as *const v128);
            let l2 = v128_load(p.add(8) as *const v128);
            let l3 = v128_load(p.add(12) as *const v128);
            let r0 = u32x4_shuffle::<1, 2, 3, 4>(l0, l1);
            let r1 = u32x4_shuffle::<1, 2, 3, 4>(l1, l2);
            let r2 = u32x4_shuffle::<1, 2, 3, 4>(l2, l3);
            let r3 = v128_load(p.add(13) as *const v128);
            ([l0, l1, l2, l3], [r0, r1, r2, r3])
        }
    }
}
