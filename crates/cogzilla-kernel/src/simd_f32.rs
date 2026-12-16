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
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vdupq_n_f32(x) }
    }
    #[inline(always)]
    pub(crate) unsafe fn load(ptr: *const f32) -> V {
        // SAFETY: The caller provides a readable vector and enables the target SIMD instructions.
        unsafe { vld1q_f32(ptr) }
    }
    #[inline(always)]
    pub(crate) unsafe fn store(ptr: *mut f32, v: V) {
        // SAFETY: The caller provides a writable vector and enables the target SIMD instructions.
        unsafe { vst1q_f32(ptr, v) }
    }
    #[inline(always)]
    pub(crate) unsafe fn add(a: V, b: V) -> V {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vaddq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn sub(a: V, b: V) -> V {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vsubq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn mul(a: V, b: V) -> V {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vmulq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn div(a: V, b: V) -> V {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vdivq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn sqrt(a: V) -> V {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vsqrtq_f32(a) }
    }
    /// Computes `a * b + c`.
    #[inline(always)]
    pub(crate) unsafe fn fma(a: V, b: V, c: V) -> V {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vfmaq_f32(c, a, b) }
    }
    /// Computes `c - a * b`.
    #[inline(always)]
    pub(crate) unsafe fn fnmadd(a: V, b: V, c: V) -> V {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vfmsq_f32(c, a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn max(a: V, b: V) -> V {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vmaxq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn min(a: V, b: V) -> V {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vminq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn hsum(a: V) -> f32 {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vaddvq_f32(a) }
    }
    #[inline(always)]
    pub(crate) unsafe fn hmin(a: V) -> f32 {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vminvq_f32(a) }
    }
    #[inline(always)]
    pub(crate) unsafe fn hmax(a: V) -> f32 {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vmaxvq_f32(a) }
    }
    /// Truncate toward zero, matching `Rounding::Truncate`.
    #[inline(always)]
    pub(crate) unsafe fn hillshade_round(a: V) -> V {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vrndq_f32(a) }
    }
    /// Narrow `LANES` clamped `[0.0, 255.0]` `f32` lanes to `u8` and write `LANES` bytes unaligned.
    #[inline(always)]
    pub(crate) unsafe fn store_u8_narrow(ptr: *mut u8, v: V) {
        // SAFETY: The caller reserves LANES writable bytes for this packed vector.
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
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe {
            let sign = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x8000_0000));
            (vabsq_f32(x), sign)
        }
    }
    #[inline(always)]
    pub(crate) unsafe fn apply_sign(x: V, sign: Mask) -> V {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(x), sign)) }
    }
    #[inline(always)]
    pub(crate) unsafe fn gt(a: V, b: V) -> Mask {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vcgtq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn ge(a: V, b: V) -> Mask {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vcgeq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn le(a: V, b: V) -> Mask {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vcleq_f32(a, b) }
    }
    #[inline(always)]
    pub(crate) unsafe fn select(mask: Mask, if_true: V, if_false: V) -> V {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vbslq_f32(mask, if_true, if_false) }
    }
    #[inline(always)]
    pub(crate) unsafe fn all_true(mask: Mask) -> bool {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
        unsafe { vminvq_u32(mask) != 0 }
    }
    /// `max_tan / sqrt(1 + max_tan^2)` using NEON `vrsqrteq_f32` + 2 Newton-Raphson steps (~24-bit).
    #[inline(always)]
    pub(crate) unsafe fn sin_atan_nonneg(max_tan: V) -> V {
        // SAFETY: The caller guarantees NEON support. This operation uses only registers.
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
    /// Compute `x0_f = floor(u)`, `fx = u - x0_f`, and integer column indices clamped to `[0, max_x]`.
    #[inline(always)]
    pub(crate) unsafe fn floor_clamp_indices(u: V, max_x: i32) -> ([i32; LANES], V) {
        // SAFETY: NEON is enabled by the caller and the index array holds all four lanes.
        unsafe {
            let x0_f = vrndmq_f32(u);
            let fx = vsubq_f32(u, x0_f);
            let idx = vminq_s32(
                vmaxq_s32(vcvtq_s32_f32(x0_f), vdupq_n_s32(0)),
                vdupq_n_s32(max_x),
            );
            let mut out = [0i32; 4];
            vst1q_s32(out.as_mut_ptr(), idx);
            (out, fx)
        }
    }
    /// Gather `LANES` adjacent `(row[c], row[c + 1])` `f32` pairs using 64-bit loads + unzip.
    #[inline(always)]
    pub(crate) unsafe fn gather_f32_pairs(ptr: *const f32, idxs: &[i32; LANES]) -> (V, V) {
        // SAFETY: Each index and its right neighbor are in bounds by the caller’s pair-gather contract.
        unsafe {
            let t0 = vld1_f32(ptr.add(idxs[0] as usize));
            let t1 = vld1_f32(ptr.add(idxs[1] as usize));
            let t2 = vld1_f32(ptr.add(idxs[2] as usize));
            let t3 = vld1_f32(ptr.add(idxs[3] as usize));
            let t01 = vcombine_f32(t0, t1);
            let t23 = vcombine_f32(t2, t3);
            (vuzp1q_f32(t01, t23), vuzp2q_f32(t01, t23))
        }
    }
    /// Truncate `LANES` `f32` lanes toward zero into `i32` and store to `dst`.
    #[inline(always)]
    pub(crate) unsafe fn store_i32_trunc(dst: &mut [i32; LANES], v: V) {
        // SAFETY: The destination array has LANES elements, exactly one vector.
        unsafe { vst1q_s32(dst.as_mut_ptr(), vcvtq_s32_f32(v)) };
    }
    /// Load 4 consecutive vectors and their +1-shifted right neighbors without reading past `p + 16`.
    #[inline(always)]
    pub(crate) unsafe fn load_horiz_4x(p: *const f32) -> ([V; 4], [V; 4]) {
        // SAFETY: The caller supplies four full vectors and one extra sample for the shifted load.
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
        // SAFETY: The caller provides a readable vector and enables the target SIMD instructions.
        unsafe { _mm256_loadu_ps(ptr) }
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn store(ptr: *mut f32, v: V) {
        // SAFETY: The caller provides a writable vector and enables the target SIMD instructions.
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
        // SAFETY: The destination array has LANES elements, exactly one vector.
        unsafe { _mm256_storeu_ps(arr.as_mut_ptr(), a) };
        arr.iter().copied().sum()
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn hmin(a: V) -> f32 {
        let mut arr = [0.0f32; 8];
        // SAFETY: The destination array has LANES elements, exactly one vector.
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
        // SAFETY: The destination array has LANES elements, exactly one vector.
        unsafe { _mm256_storeu_ps(arr.as_mut_ptr(), a) };
        let mut hi = arr[0];
        for &v in &arr[1..] {
            if v > hi {
                hi = v;
            }
        }
        hi
    }
    /// Truncate toward zero, matching `Rounding::Truncate`.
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
        // SAFETY: The caller reserves LANES writable bytes for this packed vector.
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
            _mm256_fnmadd_ps(
                _mm256_mul_ps(v_half, x2_1),
                _mm256_mul_ps(r0, r0),
                v_three_half,
            ),
        );
        let res = _mm256_mul_ps(max_tan, r);
        let huge = _mm256_cmp_ps::<_CMP_GT_OQ>(max_tan, _mm256_set1_ps(1e18));
        _mm256_blendv_ps(res, v_one, huge)
    }
    /// Compute `x0_f = floor(u)`, `fx = u - x0_f`, and integer column indices clamped to `[0, max_x]`.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn floor_clamp_indices(u: V, max_x: i32) -> ([i32; LANES], V) {
        let x0_f = _mm256_floor_ps(u);
        let fx = _mm256_sub_ps(u, x0_f);
        // CVTPS2DQ returns INT_MIN for either sign of overflow. Restore the
        // upper edge for positive overflow, as a saturating Rust cast would.
        let overflow = _mm256_cmp_ps::<_CMP_GE_OQ>(x0_f, _mm256_set1_ps(2_147_483_648.0));
        let hi = _mm256_set1_epi32(max_x);
        let idx = _mm256_min_epi32(
            _mm256_max_epi32(_mm256_cvtps_epi32(x0_f), _mm256_setzero_si256()),
            hi,
        );
        let idx = _mm256_blendv_epi8(idx, hi, _mm256_castps_si256(overflow));
        let mut out = [0i32; 8];
        // SAFETY: The destination array has LANES elements, exactly one vector.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, idx) };
        (out, fx)
    }
    /// Gather `LANES` adjacent `(row[c], row[c + 1])` `f32` pairs using unaligned 64-bit loads + shuffle.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn gather_f32_pairs(ptr: *const f32, idxs: &[i32; LANES]) -> (V, V) {
        // SAFETY: Each index and its right neighbor are in bounds by the caller’s pair-gather contract.
        let (p01, p23, p45, p67) = unsafe {
            (
                _mm_castpd_ps(_mm_set_pd(
                    (ptr.add(idxs[1] as usize) as *const f64).read_unaligned(),
                    (ptr.add(idxs[0] as usize) as *const f64).read_unaligned(),
                )),
                _mm_castpd_ps(_mm_set_pd(
                    (ptr.add(idxs[3] as usize) as *const f64).read_unaligned(),
                    (ptr.add(idxs[2] as usize) as *const f64).read_unaligned(),
                )),
                _mm_castpd_ps(_mm_set_pd(
                    (ptr.add(idxs[5] as usize) as *const f64).read_unaligned(),
                    (ptr.add(idxs[4] as usize) as *const f64).read_unaligned(),
                )),
                _mm_castpd_ps(_mm_set_pd(
                    (ptr.add(idxs[7] as usize) as *const f64).read_unaligned(),
                    (ptr.add(idxs[6] as usize) as *const f64).read_unaligned(),
                )),
            )
        };
        let lo0 = _mm_shuffle_ps::<0x88>(p01, p23);
        let lo1 = _mm_shuffle_ps::<0xDD>(p01, p23);
        let hi0 = _mm_shuffle_ps::<0x88>(p45, p67);
        let hi1 = _mm_shuffle_ps::<0xDD>(p45, p67);
        (
            _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lo0), hi0),
            _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lo1), hi1),
        )
    }
    /// Truncate `LANES` `f32` lanes toward zero into `i32` and store to `dst`.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn store_i32_trunc(dst: &mut [i32; LANES], v: V) {
        // SAFETY: The destination array has LANES elements, exactly one vector.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, _mm256_cvttps_epi32(v)) };
    }
    /// Load 4 consecutive 8-lane vectors and their +1-shifted right neighbors.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn load_horiz_4x(p: *const f32) -> ([V; 4], [V; 4]) {
        // SAFETY: The caller supplies four full vectors and one extra sample for the shifted load.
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
        // SAFETY: The caller provides a readable vector and enables the target SIMD instructions.
        unsafe { v128_load(ptr as *const v128) }
    }
    #[inline(always)]
    pub(crate) unsafe fn store(ptr: *mut f32, v: V) {
        // SAFETY: The caller provides a writable vector and enables the target SIMD instructions.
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
        // SAFETY: The destination array has LANES elements, exactly one vector.
        unsafe { v128_store(arr.as_mut_ptr() as *mut v128, a) };
        arr[0] + arr[1] + arr[2] + arr[3]
    }
    #[inline(always)]
    pub(crate) unsafe fn hmin(a: V) -> f32 {
        let mut arr = [0.0f32; 4];
        // SAFETY: The destination array has LANES elements, exactly one vector.
        unsafe { v128_store(arr.as_mut_ptr() as *mut v128, a) };
        arr[0].min(arr[1]).min(arr[2]).min(arr[3])
    }
    #[inline(always)]
    pub(crate) unsafe fn hmax(a: V) -> f32 {
        let mut arr = [0.0f32; 4];
        // SAFETY: The destination array has LANES elements, exactly one vector.
        unsafe { v128_store(arr.as_mut_ptr() as *mut v128, a) };
        arr[0].max(arr[1]).max(arr[2]).max(arr[3])
    }
    /// Truncate toward zero, matching `Rounding::Truncate`.
    #[inline(always)]
    pub(crate) unsafe fn hillshade_round(a: V) -> V {
        f32x4_trunc(a)
    }
    /// Narrow `LANES` clamped `[0.0, 255.0]` `f32` lanes to `u8` and write `LANES` bytes unaligned.
    #[inline(always)]
    pub(crate) unsafe fn store_u8_narrow(ptr: *mut u8, v: V) {
        let u32_v = u32x4_trunc_sat_f32x4(v);
        let u16_v = u16x8_narrow_i32x4(u32_v, u32_v);
        let u8_v = u8x16_narrow_i16x8(u16_v, u16_v);
        // SAFETY: The caller reserves LANES writable bytes for this packed vector.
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
    /// Compute `x0_f = floor(u)`, `fx = u - x0_f`, and integer column indices clamped to `[0, max_x]`.
    #[inline(always)]
    pub(crate) unsafe fn floor_clamp_indices(u: V, max_x: i32) -> ([i32; LANES], V) {
        let x0_f = f32x4_floor(u);
        let fx = f32x4_sub(u, x0_f);
        let idx = i32x4_min(
            i32x4_max(i32x4_trunc_sat_f32x4(x0_f), i32x4_splat(0)),
            i32x4_splat(max_x),
        );
        let mut out = [0i32; 4];
        // SAFETY: The destination array has LANES elements, exactly one vector.
        unsafe { v128_store(out.as_mut_ptr() as *mut v128, idx) };
        (out, fx)
    }
    /// Gather `LANES` adjacent `(row[c], row[c + 1])` `f32` pairs using 64-bit loads + shuffle.
    #[inline(always)]
    pub(crate) unsafe fn gather_f32_pairs(ptr: *const f32, idxs: &[i32; LANES]) -> (V, V) {
        // SAFETY: Each index and its right neighbor are in bounds by the caller’s pair-gather contract.
        unsafe {
            let t01 = v128_load64_lane::<1>(
                v128_load64_zero(ptr.add(idxs[0] as usize) as *const u64),
                ptr.add(idxs[1] as usize) as *const u64,
            );
            let t23 = v128_load64_lane::<1>(
                v128_load64_zero(ptr.add(idxs[2] as usize) as *const u64),
                ptr.add(idxs[3] as usize) as *const u64,
            );
            (
                u32x4_shuffle::<0, 2, 4, 6>(t01, t23),
                u32x4_shuffle::<1, 3, 5, 7>(t01, t23),
            )
        }
    }
    /// Truncate `LANES` `f32` lanes toward zero into `i32` and store to `dst`.
    #[inline(always)]
    pub(crate) unsafe fn store_i32_trunc(dst: &mut [i32; LANES], v: V) {
        // SAFETY: The destination array has LANES elements, exactly one vector.
        unsafe { v128_store(dst.as_mut_ptr() as *mut v128, i32x4_trunc_sat_f32x4(v)) };
    }
    /// Load 4 consecutive vectors and their +1-shifted right neighbors without reading past `p + 16`.
    #[inline(always)]
    pub(crate) unsafe fn load_horiz_4x(p: *const f32) -> ([V; 4], [V; 4]) {
        // SAFETY: The caller supplies four full vectors and one extra sample for the shifted load.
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

/// Vector counterpart of `RescaleSpec::apply_u8`, before narrowing.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[inline]
pub(crate) unsafe fn rescale(value: ops::V, ramp: cogzilla_raster::RescaleSpec) -> ops::V {
    // A rounded f32 multiplier can cross a byte boundary. Use the scalar
    // tail's f64 arithmetic and truncate before converting back to f32.
    let mut lanes = [0.0; ops::LANES];
    // SAFETY: The caller enables SIMD and both arrays hold one full vector.
    unsafe {
        ops::store(lanes.as_mut_ptr(), value);
        ops::load(lanes.map(|v| f32::from(ramp.apply_u8(v))).as_ptr())
    }
}

#[cfg(test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn rescale_vectors_match_scalar_color() {
    #[cfg(target_arch = "x86_64")]
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    for (min, max, value) in [
        (0., 237., 79.),
        (0., 237., 158.),
        (0., 103., f32::from_bits(0x42cdffff)),
        (237., 0., 158.),
        (237., 0., 79.),
        (-f32::MAX, f32::MAX, 0.),
        (f32::MAX, -f32::MAX, 0.),
        (0., 237., f32::INFINITY),
        (0., 237., f32::NEG_INFINITY),
        (f32::NAN, 237., 79.),
        (0., f32::NAN, 79.),
        (0., f32::INFINITY, 79.),
        (f32::NEG_INFINITY, 0., -79.),
        (42., 42., 43.),
        (-3e38, 3e38, 0.),
        (0., 1e-25, 5e-26),
        (100., 0., 25.),
        (0., 100., 25.),
    ] {
        let ramp = cogzilla_raster::RescaleSpec::new(min, max);
        let input =
            std::array::from_fn::<_, { ops::LANES }, _>(|i| [min, value, max, f32::NAN][i % 4]);
        let mut output = [0.; ops::LANES];
        // SAFETY: SIMD is enabled and each array holds one full vector.
        unsafe {
            ops::store(
                output.as_mut_ptr(),
                rescale(ops::load(input.as_ptr()), ramp),
            )
        };
        assert_eq!(
            output,
            input.map(|v| f32::from(ramp.apply_u8(v))),
            "ramp {ramp:?}, input {input:?}"
        );
        if min.is_finite() && max.is_finite() {
            assert_eq!(
                output.map(|v| v as u8),
                input.map(|v| crate::rescale_byte(v, min, max))
            );
        }
    }
}

#[cfg(test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn hillshade_round_truncates_toward_zero() {
    use cogzilla_raster::Rounding;

    #[cfg(target_arch = "x86_64")]
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    for (x, expected) in [
        (12.75, 12.0_f32),
        (0.5, 0.0),
        (-0.5, -0.0),
        (254.99, 254.0),
        (200.6, 200.0),
        (-12.75, -12.0),
        (0.0, 0.0),
        (-0.0, -0.0),
        (f32::NAN, f32::NAN),
    ] {
        let mut lanes = [0.0; ops::LANES];
        // SAFETY: SIMD is enabled for this target and the output holds one vector.
        unsafe { ops::store(lanes.as_mut_ptr(), ops::hillshade_round(ops::splat(x))) };
        for got in std::iter::once(Rounding::Truncate.apply_f32(x)).chain(lanes) {
            if expected.is_nan() {
                assert!(got.is_nan());
            } else {
                assert_eq!(got.to_bits(), expected.to_bits(), "input {x}");
            }
        }
    }
}
