//! Thin per-architecture SIMD primitives for TIFF Predictor 2 & 3 row kernels.
//!
//! - [`ops`]: 16-byte forward-differencing primitives (`aarch64` NEON, `x86_64` AVX2).
//! - [`decode`]: inverse Predictor 2 (`u8` prefix-sum, `u16`, `f32`, RGB3 `u8`) and
//!   Predictor 3 (`f32` byte-unshuffle stride-1 and stride-3) chunk primitives across
//!   `aarch64` NEON, `x86_64` AVX2, and `wasm32` `simd128`.
//!
//! Every helper is `#[inline(always)]` (or `#[target_feature(enable = "avx2")] #[inline]` on
//! `x86_64`) so shared row drivers in `mod.rs`, `pred2.rs`, and `pred3.rs` compile down to the
//! exact native SIMD instruction sequences without extra call overhead.

#[cfg(target_arch = "aarch64")]
pub(crate) mod ops {
    use std::arch::aarch64::*;

    pub(crate) type V128 = uint8x16_t;

    #[inline(always)]
    pub(crate) unsafe fn zero() -> V128 {
        unsafe { vdupq_n_u8(0) }
    }

    #[inline(always)]
    pub(crate) unsafe fn load16(ptr: *const u8) -> V128 {
        unsafe { vld1q_u8(ptr) }
    }

    #[inline(always)]
    pub(crate) unsafe fn store16(ptr: *mut u8, v: V128) {
        unsafe { vst1q_u8(ptr, v) };
    }

    /// Concatenate `[prev, v]` and shift right by `16 - ELEM_BYTES` bytes, yielding the
    /// lane-wise predecessor vector for `v`.
    #[inline(always)]
    pub(crate) unsafe fn alignr_prev<const ELEM_BYTES: usize>(prev: V128, v: V128) -> V128 {
        match ELEM_BYTES {
            1 => unsafe { vextq_u8::<15>(prev, v) },
            2 => unsafe { vextq_u8::<14>(prev, v) },
            4 => unsafe { vextq_u8::<12>(prev, v) },
            8 => unsafe { vextq_u8::<8>(prev, v) },
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn sub_elem<const ELEM_BYTES: usize>(a: V128, b: V128) -> V128 {
        match ELEM_BYTES {
            1 => unsafe { vsubq_u8(a, b) },
            2 => unsafe {
                vreinterpretq_u8_u16(vsubq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)))
            },
            4 => unsafe {
                vreinterpretq_u8_u32(vsubq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)))
            },
            8 => unsafe {
                vreinterpretq_u8_u64(vsubq_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)))
            },
            _ => unreachable!(),
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod ops {
    use std::arch::x86_64::*;

    pub(crate) type V128 = __m128i;

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn zero() -> V128 {
        _mm_setzero_si128()
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn load16(ptr: *const u8) -> V128 {
        unsafe { _mm_loadu_si128(ptr as *const __m128i) }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn store16(ptr: *mut u8, v: V128) {
        unsafe { _mm_storeu_si128(ptr as *mut __m128i, v) };
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn alignr_prev<const ELEM_BYTES: usize>(prev: V128, v: V128) -> V128 {
        match ELEM_BYTES {
            1 => _mm_alignr_epi8::<15>(v, prev),
            2 => _mm_alignr_epi8::<14>(v, prev),
            4 => _mm_alignr_epi8::<12>(v, prev),
            8 => _mm_alignr_epi8::<8>(v, prev),
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn sub_elem<const ELEM_BYTES: usize>(a: V128, b: V128) -> V128 {
        match ELEM_BYTES {
            1 => _mm_sub_epi8(a, b),
            2 => _mm_sub_epi16(a, b),
            4 => _mm_sub_epi32(a, b),
            8 => _mm_sub_epi64(a, b),
            _ => unreachable!(),
        }
    }
}

// ============================================================================
// Inverse Predictor 2 & Predictor 3 Decode Primitives
// ============================================================================

#[cfg(target_arch = "aarch64")]
pub(crate) mod decode {
    use std::arch::aarch64::*;

    pub(crate) type Carry1 = uint8x16_t;
    pub(crate) type Carry3 = [uint8x16_t; 3];
    pub(crate) const STRIDE3_READ_BYTES: usize = 48;
    pub(crate) const STRIDE3_ADVANCE_BYTES: usize = 48;

    pub(crate) const P2_F32_LANES: usize = 4;
    pub(crate) type P2F32Carry = uint32x4_t;

    pub(crate) type P2U16Carry = uint16x8_t;

    pub(crate) const P3_STRIDE1_LANES: usize = 16;

    #[inline(always)]
    pub(crate) unsafe fn carry1_zero() -> Carry1 {
        unsafe { vdupq_n_u8(0) }
    }

    #[inline(always)]
    pub(crate) unsafe fn prefix_sum_u8_stride1_16(ptr: *mut u8, carry: &mut Carry1) {
        unsafe {
            let zero = vdupq_n_u8(0);
            let mut v = vld1q_u8(ptr);
            v = vaddq_u8(v, vextq_u8::<15>(zero, v));
            v = vaddq_u8(v, vextq_u8::<14>(zero, v));
            v = vaddq_u8(v, vextq_u8::<12>(zero, v));
            v = vaddq_u8(v, vextq_u8::<8>(zero, v));
            v = vaddq_u8(v, *carry);
            vst1q_u8(ptr, v);
            *carry = vdupq_laneq_u8::<15>(v);
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn carry3_zero() -> Carry3 {
        unsafe { [vdupq_n_u8(0); 3] }
    }

    #[inline(always)]
    unsafe fn kstone_u8_16(mut ch: uint8x16_t, carry: &mut uint8x16_t) -> uint8x16_t {
        unsafe {
            let zero = vdupq_n_u8(0);
            ch = vaddq_u8(ch, vextq_u8::<15>(zero, ch));
            ch = vaddq_u8(ch, vextq_u8::<14>(zero, ch));
            ch = vaddq_u8(ch, vextq_u8::<12>(zero, ch));
            ch = vaddq_u8(ch, vextq_u8::<8>(zero, ch));
            ch = vaddq_u8(ch, *carry);
            *carry = vdupq_laneq_u8::<15>(ch);
            ch
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn prefix_sum_u8_stride3_chunk(ptr: *mut u8, carry: &mut Carry3) {
        unsafe {
            let mut v = vld3q_u8(ptr);
            v.0 = kstone_u8_16(v.0, &mut carry[0]);
            v.1 = kstone_u8_16(v.1, &mut carry[1]);
            v.2 = kstone_u8_16(v.2, &mut carry[2]);
            vst3q_u8(ptr, v);
        }
    }

    // ---- Shared F32 stats state (Predictor 2 F32 + Predictor 3 unshuffle) ----

    #[derive(Clone, Copy)]
    pub(crate) struct F32StatsState {
        v_min: float32x4_t,
        v_max: float32x4_t,
        v_any_valid: uint32x4_t,
        v_any_nodata: uint32x4_t,
        v_nd: float32x4_t,
        v_nan: float32x4_t,
        has_finite_nd: bool,
    }

    #[inline(always)]
    pub(crate) unsafe fn f32_stats_init(finite_nodata: Option<f32>) -> F32StatsState {
        unsafe {
            F32StatsState {
                v_min: vdupq_n_f32(f32::INFINITY),
                v_max: vdupq_n_f32(f32::NEG_INFINITY),
                v_any_valid: vdupq_n_u32(0),
                v_any_nodata: vdupq_n_u32(0),
                v_nd: vdupq_n_f32(finite_nodata.unwrap_or(0.0)),
                v_nan: vdupq_n_f32(f32::NAN),
                has_finite_nd: finite_nodata.is_some(),
            }
        }
    }

    #[inline(always)]
    unsafe fn f32_stats_update(mut fv: float32x4_t, st: &mut F32StatsState) -> float32x4_t {
        unsafe {
            let not_nan = vceqq_f32(fv, fv);
            let valid = if st.has_finite_nd {
                vbicq_u32(not_nan, vceqq_f32(fv, st.v_nd))
            } else {
                not_nan
            };
            st.v_any_valid = vorrq_u32(st.v_any_valid, valid);
            st.v_any_nodata = vorrq_u32(st.v_any_nodata, vmvnq_u32(valid));
            if st.has_finite_nd {
                fv = vbslq_f32(valid, fv, st.v_nan);
            }
            st.v_min = vminnmq_f32(st.v_min, vbslq_f32(valid, fv, st.v_min));
            st.v_max = vmaxnmq_f32(st.v_max, vbslq_f32(valid, fv, st.v_max));
            fv
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn f32_stats_reduce(
        st: &F32StatsState,
        any_valid: &mut bool,
        any_nodata: &mut bool,
        min_val: &mut f32,
        max_val: &mut f32,
    ) {
        unsafe {
            if vmaxvq_u32(st.v_any_valid) != 0 {
                *any_valid = true;
                let mn = vminnmvq_f32(st.v_min);
                let mx = vmaxnmvq_f32(st.v_max);
                if mn < *min_val {
                    *min_val = mn;
                }
                if mx > *max_val {
                    *max_val = mx;
                }
            }
            if vmaxvq_u32(st.v_any_nodata) != 0 {
                *any_nodata = true;
            }
        }
    }

    // ---- Predictor 2 F32 ----

    #[inline(always)]
    pub(crate) unsafe fn p2_f32_carry_zero() -> P2F32Carry {
        unsafe { vdupq_n_u32(0) }
    }

    #[inline(always)]
    pub(crate) unsafe fn p2_f32_carry_scalar(carry: P2F32Carry) -> u32 {
        unsafe { vgetq_lane_u32::<0>(carry) }
    }

    #[inline(always)]
    pub(crate) unsafe fn p2_f32_step_chunk(
        src_ptr: *const u8,
        dst_ptr: *mut f32,
        carry: &mut P2F32Carry,
        st: &mut F32StatsState,
    ) {
        unsafe {
            let zero = vdupq_n_u32(0);
            let mut v = vld1q_u32(src_ptr as *const u32);
            v = vaddq_u32(v, vextq_u32::<3>(zero, v));
            v = vaddq_u32(v, vextq_u32::<2>(zero, v));
            v = vaddq_u32(v, *carry);
            *carry = vdupq_laneq_u32::<3>(v);
            let fv = f32_stats_update(vreinterpretq_f32_u32(v), st);
            vst1q_f32(dst_ptr, fv);
        }
    }

    // ---- Predictor 2 U16 ----

    pub(crate) struct P2U16State {
        v_min: uint16x8_t,
        v_max: uint16x8_t,
        v_av: uint16x8_t,
        v_an: uint16x8_t,
        v_nd: uint16x8_t,
        max_u16: uint16x8_t,
        zero: uint16x8_t,
        has_nd: bool,
    }

    #[inline(always)]
    pub(crate) unsafe fn p2_u16_init(nd_u16: Option<u16>) -> P2U16State {
        unsafe {
            let zero = vdupq_n_u16(0);
            let max_u16 = vdupq_n_u16(u16::MAX);
            P2U16State {
                v_min: max_u16,
                v_max: zero,
                v_av: zero,
                v_an: zero,
                v_nd: vdupq_n_u16(nd_u16.unwrap_or(0)),
                max_u16,
                zero,
                has_nd: nd_u16.is_some(),
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn p2_u16_carry_zero() -> P2U16Carry {
        unsafe { vdupq_n_u16(0) }
    }

    #[inline(always)]
    pub(crate) unsafe fn p2_u16_step_8(
        src_ptr: *const u8,
        dst_ptr: *mut u16,
        carry: &mut P2U16Carry,
        st: &mut P2U16State,
    ) {
        unsafe {
            let mut v = vld1q_u16(src_ptr as *const u16);
            v = vaddq_u16(v, vextq_u16::<7>(st.zero, v));
            v = vaddq_u16(v, vextq_u16::<6>(st.zero, v));
            v = vaddq_u16(v, vextq_u16::<4>(st.zero, v));
            v = vaddq_u16(v, *carry);
            *carry = vdupq_laneq_u16::<7>(v);
            vst1q_u16(dst_ptr, v);

            if st.has_nd {
                let is_nd = vceqq_u16(v, st.v_nd);
                let valid = vmvnq_u16(is_nd);
                st.v_av = vorrq_u16(st.v_av, valid);
                st.v_an = vorrq_u16(st.v_an, is_nd);
                st.v_min = vminq_u16(st.v_min, vbslq_u16(valid, v, st.max_u16));
                st.v_max = vmaxq_u16(st.v_max, vbslq_u16(valid, v, st.zero));
            } else {
                st.v_av = st.max_u16;
                st.v_min = vminq_u16(st.v_min, v);
                st.v_max = vmaxq_u16(st.v_max, v);
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn p2_u16_reduce(
        st: &P2U16State,
        any_valid: &mut bool,
        any_nodata: &mut bool,
        min_val: &mut f32,
        max_val: &mut f32,
    ) {
        unsafe {
            if vmaxvq_u16(st.v_av) != 0 {
                *any_valid = true;
                let mn = vminvq_u16(st.v_min) as f32;
                let mx = vmaxvq_u16(st.v_max) as f32;
                if mn < *min_val {
                    *min_val = mn;
                }
                if mx > *max_val {
                    *max_val = mx;
                }
            }
            if vmaxvq_u16(st.v_an) != 0 {
                *any_nodata = true;
            }
        }
    }

    // ---- Predictor 2 U8 RGB3 ----

    pub(crate) struct Rgb3U8State {
        vmin: [uint8x16_t; 3],
        vmax: [uint8x16_t; 3],
        v_any_valid: [uint8x16_t; 3],
        v_any_nodata: [uint8x16_t; 3],
        v_nd: uint8x16_t,
        v255: uint8x16_t,
        zero: uint8x16_t,
        has_nd: bool,
    }

    #[inline(always)]
    pub(crate) unsafe fn rgb3_u8_init(nd_u8: Option<u8>) -> Rgb3U8State {
        unsafe {
            let zero = vdupq_n_u8(0);
            let v255 = vdupq_n_u8(255);
            Rgb3U8State {
                vmin: [v255; 3],
                vmax: [zero; 3],
                v_any_valid: [zero; 3],
                v_any_nodata: [zero; 3],
                v_nd: vdupq_n_u8(nd_u8.unwrap_or(0)),
                v255,
                zero,
                has_nd: nd_u8.is_some(),
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn rgb3_u8_step_chunk(
        ptr: *mut u8,
        horizontal_diff: bool,
        carry: &mut Carry3,
        st: &mut Rgb3U8State,
    ) {
        unsafe {
            let mut v = vld3q_u8(ptr);
            if horizontal_diff {
                v.0 = kstone_u8_16(v.0, &mut carry[0]);
                v.1 = kstone_u8_16(v.1, &mut carry[1]);
                v.2 = kstone_u8_16(v.2, &mut carry[2]);
                vst3q_u8(ptr, v);
            }
            let chs = [v.0, v.1, v.2];
            if st.has_nd {
                for b in 0..3 {
                    let is_nd = vceqq_u8(chs[b], st.v_nd);
                    let is_val = vmvnq_u8(is_nd);
                    st.v_any_nodata[b] = vorrq_u8(st.v_any_nodata[b], is_nd);
                    st.v_any_valid[b] = vorrq_u8(st.v_any_valid[b], is_val);
                    st.vmin[b] = vminq_u8(st.vmin[b], vbslq_u8(is_val, chs[b], st.v255));
                    st.vmax[b] = vmaxq_u8(st.vmax[b], vbslq_u8(is_val, chs[b], st.zero));
                }
            } else {
                for b in 0..3 {
                    st.vmin[b] = vminq_u8(st.vmin[b], chs[b]);
                    st.vmax[b] = vmaxq_u8(st.vmax[b], chs[b]);
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn rgb3_u8_reduce(
        st: &Rgb3U8State,
        any_valid: &mut [bool; 3],
        any_nodata: &mut [bool; 3],
        min_u8: &mut [u8; 3],
        max_u8: &mut [u8; 3],
    ) {
        unsafe {
            for b in 0..3 {
                if st.has_nd {
                    if vmaxvq_u8(st.v_any_nodata[b]) != 0 {
                        any_nodata[b] = true;
                    }
                    if vmaxvq_u8(st.v_any_valid[b]) != 0 {
                        any_valid[b] = true;
                        min_u8[b] = min_u8[b].min(vminvq_u8(st.vmin[b]));
                        max_u8[b] = max_u8[b].max(vmaxvq_u8(st.vmax[b]));
                    }
                } else {
                    any_valid[b] = true;
                    min_u8[b] = min_u8[b].min(vminvq_u8(st.vmin[b]));
                    max_u8[b] = max_u8[b].max(vmaxvq_u8(st.vmax[b]));
                }
            }
        }
    }

    // ---- Predictor 3 Byte Unshuffle ----

    #[inline(always)]
    unsafe fn transpose_and_store_16_f32(
        bytes: [uint8x16_t; 4], // [LSB (p3), byte 1 (p2), byte 2 (p1), MSB (p0)]
        dst_f32: *mut f32,
        st: &mut F32StatsState,
    ) {
        unsafe {
            let [b0, b1, b2, b3] = bytes;
            let lo01 = vzip1q_u8(b0, b1);
            let hi01 = vzip2q_u8(b0, b1);
            let lo23 = vzip1q_u8(b2, b3);
            let hi23 = vzip2q_u8(b2, b3);

            let f0 = f32_stats_update(
                vreinterpretq_f32_u16(vzip1q_u16(
                    vreinterpretq_u16_u8(lo01),
                    vreinterpretq_u16_u8(lo23),
                )),
                st,
            );
            let f1 = f32_stats_update(
                vreinterpretq_f32_u16(vzip2q_u16(
                    vreinterpretq_u16_u8(lo01),
                    vreinterpretq_u16_u8(lo23),
                )),
                st,
            );
            let f2 = f32_stats_update(
                vreinterpretq_f32_u16(vzip1q_u16(
                    vreinterpretq_u16_u8(hi01),
                    vreinterpretq_u16_u8(hi23),
                )),
                st,
            );
            let f3 = f32_stats_update(
                vreinterpretq_f32_u16(vzip2q_u16(
                    vreinterpretq_u16_u8(hi01),
                    vreinterpretq_u16_u8(hi23),
                )),
                st,
            );

            vst1q_f32(dst_f32, f0);
            vst1q_f32(dst_f32.add(4), f1);
            vst1q_f32(dst_f32.add(8), f2);
            vst1q_f32(dst_f32.add(12), f3);
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn p3_unshuffle_stride1_chunk(
        planes: [*const u8; 4],
        dst: *mut f32,
        st: &mut F32StatsState,
    ) {
        unsafe {
            let [p0, p1, p2, p3] = planes;
            let b0 = vld1q_u8(p3);
            let b1 = vld1q_u8(p2);
            let b2 = vld1q_u8(p1);
            let b3 = vld1q_u8(p0);
            transpose_and_store_16_f32([b0, b1, b2, b3], dst, st);
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn p3_unshuffle_stride3_16(
        planes: [*const u8; 4],
        dsts: [*mut f32; 3],
        states: &mut [F32StatsState; 3],
    ) {
        unsafe {
            let [p0, p1, p2, p3] = planes;
            let d3 = vld3q_u8(p3);
            let d2 = vld3q_u8(p2);
            let d1 = vld3q_u8(p1);
            let d0 = vld3q_u8(p0);
            transpose_and_store_16_f32([d3.0, d2.0, d1.0, d0.0], dsts[0], &mut states[0]);
            transpose_and_store_16_f32([d3.1, d2.1, d1.1, d0.1], dsts[1], &mut states[1]);
            transpose_and_store_16_f32([d3.2, d2.2, d1.2, d0.2], dsts[2], &mut states[2]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod decode {
    use std::arch::x86_64::*;

    pub(crate) type Carry1 = __m128i;
    pub(crate) type Carry3 = __m128i;
    pub(crate) const STRIDE3_READ_BYTES: usize = 16;
    pub(crate) const STRIDE3_ADVANCE_BYTES: usize = 12;

    pub(crate) const P2_F32_LANES: usize = 8;
    pub(crate) type P2F32Carry = __m256i;

    pub(crate) type P2U16Carry = __m128i;

    pub(crate) const P3_STRIDE1_LANES: usize = 32;

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn carry1_zero() -> Carry1 {
        _mm_setzero_si128()
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn prefix_sum_u8_stride1_16(ptr: *mut u8, carry: &mut Carry1) {
        let bcast_last = _mm_set1_epi8(15);
        let mut v = unsafe { _mm_loadu_si128(ptr as *const __m128i) };
        v = _mm_add_epi8(v, _mm_slli_si128::<1>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<2>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
        v = _mm_add_epi8(v, *carry);
        unsafe { _mm_storeu_si128(ptr as *mut __m128i, v) };
        *carry = _mm_shuffle_epi8(v, bcast_last);
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn carry3_zero() -> Carry3 {
        _mm_setzero_si128()
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn prefix_sum_u8_stride3_chunk(ptr: *mut u8, carry: &mut Carry3) {
        let bcast_last3 =
            _mm_setr_epi8(9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, -1, -1, -1, -1);
        let mut v = unsafe { _mm_loadu_si128(ptr as *const __m128i) };
        v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
        v = _mm_add_epi8(v, *carry);
        unsafe {
            _mm_storel_epi64(ptr as *mut __m128i, v);
            (ptr.add(8) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(v));
        }
        *carry = _mm_shuffle_epi8(v, bcast_last3);
    }

    // ---- Shared F32 stats state ----

    #[derive(Clone, Copy)]
    pub(crate) struct F32StatsState {
        v_min: __m256,
        v_max: __m256,
        v_any_valid: __m256,
        v_any_nodata: __m256,
        v_nd: __m256,
        v_nan: __m256,
        all_ones: __m256,
        has_finite_nd: bool,
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn f32_stats_init(finite_nodata: Option<f32>) -> F32StatsState {
        F32StatsState {
            v_min: _mm256_set1_ps(f32::INFINITY),
            v_max: _mm256_set1_ps(f32::NEG_INFINITY),
            v_any_valid: _mm256_setzero_ps(),
            v_any_nodata: _mm256_setzero_ps(),
            v_nd: _mm256_set1_ps(finite_nodata.unwrap_or(0.0)),
            v_nan: _mm256_set1_ps(f32::NAN),
            all_ones: _mm256_castsi256_ps(_mm256_set1_epi32(-1)),
            has_finite_nd: finite_nodata.is_some(),
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn f32_stats_update(mut fv: __m256, st: &mut F32StatsState) -> __m256 {
        let not_nan = _mm256_cmp_ps::<_CMP_ORD_Q>(fv, fv);
        let valid = if st.has_finite_nd {
            _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(fv, st.v_nd), not_nan)
        } else {
            not_nan
        };
        st.v_any_valid = _mm256_or_ps(st.v_any_valid, valid);
        st.v_any_nodata = _mm256_or_ps(st.v_any_nodata, _mm256_andnot_ps(valid, st.all_ones));
        if st.has_finite_nd {
            fv = _mm256_blendv_ps(st.v_nan, fv, valid);
        }
        st.v_min = _mm256_min_ps(st.v_min, _mm256_blendv_ps(st.v_min, fv, valid));
        st.v_max = _mm256_max_ps(st.v_max, _mm256_blendv_ps(st.v_max, fv, valid));
        fv
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn f32_stats_reduce(
        st: &F32StatsState,
        any_valid: &mut bool,
        any_nodata: &mut bool,
        min_val: &mut f32,
        max_val: &mut f32,
    ) {
        if _mm256_movemask_ps(st.v_any_valid) != 0 {
            *any_valid = true;
            let mut mn_arr = [0.0f32; 8];
            let mut mx_arr = [0.0f32; 8];
            unsafe {
                _mm256_storeu_ps(mn_arr.as_mut_ptr(), st.v_min);
                _mm256_storeu_ps(mx_arr.as_mut_ptr(), st.v_max);
            }
            for k in 0..8 {
                if mn_arr[k] < *min_val {
                    *min_val = mn_arr[k];
                }
                if mx_arr[k] > *max_val {
                    *max_val = mx_arr[k];
                }
            }
        }
        if _mm256_movemask_ps(st.v_any_nodata) != 0 {
            *any_nodata = true;
        }
    }

    // ---- Predictor 2 F32 ----

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p2_f32_carry_zero() -> P2F32Carry {
        _mm256_setzero_si256()
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p2_f32_carry_scalar(carry: P2F32Carry) -> u32 {
        _mm_cvtsi128_si32(_mm256_castsi256_si128(carry)) as u32
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p2_f32_step_chunk(
        src_ptr: *const u8,
        dst_ptr: *mut f32,
        carry: &mut P2F32Carry,
        st: &mut F32StatsState,
    ) {
        let mut v = unsafe { _mm256_loadu_si256(src_ptr as *const __m256i) };
        v = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
        v = _mm256_add_epi32(v, _mm256_slli_si256::<8>(v));
        let hi_carry = _mm256_shuffle_epi32::<0xFF>(_mm256_permute2x128_si256::<0x08>(v, v));
        v = _mm256_add_epi32(v, hi_carry);
        v = _mm256_add_epi32(v, *carry);
        *carry = _mm256_shuffle_epi32::<0xFF>(_mm256_permute2x128_si256::<0x11>(v, v));
        let fv = unsafe { f32_stats_update(_mm256_castsi256_ps(v), st) };
        unsafe { _mm256_storeu_ps(dst_ptr, fv) };
    }

    // ---- Predictor 2 U16 ----

    pub(crate) struct P2U16State {
        v_min: __m128i,
        v_max: __m128i,
        v_av: __m128i,
        v_an: __m128i,
        v_nd: __m128i,
        v_max_u16: __m128i,
        bcast_last: __m128i,
        has_nd: bool,
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p2_u16_init(nd_u16: Option<u16>) -> P2U16State {
        let v_zero = _mm_setzero_si128();
        let v_max_u16 = _mm_set1_epi16(-1i16);
        P2U16State {
            v_min: v_max_u16,
            v_max: v_zero,
            v_av: v_zero,
            v_an: v_zero,
            v_nd: _mm_set1_epi16(nd_u16.unwrap_or(0) as i16),
            v_max_u16,
            bcast_last: _mm_setr_epi8(
                14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15,
            ),
            has_nd: nd_u16.is_some(),
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p2_u16_carry_zero() -> P2U16Carry {
        _mm_setzero_si128()
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p2_u16_step_8(
        src_ptr: *const u8,
        dst_ptr: *mut u16,
        carry: &mut P2U16Carry,
        st: &mut P2U16State,
    ) {
        let mut v = unsafe { _mm_loadu_si128(src_ptr as *const __m128i) };
        v = _mm_add_epi16(v, _mm_slli_si128::<2>(v));
        v = _mm_add_epi16(v, _mm_slli_si128::<4>(v));
        v = _mm_add_epi16(v, _mm_slli_si128::<8>(v));
        v = _mm_add_epi16(v, *carry);
        *carry = _mm_shuffle_epi8(v, st.bcast_last);
        unsafe { _mm_storeu_si128(dst_ptr as *mut __m128i, v) };

        if st.has_nd {
            let is_nd = _mm_cmpeq_epi16(v, st.v_nd);
            let valid = _mm_andnot_si128(is_nd, st.v_max_u16);
            st.v_av = _mm_or_si128(st.v_av, valid);
            st.v_an = _mm_or_si128(st.v_an, is_nd);
            let mn_c = _mm_or_si128(_mm_and_si128(valid, v), _mm_and_si128(is_nd, st.v_max_u16));
            let mx_c = _mm_and_si128(valid, v);
            st.v_min = _mm_min_epu16(st.v_min, mn_c);
            st.v_max = _mm_max_epu16(st.v_max, mx_c);
        } else {
            st.v_av = st.v_max_u16;
            st.v_min = _mm_min_epu16(st.v_min, v);
            st.v_max = _mm_max_epu16(st.v_max, v);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p2_u16_reduce(
        st: &P2U16State,
        any_valid: &mut bool,
        any_nodata: &mut bool,
        min_val: &mut f32,
        max_val: &mut f32,
    ) {
        if _mm_movemask_epi8(st.v_av) != 0 {
            *any_valid = true;
            let mut mn_arr = [0u16; 8];
            let mut mx_arr = [0u16; 8];
            unsafe {
                _mm_storeu_si128(mn_arr.as_mut_ptr() as *mut __m128i, st.v_min);
                _mm_storeu_si128(mx_arr.as_mut_ptr() as *mut __m128i, st.v_max);
            }
            for k in 0..8 {
                let mn = mn_arr[k] as f32;
                let mx = mx_arr[k] as f32;
                if mn < *min_val {
                    *min_val = mn;
                }
                if mx > *max_val {
                    *max_val = mx;
                }
            }
        }
        if _mm_movemask_epi8(st.v_an) != 0 {
            *any_nodata = true;
        }
    }

    // ---- Predictor 2 U8 RGB3 ----

    pub(crate) struct Rgb3U8State {
        vmin: __m128i,
        vmax: __m128i,
        v_any_valid: __m128i,
        v_any_nodata: __m128i,
        v_nd: __m128i,
        v255: __m128i,
        zero: __m128i,
        bcast_last3: __m128i,
        has_nd: bool,
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn rgb3_u8_init(nd_u8: Option<u8>) -> Rgb3U8State {
        let zero = _mm_setzero_si128();
        let v255 = _mm_set1_epi8(-1i8);
        Rgb3U8State {
            vmin: v255,
            vmax: zero,
            v_any_valid: zero,
            v_any_nodata: zero,
            v_nd: _mm_set1_epi8(nd_u8.unwrap_or(0) as i8),
            v255,
            zero,
            bcast_last3: _mm_setr_epi8(9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, -1, -1, -1, -1),
            has_nd: nd_u8.is_some(),
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn rgb3_u8_step_chunk(
        ptr: *mut u8,
        horizontal_diff: bool,
        carry: &mut Carry3,
        st: &mut Rgb3U8State,
    ) {
        let mut v = unsafe { _mm_loadu_si128(ptr as *const __m128i) };
        if horizontal_diff {
            v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
            v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
            v = _mm_add_epi8(v, *carry);
            unsafe {
                _mm_storel_epi64(ptr as *mut __m128i, v);
                (ptr.add(8) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(v));
            }
            *carry = _mm_shuffle_epi8(v, st.bcast_last3);
        }
        if st.has_nd {
            let is_nd = _mm_cmpeq_epi8(v, st.v_nd);
            let is_val = _mm_andnot_si128(is_nd, st.v255);
            st.v_any_nodata = _mm_or_si128(st.v_any_nodata, is_nd);
            st.v_any_valid = _mm_or_si128(st.v_any_valid, is_val);
            st.vmin = _mm_min_epu8(st.vmin, _mm_blendv_epi8(st.v255, v, is_val));
            st.vmax = _mm_max_epu8(st.vmax, _mm_blendv_epi8(st.zero, v, is_val));
        } else {
            st.vmin = _mm_min_epu8(st.vmin, v);
            st.vmax = _mm_max_epu8(st.vmax, v);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn rgb3_u8_reduce(
        st: &Rgb3U8State,
        any_valid: &mut [bool; 3],
        any_nodata: &mut [bool; 3],
        min_u8: &mut [u8; 3],
        max_u8: &mut [u8; 3],
    ) {
        let mut mn_arr = [0u8; 16];
        let mut mx_arr = [0u8; 16];
        let mut av_arr = [0u8; 16];
        let mut an_arr = [0u8; 16];
        unsafe {
            _mm_storeu_si128(mn_arr.as_mut_ptr() as *mut __m128i, st.vmin);
            _mm_storeu_si128(mx_arr.as_mut_ptr() as *mut __m128i, st.vmax);
            _mm_storeu_si128(av_arr.as_mut_ptr() as *mut __m128i, st.v_any_valid);
            _mm_storeu_si128(an_arr.as_mut_ptr() as *mut __m128i, st.v_any_nodata);
        }
        for k in 0..12 {
            let b = k % 3;
            if st.has_nd {
                if an_arr[k] != 0 {
                    any_nodata[b] = true;
                }
                if av_arr[k] != 0 {
                    any_valid[b] = true;
                    min_u8[b] = min_u8[b].min(mn_arr[k]);
                    max_u8[b] = max_u8[b].max(mx_arr[k]);
                }
            } else {
                any_valid[b] = true;
                min_u8[b] = min_u8[b].min(mn_arr[k]);
                max_u8[b] = max_u8[b].max(mx_arr[k]);
            }
        }
    }

    // ---- Predictor 3 Byte Unshuffle ----

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p3_unshuffle_stride1_chunk(
        planes: [*const u8; 4],
        dst: *mut f32,
        st: &mut F32StatsState,
    ) {
        let [p0, p1, p2, p3] = planes;
        let (b0, b1, b2, b3) = unsafe {
            (
                _mm256_loadu_si256(p3 as *const __m256i),
                _mm256_loadu_si256(p2 as *const __m256i),
                _mm256_loadu_si256(p1 as *const __m256i),
                _mm256_loadu_si256(p0 as *const __m256i),
            )
        };
        let lo01 = _mm256_unpacklo_epi8(b0, b1);
        let hi01 = _mm256_unpackhi_epi8(b0, b1);
        let lo23 = _mm256_unpacklo_epi8(b2, b3);
        let hi23 = _mm256_unpackhi_epi8(b2, b3);

        let t0 = _mm256_unpacklo_epi16(lo01, lo23);
        let t1 = _mm256_unpackhi_epi16(lo01, lo23);
        let t2 = _mm256_unpacklo_epi16(hi01, hi23);
        let t3 = _mm256_unpackhi_epi16(hi01, hi23);

        let f0 = unsafe {
            f32_stats_update(_mm256_castsi256_ps(_mm256_permute2x128_si256::<0x20>(t0, t1)), st)
        };
        let f1 = unsafe {
            f32_stats_update(_mm256_castsi256_ps(_mm256_permute2x128_si256::<0x20>(t2, t3)), st)
        };
        let f2 = unsafe {
            f32_stats_update(_mm256_castsi256_ps(_mm256_permute2x128_si256::<0x31>(t0, t1)), st)
        };
        let f3 = unsafe {
            f32_stats_update(_mm256_castsi256_ps(_mm256_permute2x128_si256::<0x31>(t2, t3)), st)
        };

        unsafe {
            _mm256_storeu_ps(dst, f0);
            _mm256_storeu_ps(dst.add(8), f1);
            _mm256_storeu_ps(dst.add(16), f2);
            _mm256_storeu_ps(dst.add(24), f3);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn deinterleave_plane_48(p: *const u8) -> (__m128i, __m128i, __m128i) {
        let r_a = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let r_b = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
        let r_c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);

        let g_a = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let g_b = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1);
        let g_c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14);

        let b_a = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let b_b = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1);
        let b_c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15);

        let (a, b, c) = unsafe {
            (
                _mm_loadu_si128(p as *const __m128i),
                _mm_loadu_si128(p.add(16) as *const __m128i),
                _mm_loadu_si128(p.add(32) as *const __m128i),
            )
        };
        let c0 = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(a, r_a), _mm_shuffle_epi8(b, r_b)),
            _mm_shuffle_epi8(c, r_c),
        );
        let c1 = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(a, g_a), _mm_shuffle_epi8(b, g_b)),
            _mm_shuffle_epi8(c, g_c),
        );
        let c2 = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(a, b_a), _mm_shuffle_epi8(b, b_b)),
            _mm_shuffle_epi8(c, b_c),
        );
        (c0, c1, c2)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_store_16(
        bytes: [__m128i; 4],
        dst_p: *mut f32,
        st: &mut F32StatsState,
    ) {
        let [b0, b1, b2, b3] = bytes;
        let lo01 = _mm_unpacklo_epi8(b0, b1);
        let hi01 = _mm_unpackhi_epi8(b0, b1);
        let lo23 = _mm_unpacklo_epi8(b2, b3);
        let hi23 = _mm_unpackhi_epi8(b2, b3);

        let f0 = _mm_castsi128_ps(_mm_unpacklo_epi16(lo01, lo23));
        let f1 = _mm_castsi128_ps(_mm_unpackhi_epi16(lo01, lo23));
        let f2 = _mm_castsi128_ps(_mm_unpacklo_epi16(hi01, hi23));
        let f3 = _mm_castsi128_ps(_mm_unpackhi_epi16(hi01, hi23));

        let v0 = unsafe {
            f32_stats_update(_mm256_insertf128_ps::<1>(_mm256_castps128_ps256(f0), f1), st)
        };
        let v1 = unsafe {
            f32_stats_update(_mm256_insertf128_ps::<1>(_mm256_castps128_ps256(f2), f3), st)
        };
        unsafe {
            _mm256_storeu_ps(dst_p, v0);
            _mm256_storeu_ps(dst_p.add(8), v1);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn p3_unshuffle_stride3_16(
        planes: [*const u8; 4],
        dsts: [*mut f32; 3],
        states: &mut [F32StatsState; 3],
    ) {
        let [p0, p1, p2, p3] = planes;
        let d3 = unsafe { deinterleave_plane_48(p3) };
        let d2 = unsafe { deinterleave_plane_48(p2) };
        let d1 = unsafe { deinterleave_plane_48(p1) };
        let d0 = unsafe { deinterleave_plane_48(p0) };
        unsafe {
            transpose_store_16([d3.0, d2.0, d1.0, d0.0], dsts[0], &mut states[0]);
            transpose_store_16([d3.1, d2.1, d1.1, d0.1], dsts[1], &mut states[1]);
            transpose_store_16([d3.2, d2.2, d1.2, d0.2], dsts[2], &mut states[2]);
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) mod decode {
    use core::arch::wasm32::*;

    pub(crate) type Carry1 = v128;
    pub(crate) type Carry3 = v128;
    pub(crate) const STRIDE3_READ_BYTES: usize = 16;
    pub(crate) const STRIDE3_ADVANCE_BYTES: usize = 12;

    pub(crate) const P2_F32_LANES: usize = 4;
    pub(crate) type P2F32Carry = v128;

    pub(crate) type P2U16Carry = v128;

    pub(crate) const P3_STRIDE1_LANES: usize = 16;

    #[inline(always)]
    pub(crate) unsafe fn carry1_zero() -> Carry1 {
        u8x16_splat(0)
    }

    #[inline(always)]
    pub(crate) unsafe fn prefix_sum_u8_stride1_16(ptr: *mut u8, carry: &mut Carry1) {
        let zero = u8x16_splat(0);
        unsafe {
            let mut v = v128_load(ptr as *const v128);
            v = u8x16_add(
                v,
                i8x16_shuffle::<15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30>(
                    zero, v,
                ),
            );
            v = u8x16_add(
                v,
                i8x16_shuffle::<14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(
                    zero, v,
                ),
            );
            v = u8x16_add(
                v,
                i8x16_shuffle::<12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27>(
                    zero, v,
                ),
            );
            v = u8x16_add(
                v,
                i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23>(
                    zero, v,
                ),
            );
            v = u8x16_add(v, *carry);
            v128_store(ptr as *mut v128, v);
            *carry =
                i8x16_shuffle::<15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15>(
                    v, v,
                );
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn carry3_zero() -> Carry3 {
        u8x16_splat(0)
    }

    #[inline(always)]
    pub(crate) unsafe fn prefix_sum_u8_stride3_chunk(ptr: *mut u8, carry: &mut Carry3) {
        let zero = u8x16_splat(0);
        unsafe {
            let mut v = v128_load(ptr as *const v128);
            v = u8x16_add(
                v,
                i8x16_shuffle::<13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28>(
                    zero, v,
                ),
            );
            v = u8x16_add(
                v,
                i8x16_shuffle::<10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25>(
                    zero, v,
                ),
            );
            v = u8x16_add(v, *carry);
            v128_store64_lane::<0>(v, ptr as *mut u64);
            v128_store32_lane::<2>(v, ptr.add(8) as *mut u32);
            *carry = i8x16_shuffle::<9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 16, 16, 16, 16>(
                v, zero,
            );
        }
    }

    // ---- Shared F32 stats state ----

    #[derive(Clone, Copy)]
    pub(crate) struct F32StatsState {
        v_min: v128,
        v_max: v128,
        v_any_valid: v128,
        v_any_nodata: v128,
        v_nd: v128,
        v_nan: v128,
        has_finite_nd: bool,
    }

    #[inline(always)]
    pub(crate) unsafe fn f32_stats_init(finite_nodata: Option<f32>) -> F32StatsState {
        F32StatsState {
            v_min: f32x4_splat(f32::INFINITY),
            v_max: f32x4_splat(f32::NEG_INFINITY),
            v_any_valid: u32x4_splat(0),
            v_any_nodata: u32x4_splat(0),
            v_nd: f32x4_splat(finite_nodata.unwrap_or(0.0)),
            v_nan: f32x4_splat(f32::NAN),
            has_finite_nd: finite_nodata.is_some(),
        }
    }

    #[inline(always)]
    unsafe fn f32_stats_update(mut fv: v128, st: &mut F32StatsState) -> v128 {
        let not_nan = f32x4_eq(fv, fv);
        let valid = if st.has_finite_nd {
            v128_andnot(not_nan, f32x4_eq(fv, st.v_nd))
        } else {
            not_nan
        };
        st.v_any_valid = v128_or(st.v_any_valid, valid);
        st.v_any_nodata = v128_or(st.v_any_nodata, v128_not(valid));
        if st.has_finite_nd {
            fv = v128_bitselect(fv, st.v_nan, valid);
        }
        st.v_min = f32x4_pmin(st.v_min, fv);
        st.v_max = f32x4_pmax(st.v_max, fv);
        fv
    }

    #[inline(always)]
    pub(crate) unsafe fn f32_stats_reduce(
        st: &F32StatsState,
        any_valid: &mut bool,
        any_nodata: &mut bool,
        min_val: &mut f32,
        max_val: &mut f32,
    ) {
        if v128_any_true(st.v_any_valid) {
            *any_valid = true;
            let mn = f32x4_extract_lane::<0>(st.v_min)
                .min(f32x4_extract_lane::<1>(st.v_min))
                .min(f32x4_extract_lane::<2>(st.v_min))
                .min(f32x4_extract_lane::<3>(st.v_min));
            let mx = f32x4_extract_lane::<0>(st.v_max)
                .max(f32x4_extract_lane::<1>(st.v_max))
                .max(f32x4_extract_lane::<2>(st.v_max))
                .max(f32x4_extract_lane::<3>(st.v_max));
            if mn < *min_val {
                *min_val = mn;
            }
            if mx > *max_val {
                *max_val = mx;
            }
        }
        if v128_any_true(st.v_any_nodata) {
            *any_nodata = true;
        }
    }

    // ---- Predictor 2 F32 ----

    #[inline(always)]
    pub(crate) unsafe fn p2_f32_carry_zero() -> P2F32Carry {
        u32x4_splat(0)
    }

    #[inline(always)]
    pub(crate) unsafe fn p2_f32_carry_scalar(carry: P2F32Carry) -> u32 {
        u32x4_extract_lane::<0>(carry)
    }

    #[inline(always)]
    pub(crate) unsafe fn p2_f32_step_chunk(
        src_ptr: *const u8,
        dst_ptr: *mut f32,
        carry: &mut P2F32Carry,
        st: &mut F32StatsState,
    ) {
        let zero = u32x4_splat(0);
        unsafe {
            let mut v = v128_load(src_ptr as *const v128);
            v = u32x4_add(v, u32x4_shuffle::<3, 4, 5, 6>(zero, v));
            v = u32x4_add(v, u32x4_shuffle::<2, 3, 4, 5>(zero, v));
            v = u32x4_add(v, *carry);
            *carry = u32x4_shuffle::<3, 3, 3, 3>(v, v);
            let fv = f32_stats_update(v, st);
            v128_store(dst_ptr as *mut v128, fv);
        }
    }

    // ---- Predictor 2 U16 ----

    pub(crate) struct P2U16State {
        v_min: v128,
        v_max: v128,
        v_av: v128,
        v_an: v128,
        v_nd: v128,
        max_u16: v128,
        zero: v128,
        has_nd: bool,
    }

    #[inline(always)]
    pub(crate) unsafe fn p2_u16_init(nd_u16: Option<u16>) -> P2U16State {
        let zero = u16x8_splat(0);
        let max_u16 = u16x8_splat(u16::MAX);
        P2U16State {
            v_min: max_u16,
            v_max: zero,
            v_av: zero,
            v_an: zero,
            v_nd: u16x8_splat(nd_u16.unwrap_or(0)),
            max_u16,
            zero,
            has_nd: nd_u16.is_some(),
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn p2_u16_carry_zero() -> P2U16Carry {
        u16x8_splat(0)
    }

    #[inline(always)]
    pub(crate) unsafe fn p2_u16_step_8(
        src_ptr: *const u8,
        dst_ptr: *mut u16,
        carry: &mut P2U16Carry,
        st: &mut P2U16State,
    ) {
        unsafe {
            let mut v = v128_load(src_ptr as *const v128);
            v = u16x8_add(v, u16x8_shuffle::<7, 8, 9, 10, 11, 12, 13, 14>(st.zero, v));
            v = u16x8_add(v, u16x8_shuffle::<6, 7, 8, 9, 10, 11, 12, 13>(st.zero, v));
            v = u16x8_add(v, u16x8_shuffle::<4, 5, 6, 7, 8, 9, 10, 11>(st.zero, v));
            v = u16x8_add(v, *carry);
            *carry = u16x8_shuffle::<7, 7, 7, 7, 7, 7, 7, 7>(v, v);
            v128_store(dst_ptr as *mut v128, v);

            if st.has_nd {
                let is_nd = u16x8_eq(v, st.v_nd);
                let valid = v128_not(is_nd);
                st.v_av = v128_or(st.v_av, valid);
                st.v_an = v128_or(st.v_an, is_nd);
                st.v_min = u16x8_min(st.v_min, v128_bitselect(v, st.max_u16, valid));
                st.v_max = u16x8_max(st.v_max, v128_bitselect(v, st.zero, valid));
            } else {
                st.v_av = st.max_u16;
                st.v_min = u16x8_min(st.v_min, v);
                st.v_max = u16x8_max(st.v_max, v);
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn p2_u16_reduce(
        st: &P2U16State,
        any_valid: &mut bool,
        any_nodata: &mut bool,
        min_val: &mut f32,
        max_val: &mut f32,
    ) {
        if v128_any_true(st.v_av) {
            *any_valid = true;
            let mn = u16x8_extract_lane::<0>(st.v_min)
                .min(u16x8_extract_lane::<1>(st.v_min))
                .min(u16x8_extract_lane::<2>(st.v_min))
                .min(u16x8_extract_lane::<3>(st.v_min))
                .min(u16x8_extract_lane::<4>(st.v_min))
                .min(u16x8_extract_lane::<5>(st.v_min))
                .min(u16x8_extract_lane::<6>(st.v_min))
                .min(u16x8_extract_lane::<7>(st.v_min)) as f32;
            let mx = u16x8_extract_lane::<0>(st.v_max)
                .max(u16x8_extract_lane::<1>(st.v_max))
                .max(u16x8_extract_lane::<2>(st.v_max))
                .max(u16x8_extract_lane::<3>(st.v_max))
                .max(u16x8_extract_lane::<4>(st.v_max))
                .max(u16x8_extract_lane::<5>(st.v_max))
                .max(u16x8_extract_lane::<6>(st.v_max))
                .max(u16x8_extract_lane::<7>(st.v_max)) as f32;
            if mn < *min_val {
                *min_val = mn;
            }
            if mx > *max_val {
                *max_val = mx;
            }
        }
        if v128_any_true(st.v_an) {
            *any_nodata = true;
        }
    }

    // ---- Predictor 2 U8 RGB3 ----

    pub(crate) struct Rgb3U8State {
        vmin: [v128; 3],
        vmax: [v128; 3],
        v_av: [v128; 3],
        v_an: [v128; 3],
        v_nd: v128,
        v255: v128,
        zero: v128,
        has_nd: bool,
    }

    #[inline(always)]
    pub(crate) unsafe fn rgb3_u8_init(nd_u8: Option<u8>) -> Rgb3U8State {
        let zero = u8x16_splat(0);
        let v255 = u8x16_splat(255);
        Rgb3U8State {
            vmin: [v255; 3],
            vmax: [zero; 3],
            v_av: [zero; 3],
            v_an: [zero; 3],
            v_nd: u8x16_splat(nd_u8.unwrap_or(0)),
            v255,
            zero,
            has_nd: nd_u8.is_some(),
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn rgb3_u8_step_chunk(
        ptr: *mut u8,
        horizontal_diff: bool,
        carry: &mut Carry3,
        st: &mut Rgb3U8State,
    ) {
        unsafe {
            let mut v = v128_load(ptr as *const v128);
            if horizontal_diff {
                v = u8x16_add(
                    v,
                    i8x16_shuffle::<13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28>(
                        st.zero, v,
                    ),
                );
                v = u8x16_add(
                    v,
                    i8x16_shuffle::<10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25>(
                        st.zero, v,
                    ),
                );
                v = u8x16_add(v, *carry);
                v128_store64_lane::<0>(v, ptr as *mut u64);
                v128_store32_lane::<2>(v, ptr.add(8) as *mut u32);
                *carry =
                    i8x16_shuffle::<9, 10, 11, 9, 10, 11, 9, 10, 11, 9, 10, 11, 16, 16, 16, 16>(
                        v, st.zero,
                    );
            }
            let chs = [
                i8x16_shuffle::<0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9>(v, v),
                i8x16_shuffle::<1, 4, 7, 10, 1, 4, 7, 10, 1, 4, 7, 10, 1, 4, 7, 10>(v, v),
                i8x16_shuffle::<2, 5, 8, 11, 2, 5, 8, 11, 2, 5, 8, 11, 2, 5, 8, 11>(v, v),
            ];
            if st.has_nd {
                for b in 0..3 {
                    let is_nd = u8x16_eq(chs[b], st.v_nd);
                    let is_val = v128_not(is_nd);
                    st.v_an[b] = v128_or(st.v_an[b], is_nd);
                    st.v_av[b] = v128_or(st.v_av[b], is_val);
                    st.vmin[b] = u8x16_min(st.vmin[b], v128_bitselect(chs[b], st.v255, is_val));
                    st.vmax[b] = u8x16_max(st.vmax[b], v128_bitselect(chs[b], st.zero, is_val));
                }
            } else {
                for b in 0..3 {
                    st.vmin[b] = u8x16_min(st.vmin[b], chs[b]);
                    st.vmax[b] = u8x16_max(st.vmax[b], chs[b]);
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn rgb3_u8_reduce(
        st: &Rgb3U8State,
        any_valid: &mut [bool; 3],
        any_nodata: &mut [bool; 3],
        min_u8: &mut [u8; 3],
        max_u8: &mut [u8; 3],
    ) {
        let reduce_min = |v: v128| {
            u8x16_extract_lane::<0>(v)
                .min(u8x16_extract_lane::<1>(v))
                .min(u8x16_extract_lane::<2>(v))
                .min(u8x16_extract_lane::<3>(v))
        };
        let reduce_max = |v: v128| {
            u8x16_extract_lane::<0>(v)
                .max(u8x16_extract_lane::<1>(v))
                .max(u8x16_extract_lane::<2>(v))
                .max(u8x16_extract_lane::<3>(v))
        };
        for b in 0..3 {
            if st.has_nd {
                if v128_any_true(st.v_an[b]) {
                    any_nodata[b] = true;
                }
                if v128_any_true(st.v_av[b]) {
                    any_valid[b] = true;
                    min_u8[b] = min_u8[b].min(reduce_min(st.vmin[b]));
                    max_u8[b] = max_u8[b].max(reduce_max(st.vmax[b]));
                }
            } else {
                any_valid[b] = true;
                min_u8[b] = min_u8[b].min(reduce_min(st.vmin[b]));
                max_u8[b] = max_u8[b].max(reduce_max(st.vmax[b]));
            }
        }
    }

    // ---- Predictor 3 Byte Unshuffle ----

    #[inline(always)]
    pub(crate) unsafe fn p3_unshuffle_stride1_chunk(
        planes: [*const u8; 4],
        dst: *mut f32,
        st: &mut F32StatsState,
    ) {
        unsafe {
            let [p0, p1, p2, p3] = planes;
            let b0 = v128_load(p3 as *const v128);
            let b1 = v128_load(p2 as *const v128);
            let b2 = v128_load(p1 as *const v128);
            let b3 = v128_load(p0 as *const v128);

            let lo01 =
                i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b0, b1);
            let hi01 = i8x16_shuffle::<
                8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31,
            >(b0, b1);
            let lo23 =
                i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(b2, b3);
            let hi23 = i8x16_shuffle::<
                8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31,
            >(b2, b3);

            let f0 = f32_stats_update(u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(lo01, lo23), st);
            let f1 = f32_stats_update(u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(lo01, lo23), st);
            let f2 = f32_stats_update(u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(hi01, hi23), st);
            let f3 = f32_stats_update(u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(hi01, hi23), st);

            v128_store(dst as *mut v128, f0);
            v128_store(dst.add(4) as *mut v128, f1);
            v128_store(dst.add(8) as *mut v128, f2);
            v128_store(dst.add(12) as *mut v128, f3);
        }
    }
}
