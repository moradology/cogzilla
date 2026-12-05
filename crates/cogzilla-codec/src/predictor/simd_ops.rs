//! Thin per-architecture 16-byte SIMD primitives for TIFF Predictor 2 forward differencing.
//!
//! Each architecture exposes identical `#[inline(always)]` free functions (`V128`, `zero`,
//! `load16`, `store16`, `alignr_prev`, `sub_elem`) so the shared row loop in `pred2.rs`
//! monomorphizes cleanly inside `#[target_feature(enable = "avx2")]` on `x86_64` and mandatory
//! NEON on `aarch64`.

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
