//! Portable SIMD `f32` nodata-normalization and min/max `BlockStats` accumulation
//! across NEON (`aarch64`), AVX2 (`x86_64`), and WASM `simd128`.
//!
//! All TIFF Predictor 2/3 and byte-shuffle SIMD kernels live in the `deltiff` crate.

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_op_in_unsafe_fn)]
pub(super) mod decode {
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub(crate) struct F32StatsState {
        v_min: float32x4_t,
        v_max: float32x4_t,
        v_has_valid: uint32x4_t,
        v_has_nodata: uint32x4_t,
        v_nd: float32x4_t,
        has_nd: bool,
        v_nan: float32x4_t,
        v_inf: float32x4_t,
        v_neg_inf: float32x4_t,
    }

    #[inline(always)]
    pub(crate) unsafe fn f32_stats_init(finite_nodata: Option<f32>) -> F32StatsState {
        F32StatsState {
            v_min: vdupq_n_f32(f32::INFINITY),
            v_max: vdupq_n_f32(f32::NEG_INFINITY),
            v_has_valid: vdupq_n_u32(0),
            v_has_nodata: vdupq_n_u32(0),
            v_nd: vdupq_n_f32(finite_nodata.unwrap_or(0.0)),
            has_nd: finite_nodata.is_some(),
            v_nan: vdupq_n_f32(f32::NAN),
            v_inf: vdupq_n_f32(f32::INFINITY),
            v_neg_inf: vdupq_n_f32(f32::NEG_INFINITY),
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn f32_stats_update(fv: float32x4_t, st: &mut F32StatsState) -> float32x4_t {
        let is_finite = vcgtq_f32(st.v_inf, vabsq_f32(fv));
        let is_nd = if st.has_nd {
            vmvnq_u32(vbicq_u32(is_finite, vceqq_f32(fv, st.v_nd)))
        } else {
            vmvnq_u32(is_finite)
        };
        let is_valid = vmvnq_u32(is_nd);
        let norm = fv;
        let out = vbslq_f32(is_nd, st.v_nan, norm);
        st.v_has_valid = vorrq_u32(st.v_has_valid, is_valid);
        st.v_has_nodata = vorrq_u32(st.v_has_nodata, is_nd);
        st.v_min = vminq_f32(st.v_min, vbslq_f32(is_valid, norm, st.v_inf));
        st.v_max = vmaxq_f32(st.v_max, vbslq_f32(is_valid, norm, st.v_neg_inf));
        out
    }

    #[inline(always)]
    pub(crate) unsafe fn f32_stats_reduce(
        st: &F32StatsState,
        any_valid: &mut bool,
        any_nodata: &mut bool,
        min_val: &mut f32,
        max_val: &mut f32,
    ) {
        if vmaxvq_u32(st.v_has_valid) != 0 {
            *any_valid = true;
            let m = vminvq_f32(st.v_min);
            if m < *min_val {
                *min_val = m;
            }
            let x = vmaxvq_f32(st.v_max);
            if x > *max_val {
                *max_val = x;
            }
        }
        if vmaxvq_u32(st.v_has_nodata) != 0 {
            *any_nodata = true;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
pub(super) mod decode {
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub(crate) struct F32StatsState {
        v_min: __m256,
        v_max: __m256,
        v_has_valid: __m256,
        v_has_nodata: __m256,
        v_nd: __m256,
        has_nd: bool,
        v_nan: __m256,
        v_inf: __m256,
        v_neg_inf: __m256,
        v_abs_mask: __m256,
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn f32_stats_init(finite_nodata: Option<f32>) -> F32StatsState {
        F32StatsState {
            v_min: _mm256_set1_ps(f32::INFINITY),
            v_max: _mm256_set1_ps(f32::NEG_INFINITY),
            v_has_valid: _mm256_setzero_ps(),
            v_has_nodata: _mm256_setzero_ps(),
            v_nd: _mm256_set1_ps(finite_nodata.unwrap_or(0.0)),
            has_nd: finite_nodata.is_some(),
            v_nan: _mm256_set1_ps(f32::NAN),
            v_inf: _mm256_set1_ps(f32::INFINITY),
            v_neg_inf: _mm256_set1_ps(f32::NEG_INFINITY),
            v_abs_mask: _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF)),
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn f32_stats_update(fv: __m256, st: &mut F32StatsState) -> __m256 {
        let is_finite = _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_and_ps(fv, st.v_abs_mask), st.v_inf);
        let is_valid = if st.has_nd {
            let ne_nd = _mm256_cmp_ps::<_CMP_NEQ_UQ>(fv, st.v_nd);
            _mm256_and_ps(is_finite, ne_nd)
        } else {
            is_finite
        };
        let is_nd = _mm256_xor_ps(is_valid, _mm256_castsi256_ps(_mm256_set1_epi32(-1)));
        let norm = fv;
        let out = _mm256_blendv_ps(st.v_nan, norm, is_valid);
        st.v_has_valid = _mm256_or_ps(st.v_has_valid, is_valid);
        st.v_has_nodata = _mm256_or_ps(st.v_has_nodata, is_nd);
        st.v_min = _mm256_min_ps(st.v_min, _mm256_blendv_ps(st.v_inf, norm, is_valid));
        st.v_max = _mm256_max_ps(st.v_max, _mm256_blendv_ps(st.v_neg_inf, norm, is_valid));
        out
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn f32_stats_reduce(
        st: &F32StatsState,
        any_valid: &mut bool,
        any_nodata: &mut bool,
        min_val: &mut f32,
        max_val: &mut f32,
    ) {
        if _mm256_movemask_ps(st.v_has_valid) != 0 {
            *any_valid = true;
            let mut mins = [0.0f32; 8];
            let mut maxs = [0.0f32; 8];
            _mm256_storeu_ps(mins.as_mut_ptr(), st.v_min);
            _mm256_storeu_ps(maxs.as_mut_ptr(), st.v_max);
            for k in 0..8 {
                if mins[k] < *min_val {
                    *min_val = mins[k];
                }
                if maxs[k] > *max_val {
                    *max_val = maxs[k];
                }
            }
        }
        if _mm256_movemask_ps(st.v_has_nodata) != 0 {
            *any_nodata = true;
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_op_in_unsafe_fn)]
pub(super) mod decode {
    use std::arch::wasm32::*;

    #[derive(Clone, Copy)]
    pub(crate) struct F32StatsState {
        v_min: v128,
        v_max: v128,
        v_has_valid: v128,
        v_has_nodata: v128,
        v_nd: v128,
        has_nd: bool,
        v_nan: v128,
        v_inf: v128,
        v_neg_inf: v128,
    }

    #[inline(always)]
    pub(crate) unsafe fn f32_stats_init(finite_nodata: Option<f32>) -> F32StatsState {
        F32StatsState {
            v_min: f32x4_splat(f32::INFINITY),
            v_max: f32x4_splat(f32::NEG_INFINITY),
            v_has_valid: u32x4_splat(0),
            v_has_nodata: u32x4_splat(0),
            v_nd: f32x4_splat(finite_nodata.unwrap_or(0.0)),
            has_nd: finite_nodata.is_some(),
            v_nan: f32x4_splat(f32::NAN),
            v_inf: f32x4_splat(f32::INFINITY),
            v_neg_inf: f32x4_splat(f32::NEG_INFINITY),
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn f32_stats_update(fv: v128, st: &mut F32StatsState) -> v128 {
        let is_finite = f32x4_lt(f32x4_abs(fv), st.v_inf);
        let is_valid = if st.has_nd {
            v128_and(is_finite, f32x4_ne(fv, st.v_nd))
        } else {
            is_finite
        };
        let is_nd = v128_not(is_valid);
        let norm = fv;
        let out = v128_bitselect(norm, st.v_nan, is_valid);
        st.v_has_valid = v128_or(st.v_has_valid, is_valid);
        st.v_has_nodata = v128_or(st.v_has_nodata, is_nd);
        st.v_min = f32x4_min(st.v_min, v128_bitselect(norm, st.v_inf, is_valid));
        st.v_max = f32x4_max(st.v_max, v128_bitselect(norm, st.v_neg_inf, is_valid));
        out
    }

    #[inline(always)]
    pub(crate) unsafe fn f32_stats_reduce(
        st: &F32StatsState,
        any_valid: &mut bool,
        any_nodata: &mut bool,
        min_val: &mut f32,
        max_val: &mut f32,
    ) {
        if u32x4_bitmask(st.v_has_valid) != 0 {
            *any_valid = true;
            for m in [
                f32x4_extract_lane::<0>(st.v_min),
                f32x4_extract_lane::<1>(st.v_min),
                f32x4_extract_lane::<2>(st.v_min),
                f32x4_extract_lane::<3>(st.v_min),
            ] {
                if m < *min_val {
                    *min_val = m;
                }
            }
            for x in [
                f32x4_extract_lane::<0>(st.v_max),
                f32x4_extract_lane::<1>(st.v_max),
                f32x4_extract_lane::<2>(st.v_max),
                f32x4_extract_lane::<3>(st.v_max),
            ] {
                if x > *max_val {
                    *max_val = x;
                }
            }
        }
        if u32x4_bitmask(st.v_has_nodata) != 0 {
            *any_nodata = true;
        }
    }
}
