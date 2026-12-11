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
    pub(crate) unsafe fn f32_stats_update(fv: float32x4_t, st: &mut F32StatsState) -> float32x4_t {
        unsafe {
            let not_nan = vceqq_f32(fv, fv);
            let valid = if st.has_finite_nd {
                vbicq_u32(not_nan, vceqq_f32(fv, st.v_nd))
            } else {
                not_nan
            };
            st.v_any_valid = vorrq_u32(st.v_any_valid, valid);
            st.v_any_nodata = vorrq_u32(st.v_any_nodata, vmvnq_u32(valid));
            st.v_min = vminnmq_f32(st.v_min, vbslq_f32(valid, fv, st.v_min));
            st.v_max = vmaxnmq_f32(st.v_max, vbslq_f32(valid, fv, st.v_max));
            vbslq_f32(valid, fv, st.v_nan)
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
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
pub(super) mod decode {
    use std::arch::x86_64::*;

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
    pub(crate) unsafe fn f32_stats_update(fv: __m256, st: &mut F32StatsState) -> __m256 {
        let not_nan = _mm256_cmp_ps::<_CMP_ORD_Q>(fv, fv);
        let valid = if st.has_finite_nd {
            _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(fv, st.v_nd), not_nan)
        } else {
            not_nan
        };
        st.v_any_valid = _mm256_or_ps(st.v_any_valid, valid);
        st.v_any_nodata = _mm256_or_ps(st.v_any_nodata, _mm256_andnot_ps(valid, st.all_ones));
        st.v_min = _mm256_min_ps(st.v_min, _mm256_blendv_ps(st.v_min, fv, valid));
        st.v_max = _mm256_max_ps(st.v_max, _mm256_blendv_ps(st.v_max, fv, valid));
        _mm256_blendv_ps(st.v_nan, fv, valid)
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
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_op_in_unsafe_fn)]
pub(super) mod decode {
    use std::arch::wasm32::*;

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
    unsafe fn f32_stats_update(fv: v128, st: &mut F32StatsState) -> v128 {
        let not_nan = f32x4_eq(fv, fv);
        let valid = if st.has_finite_nd {
            v128_andnot(not_nan, f32x4_eq(fv, st.v_nd))
        } else {
            not_nan
        };
        st.v_any_valid = v128_or(st.v_any_valid, valid);
        st.v_any_nodata = v128_or(st.v_any_nodata, v128_not(valid));
        let fv = v128_bitselect(fv, st.v_nan, valid);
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
}
