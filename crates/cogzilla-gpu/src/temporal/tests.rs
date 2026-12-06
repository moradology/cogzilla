use super::*;

fn cpu_welford_f64(
    op: TemporalOp,
    slices: &[Vec<f32>],
    t_vals: &[f32],
    is_last: &[bool],
    npix: usize,
) -> Vec<f64> {
    let mut n = vec![0u32; npix];
    let mut mean_y = vec![0.0f64; npix];
    let mut m2_y = vec![0.0f64; npix];
    let mut mean_t = vec![0.0f64; npix];
    let mut m2_t = vec![0.0f64; npix];
    let mut c_ty = vec![0.0f64; npix];
    let mut min_v = vec![f64::INFINITY; npix];
    let mut max_v = vec![f64::NEG_INFINITY; npix];
    let mut last_y = vec![f64::NAN; npix];

    for ((slice, &tv), &last) in slices.iter().zip(t_vals).zip(is_last) {
        let t = f64::from(tv);
        for idx in 0..npix {
            let y = f64::from(slice[idx]);
            if last {
                last_y[idx] = if y.is_finite() { y } else { f64::NAN };
            }
            if !y.is_finite() {
                continue;
            }
            if n[idx] == 0 {
                min_v[idx] = y;
                max_v[idx] = y;
            } else {
                min_v[idx] = min_v[idx].min(y);
                max_v[idx] = max_v[idx].max(y);
            }
            n[idx] += 1;
            let nf = f64::from(n[idx]);
            let dy = y - mean_y[idx];
            let dt = t - mean_t[idx];
            mean_y[idx] += dy / nf;
            mean_t[idx] += dt / nf;
            let dy2 = y - mean_y[idx];
            let dt2 = t - mean_t[idx];
            m2_y[idx] += dy * dy2;
            m2_t[idx] += dt * dt2;
            c_ty[idx] += dt * dy2;
        }
    }

    (0..npix)
        .map(|idx| match op {
            TemporalOp::Mean => {
                if n[idx] == 0 { f64::NAN } else { mean_y[idx] }
            }
            TemporalOp::Std => {
                if n[idx] == 0 {
                    f64::NAN
                } else {
                    (m2_y[idx] / f64::from(n[idx])).max(0.0).sqrt()
                }
            }
            TemporalOp::Min => {
                if n[idx] == 0 { f64::NAN } else { min_v[idx] }
            }
            TemporalOp::Max => {
                if n[idx] == 0 { f64::NAN } else { max_v[idx] }
            }
            TemporalOp::TrendSlope => {
                if n[idx] < 2 || m2_t[idx] <= 0.0 {
                    f64::NAN
                } else {
                    c_ty[idx] / m2_t[idx]
                }
            }
            TemporalOp::Anomaly => {
                if n[idx] == 0 || !last_y[idx].is_finite() {
                    f64::NAN
                } else {
                    last_y[idx] - mean_y[idx]
                }
            }
            TemporalOp::Zscore => {
                if n[idx] < 2 || !last_y[idx].is_finite() {
                    f64::NAN
                } else {
                    let std = (m2_y[idx] / f64::from(n[idx])).max(0.0).sqrt();
                    if std == 0.0 || !std.is_finite() {
                        f64::NAN
                    } else {
                        (last_y[idx] - mean_y[idx]) / std
                    }
                }
            }
            _ => unreachable!("GPU temporal reducer test only covers Welford ops"),
        })
        .collect()
}

#[test]
fn gpu_temporal_reducer_matches_f64_across_all_ops_with_300k_offset_and_t120() {
    let Some(ctx) = crate::context::test_gpu_context("gpu_temporal_reducer_matches_f64_across_all_ops_with_300k_offset_and_t120") else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);

    // T = 120 descending timestamps, large ~300 K DC offset, winter gaps, NaN tails,
    // constant pixel, single-valid pixel, all-NaN pixel.
    let t_len = 120usize;
    let w = 16u32;
    let h = 16u32;
    let npix = (w * h) as usize;

    // Descending physical slice order (slice 0 = newest, slice t_len-1 = oldest)
    let t_vals: Vec<f32> = (0..t_len)
        .map(|k| ((t_len - 1 - k) as f32) / 12.0)
        .collect();
    let is_last: Vec<bool> = (0..t_len).map(|k| k == 0).collect();

    let mut slices: Vec<Vec<f32>> = vec![vec![0.0f32; npix]; t_len];
    for (k, slice) in slices.iter_mut().enumerate() {
        let t = t_vals[k];
        for (px, dst) in slice.iter_mut().enumerate() {
            *dst = match px % 6 {
                // Case 0: clean 300 K DC offset + small linear trend + seasonal harmonic
                0 => 300.0 + 0.18 * t + 1.5 * (t * std::f32::consts::TAU).sin(),
                // Case 1: winter NaN gaps + 1000 hPa DC offset + trend
                1 => {
                    if k % 4 == 1 {
                        f32::NAN
                    } else {
                        1013.25 - 0.25 * t + 0.4 * ((px as f32) * 0.1).cos()
                    }
                }
                // Case 2: chronological last (k == 0) is NaN (NaN tail)
                2 => {
                    if k == 0 {
                        f32::NAN
                    } else {
                        290.5 + 0.12 * t
                    }
                }
                // Case 3: constant 285.0 K (std=0, zscore=NaN, trend_slope=0, anomaly=0)
                3 => 285.0,
                // Case 4: single valid point at k == 47
                4 => {
                    if k == 47 { 312.5 } else { f32::NAN }
                }
                // Case 5: all NaN
                _ => f32::NAN,
            };
        }
    }
    let slice_refs: Vec<&[f32]> = slices.iter().map(Vec::as_slice).collect();

    for op in [
        TemporalOp::Mean,
        TemporalOp::Std,
        TemporalOp::Min,
        TemporalOp::Max,
        TemporalOp::TrendSlope,
        TemporalOp::Anomaly,
        TemporalOp::Zscore,
    ] {
        let expected = cpu_welford_f64(op, &slices, &t_vals, &is_last, npix);

        // 1. Test 1-submit reduce_cube (with shard merging since npix < 65k && T >= 16)
        let got = reducer
            .reduce_cube(op, &slice_refs, &t_vals, &is_last, w, h)
            .expect("1-submit temporal reduce_cube");
        assert_eq!(got.len(), npix);

        // 2. Test multi-batch streaming (simulating Zarr tz_groups split at awkward boundaries)
        reducer.begin_grid(npix).unwrap();
        let splits = [(0, 17), (17, 65), (65, 120)];
        for &(s, e) in &splits {
            let mut flat = Vec::with_capacity((e - s) * npix);
            for sl in &slices[s..e] {
                flat.extend_from_slice(sl);
            }
            reducer
                .push_slot_batch(TemporalSlotBatch {
                    state_base: 0,
                    state_row_stride: w,
                    width: w,
                    height: h,
                    slices_f32: &flat,
                    t_vals: &t_vals[s..e],
                    is_last: &is_last[s..e],
                    merge: s > 0,
                })
                .unwrap();
        }
        let got_stream = reducer.finish_grid(op, &[(0, w, w, h)], npix).unwrap();

        for (label, vals) in [("1submit", &got), ("stream", &got_stream)] {
            let mut max_rel = 0.0f64;
            let mut worst = (0usize, 0.0f64, 0.0f64);
            for i in 0..npix {
                let gv = f64::from(vals[i]);
                let cv = expected[i];
                assert_eq!(
                    gv.is_finite(),
                    cv.is_finite(),
                    "{op:?} ({label}) px {i}: finite mismatch (gpu={gv}, cpu={cv})"
                );
                if cv.is_finite() {
                    let rel = (gv - cv).abs() / cv.abs().max(1.0);
                    if rel > max_rel {
                        max_rel = rel;
                        worst = (i, gv, cv);
                    }
                }
            }
            assert!(
                max_rel <= 1e-5,
                "{op:?} ({label}) max rel err {max_rel} > 1e-5 at px {} (case {}): gpu={} cpu={}",
                worst.0,
                worst.0 % 6,
                worst.1,
                worst.2
            );
        }
    }
}

#[test]
fn temporal_params_pod_layout_is_48_bytes_uniform_aligned() {
    assert_eq!(std::mem::size_of::<TemporalParams>(), 48);
    assert_eq!(std::mem::size_of::<TemporalParams>() % 16, 0);
    assert_eq!(std::mem::align_of::<TemporalParams>(), 4);
}

#[test]
fn temporal_params_zeroed_is_all_zero_bytes() {
    let zero = TemporalParams::zeroed();
    assert_eq!(bytemuck::bytes_of(&zero), &[0u8; 48]);
}

#[test]
fn temporal_params_bytes_of_packs_fields_in_little_endian_wire_order() {
    let params = TemporalParams {
        width: 64,
        height: 32,
        state_row_stride: 128,
        state_base: 512,
        num_slices: 24,
        merge_mode: 1,
        op: TemporalOp::TrendSlope.gpu_mode().unwrap(),
        num_groups: 4,
        group_state_stride: 2048,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let bytes = bytemuck::bytes_of(&params);
    let expected: [u32; 12] = [64, 32, 128, 512, 24, 1, 4, 4, 2048, 0, 0, 0];
    for (i, val) in expected.iter().enumerate() {
        assert_eq!(&bytes[i * 4..(i + 1) * 4], &val.to_le_bytes());
    }
}

#[test]
fn slice_meta_pod_layout_is_8_bytes() {
    assert_eq!(std::mem::size_of::<SliceMeta>(), 8);
    assert_eq!(std::mem::align_of::<SliceMeta>(), 4);
    assert_eq!(bytemuck::bytes_of(&SliceMeta::zeroed()), &[0u8; 8]);
}

#[test]
fn slice_meta_bytes_of_packs_wire_fields() {
    let last = SliceMeta {
        t_val: -12.75,
        is_last: u32::from(true),
    };
    let bytes = bytemuck::bytes_of(&last);
    assert_eq!(&bytes[0..4], &(-12.75f32).to_bits().to_le_bytes());
    assert_eq!(&bytes[4..8], &1u32.to_le_bytes());

    let non_last = SliceMeta {
        t_val: 3.5,
        is_last: u32::from(false),
    };
    let bytes = bytemuck::bytes_of(&non_last);
    assert_eq!(&bytes[0..4], &3.5f32.to_bits().to_le_bytes());
    assert_eq!(&bytes[4..8], &0u32.to_le_bytes());
}

#[test]
fn welford_state_bytes_matches_64_byte_16_scalar_layout() {
    assert_eq!(WELFORD_STATE_BYTES, 64);
    assert_eq!(WELFORD_STATE_BYTES % 16, 0);
}

#[test]
fn temporal_welford_wgsl_parses_with_four_compute_entry_points() {
    let module = wgpu::naga::front::wgsl::parse_str(crate::shaders::TEMPORAL_WELFORD_WGSL)
        .expect("TEMPORAL_WELFORD_WGSL must parse");
    let entries: Vec<(&str, [u32; 3])> = module
        .entry_points
        .iter()
        .map(|ep| (ep.name.as_str(), ep.workgroup_size))
        .collect();
    for expected in [
        "temporal_welford_shift",
        "temporal_welford_accumulate",
        "temporal_welford_merge",
        "temporal_welford_finalize",
    ] {
        assert!(
            entries.contains(&(expected, [16, 16, 1])),
            "missing compute entry point {expected}"
        );
    }
}

#[test]
fn temporal_bind_group_layout_entries_match_wgsl_bindings() {
    let entries = [
        bgl_uniform(0),
        bgl_storage_ro(1),
        bgl_storage_ro(2),
        bgl_storage_rw(3),
        bgl_storage_rw(4),
        bgl_storage_rw(5),
    ];
    for (idx, entry) in entries.iter().enumerate() {
        assert_eq!(entry.binding, idx as u32);
        assert_eq!(entry.visibility, wgpu::ShaderStages::COMPUTE);
    }
    assert!(matches!(
        entries[0].ty,
        wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            ..
        }
    ));
    for entry in &entries[1..=2] {
        assert!(matches!(
            entry.ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                ..
            }
        ));
    }
    for idx in [3usize, 4, 5] {
        assert!(matches!(
            entries[idx].ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                ..
            }
        ));
    }
}

#[test]
fn temporal_op_gpu_modes_encode_contiguous_0_to_6() {
    let expected = [
        (TemporalOp::Mean, 0u32),
        (TemporalOp::Std, 1),
        (TemporalOp::Min, 2),
        (TemporalOp::Max, 3),
        (TemporalOp::TrendSlope, 4),
        (TemporalOp::Anomaly, 5),
        (TemporalOp::Zscore, 6),
    ];
    for (op, mode) in expected {
        assert!(op.supports_gpu(), "{op:?} should report supports_gpu()");
        assert_eq!(op.gpu_mode(), Some(mode));
    }
}

#[test]
fn temporal_op_cpu_only_variants_return_none_gpu_mode() {
    let cpu_only = [
        TemporalOp::HarmonicAmp,
        TemporalOp::HarmonicPhase,
        TemporalOp::DeseasonalizedAnomaly,
        TemporalOp::TheilSen,
        TemporalOp::CountAbove,
        TemporalOp::CountBelow,
        TemporalOp::DegreeDays,
    ];
    for op in cpu_only {
        assert!(!op.supports_gpu(), "{op:?} should be CPU-only");
        assert_eq!(op.gpu_mode(), None);
    }
}

#[test]
fn temporal_slot_batch_preserves_fields_on_copy() {
    let slices = [1.0f32, 2.0, 3.0, 4.0];
    let t_vals = [0.0f32, 1.0];
    let is_last = [false, true];
    let batch = TemporalSlotBatch {
        state_base: 16,
        state_row_stride: 8,
        width: 2,
        height: 1,
        slices_f32: &slices,
        t_vals: &t_vals,
        is_last: &is_last,
        merge: true,
    };
    let copied = batch;
    assert_eq!(copied.state_base, 16);
    assert_eq!(copied.state_row_stride, 8);
    assert_eq!(copied.width, 2);
    assert_eq!(copied.height, 1);
    assert_eq!(copied.slices_f32, &slices);
    assert_eq!(copied.t_vals, &t_vals);
    assert_eq!(copied.is_last, &is_last);
    assert!(copied.merge);
    assert!(format!("{copied:?}").contains("TemporalSlotBatch"));
}

#[test]
fn create_grid_rejects_zero_elements() {
    let Some(ctx) = crate::context::test_gpu_context("create_grid_rejects_zero_elements")
    else {
        return;
    };
    let reducer = GpuTemporalReducer::new(&ctx);
    let err = reducer.create_grid(0).unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn create_grid_rejects_byte_size_overflow() {
    let Some(ctx) = crate::context::test_gpu_context("create_grid_rejects_byte_size_overflow")
    else {
        return;
    };
    let reducer = GpuTemporalReducer::new(&ctx);
    let err = reducer.create_grid(usize::MAX).unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(ref m) if m.contains("overflow")));
}

#[test]
fn create_grid_rejects_elements_exceeding_device_limit() {
    let Some(ctx) =
        crate::context::test_gpu_context("create_grid_rejects_elements_exceeding_device_limit")
    else {
        return;
    };
    let reducer = GpuTemporalReducer::new(&ctx);
    let over_limit = reducer.max_grid_state_elems().saturating_add(1);
    let err = reducer.create_grid(over_limit).unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(ref m) if m.contains("exceeds device limit")));
}

#[test]
fn begin_grid_rejects_zero_elements() {
    let Some(ctx) = crate::context::test_gpu_context("begin_grid_rejects_zero_elements") else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);
    let err = reducer.begin_grid(0).unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn push_slot_batch_rejects_zero_width() {
    let Some(ctx) = crate::context::test_gpu_context("push_slot_batch_rejects_zero_width")
    else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);
    reducer.begin_grid(4).unwrap();
    let err = reducer
        .push_slot_batch(TemporalSlotBatch {
            state_base: 0,
            state_row_stride: 2,
            width: 0,
            height: 2,
            slices_f32: &[],
            t_vals: &[0.0],
            is_last: &[true],
            merge: false,
        })
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn push_slot_batch_rejects_mismatched_is_last_len() {
    let Some(ctx) =
        crate::context::test_gpu_context("push_slot_batch_rejects_mismatched_is_last_len")
    else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);
    reducer.begin_grid(4).unwrap();
    let err = reducer
        .push_slot_batch(TemporalSlotBatch {
            state_base: 0,
            state_row_stride: 2,
            width: 2,
            height: 2,
            slices_f32: &[1.0; 8],
            t_vals: &[0.0, 1.0],
            is_last: &[true],
            merge: false,
        })
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn push_slot_batch_rejects_mismatched_slice_buffer_len() {
    let Some(ctx) =
        crate::context::test_gpu_context("push_slot_batch_rejects_mismatched_slice_buffer_len")
    else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);
    reducer.begin_grid(4).unwrap();
    let err = reducer
        .push_slot_batch(TemporalSlotBatch {
            state_base: 0,
            state_row_stride: 2,
            width: 2,
            height: 2,
            slices_f32: &[1.0; 7],
            t_vals: &[0.0, 1.0],
            is_last: &[false, true],
            merge: false,
        })
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn push_grid_batch_rejects_out_of_bounds_slot() {
    let Some(ctx) =
        crate::context::test_gpu_context("push_grid_batch_rejects_out_of_bounds_slot")
    else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);
    let grid = reducer.create_grid(4).unwrap();
    let err = reducer
        .push_grid_batch(
            &grid,
            TemporalSlotBatch {
                state_base: 2,
                state_row_stride: 2,
                width: 2,
                height: 2,
                slices_f32: &[1.0; 4],
                t_vals: &[0.0],
                is_last: &[true],
                merge: false,
            },
        )
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(ref m) if m.contains("out of grid bounds")));
}

#[test]
fn finish_grid_rejects_empty_slots() {
    let Some(ctx) = crate::context::test_gpu_context("finish_grid_rejects_empty_slots") else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);
    let err = reducer.finish_grid(TemporalOp::Mean, &[], 4).unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn finish_grid_rejects_zero_output_elements() {
    let Some(ctx) =
        crate::context::test_gpu_context("finish_grid_rejects_zero_output_elements")
    else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);
    let err = reducer
        .finish_grid(TemporalOp::Mean, &[(0, 2, 2, 2)], 0)
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn finish_grid_rejects_cpu_only_op() {
    let Some(ctx) = crate::context::test_gpu_context("finish_grid_rejects_cpu_only_op") else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);
    reducer.begin_grid(4).unwrap();
    let err = reducer
        .finish_grid(TemporalOp::TheilSen, &[(0, 2, 2, 2)], 4)
        .unwrap_err();
    assert!(matches!(err, GpuError::Unsupported(_)));
}

#[test]
fn reduce_cube_rejects_cpu_only_op() {
    let Some(ctx) = crate::context::test_gpu_context("reduce_cube_rejects_cpu_only_op") else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);
    let s = [1.0f32];
    let err = reducer
        .reduce_cube(TemporalOp::HarmonicAmp, &[&s], &[0.0], &[true], 1, 1)
        .unwrap_err();
    assert!(matches!(err, GpuError::Unsupported(_)));
}

#[test]
fn reduce_cube_rejects_zero_dimensions() {
    let Some(ctx) = crate::context::test_gpu_context("reduce_cube_rejects_zero_dimensions")
    else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);
    let s = [1.0f32; 4];
    let err = reducer
        .reduce_cube(TemporalOp::Mean, &[&s], &[0.0], &[true], 0, 2)
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn reduce_cube_rejects_mismatched_timestamp_count() {
    let Some(ctx) =
        crate::context::test_gpu_context("reduce_cube_rejects_mismatched_timestamp_count")
    else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);
    let s = [1.0f32; 4];
    let err = reducer
        .reduce_cube(TemporalOp::Mean, &[&s, &s], &[0.0], &[false, true], 2, 2)
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(_)));
}

#[test]
fn reduce_cube_rejects_short_slice() {
    let Some(ctx) = crate::context::test_gpu_context("reduce_cube_rejects_short_slice") else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);
    let short = [1.0f32; 3];
    let err = reducer
        .reduce_cube(TemporalOp::Mean, &[&short], &[0.0], &[true], 2, 2)
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidDimensions(ref m) if m.contains("temporal slice 0 len")));
}

#[test]
fn isolated_per_request_grids_compute_independent_means() {
    let Some(ctx) =
        crate::context::test_gpu_context("isolated_per_request_grids_compute_independent_means")
    else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);
    let mut grid_a = reducer.create_grid(4).unwrap();
    let mut grid_b = reducer.create_grid(4).unwrap();
    assert!(format!("{grid_a:?}").contains("GpuTemporalGrid"));

    // Interleave pushes across two isolated grids to verify no cross-request clobbering.
    let a_slices = [10.0f32, 20.0, 30.0, 40.0, 30.0, 40.0, 50.0, 60.0];
    let b_slices = [100.0f32, 200.0, 300.0, 400.0, 100.0, 200.0, 300.0, 400.0];
    reducer
        .push_grid_batch(
            &grid_a,
            TemporalSlotBatch {
                state_base: 0,
                state_row_stride: 2,
                width: 2,
                height: 2,
                slices_f32: &a_slices,
                t_vals: &[0.0, 1.0],
                is_last: &[false, true],
                merge: false,
            },
        )
        .unwrap();
    reducer
        .push_grid_batch(
            &grid_b,
            TemporalSlotBatch {
                state_base: 0,
                state_row_stride: 2,
                width: 2,
                height: 2,
                slices_f32: &b_slices,
                t_vals: &[0.0, 1.0],
                is_last: &[false, true],
                merge: false,
            },
        )
        .unwrap();

    let out_a = reducer.finish_grid_buf(&mut grid_a, TemporalOp::Mean, 2).unwrap();
    let out_b = reducer.finish_grid_buf(&mut grid_b, TemporalOp::Mean, 2).unwrap();
    assert_eq!(out_a, vec![20.0, 30.0, 40.0, 50.0]);
    assert_eq!(out_b, vec![100.0, 200.0, 300.0, 400.0]);
}

#[test]
fn small_create_grid_completions_do_not_wipe_open_oversized_begin_grid() {
    let Some(ctx) = crate::context::test_gpu_context(
        "small_create_grid_completions_do_not_wipe_open_oversized_begin_grid",
    ) else {
        return;
    };
    let mut reducer = GpuTemporalReducer::new(&ctx);
    // Open an oversized reducer-owned grid (> MAX_RETAINED_STATE_ELEMS = 512*512).
    let big_w = 512u32;
    let big_h = 513u32;
    let big_elems = (big_w * big_h) as usize;
    assert!(big_elems > MAX_RETAINED_STATE_ELEMS);
    reducer.begin_grid(big_elems).unwrap();
    // Push one small 2x2 slot into the live oversized reducer-owned state_buf.
    let big_slices = [10.0f32, 20.0, 30.0, 40.0, 30.0, 40.0, 50.0, 60.0];
    reducer
        .push_slot_batch(TemporalSlotBatch {
            state_base: 0,
            state_row_stride: big_w,
            width: 2,
            height: 2,
            slices_f32: &big_slices,
            t_vals: &[0.0, 1.0],
            is_last: &[false, true],
            merge: false,
        })
        .unwrap();

    // Complete 65 small per-request create_grid/finish_grid_buf cycles while begin_grid is open.
    let small_slices = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    for _ in 0..65 {
        let mut grid = reducer.create_grid(4).unwrap();
        reducer
            .push_grid_batch(
                &grid,
                TemporalSlotBatch {
                    state_base: 0,
                    state_row_stride: 2,
                    width: 2,
                    height: 2,
                    slices_f32: &small_slices,
                    t_vals: &[0.0, 1.0],
                    is_last: &[false, true],
                    merge: false,
                },
            )
            .unwrap();
        let out = reducer.finish_grid_buf(&mut grid, TemporalOp::Mean, 2).unwrap();
        assert_eq!(out, vec![3.0, 4.0, 5.0, 6.0]);
    }

    // The live oversized begin_grid state must still be intact (not wiped to NaN).
    let out_big = reducer
        .finish_grid(TemporalOp::Mean, &[(0, big_w, big_w, big_h)], big_elems)
        .unwrap();
    assert_eq!(out_big[0], 20.0);
    assert_eq!(out_big[1], 30.0);
    assert_eq!(out_big[big_w as usize], 40.0);
    assert_eq!(out_big[big_w as usize + 1], 50.0);
}
