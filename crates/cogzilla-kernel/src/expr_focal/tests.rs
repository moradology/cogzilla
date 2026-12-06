use super::*;

#[test]
fn sobel_differences_opposing_large_taps_before_adding() {
    let h = 2.0_f32.powi(54);
    for (op, patch) in [
        (SpatialOp::Dx, [h, 0.0, h, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        (SpatialOp::Dy, [h, 0.0, 0.0, 0.0, 0.0, 0.0, h, 1.0, 0.0]),
        (SpatialOp::Grad, [h, 0.0, h, 0.0, 0.0, 1.0, h, 0.0, h]),
    ] {
        let mut out = [0.0];
        eval_spatial_op(op, &patch, 1, 1, 1, &mut out);
        assert_eq!(out, [0.25]);
    }
}

#[test]
fn focal_scratch_releases_oversized_buffers_after_wide_eval_1686() {
    let out_w = 4096;
    let out_h = 2;
    let radius = 32;
    let src = vec![1.0f32; (out_w + 2 * radius) * (out_h + 2 * radius)];
    let mut out = vec![0.0f32; out_w * out_h];
    eval_spatial_op(SpatialOp::FocalStd, &src, out_w, out_h, radius, &mut out);
    let retained_after_wide = FOCAL_SCRATCH.with(|cell| cell.borrow().retained_bytes());
    assert!(
        retained_after_wide <= MAX_FOCAL_SCRATCH_BYTES,
        "FOCAL_SCRATCH retained {retained_after_wide} B > cap {MAX_FOCAL_SCRATCH_BYTES}"
    );
    assert_eq!(retained_after_wide, 0);

    // Normal tile call stays retained for zero-alloc reuse.
    let tile_w = 64;
    let tile_h = 64;
    let tile_src = vec![2.0f32; (tile_w + 2) * (tile_h + 2)];
    let mut tile_out = vec![0.0f32; tile_w * tile_h];
    eval_spatial_op(SpatialOp::FocalStd, &tile_src, tile_w, tile_h, 1, &mut tile_out);
    let retained_after_tile = FOCAL_SCRATCH.with(|cell| cell.borrow().retained_bytes());
    assert!(retained_after_tile > 0 && retained_after_tile <= MAX_FOCAL_SCRATCH_BYTES);
}

/// Simple deterministic xorshift32 PRNG for reproducible test planes.
struct Rng(u32);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let t = (self.next_u32() as f32) / (u32::MAX as f32);
        lo + t * (hi - lo)
    }
}

fn naive_focal_2d(
    op: SpatialOp,
    src: &[f32],
    out_w: usize,
    out_h: usize,
    radius: usize,
) -> Vec<f32> {
    let rw = out_w + 2 * radius;
    let k = 2 * radius + 1;
    let mut out = vec![0.0f32; out_w * out_h];
    for py in 0..out_h {
        for px in 0..out_w {
            let mut vals = Vec::with_capacity(k * k);
            for dy in 0..k {
                let row = (py + dy) * rw;
                for dx in 0..k {
                    vals.push(src[row + px + dx]);
                }
            }
            out[py * out_w + px] = match op {
                SpatialOp::FocalMax => {
                    let mut acc = f32::NAN;
                    for v in vals {
                        acc = acc.max(v);
                    }
                    acc
                }
                SpatialOp::FocalMin => {
                    let mut acc = f32::NAN;
                    for v in vals {
                        acc = acc.min(v);
                    }
                    acc
                }
                SpatialOp::FocalMean => {
                    let mut sum = 0.0f64;
                    let mut cnt = 0u32;
                    for v in vals {
                        if v.is_finite() {
                            sum += v as f64;
                            cnt += 1;
                        }
                    }
                    if cnt == 0 {
                        f32::NAN
                    } else {
                        (sum / cnt as f64) as f32
                    }
                }
                SpatialOp::FocalStd => {
                    let finite: Vec<f64> =
                        vals.into_iter().filter(|v| v.is_finite()).map(|v| v as f64).collect();
                    if finite.is_empty() {
                        f32::NAN
                    } else if finite.len() == 1 {
                        0.0
                    } else {
                        let mean = finite.iter().sum::<f64>() / finite.len() as f64;
                        let var = finite
                            .iter()
                            .map(|&x| {
                                let d = x - mean;
                                d * d
                            })
                            .sum::<f64>()
                            / finite.len() as f64;
                        var.sqrt() as f32
                    }
                }
                _ => unreachable!(),
            };
        }
    }
    out
}

fn assert_planes_close(got: &[f32], want: &[f32], tol: f32, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "{ctx}[{i}]: expected NaN, got {g}");
        } else if w.is_infinite() {
            assert_eq!(g, w, "{ctx}[{i}]: expected {w}, got {g}");
        } else {
            assert!(
                (g - w).abs() <= tol,
                "{ctx}[{i}]: got {g}, expected {w} (diff {}, tol {tol})",
                (g - w).abs()
            );
        }
    }
}

#[test]
fn spatial_op_names_are_canonical() {
    assert_eq!(SpatialOp::FocalMax.name(), "focal_max");
    assert_eq!(SpatialOp::FocalMin.name(), "focal_min");
    assert_eq!(SpatialOp::FocalMean.name(), "focal_mean");
    assert_eq!(SpatialOp::FocalStd.name(), "focal_std");
    assert_eq!(SpatialOp::Dx.name(), "dx");
    assert_eq!(SpatialOp::Dy.name(), "dy");
    assert_eq!(SpatialOp::Grad.name(), "grad");
}

#[test]
fn zero_output_dimensions_are_noop_for_all_ops() {
    let all_ops = [
        SpatialOp::FocalMax,
        SpatialOp::FocalMin,
        SpatialOp::FocalMean,
        SpatialOp::FocalStd,
        SpatialOp::Dx,
        SpatialOp::Dy,
        SpatialOp::Grad,
    ];
    for op in all_ops {
        let mut empty: [f32; 0] = [];
        eval_spatial_op(op, &[], 0, 0, 1, &mut empty);
        eval_spatial_op(op, &[], 0, 5, 1, &mut empty);
        eval_spatial_op(op, &[], 5, 0, 1, &mut empty);
    }
}

#[test]
fn gil_werman_matches_naive_across_radii_and_block_boundaries() {
    let mut rng = Rng(0xC062_111A);
    let ops = [
        SpatialOp::FocalMax,
        SpatialOp::FocalMin,
        SpatialOp::FocalMean,
        SpatialOp::FocalStd,
    ];
    // Exercise out_w / out_h smaller than, equal to, and spanning multiple k = 2*r + 1 blocks.
    let cases: &[(usize, usize, usize)] = &[
        (1, 1, 0),
        (5, 4, 0),
        (1, 1, 1),
        (2, 2, 1),
        (3, 3, 1),
        (4, 3, 1),
        (7, 1, 1),
        (1, 7, 1),
        (10, 9, 1),
        (4, 5, 2),
        (5, 5, 2),
        (11, 13, 2),
        (6, 8, 3),
        (15, 9, 3),
        (12, 11, 5),
    ];

    for &(out_w, out_h, radius) in cases {
        let rw = out_w + 2 * radius;
        let rh = out_h + 2 * radius;
        let src: Vec<f32> = (0..rw * rh).map(|_| rng.next_f32(-50.0, 50.0)).collect();

        for &op in &ops {
            let mut got = vec![f32::NAN; out_w * out_h];
            eval_spatial_op(op, &src, out_w, out_h, radius, &mut got);
            let want = naive_focal_2d(op, &src, out_w, out_h, radius);
            let tol = match op {
                SpatialOp::FocalMax | SpatialOp::FocalMin => 0.0,
                SpatialOp::FocalMean | SpatialOp::FocalStd => 1e-4,
                _ => unreachable!(),
            };
            assert_planes_close(
                &got,
                &want,
                tol,
                &format!("{:?} {out_w}x{out_h} r={radius}", op),
            );
        }
    }
}

#[test]
fn focal_nan_and_non_finite_handling_matches_naive() {
    let mut rng = Rng(0x5EED_CAFE);
    let (out_w, out_h, radius) = (11, 9, 2);
    let rw = out_w + 2 * radius;
    let rh = out_h + 2 * radius;

    // Mix finite values, NaNs, +Inf, -Inf, plus an all-NaN 5x5 patch.
    let mut src: Vec<f32> = (0..rw * rh)
        .map(|i| match i % 7 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            _ => rng.next_f32(-20.0, 20.0),
        })
        .collect();

    // Carve an all-NaN 5x5 window centered on output pixel (2, 2) -> src rows 2..7, cols 2..7.
    for r in 2..7 {
        for c in 2..7 {
            src[r * rw + c] = f32::NAN;
        }
    }

    // Carve a single-finite-pixel 5x5 window centered on output pixel (8, 6) -> src rows 6..11, cols 8..13.
    for r in 6..11 {
        for c in 8..13 {
            src[r * rw + c] = f32::NAN;
        }
    }
    src[8 * rw + 10] = 7.25;

    for op in [
        SpatialOp::FocalMax,
        SpatialOp::FocalMin,
        SpatialOp::FocalMean,
        SpatialOp::FocalStd,
    ] {
        let mut got = vec![0.0f32; out_w * out_h];
        eval_spatial_op(op, &src, out_w, out_h, radius, &mut got);
        let want = naive_focal_2d(op, &src, out_w, out_h, radius);
        let tol = match op {
            SpatialOp::FocalMax | SpatialOp::FocalMin => 0.0,
            _ => 1e-4,
        };
        assert_planes_close(&got, &want, tol, &format!("nan_nonfinite {:?}", op));

        // Center of all-NaN window must be NaN for every focal op.
        assert!(got[2 * out_w + 2].is_nan(), "{op:?}: all-NaN window must yield NaN");
        // Center of single-finite window: max/min/mean == 7.25, std == 0.0.
        let single = got[6 * out_w + 8];
        match op {
            SpatialOp::FocalStd => assert_eq!(single, 0.0),
            _ => assert_eq!(single, 7.25),
        }
    }
}

#[test]
fn focal_std_avoids_catastrophic_cancellation_on_large_offsets() {
    let (out_w, out_h, radius) = (8, 8, 2);
    let rw = out_w + 2 * radius;
    let rh = out_h + 2 * radius;

    // Constant high-valued planes must produce exact 0.0.
    for &val in &[10_000.0f32, 1_000_000.0, -50_000.0] {
        let src = vec![val; rw * rh];
        let mut out = vec![f32::NAN; out_w * out_h];
        eval_spatial_op(SpatialOp::FocalStd, &src, out_w, out_h, radius, &mut out);
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, 0.0, "constant {val} at idx {i} should yield exact 0.0");
        }
    }

    // High offset + small +/-1.0 alternation: exact ddof=0 population std matches f64 oracle.
    let mut src = vec![0.0f32; rw * rh];
    for r in 0..rh {
        for c in 0..rw {
            src[r * rw + c] = 100_000.0 + if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    let mut got = vec![0.0f32; out_w * out_h];
    eval_spatial_op(SpatialOp::FocalStd, &src, out_w, out_h, radius, &mut got);
    let want = naive_focal_2d(SpatialOp::FocalStd, &src, out_w, out_h, radius);
    assert_planes_close(&got, &want, 1e-5, "high_offset_std");
}

#[test]
fn sobel_dx_dy_grad_exact_on_linear_ramp() {
    let (out_w, out_h) = (7, 5);
    let rw = out_w + 2;
    let rh = out_h + 2;
    let (a, b, c) = (3.5f32, -2.25f32, 17.0f32);
    let mut src = vec![0.0f32; rw * rh];
    for r in 0..rh {
        for col in 0..rw {
            src[r * rw + col] = a * (col as f32) + b * (r as f32) + c;
        }
    }

    let mut dx = vec![0.0f32; out_w * out_h];
    let mut dy = vec![0.0f32; out_w * out_h];
    let mut grad = vec![0.0f32; out_w * out_h];
    eval_spatial_op(SpatialOp::Dx, &src, out_w, out_h, 1, &mut dx);
    eval_spatial_op(SpatialOp::Dy, &src, out_w, out_h, 1, &mut dy);
    eval_spatial_op(SpatialOp::Grad, &src, out_w, out_h, 1, &mut grad);

    let expected_grad = ((a as f64).hypot(b as f64)) as f32;
    for i in 0..out_w * out_h {
        assert!((dx[i] - a).abs() < 1e-5, "dx[{i}] = {}, expected {a}", dx[i]);
        assert!((dy[i] - b).abs() < 1e-5, "dy[{i}] = {}, expected {b}", dy[i]);
        assert!(
            (grad[i] - expected_grad).abs() < 1e-5,
            "grad[{i}] = {}, expected {expected_grad}",
            grad[i]
        );
    }
}

#[test]
fn sobel_nan_propagation_respects_stencil_weights() {
    // 3x3 input -> 1x1 output, testing NaN in each of the 9 positions.
    let base = [1.0f32, 2.0, 4.0, 3.0, 5.0, 7.0, 6.0, 8.0, 10.0];
    for pos in 0..9 {
        let mut src = base;
        src[pos] = f32::NAN;

        let mut dx = [0.0f32];
        let mut dy = [0.0f32];
        let mut grad = [0.0f32];
        eval_spatial_op(SpatialOp::Dx, &src, 1, 1, 1, &mut dx);
        eval_spatial_op(SpatialOp::Dy, &src, 1, 1, 1, &mut dy);
        eval_spatial_op(SpatialOp::Grad, &src, 1, 1, 1, &mut grad);

        // Center (pos 4) is checked explicitly for all three ops.
        // Dx ignores N (pos 1) and S (pos 7); Dy ignores W (pos 3) and E (pos 5).
        let dx_should_be_nan = pos != 1 && pos != 7;
        let dy_should_be_nan = pos != 3 && pos != 5;
        assert_eq!(dx[0].is_nan(), dx_should_be_nan, "Dx NaN mismatch at pos {pos}");
        assert_eq!(dy[0].is_nan(), dy_should_be_nan, "Dy NaN mismatch at pos {pos}");
        assert!(grad[0].is_nan(), "Grad must be NaN when pos {pos} is NaN");
    }
}

#[test]
fn focal_scratch_reuse_across_varying_sizes_has_no_stale_state() {
    // Run large -> small -> larger to verify thread-local FOCAL_SCRATCH resizing/slicing.
    for &(out_w, out_h, radius, val) in &[
        (16, 16, 3, 100.0f32),
        (3, 2, 1, -5.0f32),
        (20, 14, 2, 2.5f32),
    ] {
        let rw = out_w + 2 * radius;
        let rh = out_h + 2 * radius;
        let src = vec![val; rw * rh];
        for op in [SpatialOp::FocalMax, SpatialOp::FocalMin, SpatialOp::FocalMean] {
            let mut out = vec![f32::NAN; out_w * out_h];
            eval_spatial_op(op, &src, out_w, out_h, radius, &mut out);
            assert!(out.iter().all(|&v| v == val), "{op:?} stale scratch for {out_w}x{out_h}");
        }
        let mut out = vec![f32::NAN; out_w * out_h];
        eval_spatial_op(SpatialOp::FocalStd, &src, out_w, out_h, radius, &mut out);
        assert!(out.iter().all(|&v| v == 0.0), "FocalStd stale scratch for {out_w}x{out_h}");
    }
}
