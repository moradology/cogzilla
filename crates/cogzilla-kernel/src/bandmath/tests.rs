use super::*;

/// Validated point-wise program over `b1..=b{n}` for hand-built preset bytecode.
#[cfg(feature = "expr-vm")]
fn pointwise(ops: &[crate::expr_vm::Op], n: usize) -> crate::expr_vm::PointwiseProgram {
    let bands = (1..=n as u16)
        .map(|b| crate::expr_vm::Band::new(b).unwrap())
        .collect();
    crate::expr_vm::PointwiseProgram::from_ops(ops.to_vec(), bands).expect("valid preset bytecode")
}

#[cfg(feature = "expr-vm")]
#[test]
fn stable_spectral_indices_in_presets_and_bytecode() {
    let unit = 2.0_f32.powi(126);
    for (expr, a, b, want) in [
        (SpectralExpr::NormalizedDiff, 3.0 * unit, unit, 0.5),
        (SpectralExpr::NormalizedDiff, 3.0 * unit, -unit, 2.0),
        (
            SpectralExpr::Msavi,
            10000.0,
            9999.0,
            0.00009999500075_f64 as f32,
        ),
        (SpectralExpr::Msavi, -0.5, -0.5, 0.0),
        (SpectralExpr::Msavi, -1.0, -1.0, -1.0),
    ] {
        let ops = expr.to_ops().unwrap();
        let prog = pointwise(ops, 2);
        let mut row = [0.0; 4];
        prog.eval_row(
            &[[a; 4], [b; 4]],
            &mut crate::expr_vm::RowScratch::new(),
            &mut row,
        );
        for got in [expr.eval2(a, b), prog.eval(&[a, b]), row[0]] {
            assert!(
                (got - want).abs() <= f32::EPSILON * want.abs(),
                "{expr}: {got} vs {want}"
            );
        }
    }
}

#[test]
fn fast_db_matches_exact_log10_within_0_01_db() {
    for exp in -5..=2 {
        for k in 1..100 {
            let p = (k as f32 / 10.0) * 10.0f32.powi(exp);
            let exact = 10.0 * p.log10();
            let approx = fast_db_from_power(p);
            assert!(
                (exact - approx).abs() < 0.015,
                "p={p}: exact={exact}, approx={approx}, err={}",
                (exact - approx).abs()
            );
        }
    }
    // Positive subnormals must also stay within tolerance (no implicit-1 bit-extraction bias).
    for p in [
        f32::from_bits(1),
        f32::MIN_POSITIVE * 0.5,
        f32::MIN_POSITIVE * 0.25,
    ] {
        let exact = 10.0 * f64::from(p).log10();
        let approx = f64::from(fast_db_from_power(p));
        assert!(
            (exact - approx).abs() < 0.015,
            "subnormal p={p:e}: exact={exact}, approx={approx}, err={}",
            (exact - approx).abs()
        );
    }
    assert!(fast_db_from_power(0.0).is_nan());
    assert!(fast_db_from_power(-0.5).is_nan());
    assert!(fast_db_from_power(f32::NAN).is_nan());
}

#[test]
fn spectral_expr_aliases_case_insensitive_and_rescale() {
    for (name, expect, n, res) in [
        ("NDVI", SpectralExpr::NormalizedDiff, 2, (-1.0, 1.0)),
        ("Mndwi", SpectralExpr::NormalizedDiff, 2, (-1.0, 1.0)),
        ("ndmi", SpectralExpr::NormalizedDiff, 2, (-1.0, 1.0)),
        ("NDBI", SpectralExpr::NormalizedDiff, 2, (-1.0, 1.0)),
        ("gndvi", SpectralExpr::NormalizedDiff, 2, (-1.0, 1.0)),
        ("NDRE", SpectralExpr::NormalizedDiff, 2, (-1.0, 1.0)),
        ("rfdi", SpectralExpr::NormalizedDiff, 2, (-1.0, 1.0)),
        ("EVI2", SpectralExpr::Evi2, 2, (-0.2, 0.8)),
        ("msavi", SpectralExpr::Msavi, 2, (-0.2, 0.8)),
        ("RVI", SpectralExpr::Rvi, 2, (0.0, 2.0)),
        ("bsi", SpectralExpr::Bsi, 4, (-1.0, 1.0)),
    ] {
        let parsed = SpectralExpr::from_str_opt(name).expect(name);
        assert_eq!(parsed, expect, "{name}");
        assert_eq!(parsed.required_bands(), n, "{name}");
        assert_eq!(parsed.default_rescale(), res, "{name}");
    }
    assert!(SpectralExpr::from_str_opt("unknown_preset_name").is_none());
}

#[cfg(feature = "expr-vm")]
#[test]
fn spectral_expr_to_ops_matches_eval() {
    let samples = [
        (0.8f32, 0.2f32, 0.1f32, 0.35f32),
        (0.15, 0.45, 0.05, 0.25),
        (1.2, 0.0, 0.3, 0.4),
        (0.5, -0.3, 0.2, 0.1), // tests MSAVI negative discriminant -> NaN
    ];
    for expr in [
        SpectralExpr::Db,
        SpectralExpr::NormalizedDiff,
        SpectralExpr::Savi,
        SpectralExpr::Ratio,
        SpectralExpr::Diff,
        SpectralExpr::Evi,
        SpectralExpr::Evi2,
        SpectralExpr::Msavi,
        SpectralExpr::Rvi,
        SpectralExpr::Bsi,
    ] {
        let ops = expr.to_ops().expect("single-output spectral expr has ops");
        let n = expr.required_bands();
        let prog = pointwise(ops, n);
        for &(a, b, c, d) in &samples {
            let got = prog.eval(&[a, b, c, d][..n]);
            let want = expr.eval_slice(&[a, b, c, d][..n]);
            if want.is_nan() {
                assert!(
                    got.is_nan(),
                    "{expr:?} ({a},{b},{c},{d}): expected NaN, got {got}"
                );
            } else {
                assert!(
                    (got - want).abs() < 1e-5,
                    "{expr:?} ({a},{b},{c},{d}): to_ops={got} vs eval={want}"
                );
            }
        }
    }
    assert!(SpectralExpr::SarRgb.to_ops().is_none());
}

#[test]
fn eval_slice_short_input_returns_nan_without_panicking() {
    for expr in [
        SpectralExpr::Db,
        SpectralExpr::NormalizedDiff,
        SpectralExpr::Savi,
        SpectralExpr::Ratio,
        SpectralExpr::Diff,
        SpectralExpr::Evi,
        SpectralExpr::Evi2,
        SpectralExpr::Msavi,
        SpectralExpr::Rvi,
        SpectralExpr::Bsi,
    ] {
        let req = expr.required_bands();
        for len in 0..req {
            let short = vec![0.5f32; len];
            assert!(
                expr.eval_slice(&short).is_nan(),
                "{expr:?} with len {len} (< {req}) must return NaN"
            );
        }
    }
}

#[cfg(feature = "expr-vm")]
#[test]
fn spectral_expr_signed_boundary_and_nan_mask_parity() {
    use crate::expr_vm::DIV_EPSILON;

    let check_parity = |expr: SpectralExpr, bands: &[f32], expect_nan: bool| {
        let ops = expr.to_ops().expect("single-output spectral expr has ops");
        let n = expr.required_bands();
        let prog = pointwise(ops, n);
        let scalar = expr.eval_slice(bands);
        let vm = prog.eval(bands);
        let rows: Vec<[f32; 1]> = bands.iter().map(|&v| [v]).collect();
        let mut row_out = [0.0f32; 1];
        prog.eval_row::<1>(&rows, &mut crate::expr_vm::RowScratch::new(), &mut row_out);
        let row = row_out[0];
        if expect_nan {
            assert!(
                scalar.is_nan(),
                "{expr:?}({bands:?}): scalar expected NaN, got {scalar}"
            );
            assert!(
                vm.is_nan(),
                "{expr:?}({bands:?}): vm expected NaN, got {vm}"
            );
            assert!(
                row.is_nan(),
                "{expr:?}({bands:?}): row expected NaN, got {row}"
            );
        } else {
            assert!(
                scalar.is_finite(),
                "{expr:?}({bands:?}): scalar expected finite, got {scalar}"
            );
            assert!(
                vm.is_finite(),
                "{expr:?}({bands:?}): vm expected finite, got {vm}"
            );
            assert!(
                row.is_finite(),
                "{expr:?}({bands:?}): row expected finite, got {row}"
            );
            let rel = (scalar - vm).abs() / scalar.abs().max(1.0);
            assert!(
                rel < 1e-5,
                "{expr:?}({bands:?}): scalar={scalar} vs vm={vm} (rel={rel})"
            );
            let rel_row = (scalar - row).abs() / scalar.abs().max(1.0);
            assert!(
                rel_row < 1e-5,
                "{expr:?}({bands:?}): scalar={scalar} vs row={row} (rel={rel_row})"
            );
        }
    };

    // Exact f32 ULP boundary around `DIV_EPSILON`: strictly `< DIV_EPSILON` -> NaN, `>= DIV_EPSILON` -> finite.
    let eps_below = f32::from_bits(DIV_EPSILON.to_bits() - 1);
    let eps_above = f32::from_bits(DIV_EPSILON.to_bits() + 1);
    for d in [eps_below, -eps_below] {
        check_parity(SpectralExpr::Ratio, &[1.0, d], true);
    }
    for d in [DIV_EPSILON, -DIV_EPSILON, eps_above, -eps_above] {
        check_parity(SpectralExpr::Ratio, &[1.0, d], false);
    }

    // Signed denominator in `1e-12 <= |d| < 1e-6`: must be finite and agree with `expr_vm`.
    // (Previously `bandmath.rs` used `1e-6`, returning NaN here while `expr_vm`/WGSL returned finite.)
    for d in [1e-9_f32, -1e-9_f32, 1e-7_f32, -1e-7_f32] {
        // Ratio: b = d
        check_parity(SpectralExpr::Ratio, &[1.0, d], false);
        // NormalizedDiff: a + b = d (choose a = 1e-3, b = d - 1e-3 is inaccurate in f32;
        // use a = d, b = 0.0 so a + b == d exactly!)
        check_parity(SpectralExpr::NormalizedDiff, &[d, 0.0], false);
        check_parity(SpectralExpr::Rvi, &[0.0, d], false);
        // Savi: a + b + 0.5 = d -> a = -0.5, b = d (exact for |d| = 1e-7; for |d| = 1e-9 check d = -0.5 + a + b)
        if d.abs() >= 1e-7 {
            check_parity(SpectralExpr::Savi, &[-0.5, d], false);
            check_parity(SpectralExpr::Evi2, &[-1.0 + d, 0.0], false);
            check_parity(SpectralExpr::Evi, &[-1.0 + d, 0.0, 0.0], false);
        }
        // Bsi: (swir + red) + (nir + blue) = d
        check_parity(SpectralExpr::Bsi, &[d, 0.0, 0.0, 0.0], false);
    }

    // Signed denominator with `|d| < 1e-12`: must return NaN in both scalar and `expr_vm`.
    for d in [0.0_f32, 1e-13_f32, -1e-13_f32] {
        check_parity(SpectralExpr::Ratio, &[1.0, d], true);
        check_parity(SpectralExpr::NormalizedDiff, &[d, 0.0], true);
        check_parity(SpectralExpr::Rvi, &[0.0, d], true);
        check_parity(SpectralExpr::Bsi, &[d, 0.0, 0.0, 0.0], true);
    }
    check_parity(SpectralExpr::Savi, &[-0.5, 0.0], true);
    check_parity(SpectralExpr::Evi2, &[-1.0, 0.0], true);
    check_parity(SpectralExpr::Evi, &[-1.0, 0.0, 0.0], true);

    // NaN-mask propagation in every band position.
    check_parity(SpectralExpr::NormalizedDiff, &[f32::NAN, 0.5], true);
    check_parity(SpectralExpr::NormalizedDiff, &[0.5, f32::NAN], true);
    check_parity(SpectralExpr::Ratio, &[f32::NAN, 1.0], true);
    check_parity(SpectralExpr::Ratio, &[1.0, f32::NAN], true);
    check_parity(SpectralExpr::Savi, &[f32::NAN, 0.5], true);
    check_parity(SpectralExpr::Evi2, &[0.5, f32::NAN], true);
    check_parity(SpectralExpr::Rvi, &[f32::NAN, 0.5], true);
    check_parity(SpectralExpr::Evi, &[0.5, 0.2, f32::NAN], true);
    check_parity(SpectralExpr::Bsi, &[0.5, 0.2, 0.1, f32::NAN], true);
}
