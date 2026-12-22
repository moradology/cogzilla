use super::*;
#[cfg(feature = "expr-vm")]
use crate::ExprProgram;

#[cfg(feature = "expr-vm")]
fn eval(expr: &str, values: &[f32]) -> f32 {
    ExprProgram::compile_with_limit(expr, 1024)
        .unwrap()
        .eval(values)
}

#[cfg(feature = "expr-vm")]
#[test]
fn cast_ceil_and_floor_wrap_into_uint8_as_astype_does() {
    use SampleType as T;
    let float = |alg: &str, v: f32| eval(&integer_band(alg, 1, None, None).0, &[v]);
    assert_eq!(float("cast", 300.0), 44.0);
    assert_eq!(float("cast", -1.0), 255.0);
    assert_eq!(float("cast", -300.7), 212.0);
    assert_eq!(float("cast", 255.9), 255.0);
    assert_eq!(float("ceil", 255.2), 0.0);
    assert_eq!(float("floor", -0.5), 255.0);
    assert!(float("cast", f32::NAN).is_nan());
    // Whole numbers need no rounding, and those that fit need no wrapping either.
    assert_eq!(integer_band("cast", 2, Some(T::Uint16), None).0, "b2 % 256");
    assert_eq!(
        integer_band("ceil", 1, Some(T::Uint8), None),
        ("b1".to_string(), Some((0.0, 255.0)))
    );
    assert_eq!(
        eval(&integer_band("floor", 1, Some(T::Int16), None).0, &[-1.0]),
        255.0
    );
    let int16 = integer_band("cast", 1, None, Some("int16"));
    assert_eq!(int16.1, Some((-32768.0, 32767.0)));
    assert_eq!(eval(&int16.0, &[40_000.0]), -25_536.0);
    assert_eq!(eval(&int16.0, &[-2.5]), -2.0);
    assert_eq!(
        integer_band("cast", 1, Some(T::Int16), Some("int32")).0,
        "b1"
    );
    assert_eq!(
        integer_band("cast", 1, None, Some("float32")),
        ("b1".to_string(), None)
    );
}

#[cfg(feature = "expr-vm")]
#[test]
fn signed_unsigned_32_bit_casts_wrap_in_f64() {
    assert_eq!(
        eval(&integer_band("cast", 1, None, Some("int32")).0, &[-1.5]),
        -1.0
    );
    for (src, dst, value, expected) in [
        (SampleType::Int32, "uint32", -1.0, 4294967295.0),
        (SampleType::Uint32, "int32", 4294967295.0, -1.0),
    ] {
        let expr = integer_band("cast", 1, Some(src), Some(dst)).0;
        let program = cogzilla_kernel::point_expr::NumexprProgram::compile(&expr, 1).unwrap();
        assert_eq!(crate::shims::point_eval(&program, 0, &[value]), expected);
    }
}

#[cfg(feature = "expr-vm")]
#[test]
fn std_and_var_spread_over_a_sample() {
    let var = band_math("var", &[1, 2, 3], None, None, 127.0).unwrap();
    let std = band_math("std", &[1, 2, 3], None, None, 127.0).unwrap();
    // numpy.var([1, 2, 6], ddof=1) == 7.0
    assert!((eval(&var, &[1.0, 2.0, 6.0]) - 7.0).abs() < 1e-5);
    assert!((eval(&std, &[1.0, 2.0, 6.0]) - 7.0f32.sqrt()).abs() < 1e-5);
    assert!(eval(&var, &[1.0, f32::NAN, 6.0]).is_nan());
}

#[cfg(feature = "expr-vm")]
#[test]
fn grayscale_truncates_whole_numbers_back() {
    use SampleType as T;
    let gray = |whole| band_math("grayscale", &[1, 2, 3], whole, None, 127.0).unwrap();
    // 100*0.299 + 200*0.587 + 50*0.114 == 153.0 exactly; 101 makes 153.299.
    assert_eq!(eval(&gray(Some(T::Uint8)), &[100.0, 200.0, 50.0]), 153.0);
    assert_eq!(eval(&gray(Some(T::Uint8)), &[101.0, 200.0, 50.0]), 153.0);
    assert_eq!(
        eval(&gray(Some(T::Int16)), &[-101.0, -200.0, -50.0]),
        -153.0
    );
    assert!((eval(&gray(None), &[101.0, 200.0, 50.0]) - 153.299).abs() < 1e-3);
    // TiTiler's words for what it fails on, and one sample's spread masked.
    assert_eq!(
        band_math("grayscale", &[2], Some(T::Uint8), None, 127.0).unwrap_err(),
        "Cannot apply `grayscale` algorithm on image with 1 bands."
    );
    assert_eq!(
        band_math("bitonal", &[1, 2], None, None, 127.0).unwrap_err(),
        "Cannot apply `bitonal` algorithm on image with 2 bands."
    );
    assert!(eval(&band_math("std", &[1], None, None, 127.0).unwrap(), &[5.0]).is_nan());
    assert!(eval(&band_math("var", &[1], None, None, 127.0).unwrap(), &[5.0]).is_nan());
}

#[test]
fn other_algorithms_are_their_band_math() {
    assert_eq!(
        band_math("normalizedindex", &[1, 2], None, None, 0.0).unwrap(),
        "(b2 - b1) / (b2 + b1)"
    );
    assert!(band_math("normalizedindex", &[1], None, None, 0.0).is_err());
    assert_eq!(
        band_math("max", &[1, 2, 3], None, None, 0.0).unwrap(),
        "max(max(b1, b2), b3)"
    );
    assert_eq!(
        band_math("mean", &[1, 2], None, None, 0.0).unwrap(),
        "(b1 + b2) / 2"
    );
    assert_eq!(
        band_math("bitonal", &[1], None, None, 127.0).unwrap(),
        "where(b1 > 127, 255, 0)"
    );
    assert!(band_math("hillshade", &[1], None, None, 0.0).is_err());
    for alg in [
        "normalizedindex",
        "min",
        "max",
        "sum",
        "mean",
        "median",
        "var",
        "std",
        "grayscale",
        "bitonal",
        "cast",
        "ceil",
        "floor",
    ] {
        assert!(
            band_math(alg, &[], None, None, 0.0).is_err(),
            "{alg} must reject empty bands"
        );
    }
}

#[cfg(feature = "expr-vm")]
#[test]
fn an_algorithm_works_over_band_math_results() {
    let parts = |exprs: &[&str]| {
        exprs
            .iter()
            .map(|e| (e.to_string(), e.to_string()))
            .collect::<Vec<_>>()
    };
    let over = |alg: &str, exprs: &[&str]| {
        over_results(alg, None, None, 127.0, &parts(exprs))
            .unwrap()
            .unwrap()
            .outputs
    };
    let floor = over("floor", &["b1/2", "b1*300"]);
    assert_eq!(
        floor.iter().map(|(d, _)| d.as_str()).collect::<Vec<_>>(),
        ["b1/2", "b1*300"]
    );
    assert_eq!(eval(&floor[0].1, &[77.0]), 38.0);
    assert_eq!(eval(&floor[1].1, &[1.0]), 44.0);
    let max = over("max", &["b1/2", "b1*3"]);
    assert_eq!(max.len(), 1);
    assert_eq!(max[0].0, "max");
    assert_eq!(eval(&max[0].1, &[10.0]), 30.0);
    let ndi = over("normalizedIndex", &["b1/2", "b1"]);
    assert_eq!(ndi[0].0, "(b1 - b1/2) / (b1 + b1/2)");
    assert!((eval(&ndi[0].1, &[6.0]) - 1.0 / 3.0).abs() < 1e-6);
    assert!(
        over_results("hillshade", None, None, 127.0, &parts(&["b1"]))
            .unwrap()
            .is_none()
    );
    assert!(
        over_results("floor", None, None, 127.0, &[])
            .unwrap()
            .is_none()
    );
    assert!(over_results("normalizedIndex", None, None, 127.0, &parts(&["b1"])).is_err());
    assert!(
        over_results(
            "normalizedIndex",
            None,
            None,
            127.0,
            &parts(&["b1", "b2", "bogus("])
        )
        .is_err()
    );
    let gray = |typed| {
        over_results("grayscale", typed, None, 127.0, &parts(&["b1", "b2", "b3"]))
            .unwrap()
            .unwrap()
    };
    assert_eq!(
        eval(
            &gray(Some(SampleType::Uint8)).outputs[0].1,
            &[101.0, 200.0, 50.0]
        ),
        153.0
    );
    assert!(
        (eval(
            &gray(Some(SampleType::Float64)).outputs[0].1,
            &[101.0, 200.0, 50.0]
        ) - 153.299)
            .abs()
            < 1e-3
    );
    assert!((eval(&gray(None).outputs[0].1, &[101.0, 200.0, 50.0]) - 153.299).abs() < 1e-3);
    let typed = over_results(
        "normalizedIndex",
        Some(SampleType::Uint16),
        None,
        127.0,
        &parts(&["b1", "b2"]),
    )
    .unwrap()
    .unwrap();
    assert_eq!(typed.kind, Some(SampleType::Float32));
    let long = format!("b1{}", "+1".repeat(32));
    let long2 = long.replace("b1", "b2");
    let ndi = over_results(
        "normalizedIndex",
        None,
        None,
        127.0,
        &parts(&[&long, &long2]),
    )
    .unwrap()
    .unwrap();
    let program = ExprProgram::compile_with_limit(&ndi.outputs[0].1, ndi.max_ops).unwrap();
    assert!(program.ops().len() > ExprProgram::MAX_OPS);
    let many = vec!["b1"; 17];
    assert!(over_results("sum", None, None, 127.0, &parts(&many)).is_err());
    assert!(
        over_results("sum", None, None, 127.0, &parts(&many[..16]))
            .unwrap()
            .is_some()
    );
}

#[cfg(feature = "expr-vm")]
#[test]
fn rgb_luma_preserves_every_uint16_gray() {
    let expr = band_math(
        "grayscale",
        &[1, 2, 3],
        Some(SampleType::Uint16),
        None,
        127.,
    )
    .unwrap();
    let program = ExprProgram::compile(&expr).unwrap();
    let mut failures = 0;
    for v in 0..=u16::MAX {
        failures += usize::from(program.eval(&[v as f32; 3]) != v as f32);
    }
    assert_eq!(failures, 0);
    assert!(program.eval(&[1., f32::NAN, 3.]).is_nan());
}

#[cfg(feature = "expr-vm")]
#[test]
fn rgb_luma_bitonal_strict_boundaries() {
    for threshold in [127, 80] {
        let expr = band_math(
            "bitonal",
            &[1, 2, 3],
            Some(SampleType::Uint8),
            None,
            threshold as f32,
        )
        .unwrap();
        let program = ExprProgram::compile(&expr).unwrap();
        let mut counts = [0; 3];
        let mut failures = 0;
        for r in 0..=255 {
            for g in 0..=255 {
                for delta in -1..=1 {
                    let blue = threshold * 1000 + delta - 299 * r - 587 * g;
                    if !(0..=114 * 255).contains(&blue) || blue % 114 != 0 {
                        continue;
                    }
                    counts[(delta + 1) as usize] += 1;
                    let pixel = [r as f32, g as f32, (blue / 114) as f32];
                    failures +=
                        usize::from(program.eval(&pixel) != if delta > 0 { 255. } else { 0. });
                }
            }
        }
        if threshold == 127 {
            assert_eq!(counts[1], 111);
        }
        assert!(counts.iter().all(|&n| n > 0));
        assert_eq!(failures, 0);
    }
}

#[cfg(feature = "expr-vm")]
#[test]
fn rgb_luma_signed_float_and_nodata() {
    use SampleType as T;
    for dtype in [T::Uint8, T::Uint16, T::Int16, T::Float32] {
        let whole = whole_numbers(dtype, false);
        let gray = band_math("grayscale", &[1, 2, 3], whole, None, 127.).unwrap();
        let bit = band_math("bitonal", &[1, 2, 3], whole, None, 127.).unwrap();
        assert!(eval(&gray, &[1., f32::NAN, 3.]).is_nan());
        assert!(eval(&bit, &[1., f32::NAN, 3.]).is_nan());
        assert_eq!(eval(&bit, &[15., 179., 153.]), 0.);
        match dtype {
            T::Int16 => {
                assert_eq!(eval(&gray, &[-32768.; 3]), -32768.);
                assert_eq!(eval(&gray, &[-1001., 100., 100.]), -229.);
            }
            T::Uint16 => assert_eq!(eval(&gray, &[65535., 65535., 65534.]), 65534.),
            T::Float32 => {
                assert_eq!(eval(&gray, &[127.5; 3]), 127.5);
                assert!(eval(&gray, &[1e38; 3]).is_finite());
            }
            _ => {}
        }
    }
}

#[cfg(feature = "expr-vm")]
#[test]
fn rgb_luma_unsigned_boundaries() {
    for dtype in [SampleType::Uint16, SampleType::Uint32] {
        let compile = |alg| {
            let expr = band_math(alg, &[1, 2, 3], Some(dtype), None, 28595.).unwrap();
            ExprProgram::compile(&expr).unwrap()
        };
        let gray = compile("grayscale");
        let bit = compile("bitonal");
        // Weighted numerators one unit below, at and above 28_595_000.
        for (pixel, expected, binary) in [
            ([28586., 28599., 28598.], 28594., 0.),
            ([28595.; 3], 28595., 0.),
            ([28604., 28591., 28592.], 28595., 255.),
        ] {
            assert_eq!(gray.eval(&pixel), expected);
            assert_eq!(bit.eval(&pixel), binary);
        }
    }
}

#[cfg(feature = "expr-vm")]
#[test]
fn rgb_luma_signed_composition_budget() {
    let parts = [1, 2, 3].map(|n| (format!("b{n}"), format!("b{n}{}", "+1".repeat(16))));
    let ops: usize = parts
        .iter()
        .map(|(_, expr)| ExprProgram::compile(expr).unwrap().op_count())
        .sum();
    for dtype in [SampleType::Int16, SampleType::Int32] {
        let composed = over_results("grayscale", Some(dtype), None, 127., &parts)
            .unwrap()
            .unwrap();
        assert_eq!(composed.max_ops, 5 * ops + 96);
        let program =
            ExprProgram::compile_with_limit(&composed.outputs[0].1, composed.max_ops).unwrap();
        assert!(program.op_count() > 2 * ops + 64);
        assert!(!program.contains_where());
        assert!(!program.observes_nan());
        let expr = band_math("grayscale", &[1, 2, 3], Some(dtype), None, 127.).unwrap();
        let gray = ExprProgram::compile(&expr).unwrap();
        for pixel in [
            [17504, 17517, 17516],
            [-17400, -17413, -17412],
            [-1001, 100, 100],
            [-32768; 3],
            [32767; 3],
            [-9, 4, 3],
            [9, -4, -3],
            [-32768, 32767, -1],
            [-28595; 3],
        ] {
            let [r, g, b] = pixel;
            let expected = (299 * r + 587 * g + 114 * b) / 1000;
            assert_eq!(
                gray.eval(&pixel.map(|v| v as f32)),
                expected as f32,
                "{pixel:?}"
            );
        }
    }
}
