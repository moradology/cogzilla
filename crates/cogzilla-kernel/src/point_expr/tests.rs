use super::*;

fn run(expr: &str, values: &[Option<f64>]) -> Result<(Vec<Option<f64>>, Vec<String>), String> {
    let names: Vec<String> = ["red_b1", "nir_b1", "blue_b1"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    apply(expr, values, &names[..values.len().min(3)])
}

#[test]
fn large_modulo_and_arithmetic_nan_comparisons() {
    assert_eq!(run("b1%3", &[Some(1e16)]).unwrap().0, [Some(1.0)]);
    let expr = "where(sqrt(b1)>0,7,9);sqrt(b1)!=0";
    assert_eq!(run(expr, &[Some(-1.0)]).unwrap().0, [Some(9.0), Some(1.0)]);
    assert_eq!(run(expr, &[None]).unwrap().0, [None, None]);
    assert_eq!(run("where(b1>0,7,b2)", &[Some(1.0), None]).unwrap().0, [Some(7.0)]);
}

#[test]
fn band_math_matches_titiler() {
    // Values and descriptions titiler-pgstac returned for red=1060, nir=2386.
    let v = [Some(1060.0), Some(2386.0)];
    let (out, names) = run("(b2-b1)/(b2+b1)", &v).unwrap();
    assert_eq!(out, [Some(0.3847939640162507)]);
    assert_eq!(names, ["(nir_b1-red_b1)/(nir_b1+red_b1)"]);
    let (out, names) = run("b1+b2;b2-b1", &v).unwrap();
    assert_eq!(out, [Some(3446.0), Some(1326.0)]);
    assert_eq!(names, ["red_b1+nir_b1", "nir_b1-red_b1"]);
    assert_eq!(run("b1*2", &v).unwrap().0, [Some(2120.0)]);
}

#[test]
fn whole_numbers_as_numexpr_types_them() {
    // Read from numexpr itself, over uint16 bands.
    let kind = |e: &str| Program::parse(e, 2).unwrap().kind();
    for e in [
        "b1*2",
        "b1+b2;b2-b1",
        "-b1",
        "b1%3",
        "b1//2",
        "b1**2",
        "where(b1>5,b1,0)",
        "where(b1>1.5,b1,0)",
        "b1&3",
        "b1>5;b1*2",
    ] {
        assert_eq!(kind(e), Kind::Whole, "{e}");
    }
    for e in [
        "b1/1",
        "abs(b1)",
        "b1*2.0",
        "b1*1e1",
        ".5*b1",
        "minimum(b1,b2)",
        "b1*2;b1/2",
        "where(b1>5,b1,0.5)",
    ] {
        assert_eq!(kind(e), Kind::Double, "{e}");
    }
    for e in ["b1>5", "(b1>5)&(b2<3)", "~(b1>5);b2==1"] {
        assert_eq!(kind(e), Kind::Bool, "{e}");
    }
}

#[test]
fn precedence_functions_and_numbers() {
    let v = [Some(2.0), Some(3.0), Some(4.0)];
    let one = |e: &str| run(e, &v).unwrap().0[0].unwrap();
    assert_eq!(one("b1 + b2 * b3"), 14.0);
    assert_eq!(one("-b1 ** 2"), -4.0);
    assert_eq!(one("b1 ** b2 ** 2"), 512.0);
    assert_eq!(one("(b1 + b2) * -b3"), -20.0);
    assert_eq!(one("sqrt(b3) + abs(-b1) + 1e1 + .5"), 14.5);
    assert_eq!(one("b3 % b2"), 1.0);
    // As numexpr: the sign of the divisor.
    assert_eq!(one("(-b2) % b3"), 1.0);
    assert_eq!(one("b2 % (-b3)"), -1.0);
    // b10 is not b1 followed by a zero.
    assert_eq!(run("b10", &v).unwrap_err(), "Invalid band/asset name 'b10'");
}

#[test]
fn numexpr_beyond_arithmetic() {
    // Values titiler-pgstac returned for a pixel of 77, 81 (visual_b1, visual_b2).
    let v = [Some(77.0), Some(81.0)];
    let one = |e: &str| run(e, &v).unwrap().0[0].unwrap();
    assert_eq!(one("b1>=b2"), 0.0);
    assert_eq!(one("b1!=b2"), 1.0);
    assert_eq!(one("~(b1>100)"), 1.0);
    assert_eq!(one("(b1>1)&(b2<9000)"), 1.0);
    assert_eq!(one("b1//7"), 11.0);
    assert_eq!(one("round(b1/7)"), 11.0);
    assert_eq!(one("log1p(b1)"), 4.356708826689592);
    assert_eq!(one("where(b1>b2,b1,b2)"), 81.0);
    assert_eq!(one("arctan2(b1,b2)"), 0.7600871142546);
    assert_eq!(one("minimum(b1,b2)"), 77.0);
    assert_eq!(one("fmod(b1,7)"), 0.0);
    assert_eq!(one("B1+B2"), 158.0);
    assert_eq!(one("ones_like(b1)"), 1.0);
    // Bits over whole numbers, as numexpr's integers.
    assert_eq!(one("b1&b2"), f64::from(77 & 81));
    assert_eq!(one("b1|b2"), f64::from(77 | 81));
    assert_eq!(one("~b1"), -78.0);
    // numpy rounds a half to the even neighbour.
    assert_eq!(one("round(2.5)+b1*0"), 2.0);
    // A comparison binds looser than `|`, so this is `b1 > (100|b2) > 5`: a chain, which
    // numexpr fails on too.
    assert!(run("b1>100|b2>5", &v).is_err());
    assert!(run("b1<b2<3", &v).is_err());
    assert_eq!(one("(b1>100)|(b2>5)"), 1.0);
    assert!(run("where(b1,b2)", &v).unwrap_err().contains("takes 3 arguments"));
    assert!(run("minimum(b1)", &v).unwrap_err().contains("takes 2 arguments"));
    assert!(run("f(b1,b2,b1,b2)", &v).unwrap_err().contains("at most three"));
    // Bit shifts over whole numbers (`<<` and `>>`), with precedence between `&` and `+`.
    assert_eq!(one("b1<<2"), f64::from(77 << 2));
    assert_eq!(one("b1>>2"), f64::from(77 >> 2));
    assert_eq!(one("b1<<0"), 77.0);
    assert_eq!(one("b1<<2>>1"), f64::from((77 << 2) >> 1));
    assert_eq!(one("1+2<<1"), 6.0);
    assert_eq!(one("b1&(3<<2)"), f64::from(77 & (3 << 2)));
    assert_eq!(one("b1&3<<2"), f64::from(77 & (3 << 2)));
    assert_eq!(one("b1<<1<1000"), 1.0);
    assert_eq!(one("b1<1<<7"), 1.0);
    assert_eq!(one("b1<<1<=154"), 1.0);
    assert_eq!(one("~(b1<<1)"), f64::from(!(77 << 1)));
    assert_eq!(one("(b1>0)<<1"), 2.0);
    assert_eq!(one("b1<<64"), 0.0);
    assert_eq!(one("b1>>64"), 0.0);
    assert_eq!(one("(-b1)>>64"), -1.0);
    // Negative / fractional shift count produces NaN -> 0.0 via nan_to_num when all bands are present.
    assert_eq!(one("b1<<(-1)"), 0.0);
    assert_eq!(one("b1<<1.5"), 0.0);
    assert!(Program::parse("b1<<2", 2).unwrap().kind() == Kind::Whole);
    assert_eq!(Program::parse("(b1>0)<<1", 2).unwrap().kind(), Kind::Whole);
    assert!(!Program::parse("b1<<2", 2).unwrap().plain());
    // Functional bitwise aliases, bit(x, k), and in(x, v1..v16) QA helpers.
    let qa = [Some(21824.0), Some(21832.0), Some(9.0)];
    let one_qa =
        |e: &str| apply(e, &qa, &["qa".into(), "qa2".into(), "scl".into()]).unwrap().0[0];
    assert_eq!(one_qa("bitand(b1, 24) == 0"), Some(1.0));
    assert_eq!(one_qa("bitand(b2, 24) == 0"), Some(0.0));
    assert_eq!(one_qa("bitor(8, 4)"), Some(12.0));
    assert_eq!(one_qa("xor(10, 12)"), Some(6.0));
    assert_eq!(one_qa("bitxor(b1, b2)"), Some(f64::from(21824 ^ 21832)));
    assert_eq!(one_qa("bitnot(8)"), Some(-9.0));
    assert_eq!(one_qa("shl(3, 4)"), Some(48.0));
    assert_eq!(one_qa("shr(b1, 8) & 3"), Some(1.0));
    assert_eq!(one_qa("~bit(b1, 3)"), Some(1.0));
    assert_eq!(one_qa("~bit(b2, 3)"), Some(0.0));
    assert_eq!(one_qa("in(b3, 1, 2, 3, 8, 9, 10)"), Some(1.0));
    assert_eq!(one_qa("~in(b3, 3, 8, 9, 10)"), Some(0.0));
    assert_eq!(
        one_qa("in(b3, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17)"),
        Some(0.0)
    );
    assert_eq!(Program::parse("bit(b1, 3)", 2).unwrap().kind(), Kind::Bool);
    assert_eq!(
        Program::parse("in(b1, 3, 8, 9)", 2).unwrap().kind(),
        Kind::Bool
    );
    assert_eq!(
        Program::parse("bitand(b1, 24)", 2).unwrap().kind(),
        Kind::Whole
    );
    assert_eq!(
        Program::parse("bitnot(b1)", 2).unwrap().kind(),
        Kind::Whole
    );
    // A band with no value is no value through all of it.
    assert_eq!(
        run("where(b1>0,1,0);~(b1>0)", &[None, Some(1.0)]).unwrap().0,
        [None, None]
    );
    // Who reads what: plain arithmetic, or more.
    assert!(Program::parse("(b2-b1)/(b2+b1)*sqrt(b1)", 2).unwrap().plain());
    for e in [
        "b1>1",
        "b1//2",
        "~b1",
        "where(b1>1,b1,0)",
        "log1p(b1)",
        "b1&b2",
        "minimum(b1,b2)",
    ] {
        assert!(!Program::parse(e, 2).unwrap().plain(), "{e}");
    }
    assert_eq!(run("B1+b2", &v).unwrap().1, ["red_b1+nir_b1"]);
}

#[test]
fn empty_bands_and_bad_input() {
    // A band with no value empties the results that use it, and only those.
    let (out, _) = run("b1+b2;b2*2", &[None, Some(3.0)]).unwrap();
    assert_eq!(out, [None, Some(6.0)]);
    // Arithmetic with no answer is a number all the same, as numpy's nan_to_num makes it.
    assert_eq!(run("b1/b2", &[Some(1.0), Some(0.0)]).unwrap().0, [Some(f64::MAX)]);
    assert_eq!(
        run("-b1/b2;b2/b2;sqrt(b2-b1)", &[Some(1.0), Some(0.0)])
            .unwrap()
            .0,
        [Some(f64::MIN), Some(0.0), Some(0.0)]
    );
    // Not where a band it reads has no value, whatever the other bands hold.
    assert_eq!(
        run("b1/b2;b3/b3", &[None, Some(0.0), Some(0.0)]).unwrap().0,
        [None, Some(0.0)]
    );
    assert_eq!(
        run("nir-red", &[Some(1.0)]).unwrap_err(),
        "Invalid band/asset name 'nir'"
    );
    assert!(run("b1 +", &[Some(1.0)]).is_err());
    assert!(run("(b1", &[Some(1.0)]).is_err());
    assert!(run("b1 b1", &[Some(1.0)]).is_err());
    assert!(run("where(b1)", &[Some(1.0)]).is_err());
    assert!(run(";", &[Some(1.0)]).is_err());
}

#[test]
fn round_uses_ties_to_even() {
    for (input, expected) in [
        (-2.5, -2.0),
        (-1.5, -2.0),
        (0.5, 0.0),
        (1.5, 2.0),
        (2.5, 2.0),
    ] {
        let (out, _) = run("round(b1)", &[Some(input)]).unwrap();
        assert_eq!(
            out,
            vec![Some(expected)],
            "point_expr round({input}) expected {expected}"
        );
    }
}

#[test]
fn logical_not_over_predicates_and_boolean_where() {
    // Issue #1184: `~` over isnan/isfinite/isinf and boolean where() must be logical NOT,
    // matching the tile VM instead of returning bitwise integer NOT (!1 = -2, !0 = -1).
    let valid = [Some(5.0), Some(2.0)];
    let one_valid = |e: &str| run(e, &valid).unwrap().0[0];
    assert_eq!(one_valid("where(~isfinite(b1),0,b1)"), Some(5.0));
    assert_eq!(one_valid("~isnan(b1)"), Some(1.0));
    assert_eq!(one_valid("~(b1>3)"), Some(0.0));
    assert_eq!(one_valid("~isfinite(b1)"), Some(0.0));
    assert_eq!(one_valid("~isinf(b1)"), Some(1.0));
    assert_eq!(one_valid("~~isfinite(b1)"), Some(1.0));
    assert_eq!(one_valid("~(isnan(b1)|isinf(b1))"), Some(1.0));
    assert_eq!(one_valid("~(isfinite(b1)&(b1>3))"), Some(0.0));
    assert_eq!(one_valid("~where(b1>3,isfinite(b2),isnan(b2))"), Some(0.0));
    assert_eq!(one_valid("~where(b1>10,isfinite(b2),isnan(b2))"), Some(1.0));
    // Numeric `where` remains bitwise NOT.
    assert_eq!(one_valid("~where(b1>3,b1,b2)"), Some(-6.0));
    assert_eq!(one_valid("~where(b1>3,isfinite(b2),0)"), Some(-2.0));

    // NaN (missing) band: predicates still return finite 0/1 and `~` inverts logically.
    let missing = [None, Some(2.0)];
    let one_missing = |e: &str| run(e, &missing).unwrap().0[0];
    assert_eq!(one_missing("where(~isfinite(b1),0,b1)"), Some(0.0));
    assert_eq!(one_missing("~isnan(b1)"), Some(0.0));
    assert_eq!(one_missing("~isfinite(b1)"), Some(1.0));
    assert_eq!(one_missing("~isinf(b1)"), Some(1.0));

    // Non-finite (+/-inf) band evaluated directly via Program::eval.
    let prog = Program::parse("~isfinite(b1);~isnan(b1);~isinf(b1);where(~isfinite(b1),0,b1)", 1)
        .unwrap();
    assert_eq!(prog.eval(0, &[f64::INFINITY]), 1.0);
    assert_eq!(prog.eval(1, &[f64::INFINITY]), 1.0);
    assert_eq!(prog.eval(2, &[f64::INFINITY]), 0.0);
    assert_eq!(prog.eval(3, &[f64::NEG_INFINITY]), 0.0);

    // Predicates and boolean `where` have Kind::Bool.
    for e in [
        "isfinite(b1)",
        "isnan(b1)",
        "isinf(b1)",
        "~isnan(b1)",
        "~isfinite(b1)",
        "~isinf(b1)",
        "where(b1>0,isfinite(b1),isnan(b2))",
        "~where(b1>0,isfinite(b1),isnan(b2))",
    ] {
        assert_eq!(Program::parse(e, 2).unwrap().kind(), Kind::Bool, "{e}");
    }
}

#[test]
fn case_insensitive_functions_preserve_sources_and_describe() {
    let v = [Some(16.0), Some(81.0)];
    let (out, names) = run("sQrT(B1);MINIMUM(b1, b2);WhErE(B1 < B2, B1, B2)", &v).unwrap();
    assert_eq!(out, [Some(4.0), Some(16.0), Some(16.0)]);
    assert_eq!(
        names,
        [
            "sQrT(red_b1)",
            "MINIMUM(red_b1, nir_b1)",
            "WhErE(red_b1 < nir_b1, red_b1, nir_b1)",
        ]
    );

    let prog = Program::parse("sQrT(B1);MINIMUM(b1, b2)", 2).unwrap();
    let srcs: Vec<&str> = prog.sources().collect();
    assert_eq!(srcs, ["sQrT(B1)", "MINIMUM(b1, b2)"]);
    assert_eq!(prog.kind(), Kind::Double);

    // Mixed-case predicates and logical NOT resolve identically to lowercase.
    assert_eq!(run("~ISNAN(B1);ISFINITE(b1)", &v).unwrap().0, [Some(1.0), Some(1.0)]);
    assert_eq!(Program::parse("~ISNAN(B1)", 2).unwrap().kind(), Kind::Bool);

    // Mixed-case spatial operators are still rejected with the spatial diagnostic.
    assert!(
        run("FOCAL_MAX(b1, 2)", &v)
            .unwrap_err()
            .contains("spatial operator")
    );
    assert!(
        run("Grad(B1)", &v)
            .unwrap_err()
            .contains("spatial operator")
    );
}
