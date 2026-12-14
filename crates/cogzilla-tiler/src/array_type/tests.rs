use super::*;

#[test]
fn stacked_bands_take_the_type_that_holds_them_all() {
    use SampleType as T;
    for (a, b, both) in [
        (T::Uint8, T::Uint16, T::Uint16),
        (T::Uint16, T::Int16, T::Int32),
        (T::Uint8, T::Int8, T::Int16),
        (T::Uint8, T::Int16, T::Int16),
        (T::Uint8, T::Int32, T::Int32),
        (T::Int8, T::Int16, T::Int16),
        (T::Uint16, T::Float32, T::Float32),
        (T::Uint32, T::Float32, T::Float64),
        (T::Float32, T::Float64, T::Float64),
        (T::Uint32, T::Int32, T::Int64),
        (T::Uint64, T::Int32, T::Float64),
        (T::Uint8, T::Uint8, T::Uint8),
        (T::Uint16, T::Uint32, T::Uint32),
    ] {
        assert_eq!(wider_type(a, b), both, "{a:?} with {b:?}");
        assert_eq!(wider_type(b, a), both, "{b:?} with {a:?}");
    }
}

#[test]
fn band_math_keeps_whole_numbers_whole_until_it_divides() {
    use SampleType as T;
    let kind = |e: &str, read| band_math_type(std::iter::once(&e.to_string()), read);
    assert_eq!(kind("b1*2", T::Uint16), T::Int32);
    assert_eq!(kind("b1+b2", T::Int16), T::Int32);
    assert_eq!(kind("b1+b2", T::Float16), T::Float32);
    assert_eq!(kind("b1*2", T::Int64), T::Int64);
    assert_eq!(kind("b1/2", T::Uint16), T::Float64);
    assert_eq!(kind("b1*0.5", T::Uint8), T::Float64);
    assert_eq!(kind("sqrt(b1)", T::Uint8), T::Float64);
    assert_eq!(kind("b1/2", T::Float32), T::Float32);
    assert_eq!(kind("b1*0.5", T::Float32), T::Float64);
    assert_eq!(
        kind("minimum(b1,b2)+maximum(b2,b3)", T::Float32),
        T::Float64
    );
    assert_eq!(kind("b1*2", T::Int32), T::Float64);
    assert_eq!(kind("b1**-1", T::Uint16), T::Float64);
    assert_eq!(kind("b1^-1", T::Uint8), T::Float64);
    assert_eq!(kind("b1**3", T::Uint16), T::Float64);
    assert_eq!(kind("b1**-1", T::Float32), T::Float32);
    assert_eq!(kind("(b1**0.5)+(b2**1.5)", T::Float32), T::Float32);
    assert_eq!(kind("(b1**0.5)+0.1", T::Float32), T::Float64);
    assert_eq!(kind("b1**0.5", T::Uint8), T::Float64);
    for read in [T::Uint8, T::Uint16, T::Int16, T::Float32, T::Float64] {
        assert_eq!(
            kind("where((b1>0.1)&(b2<0.3),1,0)", read),
            T::Int32,
            "{read:?}"
        );
    }
    assert_eq!(
        kind("where((b1>0.25)|(b3>0.25),b1,b2)", T::Float32),
        T::Float32
    );
    assert_eq!(kind("where((b1>0.25)|(b3>0.25),b1,b2)", T::Uint8), T::Int32);
    assert_eq!(kind("where(b1>0.5,b1,0)", T::Float32), T::Float32);
    assert_eq!(kind("where(b1>0.5,b1,0.5)", T::Float32), T::Float64);
    assert_eq!(kind("where(b1>0.5,1,0)+0.5", T::Float32), T::Float64);
}

#[test]
fn staged_kind_handles_mixed_types_unscale_and_algorithms() {
    use SampleType as T;
    let math = ArrayRule::Math { unscale: false };
    assert_eq!(
        math.staged_kind(&[T::Uint16, T::Float32], &[Some("b1*2".into()), None], ""),
        Some(T::Float64)
    );
    assert_eq!(
        math.staged_kind(
            &[T::Uint16, T::Uint16],
            &[Some("b1*2".into()), None],
            "b1+b2"
        ),
        Some(T::Int32)
    );
    let floor = ArrayRule::Algorithm {
        name: "floor".into(),
        cast: None,
        unscale: false,
        resampled: false,
    };
    assert_eq!(
        floor.staged_kind(&[T::Uint16, T::Uint16], &[Some("b1*2".into()), None], ""),
        Some(T::Uint8)
    );
    assert_eq!(
        floor.staged_kind(&[T::Uint16], &[Some("b1*2".into())], "b1+1"),
        Some(T::Uint8)
    );
    let max_alg = ArrayRule::Algorithm {
        name: "max".into(),
        cast: None,
        unscale: false,
        resampled: false,
    };
    assert_eq!(
        max_alg.staged_kind(&[T::Uint16], &[Some("b1/2".into())], ""),
        Some(T::Float64)
    );
    let math_unscale = ArrayRule::Math { unscale: true };
    assert_eq!(
        math_unscale.staged_kind(&[T::Uint16, T::Uint16], &[Some("b1*2".into()), None], ""),
        Some(T::Float32)
    );
}

#[test]
fn round_into_matches_storable_range_across_all_variants() {
    use SampleType as T;
    let all = [
        T::Bool,
        T::Uint1,
        T::Uint4,
        T::Uint8,
        T::Int8,
        T::Uint12,
        T::Uint16,
        T::Int16,
        T::Uint32,
        T::Int32,
        T::Uint64,
        T::Int64,
        T::Float16,
        T::Float32,
        T::Float64,
    ];
    for kind in all {
        let f = round_into(kind);
        match (kind, kind.storable_range()) {
            (T::Uint64 | T::Int64, Some(_)) | (_, None) => {
                assert_eq!(f(12.6), 13.0, "{kind:?}: round_into should round");
            }
            (_, Some((lo, hi))) => {
                assert_eq!(
                    f(lo - 100.0),
                    lo,
                    "{kind:?}: lower clamp must match storable_range"
                );
                assert_eq!(
                    f(hi + 100.0),
                    hi,
                    "{kind:?}: upper clamp must match storable_range"
                );
                assert_eq!(
                    f(lo + 0.6),
                    lo + 1.0,
                    "{kind:?}: midpoint rounds to nearest"
                );
            }
        }
    }
}

#[test]
fn selection_and_math_dtype_matrix_is_uniform_across_families() {
    use SampleType as T;
    for (expr, unscale, expected) in [
        ("b1+b2", false, T::Int32),
        ("b1+b2", true, T::Float32),
        ("b1&8", false, T::Int32),
        ("b1<<2", false, T::Int32),
        ("bitand(b1,24)", false, T::Int32),
        ("xor(b1,b2)", false, T::Int32),
        ("bit(b1,3)", false, T::Int32),
        ("in(b1,3,8,9)", false, T::Int32),
        ("b1/b2", false, T::Float64),
        ("b1/b2", true, T::Float32),
        ("b1*0.5", false, T::Float64),
        ("b1*0.5", true, T::Float64),
    ] {
        assert_eq!(
            ArrayRule::Math { unscale }.kind(&[T::Uint16], Some(expr)),
            Some(expected),
            "Math ({expr}, unscale={unscale})"
        );
        assert_eq!(
            ArrayRule::Selection {
                unscale,
                selection: Selection::First,
                index: false
            }
            .kind(&[T::Uint16], Some(expr)),
            Some(expected),
            "Selection::First ({expr}, unscale={unscale})"
        );
    }

    assert_eq!(
        ArrayRule::Selection {
            unscale: false,
            selection: Selection::Stdev,
            index: false
        }
        .kind(&[T::Uint16], Some("b1+b2")),
        Some(T::Float64)
    );
    assert_eq!(
        ArrayRule::Selection {
            unscale: false,
            selection: Selection::Iqr,
            index: false
        }
        .kind(&[T::Uint16], None),
        Some(T::Float64)
    );
    assert_eq!(
        ArrayRule::Selection {
            unscale: false,
            selection: Selection::Percentile(25),
            index: false,
        }
        .kind(&[T::Uint16], None),
        Some(T::Uint16)
    );
    assert_eq!(
        ArrayRule::Selection {
            unscale: true,
            selection: Selection::Percentile(25),
            index: false,
        }
        .kind(&[T::Uint16], None),
        Some(T::Float32)
    );
    assert_eq!(
        ArrayRule::Selection {
            unscale: true,
            selection: Selection::Count,
            index: true
        }
        .kind(&[T::Float32], Some("b1/b2")),
        Some(T::Uint8)
    );
    assert_eq!(
        ArrayRule::Selection {
            unscale: false,
            selection: Selection::First,
            index: true
        }
        .kind(&[T::Uint16], None),
        Some(T::Float32)
    );
    assert_eq!(
        ArrayRule::Selection {
            unscale: false,
            selection: Selection::First,
            index: false
        }
        .kind(&[T::Uint16], None),
        Some(T::Uint16)
    );
    assert_eq!(
        ArrayRule::Selection {
            unscale: true,
            selection: Selection::First,
            index: false
        }
        .kind(&[T::Uint16], None),
        Some(T::Float32)
    );
}

#[test]
fn dtype_rule_is_associative_commutative_and_preserves_intended_types() {
    use SampleType as T;

    // Every permutation and partition of [Uint16, Int16, Float32] must resolve to Float32
    // (both 16-bit integers fit losslessly in Float32; pairwise folding wrongly produced Float64
    // by promoting Uint16+Int16 -> Int32 first).
    let perms = [
        [T::Uint16, T::Int16, T::Float32],
        [T::Uint16, T::Float32, T::Int16],
        [T::Int16, T::Uint16, T::Float32],
        [T::Int16, T::Float32, T::Uint16],
        [T::Float32, T::Uint16, T::Int16],
        [T::Float32, T::Int16, T::Uint16],
    ];
    for p in perms {
        assert_eq!(wider_type_many(p), Some(T::Float32), "perm {p:?}");
        let left = DtypeRule::of(p[0])
            .merge(DtypeRule::of(p[1]))
            .merge(DtypeRule::of(p[2]));
        let right = DtypeRule::of(p[0]).merge(DtypeRule::of(p[1]).merge(DtypeRule::of(p[2])));
        assert_eq!(left.resolve(), Some(T::Float32));
        assert_eq!(right.resolve(), Some(T::Float32));
        assert_eq!(
            ArrayRule::Data {
                unscale: false,
                resampled: false
            }
            .kind(&p, None),
            Some(T::Float32)
        );
    }

    // An actual Int32 combined with Float32 must still promote to Float64 regardless of order.
    let with_i32 = [
        [T::Uint16, T::Int16, T::Int32, T::Float32],
        [T::Float32, T::Int32, T::Int16, T::Uint16],
        [T::Int32, T::Float32, T::Uint16, T::Int16],
    ];
    for p in with_i32 {
        assert_eq!(wider_type_many(p), Some(T::Float64), "with_i32 {p:?}");
    }

    // Pure integer mix [Uint16, Int16] still resolves to Int32.
    assert_eq!(wider_type_many([T::Uint16, T::Int16]), Some(T::Int32));
    assert_eq!(wider_type_many([T::Int16, T::Uint16]), Some(T::Int32));
    // Empty resolves to None.
    assert_eq!(DtypeRule::empty().resolve(), None);
    // Single element returns itself unchanged.
    for st in DtypeRule::ALL_TYPES {
        assert_eq!(DtypeRule::of(st).resolve(), Some(st));
    }
}

#[test]
fn band_math_type_is_case_insensitive_for_minimum_maximum_and_int_fns() {
    use SampleType as T;

    // `minimum`/`maximum` promote Float32 to Float64 regardless of case or whitespace before `(`.
    for expr in [
        "minimum(b1,b2)",
        "MINIMUM(b1,b2)",
        "Minimum(b1, b2)",
        "MiNiMuM (b1, b2)",
        "maximum(b1,b2)",
        "MAXIMUM(b1,b2)",
        "Maximum (B1, B2)",
    ] {
        assert_eq!(
            ArrayRule::Math { unscale: false }.kind(&[T::Float32], Some(expr)),
            Some(T::Float64),
            "Float32 `{expr}` must promote to Float64"
        );
    }

    // Mixed-case band names, integer bitwise helpers, and `where` match lowercase output dtypes.
    for expr in [
        "B1+B2",
        "BITAND(B1, 24)",
        "IN(B1, 3, 8, 9)",
        "Where(b1>0, B1, 0)",
    ] {
        assert_eq!(
            ArrayRule::Math { unscale: false }.kind(&[T::Uint16], Some(expr)),
            Some(T::Int32),
            "Uint16 `{expr}` must stay Int32"
        );
    }
}

#[test]
fn round_ties_away_f32_is_bit_identical_to_std_round_across_edge_cases() {
    let cases = [
        0.0f32,
        -0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        0.5f32.next_down(),
        -0.5f32.next_down(),
        0.5,
        -0.5,
        0.5f32.next_up(),
        -0.5f32.next_up(),
        1.5f32.next_down(),
        1.5,
        -1.5,
        2.5,
        -2.5,
        254.5,
        255.49998,
        8_388_607.5,
        -8_388_607.5,
        8_388_608.0,
        -8_388_608.0,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for x in cases {
        let got = round_ties_away_f32(x);
        let want = x.round();
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "round_ties_away_f32({x:?}): got {got} ({:#010x}), want {want} ({:#010x})",
            got.to_bits(),
            want.to_bits()
        );
    }
    assert!(round_ties_away_f32(f32::NAN).is_nan());
}
