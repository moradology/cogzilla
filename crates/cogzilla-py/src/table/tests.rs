use super::*;

#[test]
fn py_table_infers_column_types_with_widening_and_utf8_fallback() {
    let mut r1 = serde_json::Map::new();
    r1.insert("flag".to_string(), serde_json::json!(true));
    r1.insert("count".to_string(), serde_json::json!(10));
    r1.insert("widened".to_string(), serde_json::json!(1));
    r1.insert("mixed".to_string(), serde_json::json!(42));
    r1.insert("all_null".to_string(), serde_json::Value::Null);

    let mut r2 = serde_json::Map::new();
    r2.insert("flag".to_string(), serde_json::Value::Null);
    r2.insert("count".to_string(), serde_json::json!(-5));
    r2.insert("widened".to_string(), serde_json::json!(2.5));
    r2.insert("mixed".to_string(), serde_json::json!("text"));
    r2.insert("all_null".to_string(), serde_json::Value::Null);

    let tbl = PyTable::from_json_rows(vec![r1, r2]);
    assert_eq!(tbl.__len__(), 2);
    assert_eq!(
        tbl.column_names(),
        vec!["all_null", "count", "flag", "mixed", "widened"]
    );

    let col = |name: &str| {
        &tbl.arrow
            .columns
            .iter()
            .find(|c| c.name == name)
            .unwrap()
            .data
    };
    assert!(matches!(col("flag"), ArrowColumnData::Bool(v) if v == &[Some(true), None]));
    assert!(matches!(col("count"), ArrowColumnData::Int64(v) if v == &[Some(10), Some(-5)]));
    assert!(matches!(
        col("widened"),
        ArrowColumnData::Float64(v) if v == &[Some(1.0), Some(2.5)]
    ));
    assert!(matches!(
        col("mixed"),
        ArrowColumnData::Utf8(v) if v == &[Some("42".to_string()), Some("text".to_string())]
    ));
    assert!(matches!(col("all_null"), ArrowColumnData::Utf8(v) if v == &[None, None]));
}

#[test]
fn json_to_py_and_py_to_json_roundtrip() {
    Python::initialize();
    Python::attach(|py| {
        let original = serde_json::json!({
            "null": null,
            "bool": true,
            "int": -42,
            "float": 3.5,
            "str": "hello",
            "arr": [1, "two", false, null],
            "obj": { "k": "v" }
        });
        let py_obj = json_to_py(py, &original).unwrap();
        let roundtripped = py_to_json(py, py_obj.bind(py)).unwrap();
        assert_eq!(roundtripped, original);
    });
}

fn column_of(values: &[serde_json::Value]) -> ArrowColumnData {
    let rows = values
        .iter()
        .map(|v| serde_json::Map::from_iter([("c".to_string(), v.clone())]))
        .collect();
    let tbl = PyTable::from_json_rows(rows);
    Arc::try_unwrap(tbl.arrow).unwrap().columns.remove(0).data
}

/// Oracle: the first of i64, u64, f64 that holds every number, without the inference flags.
fn oracle(values: &[serde_json::Value]) -> ArrowColumnData {
    use serde_json::Value;
    let present: Vec<&Value> = values.iter().filter(|v| !v.is_null()).collect();
    let utf8 = || {
        ArrowColumnData::Utf8(
            values
                .iter()
                .map(|v| (!v.is_null()).then(|| v.to_string()))
                .collect(),
        )
    };
    if present.is_empty() || !present.iter().all(|v| v.is_number()) {
        return utf8();
    }
    if present.iter().all(|v| v.is_i64()) {
        return ArrowColumnData::Int64(values.iter().map(Value::as_i64).collect());
    }
    if present.iter().all(|v| v.is_u64()) {
        return ArrowColumnData::UInt64(values.iter().map(Value::as_u64).collect());
    }
    if present.iter().any(|v| v.is_f64())
        && present.iter().all(|v| {
            if let Some(i) = v.as_i64() {
                ((i as f64) as i128) == i128::from(i)
            } else if let Some(u) = v.as_u64() {
                ((u as f64) as u128) == u128::from(u)
            } else {
                true
            }
        })
    {
        return ArrowColumnData::Float64(values.iter().map(Value::as_f64).collect());
    }
    utf8()
}

fn same(a: &ArrowColumnData, b: &ArrowColumnData) -> bool {
    use ArrowColumnData::*;
    match (a, b) {
        (Int64(a), Int64(b)) => a == b,
        (UInt64(a), UInt64(b)) => a == b,
        (Float64(a), Float64(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(x, y)| x.map(f64::to_bits) == y.map(f64::to_bits))
        }
        (Utf8(a), Utf8(b)) => a == b,
        _ => false,
    }
}

#[test]
fn integer_columns_infer_lossless_types() {
    use serde_json::{Value, json};
    let big = json!(9_223_372_036_854_775_809u64);
    let samples = [
        json!(0),
        json!(42),
        json!(-1),
        json!(i64::MIN),
        json!(i64::MAX),
        big.clone(),
        json!(u64::MAX),
        json!(1.5),
        Value::Null,
    ];
    for a in &samples {
        for b in &samples {
            for c in &samples {
                let values = [a.clone(), b.clone(), c.clone()];
                let (actual, expected) = (column_of(&values), oracle(&values));
                assert!(
                    same(&actual, &expected),
                    "{values:?}: {actual:?} != {expected:?}"
                );
            }
        }
    }

    let expect = |values: &[Value], expected: ArrowColumnData| {
        let actual = column_of(values);
        assert!(same(&actual, &expected), "{values:?}: {actual:?}");
    };
    expect(
        std::slice::from_ref(&big),
        ArrowColumnData::UInt64(vec![Some((1 << 63) + 1)]),
    );
    expect(
        &[json!(u64::MAX)],
        ArrowColumnData::UInt64(vec![Some(u64::MAX)]),
    );
    let unsigned = ArrowColumnData::UInt64(vec![Some(0), Some(42), Some((1 << 63) + 1), None]);
    expect(&[json!(0), json!(42), big.clone(), Value::Null], unsigned);
    let reordered = ArrowColumnData::UInt64(vec![None, Some((1 << 63) + 1), Some(42), Some(0)]);
    expect(&[Value::Null, big.clone(), json!(42), json!(0)], reordered);
    let (neg, big_text) = (
        Some("-1".to_string()),
        Some("9223372036854775809".to_string()),
    );
    let mixed_sign = ArrowColumnData::Utf8(vec![neg.clone(), big_text.clone()]);
    expect(&[json!(-1), big.clone()], mixed_sign);
    expect(
        &[big.clone(), json!(-1)],
        ArrowColumnData::Utf8(vec![big_text, neg]),
    );
    expect(
        &[json!(0), json!(42), json!(i64::MAX)],
        ArrowColumnData::Int64(vec![Some(0), Some(42), Some(i64::MAX)]),
    );
    expect(
        &[json!(1.5), json!(42)],
        ArrowColumnData::Float64(vec![Some(1.5), Some(42.0)]),
    );
    expect(
        &[json!(1.5), big.clone()],
        ArrowColumnData::Utf8(vec![Some("1.5".into()), Some("9223372036854775809".into())]),
    );
    expect(
        &[big, json!("x")],
        ArrowColumnData::Utf8(vec![Some("9223372036854775809".into()), Some("x".into())]),
    );
}
