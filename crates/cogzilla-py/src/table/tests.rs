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
