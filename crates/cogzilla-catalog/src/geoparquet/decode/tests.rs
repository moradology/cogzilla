use std::collections::HashMap;

use super::*;
use crate::parquet_fixture::{FixtureLogicalType, FixtureSchema, ParquetFixtureBuilder};
use parqour::{LeafColumn, Levels, LogicalType, Repetition, TimeUnit};
use serde_json::json;

/// Leaf descriptor used to synthesize a Parquet footer (leaf metadata is footer-derived).
#[derive(Clone)]
struct LeafSpec {
    index: usize,
    path: Vec<String>,
    pt: PhysicalType,
    logical: Option<LogicalType>,
    converted: Option<i32>,
}

enum SchemaNode {
    Group(String, Vec<SchemaNode>),
    Leaf(FixtureSchema),
}

fn insert_node(nodes: &mut Vec<SchemaNode>, path: &[String], leaf: FixtureSchema) {
    if path.len() == 1 {
        nodes.push(SchemaNode::Leaf(leaf));
        return;
    }
    // Only merge with the immediately preceding group so leaf order (= leaf index) is preserved.
    if let Some(SchemaNode::Group(name, children)) = nodes.last_mut()
        && *name == path[0]
    {
        insert_node(children, &path[1..], leaf);
        return;
    }
    let mut children = Vec::new();
    insert_node(&mut children, &path[1..], leaf);
    nodes.push(SchemaNode::Group(path[0].clone(), children));
}

fn flatten_nodes(nodes: Vec<SchemaNode>, out: &mut Vec<FixtureSchema>) {
    for node in nodes {
        match node {
            SchemaNode::Group(name, children) => {
                out.push(FixtureSchema::group(
                    name,
                    Repetition::Required,
                    children.len() as i32,
                ));
                flatten_nodes(children, out);
            }
            SchemaNode::Leaf(leaf) => out.push(leaf),
        }
    }
}

fn fixture_logical(lt: Option<LogicalType>) -> FixtureLogicalType {
    match lt {
        None => FixtureLogicalType::None,
        Some(LogicalType::Integer {
            bit_width,
            is_signed,
        }) => FixtureLogicalType::Integer {
            bit_width: bit_width as u8,
            is_signed,
        },
        Some(LogicalType::Date) => FixtureLogicalType::Date,
        Some(LogicalType::Timestamp {
            is_adjusted_to_utc,
            unit,
        }) => FixtureLogicalType::Timestamp {
            is_adjusted_to_utc,
            unit,
        },
        Some(LogicalType::Decimal { precision, scale }) => {
            FixtureLogicalType::Decimal { precision, scale }
        }
        Some(other) => panic!("unsupported fixture logical type {other:?}"),
    }
}

/// Build footer metadata whose leaves sit at the requested leaf indices (gaps are padded with
/// dummy `_padN` leaves). Every leaf is `OPTIONAL` under `REQUIRED` groups (`max_def_level == 1`).
fn build_meta(mut specs: Vec<LeafSpec>) -> FileMetaData {
    specs.sort_by_key(|s| s.index);
    let mut nodes = Vec::new();
    let mut next = 0usize;
    for spec in specs {
        assert!(spec.index >= next, "duplicate leaf index {}", spec.index);
        for pad in next..spec.index {
            insert_node(
                &mut nodes,
                &[format!("_pad{pad}")],
                FixtureSchema::leaf(
                    format!("_pad{pad}"),
                    PhysicalType::ByteArray,
                    Repetition::Optional,
                ),
            );
        }
        let name = spec.path.last().cloned().unwrap_or_default();
        let leaf = FixtureSchema::typed_leaf(
            name,
            spec.pt,
            Repetition::Optional,
            None,
            spec.converted,
            fixture_logical(spec.logical),
        );
        insert_node(&mut nodes, &spec.path, leaf);
        next = spec.index + 1;
    }
    let mut schema = vec![FixtureSchema::group(
        "schema",
        Repetition::Required,
        nodes.len() as i32,
    )];
    flatten_nodes(nodes, &mut schema);
    let mut b = ParquetFixtureBuilder::new();
    b.set_schema(schema);
    let (bytes, _) = b.finish();
    parqour::ParquetFile::from_slice(&bytes)
        .unwrap()
        .into_metadata()
}

fn make_leaf(
    leaf_index: usize,
    path: &[&str],
    physical_type: PhysicalType,
    logical_type: Option<LogicalType>,
    converted_type: Option<i32>,
) -> LeafColumn {
    let spec = LeafSpec {
        index: leaf_index,
        path: path.iter().map(|s| (*s).to_string()).collect(),
        pt: physical_type,
        logical: logical_type,
        converted: converted_type,
    };
    let leaf = build_meta(vec![spec]).leaves()[leaf_index].clone();
    assert_eq!(leaf.max_def_level(), 1);
    assert_eq!(leaf.max_rep_level(), 0);
    leaf
}

fn make_meta(leaves: Vec<LeafColumn>) -> FileMetaData {
    build_meta(
        leaves
            .iter()
            .map(|l| LeafSpec {
                index: l.leaf_index(),
                path: l.path().to_vec(),
                pt: l.physical_type(),
                logical: l.logical_type().cloned(),
                converted: l.converted_type(),
            })
            .collect(),
    )
}

fn optional(values: TypedValues, def: Vec<u16>) -> DecodedColumn {
    DecodedColumn::new(values, Levels::Optional { max_def: 1, def }).unwrap()
}

fn repeated(values: TypedValues, max_def: u16, def: Vec<u16>, rep: Vec<u16>) -> DecodedColumn {
    DecodedColumn::new(
        values,
        Levels::Repeated {
            max_def,
            max_rep: 1,
            repeated_def_level: Some(2),
            def,
            rep,
        },
    )
    .unwrap()
}

fn byte_array_values<I: IntoIterator<Item = B>, B: AsRef<[u8]>>(vals: I) -> TypedValues {
    TypedValues::ByteArray(parqour::ByteArrayBuffer::from_slices(vals).unwrap())
}

fn flat_strings(vals: Vec<Option<&str>>) -> DecodedColumn {
    let mut def_levels = Vec::with_capacity(vals.len());
    let mut bytes = Vec::new();
    for v in vals {
        match v {
            Some(s) => {
                def_levels.push(1);
                bytes.push(s.as_bytes().to_vec());
            }
            None => def_levels.push(0),
        }
    }
    optional(byte_array_values(bytes), def_levels)
}

#[test]
fn parse_bbox4_ordered_validates_shape_and_ordering() {
    assert_eq!(
        parse_bbox4_ordered(&json!([-10.5, -20.0, 15.25, 30.0])),
        Some([-10.5, -20.0, 15.25, 30.0])
    );
    // Point bbox (west == east, south == north) is allowed
    assert_eq!(
        parse_bbox4_ordered(&json!([1.0, 2.0, 1.0, 2.0])),
        Some([1.0, 2.0, 1.0, 2.0])
    );
    // Reversed X or Y rejected
    assert_eq!(parse_bbox4_ordered(&json!([10.0, 0.0, -10.0, 5.0])), None);
    assert_eq!(parse_bbox4_ordered(&json!([0.0, 10.0, 5.0, -10.0])), None);
    // Wrong arity / non-numeric / non-array rejected
    assert_eq!(parse_bbox4_ordered(&json!([0.0, 1.0, 2.0])), None);
    assert_eq!(parse_bbox4_ordered(&json!([0.0, 1.0, 2.0, 3.0, 4.0])), None);
    assert_eq!(parse_bbox4_ordered(&json!(["0", 1, 2, 3])), None);
    assert_eq!(parse_bbox4_ordered(&json!({"xmin": 0})), None);
}

#[test]
fn detect_asset_schema_covers_all_variants_and_precedence() {
    // 1a) Standard MAP<STRING, STRUCT<href>> via key_value
    let meta_kv = make_meta(vec![
        make_leaf(
            0,
            &["assets", "key_value", "key"],
            PhysicalType::ByteArray,
            None,
            None,
        ),
        make_leaf(
            1,
            &["assets", "key_value", "value", "href"],
            PhysicalType::ByteArray,
            None,
            None,
        ),
        make_leaf(2, &["href"], PhysicalType::ByteArray, None, None),
    ]);
    match detect_asset_schema(&meta_kv).unwrap() {
        AssetSchema::Map {
            key_leaf,
            href_leaf,
        } => {
            assert_eq!(key_leaf, 0);
            assert_eq!(href_leaf, 1);
        }
        other => panic!("expected Map, got {other:?}"),
    }

    // 1b) Alternate MAP path via assets.map.{key, value.href}
    let meta_map = make_meta(vec![
        make_leaf(
            3,
            &["assets", "map", "key"],
            PhysicalType::ByteArray,
            None,
            None,
        ),
        make_leaf(
            4,
            &["assets", "map", "value", "href"],
            PhysicalType::ByteArray,
            None,
            None,
        ),
    ]);
    match detect_asset_schema(&meta_map).unwrap() {
        AssetSchema::Map {
            key_leaf,
            href_leaf,
        } => {
            assert_eq!(key_leaf, 3);
            assert_eq!(href_leaf, 4);
        }
        other => panic!("expected Map, got {other:?}"),
    }

    // 2) STRUCT<asset: STRUCT<href>> ordered with DEFAULT_ASSET_PRIORITY first,
    // ignoring non-href sibling leaves and deeper paths.
    let meta_struct = make_meta(vec![
        make_leaf(
            0,
            &["assets", "custom_b", "href"],
            PhysicalType::ByteArray,
            None,
            None,
        ),
        make_leaf(
            1,
            &["assets", "visual", "type"],
            PhysicalType::ByteArray,
            None,
            None,
        ),
        make_leaf(
            2,
            &["assets", "data", "href"],
            PhysicalType::ByteArray,
            None,
            None,
        ),
        make_leaf(
            3,
            &["assets", "visual", "href"],
            PhysicalType::ByteArray,
            None,
            None,
        ),
        make_leaf(
            4,
            &["assets", "custom_a", "href"],
            PhysicalType::ByteArray,
            None,
            None,
        ),
        make_leaf(
            5,
            &["assets", "nested", "extra", "href"],
            PhysicalType::ByteArray,
            None,
            None,
        ),
    ]);
    match detect_asset_schema(&meta_struct).unwrap() {
        AssetSchema::StructHrefs(cols) => {
            assert_eq!(
                cols,
                vec![
                    ("visual".to_string(), 3),
                    ("data".to_string(), 2),
                    ("custom_b".to_string(), 0),
                    ("custom_a".to_string(), 4),
                ]
            );
        }
        other => panic!("expected StructHrefs, got {other:?}"),
    }

    // 3) JSON string 'assets' column (only when ByteArray)
    let meta_json = make_meta(vec![make_leaf(
        7,
        &["assets"],
        PhysicalType::ByteArray,
        None,
        None,
    )]);
    assert!(matches!(
        detect_asset_schema(&meta_json).unwrap(),
        AssetSchema::JsonString(7)
    ));

    // Non-ByteArray 'assets' falls through to 'url'
    let meta_url = make_meta(vec![
        make_leaf(0, &["assets"], PhysicalType::Int64, None, None),
        make_leaf(2, &["url"], PhysicalType::ByteArray, None, None),
    ]);
    assert!(matches!(
        detect_asset_schema(&meta_url).unwrap(),
        AssetSchema::DirectHref(2)
    ));

    // 'href' beats 'url'
    let meta_href = make_meta(vec![
        make_leaf(1, &["url"], PhysicalType::ByteArray, None, None),
        make_leaf(5, &["href"], PhysicalType::ByteArray, None, None),
    ]);
    assert!(matches!(
        detect_asset_schema(&meta_href).unwrap(),
        AssetSchema::DirectHref(5)
    ));

    // Missing or wrong-typed columns return BadRequest
    let meta_none = make_meta(vec![
        make_leaf(0, &["href"], PhysicalType::Int32, None, None),
        make_leaf(1, &["id"], PhysicalType::ByteArray, None, None),
    ]);
    let err = detect_asset_schema(&meta_none).unwrap_err();
    assert!(matches!(err, CatalogError::BadRequest(_)));
}

#[test]
fn decode_datetime_intervals_column_strings_and_open_bounds() {
    let leaf = make_leaf(0, &["datetime"], PhysicalType::ByteArray, None, None);
    let dc = flat_strings(vec![
        Some("2024-06-15T12:00:00Z"),
        Some("2024-06-15"),
        Some("2024-06-01T00:00:00Z/2024-06-02T00:00:00Z"),
        Some("2024-06-01T00:00:00Z/.."),
        Some("../2024-06-02T00:00:00Z"),
        Some("../.."),
        Some("not-a-date"),
        None,
    ]);
    let out = decode_datetime_intervals_column(dc, &leaf, 8).unwrap();
    assert_eq!(out.len(), 8);

    // Instant
    let (t0_lo, t0_hi) = out[0].unwrap();
    assert_eq!(t0_lo, t0_hi);

    // Date-only spans a full day minus 1 ns
    let (d_lo, d_hi) = out[1].unwrap();
    assert_eq!(d_hi - d_lo, NS_PER_DAY - 1);

    // Closed interval
    let (iv_lo, iv_hi) = out[2].unwrap();
    assert_eq!(iv_hi - iv_lo, NS_PER_DAY);

    assert_eq!(out[3], Some((iv_lo, i128::MAX)));
    assert_eq!(out[4], Some((i128::MIN, iv_hi)));
    // Unbounded, invalid, and null all yield None
    assert_eq!(out[5], None);
    assert_eq!(out[6], None);
    assert_eq!(out[7], None);
}

#[test]
fn decode_datetime_intervals_column_ints_dates_and_heuristics() {
    // Explicit timestamp unit (micros)
    let ts_leaf = make_leaf(
        0,
        &["datetime"],
        PhysicalType::Int64,
        Some(LogicalType::Timestamp {
            is_adjusted_to_utc: true,
            unit: TimeUnit::Micros,
        }),
        None,
    );
    let dc_ts = optional(TypedValues::Int64(vec![1_000, -500]), vec![1, 0, 1]);
    let out_ts = decode_datetime_intervals_column(dc_ts, &ts_leaf, 3).unwrap();
    assert_eq!(
        out_ts,
        vec![
            Some((1_000_000, 1_000_000)),
            None,
            Some((-500_000, -500_000)),
        ]
    );

    // Parquet DATE (Int32 days since epoch)
    let date_leaf = make_leaf(
        1,
        &["date"],
        PhysicalType::Int32,
        Some(LogicalType::Date),
        None,
    );
    let dc_date = optional(TypedValues::Int32(vec![0, -1]), vec![1, 1, 0]);
    let out_date = decode_datetime_intervals_column(dc_date, &date_leaf, 3).unwrap();
    assert_eq!(
        out_date,
        vec![Some((0, NS_PER_DAY - 1)), Some((-NS_PER_DAY, -1)), None,]
    );

    // Untagged legacy Int64 heuristic: >= 1e16 -> ns, >= 1e13 -> us, else ms
    let untagged_leaf = make_leaf(2, &["datetime"], PhysicalType::Int64, None, None);
    let ns_val: i64 = 1_700_000_000_000_000_000;
    let us_val: i64 = 1_700_000_000_000_000;
    let ms_val: i64 = 1_700_000_000_000;
    let neg_ms_val: i64 = -1_000;
    let dc_heur = DecodedColumn::new(
        TypedValues::Int64(vec![ns_val, us_val, ms_val, neg_ms_val]),
        Levels::Required,
    )
    .unwrap();
    let out_heur = decode_datetime_intervals_column(dc_heur, &untagged_leaf, 4).unwrap();
    assert_eq!(
        out_heur,
        vec![
            Some((ns_val as i128, ns_val as i128)),
            Some(((us_val as i128) * 1_000, (us_val as i128) * 1_000)),
            Some(((ms_val as i128) * 1_000_000, (ms_val as i128) * 1_000_000)),
            Some((
                (neg_ms_val as i128) * 1_000_000,
                (neg_ms_val as i128) * 1_000_000
            )),
        ]
    );

    // Unsupported physical type yields vec![None; n_rows]
    let bool_leaf = make_leaf(3, &["flag"], PhysicalType::Boolean, None, None);
    let dc_bool =
        DecodedColumn::new(TypedValues::Boolean(vec![true, false]), Levels::Required).unwrap();
    assert_eq!(
        decode_datetime_intervals_column(dc_bool, &bool_leaf, 2).unwrap(),
        vec![None, None]
    );
}

#[test]
fn decoded_column_to_row_values_covers_all_types_nulls_and_padding() {
    // Boolean + trailing padding to n_rows
    let bool_leaf = make_leaf(0, &["b"], PhysicalType::Boolean, None, None);
    let dc_bool = optional(TypedValues::Boolean(vec![true, false]), vec![1, 0, 1]);
    assert_eq!(
        decoded_column_to_row_values(&dc_bool, &bool_leaf, 5).unwrap(),
        vec![
            RowValue::Bool(true),
            RowValue::Null,
            RowValue::Bool(false),
            RowValue::Null,
            RowValue::Null,
        ]
    );

    // Int32: signed, unsigned, and date
    let i32_signed = make_leaf(1, &["i"], PhysicalType::Int32, None, None);
    let i32_unsigned = make_leaf(
        2,
        &["u"],
        PhysicalType::Int32,
        Some(LogicalType::Integer {
            bit_width: 32,
            is_signed: false,
        }),
        None,
    );
    let i32_date = make_leaf(
        3,
        &["d"],
        PhysicalType::Int32,
        Some(LogicalType::Date),
        None,
    );
    let dc_i32 = optional(TypedValues::Int32(vec![-1, 10]), vec![1, 0, 1]);
    assert_eq!(
        decoded_column_to_row_values(&dc_i32, &i32_signed, 3).unwrap(),
        vec![RowValue::Int(-1), RowValue::Null, RowValue::Int(10)]
    );
    assert_eq!(
        decoded_column_to_row_values(&dc_i32, &i32_unsigned, 3).unwrap(),
        vec![
            RowValue::Int(u32::MAX as i64),
            RowValue::Null,
            RowValue::Int(10),
        ]
    );
    assert_eq!(
        decoded_column_to_row_values(&dc_i32, &i32_date, 3).unwrap(),
        vec![
            RowValue::TimestampNs(-NS_PER_DAY),
            RowValue::Null,
            RowValue::TimestampNs(10 * NS_PER_DAY),
        ]
    );

    let decimal = make_leaf(
        0,
        &["v"],
        PhysicalType::Int32,
        Some(LogicalType::Decimal {
            precision: 4,
            scale: 2,
        }),
        None,
    );
    let raw = optional(TypedValues::Int32(vec![125]), vec![1]);
    let err = decoded_column_to_row_values(&raw, &decimal, 1).unwrap_err();
    assert!(matches!(
        err,
        parqour::ParquetError::Unsupported(parqour::Unsupported::Type(msg)) if msg.contains("DECIMAL")
    ));

    let unsigned = make_leaf(
        0,
        &["v"],
        PhysicalType::Int64,
        Some(LogicalType::Integer {
            bit_width: 64,
            is_signed: false,
        }),
        None,
    );
    let raw = optional(TypedValues::Int64(vec![-1]), vec![1]);
    let vals = decoded_column_to_row_values(&raw, &unsigned, 1).unwrap();
    assert_eq!(vals, [RowValue::Uint(u64::MAX)]);
    assert!(
        !crate::cql2::Cql2Filter::parse("v < 0", None)
            .unwrap()
            .eval_row(&|_| Some(vals[0].clone()))
    );

    // Int64: plain int vs timestamp (converted_type = 9 -> Millis)
    let i64_plain = make_leaf(4, &["x"], PhysicalType::Int64, None, None);
    let i64_ts = make_leaf(5, &["ts"], PhysicalType::Int64, None, Some(9));
    let dc_i64 = optional(TypedValues::Int64(vec![42]), vec![1, 0]);
    assert_eq!(
        decoded_column_to_row_values(&dc_i64, &i64_plain, 2).unwrap(),
        vec![RowValue::Int(42), RowValue::Null]
    );
    assert_eq!(
        decoded_column_to_row_values(&dc_i64, &i64_ts, 2).unwrap(),
        vec![RowValue::TimestampNs(42_000_000), RowValue::Null]
    );

    // Float & Double
    let f_leaf = make_leaf(6, &["f"], PhysicalType::Float, None, None);
    let dc_f = optional(TypedValues::Float(vec![1.5]), vec![1, 0]);
    assert_eq!(
        decoded_column_to_row_values(&dc_f, &f_leaf, 2).unwrap(),
        vec![RowValue::Float(1.5), RowValue::Null]
    );

    let d_leaf = make_leaf(7, &["d"], PhysicalType::Double, None, None);
    let dc_d = optional(TypedValues::Double(vec![-3.25]), vec![0, 1]);
    assert_eq!(
        decoded_column_to_row_values(&dc_d, &d_leaf, 2).unwrap(),
        vec![RowValue::Null, RowValue::Float(-3.25)]
    );

    // ByteArray: valid UTF-8, invalid UTF-8 falls back to empty string, null -> Null
    let s_leaf = make_leaf(8, &["s"], PhysicalType::ByteArray, None, None);
    let dc_s = optional(
        byte_array_values([b"hello".as_slice(), &[0xff, 0xfe]]),
        vec![1, 1, 0],
    );
    assert_eq!(
        decoded_column_to_row_values(&dc_s, &s_leaf, 3).unwrap(),
        vec![
            RowValue::Str("hello".into()),
            RowValue::Str(String::new()),
            RowValue::Null,
        ]
    );
}

#[test]
fn null_map_value_preserves_the_following_href_key() {
    let keys = repeated(
        byte_array_values([b"red".as_slice(), b"nir".as_slice()]),
        2,
        vec![2, 2],
        vec![0, 1],
    );
    let hrefs = repeated(
        byte_array_values([b"nir.tif".as_slice()]),
        4,
        vec![2, 4],
        vec![0, 1],
    );
    let mut cols = HashMap::from([(0, keys), (1, hrefs)]);
    let rows = extract_row_assets(
        &AssetSchema::Map {
            key_leaf: 0,
            href_leaf: 1,
        },
        &[],
        &mut cols,
        1,
        &[],
    )
    .unwrap();
    assert_eq!(rows, [BTreeMap::from([("nir".into(), "nir.tif".into())])]);
}

#[test]
fn extract_row_assets_map_struct_json_and_direct_href() {
    // 1) Map schema with 3 rows: row 0 has 2 assets (one empty href skipped), row 1 empty, row 2 has 1 asset
    let key_col = repeated(
        byte_array_values([b"visual".as_slice(), b"empty".as_slice(), b"nir".as_slice()]),
        2,
        vec![2, 2, 0, 2],
        vec![0, 1, 0, 0],
    );
    let href_col = repeated(
        byte_array_values([
            b"s3://b/v.tif".as_slice(),
            b"".as_slice(),
            b"s3://b/n.tif".as_slice(),
        ]),
        3,
        vec![3, 3, 0, 3],
        vec![0, 1, 0, 0],
    );
    let mut map_cols = HashMap::from([(0usize, key_col), (1usize, href_col)]);
    let map_assets = extract_row_assets(
        &AssetSchema::Map {
            key_leaf: 0,
            href_leaf: 1,
        },
        &[],
        &mut map_cols,
        3,
        &[],
    )
    .unwrap();
    assert_eq!(map_assets.len(), 3);
    assert_eq!(
        map_assets[0],
        BTreeMap::from([("visual".into(), "s3://b/v.tif".into())])
    );
    assert!(map_assets[1].is_empty());
    assert_eq!(
        map_assets[2],
        BTreeMap::from([("nir".into(), "s3://b/n.tif".into())])
    );

    // 2) StructHrefs schema with nulls, empty href, and a missing projected column
    let projected = vec![
        ("visual".to_string(), 10usize),
        ("red".to_string(), 11usize),
        ("missing".to_string(), 12usize),
    ];
    let mut struct_cols = HashMap::from([
        (10, flat_strings(vec![Some("s3://b/v0.tif"), Some("")])),
        (11, flat_strings(vec![None, Some("s3://b/r1.tif")])),
    ]);
    let struct_assets = extract_row_assets(
        &AssetSchema::StructHrefs(projected.clone()),
        &projected,
        &mut struct_cols,
        2,
        &[],
    )
    .unwrap();
    assert_eq!(
        struct_assets[0],
        BTreeMap::from([("visual".into(), "s3://b/v0.tif".into())])
    );
    assert_eq!(
        struct_assets[1],
        BTreeMap::from([("red".into(), "s3://b/r1.tif".into())])
    );

    // 3a) JsonString schema with wanted=[] extracts all valid non-empty hrefs
    let row0_json =
        r#"{"visual":{"href":"s3://b/v.tif"},"extra":{"href":"s3://b/e.tif"},"blank":{"href":""}}"#;
    let mut json_cols = HashMap::from([(
        20usize,
        flat_strings(vec![Some(row0_json), Some("not-json"), Some("[1,2]"), None]),
    )]);
    let json_all =
        extract_row_assets(&AssetSchema::JsonString(20), &[], &mut json_cols, 4, &[]).unwrap();
    assert_eq!(
        json_all[0],
        BTreeMap::from([
            ("extra".into(), "s3://b/e.tif".into()),
            ("visual".into(), "s3://b/v.tif".into()),
        ])
    );
    assert!(json_all[1].is_empty());
    assert!(json_all[2].is_empty());
    assert!(json_all[3].is_empty());

    // 3b) JsonString schema with explicit wanted filters to requested keys only
    let mut json_cols_w = HashMap::from([(20usize, flat_strings(vec![Some(row0_json)]))]);
    let json_filtered = extract_row_assets(
        &AssetSchema::JsonString(20),
        &[],
        &mut json_cols_w,
        1,
        &["extra".to_string(), "absent".to_string()],
    )
    .unwrap();
    assert_eq!(
        json_filtered[0],
        BTreeMap::from([("extra".into(), "s3://b/e.tif".into())])
    );

    // 4) DirectHref schema: default key "data", or wanted[0] when provided
    let mut direct_cols = HashMap::from([(
        30usize,
        flat_strings(vec![Some("s3://b/scene.tif"), Some(""), None]),
    )]);
    let direct_default =
        extract_row_assets(&AssetSchema::DirectHref(30), &[], &mut direct_cols, 3, &[]).unwrap();
    assert_eq!(
        direct_default[0],
        BTreeMap::from([("data".into(), "s3://b/scene.tif".into())])
    );
    assert!(direct_default[1].is_empty());
    assert!(direct_default[2].is_empty());

    let mut direct_cols_named =
        HashMap::from([(30usize, flat_strings(vec![Some("s3://b/scene.tif")]))]);
    let direct_named = extract_row_assets(
        &AssetSchema::DirectHref(30),
        &[],
        &mut direct_cols_named,
        1,
        &["visual".to_string()],
    )
    .unwrap();
    assert_eq!(
        direct_named[0],
        BTreeMap::from([("visual".into(), "s3://b/scene.tif".into())])
    );
}
