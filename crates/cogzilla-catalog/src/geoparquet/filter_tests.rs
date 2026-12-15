//! #3050. DuckDB oracle: SELECT DISTINCT id FROM (SELECT *, unnest(scores,
//! recursive := true) AS x FROM scenes) WHERE <predicate on x> ORDER BY id.
//! For group/scalar predicates use scenes directly. These are the same seven
//! rows for every layout so neither page boundaries nor stats can change IDs.

use super::*;
use crate::cql2::{Cql2Filter, PruneDecision, RowValue};
use crate::parquet_fixture::{
    FixtureChunk, FixtureColumnOrders, FixtureSchema as Schema, ParquetFixtureBuilder,
    wrap_data_page_v1,
};
use cogzilla_io::MemoryByteStore;
use parqour::PhysicalType::{self, ByteArray, Double, Int32};
use parqour::Repetition::{Optional, Repeated, Required};
use parqour::{CompressionCodec, Encoding};

const SCORES: [Option<&[Option<i32>]>; 7] = [
    Some(&[Some(0), Some(1)]),
    Some(&[Some(2)]),
    Some(&[Some(1), None]),
    Some(&[]),
    None,
    Some(&[None]),
    Some(&[Some(3), Some(0)]),
];

// One RLE run per slot. All level widths in this schema fit in one byte.
fn levels(bytes: &mut Vec<u8>, values: &[u8]) {
    if !values.is_empty() {
        bytes.extend_from_slice(&(2 * values.len() as u32).to_le_bytes());
        for &v in values {
            bytes.extend_from_slice(&[2, v]);
        }
    }
}

fn fixture(group_size: usize, stats: bool) -> Vec<u8> {
    let mut file = ParquetFixtureBuilder::new();
    let mut schema = vec![
        Schema::group("root", Required, 9),
        Schema::utf8_leaf("id", Required),
        Schema::utf8_leaf("href", Required),
        Schema::leaf("i", Int32, Required),
        Schema::leaf("j", Int32, Optional),
        Schema::group("bbox", Optional, 4),
    ];
    let coords = ["xmin", "ymin", "xmax", "ymax"];
    schema.extend(coords.map(|name| Schema::leaf(name, Double, Optional)));
    schema.push(Schema::leaf("geometry", ByteArray, Optional));
    for name in ["scores", "tags", "nested"] {
        schema.push(Schema::group(name, Optional, 1));
        schema.push(Schema::group("list", Repeated, 1));
        if name == "nested" {
            schema.push(Schema::group("element", Optional, 1));
            schema.push(Schema::group("list", Repeated, 1));
        }
        schema.push(if name == "tags" {
            Schema::utf8_leaf("element", Optional)
        } else {
            Schema::leaf("element", Int32, Optional)
        });
    }
    file.set_schema(schema);
    file.set_column_orders(FixtureColumnOrders::TypeDefined(12));
    for start in (0..SCORES.len()).step_by(group_size) {
        let rows = start..(start + group_size).min(SCORES.len());
        let offset = file.len();
        let mut chunks = Vec::new();
        let mut add =
            |path: &str, pt: PhysicalType, rep: &[u8], def: &[u8], values: Vec<Vec<u8>>| {
                let num_values = def.len().max(rows.len());
                let mut raw = Vec::new();
                levels(&mut raw, rep);
                levels(&mut raw, def);
                for v in &values {
                    if pt == ByteArray {
                        raw.extend_from_slice(&(v.len() as u32).to_le_bytes());
                    }
                    raw.extend_from_slice(v);
                }
                let (page, uncomp, comp) =
                    wrap_data_page_v1(raw.len(), &raw, num_values, Encoding::Plain);
                // Numeric values here are small nonnegative integers or constant doubles.
                chunks.push(FixtureChunk {
                    pt,
                    path: path.split('.').map(String::from).collect(),
                    codec: CompressionCodec::Uncompressed,
                    encoding: Encoding::Plain,
                    offset: file.write_page_bytes(&page),
                    uncomp,
                    comp,
                    num_values,
                    min_value: values.iter().min().filter(|_| stats).cloned(),
                    max_value: values.iter().max().filter(|_| stats).cloned(),
                    null_count: stats.then_some((num_values - values.len()) as i64),
                });
            };
        add(
            "id",
            ByteArray,
            &[],
            &[],
            rows.clone().map(|r| vec![b'a' + r as u8]).collect(),
        );
        add(
            "href",
            ByteArray,
            &[],
            &[],
            vec![b"https://example.org/a.tif".to_vec(); rows.len()],
        );
        add(
            "i",
            Int32,
            &[],
            &[],
            vec![1i32.to_le_bytes().to_vec(); rows.len()],
        );
        let j: Vec<_> = rows.clone().map(|r| u8::from(r >= 5)).collect();
        add(
            "j",
            Int32,
            &[],
            &j,
            vec![1i32.to_le_bytes().to_vec(); j.iter().filter(|&&d| d == 1).count()],
        );
        // f has a NULL struct. g has a present struct with all children NULL.
        let bbox: Vec<_> = rows
            .clone()
            .map(|r| match r {
                5 => 0,
                6 => 1,
                _ => 2,
            })
            .collect();
        for (name, v) in coords.into_iter().zip([0_f64, 0., 1., 1.]) {
            add(
                &format!("bbox.{name}"),
                Double,
                &[],
                &bbox,
                vec![v.to_le_bytes().to_vec(); bbox.iter().filter(|&&d| d == 2).count()],
            );
        }
        let geom: Vec<_> = rows.clone().map(|r| u8::from(r >= 4)).collect();
        add(
            "geometry",
            ByteArray,
            &[],
            &geom,
            vec![
                parqour::wkb::encode_wkb_point(0.5, 0.5);
                geom.iter().filter(|&&d| d == 1).count()
            ],
        );

        for nested in [false, true] {
            let mut rep = Vec::new();
            let mut def = Vec::new();
            let mut values = Vec::new();
            for r in rows.clone() {
                // Nested a is [[], [0,1], NULL, [5]]. Other rows are [scores].
                let extra = nested && r == 0;
                if extra {
                    rep.push(0);
                    def.push(3);
                }
                let depth = if nested { 2 } else { 0 };
                match SCORES[r] {
                    None | Some([]) => {
                        rep.push(0);
                        def.push(depth + u8::from(SCORES[r].is_some()));
                    }
                    Some(elements) => {
                        for (i, v) in elements.iter().enumerate() {
                            rep.push(if i == 0 {
                                u8::from(extra)
                            } else {
                                1 + u8::from(nested)
                            });
                            def.push(depth + 2 + u8::from(v.is_some()));
                            if let Some(v) = v {
                                values.push(*v);
                            }
                        }
                    }
                }
                if extra {
                    rep.extend([1, 1]);
                    def.extend([2, 5]);
                    values.push(5);
                }
            }
            let path = if nested {
                "nested.list.element.list.element"
            } else {
                "scores.list.element"
            };
            add(
                path,
                Int32,
                &rep,
                &def,
                values.iter().map(|v| v.to_le_bytes().to_vec()).collect(),
            );
            if !nested {
                let tags = ["red", "green", "blue", "gray"];
                add(
                    "tags.list.element",
                    ByteArray,
                    &rep,
                    &def,
                    values
                        .iter()
                        .map(|&v| tags[v as usize].as_bytes().to_vec())
                        .collect(),
                );
            }
        }
        file.push_row_group(
            offset,
            rows.len() as i64,
            (file.len() - offset) as i64,
            chunks,
        );
    }
    file.finish().0
}

#[tokio::test]
async fn catalog_and_extents_match_duckdb_with_and_without_statistics() {
    let cases = [
        ("i NOT BETWEEN j AND 0", "abcdefg"),
        ("i NOT BETWEEN 2 AND j", "abcdefg"),
        ("i BETWEEN j AND 1", "fg"),
        ("i NOT BETWEEN j AND 1", ""),
        ("NOT (i >= j AND i <= 0)", "abcdefg"),
        ("bbox IS NULL", "f"),
        ("bbox IS NOT NULL", "abcdeg"),
        (r#""bbox.xmin" IS NOT NULL"#, "abcde"),
        (r#""bbox.xmin" IS NULL"#, "fg"),
        ("geometry IS NULL", "abcd"),
        ("geometry IS NOT NULL", "efg"),
        ("bbox IS NOT NULL AND geometry IS NULL", "abcd"),
        ("scores IS NULL", "e"),
        ("scores IS NOT NULL", "abcdfg"),
        (r#""scores.list.element" = 1"#, "ac"),
        (r#""scores.list.element" <> 1"#, "abg"),
        (r#""scores.list.element" < 1"#, "ag"),
        (r#"2 <= "scores.list.element""#, "bg"),
        (r#""scores.list.element" IS NULL"#, "cf"),
        (r#""scores.list.element" IS NOT NULL"#, "abcg"),
        (r#""scores.list.element" IN (1,3)"#, "acg"),
        (r#""scores.list.element" NOT IN (0,1)"#, "bg"),
        (r#""scores.list.element" BETWEEN 1 AND 2"#, "abc"),
        (r#""scores.list.element" NOT BETWEEN 0 AND 2"#, "g"),
        (r#""scores.list.element" NOT BETWEEN j AND 0"#, "abcg"),
        (
            r#""scores.list.element" = 0 AND "scores.list.element" = 1"#,
            "",
        ),
        (r#""scores.list.element" + 1 = 2"#, "ac"),
        (r#""tags.list.element" LIKE 'gr%'"#, "acg"),
        (r#""tags.list.element" NOT LIKE 'gr%'"#, "abg"),
        (r#""nested.list.element.list.element" IS NULL"#, "cf"),
        (r#""nested.list.element.list.element" = 1"#, "ac"),
        (r#""nested.list.element.list.element" = 5"#, "a"),
    ];
    let uri = "mem://oracle/items.parquet";
    let bounds = [-2., -2., 2., 2.];
    for group_size in [1, 2, SCORES.len()] {
        for stats in [false, true] {
            let store = Arc::new(MemoryByteStore::new());
            store.insert(uri, fixture(group_size, stats));
            // Separate Catalog caches so the second language also scans.
            for lang in ["cql2-text", "cql2-json"] {
                let catalog =
                    GeoparquetCatalog::open(store.clone(), uri, GeoparquetOptions::default())
                        .await
                        .unwrap();
                for (text, ids) in cases {
                    let expr = if lang == "cql2-json" {
                        crate::cql2::to_json_exact(text).unwrap().to_string()
                    } else {
                        text.to_owned()
                    };
                    let context = format!("group_size={group_size} stats={stats} {lang} {expr}");
                    let filter = Cql2Filter::parse(&expr, Some(lang)).unwrap();
                    let query = CatalogQuery {
                        filter: Some(expr),
                        filter_lang: Some(lang.to_owned()),
                        allow_coverage_pruning: false,
                        ..Default::default()
                    };
                    let scenes = catalog
                        .query_scenes_wgs84_with_opts(bounds, None, &query)
                        .await
                        .unwrap();
                    let actual: String = scenes.into_iter().map(|s| s.id.unwrap()).collect();
                    assert_eq!(actual, ids, "Catalog {context}");
                    let extents =
                        query_geoparquet_extents(&*store, uri, Some(bounds), Some(&filter))
                            .await
                            .unwrap();
                    let actual: String = extents.into_iter().map(|s| s.id).collect();
                    assert_eq!(actual, ids, "Extents {context}");
                }
            }
        }
    }
}

#[test]
fn repeated_stats_bound_elements_without_counting_scene_nulls() {
    let bytes = fixture(1, true);
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let meta = file.metadata();
    let rg = &meta.row_groups()[2]; // c: [1, NULL]
    let li = file.leaf_index(&["scores", "list", "element"]).unwrap();
    let cm = rg.columns()[li].meta_data().unwrap();
    assert_eq!(cm.num_values(), 2);
    assert_eq!(cm.statistics().unwrap().null_count(), Some(rg.num_rows()));
    for expr in [
        "x = 1",
        "x IS NOT NULL",
        "x IS NULL",
        "x IN (1,2)",
        "x BETWEEN 1 AND 1",
    ] {
        let filter = Cql2Filter::parse(expr, None).unwrap();
        assert_eq!(
            filter.prune_row_group(meta, rg, &|_| Some(li)),
            PruneDecision::MaybeMatch,
            "{expr}"
        );
    }
    let miss = Cql2Filter::parse("x > 1", None).unwrap();
    assert_eq!(
        miss.prune_row_group(meta, rg, &|_| Some(li)),
        PruneDecision::DefiniteSkip
    );

    let mut cols = file
        .decode_slice(2, &[li], &bytes, &parqour::DecodeOptions::default())
        .unwrap();
    let dc = cols.take_required(li).unwrap();
    let decode = |n| decoded_column_to_row_values_with_dt(&dc, &meta.leaves()[li], n, false);
    assert_eq!(
        decode(1).unwrap(),
        [RowValue::Repeated(vec![RowValue::Int(1), RowValue::Null])]
    );
    assert!(decode(2).is_err());
}
