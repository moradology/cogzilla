use super::*;
use cogzilla_io::{IoError, MemoryByteStore, RangeResponse};
use serde_json::json;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone)]
struct NoSuffixStore(MemoryByteStore);

impl NoSuffixStore {
    fn inner(&self) -> &MemoryByteStore {
        &self.0
    }
}

impl ByteStore for NoSuffixStore {
    cogzilla_io::forward_byte_store!(inner; get_range, get_size, get_bytes_capped);

    async fn get_suffix(
        &self,
        _uri: &str,
        _suffix_len: u64,
    ) -> Result<Option<RangeResponse>, IoError> {
        Ok(None)
    }
}

struct TempDirGuard(std::path::PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cogzilla-cat-part-{}-{}-{n}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn make_part(bbox: SpatialBoundEvidence, num_rows: Option<u64>) -> PartitionSource {
    PartitionSource {
        uri: "https://cdn.example/p.parquet".into(),
        bbox_wgs84: bbox,
        datetime_ns: None,
        collections: None,
        properties_bounds: HashMap::new(),
        num_rows,
    }
}

#[test]
fn uri_is_remote_and_resolve_child_uri_edge_cases() {
    assert!(uri_is_remote("https://cdn.example/cat.parquet"));
    assert!(uri_is_remote("http://cdn.example/cat.parquet"));
    assert!(uri_is_remote("s3://bucket/prefix/cat.parquet"));
    assert!(uri_is_remote("gs://bucket/cat.parquet"));
    assert!(!uri_is_remote("/local/cat.parquet"));
    assert!(uri_is_remote("/vsicurl/https://cdn.example/cat.parquet"));
    assert!(uri_is_remote("/vsis3/bucket/cat.parquet"));
    assert!(uri_is_remote("/vsigs/bucket/cat.parquet"));
    assert!(uri_is_remote("/vsiaz/container/cat.parquet"));
    assert!(check_child_uri_allowed(uri_is_remote("/vsis3/b/cat.parquet"), "/etc/passwd").is_err());
    assert!(!uri_is_remote("file:///local/cat.parquet"));
    assert!(!uri_is_remote("relative/cat.parquet"));

    // Absolute children returned trimmed as-is
    assert_eq!(
        resolve_child_uri(
            "https://a.example/dir/m.json",
            "  https://b.example/p.parquet "
        ),
        "https://b.example/p.parquet"
    );
    assert_eq!(
        resolve_child_uri("s3://b/dir/", "/abs/p.parquet"),
        "/abs/p.parquet"
    );

    // Relative children resolved against directory or file base, stripping leading "./"
    assert_eq!(
        resolve_child_uri("s3://bucket/hive/", "./year=2024/part.parquet"),
        "s3://bucket/hive/year=2024/part.parquet"
    );
    assert_eq!(
        resolve_child_uri(
            "https://cdn.example/cat/manifest.json",
            "./parts/p0.parquet"
        ),
        "https://cdn.example/cat/parts/p0.parquet"
    );
    assert_eq!(
        resolve_child_uri("manifest.json", "p0.parquet"),
        "p0.parquet"
    );
}

#[test]
fn check_child_uri_allowed_enforces_remote_local_isolation() {
    assert!(check_child_uri_allowed(true, "https://cdn.example/p.parquet").is_ok());
    assert!(check_child_uri_allowed(true, "s3://bucket/p.parquet").is_ok());
    assert!(check_child_uri_allowed(false, "/tmp/p.parquet").is_ok());
    assert!(check_child_uri_allowed(false, "file:///tmp/p.parquet").is_ok());

    for local in ["/etc/passwd", "file:///etc/passwd", "relative/part.parquet"] {
        let err = check_child_uri_allowed(true, local).unwrap_err();
        assert!(matches!(err, CatalogError::Io(IoError::Forbidden(_))));
        assert!(err.is_fatal());
    }
}

#[test]
fn collect_local_hive_keys_filters_sorts_normalizes_and_caps() {
    let guard = TempDirGuard::new("hive");
    let root = &guard.0;
    std::fs::create_dir_all(root.join("year=2024/month=01")).unwrap();
    std::fs::create_dir_all(root.join("year=2024/month=02")).unwrap();
    std::fs::write(root.join("year=2024/month=02/b.geoparquet"), b"x").unwrap();
    std::fs::write(root.join("year=2024/month=01/a.parquet"), b"x").unwrap();
    std::fs::write(root.join("year=2024/month=01/ignore.json"), b"{}").unwrap();
    std::fs::write(root.join("README.txt"), b"hi").unwrap();

    let keys = collect_local_hive_keys(root.to_str().unwrap(), 100).unwrap();
    assert_eq!(
        keys,
        vec![
            "year=2024/month=01/a.parquet".to_string(),
            "year=2024/month=02/b.geoparquet".to_string(),
        ]
    );

    // file:// URI prefix works identically
    let file_uri = format!("file://{}", root.to_str().unwrap());
    assert_eq!(collect_local_hive_keys(&file_uri, 100).unwrap(), keys);

    // max_keys cap is enforced
    let capped = collect_local_hive_keys(root.to_str().unwrap(), 1).unwrap();
    assert_eq!(capped.len(), 1);
}

#[test]
fn parse_hive_partition_metadata_dates_leap_years_and_custom_props() {
    // Year-only spans Jan 1 .. Dec 31 inclusive
    let (dt, cols, props) = parse_hive_partition_metadata("year=2024/part-0.parquet");
    let y24_start = days_from_civil(2024, 1, 1) as i128 * NS_PER_DAY;
    let y24_end = days_from_civil(2024, 12, 31) as i128 * NS_PER_DAY + NS_PER_DAY - 1;
    assert_eq!(dt, Some((y24_start, y24_end)));
    assert_eq!(cols, None);
    // Types are decided dataset-wide, so decoding keeps the spelling.
    assert!(matches!(
        props.get("year").and_then(|s| s.bound.as_ref()),
        Some(PropertyBound::StrValues(v)) if v == &["2024"]
    ));

    // Leap-year Feb vs non-leap Feb
    let (dt_leap, _, _) = parse_hive_partition_metadata("year=2024/month=2/p.parquet");
    let (dt_noleap, _, _) = parse_hive_partition_metadata("year=2023/month=2/p.parquet");
    let (l0, l1) = dt_leap.unwrap();
    let (n0, n1) = dt_noleap.unwrap();
    assert_eq!((l1 - l0 + 1) / NS_PER_DAY, 29);
    assert_eq!((n1 - n0 + 1) / NS_PER_DAY, 28);

    // Invalid calendar date (Feb 29 on non-leap year) yields dt = None
    let (dt_bad, _, _) = parse_hive_partition_metadata("year=2023/month=2/day=29/p.parquet");
    assert_eq!(dt_bad, None);

    // Out-of-range or non-integer calendar values supply no temporal bound but stay properties
    let y24 = Some((y24_start, y24_end));
    for path in [
        "year=2024/month=13/p.parquet",
        "year=2024/month=bad/p.parquet",
        "year=2024/month=+2/p.parquet",
        "year=2024/day=0/p.parquet",
        "year=2024/day=bad/p.parquet",
    ] {
        let (dt, _, props) = parse_hive_partition_metadata(path);
        assert_eq!(dt, y24, "{path}");
        assert_eq!(props.len(), 2, "{path}");
    }
    for path in ["year=future/p.parquet", "year=+2024/p.parquet"] {
        let (dt, _, props) = parse_hive_partition_metadata(path);
        assert_eq!(dt, None, "{path}");
        assert!(props.contains_key("year"), "{path}");
    }

    // Explicit date= takes precedence over year/month/day
    let (dt_override, cols2, mut props2) = parse_hive_partition_metadata(
        "year=2024/month=13/day=0/date=2024-05-01/collection=sentinel-2-l2a/\
             eo_cloud_cover=15/gsd=10.5/bad_float=NaN/mgrs=18TXL/\
             skip=__HIVE_DEFAULT_PARTITION__/=empty/empty=/collection=export.parquet",
    );
    let may1 = days_from_civil(2024, 5, 1) as i128 * NS_PER_DAY;
    assert_eq!(dt_override, Some((may1, may1 + NS_PER_DAY - 1)));
    assert_eq!(cols2, Some(vec!["sentinel-2-l2a".to_string()]));
    assert!(!props2.contains_key("skip"));
    infer_hive_types(std::iter::once(&mut props2));
    assert!(matches!(
        props2["month"].bound,
        Some(PropertyBound::Int(13, 13))
    ));
    assert!(matches!(
        props2["day"].bound,
        Some(PropertyBound::Int(0, 0))
    ));
    assert!(matches!(&props2["empty"].bound, Some(PropertyBound::StrValues(v)) if v == &[""]));
    assert!(matches!(
        props2.get("eo_cloud_cover").and_then(|s| s.bound.as_ref()),
        Some(PropertyBound::Int(15, 15))
    ));
    assert!(matches!(
        props2.get("gsd").and_then(|s| s.bound.as_ref()),
        Some(PropertyBound::StrValues(vals)) if vals == &["10.5"]
    ));
    assert!(matches!(
        props2.get("bad_float").and_then(|s| s.bound.as_ref()),
        Some(PropertyBound::StrValues(vals)) if vals == &["NaN"]
    ));
    assert!(matches!(
        props2.get("mgrs").and_then(|s| s.bound.as_ref()),
        Some(PropertyBound::StrValues(vals)) if vals == &["18TXL"]
    ));
}

#[test]
fn parse_property_bound_value_covers_objects_arrays_scalars_and_errors() {
    // Discrete string values
    let s = parse_property_bound_value(
        "platform",
        &json!({"values": ["s2a", "s2b"], "null_count": 2}),
        Some(10),
    )
    .unwrap();
    assert!(matches!(
        s.bound,
        Some(PropertyBound::StrValues(ref vals)) if vals == &["s2a", "s2b"]
    ));
    assert_eq!(s.null_count, Some(2));
    assert_eq!(s.num_rows, Some(10));

    // lower_bound / upper_bound aliases with floats + reversed float rejection
    let f = parse_property_bound_value(
        "eo:cloud_cover",
        &json!({"lower_bound": 0.5, "upper_bound": 12.5, "null_count": 0}),
        Some(5),
    )
    .unwrap();
    assert!(matches!(
        f.bound,
        Some(PropertyBound::Float(lo, hi)) if (lo - 0.5).abs() < 1e-12 && (hi - 12.5).abs() < 1e-12
    ));
    assert!(
        parse_property_bound_value("eo:cloud_cover", &json!({"min": 20.5, "max": 10.5}), None)
            .is_none()
    );

    // 2-element array for bools and datetime strings (date-only upper bound extends to end of day)
    let b = parse_property_bound_value("valid", &json!([false, true]), None).unwrap();
    assert!(matches!(b.bound, Some(PropertyBound::Bool(false, true))));

    // Multi-value datetime string bounds stay StrRange; single-value constant promotes to TimestampNs.
    let dt_range =
        parse_property_bound_value("datetime", &json!(["2024-06-01", "2024-06-02"]), None).unwrap();
    assert!(matches!(
        dt_range.bound,
        Some(PropertyBound::StrRange(ref a, ref b)) if a == "2024-06-01" && b == "2024-06-02"
    ));
    let dt_const = parse_property_bound_value("datetime", &json!("2024-06-01"), None).unwrap();
    let d1 = days_from_civil(2024, 6, 1) as i128 * NS_PER_DAY;
    assert!(matches!(
        dt_const.bound,
        Some(PropertyBound::TimestampNs(a, b)) if a == d1 && b == d1 + NS_PER_DAY - 1
    ));

    // Non-datetime string uses StrRange
    let sr = parse_property_bound_value("mgrs", &json!(["10S", "18T"]), None).unwrap();
    assert!(matches!(
        sr.bound,
        Some(PropertyBound::StrRange(ref a, ref b)) if a == "10S" && b == "18T"
    ));

    // Scalar literal produces tight [v, v] with null_count = 0
    let sc = parse_property_bound_value("zoom", &json!(12), Some(3)).unwrap();
    assert!(matches!(sc.bound, Some(PropertyBound::Int(12, 12))));
    assert_eq!(sc.null_count, Some(0));

    // Mismatched types rejected
    assert!(parse_property_bound_value("x", &json!([1, "two"]), None).is_none());
}

#[test]
fn parse_json_manifest_valid_and_error_cases() {
    let manifest = json!({
        "bounds": [-10.0, -5.0, 20.0, 15.0],
        "assets": ["visual", "nir"],
        "partitions": [
            {
                "uri": "part0.parquet",
                "bbox": [-10.0, -5.0, 0.0, 5.0],
                "datetime": "2024-06-01T00:00:00Z/2024-06-30T00:00:00Z",
                "collections": ["s2", "l8"],
                "num_rows": 100,
                "properties_bounds": {
                    "eo:cloud_cover": {"min": 0, "max": 25}
                }
            },
            {
                "href": "./sub/part1.parquet",
                "collection": "s2",
                "num_rows": 50
            }
        ]
    });
    let (kind, parts, bounds, assets) =
        parse_json_manifest("https://cdn.example/cat/manifest.json", true, &manifest).unwrap();
    assert_eq!(kind, CatalogSourceKind::JsonManifest);
    assert_eq!(bounds, Some([-10.0, -5.0, 20.0, 15.0]));
    assert_eq!(assets, vec!["visual", "nir"]);
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].uri, "https://cdn.example/cat/part0.parquet");
    assert_eq!(
        parts[0].bbox_wgs84,
        SpatialBoundEvidence::KnownOuterBound([-10.0, -5.0, 0.0, 5.0])
    );
    assert!(parts[0].datetime_ns.is_some());
    assert_eq!(
        parts[0].collections,
        Some(vec!["s2".to_string(), "l8".to_string()])
    );
    assert!(matches!(
        parts[0]
            .properties_bounds
            .get("eo:cloud_cover")
            .and_then(|s| s.bound.as_ref()),
        Some(PropertyBound::Int(0, 25))
    ));
    assert_eq!(parts[1].uri, "https://cdn.example/cat/sub/part1.parquet");
    assert_eq!(parts[1].collections, Some(vec!["s2".to_string()]));

    // Error: missing partitions array
    assert!(matches!(
        parse_json_manifest("https://cdn.example/m.json", true, &json!({})),
        Err(CatalogError::BadRequest(_))
    ));
    // Error: non-object partition item
    assert!(matches!(
        parse_json_manifest(
            "https://cdn.example/m.json",
            true,
            &json!({"partitions": ["bad"]})
        ),
        Err(CatalogError::BadRequest(_))
    ));
    // Error: missing uri/href/url/path
    assert!(matches!(
        parse_json_manifest(
            "https://cdn.example/m.json",
            true,
            &json!({"partitions": [{"num_rows": 1}]})
        ),
        Err(CatalogError::BadRequest(_))
    ));
    // Error: remote manifest referencing local path blocked by SSRF guard
    assert!(matches!(
        parse_json_manifest(
            "https://cdn.example/m.json",
            true,
            &json!({"partitions": [{"path": "/etc/passwd"}]}),
        ),
        Err(CatalogError::Io(IoError::Forbidden(_)))
    ));
}

#[test]
fn is_iceberg_metadata_checks_format_version_and_table_keys() {
    assert!(is_iceberg_metadata(
        &json!({"format-version": 2, "snapshots": []})
    ));
    assert!(is_iceberg_metadata(
        &json!({"format-version": 2, "current-snapshot-id": 1})
    ));
    assert!(is_iceberg_metadata(
        &json!({"format-version": 1, "partition-spec": []})
    ));
    assert!(is_iceberg_metadata(
        &json!({"format-version": 2, "partition-specs": []})
    ));
    assert!(!is_iceberg_metadata(&json!({"snapshots": []})));
    assert!(!is_iceberg_metadata(&json!({"format-version": 2})));
}

#[tokio::test]
async fn parse_iceberg_metadata_inline_bounds_transforms_and_manifests() {
    let store = MemoryByteStore::new();

    // 1) Inline data-files with nested bbox struct, timestamptz/date bounds, and partition transforms
    let meta = json!({
        "format-version": 2,
        "location": "https://cdn.example/warehouse/stac",
        "current-schema-id": 1,
        "schemas": [{
            "schema-id": 1,
            "fields": [
                {"id": 1, "name": "datetime", "type": "timestamptz"},
                {"id": 2, "name": "acq_date", "type": "date"},
                {"id": 3, "name": "bbox", "type": {
                    "type": "struct",
                    "fields": [
                        {"id": 10, "name": "xmin", "type": "double"},
                        {"id": 11, "name": "ymin", "type": "double"},
                        {"id": 12, "name": "xmax", "type": "double"},
                        {"id": 13, "name": "ymax", "type": "double"}
                    ]
                }}
            ]
        }],
        "default-spec-id": 0,
        "partition-specs": [{
            "spec-id": 0,
            "fields": [
                {"name": "dt_year", "source-id": 1, "transform": "year"},
                {"name": "collection", "source-id": 99, "transform": "identity"}
            ]
        }],
        "refs": {"main": {"snapshot-id": 42}},
        "snapshots": [
            {"snapshot-id": 10, "data-files": []},
            {
                "snapshot-id": 42,
                "data-files": [
                    {
                        "file_path": "data/p0.parquet",
                        "record_count": 25,
                        "partition": [54, "sentinel-2"],
                        "null_value_counts": {"1": 0, "2": 1, "10": 0, "11": 0, "12": 0, "13": 0},
                        "nan_value_counts": {"10": 0, "11": 0, "12": 0, "13": 0},
                        "lower_bounds": {
                            "1": 1_700_000_000_000_000i64,
                            "2": 19723,
                            "10": -5.0,
                            "11": 10.0,
                            "12": -1.0,
                            "13": 12.0
                        },
                        "upper_bounds": {
                            "1": 1_700_000_100_000_000i64,
                            "2": 19724,
                            "10": 0.0,
                            "11": 11.0,
                            "12": 4.0,
                            "13": 15.0
                        }
                    },
                    {
                        "file_path": "data/p1.parquet",
                        "record_count": 5,
                        "partition": {"dt_year": 2024, "collection": "landsat"}
                    }
                ]
            }
        ]
    });

    let parts = parse_iceberg_metadata(
        &store,
        "https://cdn.example/warehouse/stac/metadata/v1.metadata.json",
        true,
        &meta,
    )
    .await
    .unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(
        parts[0].uri,
        "https://cdn.example/warehouse/stac/data/p0.parquet"
    );
    assert_eq!(parts[0].num_rows, Some(25));
    assert_eq!(
        parts[0].bbox_wgs84,
        SpatialBoundEvidence::Unknown // max(xmin) = 0 exceeds min(xmax) = -1
    );
    assert_eq!(
        parts[0].datetime_ns,
        Some((1_700_000_000_000_000_000, 1_700_000_100_000_000_000))
    );
    assert_eq!(parts[0].collections, Some(vec!["sentinel-2".to_string()]));
    assert!(matches!(
        parts[0]
            .properties_bounds
            .get("acq_date")
            .and_then(|s| s.bound.as_ref()),
        Some(PropertyBound::TimestampNs(a, b))
            if *a == 19723 * NS_PER_DAY && *b == 19725 * NS_PER_DAY - 1
    ));

    // Second partition gets full calendar year 2024 from dt_year transform
    let y24_start = days_from_civil(2024, 1, 1) as i128 * NS_PER_DAY;
    let y24_end = days_from_civil(2025, 1, 1) as i128 * NS_PER_DAY - 1;
    assert_eq!(parts[1].datetime_ns, Some((y24_start, y24_end)));
    assert_eq!(parts[1].collections, Some(vec!["landsat".to_string()]));

    // 2) JSON manifest-list -> JSON manifest file resolution via ByteStore
    store.insert(
        "https://cdn.example/warehouse/stac/snap-1.json",
        serde_json::to_vec(&json!({
            "manifests": [{"manifest_path": "m0.json"}]
        }))
        .unwrap(),
    );
    store.insert(
        "https://cdn.example/warehouse/stac/m0.json",
        serde_json::to_vec(&json!({
            "entries": [
                {"status": 0, "data_file": {"file_path": "data/from_manifest.parquet", "record_count": 7}},
                {"status": 1, "data_file": {"file_path": "data/added.parquet", "record_count": 3}},
                {"status": 2, "data_file": {"file_path": "data/deleted_num.parquet", "record_count": 9}},
                {"status": "DELETED", "data_file": {"file_path": "data/deleted_str.parquet", "record_count": 4}}
            ]
        }))
        .unwrap(),
    );
    let ml_meta = json!({
        "format-version": 2,
        "location": "https://cdn.example/warehouse/stac/",
        "current-snapshot-id": 1,
        "snapshots": [{"snapshot-id": 1, "manifest-list": "snap-1.json"}]
    });
    let ml_parts = parse_iceberg_metadata(
        &store,
        "https://cdn.example/warehouse/stac/metadata.json",
        true,
        &ml_meta,
    )
    .await
    .unwrap();
    assert_eq!(ml_parts.len(), 2);
    assert_eq!(
        ml_parts[0].uri,
        "https://cdn.example/warehouse/stac/data/from_manifest.parquet"
    );
    assert_eq!(ml_parts[0].num_rows, Some(7));
    assert_eq!(
        ml_parts[1].uri,
        "https://cdn.example/warehouse/stac/data/added.parquet"
    );
    assert_eq!(ml_parts[1].num_rows, Some(3));

    // Live delete file (content != 0 / "DATA") rejected explicitly.
    store.insert(
        "https://cdn.example/warehouse/stac/m_del.json",
        serde_json::to_vec(&json!({
            "entries": [{"status": 1, "data_file": {"content": 1, "file_path": "data/pos_del.parquet"}}]
        }))
        .unwrap(),
    );
    store.insert(
        "https://cdn.example/warehouse/stac/snap-del.json",
        serde_json::to_vec(&json!({"manifests": [{"manifest_path": "m_del.json"}]})).unwrap(),
    );
    let del_meta = json!({
        "format-version": 2,
        "location": "https://cdn.example/warehouse/stac/",
        "current-snapshot-id": 1,
        "snapshots": [{"snapshot-id": 1, "manifest-list": "snap-del.json"}]
    });
    assert!(matches!(
        parse_iceberg_metadata(
            &store,
            "https://cdn.example/warehouse/stac/metadata.json",
            true,
            &del_meta
        )
        .await,
        Err(CatalogError::BadRequest(_))
    ));

    // 3) Avro manifest-list rejected with clear BadRequest
    let avro_meta = json!({
        "format-version": 2,
        "location": "https://cdn.example/warehouse/stac/",
        "current-snapshot-id": 1,
        "snapshots": [{"snapshot-id": 1, "manifest-list": "snap-1.avro?sig=abc"}]
    });
    assert!(matches!(
        parse_iceberg_metadata(
            &store,
            "https://cdn.example/warehouse/stac/metadata.json",
            true,
            &avro_meta,
        )
        .await,
        Err(CatalogError::BadRequest(_))
    ));

    // 4) Empty snapshots returns empty partition list
    let empty_meta = json!({"format-version": 2, "snapshots": []});
    assert!(
        parse_iceberg_metadata(&store, "https://cdn.example/m.json", true, &empty_meta)
            .await
            .unwrap()
            .is_empty()
    );

    // 5) Remote Iceberg metadata with local location rejected
    let ssrf_meta = json!({
        "format-version": 2,
        "location": "file:///etc/",
        "snapshots": []
    });
    assert!(matches!(
        parse_iceberg_metadata(&store, "https://cdn.example/m.json", true, &ssrf_meta).await,
        Err(CatalogError::Io(IoError::Forbidden(_)))
    ));
}

#[test]
fn union_partition_bounds_and_sum_partition_rows_edge_cases() {
    assert_eq!(union_partition_bounds(&[]), SpatialBoundEvidence::Empty);
    assert_eq!(
        union_partition_bounds(&[make_part(SpatialBoundEvidence::Unknown, None)]),
        SpatialBoundEvidence::Unknown
    );
    assert_eq!(
        union_partition_bounds(&[
            make_part(
                SpatialBoundEvidence::KnownOuterBound([-10.0, 2.0, 5.0, 8.0]),
                Some(10)
            ),
            make_part(SpatialBoundEvidence::Unknown, Some(5)),
            make_part(
                SpatialBoundEvidence::KnownOuterBound([-2.0, -4.0, 12.0, 6.0]),
                Some(20)
            ),
        ]),
        SpatialBoundEvidence::Unknown
    );
    assert_eq!(
        union_partition_bounds(&[
            make_part(
                SpatialBoundEvidence::KnownOuterBound([-10.0, 2.0, 5.0, 8.0]),
                Some(10)
            ),
            make_part(SpatialBoundEvidence::Empty, Some(0)),
            make_part(
                SpatialBoundEvidence::KnownOuterBound([-2.0, -4.0, 12.0, 6.0]),
                Some(20)
            ),
        ]),
        SpatialBoundEvidence::KnownOuterBound([-10.0, -4.0, 12.0, 8.0])
    );

    assert_eq!(sum_partition_rows(&[]), Some(0));
    assert_eq!(
        sum_partition_rows(&[
            make_part(SpatialBoundEvidence::Unknown, Some(10)),
            make_part(SpatialBoundEvidence::Unknown, Some(25)),
        ]),
        Some(35)
    );
    assert_eq!(
        sum_partition_rows(&[
            make_part(SpatialBoundEvidence::Unknown, Some(10)),
            make_part(SpatialBoundEvidence::Unknown, None),
        ]),
        None
    );
}

#[tokio::test]
async fn open_parquet_partition_handles_not_found_and_no_suffix_fallback() {
    let mem = MemoryByteStore::new();
    let no_suffix = NoSuffixStore(mem.clone());

    // Missing file -> NotFound via get_size() == Ok(None)
    assert!(matches!(
        open_parquet_partition(&no_suffix, "https://cdn.example/missing.parquet").await,
        Err(CatalogError::NotFound(_))
    ));

    // Valid STAC-GeoParquet opened via get_size + get_range fallback
    let (parquet_bytes, _) = super::super::test_fixtures::build_custom_stac_geoparquet(&[(
        [-10.0, -5.0, 10.0, 5.0],
        "https://cdn.example/scene.tif",
    )]);
    mem.insert("https://cdn.example/valid.parquet", parquet_bytes);

    let opened = open_parquet_partition(&no_suffix, "https://cdn.example/valid.parquet")
        .await
        .unwrap();
    assert_eq!(opened.meta().num_rows(), 1);
    assert_eq!(
        opened.bounds_wgs84,
        SpatialBoundEvidence::KnownOuterBound([-10.0, -5.0, 10.0, 5.0])
    );
    assert!(opened.bbox_cols.is_some());
}

#[test]
fn hive_numeric_types_span_files() {
    let mut a = parse_hive_partition_metadata("x=1/y=123/z=001/w=-5/a.parquet").2;
    let mut b = parse_hive_partition_metadata("x=1.5/y=A/z=002/w=7/b.parquet").2;
    infer_hive_types([&mut a, &mut b].into_iter());
    assert!(matches!(&a["x"].bound, Some(PropertyBound::StrValues(v)) if v == &["1"]));
    assert!(matches!(&b["x"].bound, Some(PropertyBound::StrValues(v)) if v == &["1.5"]));
    assert!(matches!(&a["y"].bound, Some(PropertyBound::StrValues(v)) if v == &["123"]));
    assert!(matches!(a["z"].bound, Some(PropertyBound::Int(1, 1))));
    assert!(matches!(b["z"].bound, Some(PropertyBound::Int(2, 2))));
    assert!(matches!(a["w"].bound, Some(PropertyBound::Int(-5, -5))));

    // None of these spellings is an i64, so each column stays a string.
    for value in ["1e5", "+5", "NaN", "9223372036854775808"] {
        let path = format!("x={value}/p.parquet");
        let mut props = parse_hive_partition_metadata(&path).2;
        infer_hive_types(std::iter::once(&mut props));
        assert!(
            matches!(&props["x"].bound, Some(PropertyBound::StrValues(v)) if v == &[value]),
            "{value}"
        );
    }
}
