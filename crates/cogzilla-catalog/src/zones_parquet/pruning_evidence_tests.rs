use std::collections::HashMap;

use super::*;
use crate::parquet_fixture::writer::{
    GeoParquetSpec, ParquetWriterOptions, WriteColumn, WriteColumnData, encode_wkb_bbox_polygon,
    encode_wkb_point, write_geoparquet,
};
use crate::parquet_fixture::{
    FixtureChunk, FixtureColumnOrders, FixtureSchema, ParquetFixtureBuilder,
};
use cogzilla_io::MemoryByteStore;
use parqour::{CompressionCodec, Encoding, Repetition};

fn encode_wkb_rect(bb: [f64; 4]) -> Vec<u8> {
    encode_wkb_bbox_polygon(bb)
}

/// Build a custom GeoParquet file with per-row-group control over whether bbox stats are
/// emitted, and optional `column_orders` (all `Undefined` when `undefined_column_orders = true`).
fn build_custom_zonal_geoparquet(
    rows_per_rg: &[([f64; 4], [f64; 4], &str, bool)], // (bbox_col_val, geom_bb, id, emit_bbox_stats)
    undefined_column_orders: bool,
) -> Vec<u8> {
    let mut fb = ParquetFixtureBuilder::new();
    let push_plain = |fb: &mut ParquetFixtureBuilder,
                      chunks: &mut Vec<FixtureChunk>,
                      pt: PhysicalType,
                      path: &[&str],
                      raw: &[u8],
                      min_max: Option<(Vec<u8>, Vec<u8>)>| {
        let (pg, uncomp, comp) =
            crate::parquet_fixture::writer::wrap_data_page_v1(raw.len(), raw, 1, Encoding::Plain);
        let offset = fb.write_page_bytes(&pg);
        let (min_value, max_value) = match min_max {
            Some((mn, mx)) => (Some(mn), Some(mx)),
            None => (None, None),
        };
        chunks.push(FixtureChunk {
            pt,
            path: path.iter().map(|s| (*s).to_string()).collect(),
            codec: CompressionCodec::Uncompressed,
            encoding: Encoding::Plain,
            offset,
            uncomp,
            comp,
            num_values: 1,
            min_value,
            max_value,
            null_count: Some(0),
        });
    };
    for &(bbox_val, geom_bb, id, emit_stats) in rows_per_rg {
        let rg_start = fb.len();
        let mut chunks = Vec::new();
        let wkb = encode_wkb_rect(geom_bb);
        let mut graw = Vec::with_capacity(4 + wkb.len());
        graw.extend_from_slice(&(wkb.len() as u32).to_le_bytes());
        graw.extend_from_slice(&wkb);
        push_plain(
            &mut fb,
            &mut chunks,
            PhysicalType::ByteArray,
            &["geometry"],
            &graw,
            None,
        );
        for (name, v) in [
            ("xmin", bbox_val[0]),
            ("ymin", bbox_val[1]),
            ("xmax", bbox_val[2]),
            ("ymax", bbox_val[3]),
        ] {
            let raw = v.to_le_bytes();
            let mm = emit_stats.then(|| (raw.to_vec(), raw.to_vec()));
            push_plain(
                &mut fb,
                &mut chunks,
                PhysicalType::Double,
                &["bbox", name],
                &raw,
                mm,
            );
        }
        let mut iraw = Vec::with_capacity(4 + id.len());
        iraw.extend_from_slice(&(id.len() as u32).to_le_bytes());
        iraw.extend_from_slice(id.as_bytes());
        push_plain(
            &mut fb,
            &mut chunks,
            PhysicalType::ByteArray,
            &["id"],
            &iraw,
            None,
        );
        fb.push_row_group(rg_start, 1, 128, chunks);
    }
    fb.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 3),
        FixtureSchema::leaf("geometry", PhysicalType::ByteArray, Repetition::Required),
        FixtureSchema::group("bbox", Repetition::Required, 4),
        FixtureSchema::leaf("xmin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("xmax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("id", PhysicalType::ByteArray, Repetition::Required),
    ]);
    // GeoParquet metadata intentionally omits file-level "bbox"
    fb.add_kv(
        "geo",
        serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": { "geometry": { "encoding": "WKB", "geometry_types": ["Polygon"] } }
        })
        .to_string(),
    );
    if undefined_column_orders {
        fb.set_column_orders(FixtureColumnOrders::Undefined(6));
    }
    fb.finish().0
}

async fn drain_ids(mut stream: GeoparquetFeatureStream<MemoryByteStore>) -> Vec<String> {
    let mut ids = Vec::new();
    while let Some(batch) = stream.next_batch().await.unwrap() {
        for f in batch {
            if let Some(ZoneValue::String(s)) = f.id {
                ids.push(s);
            }
        }
    }
    ids
}

#[tokio::test]
async fn zonal_unknown_rg_stats_agrees_with_unpruned_scan_1697() {
    let bytes = build_custom_zonal_geoparquet(
        &[
            (
                [100.0, 10.0, 110.0, 20.0],
                [100.0, 10.0, 110.0, 20.0],
                "far",
                true,
            ),
            ([-1.0, -1.0, 1.0, 1.0], [-1.0, -1.0, 1.0, 1.0], "hit", false),
        ],
        false,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://zonal_partial.parquet", bytes);

    let src =
        GeoparquetZoneSource::open_with_store(store.clone(), "mem://zonal_partial.parquet", 0)
            .await
            .unwrap();
    assert_eq!(src.file_bbox(), None);
    assert_eq!(src.file_bounds_evidence(), SpatialBoundEvidence::Unknown);

    let pruned_ids = drain_ids(
        src.prepare_query(Some([-5.0, -5.0, 5.0, 5.0]), Some("id"), None, 100)
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(pruned_ids, vec!["hit".to_string()]);

    let src_all = GeoparquetZoneSource::open_with_store(store, "mem://zonal_partial.parquet", 0)
        .await
        .unwrap();
    let all_ids = drain_ids(
        src_all
            .prepare_query(None, Some("id"), None, 100)
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(all_ids, vec!["far".to_string(), "hit".to_string()]);
}

#[tokio::test]
async fn zonal_null_bbox_row_with_valid_wkb_is_not_pruned_1697() {
    let cols = [
        WriteColumn::required(
            "id",
            WriteColumnData::Utf8(vec![
                Some("outside".into()),
                Some("null_bbox_hit".into()),
                Some("inverted_hit".into()),
            ]),
        ),
        WriteColumn::optional(
            "xmin",
            WriteColumnData::Float64(vec![Some(100.0), None, Some(50.0)]),
        ),
        WriteColumn::optional(
            "ymin",
            WriteColumnData::Float64(vec![Some(10.0), None, Some(0.0)]),
        ),
        WriteColumn::optional(
            "xmax",
            WriteColumnData::Float64(vec![Some(110.0), None, Some(-50.0)]),
        ),
        WriteColumn::optional(
            "ymax",
            WriteColumnData::Float64(vec![Some(20.0), None, Some(0.0)]),
        ),
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![
                Some(encode_wkb_point(105.0, 15.0)),
                Some(encode_wkb_point(0.0, 0.0)),
                Some(encode_wkb_point(1.0, 1.0)),
            ]),
        ),
    ];
    let geo = GeoParquetSpec::default()
        .with_geometry_types(["Point"])
        .without_bbox_column();
    let bytes = crate::parquet_fixture::writer::write_geoparquet_raw_meta(
        &cols,
        &geo,
        ParquetWriterOptions::default(),
    )
    .unwrap();
    let store = MemoryByteStore::new();
    store.insert("mem://zonal_null_bbox.parquet", bytes);

    let src = GeoparquetZoneSource::open_with_store(store, "mem://zonal_null_bbox.parquet", 0)
        .await
        .unwrap();
    assert_eq!(src.file_bounds_evidence(), SpatialBoundEvidence::Unknown);
    let ids = drain_ids(
        src.prepare_query(Some([-5.0, -5.0, 5.0, 5.0]), Some("id"), None, 100)
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(ids, ["null_bbox_hit", "inverted_hit"]);
}

#[tokio::test]
async fn zonal_respects_undefined_column_order_for_bbox_stats_1697() {
    // Bbox stats claim [100, 10, 110, 20] (outside query), but FileMetaData.column_orders
    // marks every column as ColumnOrder::Undefined, so the stats MUST NOT be trusted to prune.
    let bytes = build_custom_zonal_geoparquet(
        &[(
            [100.0, 10.0, 110.0, 20.0],
            [100.0, 10.0, 110.0, 20.0],
            "r0",
            true,
        )],
        true,
    );
    let store = MemoryByteStore::new();
    store.insert("mem://zonal_undef_order.parquet", bytes);

    let src = GeoparquetZoneSource::open_with_store(store, "mem://zonal_undef_order.parquet", 0)
        .await
        .unwrap();
    assert_eq!(src.file_bbox(), None);
    assert_eq!(src.file_bounds_evidence(), SpatialBoundEvidence::Unknown);
    let stream = src
        .prepare_query(Some([-5.0, -5.0, 5.0, 5.0]), Some("id"), None, 100)
        .await
        .unwrap();
    // RG0 must NOT have been pruned by footer stats (matched_count_hint is None, not Some(0)).
    assert_eq!(stream.matched_count_hint(), None);
}

#[derive(Clone)]
struct VersionedZoneStore {
    objects: std::sync::Arc<std::sync::RwLock<HashMap<String, (Bytes, String)>>>,
}

impl VersionedZoneStore {
    fn new() -> Self {
        Self {
            objects: std::sync::Arc::new(std::sync::RwLock::new(HashMap::new())),
        }
    }

    fn insert(&self, uri: impl Into<String>, bytes: impl Into<Bytes>, etag: &str) {
        self.objects
            .write()
            .unwrap()
            .insert(uri.into(), (bytes.into(), etag.to_string()));
    }
}

impl ByteStore for VersionedZoneStore {
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl std::future::Future<Output = Result<cogzilla_io::RangeResponse, IoError>>
    + cogzilla_io::MaybeSend {
        let objects = std::sync::Arc::clone(&self.objects);
        let uri_owned = uri.to_string();
        async move {
            let guard = objects.read().unwrap();
            let Some((data, etag)) = guard.get(&uri_owned) else {
                return Err(IoError::HttpStatus {
                    status: 404,
                    url: uri_owned,
                });
            };
            let total = data.len() as u64;
            let s = usize::try_from(offset)
                .unwrap_or(usize::MAX)
                .min(data.len());
            let e = usize::try_from(offset.saturating_add(len))
                .unwrap_or(usize::MAX)
                .min(data.len());
            let slice = if s < e {
                data.slice(s..e)
            } else {
                Bytes::new()
            };
            Ok(cogzilla_io::RangeResponse {
                bytes: slice,
                etag: Some(etag.clone()),
                last_modified: None,
                total_size: Some(total),
            })
        }
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl std::future::Future<Output = Result<Option<cogzilla_io::RangeResponse>, IoError>>
    + cogzilla_io::MaybeSend {
        let objects = std::sync::Arc::clone(&self.objects);
        let uri_owned = uri.to_string();
        async move {
            let guard = objects.read().unwrap();
            let Some((data, etag)) = guard.get(&uri_owned) else {
                return Err(IoError::HttpStatus {
                    status: 404,
                    url: uri_owned,
                });
            };
            let total = data.len() as u64;
            let n = usize::try_from(suffix_len)
                .unwrap_or(usize::MAX)
                .min(data.len());
            let slice = data.slice(data.len() - n..);
            Ok(Some(cogzilla_io::RangeResponse {
                bytes: slice,
                etag: Some(etag.clone()),
                last_modified: None,
                total_size: Some(total),
            }))
        }
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl std::future::Future<Output = Result<Option<u64>, IoError>> + cogzilla_io::MaybeSend
    {
        let objects = std::sync::Arc::clone(&self.objects);
        let uri_owned = uri.to_string();
        async move {
            Ok(objects
                .read()
                .unwrap()
                .get(&uri_owned)
                .map(|(b, _)| b.len() as u64))
        }
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl std::future::Future<Output = Result<Bytes, IoError>> + cogzilla_io::MaybeSend {
        let objects = std::sync::Arc::clone(&self.objects);
        let uri_owned = uri.to_string();
        async move {
            let guard = objects.read().unwrap();
            let Some((data, _)) = guard.get(&uri_owned) else {
                return Err(IoError::HttpStatus {
                    status: 404,
                    url: uri_owned,
                });
            };
            if data.len() > max_bytes {
                return Err(IoError::ResponseTooLarge {
                    limit: max_bytes,
                    actual: Some(data.len() as u64),
                });
            }
            Ok(data.clone())
        }
    }
}

fn build_two_rg_large_zonal_geoparquet(
    bbox_rg0: [f64; 4],
    bbox_rg1: [f64; 4],
    id0: &str,
    id1: &str,
    pad_byte: u8,
) -> Vec<u8> {
    // Two row groups (1 row per RG), each with a 96 KiB uncompressed pad column so BOTH
    // row groups' geometry/id/bbox columns sit well before `file_size - 64 KiB`.
    let pad0 = vec![pad_byte; 96 * 1024];
    let pad1 = vec![pad_byte; 96 * 1024];
    let cols = [
        WriteColumn::required(
            "id",
            WriteColumnData::Utf8(vec![Some(id0.to_string()), Some(id1.to_string())]),
        ),
        WriteColumn::required(
            "bbox",
            WriteColumnData::BboxStruct(vec![bbox_rg0, bbox_rg1]),
        ),
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![
                Some(encode_wkb_point(
                    0.5 * (bbox_rg0[0] + bbox_rg0[2]),
                    0.5 * (bbox_rg0[1] + bbox_rg0[3]),
                )),
                Some(encode_wkb_point(
                    0.5 * (bbox_rg1[0] + bbox_rg1[2]),
                    0.5 * (bbox_rg1[1] + bbox_rg1[3]),
                )),
            ]),
        ),
        WriteColumn::required("pad", WriteColumnData::Binary(vec![Some(pad0), Some(pad1)])),
    ];
    let file_bbox = [
        bbox_rg0[0].min(bbox_rg1[0]),
        bbox_rg0[1].min(bbox_rg1[1]),
        bbox_rg0[2].max(bbox_rg1[2]),
        bbox_rg0[3].max(bbox_rg1[3]),
    ];
    let geo = GeoParquetSpec::default()
        .with_geometry_types(["Point"])
        .with_bbox(file_bbox);
    let opts = ParquetWriterOptions {
        compression: parqour::CompressionCodec::Uncompressed,
        row_group_size: 1,
        ..ParquetWriterOptions::default()
    };
    write_geoparquet(&cols, &geo, opts).unwrap()
}

#[tokio::test]
async fn zonal_revision_pinning_surfaces_source_changed_on_equal_size_and_moved_bounds_1701() {
    let uri = "https://zones.example/zones.parquet";
    let bytes_a = build_two_rg_large_zonal_geoparquet(
        [0.0, 0.0, 5.0, 5.0],
        [5.0, 5.0, 10.0, 10.0],
        "rev-a-0",
        "rev-a-1",
        b'A',
    );
    let bytes_b_equal = build_two_rg_large_zonal_geoparquet(
        [0.0, 0.0, 5.0, 5.0],
        [5.0, 5.0, 10.0, 10.0],
        "rev-b-0",
        "rev-b-1",
        b'B',
    );
    let bytes_b_moved = build_two_rg_large_zonal_geoparquet(
        [50.0, 50.0, 55.0, 55.0],
        [55.0, 55.0, 60.0, 60.0],
        "rev-c-0",
        "rev-c-1",
        b'C',
    );

    assert_eq!(bytes_a.len(), bytes_b_equal.len());
    assert!(bytes_a.len() > parqour::ParquetFile::TAIL_HINT as usize + 65536);

    let store = VersionedZoneStore::new();

    // Case 1: Mid-stream mutation after yielding RG 0 from revision A -> next_batch() on RG 1
    // must surface SourceChanged rather than splicing A's RG 0 with B's RG 1.
    store.insert(uri, bytes_a.clone(), "\"etag-a\"");
    let src = GeoparquetZoneSource::open_with_store(store.clone(), uri, 0)
        .await
        .unwrap();
    let mut stream = src
        .prepare_query(Some([0.0, 0.0, 10.0, 10.0]), Some("id"), None, 100)
        .await
        .unwrap();
    let batch0 = stream
        .next_batch()
        .await
        .unwrap()
        .expect("RG 0 yields batch");
    assert_eq!(batch0.len(), 1);
    assert_eq!(batch0[0].id, Some(ZoneValue::String("rev-a-0".into())));

    store.insert(uri, bytes_b_equal.clone(), "\"etag-b\"");
    let err = stream
        .next_batch()
        .await
        .expect_err("mid-stream equal-sized replacement must surface SourceChanged");
    assert!(
        matches!(err.root(), IoError::SourceChanged { .. }),
        "expected SourceChanged, got {err:?}"
    );

    // Case 2: Pause immediately after opening A, replace with equal-sized B -> first read
    // outside cached tail surfaces SourceChanged.
    store.insert(uri, bytes_a.clone(), "\"etag-a2\"");
    let src2 = GeoparquetZoneSource::open_with_store(store.clone(), uri, 0)
        .await
        .unwrap();
    let mut stream2 = src2
        .prepare_query(Some([0.0, 0.0, 10.0, 10.0]), Some("id"), None, 100)
        .await
        .unwrap();
    store.insert(uri, bytes_b_equal, "\"etag-b2\"");
    let err2 = stream2
        .next_batch()
        .await
        .expect_err("post-open equal-sized replacement must surface SourceChanged");
    assert!(
        matches!(err2.root(), IoError::SourceChanged { .. }),
        "expected SourceChanged, got {err2:?}"
    );

    // Case 3: Pause after opening A, replace with B whose bounds moved outside A's bounds ->
    // resuming read outside cached tail surfaces SourceChanged.
    store.insert(uri, bytes_a, "\"etag-a3\"");
    let src3 = GeoparquetZoneSource::open_with_store(store.clone(), uri, 0)
        .await
        .unwrap();
    let mut stream3 = src3
        .prepare_query(Some([0.0, 0.0, 10.0, 10.0]), Some("id"), None, 100)
        .await
        .unwrap();
    store.insert(uri, bytes_b_moved, "\"etag-c\"");
    let err3 = stream3
        .next_batch()
        .await
        .expect_err("post-open moved-bounds replacement must surface SourceChanged");
    assert!(
        matches!(err3.root(), IoError::SourceChanged { .. }),
        "expected SourceChanged, got {err3:?}"
    );
}

#[test]
fn wkb_rejects_mixed_srid_in_geometry_collection_1706() {
    let pt = ZoneGeometry::Point([10.5, -45.25]);
    let child_3857 = super::test_parquet_builder::encode_wkb(&pt, true, Some(3857));
    let child_4326 = super::test_parquet_builder::encode_wkb(&pt, true, Some(4326));

    // Mixed SRIDs across children inside a GeometryCollection -> explicit error.
    let mut mixed_gc = Vec::new();
    mixed_gc.push(1u8); // NDR
    mixed_gc.extend_from_slice(&7u32.to_le_bytes()); // GeometryCollection (no outer SRID)
    mixed_gc.extend_from_slice(&2u32.to_le_bytes()); // 2 children
    mixed_gc.extend_from_slice(&child_3857);
    mixed_gc.extend_from_slice(&child_4326);
    let err = wkb_to_zone_geometry(&mixed_gc)
        .expect_err("mixed EWKB SRIDs in GeometryCollection must error");
    assert!(
        err.to_string().contains("mixed EWKB SRID"),
        "unexpected error: {err}"
    );

    // Outer SRID conflicting with a child SRID -> explicit error.
    let mut outer_conflict = Vec::new();
    outer_conflict.push(1u8);
    outer_conflict.extend_from_slice(&(7u32 | 0x2000_0000).to_le_bytes());
    outer_conflict.extend_from_slice(&3857u32.to_le_bytes());
    outer_conflict.extend_from_slice(&1u32.to_le_bytes());
    outer_conflict.extend_from_slice(&child_4326);
    let err2 = wkb_to_zone_geometry(&outer_conflict)
        .expect_err("outer/child EWKB SRID conflict must error");
    assert!(
        err2.to_string().contains("mixed EWKB SRID"),
        "unexpected error: {err2}"
    );

    // Matching EWKB SRIDs across outer container and children succeed.
    let mut consistent_gc = Vec::new();
    consistent_gc.push(1u8);
    consistent_gc.extend_from_slice(&(7u32 | 0x2000_0000).to_le_bytes());
    consistent_gc.extend_from_slice(&3857u32.to_le_bytes());
    consistent_gc.extend_from_slice(&1u32.to_le_bytes());
    consistent_gc.extend_from_slice(&child_3857);
    let (_, consistent_srid) = wkb_to_zone_geometry(&consistent_gc).unwrap();
    assert_eq!(consistent_srid, Some(3857));
}

#[tokio::test]
async fn plain_parquet_defers_bbox_filter_for_embedded_ewkb_projected_srid_1706() {
    use super::test_parquet_builder::{
        GeoParquetBuildConfig, RowSpec, TestColKind, build_geoparquet, encode_wkb,
    };
    use cogzilla_io::MemoryByteStore;
    use std::sync::Arc;

    // EPSG:3857 and EPSG:900913 polygons in metre coordinates inside a plain Parquet file
    // with NO GeoParquet `"geo"` metadata and NO bbox columns.
    let poly = ZoneGeometry::Polygon(vec![vec![
        [1_002_000.0, 2_002_000.0],
        [1_014_000.0, 2_002_000.0],
        [1_014_000.0, 2_014_000.0],
        [1_002_000.0, 2_014_000.0],
        [1_002_000.0, 2_002_000.0],
    ]]);
    for srid in [3857u32, 900913u32] {
        let wkb = encode_wkb(&poly, true, Some(srid));
        let mut props = BTreeMap::new();
        props.insert("cls".to_string(), ZoneValue::Int(7));
        let row = RowSpec {
            wkb,
            bbox: None,
            props,
        };
        let cfg = GeoParquetBuildConfig {
            geom_col: "geometry",
            geo_json: None,
            include_bbox_cols: false,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        };
        let (bytes, _) = build_geoparquet(
            &[vec![row]],
            &[("cls", TestColKind::Int32 { signed: true })],
            &cfg,
        );
        let store = Arc::new(MemoryByteStore::new());
        store.insert("mem://plain_ewkb.parquet", bytes);

        let src = GeoparquetZoneSource::open_with_store(
            Arc::clone(&store),
            "mem://plain_ewkb.parquet",
            0,
        )
        .await
        .unwrap();
        assert!(src.geo_crs_state().is_none());

        // Passing a WGS84 degree query_bbox must NOT discard the projected EWKB row.
        let mut stream = src
            .prepare_query(
                Some([8.9, 17.6, 9.2, 17.9]),
                None,
                Some(&["cls".into()]),
                100,
            )
            .await
            .unwrap();
        let batch = stream
            .next_batch()
            .await
            .unwrap()
            .expect("projected EWKB row in plain Parquet must not be discarded");
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].srid, Some(srid));
        assert_eq!(batch[0].properties.get("cls"), Some(&ZoneValue::Int(7)));

        // A provably empty spatial filter must yield no rows (after column validation).
        let src_empty = GeoparquetZoneSource::open_with_store(store, "mem://plain_ewkb.parquet", 0)
            .await
            .unwrap();
        let mut empty_stream = src_empty
            .prepare_query(
                crate::zones::SpatialFilter::Empty,
                None,
                Some(&["cls".into()]),
                100,
            )
            .await
            .unwrap();
        assert!(empty_stream.next_batch().await.unwrap().is_none());
    }
}
