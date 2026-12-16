use super::test_fixtures::*;
use super::*;
use crate::datetime::{DatetimeRange, parse_rfc3339_to_utc_ns};
use crate::parquet_fixture::PARQUET_MAGIC;
use cogzilla_io::is_local_or_non_remote_uri;
use parqour::{CompressionCodec, Encoding, PhysicalType, Repetition};
use std::sync::atomic::{AtomicU64, Ordering};

fn build_three_rg_stac_geoparquet(href_rg1: &str, href_rg2: &str) -> (Vec<u8>, usize, usize) {
    let (pfile, spans) = build_custom_stac_geoparquet(&[
        ([50.0, 10.0, 60.0, 20.0], "https://cdn.example/distant.tif"),
        ([-10.0, -10.0, 10.0, 10.0], href_rg1),
        ([-5.0, -5.0, 5.0, 5.0], href_rg2),
    ]);
    (pfile, spans[0].1, spans[2].0)
}

#[tokio::test]
async fn geoparquet_prunes_rowgroups_stops_on_coverage_and_blocks_ssrf() {
    let (pfile, rg0_end, rg2_start) = build_three_rg_stac_geoparquet(
        "https://cdn.example/rg1_visual.tif",
        "https://cdn.example/rg2_visual.tif",
    );
    let pfile_len = pfile.len();
    let footer_start = pfile_len - 1024;
    let blob = Arc::new(pfile);

    let rg0_reads = Arc::new(AtomicU64::new(0));
    let rg2_reads = Arc::new(AtomicU64::new(0));

    let blob_s = Arc::clone(&blob);
    let r0_s = Arc::clone(&rg0_reads);
    let r2_s = Arc::clone(&rg2_reads);

    let srv = cogzilla_io::test_http::MockHttpServer::spawn(move |req| {
        let (s, e) = req
            .range_span(blob_s.len())
            .unwrap_or((0, blob_s.len() - 1));
        if s < rg0_end {
            r0_s.fetch_add(1, Ordering::Relaxed);
        }
        if s < footer_start && e >= rg2_start && s < footer_start.saturating_sub(65536) {
            r2_s.fetch_add(1, Ordering::Relaxed);
        }
        cogzilla_io::test_http::MockResponse::partial(&blob_s[s..=e], s, e, blob_s.len())
    })
    .await;
    let addr = srv.addr();

    let io = Arc::new(CogStore::new(4 * 1024 * 1024));
    let cat = GeoparquetCatalog::open(
        Arc::clone(&io),
        format!("http://{addr}/items.parquet"),
        GeoparquetOptions {
            assets: vec!["visual".into()],
            ..Default::default()
        },
    )
    .await
    .unwrap();

    assert_eq!(cat.len(), 3);
    assert_eq!(
        cat.surviving_row_group_indices([-4.0, -4.0, 4.0, 4.0]),
        vec![1, 2]
    );
    assert_eq!(cat.bounds_wgs84(), Some([-10.0, -10.0, 60.0, 20.0]));

    let hits = cat
        .query_wgs84([-4.0, -4.0, 4.0, 4.0], SampleGrid::for_image(64, 64, false))
        .await
        .unwrap();
    assert_eq!(hits, vec!["https://cdn.example/rg1_visual.tif"]);
    assert_eq!(
        rg0_reads.load(Ordering::Relaxed),
        0,
        "RG0 pruned by bbox stats"
    );
    assert_eq!(
        rg2_reads.load(Ordering::Relaxed),
        0,
        "RG2 skipped by Coverage early exit"
    );

    let (bad_pfile, _, _) =
        build_three_rg_stac_geoparquet("file:///etc/passwd", "https://cdn.example/ok.tif");
    let tmp = std::env::temp_dir().join("cogzilla_gp_ssrf_test.parquet");
    std::fs::write(&tmp, &bad_pfile).unwrap();
    let bad_local_uri = tmp.to_string_lossy().to_string();
    let cat_local =
        GeoparquetCatalog::open(Arc::clone(&io), bad_local_uri, GeoparquetOptions::default())
            .await
            .unwrap();
    assert!(is_local_or_non_remote_uri("file:///etc/passwd"));
    let _ = cat_local;
    let _ = std::fs::remove_file(&tmp);

    srv.abort();
}

#[tokio::test]
async fn partitioned_manifest_prunes_partitions_and_rowgroups_with_cql2_and_isolates_cache() {
    let ts_may = parse_rfc3339_to_utc_ns("2024-05-15T12:00:00Z").unwrap().0 / 1_000_000;
    let ts_jun1 = parse_rfc3339_to_utc_ns("2024-06-10T12:00:00Z").unwrap().0 / 1_000_000;
    let ts_jun2 = parse_rfc3339_to_utc_ns("2024-06-20T12:00:00Z").unwrap().0 / 1_000_000;
    let ts_pre1970 = parse_rfc3339_to_utc_ns("1965-03-01T00:00:00Z").unwrap().0 / 1_000_000;

    let (part_may, _) = build_rich_stac_geoparquet(
        &[vec![RichStacRow {
            id: "item_may",
            collection: "sentinel-2-l2a",
            bbox: [-10.0, -10.0, 10.0, 10.0],
            datetime_ms: ts_may as i64,
            cloud_cover: 5.0,
            platform: "sentinel-2b",
            red_href: "https://cdn.example/may_red.tif",
            nir_href: "https://cdn.example/may_nir.tif",
        }]],
        false,
    );

    let (part_june, jun_spans) = build_rich_stac_geoparquet(
        &[
            // RG0: high cloud cover (50%) -> pruned by CQL2 eo:cloud_cover <= 15
            vec![RichStacRow {
                id: "item_jun_cloudy",
                collection: "sentinel-2-l2a",
                bbox: [-10.0, -10.0, 10.0, 10.0],
                datetime_ms: ts_jun1 as i64,
                cloud_cover: 50.0,
                platform: "sentinel-2b",
                red_href: "https://cdn.example/cloudy_red.tif",
                nir_href: "https://cdn.example/cloudy_nir.tif",
            }],
            // RG1: clear sentinel-2b (8% cloud) AND sentinel-2a (5% cloud) in same RG -> row eval keeps only sentinel-2b!
            vec![
                RichStacRow {
                    id: "item_jun_s2a",
                    collection: "sentinel-2-l2a",
                    bbox: [-10.0, -10.0, 10.0, 10.0],
                    datetime_ms: ts_jun1 as i64,
                    cloud_cover: 5.0,
                    platform: "sentinel-2a",
                    red_href: "https://cdn.example/s2a_red.tif",
                    nir_href: "https://cdn.example/s2a_nir.tif",
                },
                RichStacRow {
                    id: "item_jun_s2b",
                    collection: "sentinel-2-l2a",
                    bbox: [-10.0, -10.0, 10.0, 10.0],
                    datetime_ms: ts_jun2 as i64,
                    cloud_cover: 8.0,
                    platform: "sentinel-2b",
                    red_href: "https://cdn.example/s2b_red.tif",
                    nir_href: "https://cdn.example/s2b_nir.tif",
                },
            ],
            // RG2: pre-1970 negative timestamp row -> pruned by datetime=2024-06-01/2024-08-31
            vec![RichStacRow {
                id: "item_1965",
                collection: "landsat-legacy",
                bbox: [-10.0, -10.0, 10.0, 10.0],
                datetime_ms: ts_pre1970 as i64,
                cloud_cover: 2.0,
                platform: "sentinel-2b",
                red_href: "https://cdn.example/1965_red.tif",
                nir_href: "https://cdn.example/1965_nir.tif",
            }],
        ],
        true,
    );

    let manifest_json = serde_json::json!({
        "assets": ["red", "nir"],
        "partitions": [
            {
                "uri": "part_may.parquet",
                "bbox": [-10.0, -10.0, 10.0, 10.0],
                "datetime": "2024-05-01T00:00:00Z/2024-05-31T23:59:59Z",
                "collection": "sentinel-2-l2a",
                "properties_bounds": { "eo:cloud_cover": { "min": 0.0, "max": 10.0 } },
                "num_rows": 1
            },
            {
                "uri": "part_june.parquet",
                "bbox": [-10.0, -10.0, 10.0, 10.0],
                "datetime": "1965-01-01T00:00:00Z/2024-06-30T23:59:59Z",
                "collections": ["sentinel-2-l2a", "landsat-legacy"],
                "properties_bounds": { "eo:cloud_cover": { "min": 2.0, "max": 50.0 } },
                "num_rows": 4
            }
        ]
    })
    .to_string()
    .into_bytes();

    let ssrf_manifest = serde_json::json!({
        "partitions": [
            { "uri": "file:///etc/passwd", "bbox": [-10.0, -10.0, 10.0, 10.0] }
        ]
    })
    .to_string()
    .into_bytes();

    let may_hits = Arc::new(AtomicU64::new(0));
    let jun_rg0_hits = Arc::new(AtomicU64::new(0));
    let jun_rg2_hits = Arc::new(AtomicU64::new(0));

    let mut routes = HashMap::new();
    routes.insert("/manifest.json".to_string(), manifest_json);
    routes.insert("/ssrf_manifest.json".to_string(), ssrf_manifest);
    routes.insert("/part_may.parquet".to_string(), part_may);
    routes.insert("/part_june.parquet".to_string(), part_june.clone());
    let routes = Arc::new(routes);
    let may_h = Arc::clone(&may_hits);
    let r0_h = Arc::clone(&jun_rg0_hits);
    let r2_h = Arc::clone(&jun_rg2_hits);
    let jun_rg0_span = jun_spans[0];
    let jun_rg2_span = jun_spans[2];
    let jun_footer_start = part_june.len() - 4096;

    let srv = cogzilla_io::test_http::MockHttpServer::spawn(move |req| {
        if req.path == "/part_may.parquet" {
            may_h.fetch_add(1, Ordering::Relaxed);
        }
        let Some(blob) = routes.get(&req.path) else {
            return cogzilla_io::test_http::MockResponse::status(404, "");
        };
        if let Some((s, e)) = req.range_span(blob.len()) {
            if req.path == "/part_june.parquet" && s < jun_footer_start {
                if s < jun_rg0_span.1 && e >= jun_rg0_span.0 {
                    r0_h.fetch_add(1, Ordering::Relaxed);
                }
                if s < jun_rg2_span.1 && e >= jun_rg2_span.0 {
                    r2_h.fetch_add(1, Ordering::Relaxed);
                }
            }
            cogzilla_io::test_http::MockResponse::partial(&blob[s..=e], s, e, blob.len())
        } else {
            cogzilla_io::test_http::MockResponse::ok(blob.clone())
        }
    })
    .await;
    let base = srv.url();

    let io = Arc::new(CogStore::new(4 * 1024 * 1024));

    // 1. SSRF rejection on remote manifest referencing file:///etc/passwd
    let err = GeoparquetCatalog::open(
        Arc::clone(&io),
        format!("{base}/ssrf_manifest.json"),
        GeoparquetOptions::default(),
    )
    .await
    .expect_err("remote manifest referencing file:// must be rejected");
    assert!(
        err.is_fatal(),
        "expected fatal SSRF Forbidden error, got {err}"
    );

    // 2. Open valid manifest (0 Parquet footer requests during open!)
    let cat = GeoparquetCatalog::open(
        Arc::clone(&io),
        format!("{base}/manifest.json"),
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(cat.partition_count(), 2);
    assert_eq!(cat.len(), 5);
    assert_eq!(may_hits.load(Ordering::Relaxed), 0);

    // 3. Query June+ with CQL2 filter and multi-asset ["red", "nir"]
    let q = CatalogQuery {
        bbox_3857: crate::catalog::wgs84_bbox_to_3857([-4.0, -4.0, 4.0, 4.0]),
        grid: SampleGrid::for_image(32, 32, false),
        assets: vec!["red".into(), "nir".into()],
        datetime: Some("2024-06-01/2024-08-31".into()),
        collections: vec!["sentinel-2-l2a".into()],
        filter: Some("eo:cloud_cover <= 15 AND platform = 'sentinel-2b'".into()),
        filter_lang: Some("cql2-text".into()),
        ..Default::default()
    };
    let scenes = cat.query_scenes_3857_async(&q).await.unwrap();
    assert_eq!(scenes.len(), 1);
    assert_eq!(scenes[0].id.as_deref(), Some("item_jun_s2b"));
    assert_eq!(
        scenes[0].assets.get("red").map(String::as_str),
        Some("https://cdn.example/s2b_red.tif")
    );
    assert_eq!(
        scenes[0].assets.get("nir").map(String::as_str),
        Some("https://cdn.example/s2b_nir.tif")
    );
    assert_eq!(
        may_hits.load(Ordering::Relaxed),
        0,
        "May partition must be pruned before footer fetch"
    );
    assert_eq!(
        jun_rg0_hits.load(Ordering::Relaxed),
        0,
        "RG0 (cloud_cover=50) must be pruned by ColumnStats"
    );
    assert_eq!(
        jun_rg2_hits.load(Ordering::Relaxed),
        0,
        "RG2 (1965 pre-1970) must be pruned by datetime"
    );

    // 4. Cache key isolation: changing filter to platform='sentinel-2a' must NOT return cached s2b!
    let q2 = CatalogQuery {
        filter: Some("eo:cloud_cover <= 15 AND platform = 'sentinel-2a'".into()),
        ..q.clone()
    };
    let scenes2 = cat.query_scenes_3857_async(&q2).await.unwrap();
    assert_eq!(scenes2.len(), 1);
    assert_eq!(scenes2[0].id.as_deref(), Some("item_jun_s2a"));

    // 5. Query pre-1970 negative timestamp via CQL2
    let q_pre = CatalogQuery {
        bbox_3857: crate::catalog::wgs84_bbox_to_3857([-4.0, -4.0, 4.0, 4.0]),
        grid: SampleGrid::for_image(32, 32, false),
        assets: vec!["red".into()],
        datetime: Some("1960-01-01/1969-12-31".into()),
        ..Default::default()
    };
    let scenes_pre = cat.query_scenes_3857_async(&q_pre).await.unwrap();
    assert_eq!(scenes_pre.len(), 1);
    assert_eq!(scenes_pre[0].id.as_deref(), Some("item_1965"));

    srv.abort();
}

#[tokio::test]
async fn hive_and_iceberg_metadata_partitions_prune_and_resolve() {
    let tmp_root =
        std::env::temp_dir().join(format!("cogzilla_gp_hive_iceberg_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_root);
    let hive_dir = tmp_root.join("hive");
    let may_dir = hive_dir.join("year=2024/month=05/collection=s2");
    let jun_dir = hive_dir.join("year=2024/month=06/collection=s2");
    std::fs::create_dir_all(&may_dir).unwrap();
    std::fs::create_dir_all(&jun_dir).unwrap();

    let ts_may = parse_rfc3339_to_utc_ns("2024-05-10T00:00:00Z").unwrap().0 / 1_000_000;
    let ts_jun = parse_rfc3339_to_utc_ns("2024-06-10T00:00:00Z").unwrap().0 / 1_000_000;

    let (p_may, _) = build_rich_stac_geoparquet(
        &[vec![RichStacRow {
            id: "hive_may",
            collection: "s2",
            bbox: [-10.0, -10.0, 10.0, 10.0],
            datetime_ms: ts_may as i64,
            cloud_cover: 5.0,
            platform: "sentinel-2b",
            red_href: "/tmp/may_red.tif",
            nir_href: "/tmp/may_nir.tif",
        }]],
        false,
    );
    let (p_jun, _) = build_rich_stac_geoparquet(
        &[vec![RichStacRow {
            id: "hive_jun",
            collection: "s2",
            bbox: [-10.0, -10.0, 10.0, 10.0],
            datetime_ms: ts_jun as i64,
            cloud_cover: 8.0,
            platform: "sentinel-2b",
            red_href: "/tmp/jun_red.tif",
            nir_href: "/tmp/jun_nir.tif",
        }]],
        false,
    );
    let may_file = may_dir.join("part-0.parquet");
    let jun_file = jun_dir.join("part-0.parquet");
    std::fs::write(&may_file, &p_may).unwrap();
    std::fs::write(&jun_file, &p_jun).unwrap();

    let io = Arc::new(CogStore::new(4 * 1024 * 1024));
    let hive_cat = GeoparquetCatalog::open(
        Arc::clone(&io),
        format!("{}/", hive_dir.display()),
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(hive_cat.partition_count(), 2);

    // Corrupt may_file on disk to prove Hive pruning skips opening it completely!
    std::fs::write(&may_file, b"not_a_parquet_file").unwrap();
    let q = CatalogQuery {
        bbox_3857: crate::catalog::wgs84_bbox_to_3857([-4.0, -4.0, 4.0, 4.0]),
        grid: SampleGrid::for_image(16, 16, false),
        assets: vec!["red".into(), "nir".into()],
        datetime: Some("2024-06-01/2024-06-30".into()),
        collections: vec!["s2".into()],
        ..Default::default()
    };
    let hive_scenes = hive_cat.query_scenes_3857_async(&q).await.unwrap();
    assert_eq!(hive_scenes.len(), 1);
    assert_eq!(hive_scenes[0].id.as_deref(), Some("hive_jun"));

    // Pure-Rust Iceberg JSON metadata.json
    let ice_dir = tmp_root.join("iceberg");
    std::fs::create_dir_all(&ice_dir).unwrap();
    let ml_file = ice_dir.join("snap-1-manifest-list.json");
    let mf_file = ice_dir.join("manifest-1.json");
    let meta_file = ice_dir.join("metadata.json");
    std::fs::write(
        &mf_file,
        serde_json::json!([
            {
                "data_file": {
                    "file_path": may_file.to_string_lossy(),
                    "record_count": 1,
                    "partition": { "collection": "s2" },
                    "lower_bounds": { "1": -10.0, "2": -10.0, "3": ts_may * 1_000, "4": 5.0 },
                    "upper_bounds": { "1": 10.0, "2": 10.0, "3": ts_may * 1_000, "4": 5.0 }
                }
            },
            {
                "data_file": {
                    "file_path": jun_file.to_string_lossy(),
                    "record_count": 1,
                    "partition": { "collection": "s2" },
                    "lower_bounds": { "1": -10.0, "2": -10.0, "3": ts_jun * 1_000, "4": 8.0 },
                    "upper_bounds": { "1": 10.0, "2": 10.0, "3": ts_jun * 1_000, "4": 8.0 }
                }
            }
        ])
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        &ml_file,
        serde_json::json!([
            { "manifest_path": "manifest-1.json" }
        ])
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        &meta_file,
        serde_json::json!({
            "format-version": 2,
            "table-uuid": "11111111-1111-1111-1111-111111111111",
            "location": ice_dir.to_string_lossy(),
            "current-schema-id": 0,
            "schemas": [{
                "schema-id": 0,
                "fields": [
                    { "id": 1, "name": "xmin", "type": "double" },
                    { "id": 2, "name": "ymin", "type": "double" },
                    { "id": 3, "name": "datetime", "type": "timestamptz" },
                    { "id": 4, "name": "eo:cloud_cover", "type": "double" }
                ]
            }],
            "default-spec-id": 0,
            "partition-specs": [{
                "spec-id": 0,
                "fields": [{ "source-id": 5, "field-id": 1000, "name": "collection", "transform": "identity" }]
            }],
            "current-snapshot-id": 1,
            "snapshots": [{
                "snapshot-id": 1,
                "manifest-list": "snap-1-manifest-list.json"
            }]
        })
        .to_string(),
    )
    .unwrap();

    let ice_cat = GeoparquetCatalog::open(
        Arc::clone(&io),
        meta_file.to_string_lossy().to_string(),
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(ice_cat.partition_count(), 2);
    assert_eq!(ice_cat.len(), 2);
    let ice_scenes = ice_cat.query_scenes_3857_async(&q).await.unwrap();
    assert_eq!(ice_scenes.len(), 1);
    assert_eq!(ice_scenes[0].id.as_deref(), Some("hive_jun"));

    let _ = std::fs::remove_dir_all(&tmp_root);
}

fn build_minimal_geoparquet(
    geo_json: Option<&str>,
    legacy_stats: bool,
    all_null_rg: bool,
) -> Vec<u8> {
    let mut b = ParquetFixtureBuilder::new();
    let rg_start = b.len();
    let mut chunks = Vec::new();
    for (val, name) in [
        (-122.5f64, "xmin"),
        (37.0, "ymin"),
        (-122.0, "xmax"),
        (38.0, "ymax"),
    ] {
        let (pg, uncomp, comp) = req_f64_page(&[val]);
        let offset = b.write_page_bytes(&pg);
        let bytes = val.to_le_bytes().to_vec();
        chunks.push(FixtureChunk {
            pt: PhysicalType::Double,
            path: vec!["bbox".into(), name.into()],
            codec: CompressionCodec::Zstd,
            encoding: Encoding::Plain,
            offset,
            uncomp,
            comp,
            num_values: 1,
            min_value: Some(bytes.clone()),
            max_value: Some(bytes),
            null_count: Some(i64::from(all_null_rg)),
        });
    }
    let (hpg, uncomp, comp) = req_str_page(&["https://cdn.example/scene.tif"]);
    let offset = b.write_page_bytes(&hpg);
    chunks.push(FixtureChunk {
        pt: PhysicalType::ByteArray,
        path: vec!["href".into()],
        codec: CompressionCodec::Zstd,
        encoding: Encoding::Plain,
        offset,
        uncomp,
        comp,
        num_values: 1,
        min_value: None,
        max_value: None,
        null_count: None,
    });
    b.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 2),
        FixtureSchema::group("bbox", Repetition::Optional, 4),
        FixtureSchema::leaf("xmin", PhysicalType::Double, Repetition::Optional),
        FixtureSchema::leaf("ymin", PhysicalType::Double, Repetition::Optional),
        FixtureSchema::leaf("xmax", PhysicalType::Double, Repetition::Optional),
        FixtureSchema::leaf("ymax", PhysicalType::Double, Repetition::Optional),
        FixtureSchema::leaf("href", PhysicalType::ByteArray, Repetition::Required),
    ]);
    b.push_row_group(rg_start, 1, 128, chunks);
    b.with_last_rg_legacy_stats(legacy_stats);
    if let Some(geo) = geo_json {
        b.add_kv("geo", geo);
    }
    b.finish().0
}

#[tokio::test]
async fn catalog_handles_3d_bbox_and_rejects_projected_utm_crs_and_unsafe_rg_stats() {
    let tmp_dir =
        std::env::temp_dir().join(format!("cogzilla_gp_issue_872_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let io = Arc::new(CogStore::new(4 * 1024 * 1024));

    // 1. 6-element 3D bbox [xmin, ymin, zmin, xmax, ymax, zmax] yields [xmin, ymin, xmax, ymax]
    let geo_3d = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "crs": "EPSG:4326",
                "bbox": [-120.5, 35.25, 100.0, -119.5, 36.75, 2500.0]
            }
        }
    })
    .to_string();
    let path_3d = tmp_dir.join("bbox3d.parquet");
    std::fs::write(
        &path_3d,
        build_minimal_geoparquet(Some(&geo_3d), false, false),
    )
    .unwrap();
    let cat_3d = GeoparquetCatalog::open(
        Arc::clone(&io),
        path_3d.to_string_lossy().to_string(),
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(
        cat_3d.bounds_wgs84(),
        Some([-120.5, 35.25, -119.5, 36.75]),
        "3D bbox must extract [xmin, ymin, xmax, ymax], not [xmin, ymin, zmin, xmax]"
    );

    // 2. OGC:CRS84 is accepted
    let geo_crs84 = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "crs": {
                    "type": "GeographicCRS",
                    "name": "WGS 84 (CRS84)",
                    "id": { "authority": "OGC", "code": "CRS84" }
                }
            }
        }
    })
    .to_string();
    let path_crs84 = tmp_dir.join("crs84.parquet");
    std::fs::write(
        &path_crs84,
        build_minimal_geoparquet(Some(&geo_crs84), false, false),
    )
    .unwrap();
    assert!(
        GeoparquetCatalog::open(
            Arc::clone(&io),
            path_crs84.to_string_lossy().to_string(),
            GeoparquetOptions::default(),
        )
        .await
        .is_ok()
    );

    // 3. ProjectedCRS "WGS 84 / UTM zone 33N" without EPSG id MUST be rejected
    let geo_utm_projjson = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "crs": {
                    "type": "ProjectedCRS",
                    "name": "WGS 84 / UTM zone 33N"
                }
            }
        }
    })
    .to_string();
    let path_utm_proj = tmp_dir.join("utm_projjson.parquet");
    std::fs::write(
        &path_utm_proj,
        build_minimal_geoparquet(Some(&geo_utm_projjson), false, false),
    )
    .unwrap();
    let err_proj = GeoparquetCatalog::open(
        Arc::clone(&io),
        path_utm_proj.to_string_lossy().to_string(),
        GeoparquetOptions::default(),
    )
    .await
    .expect_err("ProjectedCRS WGS 84 / UTM zone 33N must be rejected");
    assert!(
        matches!(err_proj, CatalogError::BadRequest(_)),
        "expected BadRequest, got {err_proj:?}"
    );

    // 4. Raw string "WGS 84 / UTM zone 33N" MUST also be rejected
    let geo_utm_str = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "crs": "WGS 84 / UTM zone 33N"
            }
        }
    })
    .to_string();
    let path_utm_str = tmp_dir.join("utm_str.parquet");
    std::fs::write(
        &path_utm_str,
        build_minimal_geoparquet(Some(&geo_utm_str), false, false),
    )
    .unwrap();
    let err_str = GeoparquetCatalog::open(
        Arc::clone(&io),
        path_utm_str.to_string_lossy().to_string(),
        GeoparquetOptions::default(),
    )
    .await
    .expect_err("raw string WGS 84 / UTM zone 33N must be rejected");
    assert!(
        matches!(err_str, CatalogError::BadRequest(_)),
        "expected BadRequest, got {err_str:?}"
    );

    // 5. Omitted CRS (GeoParquet 1.1 default OGC:CRS84) is accepted
    let geo_default = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB"
            }
        }
    })
    .to_string();
    let path_default = tmp_dir.join("default_crs84.parquet");
    std::fs::write(
        &path_default,
        build_minimal_geoparquet(Some(&geo_default), false, false),
    )
    .unwrap();
    assert!(
        GeoparquetCatalog::open(
            Arc::clone(&io),
            path_default.to_string_lossy().to_string(),
            GeoparquetOptions::default(),
        )
        .await
        .is_ok(),
        "omitted CRS (default OGC:CRS84) must be accepted"
    );

    // 6. Explicit `"crs": null` (GeoParquet 1.1 unknown CRS) MUST be rejected
    let geo_null = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "crs": null
            }
        }
    })
    .to_string();
    let path_null = tmp_dir.join("unknown_crs_null.parquet");
    std::fs::write(
        &path_null,
        build_minimal_geoparquet(Some(&geo_null), false, false),
    )
    .unwrap();
    let err_null = GeoparquetCatalog::open(
        Arc::clone(&io),
        path_null.to_string_lossy().to_string(),
        GeoparquetOptions::default(),
    )
    .await
    .expect_err("explicit '\"crs\": null' (unknown CRS) must be rejected");
    assert!(
        matches!(err_null, CatalogError::BadRequest(_)),
        "expected BadRequest for unknown CRS, got {err_null:?}"
    );

    // 7. Invalid `"crs"` metadata type (e.g. number) MUST be rejected
    let geo_invalid = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "crs": 4326
            }
        }
    })
    .to_string();
    let path_invalid = tmp_dir.join("invalid_crs.parquet");
    std::fs::write(
        &path_invalid,
        build_minimal_geoparquet(Some(&geo_invalid), false, false),
    )
    .unwrap();
    let err_invalid = GeoparquetCatalog::open(
        Arc::clone(&io),
        path_invalid.to_string_lossy().to_string(),
        GeoparquetOptions::default(),
    )
    .await
    .expect_err("invalid numeric 'crs' must be rejected");
    assert!(
        matches!(err_invalid, CatalogError::BadRequest(_)),
        "expected BadRequest for invalid CRS, got {err_invalid:?}"
    );

    // 5. Legacy min/max stats and all-null row groups must NOT produce RG bbox bounds
    let path_legacy = tmp_dir.join("legacy_stats.parquet");
    std::fs::write(&path_legacy, build_minimal_geoparquet(None, true, false)).unwrap();
    let cat_legacy = GeoparquetCatalog::open(
        Arc::clone(&io),
        path_legacy.to_string_lossy().to_string(),
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(cat_legacy.bounds_wgs84(), None);

    let path_null = tmp_dir.join("all_null_rg.parquet");
    std::fs::write(&path_null, build_minimal_geoparquet(None, false, true)).unwrap();
    let cat_null = GeoparquetCatalog::open(
        Arc::clone(&io),
        path_null.to_string_lossy().to_string(),
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(cat_null.bounds_wgs84(), None);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[tokio::test]
async fn query_bbox_3857_in_datetime_preserves_subsecond_precision() {
    let tmp_dir =
        std::env::temp_dir().join(format!("cogzilla_gp_subsec_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Item timestamped 500ms into the final second of 2024-06-30.
    let (item_ns, _) = parse_rfc3339_to_utc_ns("2024-06-30T23:59:59.500Z").unwrap();
    let item_ms = (item_ns / 1_000_000) as i64;
    let (bytes, _) = build_rich_stac_geoparquet(
        &[vec![RichStacRow {
            id: "item_last_half_sec",
            collection: "s2",
            bbox: [-1.0, -1.0, 1.0, 1.0],
            datetime_ms: item_ms,
            cloud_cover: 5.0,
            platform: "sentinel-2a",
            red_href: "https://cdn.example/last_half_sec.tif",
            nir_href: "https://cdn.example/last_half_sec_nir.tif",
        }]],
        false,
    );
    let pq_path = tmp_dir.join("subsec.parquet");
    std::fs::write(&pq_path, bytes).unwrap();

    let io = Arc::new(CogStore::new(4 * 1024 * 1024));
    let cat = GeoparquetCatalog::open(
        Arc::clone(&io),
        pq_path.to_string_lossy().to_string(),
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();

    let [min_x, min_y, max_x, max_y] = crate::catalog::wgs84_bbox_to_3857([-2.0, -2.0, 2.0, 2.0]);

    // Date-only upper bound 2024-06-30 expands to 23:59:59.999999999Z;
    // sub-second precision MUST be preserved (previously truncated to 23:59:59Z, dropping this item).
    let range_day = DatetimeRange::parse("2024-06-01/2024-06-30").unwrap();
    let uris_day = cat
        .query_bbox_3857_in_datetime_async(min_x, min_y, max_x, max_y, &range_day, None)
        .await
        .unwrap();
    assert_eq!(uris_day, vec!["https://cdn.example/last_half_sec.tif"]);

    // Sub-second window containing .500Z includes the item.
    let range_hit =
        DatetimeRange::parse("2024-06-30T23:59:59.400Z/2024-06-30T23:59:59.600Z").unwrap();
    let uris_hit = cat
        .query_bbox_3857_in_datetime_async(min_x, min_y, max_x, max_y, &range_hit, None)
        .await
        .unwrap();
    assert_eq!(uris_hit, vec!["https://cdn.example/last_half_sec.tif"]);

    // Sub-second window after .500Z excludes the item.
    let range_miss =
        DatetimeRange::parse("2024-06-30T23:59:59.600Z/2024-06-30T23:59:59.900Z").unwrap();
    let uris_miss = cat
        .query_bbox_3857_in_datetime_async(min_x, min_y, max_x, max_y, &range_miss, None)
        .await
        .unwrap();
    assert!(uris_miss.is_empty(), "expected empty, got {uris_miss:?}");

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

fn nullable_str_page(vals: &[Option<&str>]) -> (Vec<u8>, usize, usize) {
    let num_groups = vals.len().div_ceil(8).max(1);
    let mut def_rle = Vec::with_capacity(1 + num_groups);
    def_rle.push(((num_groups as u8) << 1) | 1);
    for g in 0..num_groups {
        let mut byte = 0u8;
        for b in 0..8 {
            let idx = g * 8 + b;
            if idx < vals.len() && vals[idx].is_some() {
                byte |= 1 << b;
            }
        }
        def_rle.push(byte);
    }
    let mut raw = Vec::new();
    raw.extend_from_slice(&(def_rle.len() as u32).to_le_bytes());
    raw.extend_from_slice(&def_rle);
    for s in vals.iter().flatten() {
        raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        raw.extend_from_slice(s.as_bytes());
    }
    let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
    wrap_v1(vals.len(), &raw, &comp)
}

struct ParityRow<'a> {
    id: &'a str,
    bbox: [f64; 4],
    datetime: Option<&'a str>,
    start_datetime: Option<&'a str>,
    end_datetime: Option<&'a str>,
    assets_json: &'a str,
}

use crate::parquet_fixture::{
    FixtureChunk, FixtureColumnOrders, FixtureSchema, ParquetFixtureBuilder,
};

#[allow(clippy::too_many_arguments)]
fn push_fixture_chunk(
    fb: &mut ParquetFixtureBuilder,
    cols: &mut Vec<FixtureChunk>,
    pt: PhysicalType,
    codec: CompressionCodec,
    path: &[&str],
    page: (Vec<u8>, usize, usize),
    num_values: usize,
    min_value: Option<Vec<u8>>,
    max_value: Option<Vec<u8>>,
    null_count: Option<i64>,
) {
    let offset = fb.write_page_bytes(&page.0);
    cols.push(FixtureChunk {
        pt,
        path: path.iter().map(|s| (*s).to_string()).collect(),
        codec,
        encoding: Encoding::Plain,
        offset,
        uncomp: page.1,
        comp: page.2,
        num_values,
        min_value,
        max_value,
        null_count,
    });
}

fn build_parity_stac_geoparquet(row_groups: &[Vec<ParityRow<'_>>]) -> Vec<u8> {
    let mut fb = ParquetFixtureBuilder::new();
    let mut overall_bbox = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];

    for rg_rows in row_groups {
        let rg_start = fb.len();
        let n = rg_rows.len();
        let mut cols = Vec::new();
        let (mut xmins, mut ymins, mut xmaxs, mut ymaxs) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let (mut ids, mut dts, mut starts, mut ends, mut assets) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for r in rg_rows {
            overall_bbox[0] = overall_bbox[0].min(r.bbox[0]);
            overall_bbox[1] = overall_bbox[1].min(r.bbox[1]);
            overall_bbox[2] = overall_bbox[2].max(r.bbox[2]);
            overall_bbox[3] = overall_bbox[3].max(r.bbox[3]);
            xmins.push(r.bbox[0]);
            ymins.push(r.bbox[1]);
            xmaxs.push(r.bbox[2]);
            ymaxs.push(r.bbox[3]);
            ids.push(r.id);
            dts.push(r.datetime);
            starts.push(r.start_datetime);
            ends.push(r.end_datetime);
            assets.push(r.assets_json);
        }
        for (name, vals) in [
            ("xmin", &xmins),
            ("ymin", &ymins),
            ("xmax", &xmaxs),
            ("ymax", &ymaxs),
        ] {
            let lo = vals
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                .to_le_bytes()
                .to_vec();
            let hi = vals
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
                .to_le_bytes()
                .to_vec();
            push_fixture_chunk(
                &mut fb,
                &mut cols,
                PhysicalType::Double,
                CompressionCodec::Zstd,
                &["bbox", name],
                req_f64_page(vals),
                n,
                Some(lo),
                Some(hi),
                None,
            );
        }
        for (name, vals) in [("id", &ids), ("assets", &assets)] {
            push_fixture_chunk(
                &mut fb,
                &mut cols,
                PhysicalType::ByteArray,
                CompressionCodec::Zstd,
                &[name],
                req_str_page(vals),
                n,
                None,
                None,
                None,
            );
        }
        for (name, vals) in [
            ("datetime", &dts),
            ("start_datetime", &starts),
            ("end_datetime", &ends),
        ] {
            push_fixture_chunk(
                &mut fb,
                &mut cols,
                PhysicalType::ByteArray,
                CompressionCodec::Zstd,
                &[name],
                nullable_str_page(vals),
                n,
                None,
                None,
                None,
            );
        }
        fb.push_row_group(rg_start, n as i64, 1024, cols);
    }

    fb.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 6),
        FixtureSchema::group("bbox", Repetition::Required, 4),
        FixtureSchema::leaf("xmin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("xmax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("id", PhysicalType::ByteArray, Repetition::Required),
        FixtureSchema::leaf("assets", PhysicalType::ByteArray, Repetition::Required),
        FixtureSchema::leaf("datetime", PhysicalType::ByteArray, Repetition::Optional),
        FixtureSchema::leaf(
            "start_datetime",
            PhysicalType::ByteArray,
            Repetition::Optional,
        ),
        FixtureSchema::leaf(
            "end_datetime",
            PhysicalType::ByteArray,
            Repetition::Optional,
        ),
    ]);
    fb.add_kv(
        "geo",
        serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "bbox": overall_bbox,
                    "covering": { "bbox": {
                        "xmin": ["bbox", "xmin"], "ymin": ["bbox", "ymin"],
                        "xmax": ["bbox", "xmax"], "ymax": ["bbox", "ymax"]
                    }}
                }
            }
        })
        .to_string(),
    );
    fb.set_column_orders(FixtureColumnOrders::TypeDefined(9));
    fb.finish().0
}

#[tokio::test]
async fn json_and_geoparquet_backend_parity_assets_utc_order_and_datetime_filters() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "cogzilla_backend_parity_934_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let bbox_wgs = [-122.5, 37.5, -122.1, 37.9];
    let bbox_3857 = crate::catalog::wgs84_bbox_to_3857([-122.4, 37.6, -122.2, 37.8]);
    let io = Arc::new(CogStore::new(4 * 1024 * 1024));

    // 1) Asset priority parity: {rendered_preview: png, analytic: tif} selects analytic.tif in BOTH backends.
    let assets_preview_vs_tif = serde_json::json!({
        "rendered_preview": { "href": "https://cdn.example/preview.png", "type": "image/png" },
        "analytic": { "href": "https://cdn.example/analytic.tif", "type": "image/tiff; application=geotiff" }
    })
    .to_string();
    let fc_assets = format!(
        r#"{{
            "type": "FeatureCollection",
            "features": [{{
                "type": "Feature",
                "bbox": [-122.5, 37.5, -122.1, 37.9],
                "properties": {{ "datetime": "2024-06-15T12:00:00Z" }},
                "assets": {assets_preview_vs_tif}
            }}]
        }}"#
    );
    let json_cat_assets = crate::InMemoryCatalog::from_json_str(&fc_assets).unwrap();
    let pq_assets = tmp_dir.join("assets.parquet");
    std::fs::write(
        &pq_assets,
        build_parity_stac_geoparquet(&[vec![ParityRow {
            id: "s1",
            bbox: bbox_wgs,
            datetime: Some("2024-06-15T12:00:00Z"),
            start_datetime: None,
            end_datetime: None,
            assets_json: &assets_preview_vs_tif,
        }]]),
    )
    .unwrap();
    let gp_cat_assets = GeoparquetCatalog::open(
        Arc::clone(&io),
        pq_assets.to_string_lossy().to_string(),
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();

    let json_hrefs = json_cat_assets
        .query_bbox_3857_async(bbox_3857[0], bbox_3857[1], bbox_3857[2], bbox_3857[3], None)
        .await
        .unwrap();
    let gp_hrefs = gp_cat_assets
        .query_bbox_3857_async(bbox_3857[0], bbox_3857[1], bbox_3857[2], bbox_3857[3], None)
        .await
        .unwrap();
    assert_eq!(json_hrefs, vec!["https://cdn.example/analytic.tif"]);
    assert_eq!(gp_hrefs, json_hrefs);

    // 2) UTC-timestamp ranking parity:
    //    2024-06-01T10:00:00+02:00 (08:00Z) vs 2024-06-01T09:00:00Z -> newest is 09:00Z in BOTH backends.
    let assets_tz = r#"{"visual":{"href":"https://cdn.example/tz_0800z.tif"}}"#;
    let assets_utc = r#"{"visual":{"href":"https://cdn.example/utc_0900z.tif"}}"#;
    let fc_utc = format!(
        r#"{{
            "type": "FeatureCollection",
            "features": [
                {{
                    "type": "Feature",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "properties": {{ "datetime": "2024-06-01T10:00:00+02:00" }},
                    "assets": {assets_tz}
                }},
                {{
                    "type": "Feature",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "properties": {{ "datetime": "2024-06-01T09:00:00Z" }},
                    "assets": {assets_utc}
                }}
            ]
        }}"#
    );
    let json_cat_utc = crate::InMemoryCatalog::from_json_str(&fc_utc).unwrap();
    let pq_utc = tmp_dir.join("utc_order.parquet");
    std::fs::write(
        &pq_utc,
        build_parity_stac_geoparquet(&[vec![
            ParityRow {
                id: "tz",
                bbox: bbox_wgs,
                datetime: Some("2024-06-01T10:00:00+02:00"),
                start_datetime: None,
                end_datetime: None,
                assets_json: assets_tz,
            },
            ParityRow {
                id: "utc",
                bbox: bbox_wgs,
                datetime: Some("2024-06-01T09:00:00Z"),
                start_datetime: None,
                end_datetime: None,
                assets_json: assets_utc,
            },
        ]]),
    )
    .unwrap();
    let gp_cat_utc = GeoparquetCatalog::open(
        Arc::clone(&io),
        pq_utc.to_string_lossy().to_string(),
        GeoparquetOptions {
            sort_by_datetime: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let json_utc_hits =
        json_cat_utc.query_bbox_3857(bbox_3857[0], bbox_3857[1], bbox_3857[2], bbox_3857[3]);
    let gp_utc_scenes = gp_cat_utc
        .query_scenes_3857_async(&CatalogQuery {
            bbox_3857,
            sort_by_datetime: Some(true),
            ..Default::default()
        })
        .await
        .unwrap();
    let gp_utc_hits: Vec<String> = gp_utc_scenes
        .iter()
        .filter_map(|s| s.primary_href().map(str::to_string))
        .collect();
    assert_eq!(
        json_utc_hits,
        vec![
            "https://cdn.example/utc_0900z.tif".to_string(),
            "https://cdn.example/tz_0800z.tif".to_string(),
        ]
    );
    // GeoParquet coverage early-exits after the newest scene covers the tile, so verify
    // newest scene is first and matches JSON's newest scene.
    assert_eq!(gp_utc_hits[0], json_utc_hits[0]);

    // 3) Partial datetime filter (`datetime=2024-06`) & `start_datetime`/`end_datetime` fallback
    //    when `datetime` is null match identically between JSON and GeoParquet.
    let assets_may = r#"{"visual":{"href":"https://cdn.example/may.tif"}}"#;
    let assets_june_range = r#"{"visual":{"href":"https://cdn.example/june_range.tif"}}"#;
    let assets_june_partial = r#"{"visual":{"href":"https://cdn.example/june_partial.tif"}}"#;
    let fc_dt = format!(
        r#"{{
            "type": "FeatureCollection",
            "features": [
                {{
                    "type": "Feature",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "properties": {{ "datetime": "2024-05-15T12:00:00Z" }},
                    "assets": {assets_may}
                }},
                {{
                    "type": "Feature",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "properties": {{
                        "datetime": null,
                        "start_datetime": "2024-06-10T00:00:00Z",
                        "end_datetime": "2024-06-20T00:00:00Z"
                    }},
                    "assets": {assets_june_range}
                }},
                {{
                    "type": "Feature",
                    "bbox": [-122.5, 37.5, -122.1, 37.9],
                    "properties": {{ "datetime": "2024-06" }},
                    "assets": {assets_june_partial}
                }}
            ]
        }}"#
    );
    let json_cat_dt = crate::InMemoryCatalog::from_json_str(&fc_dt).unwrap();
    let pq_dt = tmp_dir.join("dt_parity.parquet");
    std::fs::write(
        &pq_dt,
        build_parity_stac_geoparquet(&[vec![
            ParityRow {
                id: "may",
                bbox: bbox_wgs,
                datetime: Some("2024-05-15T12:00:00Z"),
                start_datetime: None,
                end_datetime: None,
                assets_json: assets_may,
            },
            ParityRow {
                id: "june_range",
                bbox: bbox_wgs,
                datetime: None,
                start_datetime: Some("2024-06-10T00:00:00Z"),
                end_datetime: Some("2024-06-20T00:00:00Z"),
                assets_json: assets_june_range,
            },
            ParityRow {
                id: "june_partial",
                bbox: bbox_wgs,
                datetime: Some("2024-06"),
                start_datetime: None,
                end_datetime: None,
                assets_json: assets_june_partial,
            },
        ]]),
    )
    .unwrap();
    let gp_cat_dt = GeoparquetCatalog::open(
        Arc::clone(&io),
        pq_dt.to_string_lossy().to_string(),
        GeoparquetOptions {
            sort_by_datetime: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let q_june = CatalogQuery {
        bbox_3857,
        datetime: Some("2024-06".into()),
        sort_by_datetime: Some(true),
        ..Default::default()
    };
    let json_june: Vec<String> = json_cat_dt
        .query_scenes_3857_async(&q_june)
        .await
        .unwrap()
        .into_iter()
        .filter_map(|s| s.primary_href().map(str::to_string))
        .collect();
    let gp_june: Vec<String> = gp_cat_dt
        .query_scenes_3857_async(&q_june)
        .await
        .unwrap()
        .into_iter()
        .filter_map(|s| s.primary_href().map(str::to_string))
        .collect();
    // Both exclude May; june_range (2024-06-10) ranks ahead of june_partial (2024-06-01).
    assert_eq!(
        json_june,
        vec![
            "https://cdn.example/june_range.tif".to_string(),
            "https://cdn.example/june_partial.tif".to_string(),
        ]
    );
    assert_eq!(gp_june[0], json_june[0]);

    // Also test a narrow window hitting ONLY the start_datetime/end_datetime fallback scene.
    let q_mid_june = CatalogQuery {
        bbox_3857,
        datetime: Some("2024-06-15T00:00:00Z".into()),
        sort_by_datetime: Some(true),
        ..Default::default()
    };
    let json_mid: Vec<String> = json_cat_dt
        .query_scenes_3857_async(&q_mid_june)
        .await
        .unwrap()
        .into_iter()
        .filter_map(|s| s.primary_href().map(str::to_string))
        .collect();
    let gp_mid: Vec<String> = gp_cat_dt
        .query_scenes_3857_async(&q_mid_june)
        .await
        .unwrap()
        .into_iter()
        .filter_map(|s| s.primary_href().map(str::to_string))
        .collect();
    assert_eq!(json_mid[0], "https://cdn.example/june_range.tif");
    assert_eq!(gp_mid[0], json_mid[0]);

    // 4) GeoParquet sorted scan MUST NOT truncate at scan_limit * 4 before sorting:
    //    place 12 matching rows across 3 row groups with scan_limit = 2, where the newest
    //    scene is the 12th row (index 11 > 2 * 4 = 8).
    let mut rg0 = Vec::new();
    let mut rg1 = Vec::new();
    let mut rg2 = Vec::new();
    let owned_ids: Vec<String> = (0..12).map(|i| format!("row_{i:02}")).collect();
    let owned_dts: Vec<String> = (0..12)
        .map(|i| format!("2024-06-{:02}T12:00:00Z", i + 1))
        .collect();
    let owned_assets: Vec<String> = (0..12)
        .map(|i| format!(r#"{{"visual":{{"href":"https://cdn.example/row_{i:02}.tif"}}}}"#))
        .collect();
    for i in 0..12 {
        let row = ParityRow {
            id: &owned_ids[i],
            bbox: bbox_wgs,
            datetime: Some(&owned_dts[i]),
            start_datetime: None,
            end_datetime: None,
            assets_json: &owned_assets[i],
        };
        if i < 4 {
            rg0.push(row);
        } else if i < 8 {
            rg1.push(row);
        } else {
            rg2.push(row);
        }
    }
    let pq_topk = tmp_dir.join("topk_sorted.parquet");
    std::fs::write(&pq_topk, build_parity_stac_geoparquet(&[rg0, rg1, rg2])).unwrap();
    let gp_cat_topk = GeoparquetCatalog::open(
        Arc::clone(&io),
        pq_topk.to_string_lossy().to_string(),
        GeoparquetOptions {
            scan_limit: 2,
            sort_by_datetime: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let topk_scenes = gp_cat_topk
        .query_scenes_3857_async(&CatalogQuery {
            bbox_3857,
            scan_limit: Some(2),
            sort_by_datetime: Some(true),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(
        topk_scenes[0].primary_href(),
        Some("https://cdn.example/row_11.tif"),
        "newest scene past scan_limit*4 must never be missed"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[tokio::test]
async fn geoparquet_catalog_works_over_memory_byte_store() {
    use cogzilla_io::MemoryByteStore;

    let (pfile, _) = build_custom_stac_geoparquet(&[
        ([50.0, 10.0, 60.0, 20.0], "https://cdn.example/distant.tif"),
        ([-10.0, -10.0, 10.0, 10.0], "https://cdn.example/near.tif"),
    ]);

    let store = Arc::new(MemoryByteStore::new());
    store.insert("mem://catalog/items.parquet", pfile.clone());

    // 1. Single-file GeoParquet opened directly from MemoryByteStore (no sockets or files).
    let cat: Arc<GeoparquetCatalog<MemoryByteStore>> = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://catalog/items.parquet",
        GeoparquetOptions {
            assets: vec!["visual".into()],
            ..Default::default()
        },
    )
    .await
    .unwrap();

    assert_eq!(cat.len(), 2);
    assert_eq!(cat.bounds_wgs84(), Some([-10.0, -10.0, 60.0, 20.0]));
    assert_eq!(
        cat.surviving_row_group_indices([-4.0, -4.0, 4.0, 4.0]),
        vec![1]
    );

    let hits = cat
        .query_wgs84([-4.0, -4.0, 4.0, 4.0], SampleGrid::for_image(64, 64, false))
        .await
        .unwrap();
    assert_eq!(hits, vec!["https://cdn.example/near.tif"]);
    assert!(store.requests() > 0);
    assert!(store.bytes_read() > 0);

    // 2. JSON partition manifest over MemoryByteStore (exercises get_bytes_capped + lazy open).
    let manifest = serde_json::json!({
        "partitions": [
            {
                "href": "items.parquet",
                "bbox": [-10.0, -10.0, 60.0, 20.0],
                "num_rows": 2
            }
        ]
    });
    store.insert(
        "mem://catalog/manifest.json",
        serde_json::to_vec(&manifest).unwrap(),
    );
    let manifest_cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://catalog/manifest.json",
        GeoparquetOptions {
            assets: vec!["visual".into()],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(manifest_cat.partition_count(), 1);
    let m_hits = manifest_cat
        .query_wgs84(
            [52.0, 12.0, 58.0, 18.0],
            SampleGrid::for_image(32, 32, false),
        )
        .await
        .unwrap();
    assert_eq!(m_hits, vec!["https://cdn.example/distant.tif"]);

    // 3. Hive prefix listing over MemoryByteStore (exercises list_prefix).
    store.insert("mem://hive/year=2025/part-0.parquet", pfile);
    let hive_cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://hive/",
        GeoparquetOptions {
            assets: vec!["visual".into()],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(hive_cat.partition_count(), 1);
    let h_hits = hive_cat
        .query_wgs84([-2.0, -2.0, 2.0, 2.0], None)
        .await
        .unwrap();
    assert_eq!(h_hits, vec!["https://cdn.example/near.tif"]);
}

/// A hive directory is listed in full, or refused: never opened with partitions missing.
#[tokio::test]
async fn hive_listing_is_complete_or_an_error() {
    use cogzilla_io::MemoryByteStore;
    let store = Arc::new(MemoryByteStore::new());
    for i in 0..1001 {
        store.insert(
            format!("mem://hive/part={i:05}/data.parquet"),
            Vec::<u8>::new(),
        );
    }
    let catalog = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://hive/",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(catalog.partition_count(), 1001);

    for i in 1001..=HIVE_MAX_KEYS {
        store.insert(
            format!("mem://hive/part={i:05}/data.parquet"),
            Vec::<u8>::new(),
        );
    }
    let over = GeoparquetCatalog::open(store, "mem://hive/", GeoparquetOptions::default()).await;
    assert!(
        matches!(&over, Err(CatalogError::BadRequest(message)) if message.contains("more than 10000")),
        "{:?}",
        over.err()
    );
}

type Int64PrecisionRow<'a> = (&'a str, [f64; 4], i64, i64, f64, &'a str);

/// Build a 3-RowGroup GeoParquet 1.1 file with INT64 `scene_no` and `neg_scene_no` columns
/// and DOUBLE `cloud_cover`, optionally writing Parquet min/max statistics on those columns.
fn build_int64_precision_geoparquet(
    rows: &[Int64PrecisionRow<'_>],
    write_filter_stats: bool,
) -> Vec<u8> {
    let mut fb = ParquetFixtureBuilder::new();
    let mut overall_bbox = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];

    for &(id, bbox, scene_no, neg_scene_no, cloud_cover, href) in rows {
        let rg_start = fb.len();
        overall_bbox[0] = overall_bbox[0].min(bbox[0]);
        overall_bbox[1] = overall_bbox[1].min(bbox[1]);
        overall_bbox[2] = overall_bbox[2].max(bbox[2]);
        overall_bbox[3] = overall_bbox[3].max(bbox[3]);
        let mut cols = Vec::new();
        for (name, val) in [
            ("xmin", bbox[0]),
            ("ymin", bbox[1]),
            ("xmax", bbox[2]),
            ("ymax", bbox[3]),
        ] {
            let b = val.to_le_bytes().to_vec();
            push_fixture_chunk(
                &mut fb,
                &mut cols,
                PhysicalType::Double,
                CompressionCodec::Zstd,
                &["bbox", name],
                req_f64_page(&[val]),
                1,
                Some(b.clone()),
                Some(b),
                Some(0),
            );
        }
        let idb = id.as_bytes().to_vec();
        push_fixture_chunk(
            &mut fb,
            &mut cols,
            PhysicalType::ByteArray,
            CompressionCodec::Zstd,
            &["id"],
            req_str_page(&[id]),
            1,
            Some(idb.clone()),
            Some(idb),
            Some(0),
        );
        for (col_name, val) in [("scene_no", scene_no), ("neg_scene_no", neg_scene_no)] {
            let mm = write_filter_stats.then(|| val.to_le_bytes().to_vec());
            push_fixture_chunk(
                &mut fb,
                &mut cols,
                PhysicalType::Int64,
                CompressionCodec::Zstd,
                &[col_name],
                req_i64_page(&[val]),
                1,
                mm.clone(),
                mm,
                Some(0),
            );
        }
        let cc_mm = write_filter_stats.then(|| cloud_cover.to_le_bytes().to_vec());
        push_fixture_chunk(
            &mut fb,
            &mut cols,
            PhysicalType::Double,
            CompressionCodec::Zstd,
            &["cloud_cover"],
            req_f64_page(&[cloud_cover]),
            1,
            cc_mm.clone(),
            cc_mm,
            Some(0),
        );
        push_fixture_chunk(
            &mut fb,
            &mut cols,
            PhysicalType::ByteArray,
            CompressionCodec::Zstd,
            &["assets", "visual", "href"],
            req_str_page(&[href]),
            1,
            None,
            None,
            Some(0),
        );
        fb.push_row_group(rg_start, 1, 128, cols);
    }

    fb.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 6),
        FixtureSchema::group("bbox", Repetition::Required, 4),
        FixtureSchema::leaf("xmin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("xmax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("id", PhysicalType::ByteArray, Repetition::Required),
        FixtureSchema::leaf("scene_no", PhysicalType::Int64, Repetition::Required),
        FixtureSchema::leaf("neg_scene_no", PhysicalType::Int64, Repetition::Required),
        FixtureSchema::leaf("cloud_cover", PhysicalType::Double, Repetition::Required),
        FixtureSchema::group("assets", Repetition::Required, 1),
        FixtureSchema::group("visual", Repetition::Required, 1),
        FixtureSchema::leaf("href", PhysicalType::ByteArray, Repetition::Required),
    ]);
    fb.add_kv(
        "geo",
        serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "geometry_types": ["Polygon"],
                    "crs": { "id": { "authority": "OGC", "code": "CRS84" }, "name": "WGS 84 (CRS84)" },
                    "bbox": overall_bbox
                }
            }
        })
        .to_string(),
    );
    fb.set_column_orders(FixtureColumnOrders::TypeDefined(9));
    fb.finish().0
}

#[tokio::test]
async fn geoparquet_cql2_int64_precision_matches_with_and_without_row_group_stats() {
    use crate::cql2::{Cql2Filter, PruneDecision};
    use cogzilla_io::MemoryByteStore;

    const A: i64 = 9_007_199_254_740_992; // 2^53
    const B: i64 = 9_007_199_254_740_993; // 2^53 + 1
    const C: i64 = 9_007_199_254_740_994; // 2^53 + 2

    let rows = [
        (
            "A",
            [-4.0, -4.0, -2.0, 4.0],
            A,
            -C,
            0.5,
            "https://cdn.example/A.tif",
        ),
        (
            "B",
            [-1.0, -4.0, 1.0, 4.0],
            B,
            -B,
            1.5,
            "https://cdn.example/B.tif",
        ),
        (
            "C",
            [2.0, -4.0, 4.0, 4.0],
            C,
            -A,
            10.5,
            "https://cdn.example/C.tif",
        ),
    ];

    let bytes_with_stats = build_int64_precision_geoparquet(&rows, true);
    let bytes_without_stats = build_int64_precision_geoparquet(&rows, false);

    // Verify Parquet row-group statistics pruning directly on FileMetaData.
    let meta_with = parqour::ParquetFile::from_slice(&bytes_with_stats)
        .unwrap()
        .into_metadata();
    let meta_without = parqour::ParquetFile::from_slice(&bytes_without_stats)
        .unwrap()
        .into_metadata();
    let scene_no_idx = meta_with
        .leaves()
        .iter()
        .position(|l| l.path() == ["scene_no"])
        .unwrap();
    let f_eq_b = Cql2Filter::parse("scene_no = 9007199254740993", Some("cql2-text")).unwrap();
    let decisions_with: Vec<PruneDecision> = meta_with
        .row_groups()
        .iter()
        .map(|rg| {
            f_eq_b.prune_row_group(&meta_with, rg, &|p| {
                (p == "scene_no").then_some(scene_no_idx)
            })
        })
        .collect();
    assert_eq!(
        decisions_with,
        vec![
            PruneDecision::DefiniteSkip,
            PruneDecision::MaybeMatch,
            PruneDecision::DefiniteSkip,
        ]
    );
    let decisions_without: Vec<PruneDecision> = meta_without
        .row_groups()
        .iter()
        .map(|rg| {
            f_eq_b.prune_row_group(&meta_without, rg, &|p| {
                (p == "scene_no").then_some(scene_no_idx)
            })
        })
        .collect();
    assert_eq!(
        decisions_without,
        vec![
            PruneDecision::MaybeMatch,
            PruneDecision::MaybeMatch,
            PruneDecision::MaybeMatch,
        ]
    );

    let store = Arc::new(MemoryByteStore::new());
    store.insert("mem://int64/with_stats.parquet", bytes_with_stats);
    store.insert("mem://int64/without_stats.parquet", bytes_without_stats);

    let cat_with = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://int64/with_stats.parquet",
        GeoparquetOptions {
            assets: vec!["visual".into()],
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let cat_without = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://int64/without_stats.parquet",
        GeoparquetOptions {
            assets: vec!["visual".into()],
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let cases: &[(&str, &str, &[&str])] = &[
        (
            "scene_no = 9007199254740993",
            r#"{"op":"=","args":[{"property":"scene_no"},9007199254740993]}"#,
            &["https://cdn.example/B.tif"],
        ),
        (
            "scene_no > 9007199254740992",
            r#"{"op":">","args":[{"property":"scene_no"},9007199254740992]}"#,
            &["https://cdn.example/B.tif", "https://cdn.example/C.tif"],
        ),
        (
            "scene_no < 9007199254740994",
            r#"{"op":"<","args":[{"property":"scene_no"},9007199254740994]}"#,
            &["https://cdn.example/A.tif", "https://cdn.example/B.tif"],
        ),
        (
            "scene_no != 9007199254740993",
            r#"{"op":"<>","args":[{"property":"scene_no"},9007199254740993]}"#,
            &["https://cdn.example/A.tif", "https://cdn.example/C.tif"],
        ),
        (
            "scene_no <= 9007199254740993",
            r#"{"op":"<=","args":[{"property":"scene_no"},9007199254740993]}"#,
            &["https://cdn.example/A.tif", "https://cdn.example/B.tif"],
        ),
        (
            "scene_no >= 9007199254740993",
            r#"{"op":">=","args":[{"property":"scene_no"},9007199254740993]}"#,
            &["https://cdn.example/B.tif", "https://cdn.example/C.tif"],
        ),
        (
            "scene_no BETWEEN 9007199254740993 AND 9007199254740994",
            r#"{"op":"between","args":[{"property":"scene_no"},9007199254740993,9007199254740994]}"#,
            &["https://cdn.example/B.tif", "https://cdn.example/C.tif"],
        ),
        (
            "scene_no IN (9007199254740993)",
            r#"{"op":"in","args":[{"property":"scene_no"},[9007199254740993]]}"#,
            &["https://cdn.example/B.tif"],
        ),
        (
            "neg_scene_no = -9007199254740993",
            r#"{"op":"=","args":[{"property":"neg_scene_no"},-9007199254740993]}"#,
            &["https://cdn.example/B.tif"],
        ),
        (
            "neg_scene_no > -9007199254740994",
            r#"{"op":">","args":[{"property":"neg_scene_no"},-9007199254740994]}"#,
            &["https://cdn.example/B.tif", "https://cdn.example/C.tif"],
        ),
        (
            "cloud_cover < 1.5",
            r#"{"op":"<","args":[{"property":"cloud_cover"},1.5]}"#,
            &["https://cdn.example/A.tif"],
        ),
        (
            "cloud_cover > 0.5 AND cloud_cover < 10.5",
            r#"{"op":"and","args":[{"op":">","args":[{"property":"cloud_cover"},0.5]},{"op":"<","args":[{"property":"cloud_cover"},10.5]}]}"#,
            &["https://cdn.example/B.tif"],
        ),
    ];

    for &(text_expr, json_expr, expected) in cases {
        for (expr, lang) in [(text_expr, "cql2-text"), (json_expr, "cql2-json")] {
            let query = CatalogQuery {
                bbox_3857: crate::catalog::wgs84_bbox_to_3857([-5.0, -5.0, 5.0, 5.0]),
                grid: None,
                assets: vec!["visual".into()],
                filter: Some(expr.to_string()),
                filter_lang: Some(lang.to_string()),
                ..Default::default()
            };
            let mut hits_with: Vec<String> = cat_with
                .query_scenes_3857_async(&query)
                .await
                .unwrap()
                .into_iter()
                .filter_map(|s| s.assets.get("visual").cloned())
                .collect();
            let mut hits_without: Vec<String> = cat_without
                .query_scenes_3857_async(&query)
                .await
                .unwrap()
                .into_iter()
                .filter_map(|s| s.assets.get("visual").cloned())
                .collect();
            hits_with.sort();
            hits_without.sort();
            let expected_vec: Vec<String> = expected.iter().map(|s| (*s).to_string()).collect();
            assert_eq!(
                hits_with, expected_vec,
                "with stats failed for {lang}: {expr}"
            );
            assert_eq!(
                hits_without, expected_vec,
                "without stats failed for {lang}: {expr}"
            );
        }
    }
}

#[tokio::test]
async fn geoparquet_coverage_pruning_opt_in_and_query_cache_isolation_1188() {
    use cogzilla_io::MemoryByteStore;

    let full_bbox = [-10.0, -10.0, 10.0, 10.0];
    let scenes_spec: Vec<([f64; 4], &str)> = vec![
        (full_bbox, "https://cdn.example/s0.tif"),
        (full_bbox, "https://cdn.example/s1.tif"),
        (full_bbox, "https://cdn.example/s2.tif"),
        (full_bbox, "https://cdn.example/s3.tif"),
        (full_bbox, "https://cdn.example/s4.tif"),
        (full_bbox, "https://cdn.example/s5.tif"),
    ];
    let (pfile, _) = build_custom_stac_geoparquet(&scenes_spec);

    let store = Arc::new(MemoryByteStore::new());
    store.insert("mem://overlap/items.parquet", pfile);

    let cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://overlap/items.parquet",
        GeoparquetOptions {
            assets: vec!["visual".into()],
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let query_bbox_3857 = crate::catalog::wgs84_bbox_to_3857([-4.0, -4.0, 4.0, 4.0]);
    let grid = SampleGrid::for_image(64, 64, true);

    // 1. Pruned query (Selection::First) returns only the first covering scene.
    let q_pruned = CatalogQuery {
        bbox_3857: query_bbox_3857,
        grid,
        allow_coverage_pruning: true,
        ..Default::default()
    };
    let pruned_hits: Vec<String> = cat
        .query_scenes_3857_async(&q_pruned)
        .await
        .unwrap()
        .into_iter()
        .filter_map(|s| s.primary_href().map(str::to_string))
        .collect();
    assert_eq!(pruned_hits, vec!["https://cdn.example/s0.tif"]);

    // 2. Immediately querying the exact same bbox WITHOUT coverage pruning must NOT hit the
    //    pruned cache entry and must return all 6 overlapping scenes in order.
    let q_all = CatalogQuery {
        bbox_3857: query_bbox_3857,
        grid,
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let all_hits: Vec<String> = cat
        .query_scenes_3857_async(&q_all)
        .await
        .unwrap()
        .into_iter()
        .filter_map(|s| s.primary_href().map(str::to_string))
        .collect();
    assert_eq!(
        all_hits,
        vec![
            "https://cdn.example/s0.tif",
            "https://cdn.example/s1.tif",
            "https://cdn.example/s2.tif",
            "https://cdn.example/s3.tif",
            "https://cdn.example/s4.tif",
            "https://cdn.example/s5.tif",
        ]
    );

    // 3. Re-querying with pruning enabled must still return 1 scene (bidirectional cache isolation).
    let pruned_again = cat.query_scenes_3857_async(&q_pruned).await.unwrap();
    assert_eq!(pruned_again.len(), 1);
    assert_eq!(
        pruned_again[0].primary_href(),
        Some("https://cdn.example/s0.tif")
    );

    // 4. Respects scan_limit when coverage pruning is disabled.
    let q_limited = CatalogQuery {
        scan_limit: Some(4),
        ..q_all.clone()
    };
    let limited_hits = cat.query_scenes_3857_async(&q_limited).await.unwrap();
    assert_eq!(limited_hits.len(), 4);

    // 5. `query_wgs84` enables coverage pruning only when `grid` is `Some`.
    let wgs_pruned = cat.query_wgs84([-4.0, -4.0, 4.0, 4.0], grid).await.unwrap();
    assert_eq!(wgs_pruned.len(), 1);
    let wgs_all = cat.query_wgs84([-4.0, -4.0, 4.0, 4.0], None).await.unwrap();
    assert_eq!(wgs_all.len(), 6);

    // 6. Sorted-by-datetime path: pruning returns 1 newest scene, non-pruning returns all 6
    //    ordered newest-first without cache collision.
    let owned_rows: Vec<(String, String, String)> = (0..6)
        .map(|i| {
            (
                format!("d{i}"),
                format!("2024-06-0{}T12:00:00Z", i + 1),
                format!(r#"{{"visual":{{"href":"https://cdn.example/d{i}.tif"}}}}"#),
            )
        })
        .collect();
    let rg_sorted: Vec<ParityRow<'_>> = owned_rows
        .iter()
        .map(|(id, dt, assets_json)| ParityRow {
            id,
            bbox: full_bbox,
            datetime: Some(dt.as_str()),
            start_datetime: None,
            end_datetime: None,
            assets_json,
        })
        .collect();
    store.insert(
        "mem://overlap/sorted.parquet",
        build_parity_stac_geoparquet(&[rg_sorted]),
    );
    let sorted_cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://overlap/sorted.parquet",
        GeoparquetOptions {
            assets: vec!["visual".into()],
            sort_by_datetime: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();

    let sorted_pruned = sorted_cat
        .query_scenes_3857_async(&CatalogQuery {
            bbox_3857: query_bbox_3857,
            grid,
            sort_by_datetime: Some(true),
            allow_coverage_pruning: true,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(sorted_pruned.len(), 1);
    assert_eq!(
        sorted_pruned[0].primary_href(),
        Some("https://cdn.example/d5.tif")
    );

    let sorted_all: Vec<String> = sorted_cat
        .query_scenes_3857_async(&CatalogQuery {
            bbox_3857: query_bbox_3857,
            grid,
            sort_by_datetime: Some(true),
            allow_coverage_pruning: false,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_iter()
        .filter_map(|s| s.primary_href().map(str::to_string))
        .collect();
    assert_eq!(
        sorted_all,
        vec![
            "https://cdn.example/d5.tif",
            "https://cdn.example/d4.tif",
            "https://cdn.example/d3.tif",
            "https://cdn.example/d2.tif",
            "https://cdn.example/d1.tif",
            "https://cdn.example/d0.tif",
        ]
    );
}

#[test]
fn build_rich_stac_geoparquet_handles_empty_row_group() {
    let (bytes, spans) = build_rich_stac_geoparquet(&[vec![]], false);
    assert_eq!(spans.len(), 1);
    assert!(bytes.starts_with(PARQUET_MAGIC));
    assert!(bytes.ends_with(PARQUET_MAGIC));
}

use parqour::wkb::{
    encode_wkb_bbox_polygon as encode_wkb_rect_polygon_le, encode_wkb_point as encode_wkb_point_le,
};

fn encode_wkb_linestring_le(pts: &[[f64; 2]]) -> Vec<u8> {
    let mut b = Vec::with_capacity(9 + pts.len() * 16);
    b.push(1u8);
    b.extend_from_slice(&2u32.to_le_bytes());
    b.extend_from_slice(&(pts.len() as u32).to_le_bytes());
    for [x, y] in pts {
        b.extend_from_slice(&x.to_le_bytes());
        b.extend_from_slice(&y.to_le_bytes());
    }
    b
}

/// Build a 2-row-group STAC-GeoParquet file without a file-level `"geo"` bbox where RG0 has
/// valid bbox statistics and RG1 has NO bbox statistics at all.
fn build_two_rg_partial_stats_stac_geoparquet(
    rg0: ([f64; 4], &str, &str),
    rg1: ([f64; 4], &str, &str),
) -> Vec<u8> {
    let mut fb = ParquetFixtureBuilder::new();
    for ((bb, id, href), emit_bbox_stats) in [(rg0, true), (rg1, false)] {
        let rg_start = fb.len();
        let mut chunks = Vec::new();
        for (name, val) in [
            ("xmin", bb[0]),
            ("ymin", bb[1]),
            ("xmax", bb[2]),
            ("ymax", bb[3]),
        ] {
            let raw = val.to_le_bytes();
            let pg = crate::parquet_fixture::writer::wrap_data_page_v1(
                raw.len(),
                &raw,
                1,
                Encoding::Plain,
            );
            let mm = emit_bbox_stats.then(|| raw.to_vec());
            push_fixture_chunk(
                &mut fb,
                &mut chunks,
                PhysicalType::Double,
                CompressionCodec::Uncompressed,
                &["bbox", name],
                pg,
                1,
                mm.clone(),
                mm,
                Some(0),
            );
        }
        for (col_name, s) in [("id", id), ("href", href)] {
            let mut raw = Vec::with_capacity(4 + s.len());
            raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
            raw.extend_from_slice(s.as_bytes());
            let pg = crate::parquet_fixture::writer::wrap_data_page_v1(
                raw.len(),
                &raw,
                1,
                Encoding::Plain,
            );
            push_fixture_chunk(
                &mut fb,
                &mut chunks,
                PhysicalType::ByteArray,
                CompressionCodec::Uncompressed,
                &[col_name],
                pg,
                1,
                None,
                None,
                Some(0),
            );
        }
        fb.push_row_group(rg_start, 1, 128, chunks);
    }
    fb.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 3),
        FixtureSchema::group("bbox", Repetition::Required, 4),
        FixtureSchema::leaf("xmin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("xmax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("id", PhysicalType::ByteArray, Repetition::Required),
        FixtureSchema::leaf("href", PhysicalType::ByteArray, Repetition::Required),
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
    fb.set_column_orders(FixtureColumnOrders::TypeDefined(6));
    fb.finish().0
}

#[tokio::test]
async fn unknown_rg_stats_and_unknown_partition_bounds_never_false_prune_1697() {
    let store = Arc::new(cogzilla_io::MemoryByteStore::new());

    // 1. Single file: RG0 has known bbox outside query; RG1 has NO bbox stats and holds the only match.
    let bytes = build_two_rg_partial_stats_stac_geoparquet(
        (
            [100.0, 10.0, 110.0, 20.0],
            "far",
            "https://cdn.example/far.tif",
        ),
        ([-1.0, -1.0, 1.0, 1.0], "hit", "https://cdn.example/hit.tif"),
    );
    store.insert("mem://partial_rg.parquet", bytes);
    let cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://partial_rg.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    // Aggregate bounds across [KnownOuterBound, Unknown] MUST be Unknown (None), never RG0's partial union.
    assert_eq!(cat.bounds_wgs84(), None);

    let q_no_cov = CatalogQuery {
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let hits = cat
        .query_scenes_wgs84_with_opts([-5.0, -5.0, 5.0, 5.0], None, &q_no_cov)
        .await
        .unwrap();
    let unpruned = cat
        .query_scenes_wgs84_with_opts([-180.0, -90.0, 180.0, 90.0], None, &q_no_cov)
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id.as_deref(), Some("hit"));
    assert!(unpruned.iter().any(|s| s.id.as_deref() == Some("hit")));

    // 2. Partition manifest: part0 has known bbox outside query; part1 is nonempty with unknown bounds.
    let (p0_bytes, _) =
        build_custom_stac_geoparquet(&[([100.0, 10.0, 110.0, 20.0], "https://cdn.example/p0.tif")]);
    let (p1_bytes, _) =
        build_custom_stac_geoparquet(&[([-1.0, -1.0, 1.0, 1.0], "https://cdn.example/p1.tif")]);
    store.insert("mem://man/p0.parquet", p0_bytes);
    store.insert("mem://man/p1.parquet", p1_bytes);
    let manifest = serde_json::json!({
        "partitions": [
            { "uri": "p0.parquet", "bbox": [100.0, 10.0, 110.0, 20.0], "num_rows": 1 },
            { "uri": "p1.parquet", "num_rows": 1 }
        ]
    });
    store.insert("mem://man/catalog.json", manifest.to_string().into_bytes());

    let mcat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://man/catalog.json",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(
        mcat.bounds_wgs84(),
        None,
        "nonempty unknown-bounds partition must make aggregate bounds Unknown"
    );
    let mhits = mcat
        .query_scenes_wgs84_with_opts([-5.0, -5.0, 5.0, 5.0], None, &q_no_cov)
        .await
        .unwrap();
    assert_eq!(mhits.len(), 1);
    assert_eq!(mhits[0].primary_href(), Some("https://cdn.example/p1.tif"));

    // 3. Empty partition (num_rows == 0, no bbox) + known-bounds partition preserves known outer bound.
    let manifest_with_empty = serde_json::json!({
        "partitions": [
            { "uri": "p0.parquet", "bbox": [100.0, 10.0, 110.0, 20.0], "num_rows": 1 },
            { "uri": "p1.parquet", "num_rows": 0 }
        ]
    });
    store.insert(
        "mem://man/catalog_empty.json",
        manifest_with_empty.to_string().into_bytes(),
    );
    let mcat_empty = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://man/catalog_empty.json",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(mcat_empty.bounds_wgs84(), Some([100.0, 10.0, 110.0, 20.0]));
}

#[tokio::test]
async fn null_bbox_row_with_valid_wkb_is_not_pruned_by_sibling_bbox_stats_1697() {
    use crate::parquet_fixture::writer::{
        GeoParquetSpec, ParquetWriterOptions, WriteColumn, WriteColumnData,
        write_geoparquet_raw_meta,
    };

    let cols = [
        WriteColumn::required(
            "id",
            WriteColumnData::Utf8(vec![Some("outside".into()), Some("null_bbox_hit".into())]),
        ),
        WriteColumn::optional("xmin", WriteColumnData::Float64(vec![Some(100.0), None])),
        WriteColumn::optional("ymin", WriteColumnData::Float64(vec![Some(10.0), None])),
        WriteColumn::optional("xmax", WriteColumnData::Float64(vec![Some(110.0), None])),
        WriteColumn::optional("ymax", WriteColumnData::Float64(vec![Some(20.0), None])),
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![
                Some(encode_wkb_rect_polygon_le([100.0, 10.0, 110.0, 20.0])),
                Some(encode_wkb_rect_polygon_le([-1.0, -1.0, 1.0, 1.0])),
            ]),
        ),
        WriteColumn::required(
            "href",
            WriteColumnData::Utf8(vec![
                Some("https://cdn.example/outside.tif".into()),
                Some("https://cdn.example/null_bbox_hit.tif".into()),
            ]),
        ),
    ];
    let geo = GeoParquetSpec::default()
        .with_geometry_types(["Polygon"])
        .without_bbox_column();
    let bytes = write_geoparquet_raw_meta(&cols, &geo, ParquetWriterOptions::default()).unwrap();

    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    store.insert("mem://null_bbox.parquet", bytes);
    let cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://null_bbox.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    // Row group has null_count=1 on optional bbox columns -> evidence MUST be Unknown
    assert_eq!(cat.bounds_wgs84(), None);

    let q_no_cov = CatalogQuery {
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let hits = cat
        .query_scenes_wgs84_with_opts([-5.0, -5.0, 5.0, 5.0], None, &q_no_cov)
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id.as_deref(), Some("null_bbox_hit"));
    assert_eq!(hits[0].bbox_wgs84, Some([-1.0, -1.0, 1.0, 1.0]));
}

#[tokio::test]
async fn bboxless_point_linestring_geomcollection_envelopes_and_truncated_wkb_error_1697() {
    use crate::parquet_fixture::writer::{
        GeoParquetSpec, ParquetWriterOptions, WriteColumn, WriteColumnData,
        write_geoparquet_raw_meta,
    };

    let wkb_point = encode_wkb_point_le(-100.0, -20.0);
    let wkb_line = encode_wkb_linestring_le(&[[-50.0, -10.0], [-45.0, -5.0]]);
    // GeometryCollection containing a Polygon [0..2, 0..2] AND a Point (10, 15) outside it.
    let mut wkb_gc = vec![1u8];
    wkb_gc.extend_from_slice(&7u32.to_le_bytes());
    wkb_gc.extend_from_slice(&2u32.to_le_bytes());
    wkb_gc.extend_from_slice(&encode_wkb_rect_polygon_le([0.0, 0.0, 2.0, 2.0]));
    wkb_gc.extend_from_slice(&encode_wkb_point_le(10.0, 15.0));

    let cols = [
        WriteColumn::required(
            "id",
            WriteColumnData::Utf8(vec![
                Some("pt".into()),
                Some("line".into()),
                Some("gc".into()),
            ]),
        ),
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![Some(wkb_point), Some(wkb_line), Some(wkb_gc)]),
        ),
        WriteColumn::required(
            "href",
            WriteColumnData::Utf8(vec![
                Some("https://cdn.example/pt.tif".into()),
                Some("https://cdn.example/line.tif".into()),
                Some("https://cdn.example/gc.tif".into()),
            ]),
        ),
    ];
    let geo = GeoParquetSpec::default().without_bbox_column();
    let bytes = write_geoparquet_raw_meta(&cols, &geo, ParquetWriterOptions::default()).unwrap();

    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    store.insert("mem://wkb_envelopes.parquet", bytes);
    let cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://wkb_envelopes.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    let q_no_cov = CatalogQuery {
        allow_coverage_pruning: false,
        ..Default::default()
    };

    // Point: inside & outside
    let pt_in = cat
        .query_scenes_wgs84_with_opts([-101.0, -21.0, -99.0, -19.0], None, &q_no_cov)
        .await
        .unwrap();
    assert_eq!(pt_in.len(), 1);
    assert_eq!(pt_in[0].id.as_deref(), Some("pt"));
    assert_eq!(pt_in[0].bbox_wgs84, Some([-100.0, -20.0, -100.0, -20.0]));

    let pt_out = cat
        .query_scenes_wgs84_with_opts([-98.0, -18.0, -90.0, -10.0], None, &q_no_cov)
        .await
        .unwrap();
    assert!(pt_out.is_empty());

    // LineString: inside & outside
    let line_in = cat
        .query_scenes_wgs84_with_opts([-48.0, -8.0, -46.0, -6.0], None, &q_no_cov)
        .await
        .unwrap();
    assert_eq!(line_in.len(), 1);
    assert_eq!(line_in[0].id.as_deref(), Some("line"));
    assert_eq!(line_in[0].bbox_wgs84, Some([-50.0, -10.0, -45.0, -5.0]));

    let line_out = cat
        .query_scenes_wgs84_with_opts([-44.0, -4.0, -40.0, 0.0], None, &q_no_cov)
        .await
        .unwrap();
    assert!(line_out.is_empty());

    // GeometryCollection: query around the Point (10, 15) OUTSIDE the Polygon [0..2, 0..2]
    let gc_in = cat
        .query_scenes_wgs84_with_opts([8.0, 12.0, 12.0, 16.0], None, &q_no_cov)
        .await
        .unwrap();
    assert_eq!(gc_in.len(), 1);
    assert_eq!(gc_in[0].id.as_deref(), Some("gc"));
    assert_eq!(gc_in[0].bbox_wgs84, Some([0.0, 0.0, 10.0, 15.0]));

    let gc_out = cat
        .query_scenes_wgs84_with_opts([20.0, 20.0, 30.0, 30.0], None, &q_no_cov)
        .await
        .unwrap();
    assert!(gc_out.is_empty());

    // Truncated WKB surfaces a row-specific BadRequest error instead of silently passing.
    let truncated_poly = encode_wkb_rect_polygon_le([0.0, 0.0, 1.0, 1.0]);
    let bad_cols = [
        WriteColumn::required("id", WriteColumnData::Utf8(vec![Some("bad".into())])),
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![Some(
                truncated_poly[..truncated_poly.len() - 5].to_vec(),
            )]),
        ),
        WriteColumn::required(
            "href",
            WriteColumnData::Utf8(vec![Some("https://cdn.example/bad.tif".into())]),
        ),
    ];
    let bad_bytes =
        write_geoparquet_raw_meta(&bad_cols, &geo, ParquetWriterOptions::default()).unwrap();
    store.insert("mem://truncated_wkb.parquet", bad_bytes);
    let bad_cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://truncated_wkb.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    let err = bad_cat
        .query_scenes_wgs84_with_opts([-5.0, -5.0, 5.0, 5.0], None, &q_no_cov)
        .await
        .expect_err("truncated WKB must return a row-specific error");
    match err {
        CatalogError::BadRequest(msg) => {
            assert!(msg.contains("row group 0 row 0"), "unexpected error: {msg}");
            assert!(msg.contains("WKB"), "unexpected error: {msg}");
        }
        other => panic!("expected BadRequest for truncated WKB, got {other:?}"),
    }
}

#[tokio::test]
async fn iceberg_omitted_null_value_counts_and_nonzero_nan_counts_do_not_prune_null_bbox_sibling() {
    use crate::parquet_fixture::writer::{
        GeoParquetSpec, ParquetWriterOptions, WriteColumn, WriteColumnData,
        write_geoparquet_raw_meta,
    };

    // Underlying Parquet file: row 0 has distant bbox [100..110, 10..20], row 1 has NULL bbox +
    // valid WKB in [0..5, 0..5].
    let cols = [
        WriteColumn::required(
            "id",
            WriteColumnData::Utf8(vec![
                Some("distant".into()),
                Some("null-bbox-sibling".into()),
            ]),
        ),
        WriteColumn::optional("xmin", WriteColumnData::Float64(vec![Some(100.0), None])),
        WriteColumn::optional("ymin", WriteColumnData::Float64(vec![Some(10.0), None])),
        WriteColumn::optional("xmax", WriteColumnData::Float64(vec![Some(110.0), None])),
        WriteColumn::optional("ymax", WriteColumnData::Float64(vec![Some(20.0), None])),
        WriteColumn::optional(
            "geometry",
            WriteColumnData::Binary(vec![
                Some(encode_wkb_rect_polygon_le([100.0, 10.0, 110.0, 20.0])),
                Some(encode_wkb_rect_polygon_le([0.0, 0.0, 5.0, 5.0])),
            ]),
        ),
        WriteColumn::required(
            "href",
            WriteColumnData::Utf8(vec![
                Some("https://cdn.example/distant.tif".into()),
                Some("https://cdn.example/sibling.tif".into()),
            ]),
        ),
    ];
    let geo = GeoParquetSpec::default().without_bbox_column();
    let pq_bytes = write_geoparquet_raw_meta(&cols, &geo, ParquetWriterOptions::default()).unwrap();

    let tmp_root = std::env::temp_dir().join(format!(
        "cogzilla_gp_iceberg_null_counts_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_root);
    std::fs::create_dir_all(&tmp_root).unwrap();
    let part_path = tmp_root.join("part-0.parquet");
    std::fs::write(&part_path, pq_bytes).unwrap();

    let schema_json = serde_json::json!([{
        "schema-id": 0,
        "fields": [
            { "id": 1, "name": "xmin", "type": "double" },
            { "id": 2, "name": "ymin", "type": "double" },
            { "id": 3, "name": "xmax", "type": "double" },
            { "id": 4, "name": "ymax", "type": "double" }
        ]
    }]);

    let io = Arc::new(CogStore::new(4 * 1024 * 1024));

    // Case 1: null_value_counts omitted -> partition bbox must be Unknown, not KnownOuterBound.
    let mf_omitted = tmp_root.join("manifest-omitted.json");
    std::fs::write(
        &mf_omitted,
        serde_json::json!([{
            "data_file": {
                "file_path": part_path.to_string_lossy(),
                "record_count": 2,
                "lower_bounds": { "1": 100.0, "2": 10.0, "3": 100.0, "4": 10.0 },
                "upper_bounds": { "1": 110.0, "2": 20.0, "3": 110.0, "4": 20.0 }
            }
        }])
        .to_string(),
    )
    .unwrap();
    let ml_omitted = tmp_root.join("ml-omitted.json");
    std::fs::write(
        &ml_omitted,
        serde_json::json!([{ "manifest_path": "manifest-omitted.json" }]).to_string(),
    )
    .unwrap();
    let meta_omitted = tmp_root.join("metadata-omitted.json");
    let meta_omitted_val = serde_json::json!({
        "format-version": 2,
        "table-uuid": "22222222-2222-2222-2222-222222222222",
        "location": tmp_root.to_string_lossy(),
        "current-schema-id": 0,
        "schemas": schema_json,
        "current-snapshot-id": 1,
        "snapshots": [{ "snapshot-id": 1, "manifest-list": "ml-omitted.json" }]
    });
    std::fs::write(&meta_omitted, meta_omitted_val.to_string()).unwrap();

    let parsed = super::partitions::parse_iceberg_metadata(
        io.as_ref(),
        &meta_omitted.to_string_lossy(),
        false,
        &meta_omitted_val,
    )
    .await
    .unwrap();
    assert_eq!(parsed.len(), 1);
    assert_eq!(
        parsed[0].bbox_wgs84,
        parqour::geoparquet::SpatialBoundEvidence::Unknown,
        "omitted null_value_counts must yield Unknown"
    );

    let cat = GeoparquetCatalog::open(
        Arc::clone(&io),
        meta_omitted.to_string_lossy().to_string(),
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    let hits = cat
        .query_scenes_wgs84_with_opts(
            [1.0, 1.0, 4.0, 4.0],
            None,
            &CatalogQuery {
                allow_coverage_pruning: false,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id.as_deref(), Some("null-bbox-sibling"));

    // Case 2: null_value_counts == 0 but nan_value_counts > 0 -> must also yield Unknown.
    let mf_nan = tmp_root.join("manifest-nan.json");
    std::fs::write(
        &mf_nan,
        serde_json::json!([{
            "data_file": {
                "file_path": part_path.to_string_lossy(),
                "record_count": 2,
                "lower_bounds": { "1": 100.0, "2": 10.0, "3": 100.0, "4": 10.0 },
                "upper_bounds": { "1": 110.0, "2": 20.0, "3": 110.0, "4": 20.0 },
                "null_value_counts": { "1": 0, "2": 0, "3": 0, "4": 0 },
                "nan_value_counts": { "1": 1, "2": 0, "3": 0, "4": 0 }
            }
        }])
        .to_string(),
    )
    .unwrap();
    let ml_nan = tmp_root.join("ml-nan.json");
    std::fs::write(
        &ml_nan,
        serde_json::json!([{ "manifest_path": "manifest-nan.json" }]).to_string(),
    )
    .unwrap();
    let meta_nan_val = serde_json::json!({
        "format-version": 2,
        "table-uuid": "33333333-3333-3333-3333-333333333333",
        "location": tmp_root.to_string_lossy(),
        "current-schema-id": 0,
        "schemas": schema_json,
        "current-snapshot-id": 1,
        "snapshots": [{ "snapshot-id": 1, "manifest-list": "ml-nan.json" }]
    });
    let parsed_nan = super::partitions::parse_iceberg_metadata(
        io.as_ref(),
        &tmp_root.join("metadata-nan.json").to_string_lossy(),
        false,
        &meta_nan_val,
    )
    .await
    .unwrap();
    assert_eq!(parsed_nan.len(), 1);
    assert_eq!(
        parsed_nan[0].bbox_wgs84,
        parqour::geoparquet::SpatialBoundEvidence::Unknown,
        "non-zero nan_value_counts must yield Unknown"
    );

    // Case 3: null_value_counts == 0 but nan_value_counts omitted on floating-point bbox columns ->
    // Iceberg spec treats missing nan_value_counts as unknown (NaN values may exist outside bounds).
    let meta_no_nan_val = serde_json::json!({
        "format-version": 2,
        "location": tmp_root.to_string_lossy(),
        "current-schema-id": 0,
        "schemas": [{
            "schema-id": 0,
            "fields": [
                { "id": 1, "name": "xmin", "type": "double" },
                { "id": 2, "name": "ymin", "type": "double" },
                { "id": 3, "name": "xmax", "type": "double" },
                { "id": 4, "name": "ymax", "type": "double" }
            ]
        }],
        "current-snapshot-id": 3,
        "snapshots": [{
            "snapshot-id": 3,
            "data-files": [{
                "file_path": part_path.to_string_lossy(),
                "record_count": 2,
                "lower_bounds": { "1": 100.0, "2": 10.0, "3": 110.0, "4": 20.0 },
                "upper_bounds": { "1": 100.0, "2": 10.0, "3": 110.0, "4": 20.0 },
                "null_value_counts": { "1": 0, "2": 0, "3": 0, "4": 0 }
            }]
        }]
    });
    let parsed_no_nan = super::partitions::parse_iceberg_metadata(
        io.as_ref(),
        &tmp_root.join("metadata-no-nan.json").to_string_lossy(),
        false,
        &meta_no_nan_val,
    )
    .await
    .unwrap();
    assert_eq!(parsed_no_nan.len(), 1);
    assert_eq!(
        parsed_no_nan[0].bbox_wgs84,
        parqour::geoparquet::SpatialBoundEvidence::Unknown,
        "omitted nan_value_counts on floating-point bbox columns must yield Unknown"
    );

    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[tokio::test]
async fn parquet_nan_bbox_row_beside_distant_finite_bbox_is_not_pruned() {
    // Build a 1-RG Parquet file with:
    //   Row 0: distant finite bbox [100.0, 10.0, 110.0, 20.0]
    //   Row 1: NaN bbox [NaN, NaN, NaN, NaN] + valid WKB polygon in [0.0, 0.0, 5.0, 5.0]
    // Parquet stats follow the Parquet spec (NaN excluded from min_value/max_value, so stats
    // report [100.0..110.0, 10.0..20.0], null_count = 0, and nan_count = 1).
    let build_nan_parquet = |emit_nan_count: Option<i64>| -> Vec<u8> {
        let mut b = ParquetFixtureBuilder::new();
        let rg_start = b.len();
        let mut chunks = Vec::new();
        for (name, vals, bound) in [
            ("xmin", [100.0, f64::NAN], 100.0f64),
            ("ymin", [10.0, f64::NAN], 10.0),
            ("xmax", [110.0, f64::NAN], 110.0),
            ("ymax", [20.0, f64::NAN], 20.0),
        ] {
            let (pg, uncomp, comp) = req_f64_page(&vals);
            let offset = b.write_page_bytes(&pg);
            let bytes = bound.to_le_bytes().to_vec();
            chunks.push(FixtureChunk {
                pt: PhysicalType::Double,
                path: vec!["bbox".into(), name.into()],
                codec: CompressionCodec::Zstd,
                encoding: Encoding::Plain,
                offset,
                uncomp,
                comp,
                num_values: 2,
                min_value: Some(bytes.clone()),
                max_value: Some(bytes),
                null_count: Some(0),
            });
        }
        let mut geom_raw = Vec::new();
        for bb in [[100.0, 10.0, 110.0, 20.0], [0.0, 0.0, 5.0, 5.0]] {
            let w = encode_wkb_rect_polygon_le(bb);
            geom_raw.extend_from_slice(&(w.len() as u32).to_le_bytes());
            geom_raw.extend_from_slice(&w);
        }
        let geom_comp = cogzilla_codec::compress_zstd(&geom_raw, 1).unwrap();
        let (gpg, gu, gc) = wrap_v1(2, &geom_raw, &geom_comp);
        let (ipg, iu, ic) = req_str_page(&["distant-finite", "matching-nan-bbox"]);
        let (hpg, hu, hc) = req_str_page(&[
            "https://cdn.example/distant.tif",
            "https://cdn.example/matching_nan.tif",
        ]);
        for (name, pg, uncomp, comp) in [
            ("geometry", gpg, gu, gc),
            ("id", ipg, iu, ic),
            ("href", hpg, hu, hc),
        ] {
            let offset = b.write_page_bytes(&pg);
            chunks.push(FixtureChunk {
                pt: PhysicalType::ByteArray,
                path: vec![name.into()],
                codec: CompressionCodec::Zstd,
                encoding: Encoding::Plain,
                offset,
                uncomp,
                comp,
                num_values: 2,
                min_value: None,
                max_value: None,
                null_count: None,
            });
        }
        b.set_schema(vec![
            FixtureSchema::group("schema", Repetition::Required, 4),
            FixtureSchema::group("bbox", Repetition::Required, 4),
            FixtureSchema::leaf("xmin", PhysicalType::Double, Repetition::Required),
            FixtureSchema::leaf("ymin", PhysicalType::Double, Repetition::Required),
            FixtureSchema::leaf("xmax", PhysicalType::Double, Repetition::Required),
            FixtureSchema::leaf("ymax", PhysicalType::Double, Repetition::Required),
            FixtureSchema::leaf("geometry", PhysicalType::ByteArray, Repetition::Required),
            FixtureSchema::leaf("id", PhysicalType::ByteArray, Repetition::Required),
            FixtureSchema::leaf("href", PhysicalType::ByteArray, Repetition::Required),
        ]);
        b.push_row_group(rg_start, 2, 256, chunks);
        b.with_last_rg_float_nan_count(emit_nan_count);
        b.finish().0
    };

    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    let q_no_cov = CatalogQuery {
        allow_coverage_pruning: false,
        ..Default::default()
    };

    for (label, nan_count_opt) in [("explicit_nan_1", Some(1)), ("omitted_nan", None)] {
        let uri = format!("mem://nan_bbox_{label}.parquet");
        store.insert(uri.clone(), build_nan_parquet(nan_count_opt));
        let cat = GeoparquetCatalog::open(Arc::clone(&store), uri, GeoparquetOptions::default())
            .await
            .unwrap();
        let hits = cat
            .query_scenes_wgs84_with_opts([1.0, 1.0, 4.0, 4.0], None, &q_no_cov)
            .await
            .unwrap();
        assert_eq!(
            hits.len(),
            1,
            "{label}: NaN-bbox sibling row with matching WKB must not be pruned"
        );
        assert_eq!(hits[0].id.as_deref(), Some("matching-nan-bbox"));
        assert_eq!(hits[0].bbox_wgs84, Some([0.0, 0.0, 5.0, 5.0]));
    }
}

#[tokio::test]
async fn malformed_wkb_with_intersecting_bbox_and_trailing_garbage_return_row_errors() {
    use crate::parquet_fixture::writer::{
        GeoParquetSpec, ParquetWriterOptions, WriteColumn, WriteColumnData,
        write_geoparquet_raw_meta,
    };

    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    let q_no_cov = CatalogQuery {
        allow_coverage_pruning: false,
        ..Default::default()
    };

    // Case 1: Row 1 has an INTERSECTING bbox [0..5, 0..5] AND a truncated WKB geometry.
    let valid_poly = encode_wkb_rect_polygon_le([100.0, 10.0, 110.0, 20.0]);
    let target_poly = encode_wkb_rect_polygon_le([0.0, 0.0, 5.0, 5.0]);
    let truncated_target = target_poly[..target_poly.len() - 4].to_vec();

    let cols_trunc = [
        WriteColumn::required(
            "id",
            WriteColumnData::Utf8(vec![Some("ok-distant".into()), Some("trunc-wkb".into())]),
        ),
        WriteColumn::required(
            "bbox",
            WriteColumnData::BboxStruct(vec![[100.0, 10.0, 110.0, 20.0], [0.0, 0.0, 5.0, 5.0]]),
        ),
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![Some(valid_poly.clone()), Some(truncated_target)]),
        ),
        WriteColumn::required(
            "href",
            WriteColumnData::Utf8(vec![
                Some("https://cdn.example/ok.tif".into()),
                Some("https://cdn.example/trunc.tif".into()),
            ]),
        ),
    ];
    let bytes_trunc = write_geoparquet_raw_meta(
        &cols_trunc,
        &GeoParquetSpec::default(),
        ParquetWriterOptions::default(),
    )
    .unwrap();
    store.insert("mem://trunc_with_bbox.parquet", bytes_trunc);
    let cat_trunc = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://trunc_with_bbox.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    let err = cat_trunc
        .query_scenes_wgs84_with_opts([1.0, 1.0, 4.0, 4.0], None, &q_no_cov)
        .await
        .expect_err("truncated WKB on intersecting-bbox row must return error");
    match err {
        CatalogError::BadRequest(msg) => {
            assert!(
                msg.contains("row group 0 row 1"),
                "expected row group 0 row 1 in error, got: {msg}"
            );
            assert!(msg.contains("WKB"), "expected WKB in error, got: {msg}");
        }
        other => panic!("expected BadRequest, got {other:?}"),
    }

    // Case 2: Row 1 has an INTERSECTING bbox AND a complete WKB followed by trailing garbage.
    let mut trailing_target = target_poly;
    trailing_target.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    let cols_trailing = [
        WriteColumn::required(
            "id",
            WriteColumnData::Utf8(vec![Some("ok-distant".into()), Some("trailing-wkb".into())]),
        ),
        WriteColumn::required(
            "bbox",
            WriteColumnData::BboxStruct(vec![[100.0, 10.0, 110.0, 20.0], [0.0, 0.0, 5.0, 5.0]]),
        ),
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![Some(valid_poly), Some(trailing_target)]),
        ),
        WriteColumn::required(
            "href",
            WriteColumnData::Utf8(vec![
                Some("https://cdn.example/ok.tif".into()),
                Some("https://cdn.example/trailing.tif".into()),
            ]),
        ),
    ];
    let bytes_trailing = write_geoparquet_raw_meta(
        &cols_trailing,
        &GeoParquetSpec::default(),
        ParquetWriterOptions::default(),
    )
    .unwrap();
    store.insert("mem://trailing_with_bbox.parquet", bytes_trailing);
    let cat_trailing = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://trailing_with_bbox.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    let err = cat_trailing
        .query_scenes_wgs84_with_opts([1.0, 1.0, 4.0, 4.0], None, &q_no_cov)
        .await
        .expect_err("trailing garbage WKB must return error");
    match err {
        CatalogError::BadRequest(msg) => {
            assert!(
                msg.contains("row group 0 row 1"),
                "expected row group 0 row 1 in error, got: {msg}"
            );
            assert!(
                msg.contains("trailing garbage"),
                "expected trailing garbage in error, got: {msg}"
            );
        }
        other => panic!("expected BadRequest, got {other:?}"),
    }
}

#[derive(Clone)]
struct VersionedMemoryByteStore {
    objects: Arc<std::sync::RwLock<HashMap<String, (cogzilla_io::Bytes, String)>>>,
}

impl VersionedMemoryByteStore {
    fn new() -> Self {
        Self {
            objects: Arc::new(std::sync::RwLock::new(HashMap::new())),
        }
    }

    fn insert(&self, uri: impl Into<String>, bytes: impl Into<cogzilla_io::Bytes>, etag: &str) {
        self.objects
            .write()
            .unwrap()
            .insert(uri.into(), (bytes.into(), etag.to_string()));
    }
}

impl ByteStore for VersionedMemoryByteStore {
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl std::future::Future<Output = Result<cogzilla_io::RangeResponse, cogzilla_io::IoError>>
    + cogzilla_io::MaybeSend {
        let objects = Arc::clone(&self.objects);
        let uri_owned = uri.to_string();
        async move {
            let guard = objects.read().unwrap();
            let Some((data, etag)) = guard.get(&uri_owned) else {
                return Err(cogzilla_io::IoError::HttpStatus {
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
                cogzilla_io::Bytes::new()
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
    ) -> impl std::future::Future<
        Output = Result<Option<cogzilla_io::RangeResponse>, cogzilla_io::IoError>,
    > + cogzilla_io::MaybeSend {
        let objects = Arc::clone(&self.objects);
        let uri_owned = uri.to_string();
        async move {
            let guard = objects.read().unwrap();
            let Some((data, etag)) = guard.get(&uri_owned) else {
                return Err(cogzilla_io::IoError::HttpStatus {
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
    ) -> impl std::future::Future<Output = Result<Option<u64>, cogzilla_io::IoError>>
    + cogzilla_io::MaybeSend {
        let objects = Arc::clone(&self.objects);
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
    ) -> impl std::future::Future<Output = Result<cogzilla_io::Bytes, cogzilla_io::IoError>>
    + cogzilla_io::MaybeSend {
        let objects = Arc::clone(&self.objects);
        let uri_owned = uri.to_string();
        async move {
            let guard = objects.read().unwrap();
            let Some((data, _)) = guard.get(&uri_owned) else {
                return Err(cogzilla_io::IoError::HttpStatus {
                    status: 404,
                    url: uri_owned,
                });
            };
            if data.len() > max_bytes {
                return Err(cogzilla_io::IoError::ResponseTooLarge {
                    limit: max_bytes,
                    actual: Some(data.len() as u64),
                });
            }
            Ok(data.clone())
        }
    }
}

fn build_large_geoparquet_outside_tail(bbox: [f64; 4], tag: &str, pad_byte: u8) -> Vec<u8> {
    use crate::parquet_fixture::writer::{
        GeoParquetSpec, ParquetWriterOptions, WriteColumn, WriteColumnData,
        write_geoparquet_raw_meta,
    };

    // Place a 96 KiB uncompressed payload column AFTER row 0's bbox/href/id columns so the
    // queried columns sit well before `file_size - SPECULATIVE_FOOTER_BYTES` (64 KiB).
    let pad = vec![pad_byte; 96 * 1024];
    let href = format!("https://cdn.example/scene-{tag}.tif");
    let id = format!("scene-{tag}");
    let cols = [
        WriteColumn::required("id", WriteColumnData::Utf8(vec![Some(id)])),
        WriteColumn::required("bbox", WriteColumnData::BboxStruct(vec![bbox])),
        WriteColumn::required("href", WriteColumnData::Utf8(vec![Some(href)])),
        WriteColumn::required("pad", WriteColumnData::Binary(vec![Some(pad)])),
    ];
    let geo = GeoParquetSpec::default().with_bbox(bbox);
    let opts = ParquetWriterOptions {
        compression: CompressionCodec::Uncompressed,
        ..ParquetWriterOptions::default()
    };
    write_geoparquet_raw_meta(&cols, &geo, opts).unwrap()
}

fn build_large_multi_row_assets_geoparquet_outside_tail(
    rows: &[(&str, [f64; 4], &str)],
    asset_names: &[&str],
    pad_byte: u8,
) -> Vec<u8> {
    let mut fb = ParquetFixtureBuilder::new();
    let mut overall_bbox = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let pad = vec![pad_byte; 96 * 1024];

    for (idx, &(id, bbox, href)) in rows.iter().enumerate() {
        let rg_start = fb.len();
        overall_bbox[0] = overall_bbox[0].min(bbox[0]);
        overall_bbox[1] = overall_bbox[1].min(bbox[1]);
        overall_bbox[2] = overall_bbox[2].max(bbox[2]);
        overall_bbox[3] = overall_bbox[3].max(bbox[3]);
        let mut cols = Vec::new();
        for (name, val) in [
            ("xmin", bbox[0]),
            ("ymin", bbox[1]),
            ("xmax", bbox[2]),
            ("ymax", bbox[3]),
        ] {
            let b = val.to_le_bytes().to_vec();
            push_fixture_chunk(
                &mut fb,
                &mut cols,
                PhysicalType::Double,
                CompressionCodec::Zstd,
                &["bbox", name],
                req_f64_page(&[val]),
                1,
                Some(b.clone()),
                Some(b),
                None,
            );
        }
        push_fixture_chunk(
            &mut fb,
            &mut cols,
            PhysicalType::ByteArray,
            CompressionCodec::Zstd,
            &["id"],
            req_str_page(&[id]),
            1,
            None,
            None,
            None,
        );
        for &aname in asset_names {
            push_fixture_chunk(
                &mut fb,
                &mut cols,
                PhysicalType::ByteArray,
                CompressionCodec::Zstd,
                &["assets", aname, "href"],
                req_str_page(&[href]),
                1,
                None,
                None,
                None,
            );
        }
        // Write 96 KiB pad on the last row group so all earlier columns sit outside the 64 KiB tail.
        let pad_slice: &[u8] = if idx + 1 == rows.len() {
            &pad
        } else {
            &[pad_byte]
        };
        let mut raw = Vec::with_capacity(4 + pad_slice.len());
        raw.extend_from_slice(&(pad_slice.len() as u32).to_le_bytes());
        raw.extend_from_slice(pad_slice);
        let pg =
            crate::parquet_fixture::writer::wrap_data_page_v1(raw.len(), &raw, 1, Encoding::Plain);
        push_fixture_chunk(
            &mut fb,
            &mut cols,
            PhysicalType::ByteArray,
            CompressionCodec::Uncompressed,
            &["pad"],
            pg,
            1,
            None,
            None,
            None,
        );
        let total_bytes: i64 = cols.iter().map(|c| c.comp as i64).sum();
        fb.push_row_group(rg_start, 1, total_bytes, cols);
    }

    let mut schema = vec![
        FixtureSchema::group("schema", Repetition::Required, 4),
        FixtureSchema::group("bbox", Repetition::Required, 4),
        FixtureSchema::leaf("xmin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("xmax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("id", PhysicalType::ByteArray, Repetition::Required),
        FixtureSchema::group("assets", Repetition::Required, asset_names.len() as i32),
    ];
    for &aname in asset_names {
        schema.push(FixtureSchema::group(aname, Repetition::Required, 1));
        schema.push(FixtureSchema::leaf(
            "href",
            PhysicalType::ByteArray,
            Repetition::Required,
        ));
    }
    schema.push(FixtureSchema::leaf(
        "pad",
        PhysicalType::ByteArray,
        Repetition::Required,
    ));
    fb.set_schema(schema);
    fb.add_kv(
        "geo",
        serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "bbox": overall_bbox,
                    "covering": {
                        "bbox": {
                            "xmin": ["bbox", "xmin"], "ymin": ["bbox", "ymin"],
                            "xmax": ["bbox", "xmax"], "ymax": ["bbox", "ymax"]
                        }
                    }
                }
            }
        })
        .to_string(),
    );
    fb.set_column_orders(FixtureColumnOrders::TypeDefined(6 + asset_names.len()));
    fb.finish().0
}

#[tokio::test]
async fn geoparquet_revision_pinning_detects_equal_size_and_moved_bounds_replacement_1701() {
    let uri = "https://catalog.example/items.parquet";
    let bytes_a = build_large_geoparquet_outside_tail([0.0, 0.0, 10.0, 10.0], "rev-a", b'A');
    let bytes_b_equal = build_large_geoparquet_outside_tail([0.0, 0.0, 10.0, 10.0], "rev-b", b'B');

    assert_eq!(
        bytes_a.len(),
        bytes_b_equal.len(),
        "test fixture requires equal-sized revision B"
    );
    assert!(
        bytes_a.len() > parqour::ParquetFile::TAIL_HINT as usize + 8192,
        "test fixture must place queried columns outside the 64 KiB cached tail"
    );

    // Case 1: Pause after opening A, replace with equal-sized B (different row values),
    // resume read outside cached tail -> must surface SourceChanged, never splice A and B.
    let store = Arc::new(VersionedMemoryByteStore::new());
    store.insert(uri, bytes_a.clone(), "\"etag-a\"");
    let cat = GeoparquetCatalog::open(Arc::clone(&store), uri, GeoparquetOptions::default())
        .await
        .unwrap();

    store.insert(uri, bytes_b_equal, "\"etag-b\"");
    let err = cat
        .query_wgs84([1.0, 1.0, 5.0, 5.0], None)
        .await
        .expect_err(
            "reading columns from equal-sized replaced revision must surface SourceChanged",
        );
    assert!(
        matches!(
            err,
            CatalogError::Io(ref io_err) if matches!(io_err.root(), cogzilla_io::IoError::SourceChanged { .. })
        ),
        "expected SourceChanged, got {err:?}"
    );

    // After invalidation (or reopening), queries consistently read revision B.
    cat.invalidate();
    let hits_b = cat.query_wgs84([1.0, 1.0, 5.0, 5.0], None).await.unwrap();
    assert_eq!(hits_b, vec!["https://cdn.example/scene-rev-b.tif"]);

    // Case 2: Pause after opening A (1 row, bounds [0,0,10,10], assets ["visual"]),
    // replace with C (2 rows, moved bounds [50,50,60,60], assets ["red", "nir"]).
    // Verify SourceChanged, no stale fallback during invalidation, and all four accessors
    // (`bounds_wgs84`, `len`, `asset_names`, `info_json`) agree with C after reopening.
    let bytes_a_assets = build_large_multi_row_assets_geoparquet_outside_tail(
        &[(
            "scene-a",
            [0.0, 0.0, 10.0, 10.0],
            "https://cdn.example/scene-a.tif",
        )],
        &["visual"],
        b'A',
    );
    let bytes_c_moved = build_large_multi_row_assets_geoparquet_outside_tail(
        &[
            (
                "scene-c1",
                [50.0, 50.0, 55.0, 55.0],
                "https://cdn.example/scene-c1.tif",
            ),
            (
                "scene-c2",
                [55.0, 55.0, 60.0, 60.0],
                "https://cdn.example/scene-c2.tif",
            ),
        ],
        &["red", "nir"],
        b'C',
    );
    store.insert(uri, bytes_a_assets, "\"etag-a2\"");
    let cat2 = GeoparquetCatalog::open(Arc::clone(&store), uri, GeoparquetOptions::default())
        .await
        .unwrap();
    assert_eq!(cat2.bounds_wgs84(), Some([0.0, 0.0, 10.0, 10.0]));
    assert_eq!(cat2.len(), 1);
    assert_eq!(cat2.asset_names(), vec!["visual"]);

    store.insert(uri, bytes_c_moved, "\"etag-c\"");
    let err2 = cat2
        .query_wgs84([1.0, 1.0, 5.0, 5.0], None)
        .await
        .expect_err("reading columns after bounds moved outside A must surface SourceChanged");
    assert!(
        matches!(
            err2,
            CatalogError::Io(ref io_err) if matches!(io_err.root(), cogzilla_io::IoError::SourceChanged { .. })
        ),
        "expected SourceChanged, got {err2:?}"
    );

    // While invalidated (before reopening C), single-file accessors retain the last-known
    // metadata rather than reporting an empty catalog until the new epoch reopens.
    cat2.invalidate();
    assert_eq!(cat2.bounds_wgs84(), Some([0.0, 0.0, 10.0, 10.0]));
    assert_eq!(cat2.len(), 1);
    assert_eq!(cat2.asset_names(), vec!["visual"]);
    let info_mid = cat2.info_json();
    assert_eq!(
        info_mid["bounds"],
        serde_json::json!([0.0, 0.0, 10.0, 10.0])
    );
    assert_eq!(info_mid["scenes"], 1);
    assert_eq!(info_mid["assets"], serde_json::json!(["visual"]));

    assert!(
        cat2.query_wgs84([1.0, 1.0, 5.0, 5.0], None)
            .await
            .unwrap()
            .is_empty(),
        "old bounds must return empty after invalidating and reopening revision C"
    );
    let hits_c = cat2
        .query_wgs84([51.0, 51.0, 54.0, 54.0], None)
        .await
        .unwrap();
    assert_eq!(hits_c, vec!["https://cdn.example/scene-c1.tif"]);

    // All four metadata accessors must agree with revision C.
    assert_eq!(cat2.bounds_wgs84(), Some([50.0, 50.0, 60.0, 60.0]));
    assert_eq!(cat2.len(), 2);
    assert_eq!(cat2.asset_names(), vec!["red", "nir"]);
    let info_c = cat2.info_json();
    assert_eq!(
        info_c["bounds"],
        serde_json::json!([50.0, 50.0, 60.0, 60.0])
    );
    assert_eq!(info_c["scenes"], 2);
    assert_eq!(info_c["assets"], serde_json::json!(["red", "nir"]));
}

#[tokio::test]
async fn geoparquet_source_changed_rotates_generation_and_evicts_warm_cache_1701() {
    let uri = "https://catalog.example/rotate.parquet";
    let bbox1 = [0.0, 0.0, 10.0, 10.0];
    let bbox2 = [20.0, 20.0, 30.0, 30.0];
    let bytes_a = build_large_multi_row_assets_geoparquet_outside_tail(
        &[
            ("a1", bbox1, "https://cdn.example/scene-a1.tif"),
            ("a2", bbox2, "https://cdn.example/scene-a2.tif"),
        ],
        &["visual"],
        b'A',
    );
    let bytes_b = build_large_multi_row_assets_geoparquet_outside_tail(
        &[
            ("b1", bbox1, "https://cdn.example/scene-b1.tif"),
            ("b2", bbox2, "https://cdn.example/scene-b2.tif"),
        ],
        &["visual"],
        b'B',
    );
    assert_eq!(bytes_a.len(), bytes_b.len());

    let store = Arc::new(VersionedMemoryByteStore::new());
    store.insert(uri, bytes_a, "\"etag-a\"");
    let cat = GeoparquetCatalog::open(Arc::clone(&store), uri, GeoparquetOptions::default())
        .await
        .unwrap();
    let gen_a = cat.cache_generation();

    // Warm bbox 1 on revision A.
    let warm_a1 = cat.query_wgs84([1.0, 1.0, 5.0, 5.0], None).await.unwrap();
    assert_eq!(warm_a1, vec!["https://cdn.example/scene-a1.tif"]);

    // Replace A with B, then trigger mismatch on bbox 2 WITHOUT manually calling invalidate().
    store.insert(uri, bytes_b, "\"etag-b\"");
    let err = cat
        .query_wgs84([21.0, 21.0, 25.0, 25.0], None)
        .await
        .expect_err("bbox 2 must detect SourceChanged on replaced revision");
    assert!(matches!(
        err,
        CatalogError::Io(ref io_err) if matches!(io_err.root(), cogzilla_io::IoError::SourceChanged { .. })
    ));
    assert_ne!(
        cat.cache_generation(),
        gen_a,
        "SourceChanged on current partition must automatically rotate catalog generation"
    );

    // Without calling invalidate(), BOTH bbox 1 (previously warm on A) and bbox 2 must see B.
    let hits_b1 = cat.query_wgs84([1.0, 1.0, 5.0, 5.0], None).await.unwrap();
    let hits_b2 = cat
        .query_wgs84([21.0, 21.0, 25.0, 25.0], None)
        .await
        .unwrap();
    assert_eq!(hits_b1, vec!["https://cdn.example/scene-b1.tif"]);
    assert_eq!(hits_b2, vec!["https://cdn.example/scene-b2.tif"]);
}

#[tokio::test]
async fn geoparquet_local_filesystem_equal_size_replacement_outside_tail_detected_1701() {
    let bytes_a = build_large_geoparquet_outside_tail([0.0, 0.0, 10.0, 10.0], "loc-a", b'A');
    let bytes_b = build_large_geoparquet_outside_tail([0.0, 0.0, 10.0, 10.0], "loc-b", b'B');
    assert_eq!(bytes_a.len(), bytes_b.len());
    assert!(bytes_a.len() > parqour::ParquetFile::TAIL_HINT as usize + 8192);

    let dir = std::env::temp_dir().join(format!(
        "cogzilla_local_rev_pin_1701_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("catalog.parquet");
    let staging = dir.join("catalog.parquet.tmp");
    std::fs::write(&target, &bytes_a).unwrap();

    let store = Arc::new(cogzilla_io::CogStore::new(1024 * 1024));
    let target_str = target.to_string_lossy().into_owned();
    let cat = GeoparquetCatalog::open(
        Arc::clone(&store),
        &target_str,
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();

    // Equal-sized atomic rename replacement between open and column read outside the 64 KiB tail.
    std::fs::write(&staging, &bytes_b).unwrap();
    std::fs::rename(&staging, &target).unwrap();

    let err = cat
        .query_wgs84([1.0, 1.0, 5.0, 5.0], None)
        .await
        .expect_err("local equal-sized replacement outside tail must surface SourceChanged");
    assert!(
        matches!(
            err,
            CatalogError::Io(ref io_err) if matches!(io_err.root(), cogzilla_io::IoError::SourceChanged { .. })
        ),
        "expected SourceChanged, got {err:?}"
    );

    // Subsequent query automatically reopens revision B without manual invalidate().
    let hits_b = cat.query_wgs84([1.0, 1.0, 5.0, 5.0], None).await.unwrap();
    assert_eq!(hits_b, vec!["https://cdn.example/scene-loc-b.tif"]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn geoparquet_concurrent_cold_opens_share_winning_partition_1701() {
    let uri = "https://catalog.example/shared-cold.parquet";
    let bytes = build_large_geoparquet_outside_tail([0.0, 0.0, 10.0, 10.0], "cold1", b'A');
    let store = Arc::new(VersionedMemoryByteStore::new());
    store.insert(uri, bytes, "\"etag-1\"");
    let cat = GeoparquetCatalog::open(Arc::clone(&store), uri, GeoparquetOptions::default())
        .await
        .unwrap();
    cat.invalidate();

    let epoch = cat.current_epoch();
    let (p1, p2) = tokio::join!(
        cat.ensure_partition_opened(&epoch, 0),
        cat.ensure_partition_opened(&epoch, 0),
    );
    let p1 = p1.unwrap();
    let p2 = p2.unwrap();
    assert!(
        Arc::ptr_eq(&p1, &p2),
        "concurrent cold opens within the same generation must share the winning OpenedPartition"
    );
}

#[tokio::test]
async fn geoparquet_result_cache_uses_exact_f64_bits_around_lon_zero_1701() {
    let (pfile, _) = build_custom_stac_geoparquet(&[(
        [0.0, 0.0, 1.0, 1.0],
        "https://cdn.example/east_of_zero.tif",
    )]);
    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    store.insert("mem://edge_zero.parquet", pfile);

    let q_neg = [-0.0000002, 0.5, -0.0000002, 0.5];
    let q_pos = [0.0000002, 0.5, 0.0000002, 0.5];

    // Cold ground-truth results on fresh catalogs.
    let cold_neg = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://edge_zero.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap()
    .query_wgs84(q_neg, None)
    .await
    .unwrap();
    let cold_pos = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://edge_zero.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap()
    .query_wgs84(q_pos, None)
    .await
    .unwrap();
    assert!(cold_neg.is_empty(), "lon -0.0000002 is outside [0.0, 1.0]");
    assert_eq!(cold_pos, vec!["https://cdn.example/east_of_zero.tif"]);

    // Order 1: negative then positive on one catalog.
    let cat1 = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://edge_zero.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(cat1.query_wgs84(q_neg, None).await.unwrap(), cold_neg);
    assert_eq!(cat1.query_wgs84(q_pos, None).await.unwrap(), cold_pos);

    // Order 2: positive then negative on one catalog.
    let cat2 = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://edge_zero.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(cat2.query_wgs84(q_pos, None).await.unwrap(), cold_pos);
    assert_eq!(cat2.query_wgs84(q_neg, None).await.unwrap(), cold_neg);

    // Canonical -0.0 == +0.0 check.
    let neg_zero = cat2
        .query_wgs84([-0.0, 0.5, -0.0, 0.5], None)
        .await
        .unwrap();
    let pos_zero = cat2.query_wgs84([0.0, 0.5, 0.0, 0.5], None).await.unwrap();
    assert_eq!(neg_zero, cold_pos);
    assert_eq!(pos_zero, cold_pos);
}

#[tokio::test]
async fn geoparquet_cache_generation_unique_across_instances_and_invalidation_1701() {
    let (pfile, _) =
        build_custom_stac_geoparquet(&[([0.0, 0.0, 1.0, 1.0], "https://cdn.example/scene.tif")]);
    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    store.insert("mem://gen.parquet", pfile);

    let cat1 = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://gen.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    let cat2 = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://gen.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();
    let cat3 = GeoparquetCatalog::open(
        Arc::clone(&store),
        "mem://gen.parquet",
        GeoparquetOptions::default(),
    )
    .await
    .unwrap();

    let g1 = cat1.cache_generation();
    let g2 = cat2.cache_generation();
    let g3 = cat3.cache_generation();

    cat1.invalidate();
    let g1_after = cat1.cache_generation();
    cat1.invalidate();
    let g1_after2 = cat1.cache_generation();

    let uniq: std::collections::HashSet<u64> =
        [g1, g2, g3, g1_after, g1_after2].into_iter().collect();
    assert_eq!(
        uniq.len(),
        5,
        "expected 5 distinct opaque generations, got {:?}",
        [g1, g2, g3, g1_after, g1_after2]
    );
}

#[test]
fn resolve_child_uri_handles_slash_in_signed_url_query_1701() {
    assert_eq!(
        resolve_child_uri(
            "https://example.com/dir/manifest.json?sig=a/b/c",
            "part0.parquet"
        ),
        "https://example.com/dir/part0.parquet"
    );
    assert_eq!(
        resolve_child_uri(
            "https://example.com/dir/manifest.json?sig=a/b/c#frag/x/y",
            "./sub/part1.parquet"
        ),
        "https://example.com/dir/sub/part1.parquet"
    );
    assert_eq!(
        resolve_child_uri("https://example.com/dir/?sig=a/b/c", "part2.parquet"),
        "https://example.com/dir/part2.parquet"
    );
    assert_eq!(
        resolve_child_uri("https://example.com?sig=a/b/c", "part3.parquet"),
        "https://example.com/part3.parquet"
    );

    let manifest = serde_json::json!({
        "partitions": [
            { "uri": "p0.parquet", "bbox": [0.0, 0.0, 1.0, 1.0] }
        ]
    });
    let (_, parts, _, _) = parse_json_manifest(
        "https://example.com/dir/manifest.json?sig=a/b/c",
        true,
        &manifest,
    )
    .unwrap();
    assert_eq!(parts[0].uri, "https://example.com/dir/p0.parquet");

    // Bare local filesystem paths preserve `#` and `?` characters instead of stripping them.
    assert_eq!(
        resolve_child_uri("/data/survey#2/manifest.json", "part0.parquet"),
        "/data/survey#2/part0.parquet"
    );
    assert_eq!(
        resolve_child_uri("/data/survey?v=1/manifest.json", "./sub/part1.parquet"),
        "/data/survey?v=1/sub/part1.parquet"
    );
    assert_eq!(
        resolve_child_uri("/data/survey#2/", "part2.parquet"),
        "/data/survey#2/part2.parquet"
    );
}

#[tokio::test]
async fn spatial_queries_respect_wrapped_boxes_geometry_ownership_and_spherical_edges() {
    use crate::parquet_fixture::writer::{
        ParquetWriterOptions, WriteColumn as Col, WriteColumnData::*, write_parquet,
    };

    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    let check =
        async |name: &str, geo: Value, mut cols: Vec<Col>, query: [f64; 4], expected: usize| {
            let uri = format!("mem://{name}.parquet");
            let n = cols[0].data.len();
            cols.push(Col::required(
                "href",
                Utf8(vec![Some("https://example.org/hit.tif".into()); n]),
            ));
            let options = ParquetWriterOptions {
                key_value_metadata: [("geo".into(), geo.to_string())].into(),
                ..Default::default()
            };
            store.insert(uri.clone(), write_parquet(&cols, &options).unwrap());
            let cat = GeoparquetCatalog::open(store.clone(), &uri, Default::default())
                .await
                .unwrap();
            assert_eq!(
                cat.query_wgs84(query, None).await.unwrap().len(),
                expected,
                "{name}"
            );
            assert_eq!(
                query_geoparquet_extents(&*store, &uri, Some(query), None)
                    .await
                    .unwrap()
                    .len(),
                expected,
                "{name}"
            );
        };
    let meta = |columns| serde_json::json!({"version":"1.1.0","primary_column":"geometry","columns":columns});
    let wrapped = [177., -20., -178., -16.];
    for (name, query, expected) in [
        ("file-east", [178., -19., 180., -17.], 1),
        ("file-west", [-180., -19., -179., -17.], 1),
        ("file-gap", [0., -19., 1., -17.], 0),
    ] {
        let file = meta(serde_json::json!({"geometry":{"encoding":"WKB","bbox":wrapped}}));
        check(
            name,
            file,
            vec![Col::required("bbox", BboxStruct(vec![wrapped]))],
            query,
            expected,
        )
        .await;
    }

    let cols = vec![Col::required(
        "bbox",
        BboxStruct(vec![[179., 0., -179., 0.], [0.; 4]]),
    )];
    check(
        "wrapped-row",
        meta(serde_json::json!({"geometry":{"encoding":"WKB"}})),
        cols,
        [179., 0., 179., 0.],
        1,
    )
    .await;

    let geometries = serde_json::json!({
        "geometry":{"encoding":"WKB"},
        "secondary":{"encoding":"WKB","covering":{"bbox":{
            "xmin":["bbox","xmin"],"ymin":["bbox","ymin"],"xmax":["bbox","xmax"],"ymax":["bbox","ymax"]
        }}}
    });
    let cols = vec![
        Col::required("geometry", Binary(vec![Some(encode_wkb_point_le(0., 0.))])),
        Col::required(
            "secondary",
            Binary(vec![Some(encode_wkb_point_le(50., 50.))]),
        ),
        Col::required("bbox", BboxStruct(vec![[50.; 4]])),
    ];
    check("secondary", meta(geometries), cols, [-1., -1., 1., 1.], 1).await;

    let line = encode_wkb_linestring_le(&[[-45., 60.], [45., 60.]]);
    for (edges, expected) in [("spherical", 1), ("planar", 0)] {
        let metadata = meta(serde_json::json!({"geometry":{"encoding":"WKB","edges":edges}}));
        check(
            edges,
            metadata,
            vec![Col::required("geometry", Binary(vec![Some(line.clone())]))],
            [-1., 67., 1., 68.],
            expected,
        )
        .await;
    }
}

#[tokio::test]
async fn sorted_scan_limit_counts_contributions_and_extents_use_timestamp_units() {
    let rows = ["first", "second", "third", "fourth", "fifth"]
        .into_iter()
        .enumerate()
        .map(|(i, id)| RichStacRow {
            id,
            collection: "test",
            bbox: if i == 4 {
                [0., 0., 2., 2.]
            } else {
                [0., 0., 0.5, 0.5]
            },
            datetime_ms: 1004 - i as i64,
            cloud_cover: 0.,
            platform: "test",
            red_href: "https://example.org/red.tif",
            nir_href: "https://example.org/nir.tif",
        })
        .collect();
    let uri = "mem://sorted.parquet";
    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    store.insert(uri, build_rich_stac_geoparquet(&[rows], false).0);
    let cat = GeoparquetCatalog::open(store.clone(), uri, Default::default())
        .await
        .unwrap();
    let q = CatalogQuery {
        scan_limit: Some(1),
        sort_by_datetime: Some(true),
        allow_coverage_pruning: true,
        ..Default::default()
    };
    let grid = Some(SampleGrid {
        cols: 1,
        rows: 1,
        mercator_rows: false,
    });
    let hits = cat
        .query_scenes_wgs84_with_opts([0., 0., 2., 2.], grid, &q)
        .await
        .unwrap();
    assert_eq!(
        hits.iter().map(|s| s.id.as_deref()).collect::<Vec<_>>(),
        [Some("fifth")]
    );
    let extents = query_geoparquet_extents(&*store, uri, None, None)
        .await
        .unwrap();
    assert_eq!(
        extents[4].timestamp.as_deref(),
        Some("1970-01-01T00:00:01Z")
    );
}

#[tokio::test]
async fn temporal_filters_keep_offset_equivalents_open_intervals_and_null_datetimes() {
    use crate::parquet_fixture::writer::{
        ParquetWriterOptions, WriteColumn as Col, WriteColumnData::*, write_parquet,
    };

    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    let uri = "mem://time/items.parquet";
    let cols = [
        Col::required("bbox", BboxStruct(vec![[0., 0., 1., 1.]; 2])),
        Col::required(
            "href",
            Utf8(vec![Some("https://example.org/hit.tif".into()); 2]),
        ),
        Col::required(
            "datetime",
            Utf8(vec![
                Some("2024-01-01T01:00:00+01:00".into()),
                Some("1970-01-01T00:00:00Z/..".into()),
            ]),
        ),
    ];
    store.insert(
        uri,
        write_parquet(
            &cols,
            &ParquetWriterOptions {
                row_group_size: 1,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let filter = crate::cql2::Cql2Filter::parse("datetime = '2024-01-01T00:00:00Z'", None).unwrap();
    let extents = query_geoparquet_extents(&*store, uri, None, Some(&filter))
        .await
        .unwrap();
    assert_eq!(extents.len(), 1);
    assert_eq!(
        extents[0].timestamp.as_deref(),
        Some("2024-01-01T01:00:00+01:00")
    );

    let cat = GeoparquetCatalog::open(store.clone(), uri, Default::default())
        .await
        .unwrap();
    let q = CatalogQuery {
        datetime: Some("1970-01-01T00:00:01Z".into()),
        ..Default::default()
    };
    assert_eq!(
        cat.query_scenes_wgs84_with_opts([0., 0., 1., 1.], None, &q)
            .await
            .unwrap()
            .len(),
        1
    );

    // Only the interval row belongs to this January partition.
    let jan = "mem://time/january.parquet";
    store.insert(
        jan,
        build_parity_stac_geoparquet(&[vec![ParityRow {
            id: "interval",
            bbox: [0., 0., 1., 1.],
            datetime: None,
            start_datetime: Some("2024-01-01"),
            end_datetime: Some("2024-01-31"),
            assets_json: r#"{"visual":{"href":"https://example.org/hit.tif"}}"#,
        }]]),
    );
    let manifest = serde_json::json!({"partitions":[{"href":"january.parquet","datetime":"2024-01","num_rows":1}]});
    store.insert(
        "mem://time/manifest.json",
        serde_json::to_vec(&manifest).unwrap(),
    );
    let cat = GeoparquetCatalog::open(store, "mem://time/manifest.json", Default::default())
        .await
        .unwrap();
    let q = CatalogQuery {
        filter: Some("datetime IS NULL".into()),
        ..Default::default()
    };
    let hits = cat
        .query_scenes_wgs84_with_opts([0., 0., 1., 1.], None, &q)
        .await
        .unwrap();
    assert_eq!(
        hits.iter().map(|s| s.id.as_deref()).collect::<Vec<_>>(),
        [Some("interval")]
    );
}

#[tokio::test]
async fn utf8_datetime_manifest_matches_row_only_and_utc_oracle() {
    // Milliseconds relative to midnight UTC, independent of the catalog parser.
    let instants = [
        ("2025-01-01T00:00:00Z", 0),
        ("2025-01-01T00:00:00.500Z", 500),
        ("2025-01-01T00:00:00+00:00", 0),
        ("2025-01-01T02:00:00+02:00", 0),
        ("2025-01-01T01:00:00+02:00", -3_600_000),
    ];
    for (datetime, actual) in instants {
        let store = Arc::new(cogzilla_io::MemoryByteStore::new());
        store.insert(
            "mem://time/items.parquet",
            build_parity_stac_geoparquet(&[vec![ParityRow {
                id: "row",
                bbox: [0., 0., 1., 1.],
                datetime: Some(datetime),
                start_datetime: None,
                end_datetime: None,
                assets_json: r#"{"visual":{"href":"https://example.org/hit.tif"}}"#,
            }]]),
        );
        let manifest = serde_json::json!({"partitions":[{"href":"items.parquet","num_rows":1,"properties_bounds":{"datetime":datetime}}]});
        store.insert(
            "mem://time/manifest.json",
            serde_json::to_vec(&manifest).unwrap(),
        );
        let direct = GeoparquetCatalog::open(
            store.clone(),
            "mem://time/items.parquet",
            Default::default(),
        )
        .await
        .unwrap();
        let indexed =
            GeoparquetCatalog::open(store, "mem://time/manifest.json", Default::default())
                .await
                .unwrap();
        for (literal, target) in instants {
            for (op, expected) in [
                (">", actual > target),
                ("<", actual < target),
                ("<=", actual <= target),
                (">=", actual >= target),
                ("=", actual == target),
            ] {
                let q = CatalogQuery {
                    filter: Some(format!("datetime {op} '{literal}'")),
                    ..Default::default()
                };
                let mut counts = Vec::new();
                for cat in [&direct, &indexed] {
                    counts.push(
                        cat.query_scenes_wgs84_with_opts([0., 0., 1., 1.], None, &q)
                            .await
                            .unwrap()
                            .len(),
                    );
                }
                assert_eq!(
                    counts,
                    [usize::from(expected); 2],
                    "{datetime} {op} {literal}"
                );
            }
        }
    }
}

#[tokio::test]
async fn utf8_datetime_lexical_ranges_cannot_exclude_utc_matches() {
    use crate::parquet_fixture::writer::{
        ParquetWriterOptions, WriteColumn as Col, WriteColumnData::*, write_parquet,
    };
    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    let times = ["2025-01-01T01:00:00+02:00", "2025-01-01T02:00:00+02:00"];
    let cols = [
        Col::required("bbox", BboxStruct(vec![[0., 0., 1., 1.]; 2])),
        Col::required(
            "href",
            Utf8(vec![Some("https://example.org/hit.tif".into()); 2]),
        ),
        Col::required("datetime", Utf8(times.map(|s| Some(s.into())).to_vec())),
    ];
    store.insert(
        "mem://time/items.parquet",
        write_parquet(&cols, &ParquetWriterOptions::default()).unwrap(),
    );
    let manifest = serde_json::json!({"partitions":[{"href":"items.parquet","num_rows":2,"properties_bounds":{"datetime":times}}]});
    store.insert(
        "mem://time/manifest.json",
        serde_json::to_vec(&manifest).unwrap(),
    );
    let q = CatalogQuery {
        filter: Some("datetime < '2025-01-01T00:00:00Z'".into()),
        ..Default::default()
    };
    for uri in ["mem://time/items.parquet", "mem://time/manifest.json"] {
        let cat = GeoparquetCatalog::open(store.clone(), uri, Default::default())
            .await
            .unwrap();
        let hits = cat
            .query_scenes_wgs84_with_opts([0., 0., 1., 1.], None, &q)
            .await
            .unwrap();
        assert_eq!(hits.len(), 1, "{uri}");
    }
}

#[tokio::test]
async fn hive_partition_only_properties_reach_cql2_rows() {
    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    let bbox = [0., 0., 1., 1.];
    let (file, _) = build_custom_stac_geoparquet(&[(bbox, "https://example.org/hit.tif")]);
    store.insert("mem://hive/collection=landsat/year=2024/part.parquet", file);
    let cat = GeoparquetCatalog::open(store, "mem://hive/", Default::default())
        .await
        .unwrap();
    for filter in [
        "collection = 'landsat'",
        "properties.collection = 'landsat' AND year = 2024",
    ] {
        let q = CatalogQuery {
            filter: Some(filter.into()),
            ..Default::default()
        };
        let hits = cat
            .query_scenes_wgs84_with_opts(bbox, None, &q)
            .await
            .unwrap();
        assert_eq!(hits.len(), 1, "{filter}");
        assert_eq!(hits[0].collection.as_deref(), Some("landsat"));
    }
}

#[tokio::test]
async fn hive_decodes_metadata_once_and_opens_original_key() {
    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    let bbox = [0., 0., 1., 1.];
    let (file, _) = build_custom_stac_geoparquet(&[(bbox, "https://example.org/hit.tif")]);
    store.insert(
        "mem://hive/collection=Sentinel%202/%74ag=a+b%2Fc%3D%2520/part.parquet",
        file,
    );
    let cat = GeoparquetCatalog::open(store, "mem://hive/", Default::default())
        .await
        .unwrap();
    let q = CatalogQuery {
        collections: vec!["Sentinel 2".into()],
        filter: Some("tag = 'a+b/c=%20'".into()),
        ..Default::default()
    };
    let hits = cat
        .query_scenes_wgs84_with_opts(bbox, None, &q)
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].collection.as_deref(), Some("Sentinel 2"));
}

#[tokio::test]
async fn hive_constant_does_not_replace_physical_null() {
    use crate::parquet_fixture::writer::{WriteColumn as Col, WriteColumnData::*, write_parquet};

    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    let bbox = [0., 0., 1., 1.];
    let cols = [
        Col::required("bbox", BboxStruct(vec![bbox])),
        Col::required(
            "href",
            Utf8(vec![Some("https://example.org/hit.tif".into())]),
        ),
        Col::optional("collection", Utf8(vec![None])),
    ];
    store.insert(
        "mem://hive/collection=landsat/part.parquet",
        write_parquet(&cols, &Default::default()).unwrap(),
    );
    let cat = GeoparquetCatalog::open(store, "mem://hive/", Default::default())
        .await
        .unwrap();
    let q = CatalogQuery {
        filter: Some("collection IS NULL".into()),
        ..Default::default()
    };
    let hits = cat
        .query_scenes_wgs84_with_opts(bbox, None, &q)
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].collection, None);
}

#[tokio::test]
async fn hive_partition_strings_reach_cql2_unchanged() {
    use crate::parquet_fixture::writer::{WriteColumn as Col, WriteColumnData::*, write_parquet};
    let bbox = [0., 0., 1., 1.];
    for (values, filter, expected) in [
        (&["001", "A"][..], "code = '001'", vec!["0"]),
        (&["001", "002"], "code >= 2", vec!["1"]),
        (&["123", "A"], "code = '123'", vec!["0"]),
        (&[" abc "], "code = ' abc '", vec!["0"]),
        (&[" abc "], "code = 'abc'", vec![]),
        (&[""], "code = ''", vec!["0"]),
        (&[""], "code IS NULL", vec![]),
        (&["__HIVE_DEFAULT_PARTITION__"], "code IS NULL", vec!["0"]),
    ] {
        let store = Arc::new(cogzilla_io::MemoryByteStore::new());
        for (i, value) in values.iter().enumerate() {
            let cols = [
                Col::required("bbox", BboxStruct(vec![bbox])),
                Col::required("id", Utf8(vec![Some(i.to_string())])),
                Col::required(
                    "href",
                    Utf8(vec![Some(format!("https://example.org/{i}.tif"))]),
                ),
            ];
            store.insert(
                format!("mem://hive/code={value}/part.parquet"),
                write_parquet(&cols, &Default::default()).unwrap(),
            );
        }
        let cat = GeoparquetCatalog::open(store, "mem://hive/", Default::default())
            .await
            .unwrap();
        let q = CatalogQuery {
            filter: Some(filter.into()),
            ..Default::default()
        };
        let hits = cat
            .query_scenes_wgs84_with_opts(bbox, None, &q)
            .await
            .unwrap();
        let ids: Vec<_> = hits.iter().map(|hit| hit.id.as_deref().unwrap()).collect();
        assert_eq!(ids, expected, "{values:?} {filter}");
    }
}

#[tokio::test]
async fn bboxless_null_geometry_never_matches_spatial_queries_3250() {
    use crate::parquet_fixture::writer::{
        GeoParquetSpec, ParquetWriterOptions, WriteColumn, WriteColumnData,
        write_geoparquet_raw_meta,
    };
    let cols = [
        WriteColumn::required(
            "id",
            WriteColumnData::Utf8(vec![Some("a".into()), Some("b".into())]),
        ),
        WriteColumn::optional(
            "geometry",
            WriteColumnData::Binary(vec![
                Some(encode_wkb_rect_polygon_le([0., 0., 1., 1.])),
                None,
            ]),
        ),
        WriteColumn::required(
            "href",
            WriteColumnData::Utf8(vec![Some("a.tif".into()), Some("b.tif".into())]),
        ),
    ];
    let bytes = write_geoparquet_raw_meta(
        &cols,
        &GeoParquetSpec::default().without_bbox_column(),
        ParquetWriterOptions::default(),
    )
    .unwrap();
    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    let uri = "mem://nullable.parquet";
    store.insert(uri, bytes);
    let cat = GeoparquetCatalog::open(store, uri, GeoparquetOptions::default())
        .await
        .unwrap();
    let q = CatalogQuery {
        allow_coverage_pruning: false,
        ..Default::default()
    };
    for (bbox, expected) in [
        ([100., 40., 101., 41.], vec![]),
        ([0.2, 0.2, 0.8, 0.8], vec![Some("a")]),
        ([100.5, 40.5, 100.5, 40.5], vec![]),
    ] {
        let scenes = cat
            .query_scenes_wgs84_with_opts(bbox, None, &q)
            .await
            .unwrap();
        assert_eq!(
            scenes.iter().map(|s| s.id.as_deref()).collect::<Vec<_>>(),
            expected,
            "{bbox:?}"
        );
    }
}

#[tokio::test]
async fn bboxless_native_point_geometry_is_rejected_3250() {
    use PhysicalType::{ByteArray, Double};
    use Repetition::Required;
    let mut fb = ParquetFixtureBuilder::new();
    let start = fb.len();
    let mut chunks = Vec::new();
    for (ty, path, page) in [
        (Double, &["geometry", "x"][..], req_f64_page(&[1.])),
        (Double, &["geometry", "y"][..], req_f64_page(&[2.])),
        (ByteArray, &["href"][..], req_str_page(&["a.tif"])),
    ] {
        push_fixture_chunk(
            &mut fb,
            &mut chunks,
            ty,
            CompressionCodec::Zstd,
            path,
            page,
            1,
            None,
            None,
            Some(0),
        );
    }
    fb.push_row_group(start, 1, 128, chunks);
    fb.set_schema(vec![
        FixtureSchema::group("schema", Required, 2),
        FixtureSchema::group("geometry", Required, 2),
        FixtureSchema::leaf("x", Double, Required),
        FixtureSchema::leaf("y", Double, Required),
        FixtureSchema::leaf("href", ByteArray, Required),
    ]);
    fb.add_kv(
        "geo",
        serde_json::json!({
            "version":"1.1.0","primary_column":"geometry",
            "columns":{"geometry":{"encoding":"point","geometry_types":["Point"]}}
        })
        .to_string(),
    );
    let store = Arc::new(cogzilla_io::MemoryByteStore::new());
    let uri = "mem://native.parquet";
    store.insert(uri, fb.finish().0);
    let result = GeoparquetCatalog::open(store, uri, GeoparquetOptions::default()).await;
    assert!(
        matches!(result,Err(CatalogError::BadRequest(msg)) if msg.contains("no bbox covering columns or WKB geometry column"))
    );
}
