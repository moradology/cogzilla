use super::*;
use cogzilla_catalog::parquet_fixture::writer::{
    GeoParquetSpec, ParquetWriterOptions, WriteColumn, WriteColumnData, write_geoparquet,
};

#[test]
fn decode_manifest_rejects_invalid_epsg_width_or_height() {
    let bb = [-122.5, 37.7, -122.4, 37.8];
    let cols = vec![
        WriteColumn::required("patch_id", WriteColumnData::Utf8(vec![Some("p0".into())])),
        WriteColumn::optional("epsg", WriteColumnData::Int32(vec![None])),
        WriteColumn::required(
            "affine",
            WriteColumnData::Utf8(vec![Some("[10,0,500000,0,-10,4200000]".into())]),
        ),
        WriteColumn::required("width", WriteColumnData::Int32(vec![Some(64)])),
        WriteColumn::required("height", WriteColumnData::Int32(vec![Some(64)])),
        WriteColumn::required("bbox", WriteColumnData::BboxStruct(vec![bb])),
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![Some(encode_wkb_bbox_polygon(bb))]),
        ),
    ];
    let geo = GeoParquetSpec::default()
        .with_geometry_types(["Polygon"])
        .with_bbox(bb);
    let bytes = write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap();
    let err = decode_manifest_geoparquet(&bytes).unwrap_err();
    assert!(
        err.to_string().contains("epsg"),
        "expected missing epsg error, got: {err}"
    );
}

fn sample_patch(id: &str, ts: Option<&str>) -> ManifestPatch {
    ManifestPatch {
        patch_id: id.into(),
        epsg: 32610,
        affine: [10.0, 0.0, 500_000.0, 0.0, -10.0, 4_200_000.0],
        width: 32,
        height: 16,
        bbox: [-122.5, 37.7, -122.4, 37.8],
        scene_ids: vec!["scene-a".into(), "scene-b".into()],
        timestamp: ts.map(str::to_string),
    }
}

#[test]
fn manifest_patch_to_geobox_and_native_bounds() {
    let p = sample_patch("p0", None);
    let gb = p.to_geobox().unwrap();
    assert_eq!(gb.width, 32);
    assert_eq!(gb.height, 16);
    assert_eq!(
        p.native_bounds(),
        [500_000.0, 4_199_840.0, 500_320.0, 4_200_000.0]
    );

    // Rotated affine still produces valid min/max native bounds across all 4 corners.
    let mut rot = p.clone();
    rot.affine = [0.0, 10.0, 100.0, -10.0, 0.0, 200.0];
    rot.width = 4;
    rot.height = 2;
    assert_eq!(rot.native_bounds(), [100.0, 160.0, 120.0, 200.0]);

    // Unsupported EPSG fails to_geobox.
    let mut bad = p;
    bad.epsg = 0;
    assert!(bad.to_geobox().is_err());
}

#[test]
fn geoparquet_and_jsonl_roundtrip_preserves_all_fields() {
    let patches = vec![
        sample_patch("patch_000000", Some("2024-06-01T00:00:00Z")),
        sample_patch("patch_000001", None),
    ];

    // In-memory GeoParquet roundtrip (non-empty and empty).
    let bytes = encode_manifest_geoparquet(&patches).unwrap();
    let decoded = decode_manifest_geoparquet(&bytes).unwrap();
    assert_eq!(decoded, patches);

    let empty_bytes = encode_manifest_geoparquet(&[]).unwrap();
    assert!(decode_manifest_geoparquet(&empty_bytes).unwrap().is_empty());

    // File-based write_manifest + load_manifest for both .parquet and .jsonl.
    let pid = std::process::id();
    let pq_path = std::env::temp_dir().join(format!("cogzilla_ml_manifest_{pid}.parquet"));
    let jl_path = std::env::temp_dir().join(format!("cogzilla_ml_manifest_{pid}.jsonl"));
    write_manifest(&pq_path, &patches).unwrap();
    write_manifest(&jl_path, &patches).unwrap();
    assert_eq!(load_manifest(&pq_path).unwrap(), patches);
    assert_eq!(load_manifest(&jl_path).unwrap(), patches);
    let _ = std::fs::remove_file(&pq_path);
    let _ = std::fs::remove_file(&jl_path);
}

#[test]
fn load_manifest_jsonl_and_validator_reject_invalid_rows() {
    let pid = std::process::id();
    let path = std::env::temp_dir().join(format!("cogzilla_ml_bad_manifest_{pid}.jsonl"));

    // Invalid UTF-8
    std::fs::write(&path, [0xff, 0xfe, 0xfd]).unwrap();
    assert!(load_manifest(&path).is_err());

    // Malformed JSON line
    std::fs::write(&path, "{not json}\n").unwrap();
    let err = load_manifest(&path).unwrap_err().to_string();
    assert!(err.contains("line 1"), "got: {err}");

    // Empty patch_id
    let mut p = sample_patch("", None);
    std::fs::write(&path, format!("{}\n", serde_json::to_string(&p).unwrap())).unwrap();
    assert!(
        load_manifest(&path)
            .unwrap_err()
            .to_string()
            .contains("patch_id")
    );

    // Zero width
    p = sample_patch("p0", None);
    p.width = 0;
    std::fs::write(&path, format!("{}\n", serde_json::to_string(&p).unwrap())).unwrap();
    assert!(
        load_manifest(&path)
            .unwrap_err()
            .to_string()
            .contains("width/height")
    );

    let _ = std::fs::remove_file(&path);

    // Non-finite affine and bbox directly via validate_manifest_patch.
    let mut bad_aff = sample_patch("p1", None);
    bad_aff.affine[0] = f64::NAN;
    assert!(
        validate_manifest_patch(&bad_aff, 0)
            .unwrap_err()
            .to_string()
            .contains("affine")
    );

    let mut bad_bb = sample_patch("p2", None);
    bad_bb.bbox[3] = f64::INFINITY;
    assert!(
        validate_manifest_patch(&bad_bb, 0)
            .unwrap_err()
            .to_string()
            .contains("bbox")
    );
}

#[test]
fn decode_manifest_geoparquet_rejects_bad_width_affine_and_missing_columns() {
    let bb = [-122.5, 37.7, -122.4, 37.8];
    let geo = GeoParquetSpec::default()
        .with_geometry_types(["Polygon"])
        .with_bbox(bb);

    // Missing 'affine' column
    let missing_affine = vec![
        WriteColumn::required("patch_id", WriteColumnData::Utf8(vec![Some("p0".into())])),
        WriteColumn::required("epsg", WriteColumnData::Int32(vec![Some(32610)])),
        WriteColumn::required("width", WriteColumnData::Int32(vec![Some(64)])),
        WriteColumn::required("height", WriteColumnData::Int32(vec![Some(64)])),
        WriteColumn::required("bbox", WriteColumnData::BboxStruct(vec![bb])),
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![Some(encode_wkb_bbox_polygon(bb))]),
        ),
    ];
    let bytes = write_geoparquet(&missing_affine, &geo, ParquetWriterOptions::default()).unwrap();
    assert!(
        decode_manifest_geoparquet(&bytes)
            .unwrap_err()
            .to_string()
            .contains("affine")
    );

    // Zero height
    let zero_h = vec![
        WriteColumn::required("patch_id", WriteColumnData::Utf8(vec![Some("p0".into())])),
        WriteColumn::required("epsg", WriteColumnData::Int32(vec![Some(32610)])),
        WriteColumn::required(
            "affine",
            WriteColumnData::Utf8(vec![Some("[10,0,500000,0,-10,4200000]".into())]),
        ),
        WriteColumn::required("width", WriteColumnData::Int32(vec![Some(64)])),
        WriteColumn::required("height", WriteColumnData::Int32(vec![Some(0)])),
        WriteColumn::required("bbox", WriteColumnData::BboxStruct(vec![bb])),
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![Some(encode_wkb_bbox_polygon(bb))]),
        ),
    ];
    let bytes = write_geoparquet(&zero_h, &geo, ParquetWriterOptions::default()).unwrap();
    assert!(
        decode_manifest_geoparquet(&bytes)
            .unwrap_err()
            .to_string()
            .contains("height")
    );

    // Corrupt non-parquet bytes
    assert!(decode_manifest_geoparquet(b"not a parquet file").is_err());
}

struct TestTempDir(std::path::PathBuf);

impl TestTempDir {
    fn new(label: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cogzilla_ml_manifest_{label}_{}_{seq}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sorted_entry_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[test]
fn write_atomic_creates_exact_bytes_and_leaves_no_temp_files() {
    let tmp = TestTempDir::new("atomic_create");

    // Nested non-existent parent + standard extension.
    let nested = tmp.path().join("a").join("b").join("manifest.jsonl");
    let payload = b"{\"patch_id\":\"p0\"}\n";
    write_atomic(&nested, payload).unwrap();
    assert_eq!(std::fs::read(&nested).unwrap(), payload);
    assert_eq!(
        sorted_entry_names(nested.parent().unwrap()),
        vec!["manifest.jsonl"]
    );

    // Extensionless target exercises the `.part.tmp.<pid>.<seq>` fallback path.
    let no_ext = tmp.path().join("manifest_no_ext");
    let payload2 = b"raw-bytes-without-extension";
    write_atomic(&no_ext, payload2).unwrap();
    assert_eq!(std::fs::read(&no_ext).unwrap(), payload2);
    assert_eq!(sorted_entry_names(tmp.path()), vec!["a", "manifest_no_ext"]);
}

#[test]
fn write_atomic_overwrites_existing_file_atomically_without_stray_temps() {
    let tmp = TestTempDir::new("atomic_overwrite");
    let target = tmp.path().join("manifest.jsonl");

    let v1 = b"initial-longer-payload-before-atomic-replacement\n";
    let v2 = b"shorter-v2\n";
    write_atomic(&target, v1).unwrap();
    assert_eq!(std::fs::read(&target).unwrap(), v1);

    write_atomic(&target, v2).unwrap();
    assert_eq!(std::fs::read(&target).unwrap(), v2);
    assert_eq!(sorted_entry_names(tmp.path()), vec!["manifest.jsonl"]);
}

#[test]
fn write_atomic_failure_preserves_existing_target_and_cleans_up_temp() {
    let tmp = TestTempDir::new("atomic_fail");

    // Case 1: rename fails because target path is an existing directory;
    // TempFileGuard must unlink the sibling temp file created before rename.
    let dir_target = tmp.path().join("blocked.jsonl");
    std::fs::create_dir(&dir_target).unwrap();
    let sentinel = dir_target.join("sentinel.txt");
    std::fs::write(&sentinel, b"must-survive").unwrap();

    assert!(write_atomic(&dir_target, b"replacement-bytes").is_err());
    assert_eq!(std::fs::read(&sentinel).unwrap(), b"must-survive");
    assert_eq!(sorted_entry_names(tmp.path()), vec!["blocked.jsonl"]);

    // Case 2: invalid parent (existing regular file where a directory is expected)
    // leaves the existing file untouched and leaks no temp files.
    let file_parent = tmp.path().join("not_a_dir");
    std::fs::write(&file_parent, b"existing-file-bytes").unwrap();
    assert!(write_atomic(&file_parent.join("child.jsonl"), b"nope").is_err());
    assert_eq!(std::fs::read(&file_parent).unwrap(), b"existing-file-bytes");
    assert_eq!(
        sorted_entry_names(tmp.path()),
        vec!["blocked.jsonl", "not_a_dir"]
    );

    // Case 3 (Unix, non-root): read-only parent directory preserves existing target file
    // and leaves no stray temp files.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        struct RestorePerms(std::path::PathBuf);
        impl Drop for RestorePerms {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
            }
        }

        let ro_dir = tmp.path().join("ro_dir");
        std::fs::create_dir(&ro_dir).unwrap();
        let existing = ro_dir.join("manifest.jsonl");
        std::fs::write(&existing, b"intact-before-readonly").unwrap();

        let _restore = RestorePerms(ro_dir.clone());
        std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).unwrap();

        // Skip permission check only if running as root where 0o555 is bypassed.
        let probe = ro_dir.join(".root_probe");
        let is_root_bypass = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&probe)
            .is_ok();
        if is_root_bypass {
            let _ = std::fs::remove_file(&probe);
        } else {
            assert!(write_atomic(&existing, b"should-not-overwrite").is_err());
            assert_eq!(std::fs::read(&existing).unwrap(), b"intact-before-readonly");
            assert_eq!(sorted_entry_names(&ro_dir), vec!["manifest.jsonl"]);
        }
    }
}

#[test]
fn write_atomic_concurrent_writers_do_not_collide_or_leak_temps() {
    let tmp = TestTempDir::new("atomic_concurrent");
    let target = std::sync::Arc::new(tmp.path().join("shared.jsonl"));
    let threads = 8usize;
    let iters = 8usize;
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(threads));

    let handles: Vec<_> = (0..threads)
        .map(|tid| {
            let target = std::sync::Arc::clone(&target);
            let barrier = std::sync::Arc::clone(&barrier);
            std::thread::spawn(move || {
                let fill = b'A' + (tid as u8);
                let payload = vec![fill; 8192];
                barrier.wait();
                for _ in 0..iters {
                    write_atomic(&target, &payload).unwrap();
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }

    let final_bytes = std::fs::read(&*target).unwrap();
    assert_eq!(final_bytes.len(), 8192);
    let first = final_bytes[0];
    assert!(
        (b'A'..b'A' + threads as u8).contains(&first),
        "unexpected payload byte: {first}"
    );
    assert!(
        final_bytes.iter().all(|&b| b == first),
        "concurrent write_atomic produced torn/interleaved bytes"
    );
    assert_eq!(sorted_entry_names(tmp.path()), vec!["shared.jsonl"]);
}

#[test]
fn decode_manifest_geoparquet_rejects_corrupt_scene_ids() {
    let bb = [-122.5, 37.7, -122.4, 37.8];
    let geo = GeoParquetSpec::default()
        .with_geometry_types(["Polygon"])
        .with_bbox(bb);
    let cols = vec![
        WriteColumn::required("patch_id", WriteColumnData::Utf8(vec![Some("p0".into())])),
        WriteColumn::required("epsg", WriteColumnData::Int32(vec![Some(32610)])),
        WriteColumn::required(
            "affine",
            WriteColumnData::Utf8(vec![Some("[10,0,500000,0,-10,4200000]".into())]),
        ),
        WriteColumn::required("width", WriteColumnData::Int32(vec![Some(64)])),
        WriteColumn::required("height", WriteColumnData::Int32(vec![Some(64)])),
        WriteColumn::required("bbox", WriteColumnData::BboxStruct(vec![bb])),
        WriteColumn::optional(
            "scene_ids",
            WriteColumnData::Utf8(vec![Some("{not-a-json-array".into())]),
        ),
        WriteColumn::required(
            "geometry",
            WriteColumnData::Binary(vec![Some(encode_wkb_bbox_polygon(bb))]),
        ),
    ];
    let bytes = write_geoparquet(&cols, &geo, ParquetWriterOptions::default()).unwrap();
    let err = decode_manifest_geoparquet(&bytes).unwrap_err().to_string();
    assert!(
        err.contains("scene_ids"),
        "expected scene_ids parse error, got: {err}"
    );
}

fn external_manifest(scene_schema: &str, levels: &[i16]) -> Vec<u8> {
    use parquet::data_type::{ByteArray, ByteArrayType, Int32Type};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    let schema = parse_message_type(&format!(
        "message manifest {{
        REQUIRED BYTE_ARRAY patch_id (UTF8);
        REQUIRED INT32 epsg;
        REQUIRED BYTE_ARRAY affine (UTF8);
        REQUIRED INT32 width;
        REQUIRED INT32 height;
        {scene_schema}
    }}"
    ))
    .unwrap();
    let mut writer =
        SerializedFileWriter::new(Vec::new(), schema.into(), Default::default()).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    for i in 0..5 {
        let mut col = rg.next_column().unwrap().unwrap();
        if i == 0 || i == 2 {
            let values = if i == 0 {
                ["a", "b", "c", "d"]
            } else {
                ["[1,0,179,0,-1,1]"; 4]
            };
            col.typed::<ByteArrayType>()
                .write_batch(&values.map(ByteArray::from), None, None)
                .unwrap();
        } else {
            col.typed::<Int32Type>()
                .write_batch(&[if i == 1 { 4326 } else { 1 }; 4], None, None)
                .unwrap();
        }
        col.close().unwrap();
    }
    if let Some(mut col) = rg.next_column().unwrap() {
        if levels.is_empty() {
            col.typed::<Int32Type>()
                .write_batch(&[1, 2, 3, 4], None, None)
                .unwrap();
        } else if scene_schema.contains("INT32 element") {
            col.typed::<Int32Type>()
                .write_batch(&[1, 2, 3], Some(levels), Some(&[0, 1, 0, 0, 0]))
                .unwrap();
        } else {
            let values = ["one", "two", "三"].map(ByteArray::from);
            col.typed::<ByteArrayType>()
                .write_batch(
                    &values[..levels.iter().filter(|&&l| l == 3).count()],
                    Some(levels),
                    Some(&[0, 1, 0, 0, 0]),
                )
                .unwrap();
        }
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.into_inner().unwrap()
}

const LIST_SCHEMA: &str = "OPTIONAL GROUP scene_ids (LIST) {
    REPEATED GROUP list { OPTIONAL BYTE_ARRAY element (UTF8); }
}";

#[test]
fn load_manifest_native_scene_ids_preserves_rows_and_order() {
    let dir = TestTempDir::new("native");
    let path = dir.path().join("external.parquet");
    // Two entries, empty list, null list, then one entry.
    std::fs::write(&path, external_manifest(LIST_SCHEMA, &[3, 3, 1, 0, 3])).unwrap();
    let rows = load_manifest(&path).unwrap();
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0].scene_ids, ["one", "two"]);
    assert!(rows[1].scene_ids.is_empty() && rows[2].scene_ids.is_empty());
    assert_eq!(rows[3].scene_ids, ["三"]);
    // The manifest writer uses scalar UTF-8 JSON. Verify the same values on that path.
    let json_path = dir.path().join("json-scenes.parquet");
    write_manifest(&json_path, &rows).unwrap();
    assert_eq!(load_manifest(&json_path).unwrap(), rows);
    assert!(
        decode_manifest_geoparquet(&external_manifest("", &[]))
            .unwrap()
            .iter()
            .all(|p| p.scene_ids.is_empty())
    );
}

#[test]
fn reject_unsupported_scene_ids_and_null_elements() {
    for bytes in [
        external_manifest("REQUIRED INT32 scene_ids;", &[]),
        external_manifest(
            &LIST_SCHEMA.replace("BYTE_ARRAY element (UTF8)", "INT32 element"),
            &[3, 3, 1, 0, 3],
        ),
        external_manifest(&LIST_SCHEMA.replace(" (UTF8)", ""), &[3, 3, 1, 0, 3]),
        external_manifest(&LIST_SCHEMA.replace(" (LIST)", ""), &[3, 3, 1, 0, 3]),
        external_manifest(LIST_SCHEMA, &[3, 2, 1, 0, 3]),
    ] {
        let err = decode_manifest_geoparquet(&bytes).unwrap_err().to_string();
        assert!(err.contains("scene_ids"), "{err}");
    }
}

fn manifest_geometry(patches: &[ManifestPatch]) -> (serde_json::Value, Vec<u8>) {
    let bytes = encode_manifest_geoparquet(patches).unwrap();
    assert_eq!(decode_manifest_geoparquet(&bytes).unwrap(), patches);
    let file = ParquetFile::from_slice(&bytes).unwrap();
    let meta = file.metadata();
    let geo: serde_json::Value = serde_json::from_str(&meta.key_value_metadata()["geo"]).unwrap();
    let info = &geo["columns"]["geometry"];
    let covering = info["covering"]["bbox"]["xmin"][0].as_str().unwrap();
    let leaf = |path: &[&str]| meta.leaf_by_path(path).unwrap().leaf_index();
    let geom = leaf(&["geometry"]);
    let xmin = leaf(&[covering, "xmin"]);
    let xmax = leaf(&[covering, "xmax"]);
    let mut cols = file
        .plan(0, &[geom, xmin, xmax])
        .unwrap()
        .admit(&Unbounded)
        .unwrap()
        .decode_slice(&bytes, &DecodeOptions::new())
        .unwrap();
    for (index, axis) in [(xmin, 0), (xmax, 2)] {
        let values = cols
            .take(index)
            .unwrap()
            .read::<Vec<Option<f64>>>()
            .unwrap();
        assert_eq!(values[0], info["bbox"][axis].as_f64());
    }
    let wkb = cols
        .take(geom)
        .unwrap()
        .read::<Vec<Option<Vec<u8>>>>()
        .unwrap();
    (info.clone(), wkb.into_iter().next().unwrap().unwrap())
}

#[test]
fn antimeridian_manifest_covers_both_pixel_centers() {
    use parqour::wkb::{WkbCoordIter, WkbDecodeError, WkbValidation, WkbVisitor, walk_wkb};
    #[derive(Default)]
    struct Rings(Vec<Vec<[f64; 2]>>);
    impl WkbVisitor for Rings {
        fn begin_polygon(&mut self, n: usize) -> Result<(), WkbDecodeError> {
            assert_eq!(n, 1);
            Ok(())
        }
        fn on_ring(&mut self, coords: WkbCoordIter<'_>) -> Result<(), WkbDecodeError> {
            self.0.push(coords.collect());
            Ok(())
        }
    }
    for (west, east) in [(179., 181.), (179., -179.), (-181., -179.)] {
        let p = ManifestPatch {
            epsg: 4326,
            affine: [1., 0., west, 0., -1., 1.],
            width: 2,
            height: 1,
            bbox: [west, 0., east, 1.],
            ..sample_patch("seam", None)
        };
        let (info, wkb) = manifest_geometry(std::slice::from_ref(&p));
        assert_eq!(&wkb[..9], &[1, 6, 0, 0, 0, 2, 0, 0, 0]);
        assert_eq!(info["geometry_types"], serde_json::json!(["MultiPolygon"]));
        assert_eq!(info["bbox"], serde_json::json!([-180., 0., 180., 1.]));
        let mut rings = Rings::default();
        walk_wkb(&wkb, WkbValidation::Strict, &mut rings).unwrap();
        assert_eq!(rings.0.len(), 2);
        let mut area = 0.;
        for ring in &rings.0 {
            assert_eq!(ring.len(), 5);
            assert_eq!(ring.first(), ring.last());
            assert!(
                ring.iter()
                    .all(|[x, y]| x.abs() <= 180. && (0.0..=1.0).contains(y))
            );
            for edge in ring.windows(2) {
                let [[x, y], [u, v]] = [edge[0], edge[1]];
                area += (x * v - y * u) / 2.;
            }
        }
        assert_eq!(area, 2.);
        // Both exterior rings are convex and counterclockwise.
        let contains = |x: f64| {
            rings.0.iter().any(|r| {
                r.windows(2).all(|edge| {
                    let [[a, b], [c, d]] = [edge[0], edge[1]];
                    (c - a) * (0.5 - b) > (d - b) * (x - a)
                })
            })
        };
        assert!(contains(179.5) && contains(-179.5) && !contains(0.));
        let (mixed, _) = manifest_geometry(&[p, sample_patch("normal", None)]);
        assert_eq!(
            mixed["geometry_types"],
            serde_json::json!(["Polygon", "MultiPolygon"])
        );
        assert_eq!(mixed["bbox"], serde_json::json!([-180., 0., 180., 37.8]));
    }
}

#[test]
fn manifest_single_polygon_longitude_controls() {
    for (west, east, left, right) in [
        (10., 20., 10., 20.),
        (190., 200., -170., -160.),
        (179., 180., 179., 180.),
        (180., 181., -180., -179.),
        (10., 370., -180., 180.),
        (-200., 200., -180., 180.),
    ] {
        let p = ManifestPatch {
            bbox: [west, 0., east, 1.],
            ..sample_patch("control", None)
        };
        let (info, wkb) = manifest_geometry(&[p]);
        let expected = [left, 0., right, 1.];
        assert_eq!(wkb, encode_wkb_bbox_polygon(expected));
        assert_eq!(info["geometry_types"], serde_json::json!(["Polygon"]));
        assert_eq!(info["bbox"], serde_json::json!(expected));
    }
}
