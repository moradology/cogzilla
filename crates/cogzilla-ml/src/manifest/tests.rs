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
