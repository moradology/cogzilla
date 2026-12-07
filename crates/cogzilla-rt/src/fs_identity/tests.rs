use super::LocalFileIdentity;

#[test]
fn from_metadata_projects_both_etag_and_zarr_validator() {
    let dir = std::env::temp_dir().join(format!(
        "cogzilla_raster_local_id_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("sample.bin");
    std::fs::write(&path, b"hello world").expect("write temp file");
    let meta = std::fs::metadata(&path).expect("stat temp file");
    let id = LocalFileIdentity::from_metadata(&meta);

    assert_eq!(id.len(), 11);
    assert!(!id.is_empty());

    let etag = id.to_etag();
    let expected_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            etag,
            format!(
                "\"local:{}:{}:{}:{}:{}:{}:{}\"",
                meta.dev(),
                meta.ino(),
                meta.len(),
                meta.mtime(),
                meta.mtime_nsec(),
                meta.ctime(),
                meta.ctime_nsec(),
            )
        );
    }
    #[cfg(not(unix))]
    {
        assert_eq!(etag, format!("\"local:11:{expected_ns}\""));
    }

    let zarr_val = id.to_zarr_validator();
    #[cfg(unix)]
    let expected_ino = std::os::unix::fs::MetadataExt::ino(&meta);
    #[cfg(not(unix))]
    let expected_ino = 0u64;
    assert_eq!(zarr_val, format!("fs:{expected_ns}:11:{expected_ino}"));

    let _ = std::fs::remove_dir_all(&dir);
}
