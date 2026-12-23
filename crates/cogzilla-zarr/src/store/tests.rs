use std::collections::BTreeMap;

use super::*;

struct MinimalStore {
    entries: BTreeMap<String, Vec<u8>>,
    remote: bool,
}

impl MinimalStore {
    fn local() -> Self {
        Self {
            entries: BTreeMap::new(),
            remote: false,
        }
    }

    fn remote() -> Self {
        Self {
            entries: BTreeMap::new(),
            remote: true,
        }
    }

    fn insert(&mut self, key: impl Into<String>, data: impl Into<Vec<u8>>) {
        self.entries.insert(key.into(), data.into());
    }
}

impl ZarrStore for MinimalStore {
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let out = self.entries.get(key).cloned();
        Box::pin(async move { Ok(out) })
    }

    fn is_remote_store(&self) -> bool {
        self.remote
    }
}

struct MockResolver {
    map: BTreeMap<String, Result<Option<ChunkLocation>, String>>,
}

impl VirtualChunkResolver for MockResolver {
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
        let entry = self.map.get(key).cloned();
        Box::pin(async move {
            match entry {
                None => Ok(None),
                Some(Ok(loc)) => Ok(loc),
                Some(Err(msg)) => Err(ZarrError::Io {
                    key: key.to_string(),
                    message: msg,
                }),
            }
        })
    }
}

#[test]
fn classifies_remote_vs_local_or_non_remote_uris() {
    for remote in [
        "http://example.com/a",
        "https://example.com/a",
        "  https://example.com/a  ",
        "s3://bucket/key",
        "gs://bucket/key",
        "az://container/blob",
        "abfs://container@acct/path",
        "abfss://container@acct/path",
        "/vsicurl/https://example.com/a",
        "/vsis3/bucket/key",
        "/vsigs/bucket/key",
        "/vsiaz/container/blob",
        "HTTP://UPPERCASE/a",
    ] {
        assert!(
            !is_local_or_non_remote_uri(remote),
            "expected remote URI: {remote:?}"
        );
    }

    for local in [
        "",
        "   ",
        "/tmp/local.nc",
        "relative/path.nc",
        "file:///etc/passwd",
        "file://localhost/tmp/a",
        "ftp://host/file",
    ] {
        assert!(
            is_local_or_non_remote_uri(local),
            "expected local/non-remote URI: {local:?}"
        );
    }
}

#[test]
fn normalizes_local_file_uris_and_rejects_remote_file_hosts() {
    assert_eq!(
        local_path_from_uri("file:///tmp/a.nc").unwrap(),
        "/tmp/a.nc"
    );
    assert_eq!(
        local_path_from_uri("file://localhost/tmp/a.nc").unwrap(),
        "/tmp/a.nc"
    );
    assert_eq!(local_path_from_uri("file://localhost").unwrap(), "/");
    assert_eq!(local_path_from_uri("/plain/path").unwrap(), "/plain/path");
    assert_eq!(local_path_from_uri("rel/path").unwrap(), "rel/path");

    let err = local_path_from_uri("file://other-host/share/a.nc").unwrap_err();
    assert!(matches!(err, ZarrError::Forbidden(ref u) if u == "file://other-host/share/a.nc"));
}

#[tokio::test]
async fn default_store_range_size_and_suffix_methods_handle_bounds_and_missing_keys() {
    let mut store = MinimalStore::local();
    store.insert("obj", b"0123456789".to_vec());

    assert_eq!(store.size("obj").await.unwrap(), Some(10));
    assert_eq!(store.size("missing").await.unwrap(), None);

    // Valid ranges including empty slice
    assert_eq!(
        store.get_range("obj", 2, 6).await.unwrap(),
        Some(b"2345".to_vec())
    );
    assert_eq!(store.get_range("obj", 5, 5).await.unwrap(), Some(vec![]));
    assert_eq!(store.get_range("missing", 0, 4).await.unwrap(), None);

    // Out-of-bounds and inverted ranges return Io error
    assert!(matches!(
        store.get_range("obj", 0, 11).await,
        Err(ZarrError::Io { .. })
    ));
    assert!(matches!(
        store.get_range("obj", 7, 3).await,
        Err(ZarrError::Io { .. })
    ));

    // Suffix reads: smaller, exact, clamped larger, and missing
    assert_eq!(
        store
            .get_suffix_with_size_and_validator("obj", 4)
            .await
            .unwrap(),
        Some((b"6789".to_vec(), 10, None))
    );
    assert_eq!(
        store
            .get_suffix_with_size_and_validator("obj", 10)
            .await
            .unwrap(),
        Some((b"0123456789".to_vec(), 10, None))
    );
    assert_eq!(
        store
            .get_suffix_with_size_and_validator("obj", 50)
            .await
            .unwrap(),
        Some((b"0123456789".to_vec(), 10, None))
    );
    assert_eq!(
        store
            .get_suffix_with_size_and_validator("missing", 4)
            .await
            .unwrap(),
        None
    );

    // Default optional hooks
    assert_eq!(store.list_dir("").await.unwrap(), None);
    assert_eq!(store.list_prefix_objects("", 10).await.unwrap(), None);
    assert!(store.virtual_resolver().is_none());
    assert!(!store.is_remote_store());
}

#[tokio::test]
async fn default_ranges_for_key_preserves_order_and_rejects_overflow() {
    let mut store = MinimalStore::local();
    store.insert("blob", b"abcdefghij".to_vec());

    let ranges = [(6, 3), (0, 2), (4, 0)];
    let got = store
        .get_ranges_for_key_validated("blob", &ranges, None)
        .await
        .unwrap();
    assert_eq!(
        got,
        vec![
            Some(b"ghi".to_vec()),
            Some(b"ab".to_vec()),
            Some(Vec::new()),
        ]
    );

    let missing = store
        .get_ranges_for_key_validated("absent", &[(0, 2)], None)
        .await
        .unwrap();
    assert_eq!(missing, vec![None]);

    let err = store
        .get_ranges_for_key_validated("blob", &[(u64::MAX, 1)], None)
        .await
        .unwrap_err();
    assert!(matches!(err, ZarrError::Io { .. }));
}

#[tokio::test]
async fn external_uri_checks_ranges_and_object_size_caps() {
    let mut local = MinimalStore::local();
    local.insert("/local/data", b"0123456789".to_vec());
    assert!(local.check_external_uri("/local/data").is_ok());
    assert!(local.check_external_uri("https://example.com/a").is_ok());

    let got = local
        .get_external_ranges("/local/data", &[(1, 3), (7, 2)])
        .await
        .unwrap();
    assert_eq!(got, vec![Some(b"123".to_vec()), Some(b"78".to_vec())]);

    // Overflow in get_external_ranges produces Codec("byte_range") error
    let ovf = local
        .get_external_ranges("/local/data", &[(u64::MAX, 2)])
        .await
        .unwrap_err();
    assert!(matches!(ovf, ZarrError::Codec { ref codec, .. } if codec == "byte_range"));

    // External object size cap enforcement
    assert_eq!(
        local.get_external_object("/local/data", 10).await.unwrap(),
        Some(b"0123456789".to_vec())
    );
    let too_big = local
        .get_external_object("/local/data", 9)
        .await
        .unwrap_err();
    assert!(matches!(
        too_big,
        ZarrError::ChunkTooLarge {
            bytes: 10,
            cap: 9,
            ..
        }
    ));
    assert_eq!(
        local.get_external_object("/missing", 10).await.unwrap(),
        None
    );

    // Remote store blocks local URIs on check, ranges, and whole object
    let mut remote = MinimalStore::remote();
    remote.insert("https://example.com/x", b"hello".to_vec());
    assert!(remote.check_external_uri("https://example.com/x").is_ok());
    assert!(matches!(
        remote.check_external_uri("/etc/passwd"),
        Err(ZarrError::Forbidden(_))
    ));
    assert!(matches!(
        remote
            .get_external_ranges("file:///etc/passwd", &[(0, 4)])
            .await,
        Err(ZarrError::Forbidden(_))
    ));
    assert!(matches!(
        remote.get_external_object("/etc/passwd", 1024).await,
        Err(ZarrError::Forbidden(_))
    ));
    assert_eq!(
        remote
            .get_external_object("https://example.com/x", 10)
            .await
            .unwrap(),
        Some(b"hello".to_vec())
    );
}

#[tokio::test]
async fn virtual_resolver_default_batch_preserves_order_and_propagates_errors() {
    let mut map = BTreeMap::new();
    map.insert(
        "k0".to_string(),
        Ok(Some(ChunkLocation::Inline(vec![1, 2, 3]))),
    );
    map.insert(
        "k2".to_string(),
        Ok(Some(ChunkLocation::ByteRange {
            uri: Arc::from("https://example.com/file.nc"),
            offset: 10,
            length: 20,
        })),
    );
    map.insert("k_err".to_string(), Err("boom".to_string()));
    let resolver = MockResolver { map };

    let keys = vec!["k0".to_string(), "k1".to_string(), "k2".to_string()];
    let resolved = resolver.resolve_chunks(&keys).await.unwrap();
    assert_eq!(
        resolved,
        vec![
            Some(ChunkLocation::Inline(vec![1, 2, 3])),
            None,
            Some(ChunkLocation::ByteRange {
                uri: Arc::from("https://example.com/file.nc"),
                offset: 10,
                length: 20,
            }),
        ]
    );

    let err_keys = vec!["k0".to_string(), "k_err".to_string()];
    assert!(matches!(
        resolver.resolve_chunks(&err_keys).await,
        Err(ZarrError::Io { ref key, .. }) if key == "k_err"
    ));
}

#[tokio::test]
async fn zarr_store_get_byte_range_matches_get_range() {
    let mut store = MinimalStore::local();
    store.insert("chunk/0", b"0123456789abcdef".to_vec());

    let r = ByteRange::from_offset_len(4, 6).unwrap();
    assert_eq!(
        store.get_byte_range("chunk/0", r).await.unwrap(),
        Some(b"456789".to_vec())
    );
    assert_eq!(
        store
            .get_byte_range_validated("chunk/0", r, None)
            .await
            .unwrap(),
        Some(b"456789".to_vec())
    );
    assert_eq!(store.get_byte_range("missing", r).await.unwrap(), None);
}

#[tokio::test]
async fn opened_remote_manifests_without_root_metadata_are_invalid_3262() {
    let kerchunk = crate::KerchunkStore::from_json_bytes(
        MinimalStore::remote(),
        "https://example.org/rootless.json",
        br#"{"version":1,"refs":{"data/0":"base64:AA=="}}"#,
    )
    .unwrap();
    let virtual_store = crate::VirtualZarrStore::new(
        MinimalStore::local(),
        MockResolver {
            map: BTreeMap::new(),
        },
        true,
    );
    for store in [&kerchunk as &dyn ZarrStore, &virtual_store] {
        assert!(matches!(
            crate::ZarrHierarchy::open(store).await,
            Err(ZarrError::NotAZarrStore { .. })
        ));
        assert!(matches!(
            store.check_external_uri("file:///local"),
            Err(ZarrError::Forbidden(_))
        ));
    }
}

#[tokio::test]
async fn only_missing_remote_root_metadata_is_not_found_3262() {
    use crate::ZarrHierarchy;

    let mut store = MinimalStore::remote();
    assert!(matches!(
        ZarrHierarchy::open(&store).await,
        Err(ZarrError::NotFound { .. })
    ));
    store.insert(".zmetadata", br#"{"metadata":{}}"#);
    assert!(matches!(
        ZarrHierarchy::open(&store).await,
        Err(ZarrError::NotAZarrStore { .. })
    ));
    store.insert("zarr.json", b"{");
    assert!(matches!(
        ZarrHierarchy::open(&store).await,
        Err(ZarrError::Json(_))
    ));
    assert!(matches!(
        ZarrHierarchy::open(&MinimalStore::local()).await,
        Err(ZarrError::NotAZarrStore { .. })
    ));
}
