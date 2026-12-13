//! Ignored differential oracle cases surfacing #2803, #2804, and #2807 (`cogzilla-io`).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytes::Bytes;
use cogzilla_io::middleware::CachedStore;
use cogzilla_io::s3::parse_aws_json_credentials;
use cogzilla_io::{ByteStore, CogStore, ConditionalBytes, IoError, RangeResponse, RemoteValidator};

#[derive(Clone)]
struct VersionedMockStore {
    v1: Bytes,
    v2: Bytes,
    version: Arc<AtomicUsize>,
}

impl ByteStore for VersionedMockStore {
    async fn get_range(
        &self,
        _uri: &str,
        offset: u64,
        len: u64,
    ) -> Result<RangeResponse, IoError> {
        let data = if self.version.load(Ordering::SeqCst) == 1 {
            &self.v1
        } else {
            &self.v2
        };
        let start = (offset as usize).min(data.len());
        let end = start.saturating_add(len as usize).min(data.len());
        Ok(RangeResponse {
            bytes: data.slice(start..end),
            total_size: Some(data.len() as u64),
            etag: Some(format!("\"v{}\"", self.version.load(Ordering::SeqCst))),
            last_modified: None,
        })
    }

    async fn get_suffix(
        &self,
        _uri: &str,
        _len: u64,
    ) -> Result<Option<RangeResponse>, IoError> {
        Ok(None)
    }

    async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
        let data = if self.version.load(Ordering::SeqCst) == 1 {
            &self.v1
        } else {
            &self.v2
        };
        Ok(Some(data.len() as u64))
    }

    async fn get_bytes_capped(&self, _uri: &str, _max_bytes: usize) -> Result<Bytes, IoError> {
        let data = if self.version.load(Ordering::SeqCst) == 1 {
            self.v1.clone()
        } else {
            self.v2.clone()
        };
        Ok(data)
    }

    async fn get_object_conditional(
        &self,
        _uri: &str,
        _max_bytes: usize,
        _validator: Option<&RemoteValidator>,
    ) -> Result<ConditionalBytes, IoError> {
        let ver = self.version.load(Ordering::SeqCst);
        let data = if ver == 1 {
            self.v1.clone()
        } else {
            self.v2.clone()
        };
        Ok(ConditionalBytes::Modified {
            bytes: data,
            validator: Some(RemoteValidator {
                etag: Some(format!("\"v{ver}\"")),
                last_modified: None,
            }),
        })
    }
}

#[tokio::test]
#[ignore = "tracks #2803: oversized conditional refresh leaves stale smaller object cached"]
async fn cached_store_evicts_stale_object_on_oversized_conditional_refresh_2803() {
    let version = Arc::new(AtomicUsize::new(1));
    let inner = VersionedMockStore {
        v1: Bytes::from_static(b"small"),
        v2: Bytes::from(vec![b'B'; 256]),
        version: Arc::clone(&version),
    };
    // Total budget allows v1 ("small" + key) but rejects v2 (256 bytes).
    let store = CachedStore::with_max_entry_bytes(inner, 1024, 64);
    let uri = "https://example.invalid/meta.json";

    let first = store.get_bytes_capped(uri, 1024).await.unwrap();
    assert_eq!(first, Bytes::from_static(b"small"));

    version.store(2, Ordering::SeqCst);
    let refreshed = store
        .get_object_conditional(
            uri,
            1024,
            Some(&RemoteValidator {
                etag: Some("\"v1\"".into()),
                last_modified: None,
            }),
        )
        .await
        .unwrap();
    assert!(matches!(refreshed, ConditionalBytes::Modified { ref bytes, .. } if bytes.len() == 256));

    // Subsequent unconditional read must not serve the stale v1 entry.
    let after = store.get_bytes_capped(uri, 1024).await.unwrap();
    assert_eq!(
        after.len(),
        256,
        "stale v1 entry must be evicted when oversized v2 conditional refresh arrives"
    );
}

#[tokio::test]
#[ignore = "tracks #2803: get_object_conditional(..., None) loses validator after get_bytes_capped caches object"]
async fn cached_store_unconditional_conditional_preserves_validator_2803() {
    let inner = VersionedMockStore {
        v1: Bytes::from_static(b"hello"),
        v2: Bytes::from_static(b"world"),
        version: Arc::new(AtomicUsize::new(1)),
    };
    let store = CachedStore::new(inner, 4096);
    let uri = "https://example.invalid/doc.json";

    let _ = store.get_bytes_capped(uri, 1024).await.unwrap();
    let res = store.get_object_conditional(uri, 1024, None).await.unwrap();
    match res {
        ConditionalBytes::Modified { validator, .. } => {
            assert!(
                validator.as_ref().and_then(|v| v.etag.as_deref()) == Some("\"v1\""),
                "expected origin ETag validator \"v1\", got {validator:?}"
            );
        }
        ConditionalBytes::NotModified => panic!("expected Modified on unconditional request"),
    }
}

#[test]
#[ignore = "tracks #2807: hand-rolled parse_aws_json_credentials corrupts \\uXXXX escapes"]
fn parse_aws_json_credentials_decodes_unicode_escapes_2807() {
    let json = r#"{
        "AccessKeyId": "AKIAEXAMPLE",
        "SecretAccessKey": "sec\u002bret/key",
        "Token": "tok\u002fen"
    }"#;
    let creds = parse_aws_json_credentials(json).expect("AWS JSON credentials must parse");
    assert_eq!(
        creds.secret_key, "sec+ret/key",
        "\\u002b must decode to '+', got {:?}",
        creds.secret_key
    );
    assert_eq!(
        creds.session_token.as_deref(),
        Some("tok/en"),
        "\\u002f must decode to '/', got {:?}",
        creds.session_token
    );
}

#[tokio::test]
#[ignore = "tracks #2804: CogStore::try_get_blocks_sync panics on out-of-bounds ifd_idx instead of returning Err"]
async fn cog_store_try_get_blocks_sync_rejects_oob_ifd_idx_2804() {
    let raw: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let tiff = cogzilla_tiff::geotiff::encode_geotiff_f32(
        2,
        2,
        &raw,
        [0.0, 0.0, 2.0, 2.0],
        4326,
        false,
    );
    let path = std::env::temp_dir().join(format!(
        "cogzilla_io_oracle_2804_{}.tif",
        std::process::id()
    ));
    std::fs::write(&path, &tiff).unwrap();

    let store = CogStore::new(1024 * 1024);
    let cog = store.open_uri(path.to_str().unwrap()).await.unwrap();
    let _ = std::fs::remove_file(&path);
    let res = store.try_get_blocks_sync(&cog, 99, &[Some(0)]);
    assert!(
        res.is_err(),
        "out-of-bounds ifd_idx=99 must return Err, not panic"
    );
}
