//! Local filesystem metadata identity shared by COG and Zarr freshness checks.

/// Snapshot of a local file's filesystem identity derived from [`std::fs::Metadata`].
///
/// Shared across `cogzilla-io`, `cogzilla-zarr`, and `cogzilla-tiler` so local-file
/// change detection (size, modification time, and Unix device/inode/ctime) has a single
/// source of truth while preserving both existing string projections:
/// - [`Self::to_etag`] for HTTP/COG `ETag` validators (`"local:..."`)
/// - [`Self::to_zarr_validator`] for Zarr cache keys/pins (`fs:{mtime_ns}:{len}:{ino}`)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LocalFileIdentity {
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    len: u64,
    #[cfg(unix)]
    mtime: i64,
    #[cfg(unix)]
    mtime_nsec: i64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
    mtime_ns: u128,
}

impl LocalFileIdentity {
    /// Capture a [`LocalFileIdentity`] from [`std::fs::Metadata`].
    #[inline]
    pub fn from_metadata(meta: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let mtime = meta.mtime();
            let mtime_nsec = meta.mtime_nsec();
            let mtime_ns = if mtime >= 0 && mtime_nsec >= 0 {
                (mtime as u128)
                    .saturating_mul(1_000_000_000)
                    .saturating_add(mtime_nsec as u128)
            } else {
                0
            };
            Self {
                dev: meta.dev(),
                ino: meta.ino(),
                len: meta.len(),
                mtime,
                mtime_nsec,
                ctime: meta.ctime(),
                ctime_nsec: meta.ctime_nsec(),
                mtime_ns,
            }
        }
        #[cfg(not(unix))]
        {
            let mtime_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            Self {
                len: meta.len(),
                mtime_ns,
            }
        }
    }

    /// File length in bytes.
    #[inline]
    pub const fn len(&self) -> u64 {
        self.len
    }

    /// Returns `true` when the file length is 0 bytes.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Format as a quoted strong HTTP/COG `ETag` (`"local:..."`).
    pub fn to_etag(&self) -> String {
        #[cfg(unix)]
        {
            format!(
                "\"local:{}:{}:{}:{}:{}:{}:{}\"",
                self.dev,
                self.ino,
                self.len,
                self.mtime,
                self.mtime_nsec,
                self.ctime,
                self.ctime_nsec,
            )
        }
        #[cfg(not(unix))]
        {
            format!("\"local:{}:{}\"", self.len, self.mtime_ns)
        }
    }

    /// Format as a Zarr filesystem freshness validator (`fs:{mtime_ns}:{len}:{ino}`).
    pub fn to_zarr_validator(&self) -> String {
        #[cfg(unix)]
        let ino = self.ino;
        #[cfg(not(unix))]
        let ino = 0u64;
        format!("fs:{}:{}:{ino}", self.mtime_ns, self.len)
    }
}

#[cfg(test)]
mod tests {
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
}
