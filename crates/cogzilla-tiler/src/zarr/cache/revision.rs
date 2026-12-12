use std::sync::Arc;

/// Monotonic generation of a mutable Zarr store's chunk/data namespace.
///
/// Advances on cold open and after root-metadata TTL renewal even when root metadata is unchanged.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct DataGeneration(pub u64);

/// Monotonic open identifier for unvalidated remote or in-memory Zarr stores.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct OpenId(pub u64);

/// Root metadata object whose validator was probed for a remote Zarr store.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum RootObject {
    /// Zarr v3 root `zarr.json`.
    ZarrJson,
    /// Zarr v2 consolidated `.zmetadata`.
    ConsolidatedMetadata,
    /// Kerchunk JSON manifest file.
    KerchunkManifest,
}

/// Root-level metadata revision for a Zarr store, independent of mutable data generations.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ZarrRootRevision {
    /// Remote store with a probed root object validator (ETag / Last-Modified).
    Remote {
        object: RootObject,
        validator: Arc<str>,
    },
    /// Remote store without a root validator; each open gets a distinct [`OpenId`].
    RemoteUnvalidated(OpenId),
    /// Non-remote in-memory store; each open gets a distinct [`OpenId`].
    Memory(OpenId),
    /// Local filesystem store with a computed metadata/file stamp.
    Local { validator: Arc<str> },
}

/// Typed source revision carried from store open through range, shard, decoded, geo, and render
/// caches.
///
/// Separates immutable content-addressed snapshots ([`Self::Icechunk`]) from ordinary mutable Zarr
/// stores ([`Self::Mutable`], where root metadata and data generation advance independently),
/// Parquet reference stores ([`Self::ParquetRefs`]), root-only stores ([`Self::Root`]), and bare
/// virtual stores ([`Self::Virtual`]).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ZarrSourceRevision {
    /// Content-addressed Icechunk snapshot with optional `config.yaml` digest.
    Icechunk {
        snapshot_id: Arc<str>,
        config_digest: Option<Arc<str>>,
    },
    /// Mutable store where root metadata and data generation advance independently.
    Mutable {
        root: ZarrRootRevision,
        data_generation: DataGeneration,
    },
    /// Kerchunk Parquet reference store where reference partitions revalidate independently.
    ParquetRefs {
        root: ZarrRootRevision,
        refs_generation: cogzilla_zarr::RefsGeneration,
    },
    /// Store identified solely by its root revision (e.g. local filesystem or Kerchunk JSON).
    Root(ZarrRootRevision),
    /// Bare virtual store without an underlying byte-store root revision.
    Virtual,
}

fn push_len_str(out: &mut String, s: &str) {
    use std::fmt::Write as _;
    let _ = write!(out, "{}:{s};", s.len());
}

fn write_root_revision(out: &mut String, root: &ZarrRootRevision) {
    use std::fmt::Write as _;
    match root {
        ZarrRootRevision::Remote { object, validator } => {
            let tag = match object {
                RootObject::ZarrJson => "rem:zj:",
                RootObject::ConsolidatedMetadata => "rem:zm:",
                RootObject::KerchunkManifest => "rem:kj:",
            };
            out.push_str(tag);
            push_len_str(out, validator);
        }
        ZarrRootRevision::RemoteUnvalidated(OpenId(id)) => {
            let _ = write!(out, "runv:{id};");
        }
        ZarrRootRevision::Memory(OpenId(id)) => {
            let _ = write!(out, "mem:{id};");
        }
        ZarrRootRevision::Local { validator } => {
            out.push_str("loc:");
            push_len_str(out, validator);
        }
    }
}

impl ZarrSourceRevision {
    /// Returns `true` iff this revision proves immutable snapshot / chunk-level freshness
    /// (currently a resolved Icechunk snapshot with a non-empty snapshot ID).
    pub fn is_chunk_immutable(&self) -> bool {
        matches!(self, Self::Icechunk { snapshot_id, .. } if !snapshot_id.is_empty())
    }

    /// Root-level metadata revision, when this store is backed by a byte-store or local root.
    pub fn root(&self) -> Option<&ZarrRootRevision> {
        match self {
            Self::Mutable { root, .. } | Self::ParquetRefs { root, .. } | Self::Root(root) => {
                Some(root)
            }
            Self::Icechunk { .. } | Self::Virtual => None,
        }
    }

    /// Mutable data generation, when this revision is [`Self::Mutable`].
    pub fn data_generation(&self) -> Option<DataGeneration> {
        match self {
            Self::Mutable {
                data_generation, ..
            } => Some(*data_generation),
            _ => None,
        }
    }

    /// Numeric mutable data generation (`0` for non-expiring / non-mutable revisions).
    pub(crate) fn data_generation_u64(&self) -> u64 {
        self.data_generation().map_or(0, |g| g.0)
    }

    /// Returns `true` iff this revision is backed by a local filesystem root (including local
    /// Parquet or local manifest-backed stores).
    pub fn is_local_mutable(&self) -> bool {
        matches!(self.root(), Some(ZarrRootRevision::Local { .. }))
    }

    /// Deterministic, collision-free cache-scope key encoding the full source revision.
    pub fn cache_scope_key(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        match self {
            Self::Icechunk {
                snapshot_id,
                config_digest,
            } => {
                out.push_str("ice:");
                push_len_str(&mut out, snapshot_id);
                match config_digest {
                    Some(d) => {
                        out.push('1');
                        push_len_str(&mut out, d);
                    }
                    None => out.push('0'),
                }
            }
            Self::Mutable {
                root,
                data_generation: DataGeneration(g),
            } => {
                out.push_str("mut:");
                write_root_revision(&mut out, root);
                let _ = write!(out, "g:{g};");
            }
            Self::ParquetRefs {
                root,
                refs_generation: cogzilla_zarr::RefsGeneration(r),
            } => {
                out.push_str("prq:");
                write_root_revision(&mut out, root);
                let _ = write!(out, "r:{r};");
            }
            Self::Root(root) => {
                out.push_str("root:");
                write_root_revision(&mut out, root);
            }
            Self::Virtual => out.push_str("virt:"),
        }
        out
    }

    /// Deterministic cache-scope key that drops only [`Self::Mutable`]'s `data_generation`.
    ///
    /// Preserves all other fields (including Parquet `refs_generation` and Icechunk
    /// `config_digest`).
    pub fn root_scope_key(&self) -> String {
        match self {
            Self::Mutable { root, .. } => {
                let mut out = String::from("mutr:");
                write_root_revision(&mut out, root);
                out
            }
            _ => self.cache_scope_key(),
        }
    }

    /// Stable ETag seed token that stays invariant across mutable data-generation TTL renewals
    /// while remaining sensitive to root metadata, Parquet refs, and Icechunk snapshot/config.
    pub fn stable_etag_token(&self) -> String {
        self.root_scope_key()
    }
}
