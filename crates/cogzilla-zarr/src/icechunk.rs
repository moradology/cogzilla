//! Icechunk v1/v2 repository reader, provided by the external `zarr-virtual` crate.
//!
//! [`IcechunkStore`] is a thin bridge: `zarr-virtual` parses snapshots / manifests and resolves
//! chunk keys (enforcing `virtual_chunk_containers`, `COGZILLA_ALLOWED_URL_PREFIXES`, size caps,
//! and the remote-to-local SSRF block), while bytes move through the caller's [`ZarrStore`]
//! backing (usually `cogzilla-io`) and decoded-chunk caching stays on that backing store.

use std::collections::BTreeMap;
use std::sync::Arc;

use zarr_virtual as zv;

use crate::hierarchy::{GroupMeta, ZarrHierarchy, ZarrNode};
use crate::virtual_bridge::{Bridged, ObjectListing, ZvBacking, virtual_config};
use crate::{ArrayMeta, ZarrError, ZarrStore};

const CROCKFORD: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";

/// Reference target inside an Icechunk repository, as selected by the `snapshot` / `branch` /
/// `tag` query parameters.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum IcechunkRef {
    /// The `main` branch.
    Default,
    Branch(String),
    Tag(String),
    Snapshot(String),
}

impl IcechunkRef {
    /// Parse and validate `(snapshot, branch, tag)` query parameters, rejecting mutually
    /// exclusive combinations or unsafe ref tokens with [`ZarrError::InvalidSelection`].
    pub fn from_parts(
        snapshot: Option<&str>,
        branch: Option<&str>,
        tag: Option<&str>,
    ) -> Result<Self, ZarrError> {
        let count = usize::from(snapshot.is_some())
            + usize::from(branch.is_some())
            + usize::from(tag.is_some());
        if count > 1 {
            return Err(ZarrError::InvalidSelection {
                detail: "specify at most one of 'snapshot', 'branch', or 'tag'".into(),
            });
        }
        if let Some(s) = snapshot {
            validate_ref_token("snapshot", s)?;
            return Ok(Self::Snapshot(s.to_string()));
        }
        if let Some(b) = branch {
            validate_ref_token("branch", b)?;
            return Ok(Self::Branch(b.to_string()));
        }
        if let Some(t) = tag {
            validate_ref_token("tag", t)?;
            return Ok(Self::Tag(t.to_string()));
        }
        Ok(Self::Default)
    }

    /// Whether this ref always names the same snapshot.
    pub fn is_immutable(&self) -> bool {
        matches!(self, Self::Snapshot(_))
    }

    /// Stable cache-key suffix (`branch:main`, `tag:v1`, `snapshot:<id>`).
    pub fn cache_key_suffix(&self) -> String {
        match self {
            Self::Default => "branch:main".to_string(),
            Self::Branch(b) => format!("branch:{b}"),
            Self::Tag(t) => format!("tag:{t}"),
            Self::Snapshot(s) => format!("snapshot:{s}"),
        }
    }

    fn to_zv(&self) -> Result<zv::IcechunkRef, ZarrError> {
        let invalid = |e: zv::Error| ZarrError::InvalidSelection {
            detail: format!("invalid Icechunk ref: {}", e.message()),
        };
        Ok(match self {
            Self::Default => zv::IcechunkRef::main(),
            Self::Branch(b) => zv::IcechunkRef::Branch(zv::RefName::new(b.as_str()).map_err(invalid)?),
            Self::Tag(t) => zv::IcechunkRef::Tag(zv::RefName::new(t.as_str()).map_err(invalid)?),
            Self::Snapshot(s) => {
                zv::IcechunkRef::Snapshot(zv::SnapshotId::new(s.as_str()).map_err(invalid)?)
            }
        })
    }
}

/// Validate a ref or snapshot identifier against path traversal, percent escapes, and control bytes.
pub fn validate_ref_token(kind: &str, token: &str) -> Result<(), ZarrError> {
    if token.is_empty() || token.len() > 256 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid Icechunk {kind} {token:?}: expected 1..=256 characters"),
        });
    }
    if token.contains("..")
        || token.chars().any(|c| {
            c.is_control() || c.is_whitespace() || matches!(c, '/' | '\\' | '%' | '?' | '#' | '\0')
        })
    {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid Icechunk {kind} {token:?}: contains disallowed characters"),
        });
    }
    Ok(())
}

/// Encode raw bytes (`[u8; 8]` / `[u8; 12]`) using unpadded uppercase Crockford Base32, matching
/// `icechunk-format` (`base32::Alphabet::Crockford`).
pub fn encode_crockford(bytes: &[u8]) -> String {
    let mut out = String::with_capacity((bytes.len() * 8).div_ceil(5));
    let mut bit_buf: u32 = 0;
    let mut bits = 0u8;
    for &b in bytes {
        bit_buf = (bit_buf << 8) | u32::from(b);
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(CROCKFORD[((bit_buf >> bits) & 0x1F) as usize] as char);
        }
    }
    if bits > 0 {
        out.push(CROCKFORD[((bit_buf << (5 - bits)) & 0x1F) as usize] as char);
    }
    out
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |state, &b| {
        (state ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// A pinned-snapshot Icechunk repository exposed as a [`ZarrStore`].
///
/// Reading `"<array>/zarr.json"` returns the array's Zarr v3 metadata and `"<array>/c/<i>/<j>"`
/// resolves a chunk through the snapshot's manifests (inline, native, or virtual).
pub type IcechunkStore = Bridged<zv::IcechunkStore<ZvBacking<Arc<dyn ZarrStore>>>, dyn ZarrStore>;

/// Probe whether `store` looks like an Icechunk repository (zero false positives on plain Zarr).
pub async fn looks_like_icechunk(store: &dyn ZarrStore, explicit_ref: &IcechunkRef) -> bool {
    if *explicit_ref != IcechunkRef::Default {
        return true;
    }
    if store
        .get("refs/branch.main/ref.json")
        .await
        .ok()
        .flatten()
        .is_some()
        || store.get("repo").await.ok().flatten().is_some()
        || store.get("config.yaml").await.ok().flatten().is_some()
    {
        return true;
    }
    matches!(
        store.list_prefix_objects("refs/branch.main/", 4).await,
        Ok(Some(list)) if !list.is_empty()
    )
}

/// Resolve an [`IcechunkRef`] to a concrete `snapshot_id` through `store`.
pub async fn resolve_snapshot_id(
    store: &dyn ZarrStore,
    ref_spec: &IcechunkRef,
) -> Result<String, ZarrError> {
    let version = ref_spec.to_zv()?;
    let id = zv::IcechunkStore::resolve(
        &ObjectListing(ZvBacking(store)),
        &version,
        &virtual_config().limits,
    )
    .await?;
    Ok(id.as_str().to_string())
}

impl IcechunkStore {
    /// Deterministic fingerprint for raw `config.yaml` bytes (or `None` when absent).
    pub fn config_yaml_fingerprint(config_yaml: Option<&[u8]>) -> String {
        match config_yaml {
            Some(bytes) => format!("cfg:{}:{:016x}", bytes.len(), fnv1a64(bytes)),
            None => "cfg:none".to_string(),
        }
    }

    /// Open a resolved `snapshot_id` (fetching `snapshots/<snapshot_id>` and optional `config.yaml`).
    pub async fn open_snapshot(
        backing: Arc<dyn ZarrStore>,
        snapshot_id: &str,
    ) -> Result<Arc<Self>, ZarrError> {
        let cfg_bytes = backing.get("config.yaml").await?;
        Self::open_snapshot_with_config_bytes(backing, snapshot_id, cfg_bytes.as_deref()).await
    }

    /// Open a resolved `snapshot_id` using caller-fetched `config.yaml` bytes so the config
    /// fingerprint and parsed virtual-chunk-container policy derive from the exact same bytes.
    ///
    /// Repositories that declare no `virtual_chunk_containers` keep serving virtual chunks that
    /// pass the process-wide endpoint policy, as Icechunk repositories written before container
    /// declarations existed rely on that.
    pub async fn open_snapshot_with_config_bytes(
        backing: Arc<dyn ZarrStore>,
        snapshot_id: &str,
        config_yaml: Option<&[u8]>,
    ) -> Result<Arc<Self>, ZarrError> {
        let id = zv::SnapshotId::new(snapshot_id).map_err(|e| ZarrError::InvalidSelection {
            detail: format!("invalid Icechunk snapshot id: {}", e.message()),
        })?;
        let config = virtual_config();
        let zv_backing = ZvBacking(Arc::clone(&backing));
        let inner = zv::IcechunkStore::builder(zv_backing)
            .version(zv::IcechunkRef::Snapshot(id))
            .config_yaml(match config_yaml {
                Some(bytes) => zv::ConfigYaml::Bytes(bytes),
                None => zv::ConfigYaml::Absent,
            })
            .undeclared_containers(zv::UndeclaredContainers::EndpointPolicyOnly)
            .endpoints(config.endpoint_policy())
            .limits(config.limits.clone())
            .open()
            .await?;
        let hierarchy = Arc::new(rich_hierarchy(&inner).await?);
        let scope = format!(
            "icechunk/{}/{}",
            inner.snapshot_id(),
            Self::config_yaml_fingerprint(config_yaml)
        );
        Ok(Arc::new(Bridged::new(
            Arc::new(inner),
            Arc::clone(&backing),
            backing,
            Some(hierarchy),
            Some(scope),
            config,
        )))
    }

    /// Resolve `ref_spec` and open the resulting snapshot in one call.
    pub async fn open(
        backing: Arc<dyn ZarrStore>,
        ref_spec: &IcechunkRef,
    ) -> Result<Arc<Self>, ZarrError> {
        let snapshot_id = resolve_snapshot_id(&*backing, ref_spec).await?;
        Self::open_snapshot(backing, &snapshot_id).await
    }

    /// Snapshot id this store is pinned to.
    pub fn snapshot_id(&self) -> &str {
        self.zv.snapshot_id().as_str()
    }

    /// Typed hierarchy of the pinned snapshot.
    pub fn hierarchy(&self) -> Arc<ZarrHierarchy> {
        match &self.hierarchy {
            Some(h) => Arc::clone(h),
            None => Arc::new(ZarrHierarchy::from_v3_nodes(BTreeMap::new())),
        }
    }
}

/// Build `cogzilla-zarr`'s typed hierarchy from the snapshot's v3 `zarr.json` documents.
async fn rich_hierarchy<S: zv::Store>(inner: &zv::IcechunkStore<S>) -> Result<ZarrHierarchy, ZarrError> {
    use zv::Store as _;
    let mut nodes = BTreeMap::new();
    for (path, node) in inner.hierarchy().nodes() {
        match node {
            zv::ZarrNode::Group(group) => {
                nodes.insert(
                    path.clone(),
                    ZarrNode::Group(GroupMeta {
                        attributes: group.attributes.clone(),
                    }),
                );
            }
            zv::ZarrNode::Array(_) => {
                let key = if path.is_empty() {
                    "zarr.json".to_string()
                } else {
                    format!("{path}/zarr.json")
                };
                let raw = inner
                    .get(&key, zv::GetOptions::default())
                    .await?
                    .ok_or(ZarrError::NotFound { key })?;
                let doc: serde_json::Value = serde_json::from_slice(&raw.bytes)?;
                nodes.insert(
                    path.clone(),
                    ZarrNode::Array(ArrayMeta::from_v3_value_listed(&doc)?),
                );
            }
            _ => {}
        }
    }
    Ok(ZarrHierarchy::from_v3_nodes(nodes))
}
