//! Icechunk v1/v2 repository reader, provided by the external `zarr-virtual` crate.
//!
//! [`IcechunkStore`] is a thin bridge: `zarr-virtual` parses snapshots / manifests and resolves
//! chunk keys (enforcing `virtual_chunk_containers`, `COGZILLA_ALLOWED_URL_PREFIXES`, size caps,
//! and the remote-to-local SSRF block), while bytes move through the caller's [`ZarrStore`]
//! backing (usually `cogzilla-io`) and decoded-chunk caching stays on that backing store.

use std::collections::BTreeMap;
use std::sync::Arc;

use zarr_virtual as zv;

pub use zv::IcechunkRef;
pub use zv::icechunk::{encode_crockford, validate_ref_token};

use crate::hierarchy::{GroupMeta, ZarrHierarchy, ZarrNode};
use crate::virtual_bridge::{Bridged, ZvBacking, virtual_store_config};
use crate::{ArrayMeta, ZarrError, ZarrStore};

/// A pinned-snapshot Icechunk repository exposed as a [`ZarrStore`].
///
/// Reading `"<array>/zarr.json"` returns the array's Zarr v3 metadata and `"<array>/c/<i>/<j>"`
/// resolves a chunk through the snapshot's manifests (inline, native, or virtual).
pub type IcechunkStore = Bridged<zv::IcechunkStore, dyn ZarrStore>;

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
    Ok(zv::icechunk::resolve_snapshot_id_with_config(
        &ZvBacking(store),
        ref_spec,
        &virtual_store_config(),
    )
    .await?)
}

impl IcechunkStore {
    /// Deterministic fingerprint for raw `config.yaml` bytes (or `None` when absent).
    pub fn config_yaml_fingerprint(config_yaml: Option<&[u8]>) -> String {
        zv::IcechunkStore::config_yaml_fingerprint(config_yaml)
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
    pub async fn open_snapshot_with_config_bytes(
        backing: Arc<dyn ZarrStore>,
        snapshot_id: &str,
        config_yaml: Option<&[u8]>,
    ) -> Result<Arc<Self>, ZarrError> {
        let zv_backing: Arc<dyn zv::ZarrStore> = Arc::new(ZvBacking(Arc::clone(&backing)));
        let inner = zv::IcechunkStore::open_snapshot_with_config_yaml(
            zv_backing,
            snapshot_id,
            config_yaml,
            virtual_store_config(),
        )
        .await?;
        let hierarchy = Arc::new(rich_hierarchy(&inner).await?);
        let scope = format!(
            "icechunk/{}/{}",
            inner.snapshot_id(),
            inner.config_fingerprint()
        );
        Ok(Arc::new(Bridged::new(inner, backing, Some(hierarchy), Some(scope))))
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
        self.zv.snapshot_id()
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
async fn rich_hierarchy(inner: &zv::IcechunkStore) -> Result<ZarrHierarchy, ZarrError> {
    let mut nodes = BTreeMap::new();
    for (path, node) in &inner.hierarchy().nodes {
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
                let raw = zv::ZarrStore::get(inner, &key)
                    .await?
                    .ok_or(ZarrError::NotFound { key })?;
                let doc: serde_json::Value = serde_json::from_slice(&raw)?;
                nodes.insert(
                    path.clone(),
                    ZarrNode::Array(ArrayMeta::from_v3_value_listed(&doc)?),
                );
            }
        }
    }
    Ok(ZarrHierarchy::from_v3_nodes(nodes))
}
