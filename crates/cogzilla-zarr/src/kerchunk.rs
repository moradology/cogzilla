//! Kerchunk v1 JSON reference store, provided by the external `zarr-virtual` crate.
//!
//! [`KerchunkStore`] is a thin bridge: `zarr-virtual` parses the manifest and resolves keys to
//! inline bytes / byte ranges / whole objects, while external reads flow through the wrapped
//! [`ZarrStore`] (`get_external_ranges` / `get_external_object`) and decoded-chunk caching stays
//! on that store.

use std::sync::Arc;

use zarr_virtual as zv;

pub use zv::{MAX_KERCHUNK_MANIFEST_BYTES, is_kerchunk_json_path};

use crate::virtual_bridge::{Bridged, ZvBacking, virtual_store_config};
use crate::{ZarrError, ZarrHierarchy, ZarrStore, ZarrVersion};

/// A virtual Zarr store backed by a parsed Kerchunk v1 JSON reference manifest.
pub type KerchunkStore<S> = Bridged<zv::KerchunkStore<ZvBacking<Arc<S>>>, S>;

/// Resolve a manifest `target` (relative or absolute) against `manifest_uri`.
pub fn resolve_target_uri(manifest_uri: &str, target: &str) -> Result<String, ZarrError> {
    Ok(zv::kerchunk::resolve_target_uri(manifest_uri, target)?)
}

impl<S: ZarrStore + 'static> KerchunkStore<S> {
    /// Parse a Kerchunk v1 JSON manifest (`bytes`) opened from `manifest_uri` wrapping `inner`.
    pub fn from_json_bytes(inner: S, manifest_uri: &str, bytes: &[u8]) -> Result<Self, ZarrError> {
        let backing = Arc::new(inner);
        let store = zv::KerchunkStore::from_json_bytes_with_config(
            ZvBacking(Arc::clone(&backing)),
            manifest_uri,
            bytes,
            virtual_store_config(),
        )?;
        Ok(Bridged::new(Arc::new(store), backing, None, None))
    }

    /// Number of entries parsed from `"refs"`.
    pub fn ref_count(&self) -> usize {
        self.zv.ref_count()
    }

    /// Number of distinct external backing URIs after `Arc<str>` interning.
    pub fn unique_external_uris(&self) -> usize {
        self.zv.unique_external_uris()
    }

    /// Underlying store handle.
    pub fn inner(&self) -> &S {
        &self.backing
    }

    /// Open the Zarr hierarchy (typed `cogzilla-zarr` metadata) from this reference store.
    pub async fn open_hierarchy(&self) -> Result<ZarrHierarchy, ZarrError> {
        ZarrHierarchy::open(self).await
    }

    /// Expected Zarr version (`V2` unless a v3 `zarr.json` was embedded).
    pub fn version(&self) -> ZarrVersion {
        match self.zv.version() {
            zv::ZarrVersion::V3 => ZarrVersion::V3,
            _ => ZarrVersion::V2,
        }
    }
}
