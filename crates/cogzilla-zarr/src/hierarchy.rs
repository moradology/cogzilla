//! Zarr hierarchy opening: v2/v3 version detection, consolidated metadata, group walking, and
//! dataset introspection.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::Value;

use crate::codec_primitives::MAX_DECODED_CHUNK_BYTES;
pub use crate::store::{BoxFuture, MaybeSend, MaybeSync, ZarrStore};
use crate::{ArrayMeta, ZarrError, ZarrVersion, object_map};

/// Group metadata (attributes attached to a Zarr group node).
#[derive(Debug, Clone, Default)]
pub struct GroupMeta {
    pub attributes: BTreeMap<String, Value>,
}

/// One node in a Zarr hierarchy: either a group or an array.
#[derive(Debug, Clone)]
pub enum ZarrNode {
    Group(GroupMeta),
    Array(ArrayMeta),
}

/// How [`ZarrHierarchy::open`] discovered the store's structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenMode {
    V3Consolidated,
    V3Walked,
    /// Unconsolidated v3 group on a store whose [`ZarrStore::list_dir`] returned `None`,
    /// so child nodes could not be enumerated.
    V3Unlistable,
    V3RootArray,
    V2Consolidated,
    V2Walked,
    /// Unconsolidated v2 group on a store whose [`ZarrStore::list_dir`] returned `None`,
    /// so child nodes could not be enumerated.
    V2Unlistable,
    V2RootArray,
}

/// An opened Zarr v2 or v3 hierarchy (root group + descendants, or a single root array).
#[derive(Debug, Clone)]
pub struct ZarrHierarchy {
    pub version: ZarrVersion,
    pub open_mode: OpenMode,
    /// Map from normalized node path (`""` for root, `"temp"`, `"0/elevation"`, ...) to node.
    pub nodes: BTreeMap<String, ZarrNode>,
    /// Normalized paths of groups whose children could not be enumerated because
    /// [`ZarrStore::list_dir`] returned `Ok(None)`.
    pub unlistable_groups: BTreeSet<String>,
}

impl ZarrHierarchy {
    /// Construct a [`ZarrHierarchy`] from already-parsed Zarr v3 nodes (e.g. an Icechunk
    /// repository snapshot).
    pub fn from_v3_nodes(nodes: BTreeMap<String, ZarrNode>) -> Self {
        Self {
            version: ZarrVersion::V3,
            open_mode: OpenMode::V3Consolidated,
            nodes,
            unlistable_groups: BTreeSet::new(),
        }
    }

    /// Open a Zarr v3 hierarchy from already-fetched root `zarr.json` bytes.
    pub async fn open_v3_from_bytes(store: &dyn ZarrStore, raw: &[u8]) -> Result<Self, ZarrError> {
        let root_val: Value = serde_json::from_slice(raw)?;
        Self::open_v3(store, &root_val).await
    }

    /// Open a consolidated Zarr v2 hierarchy from already-fetched `.zmetadata` bytes.
    pub fn open_v2_consolidated_from_bytes(raw: &[u8]) -> Result<Self, ZarrError> {
        let cons_val: Value = serde_json::from_slice(raw)?;
        let hierarchy = Self::parse_v2_consolidated(&cons_val)?;
        crate::trace_debug!(
            nodes = hierarchy.nodes.len(),
            "opened Zarr v2 hierarchy via consolidated .zmetadata"
        );
        Ok(hierarchy)
    }

    /// Open a Zarr store by inspecting its root metadata keys rather than trusting the URL.
    ///
    /// Order of probes:
    /// 1. `zarr.json` (v3): if consolidated metadata is inline, opens in **1 GET** total;
    ///    if root array, opens in **1 GET**; otherwise falls back to walking subgroups via
    ///    [`ZarrStore::list_dir`].
    /// 2. `.zmetadata` (v2 consolidated): opens the entire hierarchy in **1 metadata hit** (2 GETs
    ///    including the `zarr.json` miss).
    /// 3. `.zgroup` / `.zarray` (v2 unconsolidated): walks subgroups via [`ZarrStore::list_dir`]
    ///    or opens a root array.
    pub async fn open(store: &dyn ZarrStore) -> Result<Self, ZarrError> {
        // 1. Try v3 `zarr.json`
        if let Some(raw) = store.get("zarr.json").await? {
            return Self::open_v3_from_bytes(store, &raw).await;
        }

        // 2. Try v2 `.zmetadata` (consolidated)
        if let Some(raw) = store.get(".zmetadata").await? {
            return Self::open_v2_consolidated_from_bytes(&raw);
        }

        // 3. Try v2 `.zgroup` (unconsolidated group)
        if let Some(raw) = store.get(".zgroup").await? {
            validate_v2_group(&raw)?;
            let attrs = fetch_v2_attrs(store, "").await?;
            let mut nodes = BTreeMap::new();
            nodes.insert(
                String::new(),
                ZarrNode::Group(GroupMeta { attributes: attrs }),
            );
            let unlistable_groups = walk_root_group(store, ZarrVersion::V2, &mut nodes).await?;
            let open_mode = if unlistable_groups.is_empty() {
                OpenMode::V2Walked
            } else {
                OpenMode::V2Unlistable
            };
            crate::trace_debug!(
                nodes = nodes.len(),
                unlistable = unlistable_groups.len(),
                ?open_mode,
                "opened Zarr v2 hierarchy by walking unconsolidated groups"
            );
            return Ok(ZarrHierarchy {
                version: ZarrVersion::V2,
                open_mode,
                nodes,
                unlistable_groups,
            });
        }

        // 4. Try v2 `.zarray` (root array with no enclosing group)
        if let Some(raw) = store.get(".zarray").await? {
            let zattrs = store.get(".zattrs").await?;
            let meta = ArrayMeta::from_v2_listed(&raw, zattrs.as_deref())?;
            let mut nodes = BTreeMap::new();
            nodes.insert(String::new(), ZarrNode::Array(meta));
            crate::trace_debug!("opened Zarr v2 root array");
            return Ok(ZarrHierarchy {
                version: ZarrVersion::V2,
                open_mode: OpenMode::V2RootArray,
                nodes,
                unlistable_groups: BTreeSet::new(),
            });
        }

        // Remote prefixes have no directory entry. Only four absent root keys establish
        // a miss. Parsing errors (including an empty .zmetadata) must stay invalid input.
        const ROOT_KEYS: &str = "zarr.json, .zmetadata, .zgroup, .zarray";
        if store.is_remote_store() {
            Err(ZarrError::NotFound {
                key: ROOT_KEYS.into(),
            })
        } else {
            Err(ZarrError::NotAZarrStore {
                searched: ROOT_KEYS,
            })
        }
    }

    async fn open_v3(store: &dyn ZarrStore, root_val: &Value) -> Result<Self, ZarrError> {
        match root_val.get("zarr_format").and_then(Value::as_u64) {
            Some(3) | None => {}
            Some(other) => return Err(ZarrError::UnsupportedVersion(other)),
        }
        let node_type = root_val
            .get("node_type")
            .and_then(Value::as_str)
            .unwrap_or("group");

        if node_type == "array" {
            let meta = ArrayMeta::from_v3_value_listed(root_val)?;
            let mut nodes = BTreeMap::new();
            nodes.insert(String::new(), ZarrNode::Array(meta));
            crate::trace_debug!("opened Zarr v3 root array");
            return Ok(ZarrHierarchy {
                version: ZarrVersion::V3,
                open_mode: OpenMode::V3RootArray,
                nodes,
                unlistable_groups: BTreeSet::new(),
            });
        }

        if node_type != "group" {
            return Err(ZarrError::BadField {
                field: "node_type",
                detail: format!("unexpected v3 node_type {node_type:?}"),
            });
        }

        let root_attrs = root_val
            .get("attributes")
            .map(object_map)
            .unwrap_or_default();
        let mut nodes = BTreeMap::new();
        nodes.insert(
            String::new(),
            ZarrNode::Group(GroupMeta {
                attributes: root_attrs,
            }),
        );

        // Check for inline consolidated metadata
        if let Some(cons) = root_val.get("consolidated_metadata")
            && cons.get("kind").and_then(Value::as_str) == Some("inline")
            && let Some(meta_map) = cons.get("metadata").and_then(Value::as_object)
        {
            for (raw_path, entry) in meta_map {
                let path = normalize_path(raw_path);
                if path.is_empty() {
                    continue;
                }
                let nt = entry
                    .get("node_type")
                    .and_then(Value::as_str)
                    .unwrap_or("group");
                match nt {
                    "array" => {
                        let meta = ArrayMeta::from_v3_value_listed(entry)?;
                        nodes.insert(path, ZarrNode::Array(meta));
                    }
                    "group" => {
                        let attrs = entry.get("attributes").map(object_map).unwrap_or_default();
                        nodes.insert(path, ZarrNode::Group(GroupMeta { attributes: attrs }));
                    }
                    other => {
                        return Err(ZarrError::BadField {
                            field: "consolidated_metadata.metadata[].node_type",
                            detail: format!("unexpected node_type {other:?} at {raw_path:?}"),
                        });
                    }
                }
            }
            crate::trace_debug!(
                nodes = nodes.len(),
                "opened Zarr v3 hierarchy via consolidated_metadata"
            );
            return Ok(ZarrHierarchy {
                version: ZarrVersion::V3,
                open_mode: OpenMode::V3Consolidated,
                nodes,
                unlistable_groups: BTreeSet::new(),
            });
        }

        // Unconsolidated v3: walk child directories
        let unlistable_groups = walk_root_group(store, ZarrVersion::V3, &mut nodes).await?;
        let open_mode = if unlistable_groups.is_empty() {
            OpenMode::V3Walked
        } else {
            OpenMode::V3Unlistable
        };
        crate::trace_debug!(
            nodes = nodes.len(),
            unlistable = unlistable_groups.len(),
            ?open_mode,
            "opened Zarr v3 hierarchy by walking unconsolidated groups"
        );
        Ok(ZarrHierarchy {
            version: ZarrVersion::V3,
            open_mode,
            nodes,
            unlistable_groups,
        })
    }

    fn parse_v2_consolidated(cons_val: &Value) -> Result<Self, ZarrError> {
        let meta_map = cons_val
            .get("metadata")
            .and_then(Value::as_object)
            .ok_or(ZarrError::MissingField { field: "metadata" })?;
        Self::from_v2_meta_entries(meta_map.iter().map(|(k, v)| (k.as_str(), v)))
    }

    /// Build a consolidated v2 [`ZarrHierarchy`] from `(path_key, json_value)` metadata entries
    /// (`.zgroup`, `.zarray`, `.zattrs`). Shared by `.zmetadata` and virtual Zarr stores
    /// (Kerchunk JSON/Parquet).
    pub fn from_v2_meta_entries<'a, I>(entries: I) -> Result<Self, ZarrError>
    where
        I: IntoIterator<Item = (&'a str, &'a Value)>,
    {
        // Group `.zgroup`, `.zarray`, and `.zattrs` entries by their node path.
        let mut zgroups: BTreeSet<String> = BTreeSet::new();
        let mut zarrays: BTreeMap<String, &Value> = BTreeMap::new();
        let mut zattrs: BTreeMap<String, &Value> = BTreeMap::new();

        for (key, val) in entries {
            let trimmed = key.trim_start_matches('/');
            if trimmed == ".zgroup" {
                zgroups.insert(String::new());
            } else if let Some(prefix) = trimmed.strip_suffix("/.zgroup") {
                zgroups.insert(normalize_path(prefix));
            } else if trimmed == ".zarray" {
                zarrays.insert(String::new(), val);
            } else if let Some(prefix) = trimmed.strip_suffix("/.zarray") {
                zarrays.insert(normalize_path(prefix), val);
            } else if trimmed == ".zattrs" {
                zattrs.insert(String::new(), val);
            } else if let Some(prefix) = trimmed.strip_suffix("/.zattrs") {
                zattrs.insert(normalize_path(prefix), val);
            }
        }

        let mut nodes = BTreeMap::new();
        for path in zgroups {
            let attributes = zattrs
                .get(&path)
                .copied()
                .map(object_map)
                .unwrap_or_default();
            nodes.insert(path, ZarrNode::Group(GroupMeta { attributes }));
        }
        for (path, zarr_val) in zarrays {
            let attr_val = zattrs.get(&path).copied();
            let meta = ArrayMeta::from_v2_value_listed(zarr_val, attr_val)?;
            nodes.insert(path, ZarrNode::Array(meta));
        }

        if nodes.is_empty() {
            return Err(ZarrError::NotAZarrStore {
                searched: ".zmetadata entries (.zgroup / .zarray)",
            });
        }

        Ok(ZarrHierarchy {
            version: ZarrVersion::V2,
            open_mode: OpenMode::V2Consolidated,
            nodes,
            unlistable_groups: BTreeSet::new(),
        })
    }

    /// True if the hierarchy was opened from consolidated metadata.
    pub fn is_consolidated(&self) -> bool {
        matches!(
            self.open_mode,
            OpenMode::V2Consolidated | OpenMode::V3Consolidated
        )
    }

    /// True if any group in the hierarchy could not be enumerated because the store has no
    /// consolidated metadata and [`ZarrStore::list_dir`] returned `Ok(None)`.
    ///
    /// A genuinely empty group on a listing-capable store returns `false` (its `open_mode` is
    /// [`OpenMode::V2Walked`] or [`OpenMode::V3Walked`]).
    pub fn is_unlistable(&self) -> bool {
        !self.unlistable_groups.is_empty()
            || matches!(
                self.open_mode,
                OpenMode::V2Unlistable | OpenMode::V3Unlistable
            )
    }

    /// True if the specific group at `group_path` (`None` or `""` for root) could not be listed.
    pub fn is_group_unlistable(&self, group_path: Option<&str>) -> bool {
        let norm = group_path.map(normalize_path).unwrap_or_default();
        self.unlistable_groups.contains(&norm)
    }

    /// True if `path` or any enclosing ancestor group (including root `""`) is in
    /// [`Self::unlistable_groups`].
    pub fn has_unlistable_ancestor(&self, path: &str) -> bool {
        if self.unlistable_groups.is_empty() {
            return false;
        }
        if self.unlistable_groups.contains("") {
            return true;
        }
        let norm = normalize_path(path);
        if norm.is_empty() {
            return false;
        }
        let mut cur = norm.as_str();
        loop {
            if self.unlistable_groups.contains(cur) {
                return true;
            }
            match cur.rsplit_once('/') {
                Some((parent, _)) => cur = parent,
                None => return false,
            }
        }
    }

    /// If the store is a bare root array (no enclosing group), returns its metadata.
    pub fn root_array(&self) -> Option<&ArrayMeta> {
        match self.nodes.get("") {
            Some(ZarrNode::Array(meta)) => Some(meta),
            _ => None,
        }
    }

    /// Look up an array anywhere in the hierarchy by normalized path (`""` for a root array).
    pub fn array(&self, path: &str) -> Option<&ArrayMeta> {
        let key = normalize_path(path);
        match self.nodes.get(&key) {
            Some(ZarrNode::Array(meta)) => Some(meta),
            _ => None,
        }
    }

    /// Select a group subtree, matching TiTiler's `?group=` query parameter.
    ///
    /// `None`, `Some("")`, and `Some("/")` all select the root group.
    pub fn group(&self, group_path: Option<&str>) -> Result<GroupView<'_>, ZarrError> {
        let norm = group_path.map(normalize_path).unwrap_or_default();
        match self.nodes.get(&norm) {
            Some(ZarrNode::Group(meta)) => Ok(GroupView {
                hierarchy: self,
                path: norm,
                meta,
            }),
            _ if self.has_unlistable_ancestor(&norm) => Err(ZarrError::UnsupportedOperation {
                detail: "Zarr store has no consolidated metadata and does not support directory listing; cannot enumerate group children".into(),
            }),
            _ => Err(ZarrError::GroupNotFound {
                path: group_path.unwrap_or("").to_string(),
            }),
        }
    }

    /// Directly probe a named variable (plus its enclosing group, declared coordinate
    /// dimensions, `coordinates`, and `grid_mapping` / `spatial_ref` sibling arrays) into
    /// an unconsolidated, unlistable hierarchy (#1830).
    ///
    /// Returns `Ok(false)` without issuing any store reads when this hierarchy is not
    /// unlistable or the target variable is already loaded.
    pub async fn probe_variable(
        &mut self,
        store: &dyn ZarrStore,
        group_path: Option<&str>,
        variable: &str,
    ) -> Result<bool, ZarrError> {
        let var_name = variable.trim();
        if var_name.is_empty() {
            return Ok(false);
        }
        let group_norm = group_path.map(normalize_path).unwrap_or_default();
        if !self.has_unlistable_ancestor(&group_norm) {
            return Ok(false);
        }
        if !is_safe_relative_name(var_name) {
            return Err(ZarrError::VariableNotFound {
                requested: var_name.to_string(),
                available: Vec::new(),
            });
        }
        if !group_norm.is_empty() && !is_safe_relative_path(&group_norm) {
            return Err(ZarrError::GroupNotFound {
                path: group_path.unwrap_or("").to_string(),
            });
        }
        let var_path = join_group_child(&group_norm, var_name);
        if matches!(self.nodes.get(&var_path), Some(ZarrNode::Array(_))) {
            return Ok(false);
        }

        let mut total_meta_bytes: usize = 0;

        // 1. If a non-root subgroup was requested and isn't in `nodes` yet, probe it directly.
        if !group_norm.is_empty() && !self.nodes.contains_key(&group_norm) {
            match self.version {
                ZarrVersion::V3 => {
                    let key = format!("{group_norm}/zarr.json");
                    let Some(raw) = store.get(&key).await? else {
                        return Err(ZarrError::GroupNotFound {
                            path: group_path.unwrap_or("").to_string(),
                        });
                    };
                    charge_hierarchy_meta_bytes(&mut total_meta_bytes, raw.len())?;
                    let val: Value = serde_json::from_slice(&raw)?;
                    let nt = val
                        .get("node_type")
                        .and_then(Value::as_str)
                        .unwrap_or("group");
                    if nt != "group" {
                        return Err(ZarrError::GroupNotFound {
                            path: group_path.unwrap_or("").to_string(),
                        });
                    }
                    let attrs = val.get("attributes").map(object_map).unwrap_or_default();
                    self.nodes.insert(
                        group_norm.clone(),
                        ZarrNode::Group(GroupMeta { attributes: attrs }),
                    );
                    self.unlistable_groups.insert(group_norm.clone());
                }
                ZarrVersion::V2 => {
                    let key = format!("{group_norm}/.zgroup");
                    let Some(raw) = store.get(&key).await? else {
                        return Err(ZarrError::GroupNotFound {
                            path: group_path.unwrap_or("").to_string(),
                        });
                    };
                    charge_hierarchy_meta_bytes(&mut total_meta_bytes, raw.len())?;
                    validate_v2_group(&raw)?;
                    let attrs = fetch_v2_attrs(store, &group_norm).await?;
                    self.nodes.insert(
                        group_norm.clone(),
                        ZarrNode::Group(GroupMeta { attributes: attrs }),
                    );
                    self.unlistable_groups.insert(group_norm.clone());
                }
            }
        }

        // 2. Probe the target variable array directly by path.
        let Some((var_meta, var_bytes)) = probe_array_meta(store, self.version, &var_path).await?
        else {
            return Err(ZarrError::VariableNotFound {
                requested: var_name.to_string(),
                available: Vec::new(),
            });
        };
        charge_hierarchy_meta_bytes(&mut total_meta_bytes, var_bytes)?;

        // 3. Collect sibling coordinate & grid_mapping candidate names referenced by the variable.
        let mut candidates = BTreeSet::new();
        if let Some(ref dims) = var_meta.dimension_names {
            for dim in dims.iter().flatten() {
                if is_safe_relative_name(dim) {
                    candidates.insert(dim.clone());
                }
            }
        }
        match var_meta.attributes.get("coordinates") {
            Some(Value::String(coords_str)) => {
                for tok in coords_str.split_whitespace() {
                    if is_safe_relative_name(tok) {
                        candidates.insert(tok.to_string());
                    }
                }
            }
            Some(Value::Array(arr)) => {
                for item in arr {
                    if let Some(tok) = item.as_str()
                        && is_safe_relative_name(tok)
                    {
                        candidates.insert(tok.to_string());
                    }
                }
            }
            _ => {}
        }
        if let Some(gm_str) = var_meta
            .attributes
            .get("grid_mapping")
            .and_then(Value::as_str)
        {
            for gm_name in parse_grid_mapping_names(gm_str) {
                if is_safe_relative_name(gm_name) {
                    candidates.insert(gm_name.to_string());
                }
            }
        }
        // Implicit CRS sibling fallback order matching `crs::resolve_crs_with_units_inner`.
        candidates.insert("spatial_ref".to_string());
        candidates.insert("crs".to_string());
        candidates.remove(var_name);

        let version = self.version;
        let max_siblings = MAX_PROBE_SIBLINGS
            .min(MAX_HIERARCHY_NODES.saturating_sub(self.nodes.len().saturating_add(1)));
        let sibling_paths: Vec<String> = candidates
            .into_iter()
            .map(|name| join_group_child(&group_norm, &name))
            .filter(|path| !self.nodes.contains_key(path))
            .take(max_siblings)
            .collect();

        // 4. Probe candidate sibling arrays with bounded concurrency and cumulative metadata cap.
        use futures_util::stream::{self, StreamExt};
        let mut probed_siblings = Vec::with_capacity(sibling_paths.len());
        let mut fetches = stream::iter(sibling_paths.into_iter().map(|path| async move {
            let res = probe_array_meta(store, version, &path).await?;
            Ok::<_, ZarrError>((path, res))
        }))
        .buffer_unordered(MAX_PROBE_CONCURRENCY);

        while let Some(res) = fetches.next().await {
            let (path, meta_opt) = res?;
            if let Some((meta, meta_bytes)) = meta_opt {
                charge_hierarchy_meta_bytes(&mut total_meta_bytes, meta_bytes)?;
                probed_siblings.push((path, meta));
            }
        }

        self.nodes.insert(var_path, ZarrNode::Array(var_meta));
        for (path, meta) in probed_siblings {
            self.nodes.insert(path, ZarrNode::Array(meta));
        }

        crate::trace_debug!(
            group = %group_norm,
            variable = %var_name,
            nodes = self.nodes.len(),
            "directly probed variable and sibling coordinates in unconsolidated Zarr store"
        );
        Ok(true)
    }
}

const MAX_PROBE_SIBLINGS: usize = 64;
const MAX_PROBE_CONCURRENCY: usize = 8;

fn charge_hierarchy_meta_bytes(total: &mut usize, add: usize) -> Result<(), ZarrError> {
    *total = total.saturating_add(add);
    if *total > MAX_HIERARCHY_METADATA_BYTES {
        return Err(ZarrError::CapExceeded {
            kind: "hierarchy metadata bytes",
            computed: *total,
            cap: MAX_HIERARCHY_METADATA_BYTES,
        });
    }
    Ok(())
}

fn is_safe_relative_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name
            .chars()
            .any(|c| matches!(c, '/' | '\\' | '?' | '#' | '%') || c.is_control())
}

fn is_safe_relative_path(path: &str) -> bool {
    !path.is_empty() && path.split('/').all(is_safe_relative_name)
}

fn join_group_child(group_norm: &str, child: &str) -> String {
    if group_norm.is_empty() {
        child.to_string()
    } else {
        format!("{group_norm}/{child}")
    }
}

/// Extract grid-mapping variable name(s) from a CF `grid_mapping` attribute
/// (supports `"spatial_ref"`, `"crs: x y"`, `"crs:x y"`, and `"crs1: x y crs2: lat lon"`).
fn parse_grid_mapping_names(raw: &str) -> Vec<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.contains(':') {
        trimmed
            .split_whitespace()
            .filter_map(|tok| tok.split_once(':').map(|(left, _)| left))
            .filter(|s| !s.is_empty())
            .collect()
    } else {
        trimmed.split_whitespace().take(1).collect()
    }
}

async fn probe_array_meta(
    store: &dyn ZarrStore,
    version: ZarrVersion,
    array_path: &str,
) -> Result<Option<(ArrayMeta, usize)>, ZarrError> {
    match version {
        ZarrVersion::V3 => {
            let key = format!("{array_path}/zarr.json");
            let Some(raw) = store.get(&key).await? else {
                return Ok(None);
            };
            let bytes = raw.len();
            let val: Value = serde_json::from_slice(&raw)?;
            if val.get("node_type").and_then(Value::as_str) != Some("array") {
                return Ok(None);
            }
            Ok(Some((ArrayMeta::from_v3_value_listed(&val)?, bytes)))
        }
        ZarrVersion::V2 => {
            let key = format!("{array_path}/.zarray");
            let Some(raw) = store.get(&key).await? else {
                return Ok(None);
            };
            let zattrs_key = format!("{array_path}/.zattrs");
            let zattrs = store.get(&zattrs_key).await?;
            let bytes = raw
                .len()
                .saturating_add(zattrs.as_ref().map_or(0, Vec::len));
            Ok(Some((
                ArrayMeta::from_v2_listed(&raw, zattrs.as_deref())?,
                bytes,
            )))
        }
    }
}

/// View over a single group inside a [`ZarrHierarchy`] (root or `?group=` subtree).
#[derive(Debug, Clone)]
pub struct GroupView<'a> {
    hierarchy: &'a ZarrHierarchy,
    path: String,
    meta: &'a GroupMeta,
}

impl<'a> GroupView<'a> {
    /// Normalized path of this group (`""` for root).
    pub fn path(&self) -> &str {
        &self.path
    }

    /// True if this group's children could not be enumerated because [`ZarrStore::list_dir`]
    /// returned `Ok(None)`.
    pub fn is_unlistable(&self) -> bool {
        self.hierarchy.unlistable_groups.contains(&self.path)
    }

    /// Group-level attributes.
    pub fn attributes(&self) -> &'a BTreeMap<String, Value> {
        &self.meta.attributes
    }

    /// Full store prefix for a child name inside this group (for chunk key construction).
    pub fn child_prefix(&self, name: &str) -> String {
        join_path(&self.path, name)
    }

    /// Direct child arrays in this group (name -> [`ArrayMeta`]).
    pub fn arrays(&self) -> BTreeMap<String, &'a ArrayMeta> {
        let mut out = BTreeMap::new();
        for (node_path, node) in &self.hierarchy.nodes {
            if let Some(child_name) = direct_child(&self.path, node_path)
                && let ZarrNode::Array(meta) = node
            {
                out.insert(child_name.to_string(), meta);
            }
        }
        out
    }

    /// Direct child subgroup names in this group.
    pub fn subgroups(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (node_path, node) in &self.hierarchy.nodes {
            if let Some(child_name) = direct_child(&self.path, node_path)
                && matches!(node, ZarrNode::Group(_))
            {
                out.push(child_name.to_string());
            }
        }
        out
    }

    /// Sorted names of all direct child arrays (variables + coordinates) in this group.
    pub fn variable_names(&self) -> Vec<String> {
        self.arrays().into_keys().collect()
    }

    /// Look up a direct child array by name.
    pub fn array(&self, name: &str) -> Option<&'a ArrayMeta> {
        let full = self.child_prefix(name);
        self.hierarchy.array(&full)
    }

    /// Dimension names and sizes collected across all arrays in this group.
    pub fn dimensions(&self) -> BTreeMap<String, u64> {
        let mut dims = BTreeMap::new();
        for meta in self.arrays().into_values() {
            if let Some(names) = &meta.dimension_names {
                for (name_opt, &size) in names.iter().zip(&meta.shape) {
                    if let Some(name) = name_opt {
                        dims.entry(name.clone()).or_insert(size);
                    }
                }
            }
        }
        dims
    }

    /// Direct child arrays that are not coordinate arrays or 0-D CRS markers.
    pub fn data_variables(&self) -> Vec<String> {
        let dims = self.dimensions();
        let arrays = self.arrays();
        // Collect any auxiliary coordinate array names referenced via CF `attributes["coordinates"]`.
        let mut referenced_coords: std::collections::BTreeSet<String> =
            std::collections::BTreeSet::new();
        for meta in arrays.values() {
            if let Some(coords) = meta.attributes.get("coordinates").and_then(Value::as_str) {
                for tok in coords.split_whitespace() {
                    referenced_coords.insert(tok.to_string());
                }
            } else if let Some(arr) = meta.attributes.get("coordinates").and_then(Value::as_array) {
                for v in arr {
                    if let Some(tok) = v.as_str() {
                        referenced_coords.insert(tok.to_string());
                    }
                }
            }
        }
        let is_spatial_coord_attr = |name: &str, meta: &ArrayMeta| -> bool {
            let axis = meta.attributes.get("axis").and_then(Value::as_str);
            let std_name = meta.attributes.get("standard_name").and_then(Value::as_str);
            matches!(axis, Some("X" | "Y" | "Z" | "T"))
                || matches!(
                    std_name,
                    Some(
                        "latitude"
                            | "longitude"
                            | "projection_x_coordinate"
                            | "projection_y_coordinate"
                            | "grid_latitude"
                            | "grid_longitude"
                            | "time"
                    )
                )
                || (meta.rank() == 2
                    && matches!(
                        name,
                        "lat"
                            | "LAT"
                            | "latitude"
                            | "LATITUDE"
                            | "lon"
                            | "LON"
                            | "longitude"
                            | "LONGITUDE"
                            | "nav_lat"
                            | "nav_lon"
                    ))
        };
        let mut candidates = Vec::new();
        for (name, meta) in &arrays {
            let is_1d_coord = meta.rank() == 1 && dims.contains_key(name);
            let is_scalar_marker = meta.rank() == 0;
            if is_1d_coord
                || is_scalar_marker
                || referenced_coords.contains(name)
                || is_spatial_coord_attr(name, meta)
            {
                continue;
            }
            candidates.push(name.clone());
        }
        if !candidates.is_empty() {
            return candidates;
        }
        // Fallback if every rank>=1 array had coordinate-like attributes: preserve legacy rule.
        let mut out = Vec::new();
        for (name, meta) in arrays {
            let is_1d_coord = meta.rank() == 1 && dims.contains_key(&name);
            let is_scalar_marker = meta.rank() == 0;
            if !is_1d_coord && !is_scalar_marker {
                out.push(name);
            }
        }
        out
    }
}

/// Maximum number of discovered nodes during unconsolidated hierarchy discovery (#1687).
pub const MAX_HIERARCHY_NODES: usize = 4_096;
/// Maximum cumulative raw metadata bytes retained during unconsolidated hierarchy discovery (#1687).
pub const MAX_HIERARCHY_METADATA_BYTES: usize = 64 * 1024 * 1024;

async fn walk_root_group(
    store: &dyn ZarrStore,
    version: ZarrVersion,
    nodes: &mut BTreeMap<String, ZarrNode>,
) -> Result<BTreeSet<String>, ZarrError> {
    walk_group_bounded(
        store,
        version,
        "",
        nodes,
        MAX_HIERARCHY_NODES,
        MAX_HIERARCHY_METADATA_BYTES,
    )
    .await
}

async fn walk_group_bounded(
    store: &dyn ZarrStore,
    version: ZarrVersion,
    prefix: &str,
    nodes: &mut BTreeMap<String, ZarrNode>,
    max_nodes: usize,
    max_meta_bytes: usize,
) -> Result<BTreeSet<String>, ZarrError> {
    let mut unlistable_groups = BTreeSet::new();
    let mut stack = vec![prefix.to_string()];
    let mut meta_bytes = 0usize;

    let charge_bytes = |meta_bytes: &mut usize, added: usize| -> Result<(), ZarrError> {
        *meta_bytes = meta_bytes.saturating_add(added);
        if *meta_bytes > max_meta_bytes {
            return Err(ZarrError::CapExceeded {
                kind: "hierarchy metadata bytes",
                computed: *meta_bytes,
                cap: max_meta_bytes,
            });
        }
        Ok(())
    };

    while let Some(dir) = stack.pop() {
        let Some(children) = store.list_dir(&dir).await? else {
            unlistable_groups.insert(normalize_path(&dir));
            continue;
        };
        for child in children {
            let child_path = join_path(&dir, &child);
            match version {
                ZarrVersion::V3 => {
                    let meta_key = join_path(&child_path, "zarr.json");
                    let Some(raw) = store.get(&meta_key).await? else {
                        continue;
                    };
                    if nodes.len() >= max_nodes {
                        return Err(ZarrError::CapExceeded {
                            kind: "hierarchy nodes",
                            computed: nodes.len() + 1,
                            cap: max_nodes,
                        });
                    }
                    charge_bytes(&mut meta_bytes, raw.len())?;
                    let val: Value = serde_json::from_slice(&raw)?;
                    let nt = val
                        .get("node_type")
                        .and_then(Value::as_str)
                        .unwrap_or("group");
                    match nt {
                        "array" => {
                            let meta = ArrayMeta::from_v3_value_listed(&val)?;
                            nodes.insert(child_path, ZarrNode::Array(meta));
                        }
                        "group" => {
                            let attrs = val.get("attributes").map(object_map).unwrap_or_default();
                            nodes.insert(
                                child_path.clone(),
                                ZarrNode::Group(GroupMeta { attributes: attrs }),
                            );
                            stack.push(child_path);
                        }
                        other => {
                            return Err(ZarrError::BadField {
                                field: "node_type",
                                detail: format!(
                                    "unexpected v3 node_type {other:?} at {child_path:?}"
                                ),
                            });
                        }
                    }
                }
                ZarrVersion::V2 => {
                    let zarray_key = join_path(&child_path, ".zarray");
                    if let Some(raw) = store.get(&zarray_key).await? {
                        if nodes.len() >= max_nodes {
                            return Err(ZarrError::CapExceeded {
                                kind: "hierarchy nodes",
                                computed: nodes.len() + 1,
                                cap: max_nodes,
                            });
                        }
                        let zattrs_key = join_path(&child_path, ".zattrs");
                        let zattrs = store.get(&zattrs_key).await?;
                        let added = raw
                            .len()
                            .saturating_add(zattrs.as_ref().map_or(0, Vec::len));
                        charge_bytes(&mut meta_bytes, added)?;
                        let meta = ArrayMeta::from_v2_listed(&raw, zattrs.as_deref())?;
                        nodes.insert(child_path, ZarrNode::Array(meta));
                        continue;
                    }
                    let zgroup_key = join_path(&child_path, ".zgroup");
                    if let Some(raw) = store.get(&zgroup_key).await? {
                        if nodes.len() >= max_nodes {
                            return Err(ZarrError::CapExceeded {
                                kind: "hierarchy nodes",
                                computed: nodes.len() + 1,
                                cap: max_nodes,
                            });
                        }
                        let zattrs_key = join_path(&child_path, ".zattrs");
                        let zattrs = store.get(&zattrs_key).await?;
                        let added = raw
                            .len()
                            .saturating_add(zattrs.as_ref().map_or(0, Vec::len));
                        charge_bytes(&mut meta_bytes, added)?;
                        validate_v2_group(&raw)?;
                        let attrs = match zattrs {
                            Some(bytes) => object_map(&serde_json::from_slice::<Value>(&bytes)?),
                            None => BTreeMap::new(),
                        };
                        nodes.insert(
                            child_path.clone(),
                            ZarrNode::Group(GroupMeta { attributes: attrs }),
                        );
                        stack.push(child_path);
                    }
                }
            }
        }
    }
    Ok(unlistable_groups)
}

fn validate_v2_group(raw: &[u8]) -> Result<(), ZarrError> {
    let v: Value = serde_json::from_slice(raw)?;
    match v.get("zarr_format").and_then(Value::as_u64) {
        Some(2) | None => Ok(()),
        Some(other) => Err(ZarrError::UnsupportedVersion(other)),
    }
}

async fn fetch_v2_attrs(
    store: &dyn ZarrStore,
    prefix: &str,
) -> Result<BTreeMap<String, Value>, ZarrError> {
    let key = join_path(prefix, ".zattrs");
    match store.get(&key).await? {
        Some(bytes) => Ok(object_map(&serde_json::from_slice::<Value>(&bytes)?)),
        None => Ok(BTreeMap::new()),
    }
}

fn normalize_path(path: &str) -> String {
    path.trim_matches('/').to_string()
}

fn join_path(prefix: &str, child: &str) -> String {
    let p = prefix.trim_matches('/');
    let c = child.trim_matches('/');
    if p.is_empty() {
        c.to_string()
    } else if c.is_empty() {
        p.to_string()
    } else {
        format!("{p}/{c}")
    }
}

fn direct_child<'a>(parent: &str, candidate: &'a str) -> Option<&'a str> {
    if parent.is_empty() {
        if candidate.is_empty() || candidate.contains('/') {
            None
        } else {
            Some(candidate)
        }
    } else {
        let rest = candidate.strip_prefix(parent)?.strip_prefix('/')?;
        if rest.is_empty() || rest.contains('/') {
            None
        } else {
            Some(rest)
        }
    }
}

/// In-memory [`ZarrStore`] with GET and byte counters for deterministic unit tests.
#[derive(Debug, Default)]
pub struct MemoryStore {
    entries: BTreeMap<String, Vec<u8>>,
    get_count: AtomicUsize,
    hit_count: AtomicUsize,
    range_count: AtomicUsize,
    bytes_read: AtomicUsize,
}

impl MemoryStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, key: impl Into<String>, value: impl Into<Vec<u8>>) {
        let k = normalize_path(&key.into());
        self.entries.insert(k, value.into());
    }

    /// Total number of `get()` calls issued so far (including misses).
    pub fn get_count(&self) -> usize {
        self.get_count.load(Ordering::Relaxed)
    }

    /// Number of `get()` calls that found a key.
    pub fn hit_count(&self) -> usize {
        self.hit_count.load(Ordering::Relaxed)
    }

    /// Total number of `get_range()` calls issued so far.
    pub fn range_count(&self) -> usize {
        self.range_count.load(Ordering::Relaxed)
    }

    /// Total bytes transferred across `get()` and `get_range()`.
    pub fn bytes_read(&self) -> usize {
        self.bytes_read.load(Ordering::Relaxed)
    }
}

impl ZarrStore for MemoryStore {
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let norm = normalize_path(key);
        self.get_count.fetch_add(1, Ordering::Relaxed);
        let found = self.entries.get(&norm).cloned();
        if let Some(ref b) = found {
            self.hit_count.fetch_add(1, Ordering::Relaxed);
            self.bytes_read.fetch_add(b.len(), Ordering::Relaxed);
        }
        Box::pin(async move { Ok(found) })
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let norm = normalize_path(key);
        self.range_count.fetch_add(1, Ordering::Relaxed);
        let res = match self.entries.get(&norm) {
            None => Ok(None),
            Some(all) => {
                let s = usize::try_from(start).unwrap_or(all.len());
                let e = usize::try_from(end).unwrap_or(all.len());
                if s > e || e > all.len() {
                    Err(ZarrError::Io {
                        key: norm,
                        message: format!(
                            "range {start}..{end} out of bounds for len {}",
                            all.len()
                        ),
                    })
                } else {
                    self.bytes_read.fetch_add(e - s, Ordering::Relaxed);
                    Ok(Some(all[s..e].to_vec()))
                }
            }
        };
        Box::pin(async move { res })
    }

    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        let norm = normalize_path(key);
        let sz = self.entries.get(&norm).map(|v| v.len() as u64);
        Box::pin(async move { Ok(sz) })
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        let norm = normalize_path(prefix);
        let mut children = BTreeSet::new();
        for key in self.entries.keys() {
            let rest = if norm.is_empty() {
                key.as_str()
            } else if let Some(r) = key.strip_prefix(&norm).and_then(|s| s.strip_prefix('/')) {
                r
            } else {
                continue;
            };
            // Only collect subdirectories (keys with a `/` beneath `prefix`).
            if let Some((first, _)) = rest.split_once('/')
                && !first.is_empty()
            {
                children.insert(first.to_string());
            }
        }
        let list: Vec<String> = children.into_iter().collect();
        Box::pin(async move { Ok(Some(list)) })
    }

    fn list_prefix_objects<'a>(
        &'a self,
        prefix: &'a str,
        max_keys: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        let norm = normalize_path(prefix);
        let capped = max_keys.clamp(1, 1000);
        let mut out = BTreeSet::new();
        for key in self.entries.keys() {
            let rest = if norm.is_empty() {
                key.as_str()
            } else if let Some(r) = key.strip_prefix(&norm).and_then(|s| s.strip_prefix('/')) {
                r
            } else if prefix.ends_with('/') {
                continue;
            } else if let Some(r) = key.strip_prefix(&norm) {
                r
            } else {
                continue;
            };
            if !rest.is_empty() {
                out.insert(rest.to_string());
            }
        }
        let list: Vec<String> = out.into_iter().take(capped).collect();
        Box::pin(async move { Ok(Some(list)) })
    }
}

/// Local filesystem [`ZarrStore`] rooted at a directory.
/// With `native-io` inside Tokio, filesystem calls use its blocking pool.
/// Otherwise they run inline on the thread polling the future.
#[derive(Debug, Clone)]
pub struct FsStore {
    root: PathBuf,
}

impl FsStore {
    pub fn new(root: impl AsRef<Path>) -> Self {
        Self {
            root: root.as_ref().to_path_buf(),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Validate and resolve a store-relative key under `self.root`, rejecting any path
    /// traversal (`..` segments), leading `/`, Windows drive prefixes, backslashes `\`, or
    /// NUL bytes so a planted `.zmetadata` or Kerchunk key can never escape `self.root`.
    fn resolve_key(&self, key: &str) -> Result<(String, PathBuf), ZarrError> {
        if key.contains('\0')
            || key.contains('\\')
            || key.starts_with('/')
            || (key.len() >= 2
                && key.as_bytes()[0].is_ascii_alphabetic()
                && key.as_bytes()[1] == b':')
        {
            return Err(ZarrError::Forbidden(key.to_string()));
        }
        let trimmed = key.trim_end_matches('/');
        if trimmed.split('/').any(|seg| seg == "..") {
            return Err(ZarrError::Forbidden(key.to_string()));
        }
        let mut rel = PathBuf::new();
        for comp in Path::new(trimmed).components() {
            match comp {
                std::path::Component::Normal(c) => rel.push(c),
                std::path::Component::CurDir => {}
                std::path::Component::ParentDir
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_) => {
                    return Err(ZarrError::Forbidden(key.to_string()));
                }
            }
        }
        let path = if rel.as_os_str().is_empty() {
            self.root.clone()
        } else {
            self.root.join(&rel)
        };
        Ok((trimmed.to_string(), path))
    }
}

async fn run_fs_blocking<T, F>(key: String, f: F) -> Result<T, ZarrError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, ZarrError> + Send + 'static,
{
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return f();
        };
        handle.spawn_blocking(f).await.map_err(|e| ZarrError::Io {
            key,
            message: format!("blocking filesystem task failed: {e}"),
        })?
    }
    #[cfg(not(all(feature = "native-io", not(target_arch = "wasm32"))))]
    {
        let _ = key;
        f()
    }
}

fn fs_meta_validator(m: &std::fs::Metadata) -> String {
    cogzilla_rt::LocalFileIdentity::from_metadata(m).to_zarr_validator()
}

fn verify_fs_revision(file: &std::fs::File, key: &str, expected: &str) -> Result<(), ZarrError> {
    let after = file.metadata().map_err(|e| fs_io_err(key, e))?;
    if fs_meta_validator(&after) != expected {
        return Err(ZarrError::SourceChanged { key: key.into() });
    }
    Ok(())
}

fn fs_io_err(key: &str, e: std::io::Error) -> ZarrError {
    ZarrError::Io {
        key: key.to_string(),
        message: e.to_string(),
    }
}

fn validate_fs_len(key: &str, len: u64, cap: usize) -> Result<usize, ZarrError> {
    if len > cap as u64 {
        return Err(ZarrError::ChunkTooLarge {
            chunk_key: key.to_string(),
            bytes: usize::try_from(len).unwrap_or(usize::MAX),
            cap,
        });
    }
    usize::try_from(len).map_err(|_| ZarrError::ChunkTooLarge {
        chunk_key: key.to_string(),
        bytes: usize::MAX,
        cap,
    })
}

fn open_fs_optional(path: &Path, key: &str) -> Result<Option<std::fs::File>, ZarrError> {
    match std::fs::File::open(path) {
        Ok(f) => Ok(Some(f)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(fs_io_err(key, e)),
    }
}

fn read_fs_exact_at(
    f: &mut std::fs::File,
    key: &str,
    start: u64,
    len: usize,
) -> Result<Vec<u8>, ZarrError> {
    use std::io::{Read, Seek, SeekFrom};
    f.seek(SeekFrom::Start(start))
        .map_err(|e| fs_io_err(key, e))?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| ZarrError::ChunkTooLarge {
            chunk_key: key.to_string(),
            bytes: len,
            cap: MAX_DECODED_CHUNK_BYTES,
        })?;
    buf.resize(len, 0);
    f.read_exact(&mut buf).map_err(|e| fs_io_err(key, e))?;
    Ok(buf)
}

fn read_fs_whole_capped(
    f: std::fs::File,
    key: &str,
    max_bytes: usize,
) -> Result<Vec<u8>, ZarrError> {
    use std::io::Read;
    let meta = f.metadata().map_err(|e| fs_io_err(key, e))?;
    let init_cap = validate_fs_len(key, meta.len(), max_bytes)?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(init_cap)
        .map_err(|_| ZarrError::ChunkTooLarge {
            chunk_key: key.to_string(),
            bytes: init_cap,
            cap: max_bytes,
        })?;
    f.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| fs_io_err(key, e))?;
    if buf.len() > max_bytes {
        return Err(ZarrError::ChunkTooLarge {
            chunk_key: key.to_string(),
            bytes: buf.len(),
            cap: max_bytes,
        });
    }
    Ok(buf)
}

fn validate_fs_range_bounds(key: &str, start: u64, end: u64) -> Result<usize, ZarrError> {
    if start > end {
        return Err(ZarrError::Io {
            key: key.to_string(),
            message: format!("invalid byte range {start}..{end}"),
        });
    }
    validate_fs_len(key, end - start, MAX_DECODED_CHUNK_BYTES)
}

impl FsStore {
    fn resolve_external_path(&self, uri: &str) -> Result<PathBuf, ZarrError> {
        self.check_external_uri(uri)?;
        let p = Path::new(crate::store::local_path_from_uri(uri)?);
        Ok(if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.root.join(p)
        })
    }

    fn read_key_range_inner<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
        with_validator: bool,
        expected_validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Option<crate::store::RangeWithValidator>, ZarrError>> {
        let resolved = self.resolve_key(key);
        let expected = expected_validator.map(str::to_string);
        Box::pin(async move {
            let (norm, path) = resolved?;
            let len = validate_fs_range_bounds(&norm, start, end)?;
            run_fs_blocking(norm.clone(), move || {
                let Some(mut f) = open_fs_optional(&path, &norm)? else {
                    return Ok(None);
                };
                let val = if with_validator || expected.is_some() {
                    let meta = f.metadata().map_err(|e| fs_io_err(&norm, e))?;
                    let v = fs_meta_validator(&meta);
                    if let Some(ref exp) = expected
                        && &v != exp
                    {
                        return Err(ZarrError::SourceChanged { key: norm });
                    }
                    Some(v)
                } else {
                    None
                };
                let buf = read_fs_exact_at(&mut f, &norm, start, len)?;
                if let Some(stamp) = &val {
                    verify_fs_revision(&f, &norm, stamp)?;
                }
                Ok(Some((buf, val)))
            })
            .await
        })
    }
}

impl ZarrStore for FsStore {
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let resolved = self.resolve_key(key);
        Box::pin(async move {
            let (norm, path) = resolved?;
            run_fs_blocking(norm.clone(), move || {
                let Some(f) = open_fs_optional(&path, &norm)? else {
                    return Ok(None);
                };
                read_fs_whole_capped(f, &norm, MAX_DECODED_CHUNK_BYTES).map(Some)
            })
            .await
        })
    }

    fn get_with_validator<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<crate::store::RangeWithValidator>, ZarrError>> {
        let resolved = self.resolve_key(key);
        Box::pin(async move {
            let (norm, path) = resolved?;
            run_fs_blocking(norm.clone(), move || {
                let Some(mut f) = open_fs_optional(&path, &norm)? else {
                    return Ok(None);
                };
                let meta = f.metadata().map_err(|e| fs_io_err(&norm, e))?;
                let stamp = fs_meta_validator(&meta);
                let len = validate_fs_len(&norm, meta.len(), MAX_DECODED_CHUNK_BYTES)?;
                let bytes = read_fs_exact_at(&mut f, &norm, 0, len)?;
                verify_fs_revision(&f, &norm, &stamp)?;
                Ok(Some((bytes, Some(stamp))))
            })
            .await
        })
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let fut = self.read_key_range_inner(key, start, end, false, None);
        Box::pin(async move { Ok(fut.await?.map(|(buf, _)| buf)) })
    }

    fn get_range_with_validator<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<crate::store::RangeWithValidator>, ZarrError>> {
        self.read_key_range_inner(key, start, end, true, None)
    }

    fn get_range_validated<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let fut = self.read_key_range_inner(key, start, end, false, validator);
        Box::pin(async move { Ok(fut.await?.map(|(buf, _)| buf)) })
    }

    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<crate::store::SuffixWithSizeAndValidator>, ZarrError>> {
        let resolved = self.resolve_key(key);
        Box::pin(async move {
            let (norm, path) = resolved?;
            run_fs_blocking(norm.clone(), move || {
                let Some(mut f) = open_fs_optional(&path, &norm)? else {
                    return Ok(None);
                };
                let meta = f.metadata().map_err(|e| fs_io_err(&norm, e))?;
                let total_size = meta.len();
                let val = fs_meta_validator(&meta);
                let n = suffix_bytes.min(total_size);
                let len = validate_fs_len(&norm, n, MAX_DECODED_CHUNK_BYTES)?;
                let buf = read_fs_exact_at(&mut f, &norm, total_size - n, len)?;
                verify_fs_revision(&f, &norm, &val)?;
                Ok(Some((buf, total_size, Some(val))))
            })
            .await
        })
    }

    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        let resolved = self.resolve_key(key);
        Box::pin(async move {
            let (norm, path) = resolved?;
            run_fs_blocking(norm.clone(), move || match std::fs::metadata(&path) {
                Ok(m) => Ok(Some(m.len())),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(ZarrError::Io {
                    key: norm,
                    message: e.to_string(),
                }),
            })
            .await
        })
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        let resolved = self.resolve_key(prefix);
        Box::pin(async move {
            let (norm, dir) = resolved?;
            run_fs_blocking(norm.clone(), move || {
                let entries = match std::fs::read_dir(&dir) {
                    Ok(rd) => rd,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        return Ok(Some(Vec::new()));
                    }
                    Err(e) => {
                        return Err(ZarrError::Io {
                            key: norm,
                            message: e.to_string(),
                        });
                    }
                };
                let mut dirs = Vec::new();
                for entry in entries {
                    let entry = entry.map_err(|e| ZarrError::Io {
                        key: norm.clone(),
                        message: e.to_string(),
                    })?;
                    if entry.file_type().map(|t| t.is_dir()).unwrap_or(false)
                        && let Some(name) = entry.file_name().to_str()
                    {
                        dirs.push(name.to_string());
                    }
                }
                dirs.sort();
                Ok(Some(dirs))
            })
            .await
        })
    }

    fn list_prefix_objects<'a>(
        &'a self,
        prefix: &'a str,
        max_keys: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        let ends_slash = prefix.ends_with('/') || prefix.is_empty();
        let resolved = self.resolve_key(prefix);
        let capped = max_keys.clamp(1, 1000);
        let root = self.root.clone();
        Box::pin(async move {
            let (norm, dir) = resolved?;
            run_fs_blocking(norm.clone(), move || {
                let (search_dir, name_prefix) = if ends_slash || dir.is_dir() {
                    (dir.clone(), String::new())
                } else {
                    let parent = dir.parent().unwrap_or(&root).to_path_buf();
                    let stem = dir
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_string();
                    (parent, stem)
                };
                let entries = match std::fs::read_dir(&search_dir) {
                    Ok(r) => r,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        return Ok(Some(Vec::new()));
                    }
                    Err(e) => {
                        return Err(ZarrError::Io {
                            key: norm,
                            message: e.to_string(),
                        });
                    }
                };
                let mut out = Vec::new();
                for entry in entries {
                    let entry = entry.map_err(|e| ZarrError::Io {
                        key: norm.clone(),
                        message: e.to_string(),
                    })?;
                    if let Some(name) = entry.file_name().to_str()
                        && (name_prefix.is_empty() || name.starts_with(&name_prefix))
                    {
                        let rel = name.strip_prefix(&name_prefix).unwrap_or(name);
                        if !rel.is_empty() {
                            out.push(rel.to_string());
                        }
                    }
                }
                out.sort();
                out.dedup();
                out.truncate(capped);
                Ok(Some(out))
            })
            .await
        })
    }

    fn get_external_with_validator<'a>(
        &'a self,
        uri: &'a str,
        request: crate::store::ExternalRead,
    ) -> BoxFuture<'a, Result<Option<crate::store::ExternalResponse>, ZarrError>> {
        use crate::store::{ExternalRead, ExternalResponse};
        Box::pin(async move {
            let path = self.resolve_external_path(uri)?;
            let key = uri.to_string();
            run_fs_blocking(key.clone(), move || {
                let mut file = std::fs::File::open(path).map_err(|e| fs_io_err(&key, e))?;
                let meta = file.metadata().map_err(|e| fs_io_err(&key, e))?;
                let total = meta.len();
                let (start, len) = match request {
                    ExternalRead::Whole { max_bytes } => {
                        (0, validate_fs_len(&key, total, max_bytes)?)
                    }
                    ExternalRead::Range { offset, len } => {
                        let end = crate::store::checked_range_end(&key, offset, len)?;
                        (offset, validate_fs_range_bounds(&key, offset, end)?)
                    }
                    ExternalRead::Suffix(n) => (
                        total.saturating_sub(n),
                        validate_fs_len(&key, n.min(total), MAX_DECODED_CHUNK_BYTES)?,
                    ),
                };
                let bytes = read_fs_exact_at(&mut file, &key, start, len)?;
                let stamp = fs_meta_validator(&meta);
                verify_fs_revision(&file, &key, &stamp)?;
                Ok(Some(ExternalResponse {
                    bytes,
                    total_size: Some(total),
                    validator: Some(stamp),
                    last_modified_secs: meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map(|d| d.as_secs()),
                }))
            })
            .await
        })
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        Box::pin(async move {
            let path = self.resolve_external_path(uri)?;
            let mut validated = Vec::new();
            validated
                .try_reserve_exact(ranges.len())
                .map_err(|_| ZarrError::CapExceeded {
                    kind: "external range count",
                    computed: ranges.len(),
                    cap: MAX_DECODED_CHUNK_BYTES,
                })?;
            for &(offset, len) in ranges {
                let len_usize = validate_fs_len(uri, len, MAX_DECODED_CHUNK_BYTES)?;
                if offset.checked_add(len).is_none() {
                    return Err(ZarrError::Io {
                        key: uri.to_string(),
                        message: format!("external byte range {offset}+{len} overflows u64"),
                    });
                }
                validated.push((offset, len_usize));
            }
            let uri_owned = uri.to_string();
            run_fs_blocking(uri_owned.clone(), move || {
                let mut f = std::fs::File::open(&path).map_err(|e| fs_io_err(&uri_owned, e))?;
                let mut out = Vec::with_capacity(validated.len());
                for (offset, len_usize) in validated {
                    out.push(Some(read_fs_exact_at(
                        &mut f, &uri_owned, offset, len_usize,
                    )?));
                }
                Ok(out)
            })
            .await
        })
    }

    fn get_external_suffix_with_size<'a>(
        &'a self,
        uri: &'a str,
        n: u64,
    ) -> BoxFuture<'a, Result<Option<crate::store::SuffixWithSize>, ZarrError>> {
        Box::pin(async move {
            let path = self.resolve_external_path(uri)?;
            let key = uri.to_owned();
            run_fs_blocking(key.clone(), move || {
                let Some(mut f) = open_fs_optional(&path, &key)? else {
                    return Ok(None);
                };
                let total = f.metadata().map_err(|e| fs_io_err(&key, e))?.len();
                let len = validate_fs_len(&key, n.min(total), MAX_DECODED_CHUNK_BYTES)?;
                Ok(Some((
                    read_fs_exact_at(&mut f, &key, total.saturating_sub(n), len)?,
                    total,
                )))
            })
            .await
        })
    }

    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async move {
            let path = self.resolve_external_path(uri)?;
            let uri_owned = uri.to_string();
            run_fs_blocking(uri_owned.clone(), move || {
                let f = std::fs::File::open(&path).map_err(|e| fs_io_err(&uri_owned, e))?;
                read_fs_whole_capped(f, &uri_owned, max_bytes).map(Some)
            })
            .await
        })
    }
}

#[cfg(test)]
mod tests;
