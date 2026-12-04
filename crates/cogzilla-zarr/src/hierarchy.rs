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
            let root_val: Value = serde_json::from_slice(&raw)?;
            return Self::open_v3(store, &root_val).await;
        }

        // 2. Try v2 `.zmetadata` (consolidated)
        if let Some(raw) = store.get(".zmetadata").await? {
            let cons_val: Value = serde_json::from_slice(&raw)?;
            let hierarchy = Self::parse_v2_consolidated(&cons_val)?;
            tracing::debug!(
                nodes = hierarchy.nodes.len(),
                "opened Zarr v2 hierarchy via consolidated .zmetadata"
            );
            return Ok(hierarchy);
        }

        // 3. Try v2 `.zgroup` (unconsolidated group)
        if let Some(raw) = store.get(".zgroup").await? {
            validate_v2_group(&raw)?;
            let attrs = fetch_v2_attrs(store, "").await?;
            let mut nodes = BTreeMap::new();
            nodes.insert(String::new(), ZarrNode::Group(GroupMeta { attributes: attrs }));
            let unlistable_groups = walk_v2_group(store, "", &mut nodes).await?;
            let open_mode = if unlistable_groups.is_empty() {
                OpenMode::V2Walked
            } else {
                OpenMode::V2Unlistable
            };
            tracing::debug!(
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
            tracing::debug!("opened Zarr v2 root array");
            return Ok(ZarrHierarchy {
                version: ZarrVersion::V2,
                open_mode: OpenMode::V2RootArray,
                nodes,
                unlistable_groups: BTreeSet::new(),
            });
        }

        Err(ZarrError::NotAZarrStore {
            searched: "zarr.json, .zmetadata, .zgroup, .zarray",
        })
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
            tracing::debug!("opened Zarr v3 root array");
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

        let root_attrs = root_val.get("attributes").map(object_map).unwrap_or_default();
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
            tracing::debug!(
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
        let unlistable_groups = walk_v3_group(store, "", &mut nodes).await?;
        let open_mode = if unlistable_groups.is_empty() {
            OpenMode::V3Walked
        } else {
            OpenMode::V3Unlistable
        };
        tracing::debug!(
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
            let attributes = zattrs.get(&path).copied().map(object_map).unwrap_or_default();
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
                    self.nodes
                        .insert(group_norm.clone(), ZarrNode::Group(GroupMeta { attributes: attrs }));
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
                    self.nodes
                        .insert(group_norm.clone(), ZarrNode::Group(GroupMeta { attributes: attrs }));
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
        if let Some(gm_str) = var_meta.attributes.get("grid_mapping").and_then(Value::as_str) {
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
        let max_siblings = MAX_PROBE_SIBLINGS.min(
            MAX_HIERARCHY_NODES.saturating_sub(self.nodes.len().saturating_add(1)),
        );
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

        tracing::debug!(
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
        && !name.chars().any(|c| {
            matches!(c, '/' | '\\' | '?' | '#' | '%') || c.is_control()
        })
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
            let bytes = raw.len().saturating_add(zattrs.as_ref().map_or(0, Vec::len));
            Ok(Some((ArrayMeta::from_v2_listed(&raw, zattrs.as_deref())?, bytes)))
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
                        "lat" | "LAT" | "latitude" | "LATITUDE" | "lon" | "LON" | "longitude"
                            | "LONGITUDE" | "nav_lat" | "nav_lon"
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

async fn walk_v3_group(
    store: &dyn ZarrStore,
    prefix: &str,
    nodes: &mut BTreeMap<String, ZarrNode>,
) -> Result<BTreeSet<String>, ZarrError> {
    walk_group_bounded(
        store,
        ZarrVersion::V3,
        prefix,
        nodes,
        MAX_HIERARCHY_NODES,
        MAX_HIERARCHY_METADATA_BYTES,
    )
    .await
}

async fn walk_v2_group(
    store: &dyn ZarrStore,
    prefix: &str,
    nodes: &mut BTreeMap<String, ZarrNode>,
) -> Result<BTreeSet<String>, ZarrError> {
    walk_group_bounded(
        store,
        ZarrVersion::V2,
        prefix,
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
                        message: format!("range {start}..{end} out of bounds for len {}", all.len()),
                    })
                } else {
                    self.bytes_read.fetch_add(e - s, Ordering::Relaxed);
                    Ok(Some(all[s..e].to_vec()))
                }
            }
        };
        Box::pin(async move { res })
    }

    fn get_shard_index_tail<'a>(
        &'a self,
        key: &'a str,
        index_bytes: u64,
        _demanded_chunks: usize,
        _total_inner_chunks: usize,
        _uncompressed_shard_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<crate::store::ShardIndexTail>, ZarrError>> {
        Box::pin(async move {
            let Some((raw, total_size, validator)) = self
                .get_suffix_with_size_and_validator(key, index_bytes)
                .await?
            else {
                return Ok(None);
            };
            let start = total_size.saturating_sub(raw.len() as u64);
            Ok(Some(crate::store::ShardIndexTail {
                raw,
                start,
                total_size,
                validator,
            }))
        })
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
        tokio::task::spawn_blocking(f)
            .await
            .map_err(|e| ZarrError::Io {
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
    cogzilla_raster::LocalFileIdentity::from_metadata(m).to_zarr_validator()
}

impl ZarrStore for FsStore {
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        use std::io::Read;
        let resolved = self.resolve_key(key);
        Box::pin(async move {
            let (norm, path) = resolved?;
            run_fs_blocking(norm.clone(), move || {
                let f = match std::fs::File::open(&path) {
                    Ok(f) => f,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                    Err(e) => {
                        return Err(ZarrError::Io {
                            key: norm,
                            message: e.to_string(),
                        });
                    }
                };
                let meta = f.metadata().map_err(|e| ZarrError::Io {
                    key: norm.clone(),
                    message: e.to_string(),
                })?;
                if meta.len() > MAX_DECODED_CHUNK_BYTES as u64 {
                    return Err(ZarrError::ChunkTooLarge {
                        chunk_key: norm,
                        bytes: usize::try_from(meta.len()).unwrap_or(usize::MAX),
                        cap: MAX_DECODED_CHUNK_BYTES,
                    });
                }
                let init_cap = usize::try_from(meta.len()).unwrap_or(0);
                let mut buf = Vec::new();
                buf.try_reserve_exact(init_cap)
                    .map_err(|_| ZarrError::ChunkTooLarge {
                        chunk_key: norm.clone(),
                        bytes: init_cap,
                        cap: MAX_DECODED_CHUNK_BYTES,
                    })?;
                f.take((MAX_DECODED_CHUNK_BYTES as u64).saturating_add(1))
                    .read_to_end(&mut buf)
                    .map_err(|e| ZarrError::Io {
                        key: norm.clone(),
                        message: e.to_string(),
                    })?;
                if buf.len() > MAX_DECODED_CHUNK_BYTES {
                    return Err(ZarrError::ChunkTooLarge {
                        chunk_key: norm,
                        bytes: buf.len(),
                        cap: MAX_DECODED_CHUNK_BYTES,
                    });
                }
                Ok(Some(buf))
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
        use std::io::{Read, Seek, SeekFrom};
        let resolved = self.resolve_key(key);
        Box::pin(async move {
            let (norm, path) = resolved?;
            if start > end {
                return Err(ZarrError::Io {
                    key: norm,
                    message: format!("invalid byte range {start}..{end}"),
                });
            }
            let range_len = end - start;
            if range_len > MAX_DECODED_CHUNK_BYTES as u64 {
                return Err(ZarrError::ChunkTooLarge {
                    chunk_key: norm,
                    bytes: usize::try_from(range_len).unwrap_or(usize::MAX),
                    cap: MAX_DECODED_CHUNK_BYTES,
                });
            }
            let len = usize::try_from(range_len).map_err(|_| ZarrError::ChunkTooLarge {
                chunk_key: norm.clone(),
                bytes: usize::MAX,
                cap: MAX_DECODED_CHUNK_BYTES,
            })?;
            run_fs_blocking(norm.clone(), move || {
                let mut f = match std::fs::File::open(&path) {
                    Ok(f) => f,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                    Err(e) => {
                        return Err(ZarrError::Io {
                            key: norm,
                            message: e.to_string(),
                        });
                    }
                };
                f.seek(SeekFrom::Start(start)).map_err(|e| ZarrError::Io {
                    key: norm.clone(),
                    message: e.to_string(),
                })?;
                let mut buf = Vec::new();
                buf.try_reserve_exact(len)
                    .map_err(|_| ZarrError::ChunkTooLarge {
                        chunk_key: norm.clone(),
                        bytes: len,
                        cap: MAX_DECODED_CHUNK_BYTES,
                    })?;
                buf.resize(len, 0);
                f.read_exact(&mut buf).map_err(|e| ZarrError::Io {
                    key: norm,
                    message: e.to_string(),
                })?;
                Ok(Some(buf))
            })
            .await
        })
    }

    fn get_range_with_validator<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<crate::store::RangeWithValidator>, ZarrError>> {
        use std::io::{Read, Seek, SeekFrom};
        let resolved = self.resolve_key(key);
        Box::pin(async move {
            let (norm, path) = resolved?;
            if start > end {
                return Err(ZarrError::Io {
                    key: norm,
                    message: format!("invalid byte range {start}..{end}"),
                });
            }
            let range_len = end - start;
            if range_len > MAX_DECODED_CHUNK_BYTES as u64 {
                return Err(ZarrError::ChunkTooLarge {
                    chunk_key: norm,
                    bytes: usize::try_from(range_len).unwrap_or(usize::MAX),
                    cap: MAX_DECODED_CHUNK_BYTES,
                });
            }
            let len = usize::try_from(range_len).map_err(|_| ZarrError::ChunkTooLarge {
                chunk_key: norm.clone(),
                bytes: usize::MAX,
                cap: MAX_DECODED_CHUNK_BYTES,
            })?;
            run_fs_blocking(norm.clone(), move || {
                let mut f = match std::fs::File::open(&path) {
                    Ok(f) => f,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                    Err(e) => {
                        return Err(ZarrError::Io {
                            key: norm,
                            message: e.to_string(),
                        });
                    }
                };
                let meta = f.metadata().map_err(|e| ZarrError::Io {
                    key: norm.clone(),
                    message: e.to_string(),
                })?;
                let val = fs_meta_validator(&meta);
                f.seek(SeekFrom::Start(start)).map_err(|e| ZarrError::Io {
                    key: norm.clone(),
                    message: e.to_string(),
                })?;
                let mut buf = Vec::new();
                buf.try_reserve_exact(len)
                    .map_err(|_| ZarrError::ChunkTooLarge {
                        chunk_key: norm.clone(),
                        bytes: len,
                        cap: MAX_DECODED_CHUNK_BYTES,
                    })?;
                buf.resize(len, 0);
                f.read_exact(&mut buf).map_err(|e| ZarrError::Io {
                    key: norm,
                    message: e.to_string(),
                })?;
                Ok(Some((buf, Some(val))))
            })
            .await
        })
    }

    fn get_range_validated<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let Some(expected) = validator else {
            return self.get_range(key, start, end);
        };
        use std::io::{Read, Seek, SeekFrom};
        let resolved = self.resolve_key(key);
        let expected = expected.to_string();
        Box::pin(async move {
            let (norm, path) = resolved?;
            if start > end {
                return Err(ZarrError::Io {
                    key: norm,
                    message: format!("invalid byte range {start}..{end}"),
                });
            }
            let range_len = end - start;
            if range_len > MAX_DECODED_CHUNK_BYTES as u64 {
                return Err(ZarrError::ChunkTooLarge {
                    chunk_key: norm,
                    bytes: usize::try_from(range_len).unwrap_or(usize::MAX),
                    cap: MAX_DECODED_CHUNK_BYTES,
                });
            }
            let len = usize::try_from(range_len).map_err(|_| ZarrError::ChunkTooLarge {
                chunk_key: norm.clone(),
                bytes: usize::MAX,
                cap: MAX_DECODED_CHUNK_BYTES,
            })?;
            run_fs_blocking(norm.clone(), move || {
                let mut f = match std::fs::File::open(&path) {
                    Ok(f) => f,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                    Err(e) => {
                        return Err(ZarrError::Io {
                            key: norm,
                            message: e.to_string(),
                        });
                    }
                };
                let meta = f.metadata().map_err(|e| ZarrError::Io {
                    key: norm.clone(),
                    message: e.to_string(),
                })?;
                if fs_meta_validator(&meta) != expected {
                    return Err(ZarrError::SourceChanged { key: norm });
                }
                f.seek(SeekFrom::Start(start)).map_err(|e| ZarrError::Io {
                    key: norm.clone(),
                    message: e.to_string(),
                })?;
                let mut buf = Vec::new();
                buf.try_reserve_exact(len)
                    .map_err(|_| ZarrError::ChunkTooLarge {
                        chunk_key: norm.clone(),
                        bytes: len,
                        cap: MAX_DECODED_CHUNK_BYTES,
                    })?;
                buf.resize(len, 0);
                f.read_exact(&mut buf).map_err(|e| ZarrError::Io {
                    key: norm.clone(),
                    message: e.to_string(),
                })?;
                if let Ok(post_meta) = f.metadata()
                    && fs_meta_validator(&post_meta) != expected
                {
                    return Err(ZarrError::SourceChanged { key: norm });
                }
                Ok(Some(buf))
            })
            .await
        })
    }

    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<crate::store::SuffixWithSizeAndValidator>, ZarrError>> {
        use std::io::{Read, Seek, SeekFrom};
        let resolved = self.resolve_key(key);
        Box::pin(async move {
            let (norm, path) = resolved?;
            run_fs_blocking(norm.clone(), move || {
                let mut f = match std::fs::File::open(&path) {
                    Ok(f) => f,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                    Err(e) => {
                        return Err(ZarrError::Io {
                            key: norm,
                            message: e.to_string(),
                        });
                    }
                };
                let meta = f.metadata().map_err(|e| ZarrError::Io {
                    key: norm.clone(),
                    message: e.to_string(),
                })?;
                let total_size = meta.len();
                let val = fs_meta_validator(&meta);
                let n = suffix_bytes.min(total_size);
                if n > MAX_DECODED_CHUNK_BYTES as u64 {
                    return Err(ZarrError::ChunkTooLarge {
                        chunk_key: norm,
                        bytes: usize::try_from(n).unwrap_or(usize::MAX),
                        cap: MAX_DECODED_CHUNK_BYTES,
                    });
                }
                let len = usize::try_from(n).map_err(|_| ZarrError::ChunkTooLarge {
                    chunk_key: norm.clone(),
                    bytes: usize::MAX,
                    cap: MAX_DECODED_CHUNK_BYTES,
                })?;
                let start = total_size - n;
                f.seek(SeekFrom::Start(start)).map_err(|e| ZarrError::Io {
                    key: norm.clone(),
                    message: e.to_string(),
                })?;
                let mut buf = Vec::new();
                buf.try_reserve_exact(len)
                    .map_err(|_| ZarrError::ChunkTooLarge {
                        chunk_key: norm.clone(),
                        bytes: len,
                        cap: MAX_DECODED_CHUNK_BYTES,
                    })?;
                buf.resize(len, 0);
                f.read_exact(&mut buf).map_err(|e| ZarrError::Io {
                    key: norm,
                    message: e.to_string(),
                })?;
                Ok(Some((buf, total_size, Some(val))))
            })
            .await
        })
    }

    fn get_shard_index_tail<'a>(
        &'a self,
        key: &'a str,
        index_bytes: u64,
        _demanded_chunks: usize,
        _total_inner_chunks: usize,
        _uncompressed_shard_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<crate::store::ShardIndexTail>, ZarrError>> {
        Box::pin(async move {
            let Some((raw, total_size, validator)) = self
                .get_suffix_with_size_and_validator(key, index_bytes)
                .await?
            else {
                return Ok(None);
            };
            let start = total_size.saturating_sub(raw.len() as u64);
            Ok(Some(crate::store::ShardIndexTail {
                raw,
                start,
                total_size,
                validator,
            }))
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

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        use std::io::{Read, Seek, SeekFrom};
        Box::pin(async move {
            self.check_external_uri(uri)?;
            for &(offset, len) in ranges {
                if len > MAX_DECODED_CHUNK_BYTES as u64 {
                    return Err(ZarrError::ChunkTooLarge {
                        chunk_key: uri.to_string(),
                        bytes: usize::try_from(len).unwrap_or(usize::MAX),
                        cap: MAX_DECODED_CHUNK_BYTES,
                    });
                }
                if offset.checked_add(len).is_none() {
                    return Err(ZarrError::Io {
                        key: uri.to_string(),
                        message: format!("external byte range {offset}+{len} overflows u64"),
                    });
                }
            }
            let raw = crate::store::local_path_from_uri(uri)?;
            let p = Path::new(raw);
            let path = if p.is_absolute() {
                p.to_path_buf()
            } else {
                self.root.join(p)
            };
            let uri_owned = uri.to_string();
            let ranges_owned = ranges.to_vec();
            run_fs_blocking(uri_owned.clone(), move || {
                let mut f = match std::fs::File::open(&path) {
                    Ok(f) => f,
                    Err(e) => {
                        return Err(ZarrError::Io {
                            key: uri_owned,
                            message: e.to_string(),
                        });
                    }
                };
                let mut out = Vec::new();
                out.try_reserve_exact(ranges_owned.len())
                    .map_err(|_| ZarrError::CapExceeded {
                        kind: "external range count",
                        computed: ranges_owned.len(),
                        cap: MAX_DECODED_CHUNK_BYTES,
                    })?;
                for &(offset, len) in &ranges_owned {
                    let len_usize = usize::try_from(len).map_err(|_| ZarrError::ChunkTooLarge {
                        chunk_key: uri_owned.clone(),
                        bytes: usize::MAX,
                        cap: MAX_DECODED_CHUNK_BYTES,
                    })?;
                    f.seek(SeekFrom::Start(offset)).map_err(|e| ZarrError::Io {
                        key: uri_owned.clone(),
                        message: e.to_string(),
                    })?;
                    let mut buf = Vec::new();
                    buf.try_reserve_exact(len_usize)
                        .map_err(|_| ZarrError::ChunkTooLarge {
                            chunk_key: uri_owned.clone(),
                            bytes: len_usize,
                            cap: MAX_DECODED_CHUNK_BYTES,
                        })?;
                    buf.resize(len_usize, 0);
                    f.read_exact(&mut buf).map_err(|e| ZarrError::Io {
                        key: uri_owned.clone(),
                        message: e.to_string(),
                    })?;
                    out.push(Some(buf));
                }
                Ok(out)
            })
            .await
        })
    }

    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        use std::io::Read;
        Box::pin(async move {
            self.check_external_uri(uri)?;
            let raw = crate::store::local_path_from_uri(uri)?;
            let p = Path::new(raw);
            let path = if p.is_absolute() {
                p.to_path_buf()
            } else {
                self.root.join(p)
            };
            let uri_owned = uri.to_string();
            run_fs_blocking(uri_owned.clone(), move || {
                let f = match std::fs::File::open(&path) {
                    Ok(f) => f,
                    Err(e) => {
                        return Err(ZarrError::Io {
                            key: uri_owned,
                            message: e.to_string(),
                        });
                    }
                };
                let meta = f.metadata().map_err(|e| ZarrError::Io {
                    key: uri_owned.clone(),
                    message: e.to_string(),
                })?;
                if meta.len() > max_bytes as u64 {
                    return Err(ZarrError::ChunkTooLarge {
                        chunk_key: uri_owned,
                        bytes: usize::try_from(meta.len()).unwrap_or(usize::MAX),
                        cap: max_bytes,
                    });
                }
                let init_cap = usize::try_from(meta.len()).unwrap_or(0);
                let mut buf = Vec::new();
                buf.try_reserve_exact(init_cap)
                    .map_err(|_| ZarrError::ChunkTooLarge {
                        chunk_key: uri_owned.clone(),
                        bytes: init_cap,
                        cap: max_bytes,
                    })?;
                f.take((max_bytes as u64).saturating_add(1))
                    .read_to_end(&mut buf)
                    .map_err(|e| ZarrError::Io {
                        key: uri_owned.clone(),
                        message: e.to_string(),
                    })?;
                if buf.len() > max_bytes {
                    return Err(ZarrError::ChunkTooLarge {
                        chunk_key: uri_owned,
                        bytes: buf.len(),
                        cap: max_bytes,
                    });
                }
                Ok(Some(buf))
            })
            .await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SampleType;

    fn sample_v2_array_json() -> &'static [u8] {
        br#"{"zarr_format":2,"shape":[16,32],"chunks":[8,8],"dtype":"<f4","fill_value":"NaN","order":"C","filters":null,"compressor":null}"#
    }

    fn sample_v3_array_json() -> &'static [u8] {
        br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [16, 32],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 8]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {"units": "K"}
        }"#
    }

    #[tokio::test]
    async fn v3_consolidated_opens_in_exactly_one_get() {
        let mut store = MemoryStore::new();
        let mut meta_obj = serde_json::Map::new();
        for i in 0..20 {
            meta_obj.insert(
                format!("var_{i:02}"),
                serde_json::from_slice(sample_v3_array_json()).unwrap(),
            );
        }
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {"title": "many"},
            "consolidated_metadata": {
                "kind": "inline",
                "must_understand": false,
                "metadata": meta_obj,
            }
        });
        store.insert("zarr.json", serde_json::to_vec(&root).unwrap());

        let h = ZarrHierarchy::open(&store).await.unwrap();
        assert_eq!(h.version, ZarrVersion::V3);
        assert_eq!(h.open_mode, OpenMode::V3Consolidated);
        assert!(h.is_consolidated());
        assert_eq!(store.get_count(), 1, "v3 consolidated must issue 1 GET");
        let root_g = h.group(None).unwrap();
        assert_eq!(root_g.variable_names().len(), 20);
        assert_eq!(root_g.dimensions().get("y"), Some(&16));
        assert_eq!(root_g.dimensions().get("x"), Some(&32));
    }

    #[tokio::test]
    async fn v2_consolidated_opens_in_one_metadata_hit() {
        let mut store = MemoryStore::new();
        let mut meta = serde_json::Map::new();
        meta.insert(".zgroup".into(), serde_json::json!({"zarr_format": 2}));
        meta.insert(".zattrs".into(), serde_json::json!({"title": "v2"}));
        for i in 0..15 {
            meta.insert(
                format!("v{i}/.zarray"),
                serde_json::from_slice(sample_v2_array_json()).unwrap(),
            );
            meta.insert(
                format!("v{i}/.zattrs"),
                serde_json::json!({"_ARRAY_DIMENSIONS": ["y", "x"]}),
            );
        }
        let zmeta = serde_json::json!({
            "zarr_consolidated_format": 1,
            "metadata": meta,
        });
        store.insert(".zmetadata", serde_json::to_vec(&zmeta).unwrap());

        let h = ZarrHierarchy::open(&store).await.unwrap();
        assert_eq!(h.version, ZarrVersion::V2);
        assert_eq!(h.open_mode, OpenMode::V2Consolidated);
        assert_eq!(store.hit_count(), 1, "v2 consolidated must issue 1 metadata hit");
        assert_eq!(h.group(None).unwrap().variable_names().len(), 15);
    }

    #[tokio::test]
    async fn v2_and_v3_unconsolidated_walk_nested_groups() {
        // v2 nested
        let mut s2 = MemoryStore::new();
        s2.insert(".zgroup", br#"{"zarr_format":2}"#.as_slice());
        s2.insert("sub/.zgroup", br#"{"zarr_format":2}"#.as_slice());
        s2.insert("sub/temp/.zarray", sample_v2_array_json());
        s2.insert(
            "sub/temp/.zattrs",
            br#"{"_ARRAY_DIMENSIONS":["y","x"]}"#.as_slice(),
        );
        let h2 = ZarrHierarchy::open(&s2).await.unwrap();
        assert_eq!(h2.open_mode, OpenMode::V2Walked);
        assert_eq!(h2.group(None).unwrap().subgroups(), vec!["sub"]);
        let sub2 = h2.group(Some("sub")).unwrap();
        assert_eq!(sub2.variable_names(), vec!["temp"]);
        assert_eq!(sub2.child_prefix("temp"), "sub/temp");

        // v3 nested
        let mut s3 = MemoryStore::new();
        s3.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#.as_slice(),
        );
        s3.insert(
            "level0/zarr.json",
            br#"{"zarr_format":3,"node_type":"group","attributes":{"scale":1}}"#.as_slice(),
        );
        s3.insert("level0/band/zarr.json", sample_v3_array_json());
        let h3 = ZarrHierarchy::open(&s3).await.unwrap();
        assert_eq!(h3.open_mode, OpenMode::V3Walked);
        let g = h3.group(Some("/level0/")).unwrap();
        assert_eq!(g.variable_names(), vec!["band"]);
        assert_eq!(g.array("band").unwrap().dtype, SampleType::Float32);
    }

    #[tokio::test]
    async fn empty_group_and_root_array_and_missing_store() {
        // Empty group
        let mut empty = MemoryStore::new();
        empty.insert(
            "zarr.json",
            br#"{"zarr_format":3,"node_type":"group","attributes":{}}"#.as_slice(),
        );
        let h = ZarrHierarchy::open(&empty).await.unwrap();
        assert!(h.group(None).unwrap().variable_names().is_empty());

        // Root array (v3)
        let mut root_arr = MemoryStore::new();
        root_arr.insert("zarr.json", sample_v3_array_json());
        let ha = ZarrHierarchy::open(&root_arr).await.unwrap();
        assert_eq!(ha.open_mode, OpenMode::V3RootArray);
        assert_eq!(ha.root_array().unwrap().shape, vec![16, 32]);
        assert_eq!(root_arr.get_count(), 1);

        // Root array (v2)
        let mut root_arr_v2 = MemoryStore::new();
        root_arr_v2.insert(".zarray", sample_v2_array_json());
        let ha2 = ZarrHierarchy::open(&root_arr_v2).await.unwrap();
        assert_eq!(ha2.open_mode, OpenMode::V2RootArray);
        assert_eq!(ha2.root_array().unwrap().shape, vec![16, 32]);

        // Not a Zarr store
        let blank = MemoryStore::new();
        let err = ZarrHierarchy::open(&blank).await.unwrap_err();
        assert!(matches!(err, ZarrError::NotAZarrStore { .. }), "{err}");
    }

    #[tokio::test]
    async fn fs_store_rejects_path_traversal_and_absolute_keys() {
        let base = std::env::temp_dir().join(format!(
            "cogzilla_fs_store_traversal_{}",
            std::process::id()
        ));
        let root = base.join("store.zarr");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(root.join("a")).unwrap();
        std::fs::write(base.join("secret"), b"TOP_SECRET").unwrap();
        std::fs::write(root.join("ok.txt"), b"hello").unwrap();

        let store = FsStore::new(&root);
        // Valid key inside root succeeds.
        assert_eq!(store.get("ok.txt").await.unwrap().as_deref(), Some(b"hello".as_slice()));

        for bad in [
            "../secret",
            "a/../../secret",
            "/etc/passwd",
            "a\\..\\secret",
            "C:/Windows/System32",
            "ok\0.txt",
        ] {
            assert!(
                matches!(store.get(bad).await, Err(ZarrError::Forbidden(_))),
                "FsStore::get should reject {bad:?}"
            );
            assert!(
                matches!(
                    store.get_range(bad, 0, 4).await,
                    Err(ZarrError::Forbidden(_))
                ),
                "FsStore::get_range should reject {bad:?}"
            );
            assert!(
                matches!(store.size(bad).await, Err(ZarrError::Forbidden(_))),
                "FsStore::size should reject {bad:?}"
            );
            assert!(
                matches!(
                    store.list_dir(bad).await,
                    Err(ZarrError::Forbidden(_))
                ),
                "FsStore::list_dir should reject {bad:?}"
            );
            assert!(
                matches!(
                    store.list_prefix_objects(bad, 10).await,
                    Err(ZarrError::Forbidden(_))
                ),
                "FsStore::list_prefix_objects should reject {bad:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn fs_store_rejects_oversized_range_and_external_range_without_allocating() {
        let base = std::env::temp_dir().join(format!(
            "cogzilla_fs_store_alloc_cap_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(base.join("chunk.bin"), b"0123456789abcdef").unwrap();

        let store = FsStore::new(&base);
        let over_cap = (MAX_DECODED_CHUNK_BYTES as u64) + 1;

        // Valid small range succeeds.
        assert_eq!(
            store.get_range("chunk.bin", 2, 6).await.unwrap().as_deref(),
            Some(b"2345".as_slice())
        );

        // Oversized get_range is rejected before allocating.
        let err = store.get_range("chunk.bin", 0, over_cap).await.unwrap_err();
        assert!(
            matches!(err, ZarrError::ChunkTooLarge { cap: MAX_DECODED_CHUNK_BYTES, .. }),
            "expected ChunkTooLarge for oversized get_range, got {err:?}"
        );
        let err = store.get_range("chunk.bin", 0, u64::MAX).await.unwrap_err();
        assert!(
            matches!(err, ZarrError::ChunkTooLarge { cap: MAX_DECODED_CHUNK_BYTES, .. }),
            "expected ChunkTooLarge for u64::MAX get_range, got {err:?}"
        );

        // Oversized get_external_ranges is rejected before allocating.
        let ext_path = base.join("chunk.bin");
        let ext_str = ext_path.to_str().unwrap();
        let err = store
            .get_external_ranges(ext_str, &[(0, over_cap)])
            .await
            .unwrap_err();
        assert!(
            matches!(err, ZarrError::ChunkTooLarge { cap: MAX_DECODED_CHUNK_BYTES, .. }),
            "expected ChunkTooLarge for oversized get_external_ranges, got {err:?}"
        );
        let err = store
            .get_external_ranges(ext_str, &[(0, u64::MAX)])
            .await
            .unwrap_err();
        assert!(
            matches!(err, ZarrError::ChunkTooLarge { cap: MAX_DECODED_CHUNK_BYTES, .. }),
            "expected ChunkTooLarge for u64::MAX get_external_ranges, got {err:?}"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    // The four documents and two chunks below are what zarr-python 2.18.3 with numcodecs 0.13.1
    // wrote for `arange(1, 17, dtype="<i4").reshape(4, 4)` (`plain`, Zlib level 1) and three times
    // that (`packed`, BZ2 level 1), with `.zmetadata` being the same documents consolidated.
    const V2_PLAIN_ZARRAY: &str = r#"{"chunks":[4,4],"compressor":{"id":"zlib","level":1},"dtype":"<i4","fill_value":0,"filters":null,"order":"C","shape":[4,4],"zarr_format":2}"#;
    const V2_PACKED_ZARRAY: &str = r#"{"chunks":[4,4],"compressor":{"id":"bz2","level":1},"dtype":"<i4","fill_value":0,"filters":null,"order":"C","shape":[4,4],"zarr_format":2}"#;
    const V2_ZATTRS: &str = r#"{"_ARRAY_DIMENSIONS":["y","x"]}"#;
    const V2_PLAIN_CHUNK: &str =
        "78010dc3890d80201000b013e455c1fda7a54d7a4544327b5bac36bbc3e9e3ebe772fb7b000d000089";
    const V2_PACKED_CHUNK: &str = "425a68313141592653599e6cdd2500001878004924924924924000200021a9a31320d3d42869a6000df0acf989d6f9daf120016f8bb9229c28484f366e9280";

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    /// `plain` reads its sixteen values; `packed` is listed and every read of it names the field
    /// and the codec id, without a chunk request.
    async fn assert_one_unreadable_array(store: &dyn ZarrStore, h: &ZarrHierarchy) {
        let root = h.group(None).unwrap();
        assert_eq!(root.variable_names(), vec!["packed", "plain"]);

        let plain = h.array("plain").unwrap();
        assert!(plain.unreadable.is_none());
        let wb = crate::reader::read_chunk_window(store, "plain", plain, 0, 0, 4, 4)
            .await
            .unwrap();
        let block = wb.blocks[0].as_ref().unwrap();
        let got: Vec<f64> = (0..16).map(|i| block.data.get_f64(i)).collect();
        let want: Vec<f64> = (1..=16).map(f64::from).collect();
        assert_eq!(got, want);

        let packed = h.array("packed").unwrap();
        assert_eq!(packed.shape, vec![4, 4]);
        assert_eq!(packed.dtype, SampleType::Int32);
        assert_eq!(
            packed.dimension_names,
            Some(vec![Some("y".to_string()), Some("x".to_string())])
        );
        assert_eq!(packed.codecs.len(), 1);
        assert_eq!(packed.codecs[0].name, "bz2");

        let strict = ArrayMeta::from_v2(V2_PACKED_ZARRAY.as_bytes(), None)
            .unwrap_err()
            .to_string();
        assert!(
            strict.contains("compressor.id") && strict.contains("unsupported codec id \"bz2\""),
            "{strict}"
        );
        let err = crate::reader::read_chunk_window(store, "packed", packed, 0, 0, 4, 4)
            .await
            .unwrap_err();
        assert!(matches!(err, ZarrError::UnsupportedCodecId { .. }), "{err:?}");
        assert_eq!(err.to_string(), strict);
        let err =
            crate::decode_chunk_bytes(packed, &unhex(V2_PACKED_CHUNK), "packed/0.0").unwrap_err();
        assert_eq!(err.to_string(), strict);
    }

    #[test]
    fn v2_non_string_codec_id_is_malformed_not_unsupported() {
        let zarray = r#"{"zarr_format":2,"shape":[4],"chunks":[4],"dtype":"<f4","compressor":{"id":42},"fill_value":0.0,"order":"C","filters":null}"#;
        let err = ArrayMeta::from_v2(zarray.as_bytes(), None).unwrap_err();
        assert!(matches!(err, ZarrError::BadField { field: "compressor.id", .. }), "{err:?}");
    }

    fn v2_store_with_one_bz2_array(consolidated: bool) -> MemoryStore {
        let mut store = MemoryStore::new();
        store.insert(".zgroup", r#"{"zarr_format":2}"#);
        store.insert("plain/.zarray", V2_PLAIN_ZARRAY);
        store.insert("plain/.zattrs", V2_ZATTRS);
        store.insert("plain/0.0", unhex(V2_PLAIN_CHUNK));
        store.insert("packed/.zarray", V2_PACKED_ZARRAY);
        store.insert("packed/.zattrs", V2_ZATTRS);
        store.insert("packed/0.0", unhex(V2_PACKED_CHUNK));
        if consolidated {
            let doc = |s: &str| serde_json::from_str::<Value>(s).unwrap();
            let zmetadata = serde_json::json!({
                "zarr_consolidated_format": 1,
                "metadata": {
                    ".zgroup": {"zarr_format": 2},
                    "plain/.zarray": doc(V2_PLAIN_ZARRAY),
                    "plain/.zattrs": doc(V2_ZATTRS),
                    "packed/.zarray": doc(V2_PACKED_ZARRAY),
                    "packed/.zattrs": doc(V2_ZATTRS),
                }
            });
            store.insert(".zmetadata", serde_json::to_vec(&zmetadata).unwrap());
        }
        store
    }

    #[tokio::test]
    async fn v2_consolidated_store_opens_with_one_unsupported_codec_array() {
        let store = v2_store_with_one_bz2_array(true);
        let h = ZarrHierarchy::open(&store).await.unwrap();
        assert_eq!(h.open_mode, OpenMode::V2Consolidated);
        assert_one_unreadable_array(&store, &h).await;
    }

    #[tokio::test]
    async fn v2_walked_store_opens_with_one_unsupported_codec_array() {
        let store = v2_store_with_one_bz2_array(false);
        let h = ZarrHierarchy::open(&store).await.unwrap();
        assert_eq!(h.open_mode, OpenMode::V2Walked);
        assert_one_unreadable_array(&store, &h).await;

        // The read of `packed` is refused from its metadata: no chunk is requested.
        let before = store.get_count();
        let packed = h.array("packed").unwrap();
        crate::reader::read_chunk_window(&store, "packed", packed, 0, 0, 4, 4)
            .await
            .unwrap_err();
        assert_eq!(store.get_count(), before);
    }

    #[tokio::test]
    async fn kerchunk_reference_opens_with_one_unsupported_codec_array() {
        use base64::Engine as _;
        let inline = |hex: &str| {
            format!(
                "base64:{}",
                base64::engine::general_purpose::STANDARD.encode(unhex(hex))
            )
        };
        // Hand-written in the Kerchunk version 1 layout, around the same documents and chunks.
        let manifest = serde_json::json!({
            "version": 1,
            "refs": {
                ".zgroup": r#"{"zarr_format":2}"#,
                "plain/.zarray": V2_PLAIN_ZARRAY,
                "plain/.zattrs": V2_ZATTRS,
                "plain/0.0": inline(V2_PLAIN_CHUNK),
                "packed/.zarray": V2_PACKED_ZARRAY,
                "packed/.zattrs": V2_ZATTRS,
                "packed/0.0": inline(V2_PACKED_CHUNK),
            }
        });
        let kstore = crate::KerchunkStore::from_json_bytes(
            MemoryStore::new(),
            "https://refs.example/manifest.json",
            &serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        let h = kstore.open_hierarchy().await.unwrap();
        assert_one_unreadable_array(&kstore, &h).await;
        let h = ZarrHierarchy::open(&kstore).await.unwrap();
        assert_one_unreadable_array(&kstore, &h).await;
    }

    #[tokio::test]
    async fn v2_root_array_with_unsupported_codec_opens_and_refuses_reads() {
        let mut store = MemoryStore::new();
        store.insert(".zarray", V2_PACKED_ZARRAY);
        store.insert("0.0", unhex(V2_PACKED_CHUNK));
        let h = ZarrHierarchy::open(&store).await.unwrap();
        let meta = h.root_array().unwrap();
        let err = crate::reader::read_chunk_window(&store, "", meta, 0, 0, 4, 4)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("unsupported codec id \"bz2\""), "{err}");
    }

    #[test]
    fn v2_listing_defers_only_the_codec_chain() {
        let array = |extra: Value| {
            let mut v: Value = serde_json::from_str(V2_PLAIN_ZARRAY).unwrap();
            for (key, value) in extra.as_object().unwrap() {
                v[key] = value.clone();
            }
            v
        };
        // Deferred: an id with no decoder in `filters`, and a chain that is out of order. The
        // read error is the one the strict parse returns.
        for extra in [
            serde_json::json!({"filters": [{"id": "lzma"}]}),
            serde_json::json!({"compressor": {"id": "numcodecs.zstd"}}),
            serde_json::json!({"filters": [{"id": "zlib"}, {"id": "delta", "dtype": "<i4"}]}),
        ] {
            let v = array(extra);
            let strict = ArrayMeta::from_v2_value(&v, None).unwrap_err().to_string();
            let listed = ArrayMeta::from_v2_value_listed(&v, None).unwrap();
            assert_eq!(listed.require_readable().unwrap_err().to_string(), strict);
            assert_eq!(
                crate::codecs::max_decoded_bytes_per_sample(&listed)
                    .unwrap_err()
                    .to_string(),
                strict
            );
        }
        // Not deferred: metadata that is malformed rather than unsupported.
        for extra in [
            serde_json::json!({"order": "K"}),
            serde_json::json!({"dtype": "=i4"}),
            serde_json::json!({"filters": "zlib"}),
            serde_json::json!({"compressor": {"level": 1}}),
        ] {
            assert!(ArrayMeta::from_v2_value_listed(&array(extra), None).is_err());
        }
    }

    #[tokio::test]
    async fn v3_and_v2_stores_open_when_one_array_has_unsupported_dtype() {
        // 1) Zarr v3 (consolidated & walked) with fixed_length_utf32 + numpy.datetime64 + good float32
        let good_v3 = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": "NaN",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {}
        });
        let utf32_v3 = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2],
            "data_type": {"name": "fixed_length_utf32", "configuration": {"length_bytes": 16}},
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
            "fill_value": "",
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["labels"],
            "attributes": {}
        });
        let dt64_v3 = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 2],
            "data_type": {"name": "numpy.datetime64", "configuration": {"unit": "ns", "scale_factor": 1}},
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            "fill_value": 0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["y", "x"],
            "attributes": {}
        });

        for consolidated in [true, false] {
            let mut store = MemoryStore::new();
            if consolidated {
                store.insert(
                    "zarr.json",
                    serde_json::to_vec(&serde_json::json!({
                        "zarr_format": 3,
                        "node_type": "group",
                        "attributes": {},
                        "consolidated_metadata": {
                            "kind": "inline",
                            "metadata": {
                                "good": good_v3,
                                "labels": utf32_v3,
                                "ts": dt64_v3,
                            }
                        }
                    }))
                    .unwrap(),
                );
            } else {
                store.insert(
                    "zarr.json",
                    r#"{"zarr_format":3,"node_type":"group","attributes":{}}"#,
                );
                store.insert("good/zarr.json", serde_json::to_vec(&good_v3).unwrap());
                store.insert("labels/zarr.json", serde_json::to_vec(&utf32_v3).unwrap());
                store.insert("ts/zarr.json", serde_json::to_vec(&dt64_v3).unwrap());
            }
            let h = ZarrHierarchy::open(&store).await.unwrap();
            assert_eq!(
                h.open_mode,
                if consolidated {
                    OpenMode::V3Consolidated
                } else {
                    OpenMode::V3Walked
                }
            );
            assert!(crate::select_variable(&h, None, Some("good")).is_ok());
            let err_lbl = crate::select_variable(&h, None, Some("labels")).unwrap_err();
            assert_eq!(err_lbl.to_string(), "unsupported data type fixed_length_utf32");
            let err_ts = crate::select_variable(&h, None, Some("ts")).unwrap_err();
            assert_eq!(err_ts.to_string(), "unsupported data type numpy.datetime64");
        }

        // 2) Zarr v2 (consolidated & walked) with <M8[ns] + structured dtype + good float32
        let good_v2 = serde_json::json!({
            "zarr_format": 2,
            "shape": [2, 2],
            "chunks": [2, 2],
            "dtype": "<f4",
            "compressor": null,
            "fill_value": "NaN",
            "order": "C",
            "filters": null
        });
        let dt64_v2 = serde_json::json!({
            "zarr_format": 2,
            "shape": [2, 2],
            "chunks": [2, 2],
            "dtype": "<M8[ns]",
            "compressor": null,
            "fill_value": null,
            "order": "C",
            "filters": null
        });
        let struct_v2 = serde_json::json!({
            "zarr_format": 2,
            "shape": [2, 2],
            "chunks": [2, 2],
            "dtype": [["a", "<i4"], ["b", "<f4"]],
            "compressor": null,
            "fill_value": null,
            "order": "C",
            "filters": null
        });
        let attrs_yx = serde_json::json!({"_ARRAY_DIMENSIONS": ["y", "x"]});

        for consolidated in [true, false] {
            let mut store = MemoryStore::new();
            if consolidated {
                store.insert(
                    ".zmetadata",
                    serde_json::to_vec(&serde_json::json!({
                        "zarr_consolidated_format": 1,
                        "metadata": {
                            ".zgroup": {"zarr_format": 2},
                            "good/.zarray": good_v2,
                            "good/.zattrs": attrs_yx,
                            "ts/.zarray": dt64_v2,
                            "ts/.zattrs": attrs_yx,
                            "rec/.zarray": struct_v2,
                            "rec/.zattrs": attrs_yx,
                        }
                    }))
                    .unwrap(),
                );
            } else {
                store.insert(".zgroup", r#"{"zarr_format":2}"#);
                store.insert("good/.zarray", serde_json::to_vec(&good_v2).unwrap());
                store.insert("good/.zattrs", serde_json::to_vec(&attrs_yx).unwrap());
                store.insert("ts/.zarray", serde_json::to_vec(&dt64_v2).unwrap());
                store.insert("ts/.zattrs", serde_json::to_vec(&attrs_yx).unwrap());
                store.insert("rec/.zarray", serde_json::to_vec(&struct_v2).unwrap());
                store.insert("rec/.zattrs", serde_json::to_vec(&attrs_yx).unwrap());
            }
            let h = ZarrHierarchy::open(&store).await.unwrap();
            assert_eq!(
                h.open_mode,
                if consolidated {
                    OpenMode::V2Consolidated
                } else {
                    OpenMode::V2Walked
                }
            );
            assert!(crate::select_variable(&h, None, Some("good")).is_ok());
            let err_ts = crate::select_variable(&h, None, Some("ts")).unwrap_err();
            assert!(err_ts.to_string().contains("M8[ns]"), "{err_ts}");
            let err_rec = crate::select_variable(&h, None, Some("rec")).unwrap_err();
            assert!(
                err_rec.to_string().contains("unsupported data type")
                    && err_rec.to_string().contains("<i4"),
                "{err_rec}"
            );
        }
    }

    #[tokio::test]
    async fn walk_v3_group_bounded_stops_at_node_and_byte_caps_1687() {
        let mut store = MemoryStore::new();
        let group_json = br#"{"zarr_format":3,"node_type":"group","attributes":{"pad":"0123456789abcdef"}}"#.to_vec();
        store.insert("zarr.json", group_json.clone());
        for i in 0..5 {
            store.insert(format!("g{i}/zarr.json"), group_json.clone());
        }
        let mut nodes = BTreeMap::new();
        let err = walk_group_bounded(&store, ZarrVersion::V3, "", &mut nodes, 2, 1024 * 1024)
            .await
            .unwrap_err();
        assert!(matches!(err, ZarrError::CapExceeded { kind: "hierarchy nodes", .. }));
        assert_eq!(nodes.len(), 2);

        let mut nodes2 = BTreeMap::new();
        let err2 = walk_group_bounded(
            &store,
            ZarrVersion::V3,
            "",
            &mut nodes2,
            100,
            group_json.len() + 1,
        )
        .await
        .unwrap_err();
        assert!(matches!(err2, ZarrError::CapExceeded { kind: "hierarchy metadata bytes", .. }));
    }

    #[tokio::test]
    async fn walk_v2_group_bounded_charges_group_zattrs_before_parsing() {
        let mut store = MemoryStore::new();
        let zgroup = br#"{"zarr_format":2}"#.to_vec();
        // Deliberately invalid JSON so that if `.zattrs` were parsed before charging raw bytes
        // against `max_meta_bytes`, we would get a JSON error instead of `CapExceeded`.
        let oversize_bad_zattrs = br#"{not valid json: 0123456789abcdef0123456789abcdef}"#.to_vec();
        store.insert(".zgroup", zgroup.clone());
        store.insert("g0/.zgroup", zgroup.clone());
        store.insert("g0/.zattrs", oversize_bad_zattrs);

        // Cap fits `.zgroup` cleanly, but `.zgroup` + `.zattrs` exceeds it.
        let cap = zgroup.len() + 4;
        let mut nodes = BTreeMap::new();
        let err = walk_group_bounded(&store, ZarrVersion::V2, "", &mut nodes, 100, cap)
            .await
            .unwrap_err();
        assert!(
            matches!(
                err,
                ZarrError::CapExceeded {
                    kind: "hierarchy metadata bytes",
                    ..
                }
            ),
            "expected hierarchy metadata bytes CapExceeded before parsing .zattrs, got {err:?}"
        );
        assert!(nodes.is_empty());

        // With valid `.zattrs` fitting exactly at the cap, the group is accepted with its attrs.
        let valid_zattrs = br#"{"title":"ok"}"#.to_vec();
        let mut ok_store = MemoryStore::new();
        ok_store.insert(".zgroup", zgroup.clone());
        ok_store.insert("g0/.zgroup", zgroup.clone());
        ok_store.insert("g0/.zattrs", valid_zattrs.clone());
        let mut ok_nodes = BTreeMap::new();
        walk_group_bounded(
            &ok_store,
            ZarrVersion::V2,
            "",
            &mut ok_nodes,
            100,
            zgroup.len() + valid_zattrs.len(),
        )
        .await
        .unwrap();
        match ok_nodes.get("g0") {
            Some(ZarrNode::Group(g)) => {
                assert_eq!(g.attributes.get("title"), Some(&Value::from("ok")));
            }
            other => panic!("expected group g0, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn probe_variable_discovers_v3_and_v2_arrays_in_unlistable_stores_1830() {
        /// Wrapper around `MemoryStore` that returns `Ok(None)` from `list_dir` (like HTTP/WASM).
        struct UnlistableStore(MemoryStore);
        impl ZarrStore for UnlistableStore {
            fn get<'a>(
                &'a self,
                key: &'a str,
            ) -> crate::store::BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
                self.0.get(key)
            }
            fn list_dir<'a>(
                &'a self,
                _prefix: &'a str,
            ) -> crate::store::BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
                Box::pin(async { Ok(None) })
            }
        }

        // 1. Unconsolidated Zarr v3 store (root group + temp + coords + grid_mapping + spatial_ref).
        let mut mem_v3 = MemoryStore::new();
        mem_v3.insert("zarr.json", r#"{"zarr_format":3,"node_type":"group","attributes":{}}"#);
        mem_v3.insert(
            "temp/zarr.json",
            r#"{
                "zarr_format":3,"node_type":"array","shape":[2,4,4],"data_type":"float32",
                "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1,4,4]}},
                "chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},
                "fill_value":"NaN",
                "codecs":[{"name":"bytes","configuration":{"endian":"little"}}],
                "dimension_names":["time","latitude","longitude"],
                "attributes":{"coordinates":["extra_coord"],"grid_mapping":"crs:latitude longitude"}
            }"#,
        );
        for (name, shape) in [
            ("time", "[2]"),
            ("latitude", "[4]"),
            ("longitude", "[4]"),
            ("extra_coord", "[4]"),
            ("crs", "[1]"),
            ("spatial_ref", "[1]"),
        ] {
            mem_v3.insert(
                format!("{name}/zarr.json"),
                format!(
                    r#"{{
                        "zarr_format":3,"node_type":"array","shape":{shape},"data_type":"float64",
                        "chunk_grid":{{"name":"regular","configuration":{{"chunk_shape":{shape}}}}},
                        "chunk_key_encoding":{{"name":"default","configuration":{{"separator":"/"}}}},
                        "fill_value":"NaN",
                        "codecs":[{{"name":"bytes","configuration":{{"endian":"little"}}}}],
                        "dimension_names":["{name}"],
                        "attributes":{{}}
                    }}"#
                ),
            );
        }
        let store_v3 = UnlistableStore(mem_v3);
        let mut h3 = ZarrHierarchy::open(&store_v3).await.unwrap();
        assert_eq!(h3.open_mode, OpenMode::V3Unlistable);
        assert!(h3.probe_variable(&store_v3, None, "temp").await.unwrap());
        for expected in ["temp", "time", "latitude", "longitude", "extra_coord", "crs", "spatial_ref"] {
            assert!(h3.array(expected).is_some(), "expected {expected} to be probed");
        }
        // Second probe of the same variable is a no-op (Ok(false)).
        assert!(!h3.probe_variable(&store_v3, None, "temp").await.unwrap());
        // Missing variable returns VariableNotFound; path traversal returns VariableNotFound.
        assert!(matches!(
            h3.probe_variable(&store_v3, None, "nonexistent").await,
            Err(ZarrError::VariableNotFound { .. })
        ));
        assert!(matches!(
            h3.probe_variable(&store_v3, None, "../temp").await,
            Err(ZarrError::VariableNotFound { .. })
        ));
        for bad in ["temp?sig=1", "temp#frag", "%2e%2e"] {
            assert!(matches!(
                h3.probe_variable(&store_v3, None, bad).await,
                Err(ZarrError::VariableNotFound { .. })
            ));
        }

        // 2. Unconsolidated Zarr v2 store with nested subgroup `sub`.
        let mut mem_v2 = MemoryStore::new();
        mem_v2.insert(".zgroup", r#"{"zarr_format":2}"#);
        mem_v2.insert("sub/.zgroup", r#"{"zarr_format":2}"#);
        mem_v2.insert(
            "sub/sst/.zarray",
            r#"{"zarr_format":2,"shape":[4,4],"chunks":[4,4],"dtype":"<f4","compressor":null,"fill_value":"NaN","order":"C","filters":null}"#,
        );
        mem_v2.insert(
            "sub/sst/.zattrs",
            r#"{"_ARRAY_DIMENSIONS":["y","x"],"grid_mapping":"spatial_ref"}"#,
        );
        for name in ["y", "x", "spatial_ref"] {
            mem_v2.insert(
                format!("sub/{name}/.zarray"),
                r#"{"zarr_format":2,"shape":[4],"chunks":[4],"dtype":"<f8","compressor":null,"fill_value":"NaN","order":"C","filters":null}"#,
            );
            mem_v2.insert(
                format!("sub/{name}/.zattrs"),
                format!(r#"{{"_ARRAY_DIMENSIONS":["{name}"]}}"#),
            );
        }
        let store_v2 = UnlistableStore(mem_v2);
        let mut h2 = ZarrHierarchy::open(&store_v2).await.unwrap();
        assert_eq!(h2.open_mode, OpenMode::V2Unlistable);
        assert!(h2.probe_variable(&store_v2, Some("sub"), "sst").await.unwrap());
        assert!(h2.group(Some("sub")).is_ok());
        for expected in ["sub/sst", "sub/y", "sub/x", "sub/spatial_ref"] {
            assert!(h2.array(expected).is_some(), "expected {expected} to be probed");
        }
        assert!(matches!(
            h2.probe_variable(&store_v2, Some("missing_grp"), "sst").await,
            Err(ZarrError::GroupNotFound { .. })
        ));
    }
}
