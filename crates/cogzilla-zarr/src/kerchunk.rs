//! Pure-Rust Kerchunk v1 JSON reference store reader (`version: 1`).
//!
//! Reads Kerchunk / fsspec `ReferenceFileSystem` JSON manifests into [`KerchunkStore`] implementing
//! both [`VirtualChunkResolver`] and [`ZarrStore`] so virtual NetCDF-4 / HDF5 / GeoTIFF-backed
//! Zarr datasets flow through `cogzilla`'s single Zarr pipeline without `libhdf5` or duplicating
//! metadata/chunk-decoding logic.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use base64::Engine as _;
use serde_json::Value;

use crate::hierarchy::{BoxFuture, ZarrHierarchy, ZarrStore};
use crate::store::{
    RangeWithValidator, ShardIndexTail, SuffixWithSize, SuffixWithSizeAndValidator,
};
use crate::virtual_store::{
    ChunkLocation, ChunkTarget, VirtualChunkResolver, check_ranges_overflow, fetch_target_get,
    fetch_target_range, fetch_target_range_validated, fetch_target_range_with_validator,
    fetch_target_ranges_for_key, fetch_target_ranges_for_key_validated,
    fetch_target_shard_index_tail, fetch_target_size, fetch_target_suffix_with_size,
    fetch_target_suffix_with_size_and_validator,
};
use crate::{ZarrError, ZarrVersion};

/// Default upper bound (128 MiB) when loading a Kerchunk v1 JSON manifest.
pub const MAX_KERCHUNK_MANIFEST_BYTES: usize = 128 * 1024 * 1024;

/// A virtual Zarr store backed by a parsed Kerchunk v1 JSON reference manifest.
///
/// Inline metadata/chunk payloads stay resident as bytes, while external `[uri]` / `[uri, off, len]`
/// chunk references share interned [`Arc<str>`] target URIs and resolve lazily through the
/// [`VirtualChunkResolver`] seam into `inner`'s [`ZarrStore::get_external_ranges`] /
/// [`ZarrStore::get_external_object`].
pub struct KerchunkStore<S> {
    inner: S,
    refs: HashMap<String, ChunkLocation>,
    dirs: HashMap<String, Vec<String>>,
    v2_meta_inline: Vec<(String, Value)>,
    has_external_meta: bool,
    has_v3_root: bool,
    unique_external_uris: usize,
}

impl<S> std::fmt::Debug for KerchunkStore<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KerchunkStore")
            .field("refs", &self.refs.len())
            .field("has_external_meta", &self.has_external_meta)
            .field("has_v3_root", &self.has_v3_root)
            .field("unique_external_uris", &self.unique_external_uris)
            .finish_non_exhaustive()
    }
}

impl<S: ZarrStore> KerchunkStore<S> {
    /// Parse a Kerchunk v1 JSON manifest (`bytes`) opened from `manifest_uri` wrapping `inner`.
    pub fn from_json_bytes(
        inner: S,
        manifest_uri: &str,
        bytes: &[u8],
    ) -> Result<Self, ZarrError> {
        if bytes.len() > MAX_KERCHUNK_MANIFEST_BYTES {
            return Err(ZarrError::CapExceeded {
                kind: "kerchunk_manifest_bytes",
                computed: bytes.len(),
                cap: MAX_KERCHUNK_MANIFEST_BYTES,
            });
        }
        let root: Value = serde_json::from_slice(bytes)?;
        let obj = root.as_object().ok_or(ZarrError::BadField {
            field: "root",
            detail: "Kerchunk manifest must be a JSON object".into(),
        })?;

        match obj.get("version") {
            Some(Value::Number(n)) => match n.as_u64() {
                Some(1) => {}
                Some(other) => return Err(ZarrError::UnsupportedVersion(other)),
                None => {
                    return Err(ZarrError::BadField {
                        field: "version",
                        detail: format!("Kerchunk manifest version must be integer 1, got {n}"),
                    });
                }
            },
            Some(other) => {
                return Err(ZarrError::BadField {
                    field: "version",
                    detail: format!("Kerchunk manifest version must be integer 1, got {other}"),
                });
            }
            None => return Err(ZarrError::MissingField { field: "version" }),
        }

        let mut templates: HashMap<String, String> = HashMap::new();
        if let Some(tval) = obj.get("templates")
            && !tval.is_null()
        {
            let tobj = tval.as_object().ok_or(ZarrError::BadField {
                field: "templates",
                detail: "Kerchunk templates must be a JSON object".into(),
            })?;
            for (k, v) in tobj {
                let Some(s) = v.as_str() else {
                    return Err(ZarrError::BadField {
                        field: "templates",
                        detail: format!("template {k:?} value must be a JSON string"),
                    });
                };
                templates.insert(k.clone(), s.to_string());
            }
        }

        let refs_obj = obj
            .get("refs")
            .and_then(Value::as_object)
            .ok_or(ZarrError::MissingField { field: "refs" })?;

        let mut uri_interner: HashMap<String, Arc<str>> = HashMap::new();
        let mut refs: HashMap<String, ChunkLocation> = HashMap::with_capacity(refs_obj.len());
        let mut dir_sets: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut v2_meta_inline: Vec<(String, Value)> = Vec::new();
        let mut has_external_meta = false;
        let mut has_v3_root = false;

        for (raw_key, raw_val) in refs_obj {
            let key = raw_key.trim_start_matches('/').to_string();
            if key.is_empty() {
                continue;
            }
            if key == "zarr.json" {
                has_v3_root = true;
            }

            let loc = parse_ref_entry(
                &key,
                raw_val,
                manifest_uri,
                &templates,
                &mut uri_interner,
            )?;

            if is_metadata_key(&key) {
                record_dir_ancestors(&key, &mut dir_sets);
                if key == ".zgroup"
                    || key == ".zarray"
                    || key == ".zattrs"
                    || key.ends_with("/.zgroup")
                    || key.ends_with("/.zarray")
                    || key.ends_with("/.zattrs")
                {
                    match &loc {
                        ChunkLocation::Inline(bytes) => {
                            let v: Value = serde_json::from_slice(bytes).map_err(|e| {
                                ZarrError::BadField {
                                    field: "refs",
                                    detail: format!("invalid JSON metadata for {key:?}: {e}"),
                                }
                            })?;
                            v2_meta_inline.push((key.clone(), v));
                        }
                        _ => {
                            has_external_meta = true;
                        }
                    }
                } else if key == ".zmetadata" {
                    if !matches!(&loc, ChunkLocation::Inline(_)) {
                        has_external_meta = true;
                    }
                } else {
                    has_external_meta = true;
                }
            }

            refs.insert(key, loc);
        }

        let dirs: HashMap<String, Vec<String>> = dir_sets
            .into_iter()
            .map(|(dir, set)| (dir, set.into_iter().collect()))
            .collect();
        let unique_external_uris = uri_interner.len();

        Ok(Self {
            inner,
            refs,
            dirs,
            v2_meta_inline,
            has_external_meta,
            has_v3_root,
            unique_external_uris,
        })
    }

    /// Number of entries parsed from `"refs"`.
    pub fn ref_count(&self) -> usize {
        self.refs.len()
    }

    /// Number of distinct external backing URIs after `Arc<str>` interning.
    pub fn unique_external_uris(&self) -> usize {
        self.unique_external_uris
    }

    /// Underlying store handle.
    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// Open the Zarr hierarchy directly from inline v2 metadata when possible (0 extra requests),
    /// falling back to [`ZarrHierarchy::open`] if `.zmetadata` is explicit, v3 `zarr.json` is
    /// present, or metadata entries live at external URIs.
    pub async fn open_hierarchy(&self) -> Result<ZarrHierarchy, ZarrError> {
        if !self.has_v3_root
            && !self.has_external_meta
            && !self.refs.contains_key(".zmetadata")
            && !self.v2_meta_inline.is_empty()
        {
            return ZarrHierarchy::from_v2_meta_entries(
                self.v2_meta_inline.iter().map(|(k, v)| (k.as_str(), v)),
            );
        }
        ZarrHierarchy::open(self).await
    }

    fn synthesize_v2_consolidated(&self) -> Option<Vec<u8>> {
        if self.has_v3_root || self.has_external_meta || self.v2_meta_inline.is_empty() {
            return None;
        }
        let mut meta = serde_json::Map::with_capacity(self.v2_meta_inline.len());
        for (k, v) in &self.v2_meta_inline {
            meta.insert(k.clone(), v.clone());
        }
        let doc = serde_json::json!({
            "zarr_consolidated_format": 1,
            "metadata": Value::Object(meta),
        });
        serde_json::to_vec(&doc).ok()
    }
}

impl<S: ZarrStore> VirtualChunkResolver for KerchunkStore<S> {
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        let loc = self.refs.get(trimmed).cloned();
        Box::pin(async move { Ok(loc) })
    }

    fn resolve_chunks<'a>(
        &'a self,
        keys: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Option<ChunkLocation>>, ZarrError>> {
        let out: Vec<Option<ChunkLocation>> = keys
            .iter()
            .map(|k| self.refs.get(k.trim_start_matches('/')).cloned())
            .collect();
        Box::pin(async move { Ok(out) })
    }
}

impl<S: ZarrStore> KerchunkStore<S> {
    fn resolve_target(&self, key: &str) -> Option<ChunkTarget> {
        let trimmed = key.trim_start_matches('/');
        if let Some(loc) = self.refs.get(trimmed) {
            return Some(ChunkTarget::from(loc.clone()));
        }
        if trimmed == ".zmetadata" {
            return self.synthesize_v2_consolidated().map(ChunkTarget::Inline);
        }
        None
    }
}

impl<S: ZarrStore> ZarrStore for KerchunkStore<S> {
    fn has_decoded_chunk_cache(&self) -> bool {
        self.inner.has_decoded_chunk_cache()
    }

    fn decoded_chunk_generation(&self) -> u64 {
        self.inner.decoded_chunk_generation()
    }

    fn get_decoded_chunk(&self, key: &str) -> Option<Arc<Vec<u8>>> {
        self.inner.get_decoded_chunk(key)
    }

    fn get_decoded_chunk_at(&self, key: &str, generation: u64) -> Option<Arc<Vec<u8>>> {
        self.inner.get_decoded_chunk_at(key, generation)
    }

    fn put_decoded_chunk(&self, key: &str, bytes: Arc<Vec<u8>>) {
        self.inner.put_decoded_chunk(key, bytes);
    }

    fn put_decoded_chunk_at(&self, key: &str, generation: u64, bytes: Arc<Vec<u8>>) {
        self.inner.put_decoded_chunk_at(key, generation, bytes);
    }

    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        let target = self.resolve_target(trimmed);
        Box::pin(async move {
            let Some(target) = target else {
                return Ok(None);
            };
            fetch_target_get(self, &self.inner, trimmed, target).await
        })
    }

    fn get_resolved_store_key<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.inner.get(key)
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        let target = self.resolve_target(trimmed);
        Box::pin(async move {
            let Some(target) = target else {
                return Ok(None);
            };
            fetch_target_range(self, &self.inner, trimmed, target, start, end).await
        })
    }

    fn get_range_with_validator<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<RangeWithValidator>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        let target = self.resolve_target(trimmed);
        Box::pin(async move {
            let Some(target) = target else {
                return Ok(None);
            };
            fetch_target_range_with_validator(self, &self.inner, trimmed, target, start, end).await
        })
    }

    fn get_range_validated<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        let target = self.resolve_target(trimmed);
        Box::pin(async move {
            let Some(target) = target else {
                return Ok(None);
            };
            fetch_target_range_validated(self, &self.inner, trimmed, target, start, end, validator)
                .await
        })
    }

    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        let target = self.resolve_target(trimmed);
        Box::pin(async move {
            let Some(target) = target else {
                return Ok(None);
            };
            fetch_target_size(self, &self.inner, trimmed, target).await
        })
    }

    fn get_suffix_with_size<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<SuffixWithSize>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        let target = self.resolve_target(trimmed);
        Box::pin(async move {
            let Some(target) = target else {
                return Ok(None);
            };
            fetch_target_suffix_with_size(self, &self.inner, trimmed, target, suffix_bytes).await
        })
    }

    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<SuffixWithSizeAndValidator>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        let target = self.resolve_target(trimmed);
        Box::pin(async move {
            let Some(target) = target else {
                return Ok(None);
            };
            fetch_target_suffix_with_size_and_validator(
                self,
                &self.inner,
                trimmed,
                target,
                suffix_bytes,
            )
            .await
        })
    }

    fn get_shard_index_tail<'a>(
        &'a self,
        key: &'a str,
        index_bytes: u64,
        demanded_chunks: usize,
        total_inner_chunks: usize,
        uncompressed_shard_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<ShardIndexTail>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        let target = self.resolve_target(trimmed);
        Box::pin(async move {
            let Some(target) = target else {
                return Ok(None);
            };
            fetch_target_shard_index_tail(
                self,
                &self.inner,
                trimmed,
                target,
                index_bytes,
                demanded_chunks,
                total_inner_chunks,
                uncompressed_shard_bytes,
            )
            .await
        })
    }

    fn get_ranges_for_key<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        let target = self.resolve_target(trimmed);
        Box::pin(async move {
            let Some(target) = target else {
                check_ranges_overflow(trimmed, ranges)?;
                return Ok(vec![None; ranges.len()]);
            };
            fetch_target_ranges_for_key(self, &self.inner, trimmed, target, ranges).await
        })
    }

    fn get_ranges_for_key_validated<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        let target = self.resolve_target(trimmed);
        Box::pin(async move {
            let Some(target) = target else {
                check_ranges_overflow(trimmed, ranges)?;
                return Ok(vec![None; ranges.len()]);
            };
            fetch_target_ranges_for_key_validated(
                self,
                &self.inner,
                trimmed,
                target,
                ranges,
                validator,
            )
            .await
        })
    }

    fn list_dir<'a>(
        &'a self,
        prefix: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
        let norm = prefix.trim_matches('/');
        let entries = self.dirs.get(norm).cloned();
        Box::pin(async move { Ok(entries) })
    }

    fn virtual_resolver(&self) -> Option<&dyn VirtualChunkResolver> {
        Some(self)
    }

    fn is_remote_store(&self) -> bool {
        self.inner.is_remote_store()
    }

    fn check_external_uri(&self, uri: &str) -> Result<(), ZarrError> {
        self.inner.check_external_uri(uri)
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        self.inner.get_external_ranges(uri, ranges)
    }

    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.inner.get_external_object(uri, max_bytes)
    }
}

/// Returns `true` if the URL path (ignoring `?query` and `#fragment`) points to a Kerchunk JSON
/// manifest (excluding Zarr v3's `zarr.json` root descriptor).
pub fn is_kerchunk_json_path(uri: &str) -> bool {
    let base = uri.split(['?', '#']).next().unwrap_or(uri).trim();
    let lower = base.to_ascii_lowercase();
    lower.ends_with(".json") && !lower.ends_with("/zarr.json") && lower != "zarr.json"
}

fn is_metadata_key(key: &str) -> bool {
    matches!(
        key,
        ".zgroup" | ".zarray" | ".zattrs" | ".zmetadata" | "zarr.json"
    ) || key.ends_with("/.zgroup")
        || key.ends_with("/.zarray")
        || key.ends_with("/.zattrs")
        || key.ends_with("/.zmetadata")
        || key.ends_with("/zarr.json")
}

fn record_dir_ancestors(key: &str, dirs: &mut BTreeMap<String, BTreeSet<String>>) {
    let parts: Vec<&str> = key.split('/').filter(|p| !p.is_empty()).collect();
    for depth in 0..parts.len() {
        let parent = parts[..depth].join("/");
        dirs.entry(parent)
            .or_default()
            .insert(parts[depth].to_string());
    }
}

fn parse_ref_entry(
    key: &str,
    val: &Value,
    manifest_uri: &str,
    templates: &HashMap<String, String>,
    interner: &mut HashMap<String, Arc<str>>,
) -> Result<ChunkLocation, ZarrError> {
    match val {
        Value::String(s) => {
            if let Some(b64) = s.strip_prefix("base64:") {
                let decoded = decode_base64_str(b64, key)?;
                Ok(ChunkLocation::Inline(decoded))
            } else {
                Ok(ChunkLocation::Inline(s.as_bytes().to_vec()))
            }
        }
        Value::Array(arr) => match arr.len() {
            1 => {
                let raw_uri = arr[0].as_str().ok_or_else(|| ZarrError::BadField {
                    field: "refs",
                    detail: format!("reference URI at {key:?} must be a string"),
                })?;
                let expanded = expand_templates(raw_uri, templates, key)?;
                let resolved = resolve_target_uri(manifest_uri, &expanded)?;
                Ok(ChunkLocation::WholeObject {
                    uri: intern_uri(interner, resolved),
                })
            }
            3 => {
                let raw_uri = arr[0].as_str().ok_or_else(|| ZarrError::BadField {
                    field: "refs",
                    detail: format!("reference URI at {key:?} must be a string"),
                })?;
                let offset = arr[1].as_u64().ok_or_else(|| ZarrError::BadField {
                    field: "refs",
                    detail: format!("byte offset at {key:?} must be a non-negative integer"),
                })?;
                let length = arr[2].as_u64().ok_or_else(|| ZarrError::BadField {
                    field: "refs",
                    detail: format!("byte length at {key:?} must be a non-negative integer"),
                })?;
                if offset.checked_add(length).is_none() {
                    return Err(ZarrError::BadField {
                        field: "refs",
                        detail: format!("byte range {offset}+{length} at {key:?} overflows u64"),
                    });
                }
                let expanded = expand_templates(raw_uri, templates, key)?;
                let resolved = resolve_target_uri(manifest_uri, &expanded)?;
                Ok(ChunkLocation::ByteRange {
                    uri: intern_uri(interner, resolved),
                    offset,
                    length,
                })
            }
            len => Err(ZarrError::BadField {
                field: "refs",
                detail: format!(
                    "reference list at {key:?} has length {len}; expected [uri] or [uri, offset, length]"
                ),
            }),
        },
        Value::Object(_) if is_metadata_key(key) => {
            let bytes = serde_json::to_vec(val)?;
            Ok(ChunkLocation::Inline(bytes))
        }
        _ => Err(ZarrError::BadField {
            field: "refs",
            detail: format!("unsupported reference value at {key:?}"),
        }),
    }
}

fn decode_base64_str(raw: &str, key: &str) -> Result<Vec<u8>, ZarrError> {
    if !raw.bytes().any(|b| b.is_ascii_whitespace()) {
        return base64::engine::general_purpose::STANDARD
            .decode(raw)
            .map_err(|e| ZarrError::BadField {
                field: "refs",
                detail: format!("invalid base64 payload at {key:?}: {e}"),
            });
    }
    let clean: String = raw.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    base64::engine::general_purpose::STANDARD
        .decode(&clean)
        .map_err(|e| ZarrError::BadField {
            field: "refs",
            detail: format!("invalid base64 payload at {key:?}: {e}"),
        })
}

fn expand_templates(
    input: &str,
    templates: &HashMap<String, String>,
    key: &str,
) -> Result<String, ZarrError> {
    if !input.contains("{{") {
        return Ok(input.to_string());
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find("{{") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 2..];
        let Some(end) = after_open.find("}}") else {
            return Err(ZarrError::BadField {
                field: "refs",
                detail: format!("unclosed template '{{{{' in reference at {key:?}"),
            });
        };
        let tmpl_name = after_open[..end].trim();
        let Some(tmpl_val) = templates.get(tmpl_name) else {
            return Err(ZarrError::BadField {
                field: "refs",
                detail: format!("unknown template key {tmpl_name:?} in reference at {key:?}"),
            });
        };
        out.push_str(tmpl_val);
        rest = &after_open[end + 2..];
    }
    out.push_str(rest);
    Ok(out)
}

fn intern_uri(interner: &mut HashMap<String, Arc<str>>, uri: String) -> Arc<str> {
    if let Some(existing) = interner.get(&uri) {
        return Arc::clone(existing);
    }
    let arc: Arc<str> = Arc::from(uri.as_str());
    interner.insert(uri, Arc::clone(&arc));
    arc
}

/// Resolve a relative target path against `manifest_uri` without letting remote manifests resolve
/// absolute local paths (`/...`, `file://...`) into remote URLs.
pub fn resolve_target_uri(manifest_uri: &str, target: &str) -> Result<String, ZarrError> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err(ZarrError::BadField {
            field: "refs",
            detail: "empty external target URI in Kerchunk reference".into(),
        });
    }
    // Any explicit URI scheme or absolute filesystem / VSI path passes through untouched so
    // `is_local_or_non_remote_uri` & `check_uri_allowed` can enforce SSRF rules accurately.
    if trimmed.contains("://") || trimmed.starts_with('/') {
        return Ok(trimmed.to_string());
    }

    // Separate target query/fragment so normalization touches path only.
    let (target_path, target_suffix) = match trimmed.find(['?', '#']) {
        Some(idx) => (&trimmed[..idx], &trimmed[idx..]),
        None => (trimmed, ""),
    };

    // Strip any query/fragment on the manifest URL before deriving its directory base.
    let manifest_base = manifest_uri
        .split(['?', '#'])
        .next()
        .unwrap_or(manifest_uri)
        .trim();

    if let Some(scheme_end) = manifest_base.find("://") {
        let after_scheme = &manifest_base[scheme_end + 3..];
        let scheme_and_slash = &manifest_base[..scheme_end + 3];
        if let Some(first_slash) = after_scheme.find('/') {
            let authority = &after_scheme[..first_slash];
            let path_part = &after_scheme[first_slash + 1..];
            let dir_part = match path_part.rfind('/') {
                Some(idx) => &path_part[..idx],
                None => "",
            };
            let normalized = normalize_rel_segments(dir_part, target_path, true);
            return Ok(format!(
                "{scheme_and_slash}{authority}/{normalized}{target_suffix}"
            ));
        } else {
            let normalized = normalize_rel_segments("", target_path, true);
            return Ok(format!("{manifest_base}/{normalized}{target_suffix}"));
        }
    }

    // Local filesystem manifest path: resolve relative to parent directory.
    let parent = match manifest_base.rfind('/') {
        Some(idx) => &manifest_base[..=idx],
        None => "",
    };
    let is_abs = parent.starts_with('/');
    let norm = normalize_rel_segments(parent.trim_matches('/'), target_path, is_abs);
    if is_abs {
        Ok(format!("/{norm}{target_suffix}"))
    } else {
        Ok(format!("{norm}{target_suffix}"))
    }
}

use cogzilla_raster::text::normalize_path_segments as normalize_rel_segments;

impl<S: ZarrStore> KerchunkStore<S> {
    /// Expected Zarr version (`V2` unless a v3 `zarr.json` was embedded).
    pub fn version(&self) -> ZarrVersion {
        if self.has_v3_root {
            ZarrVersion::V3
        } else {
            ZarrVersion::V2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codecs::hdf5_fletcher32;
    use crate::hierarchy::MemoryStore;
    use crate::reader::read_chunk_window;

    fn run_async<F: std::future::Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(fut)
    }

    #[test]
    fn kerchunk_v1_parses_templates_base64_relative_uris_interns_and_decodes_fletcher32_zlib() {
        // Two compressed fletcher32+zlib f32 chunks stored contiguously inside a virtual granule.nc,
        // plus one inline base64 chunk and one whole-object chunk.
        let mk_chunk = |vals: [f32; 4]| {
            let mut raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            raw.extend_from_slice(&hdf5_fletcher32(&raw).to_le_bytes());
            cogzilla_codec::compress_zlib(&raw).unwrap()
        };
        let c0 = mk_chunk([1.5, 2.5, 3.5, 4.5]);
        let c1 = mk_chunk([10.5, 20.5, 30.5, 40.5]);
        let c2 = mk_chunk([5.5, 6.5, 7.5, 8.5]);
        let c3 = mk_chunk([50.5, 60.5, 70.5, 80.5]);

        let mut nc_blob = Vec::new();
        nc_blob.extend_from_slice(&c0);
        nc_blob.extend_from_slice(&c1);

        let mut backing = MemoryStore::new();
        backing.insert("https://cdn.example/data/granule.nc", nc_blob);
        backing.insert("https://cdn.example/refs/whole.bin", c3);

        let c2_b64 = format!(
            "base64:{}",
            base64::engine::general_purpose::STANDARD.encode(&c2)
        );
        let zgroup = r#"{"zarr_format":2}"#;
        let zarray = r#"{"zarr_format":2,"shape":[4,4],"chunks":[2,2],"dtype":"<f4","fill_value":"NaN","order":"C","dimension_separator":".","filters":[{"id":"fletcher32"}],"compressor":{"id":"zlib","level":6}}"#;
        let zattrs = r#"{"_ARRAY_DIMENSIONS":["y","x"],"units":"K"}"#;

        let manifest = serde_json::json!({
            "version": 1,
            "templates": {
                "cdn": "https://cdn.example/data"
            },
            "refs": {
                ".zgroup": zgroup,
                "temp/.zarray": zarray,
                "temp/.zattrs": zattrs,
                "temp/0.0": ["{{cdn}}/granule.nc", 0, c0.len()],
                "temp/0.1": ["{{cdn}}/granule.nc", c0.len(), c1.len()],
                "temp/1.0": c2_b64,
                "temp/1.1": ["./whole.bin"]
            }
        });
        let manifest_bytes = serde_json::to_vec(&manifest).unwrap();

        let kstore = KerchunkStore::from_json_bytes(
            backing,
            "https://cdn.example/refs/manifest.json?sig=abc",
            &manifest_bytes,
        )
        .unwrap();

        // Both temp/0.0 and temp/0.1 resolved the same URI and share a single Arc<str>.
        assert_eq!(kstore.unique_external_uris(), 2);
        let loc0 = run_async(kstore.resolve_chunk("temp/0.0")).unwrap().unwrap();
        let loc1 = run_async(kstore.resolve_chunk("temp/0.1")).unwrap().unwrap();
        match (loc0, loc1) {
            (
                ChunkLocation::ByteRange { uri: u0, .. },
                ChunkLocation::ByteRange { uri: u1, .. },
            ) => {
                assert_eq!(u0.as_ref(), "https://cdn.example/data/granule.nc");
                assert!(Arc::ptr_eq(&u0, &u1), "external URIs must be interned");
            }
            other => panic!("unexpected locations: {other:?}"),
        }

        // Open via both direct open_hierarchy() and standard ZarrHierarchy::open()!
        let h_fast = run_async(kstore.open_hierarchy()).unwrap();
        let h_open = run_async(ZarrHierarchy::open(&kstore)).unwrap();
        assert_eq!(h_fast.array("temp").unwrap().shape, vec![4, 4]);
        assert_eq!(h_open.array("temp").unwrap().shape, vec![4, 4]);

        let meta = h_fast.array("temp").unwrap();
        let wb = run_async(read_chunk_window(&kstore, "temp", meta, 0, 0, 4, 4)).unwrap();
        assert_eq!(wb.blocks.len(), 4);
        assert_eq!(wb.blocks[0].as_ref().unwrap().data.get_f32(0), 1.5);
        assert_eq!(wb.blocks[1].as_ref().unwrap().data.get_f32(3), 40.5);
        assert_eq!(wb.blocks[2].as_ref().unwrap().data.get_f32(0), 5.5);
        assert_eq!(wb.blocks[3].as_ref().unwrap().data.get_f32(3), 80.5);
    }

    #[test]
    fn kerchunk_rejects_bad_version_unknown_template_and_preserves_local_ssrf_path() {
        let bad_ver = br#"{"version":2,"refs":{}}"#;
        let err = KerchunkStore::from_json_bytes(
            MemoryStore::new(),
            "https://example.com/refs.json",
            bad_ver,
        )
        .err()
        .unwrap();
        assert!(matches!(err, ZarrError::UnsupportedVersion(2)));

        let bad_tmpl = br#"{"version":1,"refs":{"a/0.0":["{{nope}}/x.nc",0,4]}}"#;
        let err = KerchunkStore::from_json_bytes(
            MemoryStore::new(),
            "https://example.com/refs.json",
            bad_tmpl,
        )
        .err()
        .unwrap();
        assert!(matches!(err, ZarrError::BadField { .. }), "{err}");

        // Absolute local path must NOT be turned into https://example.com/etc/passwd!
        let ssrf = br#"{"version":1,"refs":{"a/0.0":["/etc/passwd",0,16]}}"#;
        let ks = KerchunkStore::from_json_bytes(
            MemoryStore::new(),
            "https://example.com/dir/refs.json",
            ssrf,
        )
        .unwrap();
        let loc = run_async(ks.resolve_chunk("a/0.0")).unwrap().unwrap();
        assert!(matches!(
            loc,
            ChunkLocation::ByteRange { ref uri, .. } if uri.as_ref() == "/etc/passwd"
        ));
    }
}
