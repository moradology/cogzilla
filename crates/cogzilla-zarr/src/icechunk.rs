//! Pure-Rust, `#![forbid(unsafe_code)]` Icechunk repository reader (`v1` & `v2`).
//!
//! Reads versioned Icechunk Zarr v3 repositories (`?snapshot=`, `?branch=`, `?tag=`) directly over
//! [`ZarrStore`] / `cogzilla-io` without pulling the heavy `icechunk` engine crate (`object_store`,
//! `aws-sdk-*`) or an Arrow/FlexBuffers runtime:
//!
//! - Parses Icechunk's 39-byte binary file header (`ICE🧊CHUNK` magic + spec version + file type +
//!   Zstd compression) and decodes `Snapshot`, `Manifest`, and v2 `Repo` FlatBuffer tables with
//!   strictly bounds-checked safe Rust slice access.
//! - Resolves mutable branch tips (`refs/branch.<name>/ref.json` or lexicographically first
//!   sequence file via [`ZarrStore::list_prefix_objects`]), immutable tags (`refs/tag.<name>/ref.json`),
//!   pinned snapshot IDs (`snapshots/<id>`), and v2 consolidated `repo` objects.
//! - Lazily fetches and caches only the `manifests/<id>` objects whose `ManifestRef` coordinate
//!   extents overlap requested chunk keys, routing inline payloads, native `chunks/<id>` byte
//!   ranges, and external virtual chunks through [`VirtualChunkResolver`] (`#710`) while enforcing
//!   `virtual_chunk_containers`, `COGZILLA_ALLOWED_URL_PREFIXES`, and remote-to-local SSRF blocks.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use serde_json::{Map, Value};

use crate::ZarrError;
use crate::codec_primitives::MAX_DECODED_CHUNK_BYTES;
use crate::hierarchy::{BoxFuture, ZarrHierarchy, ZarrNode, ZarrStore};
use crate::store::{
    RangeWithValidator, ShardIndexTail, SuffixWithSize, SuffixWithSizeAndValidator,
};
use crate::virtual_store::{
    ChunkLocation, ChunkTarget, VirtualChunkResolver, check_ranges_overflow, fetch_target_get,
    fetch_target_range, fetch_target_range_validated, fetch_target_range_with_validator,
    fetch_target_ranges_for_key, fetch_target_ranges_for_key_validated,
    fetch_target_shard_index_tail, fetch_target_size, fetch_target_suffix_with_size,
    fetch_target_suffix_with_size_and_validator, is_local_or_non_remote_uri,
};
use crate::{ArrayMeta, GroupMeta};

const ICECHUNK_MAGIC: &[u8] = "ICE\u{1f9ca}CHUNK".as_bytes(); // 12 bytes
const IMPL_NAME_LEN: usize = 24;
const HEADER_LEN: usize = ICECHUNK_MAGIC.len() + IMPL_NAME_LEN + 3; // 39 bytes

const FILE_TYPE_SNAPSHOT: u8 = 1;
const FILE_TYPE_MANIFEST: u8 = 2;
const FILE_TYPE_REPO: u8 = 6;

const COMP_NONE: u8 = 0;
const COMP_ZSTD: u8 = 1;

const DEFAULT_MAX_MANIFEST_BYTES: usize = 32 * 1024 * 1024;
const MAX_CACHED_MANIFESTS: usize = 256;

const CROCKFORD: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";

/// Reference target inside an Icechunk repository.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum IcechunkRef {
    Default,
    Branch(String),
    Tag(String),
    Snapshot(String),
}

impl IcechunkRef {
    /// Parse and validate `(snapshot, branch, tag)` query parameters, rejecting mutually
    /// exclusive combinations or unsafe ref tokens with `ZarrError::InvalidSelection` (`400`).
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

    pub fn is_immutable(&self) -> bool {
        matches!(self, Self::Snapshot(_) | Self::Tag(_))
    }

    pub fn cache_key_suffix(&self) -> String {
        match self {
            Self::Default => "branch:main".to_string(),
            Self::Branch(b) => format!("branch:{b}"),
            Self::Tag(t) => format!("tag:{t}"),
            Self::Snapshot(s) => format!("snapshot:{s}"),
        }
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
            c.is_control()
                || c.is_whitespace()
                || matches!(c, '/' | '\\' | '%' | '?' | '#' | '\0')
        })
    {
        return Err(ZarrError::InvalidSelection {
            detail: format!("invalid Icechunk {kind} {token:?}: contains disallowed characters"),
        });
    }
    Ok(())
}

fn max_manifest_bytes_from_lookup(get: &dyn Fn(&str) -> Option<String>) -> usize {
    const VAR: &str = "COGZILLA_ZARR_MAX_MANIFEST_BYTES";
    let Some(raw) = get(VAR) else {
        return DEFAULT_MAX_MANIFEST_BYTES;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return DEFAULT_MAX_MANIFEST_BYTES;
    }
    match trimmed.parse::<usize>() {
        Ok(n) if (1024..=512 * 1024 * 1024).contains(&n) => n,
        _ => {
            tracing::warn!(
                var = VAR,
                raw = %raw,
                default = DEFAULT_MAX_MANIFEST_BYTES,
                "invalid environment variable (expected integer in 1024..=536870912; using default)"
            );
            DEFAULT_MAX_MANIFEST_BYTES
        }
    }
}

fn max_manifest_bytes() -> usize {
    static MAX_BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_BYTES.get_or_init(|| max_manifest_bytes_from_lookup(&|k| std::env::var(k).ok()))
}

/// Encode raw bytes (`[u8; 8]` / `[u8; 12]`) using unpadded uppercase Crockford Base32, matching
/// `icechunk-format` (`base32::Alphabet::Crockford`).
pub fn encode_crockford(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity((bytes.len() * 8).div_ceil(5));
    let mut bit_buf: u32 = 0;
    let mut bits = 0u8;
    for &b in bytes {
        bit_buf = (bit_buf << 8) | u32::from(b);
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            let idx = ((bit_buf >> bits) & 0x1F) as usize;
            out.push(CROCKFORD[idx] as char);
        }
    }
    if bits > 0 {
        let idx = ((bit_buf << (5 - bits)) & 0x1F) as usize;
        out.push(CROCKFORD[idx] as char);
    }
    out
}

/// Unwrap the 39-byte Icechunk binary file header and decompress Zstd payloads if configured.
pub fn unwrap_icechunk_file(
    raw: &[u8],
    expected_file_type: u8,
) -> Result<(u8, Vec<u8>), ZarrError> {
    if raw.len() < HEADER_LEN || !raw.starts_with(ICECHUNK_MAGIC) {
        return Err(ZarrError::BadField {
            field: "icechunk.header",
            detail: "missing or invalid ICECHUNK binary file header".into(),
        });
    }
    let spec_version = raw[ICECHUNK_MAGIC.len() + IMPL_NAME_LEN];
    if spec_version != 1 && spec_version != 2 {
        return Err(ZarrError::UnsupportedVersion(u64::from(spec_version)));
    }
    let file_type = raw[ICECHUNK_MAGIC.len() + IMPL_NAME_LEN + 1];
    if file_type != expected_file_type {
        return Err(ZarrError::BadField {
            field: "icechunk.file_type",
            detail: format!("expected Icechunk file type {expected_file_type}, got {file_type}"),
        });
    }
    let comp = raw[ICECHUNK_MAGIC.len() + IMPL_NAME_LEN + 2];
    let payload = &raw[HEADER_LEN..];
    let cap = max_manifest_bytes();
    let decoded = match comp {
        COMP_NONE => {
            if payload.len() > cap {
                return Err(ZarrError::CapExceeded {
                    kind: "icechunk_manifest_bytes",
                    computed: payload.len(),
                    cap,
                });
            }
            payload.to_vec()
        }
        COMP_ZSTD => cogzilla_codec::zstd_to_vec(payload, cap).map_err(|e| ZarrError::Codec {
            codec: "zstd".into(),
            chunk_key: "icechunk_metadata".into(),
            detail: e.to_string(),
        })?,
        other => {
            return Err(ZarrError::UnsupportedCodec {
                codec: format!("icechunk_compression_{other}"),
                chunk_key: "icechunk_metadata".into(),
                supported: "none, zstd",
            });
        }
    };
    Ok((spec_version, decoded))
}

// ============================================================================
// Minimal, safe, zero-unsafe FlatBuffers reader for Icechunk tables
// ============================================================================

#[derive(Clone, Copy)]
struct FbTable<'a> {
    buf: &'a [u8],
    pos: usize,
}

fn fb_err(detail: impl Into<String>) -> ZarrError {
    ZarrError::BadField {
        field: "icechunk.flatbuffer",
        detail: detail.into(),
    }
}

fn rd_u16(buf: &[u8], off: usize) -> Result<u16, ZarrError> {
    let b = buf
        .get(off..)
        .and_then(|s| s.first_chunk::<2>())
        .ok_or_else(|| fb_err("unexpected EOF reading u16"))?;
    Ok(u16::from_le_bytes(*b))
}

fn rd_i32(buf: &[u8], off: usize) -> Result<i32, ZarrError> {
    let b = buf
        .get(off..)
        .and_then(|s| s.first_chunk::<4>())
        .ok_or_else(|| fb_err("unexpected EOF reading i32"))?;
    Ok(i32::from_le_bytes(*b))
}

fn rd_u32(buf: &[u8], off: usize) -> Result<u32, ZarrError> {
    let b = buf
        .get(off..)
        .and_then(|s| s.first_chunk::<4>())
        .ok_or_else(|| fb_err("unexpected EOF reading u32"))?;
    Ok(u32::from_le_bytes(*b))
}

fn rd_u64(buf: &[u8], off: usize) -> Result<u64, ZarrError> {
    let b = buf
        .get(off..)
        .and_then(|s| s.first_chunk::<8>())
        .ok_or_else(|| fb_err("unexpected EOF reading u64"))?;
    Ok(u64::from_le_bytes(*b))
}

impl<'a> FbTable<'a> {
    fn root(buf: &'a [u8]) -> Result<Self, ZarrError> {
        let root_off = rd_u32(buf, 0)? as usize;
        if root_off >= buf.len() {
            return Err(fb_err("root offset out of bounds"));
        }
        Ok(Self { buf, pos: root_off })
    }

    fn field_loc(&self, vt: usize) -> Result<Option<usize>, ZarrError> {
        let vtable_rel = rd_i32(self.buf, self.pos)? as isize;
        let vt_pos = (self.pos as isize)
            .checked_sub(vtable_rel)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| fb_err("invalid vtable offset"))?;
        let vt_len = rd_u16(self.buf, vt_pos)? as usize;
        if vt + 2 > vt_len {
            return Ok(None);
        }
        let f_off = rd_u16(self.buf, vt_pos + vt)? as usize;
        if f_off == 0 {
            return Ok(None);
        }
        let loc = self
            .pos
            .checked_add(f_off)
            .filter(|&p| p < self.buf.len())
            .ok_or_else(|| fb_err("field offset out of bounds"))?;
        Ok(Some(loc))
    }

    fn u8_field(&self, vt: usize, default: u8) -> Result<u8, ZarrError> {
        Ok(match self.field_loc(vt)? {
            Some(loc) => *self.buf.get(loc).ok_or_else(|| fb_err("u8 EOF"))?,
            None => default,
        })
    }

    fn u32_field(&self, vt: usize, default: u32) -> Result<u32, ZarrError> {
        match self.field_loc(vt)? {
            Some(loc) => rd_u32(self.buf, loc),
            None => Ok(default),
        }
    }

    fn u64_field(&self, vt: usize, default: u64) -> Result<u64, ZarrError> {
        match self.field_loc(vt)? {
            Some(loc) => rd_u64(self.buf, loc),
            None => Ok(default),
        }
    }

    fn bytes_inline<const N: usize>(&self, vt: usize) -> Result<Option<[u8; N]>, ZarrError> {
        let Some(loc) = self.field_loc(vt)? else {
            return Ok(None);
        };
        let arr = *self
            .buf
            .get(loc..)
            .and_then(|s| s.first_chunk::<N>())
            .ok_or_else(|| fb_err("inline struct EOF"))?;
        Ok(Some(arr))
    }

    fn indirect(&self, vt: usize) -> Result<Option<usize>, ZarrError> {
        let Some(loc) = self.field_loc(vt)? else {
            return Ok(None);
        };
        let rel = rd_u32(self.buf, loc)? as usize;
        let target = loc
            .checked_add(rel)
            .filter(|&t| t < self.buf.len())
            .ok_or_else(|| fb_err("indirect target out of bounds"))?;
        Ok(Some(target))
    }

    fn str_field(&self, vt: usize) -> Result<Option<&'a str>, ZarrError> {
        let Some(s_pos) = self.indirect(vt)? else {
            return Ok(None);
        };
        let len = rd_u32(self.buf, s_pos)? as usize;
        let raw = self
            .buf
            .get(s_pos + 4..s_pos + 4 + len)
            .ok_or_else(|| fb_err("string out of bounds"))?;
        std::str::from_utf8(raw)
            .map(Some)
            .map_err(|e| fb_err(format!("invalid UTF-8 string: {e}")))
    }

    fn byte_vec_field(&self, vt: usize) -> Result<Option<&'a [u8]>, ZarrError> {
        let Some(v_pos) = self.indirect(vt)? else {
            return Ok(None);
        };
        let len = rd_u32(self.buf, v_pos)? as usize;
        let raw = self
            .buf
            .get(v_pos + 4..v_pos + 4 + len)
            .ok_or_else(|| fb_err("byte vector out of bounds"))?;
        Ok(Some(raw))
    }

    fn u32_vec_field(&self, vt: usize) -> Result<Vec<u32>, ZarrError> {
        let Some(v_pos) = self.indirect(vt)? else {
            return Ok(Vec::new());
        };
        let len = rd_u32(self.buf, v_pos)? as usize;
        if v_pos + 4 + len.saturating_mul(4) > self.buf.len() {
            return Err(fb_err("u32 vector out of bounds"));
        }
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(rd_u32(self.buf, v_pos + 4 + i * 4)?);
        }
        Ok(out)
    }

    fn table_field(&self, vt: usize) -> Result<Option<FbTable<'a>>, ZarrError> {
        Ok(self.indirect(vt)?.map(|pos| FbTable {
            buf: self.buf,
            pos,
        }))
    }

    fn table_vec_field(&self, vt: usize) -> Result<Vec<FbTable<'a>>, ZarrError> {
        let Some(v_pos) = self.indirect(vt)? else {
            return Ok(Vec::new());
        };
        let len = rd_u32(self.buf, v_pos)? as usize;
        if v_pos + 4 + len.saturating_mul(4) > self.buf.len() {
            return Err(fb_err("table vector out of bounds"));
        }
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let slot = v_pos + 4 + i * 4;
            let rel = rd_u32(self.buf, slot)? as usize;
            let target = slot
                .checked_add(rel)
                .filter(|&t| t < self.buf.len())
                .ok_or_else(|| fb_err("table vector elem out of bounds"))?;
            out.push(FbTable {
                buf: self.buf,
                pos: target,
            });
        }
        Ok(out)
    }

    fn struct_vec_slice(&self, vt: usize, elem_size: usize) -> Result<Vec<&'a [u8]>, ZarrError> {
        let Some(v_pos) = self.indirect(vt)? else {
            return Ok(Vec::new());
        };
        let len = rd_u32(self.buf, v_pos)? as usize;
        let total = len
            .checked_mul(elem_size)
            .and_then(|n| (v_pos + 4 + n <= self.buf.len()).then_some(n))
            .ok_or_else(|| fb_err("struct vector out of bounds"))?;
        let base = &self.buf[v_pos + 4..v_pos + 4 + total];
        Ok(base.chunks_exact(elem_size).collect())
    }
}

// ============================================================================
// Decoded Snapshot / Manifest / Repo structures
// ============================================================================

#[derive(Debug, Clone)]
struct ManifestRefEntry {
    manifest_id: String,
    extents: Vec<(u32, u32)>, // half-open [from, to) per dimension
}

impl ManifestRefEntry {
    fn contains(&self, coords: &[u32]) -> bool {
        if self.extents.is_empty() {
            return true;
        }
        if self.extents.len() != coords.len() {
            return false;
        }
        self.extents
            .iter()
            .zip(coords.iter())
            .all(|(&(from, to), &c)| c >= from && c < to)
    }
}

#[derive(Debug, Clone)]
enum DecodedChunkRef {
    Inline(Vec<u8>),
    Native {
        chunk_id: String,
        offset: u64,
        length: u64,
    },
    Virtual {
        location: String,
        offset: u64,
        length: u64,
    },
}

#[derive(Debug, Clone)]
struct ParsedSnapshot {
    snapshot_id: String,
    nodes: BTreeMap<String, ZarrNode>,
    array_docs: HashMap<String, Value>,
    array_node_ids: HashMap<String, [u8; 8]>,
    array_manifests: HashMap<String, Vec<ManifestRefEntry>>,
}

type NodeChunkMap = HashMap<[u8; 8], HashMap<Vec<u32>, DecodedChunkRef>>;

fn normalize_icechunk_node_path(raw: &str) -> String {
    raw.trim_matches('/').to_string()
}

fn synthesize_array_meta(
    user_data: &[u8],
    shape: &[u64],
    chunk_counts: &[u32],
    dim_names: Option<Vec<String>>,
) -> Result<(ArrayMeta, Value), ZarrError> {
    let mut val: Value = if user_data.is_empty() {
        serde_json::json!({})
    } else {
        serde_json::from_slice(user_data)?
    };
    let obj = val.as_object_mut().ok_or(ZarrError::BadField {
        field: "node.user_data",
        detail: "Icechunk array user_data must be a JSON object".into(),
    })?;
    if obj.get("zarr_format").and_then(Value::as_u64).is_none() {
        obj.insert("zarr_format".into(), serde_json::json!(3));
    }
    obj.insert("node_type".into(), serde_json::json!("array"));
    if !obj.contains_key("shape") && !shape.is_empty() {
        obj.insert("shape".into(), serde_json::json!(shape));
    }
    if !obj.contains_key("chunk_grid") && !shape.is_empty() && shape.len() == chunk_counts.len() {
        let cshape: Vec<u64> = shape
            .iter()
            .zip(chunk_counts.iter())
            .map(|(&s, &nc)| if nc == 0 { s.max(1) } else { s.div_ceil(u64::from(nc)).max(1) })
            .collect();
        obj.insert(
            "chunk_grid".into(),
            serde_json::json!({
                "name": "regular",
                "configuration": { "chunk_shape": cshape }
            }),
        );
    }
    if !obj.contains_key("dimension_names")
        && let Some(names) = dim_names
    {
        obj.insert("dimension_names".into(), serde_json::json!(names));
    }
    let meta = ArrayMeta::from_v3_value_listed(&val)?;
    Ok((meta, val))
}

fn parse_group_meta(user_data: &[u8]) -> Result<GroupMeta, ZarrError> {
    if user_data.is_empty() {
        return Ok(GroupMeta::default());
    }
    let val: Value = serde_json::from_slice(user_data)?;
    let attrs = if let Some(a) = val.get("attributes").and_then(Value::as_object) {
        a.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
    } else if let Some(obj) = val.as_object() {
        let mut m = BTreeMap::new();
        for (k, v) in obj {
            if !matches!(k.as_str(), "zarr_format" | "node_type" | "consolidated_metadata") {
                m.insert(k.clone(), v.clone());
            }
        }
        m
    } else {
        BTreeMap::new()
    };
    Ok(GroupMeta { attributes: attrs })
}

fn parse_snapshot_bytes(raw: &[u8]) -> Result<ParsedSnapshot, ZarrError> {
    let (_, decoded) = unwrap_icechunk_file(raw, FILE_TYPE_SNAPSHOT)?;
    let root = FbTable::root(&decoded)?;
    let id_bytes = root
        .bytes_inline::<12>(4)?
        .ok_or_else(|| fb_err("Snapshot missing id"))?;
    let snapshot_id = encode_crockford(&id_bytes);

    let mut nodes = BTreeMap::new();
    let mut array_docs = HashMap::new();
    let mut array_node_ids = HashMap::new();
    let mut array_manifests = HashMap::new();

    for node_tab in root.table_vec_field(8)? {
        let node_id = node_tab
            .bytes_inline::<8>(4)?
            .ok_or_else(|| fb_err("NodeSnapshot missing id"))?;
        let raw_path = node_tab
            .str_field(6)?
            .ok_or_else(|| fb_err("NodeSnapshot missing path"))?;
        let path = normalize_icechunk_node_path(raw_path);
        let user_data = node_tab.byte_vec_field(8)?.unwrap_or(&[]);
        let node_data_type = node_tab.u8_field(10, 0)?;

        match node_data_type {
            1 => {
                // NodeData::Array
                let arr_tab = node_tab
                    .table_field(12)?
                    .ok_or_else(|| fb_err("Array node missing node_data"))?;
                let mut shape = Vec::new();
                let mut chunk_counts = Vec::new();
                let shape_v2 = arr_tab.table_vec_field(10)?;
                if !shape_v2.is_empty() {
                    for ds in shape_v2 {
                        shape.push(ds.u64_field(4, 0)?);
                        chunk_counts.push(ds.u32_field(6, 0)?);
                    }
                } else {
                    for s_bytes in arr_tab.struct_vec_slice(4, 16)? {
                        shape.push(rd_u64(s_bytes, 0)?);
                        chunk_counts.push(rd_u32(s_bytes, 8)?);
                    }
                }
                let dim_names_tabs = arr_tab.table_vec_field(6)?;
                let dim_names = if dim_names_tabs.is_empty() {
                    None
                } else {
                    let mut names = Vec::with_capacity(dim_names_tabs.len());
                    for dn in dim_names_tabs {
                        names.push(dn.str_field(4)?.unwrap_or("").to_string());
                    }
                    Some(names)
                };

                let mut mrefs = Vec::new();
                for mr in arr_tab.table_vec_field(8)? {
                    let mid_bytes = mr
                        .bytes_inline::<12>(4)?
                        .ok_or_else(|| fb_err("ManifestRef missing object_id"))?;
                    let manifest_id = encode_crockford(&mid_bytes);
                    let mut extents = Vec::new();
                    for ex_bytes in mr.struct_vec_slice(6, 8)? {
                        extents.push((rd_u32(ex_bytes, 0)?, rd_u32(ex_bytes, 4)?));
                    }
                    mrefs.push(ManifestRefEntry {
                        manifest_id,
                        extents,
                    });
                }

                let (meta, doc) = synthesize_array_meta(user_data, &shape, &chunk_counts, dim_names)?;
                nodes.insert(path.clone(), ZarrNode::Array(meta));
                array_docs.insert(path.clone(), doc);
                array_node_ids.insert(path.clone(), node_id);
                array_manifests.insert(path, mrefs);
            }
            2 => {
                // NodeData::Group
                let gmeta = parse_group_meta(user_data)?;
                nodes.insert(path, ZarrNode::Group(gmeta));
            }
            other => {
                return Err(fb_err(format!("unexpected NodeData discriminant {other}")));
            }
        }
    }

    Ok(ParsedSnapshot {
        snapshot_id,
        nodes,
        array_docs,
        array_node_ids,
        array_manifests,
    })
}

fn parse_manifest_bytes(raw: &[u8]) -> Result<NodeChunkMap, ZarrError> {
    let (_, decoded) = unwrap_icechunk_file(raw, FILE_TYPE_MANIFEST)?;
    let root = FbTable::root(&decoded)?;
    let mut out: NodeChunkMap = HashMap::new();

    for arr_tab in root.table_vec_field(6)? {
        let node_id = arr_tab
            .bytes_inline::<8>(4)?
            .ok_or_else(|| fb_err("ArrayManifest missing node_id"))?;
        let mut chunks = HashMap::new();
        for cref in arr_tab.table_vec_field(6)? {
            let coords = cref.u32_vec_field(4)?;
            let payload = if let Some(inline) = cref.byte_vec_field(6)? {
                DecodedChunkRef::Inline(inline.to_vec())
            } else if let Some(cid) = cref.bytes_inline::<12>(12)? {
                DecodedChunkRef::Native {
                    chunk_id: encode_crockford(&cid),
                    offset: cref.u64_field(8, 0)?,
                    length: cref.u64_field(10, 0)?,
                }
            } else if let Some(loc) = cref.str_field(14)? {
                DecodedChunkRef::Virtual {
                    location: loc.to_string(),
                    offset: cref.u64_field(8, 0)?,
                    length: cref.u64_field(10, 0)?,
                }
            } else if cref.byte_vec_field(20)?.is_some() {
                return Err(ZarrError::UnsupportedCodec {
                    codec: "icechunk_compressed_location_dict".into(),
                    chunk_key: format!("{coords:?}"),
                    supported: "plain location strings, native chunk refs, inline chunks",
                });
            } else {
                continue;
            };
            chunks.insert(coords, payload);
        }
        out.insert(node_id, chunks);
    }
    Ok(out)
}

fn parse_repo_info_ref(raw: &[u8], ref_spec: &IcechunkRef) -> Result<Option<String>, ZarrError> {
    let (_, decoded) = unwrap_icechunk_file(raw, FILE_TYPE_REPO)?;
    let root = FbTable::root(&decoded)?;
    let snap_tabs = root.table_vec_field(12)?;
    let lookup = |vec_vt: usize, name: &str| -> Result<Option<String>, ZarrError> {
        for r in root.table_vec_field(vec_vt)? {
            if r.str_field(4)? == Some(name) {
                let idx = r.u32_field(6, u32::MAX)? as usize;
                let Some(s) = snap_tabs.get(idx) else {
                    return Err(fb_err("Repo Ref snapshot_index out of bounds"));
                };
                if let Some(id_bytes) = s.bytes_inline::<12>(4)? {
                    return Ok(Some(encode_crockford(&id_bytes)));
                }
            }
        }
        Ok(None)
    };
    match ref_spec {
        IcechunkRef::Default => lookup(8, "main"),
        IcechunkRef::Branch(name) => lookup(8, name),
        IcechunkRef::Tag(name) => lookup(6, name),
        IcechunkRef::Snapshot(s) => Ok(Some(s.clone())),
    }
}

fn parse_ref_json_snapshot(bytes: &[u8], key: &str) -> Result<String, ZarrError> {
    let val: Value = serde_json::from_slice(bytes)?;
    let snap = val
        .get("snapshot")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ZarrError::BadField {
            field: "snapshot",
            detail: format!("Icechunk ref object {key:?} missing 'snapshot' string"),
        })?;
    validate_ref_token("snapshot", snap)?;
    Ok(snap.to_string())
}

/// Extract optional `url_prefix` strings from `config.yaml` under `virtual_chunk_containers`.
fn parse_vcc_prefixes_from_config_yaml(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_vcc = false;
    let mut vcc_indent = 0usize;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        if let Some(rest) = trimmed.strip_prefix("virtual_chunk_containers:") {
            if rest.trim() == "[]" || rest.trim() == "{}" {
                in_vcc = false;
            } else {
                in_vcc = true;
                vcc_indent = indent;
            }
            continue;
        }
        if in_vcc {
            if indent <= vcc_indent && !trimmed.starts_with('-') {
                in_vcc = false;
                continue;
            }
            let after_dash = trimmed.trim_start_matches('-').trim_start();
            if let Some(val) = after_dash
                .strip_prefix("url_prefix:")
                .or_else(|| after_dash.strip_prefix("prefix:"))
            {
                let cleaned = val
                    .trim()
                    .trim_matches(|c| c == '"' || c == '\'')
                    .to_string();
                if !cleaned.is_empty() {
                    out.push(cleaned);
                }
            }
        }
    }
    out
}

/// Probe whether `store` looks like an Icechunk repository (used to distinguish plain Zarr stores
/// cleanly with zero false positives).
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

/// Resolve an [`IcechunkRef`] to a concrete `snapshot_id` (`refs/`, `list_prefix_objects`, or
/// v2 `repo`).
pub async fn resolve_snapshot_id(
    store: &dyn ZarrStore,
    ref_spec: &IcechunkRef,
) -> Result<String, ZarrError> {
    match ref_spec {
        IcechunkRef::Snapshot(s) => Ok(s.clone()),
        IcechunkRef::Tag(name) => {
            if store
                .get(&format!("refs/tag.{name}/ref.json.deleted"))
                .await?
                .is_some()
            {
                return Err(ZarrError::NotFound {
                    key: format!("refs/tag.{name}"),
                });
            }
            let key = format!("refs/tag.{name}/ref.json");
            if let Some(bytes) = store.get(&key).await? {
                return parse_ref_json_snapshot(&bytes, &key);
            }
            if let Some(repo_raw) = store.get("repo").await?
                && let Some(snap) = parse_repo_info_ref(&repo_raw, ref_spec)?
            {
                return Ok(snap);
            }
            Err(ZarrError::NotFound { key })
        }
        IcechunkRef::Branch(_) | IcechunkRef::Default => {
            let branch = match ref_spec {
                IcechunkRef::Branch(b) => b.as_str(),
                _ => "main",
            };
            let ref_json_key = format!("refs/branch.{branch}/ref.json");
            if let Some(bytes) = store.get(&ref_json_key).await? {
                return parse_ref_json_snapshot(&bytes, &ref_json_key);
            }
            let prefix = format!("refs/branch.{branch}/");
            match store.list_prefix_objects(&prefix, 64).await {
                Ok(Some(mut keys)) => {
                    keys.sort();
                    if let Some(first_json) = keys
                        .into_iter()
                        .find(|k| k.ends_with(".json") && !k.ends_with(".deleted"))
                    {
                        let full_key = format!("{prefix}{first_json}");
                        let Some(bytes) = store.get(&full_key).await? else {
                            return Err(ZarrError::NotFound { key: full_key });
                        };
                        return parse_ref_json_snapshot(&bytes, &full_key);
                    }
                }
                Ok(None) | Err(ZarrError::UnsupportedOperation { .. }) => {
                    if let Some(repo_raw) = store.get("repo").await?
                        && let Some(snap) = parse_repo_info_ref(&repo_raw, ref_spec)?
                    {
                        return Ok(snap);
                    }
                    if matches!(ref_spec, IcechunkRef::Branch(_)) {
                        return Err(ZarrError::UnsupportedOperation {
                            detail: format!(
                                "cannot list Icechunk branch '{branch}' over plain HTTP(S) without prefix listing or v2 repo index; specify an explicit snapshot or tag, or use s3:// / gs:// / az://"
                            ),
                        });
                    }
                }
                Err(e) => return Err(e),
            }
            if let Some(repo_raw) = store.get("repo").await?
                && let Some(snap) = parse_repo_info_ref(&repo_raw, ref_spec)?
            {
                return Ok(snap);
            }
            Err(ZarrError::NotFound {
                key: format!("refs/branch.{branch}"),
            })
        }
    }
}

struct BoundedManifestCache {
    order: VecDeque<String>,
    map: HashMap<String, Arc<NodeChunkMap>>,
}

impl BoundedManifestCache {
    fn new() -> Self {
        Self {
            order: VecDeque::new(),
            map: HashMap::new(),
        }
    }

    fn get(&self, id: &str) -> Option<Arc<NodeChunkMap>> {
        self.map.get(id).cloned()
    }

    fn insert(&mut self, id: String, parsed: Arc<NodeChunkMap>) {
        if self.map.contains_key(&id) {
            return;
        }
        while self.map.len() >= MAX_CACHED_MANIFESTS
            && let Some(old) = self.order.pop_front()
        {
            self.map.remove(&old);
        }
        self.order.push_back(id.clone());
        self.map.insert(id, parsed);
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// [`ZarrStore`] + [`VirtualChunkResolver`] backed by a pinned snapshot of an Icechunk repo.
pub struct IcechunkStore {
    backing: Arc<dyn ZarrStore>,
    snapshot: ParsedSnapshot,
    hierarchy: Arc<ZarrHierarchy>,
    allowed_vcc_prefixes: Vec<String>,
    config_fingerprint: String,
    manifests: Mutex<BoundedManifestCache>,
}

impl std::fmt::Debug for IcechunkStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IcechunkStore")
            .field("snapshot_id", &self.snapshot.snapshot_id)
            .field("allowed_vcc_prefixes", &self.allowed_vcc_prefixes)
            .field("config_fingerprint", &self.config_fingerprint)
            .finish_non_exhaustive()
    }
}

impl IcechunkStore {
    /// Compute a deterministic fingerprint for raw `config.yaml` bytes (or `None` when absent).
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
    /// fingerprint and parsed virtual-chunk container policy are guaranteed to derive from the
    /// exact same bytes (#1703).
    pub async fn open_snapshot_with_config_bytes(
        backing: Arc<dyn ZarrStore>,
        snapshot_id: &str,
        config_yaml: Option<&[u8]>,
    ) -> Result<Arc<Self>, ZarrError> {
        validate_ref_token("snapshot", snapshot_id)?;
        let snap_key = format!("snapshots/{snapshot_id}");
        let snap_raw = backing
            .get(&snap_key)
            .await?
            .ok_or(ZarrError::NotFound { key: snap_key })?;
        let snapshot = parse_snapshot_bytes(&snap_raw)?;
        let hierarchy = Arc::new(ZarrHierarchy::from_v3_nodes(snapshot.nodes.clone()));
        let config_fingerprint = Self::config_yaml_fingerprint(config_yaml);
        let allowed_vcc_prefixes = match config_yaml {
            Some(cfg_bytes) => {
                let text = String::from_utf8_lossy(cfg_bytes);
                parse_vcc_prefixes_from_config_yaml(&text)
            }
            None => Vec::new(),
        };
        #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
        let store = Arc::new(Self {
            backing,
            snapshot,
            hierarchy,
            allowed_vcc_prefixes,
            config_fingerprint,
            manifests: Mutex::new(BoundedManifestCache::new()),
        });
        Ok(store)
    }

    /// Resolve `ref_spec` and open the resulting snapshot in one call.
    pub async fn open(
        backing: Arc<dyn ZarrStore>,
        ref_spec: &IcechunkRef,
    ) -> Result<Arc<Self>, ZarrError> {
        let snapshot_id = resolve_snapshot_id(&*backing, ref_spec).await?;
        Self::open_snapshot(backing, &snapshot_id).await
    }

    pub fn snapshot_id(&self) -> &str {
        &self.snapshot.snapshot_id
    }

    pub fn hierarchy(&self) -> Arc<ZarrHierarchy> {
        Arc::clone(&self.hierarchy)
    }

    fn parse_chunk_key(&self, key: &str) -> Option<(String, Vec<u32>)> {
        let norm = key.trim_matches('/');
        if norm == "c" {
            return self
                .snapshot
                .array_node_ids
                .contains_key("")
                .then(|| (String::new(), Vec::new()));
        }
        if let Some(rest) = norm.strip_prefix("c/") {
            let coords = parse_u32_coords(rest)?;
            return self
                .snapshot
                .array_node_ids
                .contains_key("")
                .then_some((String::new(), coords));
        }
        if let Some(array_path) = norm.strip_suffix("/c") {
            return self
                .snapshot
                .array_node_ids
                .contains_key(array_path)
                .then(|| (array_path.to_string(), Vec::new()));
        }
        if let Some((array_path, tail)) = norm.rsplit_once("/c/") {
            let coords = parse_u32_coords(tail)?;
            return self
                .snapshot
                .array_node_ids
                .contains_key(array_path)
                .then(|| (array_path.to_string(), coords));
        }
        None
    }

    async fn load_manifest(&self, manifest_id: &str) -> Result<Arc<NodeChunkMap>, ZarrError> {
        if let Some(hit) = self
            .manifests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(manifest_id)
        {
            return Ok(hit);
        }
        let mkey = format!("manifests/{manifest_id}");
        let raw = self
            .backing
            .get(&mkey)
            .await?
            .ok_or(ZarrError::NotFound { key: mkey })?;
        let parsed = Arc::new(parse_manifest_bytes(&raw)?);
        self.manifests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(manifest_id.to_string(), Arc::clone(&parsed));
        Ok(parsed)
    }

    fn authorize_external_uri(&self, uri: &str) -> Result<(), ZarrError> {
        if !self.allowed_vcc_prefixes.is_empty()
            && !self
                .allowed_vcc_prefixes
                .iter()
                .any(|p| vcc_prefix_matches(p.as_str(), uri))
        {
            return Err(ZarrError::Forbidden(uri.to_string()));
        }
        if self.backing.is_remote_store() && is_local_or_non_remote_uri(uri) {
            return Err(ZarrError::Forbidden(uri.to_string()));
        }
        self.backing.check_external_uri(uri)
    }

    async fn lookup_chunk_ref(&self, key: &str) -> Result<Option<DecodedChunkRef>, ZarrError> {
        let Some((array_path, coords)) = self.parse_chunk_key(key) else {
            return Ok(None);
        };
        let Some(&node_id) = self.snapshot.array_node_ids.get(&array_path) else {
            return Ok(None);
        };
        let Some(mrefs) = self.snapshot.array_manifests.get(&array_path) else {
            return Ok(None);
        };
        for mref in mrefs {
            if !mref.contains(&coords) {
                continue;
            }
            let manifest = self.load_manifest(&mref.manifest_id).await?;
            if let Some(cref) = manifest.get(&node_id).and_then(|m| m.get(&coords)) {
                return Ok(Some(cref.clone()));
            }
        }
        Ok(None)
    }
}

fn decode_percent_once(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(h1), Some(h2)) = (
                (b[i + 1] as char).to_digit(16),
                (b[i + 2] as char).to_digit(16),
            )
        {
            let byte = ((h1 << 4) | h2) as u8;
            if byte.is_ascii() {
                out.push(byte as char);
                i += 3;
                continue;
            }
        }
        out.push(b[i] as char);
        i += 1;
    }
    out
}

/// Boundary-aware virtual-chunk-container prefix match:
/// - Rejects control characters, `..` path segments, backslashes, and percent-encoded
///   traversal sequences (`%2e`, `%2f`, `%5c`, including double-encoded variants).
/// - Requires `uri` to match `prefix` at a clean boundary (exact match, `prefix` ends with `/`,
///   or the next character in `uri` is `/`, `?`, or `#`), so `s3://bucket` never matches
///   `s3://bucket-other/a.tif`.
fn vcc_prefix_matches(prefix: &str, uri: &str) -> bool {
    if prefix.is_empty() || uri.bytes().any(|b| b <= 0x1f || b == 0x7f) {
        return false;
    }
    let is_http = uri.starts_with("http://") || uri.starts_with("https://");
    let inspect = if is_http {
        uri.split(['?', '#']).next().unwrap_or(uri)
    } else {
        uri
    };
    let mut cur = inspect.to_string();
    for _ in 0..3 {
        if cur.bytes().any(|b| b <= 0x1f || b == 0x7f) || cur.contains('\\') {
            return false;
        }
        let lower = cur.to_ascii_lowercase();
        if lower.contains("%2e") || lower.contains("%2f") || lower.contains("%5c") {
            return false;
        }
        if cur.split(['/', '\\']).any(|seg| seg == "..") {
            return false;
        }
        let next = decode_percent_once(&cur);
        if next == cur {
            break;
        }
        cur = next;
    }
    match uri.strip_prefix(prefix) {
        Some(rest) => {
            rest.is_empty()
                || prefix.ends_with('/')
                || rest.starts_with('/')
                || rest.starts_with('?')
                || rest.starts_with('#')
        }
        None => false,
    }
}

fn parse_u32_coords(tail: &str) -> Option<Vec<u32>> {
    tail.split('/')
        .map(|s| s.parse::<u32>().ok())
        .collect::<Option<Vec<u32>>>()
}

impl IcechunkStore {
    async fn resolve_target(&self, key: &str) -> Result<Option<ChunkTarget>, ZarrError> {
        let norm = key.trim_matches('/');
        if let Some(rest) = norm.strip_prefix("__icechunk_native__/") {
            let mut parts = rest.splitn(3, '/');
            if let (Some(cid), Some(off_s), Some(len_s)) =
                (parts.next(), parts.next(), parts.next())
                && let (Ok(offset), Ok(length)) = (off_s.parse::<u64>(), len_s.parse::<u64>())
            {
                return Ok(Some(ChunkTarget::StoreByteRange {
                    key: format!("chunks/{cid}"),
                    offset,
                    length,
                }));
            }
        }
        if norm.ends_with("/zarr.json") || norm == "zarr.json" {
            let node_path = norm.strip_suffix("/zarr.json").unwrap_or("");
            if let Some(ZarrNode::Group(group)) = self.snapshot.nodes.get(node_path) {
                let json = node_to_v3_json(group);
                return Ok(Some(ChunkTarget::Inline(serde_json::to_vec(&json)?)));
            }
            let json = self.snapshot.array_docs.get(node_path);
            return Ok(json
                .map(serde_json::to_vec)
                .transpose()?
                .map(ChunkTarget::Inline));
        }
        let Some(cref) = self.lookup_chunk_ref(key).await? else {
            return Ok(None);
        };
        let target = match cref {
            DecodedChunkRef::Inline(b) => ChunkTarget::Inline(b),
            DecodedChunkRef::Native {
                chunk_id,
                offset,
                length,
            } => ChunkTarget::StoreByteRange {
                key: format!("chunks/{chunk_id}"),
                offset,
                length,
            },
            DecodedChunkRef::Virtual {
                location,
                offset,
                length,
            } => ChunkTarget::ExternalByteRange {
                uri: location.into(),
                offset,
                length,
            },
        };
        Ok(Some(target))
    }
}

impl VirtualChunkResolver for IcechunkStore {
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
        Box::pin(async move {
            let Some(cref) = self.lookup_chunk_ref(key).await? else {
                return Ok(None);
            };
            let loc = match cref {
                DecodedChunkRef::Inline(b) => ChunkLocation::Inline(b),
                DecodedChunkRef::Native {
                    chunk_id,
                    offset,
                    length,
                } => ChunkLocation::StoreKey(format!("__icechunk_native__/{chunk_id}/{offset}/{length}")),
                DecodedChunkRef::Virtual {
                    location,
                    offset,
                    length,
                } => {
                    self.authorize_external_uri(&location)?;
                    ChunkLocation::ByteRange {
                        uri: location.into(),
                        offset,
                        length,
                    }
                }
            };
            Ok(Some(loc))
        })
    }
}

impl ZarrStore for IcechunkStore {
    fn has_decoded_chunk_cache(&self) -> bool {
        self.backing.has_decoded_chunk_cache()
    }

    fn decoded_chunk_generation(&self) -> u64 {
        self.backing.decoded_chunk_generation()
    }

    fn get_decoded_chunk(&self, key: &str) -> Option<Arc<Vec<u8>>> {
        let scoped = format!(
            "icechunk/{}/{}/{key}",
            self.snapshot_id(),
            self.config_fingerprint
        );
        self.backing.get_decoded_chunk(&scoped)
    }

    fn get_decoded_chunk_at(&self, key: &str, generation: u64) -> Option<Arc<Vec<u8>>> {
        let scoped = format!(
            "icechunk/{}/{}/{key}",
            self.snapshot_id(),
            self.config_fingerprint
        );
        self.backing.get_decoded_chunk_at(&scoped, generation)
    }

    fn put_decoded_chunk(&self, key: &str, bytes: Arc<Vec<u8>>) {
        let scoped = format!(
            "icechunk/{}/{}/{key}",
            self.snapshot_id(),
            self.config_fingerprint
        );
        self.backing.put_decoded_chunk(&scoped, bytes);
    }

    fn put_decoded_chunk_at(&self, key: &str, generation: u64, bytes: Arc<Vec<u8>>) {
        let scoped = format!(
            "icechunk/{}/{}/{key}",
            self.snapshot_id(),
            self.config_fingerprint
        );
        self.backing
            .put_decoded_chunk_at(&scoped, generation, bytes);
    }

    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async move {
            let Some(target) = self.resolve_target(key).await? else {
                return Ok(None);
            };
            fetch_target_get(self, self.backing.as_ref(), key, target).await
        })
    }

    fn get_resolved_store_key<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async move {
            let norm = key.trim_matches('/');
            if let Some(rest) = norm.strip_prefix("__icechunk_native__/") {
                let mut parts = rest.splitn(3, '/');
                if let (Some(cid), Some(off_s), Some(len_s)) =
                    (parts.next(), parts.next(), parts.next())
                    && let (Ok(offset), Ok(length)) = (off_s.parse::<u64>(), len_s.parse::<u64>())
                {
                    let target = ChunkTarget::StoreByteRange {
                        key: format!("chunks/{cid}"),
                        offset,
                        length,
                    };
                    return fetch_target_get(self, self.backing.as_ref(), key, target).await;
                }
            }
            self.backing.get(key).await
        })
    }

    fn get_range<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async move {
            let Some(target) = self.resolve_target(key).await? else {
                return Ok(None);
            };
            fetch_target_range(self, self.backing.as_ref(), key, target, start, end).await
        })
    }

    fn get_range_with_validator<'a>(
        &'a self,
        key: &'a str,
        start: u64,
        end: u64,
    ) -> BoxFuture<'a, Result<Option<RangeWithValidator>, ZarrError>> {
        Box::pin(async move {
            let Some(target) = self.resolve_target(key).await? else {
                return Ok(None);
            };
            fetch_target_range_with_validator(self, self.backing.as_ref(), key, target, start, end)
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
        Box::pin(async move {
            let Some(target) = self.resolve_target(key).await? else {
                return Ok(None);
            };
            fetch_target_range_validated(
                self,
                self.backing.as_ref(),
                key,
                target,
                start,
                end,
                validator,
            )
            .await
        })
    }

    fn size<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        Box::pin(async move {
            let Some(target) = self.resolve_target(key).await? else {
                return Ok(None);
            };
            fetch_target_size(self, self.backing.as_ref(), key, target).await
        })
    }

    fn get_suffix_with_size<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<SuffixWithSize>, ZarrError>> {
        Box::pin(async move {
            let Some(target) = self.resolve_target(key).await? else {
                return Ok(None);
            };
            fetch_target_suffix_with_size(self, self.backing.as_ref(), key, target, suffix_bytes)
                .await
        })
    }

    fn get_suffix_with_size_and_validator<'a>(
        &'a self,
        key: &'a str,
        suffix_bytes: u64,
    ) -> BoxFuture<'a, Result<Option<SuffixWithSizeAndValidator>, ZarrError>> {
        Box::pin(async move {
            let Some(target) = self.resolve_target(key).await? else {
                return Ok(None);
            };
            fetch_target_suffix_with_size_and_validator(
                self,
                self.backing.as_ref(),
                key,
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
        Box::pin(async move {
            let Some(target) = self.resolve_target(key).await? else {
                return Ok(None);
            };
            fetch_target_shard_index_tail(
                self,
                self.backing.as_ref(),
                key,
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
        Box::pin(async move {
            let Some(target) = self.resolve_target(key).await? else {
                check_ranges_overflow(key, ranges)?;
                return Ok(vec![None; ranges.len()]);
            };
            fetch_target_ranges_for_key(self, self.backing.as_ref(), key, target, ranges).await
        })
    }

    fn get_ranges_for_key_validated<'a>(
        &'a self,
        key: &'a str,
        ranges: &'a [(u64, u64)],
        validator: Option<&'a str>,
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        Box::pin(async move {
            let Some(target) = self.resolve_target(key).await? else {
                check_ranges_overflow(key, ranges)?;
                return Ok(vec![None; ranges.len()]);
            };
            fetch_target_ranges_for_key_validated(
                self,
                self.backing.as_ref(),
                key,
                target,
                ranges,
                validator,
            )
            .await
        })
    }

    fn virtual_resolver(&self) -> Option<&dyn VirtualChunkResolver> {
        Some(self)
    }

    fn is_remote_store(&self) -> bool {
        self.backing.is_remote_store()
    }

    fn check_external_uri(&self, uri: &str) -> Result<(), ZarrError> {
        self.authorize_external_uri(uri)
    }

    fn get_external_ranges<'a>(
        &'a self,
        uri: &'a str,
        ranges: &'a [(u64, u64)],
    ) -> BoxFuture<'a, Result<Vec<Option<Vec<u8>>>, ZarrError>> {
        Box::pin(async move {
            self.authorize_external_uri(uri)?;
            for &(offset, len) in ranges {
                if len > MAX_DECODED_CHUNK_BYTES as u64 {
                    return Err(ZarrError::ChunkTooLarge {
                        chunk_key: uri.to_string(),
                        bytes: usize::try_from(len).unwrap_or(usize::MAX),
                        cap: MAX_DECODED_CHUNK_BYTES,
                    });
                }
                if offset.checked_add(len).is_none() {
                    return Err(ZarrError::Codec {
                        codec: "icechunk".into(),
                        chunk_key: uri.to_string(),
                        detail: "external chunk range overflow".into(),
                    });
                }
            }
            self.backing.get_external_ranges(uri, ranges).await
        })
    }

    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async move {
            self.authorize_external_uri(uri)?;
            self.backing.get_external_object(uri, max_bytes).await
        })
    }
}

fn node_to_v3_json(group: &GroupMeta) -> Value {
    let attrs: Map<String, Value> = group
        .attributes
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    serde_json::json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": attrs,
    })
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::hierarchy::MemoryStore;

    // Minimal back-to-front spec FlatBuffers builder for Icechunk test fixtures.
    // Every `FbOff` stores byte distance from the buffer end (`buf.len() - pos`).
    #[derive(Debug)]
    pub struct FbBuilder {
        buf: Vec<u8>,
        head: usize,
    }

    impl Default for FbBuilder {
        fn default() -> Self {
            Self::new()
        }
    }

    impl FbBuilder {
        pub fn new() -> Self {
            let cap = 128 * 1024;
            Self {
                buf: vec![0u8; cap],
                head: cap,
            }
        }

        #[inline]
        fn cur_dist(&self) -> usize {
            self.buf.len() - self.head
        }

        pub fn align(&mut self, a: usize) {
            while !self.cur_dist().is_multiple_of(a) {
                self.head -= 1;
                self.buf[self.head] = 0;
            }
        }

        fn push_raw(&mut self, bytes: &[u8]) -> usize {
            self.head -= bytes.len();
            self.buf[self.head..self.head + bytes.len()].copy_from_slice(bytes);
            self.cur_dist()
        }

        pub fn finish(mut self, root_dist: usize) -> Vec<u8> {
            self.align(4);
            let root_slot = self.cur_dist() + 4;
            let rel = (root_slot - root_dist) as u32;
            self.push_raw(&rel.to_le_bytes());
            self.buf[self.head..].to_vec()
        }

        pub fn push_str(&mut self, s: &str) -> usize {
            self.align(4);
            let pad = (4 - ((s.len() + 1) % 4)) % 4;
            for _ in 0..pad {
                self.head -= 1;
                self.buf[self.head] = 0;
            }
            self.push_raw(&[0u8]);
            self.push_raw(s.as_bytes());
            self.push_raw(&(s.len() as u32).to_le_bytes())
        }

        pub fn push_bytes(&mut self, bytes: &[u8]) -> usize {
            self.align(4);
            let pad = (4 - (bytes.len() % 4)) % 4;
            for _ in 0..pad {
                self.head -= 1;
                self.buf[self.head] = 0;
            }
            self.push_raw(bytes);
            self.push_raw(&(bytes.len() as u32).to_le_bytes())
        }

        pub fn push_u32_vec(&mut self, vals: &[u32]) -> usize {
            self.align(4);
            for &v in vals.iter().rev() {
                self.push_raw(&v.to_le_bytes());
            }
            self.push_raw(&(vals.len() as u32).to_le_bytes())
        }

        pub fn push_struct_vec(&mut self, items: &[&[u8]]) -> usize {
            self.align(4);
            for it in items.iter().rev() {
                self.push_raw(it);
            }
            self.push_raw(&(items.len() as u32).to_le_bytes())
        }

        pub fn push_table_vec(&mut self, targets: &[usize]) -> usize {
            self.align(4);
            for &target_dist in targets.iter().rev() {
                let slot_dist = self.cur_dist() + 4;
                let rel = (slot_dist - target_dist) as u32;
                self.push_raw(&rel.to_le_bytes());
            }
            self.push_raw(&(targets.len() as u32).to_le_bytes())
        }

        pub fn push_table(&mut self, max_vt: usize, fields: &[(usize, Vec<u8>, Option<usize>)]) -> usize {
            let mut field_offsets: HashMap<usize, usize> = HashMap::new();
            let mut cursor = 4usize;
            for (vt, data, indirect) in fields {
                if indirect.is_some() {
                    cursor = cursor.div_ceil(4) * 4;
                    field_offsets.insert(*vt, cursor);
                    cursor += 4;
                } else {
                    if data.len() >= 8 {
                        cursor = cursor.div_ceil(8) * 8;
                    } else if data.len() >= 4 {
                        cursor = cursor.div_ceil(4) * 4;
                    }
                    field_offsets.insert(*vt, cursor);
                    cursor += data.len();
                }
            }
            let table_len = cursor.div_ceil(8) * 8;
            self.align(8);
            self.head -= table_len;
            let table_pos = self.head;
            let table_dist = self.cur_dist();
            self.buf[table_pos..table_pos + table_len].fill(0);

            for (vt, data, indirect) in fields {
                let off = field_offsets[vt];
                if let Some(target_dist) = indirect {
                    let slot_dist = table_dist - off;
                    let rel = (slot_dist - *target_dist) as u32;
                    self.buf[table_pos + off..table_pos + off + 4].copy_from_slice(&rel.to_le_bytes());
                } else {
                    self.buf[table_pos + off..table_pos + off + data.len()].copy_from_slice(data);
                }
            }

            let vt_len = max_vt + 2;
            self.align(4);
            let mut vt_bytes = Vec::with_capacity(vt_len);
            vt_bytes.extend_from_slice(&(vt_len as u16).to_le_bytes());
            vt_bytes.extend_from_slice(&(table_len as u16).to_le_bytes());
            for vt in (4..vt_len).step_by(2) {
                let off = field_offsets.get(&vt).copied().unwrap_or(0) as u16;
                vt_bytes.extend_from_slice(&off.to_le_bytes());
            }
            let vt_dist = self.push_raw(&vt_bytes);
            let rel_vt = (vt_dist as isize - table_dist as isize) as i32;
            self.buf[table_pos..table_pos + 4].copy_from_slice(&rel_vt.to_le_bytes());
            table_dist
        }
    }

    pub fn wrap_icechunk_binary(file_type: u8, zstd: bool, fb_payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + fb_payload.len());
        out.extend_from_slice(ICECHUNK_MAGIC);
        let mut impl_name = [b' '; IMPL_NAME_LEN];
        let tag = b"cogzilla-test-1.0";
        impl_name[..tag.len()].copy_from_slice(tag);
        out.extend_from_slice(&impl_name);
        out.push(1); // spec_version = V1
        out.push(file_type);
        let use_zstd = zstd && cfg!(all(feature = "c-codecs", not(target_arch = "wasm32")));
        out.push(if use_zstd { COMP_ZSTD } else { COMP_NONE });
        if use_zstd {
            let comp = cogzilla_codec::compress_zstd(fb_payload, 3).unwrap();
            out.extend_from_slice(&comp);
        } else {
            out.extend_from_slice(fb_payload);
        }
        out
    }

    #[derive(Debug)]
    pub enum TestChunk {
        Inline(Vec<u32>, Vec<u8>),
        Native(Vec<u32>, [u8; 12], u64, u64),
        Virtual(Vec<u32>, String, u64, u64),
    }

    pub fn build_test_manifest(id: [u8; 12], node_id: [u8; 8], chunks: &[TestChunk]) -> Vec<u8> {
        let mut fb = FbBuilder::new();
        let mut cref_tabs = Vec::with_capacity(chunks.len());
        for ch in chunks {
            let tab = match ch {
                TestChunk::Inline(idx, data) => {
                    let ip = fb.push_u32_vec(idx);
                    let dp = fb.push_bytes(data);
                    fb.push_table(6, &[(4, vec![], Some(ip)), (6, vec![], Some(dp))])
                }
                TestChunk::Native(idx, cid, off, len) => {
                    let ip = fb.push_u32_vec(idx);
                    fb.push_table(
                        12,
                        &[
                            (4, vec![], Some(ip)),
                            (8, off.to_le_bytes().to_vec(), None),
                            (10, len.to_le_bytes().to_vec(), None),
                            (12, cid.to_vec(), None),
                        ],
                    )
                }
                TestChunk::Virtual(idx, loc, off, len) => {
                    let ip = fb.push_u32_vec(idx);
                    let lp = fb.push_str(loc);
                    fb.push_table(
                        14,
                        &[
                            (4, vec![], Some(ip)),
                            (8, off.to_le_bytes().to_vec(), None),
                            (10, len.to_le_bytes().to_vec(), None),
                            (14, vec![], Some(lp)),
                        ],
                    )
                }
            };
            cref_tabs.push(tab);
        }
        let crefs_vec = fb.push_table_vec(&cref_tabs);
        let arr_man = fb.push_table(6, &[(4, node_id.to_vec(), None), (6, vec![], Some(crefs_vec))]);
        let arrs_vec = fb.push_table_vec(&[arr_man]);
        let root = fb.push_table(6, &[(4, id.to_vec(), None), (6, vec![], Some(arrs_vec))]);
        wrap_icechunk_binary(FILE_TYPE_MANIFEST, true, &fb.finish(root))
    }

    /// Manifest reference entry for [`TestArraySpec`]: `(manifest_id, chunk_index_ranges)`.
    pub type TestManifestRef = ([u8; 12], Vec<(u32, u32)>);

    #[derive(Debug)]
    pub struct TestArraySpec {
        pub node_id: [u8; 8],
        pub path: String,
        pub zarr_json: Vec<u8>,
        pub shape: Vec<(u64, u32)>,
        pub dim_names: Vec<String>,
        pub manifests: Vec<TestManifestRef>,
    }

    pub fn build_test_snapshot(
        snap_id: [u8; 12],
        root_attrs_json: &[u8],
        arrays: &[TestArraySpec],
    ) -> Vec<u8> {
        let mut fb = FbBuilder::new();
        let mut node_tabs = Vec::new();

        // Root group node
        let root_path = fb.push_str("/");
        let root_ud = fb.push_bytes(root_attrs_json);
        let g_tab = fb.push_table(4, &[]);
        node_tabs.push(fb.push_table(
            12,
            &[
                (4, vec![0u8; 8], None),
                (6, vec![], Some(root_path)),
                (8, vec![], Some(root_ud)),
                (10, vec![2u8], None), // Group = 2
                (12, vec![], Some(g_tab)),
            ],
        ));

        for arr in arrays {
            let mut dim_bytes = Vec::new();
            for &(len, nc) in &arr.shape {
                let mut b = [0u8; 16];
                b[0..8].copy_from_slice(&len.to_le_bytes());
                b[8..12].copy_from_slice(&nc.to_le_bytes());
                dim_bytes.push(b);
            }
            let dim_slices: Vec<&[u8]> = dim_bytes.iter().map(|b| b.as_slice()).collect();
            let shape_vec = fb.push_struct_vec(&dim_slices);

            let mut dn_tabs = Vec::with_capacity(arr.dim_names.len());
            for name in &arr.dim_names {
                let np = fb.push_str(name);
                dn_tabs.push(fb.push_table(4, &[(4, vec![], Some(np))]));
            }
            let dn_vec = fb.push_table_vec(&dn_tabs);

            let mut mr_tabs = Vec::with_capacity(arr.manifests.len());
            for (mid, extents) in &arr.manifests {
                let mut ex_bytes = Vec::new();
                for &(from, to) in extents {
                    let mut b = [0u8; 8];
                    b[0..4].copy_from_slice(&from.to_le_bytes());
                    b[4..8].copy_from_slice(&to.to_le_bytes());
                    ex_bytes.push(b);
                }
                let ex_slices: Vec<&[u8]> = ex_bytes.iter().map(|b| b.as_slice()).collect();
                let ex_vec = fb.push_struct_vec(&ex_slices);
                mr_tabs.push(fb.push_table(6, &[(4, mid.to_vec(), None), (6, vec![], Some(ex_vec))]));
            }
            let mr_vec = fb.push_table_vec(&mr_tabs);

            let arr_data = fb.push_table(
                8,
                &[
                    (4, vec![], Some(shape_vec)),
                    (6, vec![], Some(dn_vec)),
                    (8, vec![], Some(mr_vec)),
                ],
            );
            let p_str = fb.push_str(&arr.path);
            let ud = fb.push_bytes(&arr.zarr_json);
            node_tabs.push(fb.push_table(
                12,
                &[
                    (4, arr.node_id.to_vec(), None),
                    (6, vec![], Some(p_str)),
                    (8, vec![], Some(ud)),
                    (10, vec![1u8], None), // Array = 1
                    (12, vec![], Some(arr_data)),
                ],
            ));
        }

        let nodes_vec = fb.push_table_vec(&node_tabs);
        let snap_tab = fb.push_table(8, &[(4, snap_id.to_vec(), None), (8, vec![], Some(nodes_vec))]);
        wrap_icechunk_binary(FILE_TYPE_SNAPSHOT, true, &fb.finish(snap_tab))
    }

    #[test]
    fn crockford_base32_matches_icechunk_initial_snapshot_id() {
        let initial = [
            0x0b, 0x1c, 0xc8, 0xd6, 0x78, 0x75, 0x80, 0xf0, 0xe3, 0x3a, 0x65, 0x34,
        ];
        assert_eq!(encode_crockford(&initial), "1CECHNKREP0F1RSTCMT0");
    }

    #[test]
    fn validates_ref_tokens_and_mutual_exclusion() {
        assert!(IcechunkRef::from_parts(Some("ABC"), Some("main"), None).is_err());
        assert!(IcechunkRef::from_parts(None, Some("a"), Some("b")).is_err());
        assert!(IcechunkRef::from_parts(None, Some("../../etc"), None).is_err());
        assert!(IcechunkRef::from_parts(None, None, Some("v1/foo")).is_err());
        assert!(IcechunkRef::from_parts(Some("snap%201"), None, None).is_err());
        assert_eq!(
            IcechunkRef::from_parts(None, Some("dev"), None).unwrap(),
            IcechunkRef::Branch("dev".into())
        );
    }

    #[cfg(feature = "c-codecs")]
    #[tokio::test]
    async fn array_zarr_json_round_trips_through_the_store() {
        let snap_id = [1; 12];
        let snapshot = build_test_snapshot(
            snap_id,
            br#"{"attributes":{}}"#,
            &[TestArraySpec {
                node_id: [1; 8],
                path: "/temp".into(),
                zarr_json: serde_json::to_vec(&serde_json::json!({
                    "data_type": "int16",
                    "codecs": [
                        {"name": "bytes", "configuration": {"endian": "little"}},
                        {"name": "zstd", "configuration": {"level": 3, "checksum": false}}
                    ],
                    "fill_value": -9,
                    "chunk_key_encoding": {"name": "default", "configuration": {"separator": "."}}
                }))
                .unwrap(),
                shape: vec![(4, 2), (6, 2)],
                dim_names: vec!["lat".into(), "lon".into()],
                manifests: vec![],
            }],
        );
        let snap_id = encode_crockford(&snap_id);
        let mut backing = MemoryStore::new();
        backing.insert(format!("snapshots/{snap_id}"), snapshot);
        let store = IcechunkStore::open(Arc::new(backing), &IcechunkRef::Snapshot(snap_id))
            .await
            .unwrap();

        let bytes = store.get("temp/zarr.json").await.unwrap().unwrap();
        let actual = ArrayMeta::from_v3(&bytes).unwrap();
        let hierarchy = store.hierarchy();
        let expected = hierarchy.array("temp").unwrap();
        assert_eq!(actual.codecs, expected.codecs);
        assert_eq!(actual.fill_value, expected.fill_value);
        assert_eq!(actual.chunk_key, expected.chunk_key);
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(actual.chunk_shape, expected.chunk_shape);
        assert_eq!(actual.dtype, expected.dtype);
        assert_eq!(actual.dimension_names, expected.dimension_names);

        let document: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(document["zarr_format"], 3);
        assert_eq!(document["node_type"], "array");
    }

    #[tokio::test]
    async fn icechunk_time_travel_lazy_manifests_and_vcc_security() {
        let snap_t0 = [1u8; 12];
        let snap_t1 = [2u8; 12];
        let snap_t0_id = encode_crockford(&snap_t0);
        let snap_t1_id = encode_crockford(&snap_t1);

        let man_t0 = [10u8; 12];
        let man_t1_left = [11u8; 12];
        let man_t1_right = [12u8; 12];
        let man_t0_id = encode_crockford(&man_t0);
        let man_t1_left_id = encode_crockford(&man_t1_left);
        let man_t1_right_id = encode_crockford(&man_t1_right);

        let native_chunk = [20u8; 12];
        let native_chunk_id = encode_crockford(&native_chunk);

        let node_temp = [0xA1u8; 8];
        let arr_meta = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 4],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["lat", "lon"],
            "fill_value": "NaN"
        });
        let arr_meta_bytes = serde_json::to_vec(&arr_meta).unwrap();

        let s0_bytes = build_test_snapshot(
            snap_t0,
            br#"{"attributes":{}}"#,
            &[TestArraySpec {
                node_id: node_temp,
                path: "/temp".into(),
                zarr_json: arr_meta_bytes.clone(),
                shape: vec![(4, 2), (4, 2)],
                dim_names: vec!["lat".into(), "lon".into()],
                manifests: vec![(man_t0, vec![(0, 2), (0, 2)])],
            }],
        );
        let s1_bytes = build_test_snapshot(
            snap_t1,
            br#"{"attributes":{}}"#,
            &[TestArraySpec {
                node_id: node_temp,
                path: "/temp".into(),
                zarr_json: arr_meta_bytes,
                shape: vec![(4, 2), (4, 2)],
                dim_names: vec!["lat".into(), "lon".into()],
                manifests: vec![
                    (man_t1_left, vec![(0, 2), (0, 1)]),
                    (man_t1_right, vec![(0, 2), (1, 2)]),
                ],
            }],
        );

        let inline_t0: Vec<u8> = [10.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let native_t1: Vec<u8> = [99.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut mem = MemoryStore::new();
        mem.insert("config.yaml", b"virtual_chunk_containers:\n  - url_prefix: https://allowed.example/\n".to_vec());
        // t0 snapshot pinned by tag v1.0; branch.main has old seq & newer lex-first seq!
        mem.insert(format!("snapshots/{snap_t0_id}"), s0_bytes);
        mem.insert(format!("snapshots/{snap_t1_id}"), s1_bytes);
        mem.insert(
            format!("manifests/{man_t0_id}"),
            build_test_manifest(man_t0, node_temp, &[TestChunk::Inline(vec![0, 0], inline_t0.clone())]),
        );
        mem.insert(
            format!("manifests/{man_t1_left_id}"),
            build_test_manifest(
                man_t1_left,
                node_temp,
                &[TestChunk::Native(vec![0, 0], native_chunk, 128, 16)],
            ),
        );
        mem.insert(
            format!("manifests/{man_t1_right_id}"),
            build_test_manifest(
                man_t1_right,
                node_temp,
                &[TestChunk::Virtual(vec![0, 1], "https://evil.example/secret.bin".into(), 0, 16)],
            ),
        );
        let mut blob = vec![0u8; 200];
        blob[128..144].copy_from_slice(&native_t1);
        mem.insert(format!("chunks/{native_chunk_id}"), blob);

        // Icechunk inverted sequence keys: lex-first wins!
        mem.insert(
            "refs/branch.main/00000001.json",
            format!(r#"{{"snapshot":"{snap_t1_id}"}}"#).into_bytes(),
        );
        mem.insert(
            "refs/branch.main/00000002.json",
            format!(r#"{{"snapshot":"{snap_t0_id}"}}"#).into_bytes(),
        );
        mem.insert(
            "refs/tag.v1.0/ref.json",
            format!(r#"{{"snapshot":"{snap_t0_id}"}}"#).into_bytes(),
        );

        let backing = Arc::new(mem);

        // Open tag=v1.0 -> reads inline t0 value (10.0)
        let store_tag = IcechunkStore::open(
            Arc::clone(&backing) as Arc<dyn ZarrStore>,
            &IcechunkRef::Tag("v1.0".into()),
        )
        .await
        .unwrap();
        assert_eq!(store_tag.snapshot_id(), snap_t0_id);
        let c0 = store_tag.get("temp/c/0/0").await.unwrap().unwrap();
        assert_eq!(c0, inline_t0);

        // Open default (branch=main) -> picks lex-first 00000001.json = t1!
        let before = backing.get_count();
        let store_main = IcechunkStore::open(
            Arc::clone(&backing) as Arc<dyn ZarrStore>,
            &IcechunkRef::Default,
        )
        .await
        .unwrap();
        assert_eq!(store_main.snapshot_id(), snap_t1_id);
        // Only man_t1_left must be fetched when querying [0, 0] (man_t1_right pruned by extents!)
        let c1 = store_main.get("temp/c/0/0").await.unwrap().unwrap();
        assert_eq!(c1, native_t1);
        let gets_used = backing.get_count() - before;
        // Must NOT fetch man_t1_right!
        assert!(gets_used <= 6, "unexpectedly eager manifest reads: {gets_used}");

        // Querying [0, 1] hits unauthorized virtual chunk container -> Forbidden!
        let err = store_main.get("temp/c/0/1").await.unwrap_err();
        assert!(matches!(err, ZarrError::Forbidden(_)));
    }

    #[test]
    fn vcc_prefix_matching_enforces_boundaries_and_rejects_traversal() {
        // Boundary matching
        assert!(vcc_prefix_matches("s3://bucket", "s3://bucket/a.tif"));
        assert!(vcc_prefix_matches("s3://bucket/", "s3://bucket/a.tif"));
        assert!(vcc_prefix_matches("s3://bucket", "s3://bucket"));
        assert!(vcc_prefix_matches("https://cdn.example/data", "https://cdn.example/data?sig=abc%2Fdef"));
        assert!(vcc_prefix_matches("https://cdn.example/data", "https://cdn.example/data#frag"));

        // Sibling bucket / host confusion must be rejected
        assert!(!vcc_prefix_matches("s3://bucket", "s3://bucket-other/a.tif"));
        assert!(!vcc_prefix_matches("https://cdn.example", "https://cdn.example.evil.test/a.tif"));

        // Dot-segment and percent-encoded traversal must be rejected
        assert!(!vcc_prefix_matches("s3://bucket", "s3://bucket/../other/a.tif"));
        assert!(!vcc_prefix_matches("s3://bucket", "s3://bucket/sub/../../other/a.tif"));
        assert!(!vcc_prefix_matches("s3://bucket", "s3://bucket/%2e%2e/other/a.tif"));
        assert!(!vcc_prefix_matches("s3://bucket", "s3://bucket/%252e%252e/other/a.tif"));
        assert!(!vcc_prefix_matches("s3://bucket", "s3://bucket/..\\other\\a.tif"));
    }

    #[tokio::test]
    async fn icechunk_rejects_oversized_native_and_virtual_chunk_lengths() {
        let node_temp: [u8; 8] = [0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44];
        let man_id: [u8; 12] = [0x21; 12];
        let snap_id: [u8; 12] = [0x31; 12];
        let native_cid: [u8; 12] = [0x41; 12];
        let snap_id_str = encode_crockford(&snap_id);
        let man_id_str = encode_crockford(&man_id);
        let native_cid_str = encode_crockford(&native_cid);
        let huge_len = (MAX_DECODED_CHUNK_BYTES as u64) + 1;

        let arr_meta = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [4, 4],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [2, 2] } },
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "dimension_names": ["lat", "lon"],
            "fill_value": "NaN"
        });
        let arr_meta_bytes = serde_json::to_vec(&arr_meta).unwrap();

        let mut mem = MemoryStore::new();
        mem.insert(
            "config.yaml",
            b"virtual_chunk_containers:\n  - url_prefix: https://allowed.example/\n".to_vec(),
        );
        mem.insert(
            format!("snapshots/{snap_id_str}"),
            build_test_snapshot(
                snap_id,
                br#"{"attributes":{}}"#,
                &[TestArraySpec {
                    node_id: node_temp,
                    path: "/temp".into(),
                    zarr_json: arr_meta_bytes,
                    shape: vec![(4, 2), (4, 2)],
                    dim_names: vec!["lat".into(), "lon".into()],
                    manifests: vec![(man_id, vec![(0, 2), (0, 2)])],
                }],
            ),
        );
        mem.insert(
            format!("manifests/{man_id_str}"),
            build_test_manifest(
                man_id,
                node_temp,
                &[
                    TestChunk::Native(vec![0, 0], native_cid, 0, huge_len),
                    TestChunk::Virtual(
                        vec![0, 1],
                        "https://allowed.example/blob.bin".into(),
                        0,
                        huge_len,
                    ),
                ],
            ),
        );
        mem.insert(
            "refs/branch.main/00000001.json",
            format!(r#"{{"snapshot":"{snap_id_str}"}}"#).into_bytes(),
        );

        let backing = Arc::new(mem);
        let store = IcechunkStore::open(
            Arc::clone(&backing) as Arc<dyn ZarrStore>,
            &IcechunkRef::Default,
        )
        .await
        .unwrap();

        // Native get + get_range + synthetic __icechunk_native__ key must reject oversized length.
        let err = store.get("temp/c/0/0").await.unwrap_err();
        assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err:?}");
        let err = store.get_range("temp/c/0/0", 0, huge_len).await.unwrap_err();
        assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err:?}");
        let err = store
            .get(&format!("__icechunk_native__/{native_cid_str}/0/{huge_len}"))
            .await
            .unwrap_err();
        assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err:?}");

        // Virtual get + get_range + get_external_ranges must reject oversized length.
        let err = store.get("temp/c/0/1").await.unwrap_err();
        assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err:?}");
        let err = store.get_range("temp/c/0/1", 0, huge_len).await.unwrap_err();
        assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err:?}");
        let err = store
            .get_external_ranges("https://allowed.example/blob.bin", &[(0, huge_len)])
            .await
            .unwrap_err();
        assert!(matches!(err, ZarrError::ChunkTooLarge { .. }), "{err:?}");
    }

    #[tokio::test]
    async fn icechunk_sharded_array_caches_shard_index_via_get_range() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::sharding::read_sharded_inner_chunk;
        use crate::{ShardIndexCache, ShardingConfig, read_chunk_window};

        struct CachingCountingBacking {
            inner: MemoryStore,
            range_cache: Mutex<HashMap<(String, u64, u64), Vec<u8>>>,
            index_range: (u64, u64),
            index_range_misses: AtomicUsize,
            range_misses: AtomicUsize,
            range_with_validator_calls: AtomicUsize,
        }

        impl ZarrStore for CachingCountingBacking {
            fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
                self.inner.get(key)
            }
            fn get_range<'a>(
                &'a self,
                key: &'a str,
                start: u64,
                end: u64,
            ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
                let cache_key = (key.to_string(), start, end);
                if let Some(hit) = self.range_cache.lock().unwrap().get(&cache_key).cloned() {
                    return Box::pin(async move { Ok(Some(hit)) });
                }
                self.range_misses.fetch_add(1, Ordering::Relaxed);
                if (start, end) == self.index_range {
                    self.index_range_misses.fetch_add(1, Ordering::Relaxed);
                }
                Box::pin(async move {
                    let fetched = self.inner.get_range(key, start, end).await?;
                    if let Some(ref bytes) = fetched {
                        self.range_cache
                            .lock()
                            .unwrap()
                            .insert(cache_key, bytes.clone());
                    }
                    Ok(fetched)
                })
            }
            fn get_range_with_validator<'a>(
                &'a self,
                key: &'a str,
                start: u64,
                end: u64,
            ) -> BoxFuture<'a, Result<Option<RangeWithValidator>, ZarrError>> {
                self.range_with_validator_calls
                    .fetch_add(1, Ordering::Relaxed);
                Box::pin(async move {
                    Ok(self
                        .inner
                        .get_range(key, start, end)
                        .await?
                        .map(|b| (b, Some("etag-1".to_string()))))
                })
            }
            fn list_dir<'a>(
                &'a self,
                prefix: &'a str,
            ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
                self.inner.list_dir(prefix)
            }
            fn list_prefix_objects<'a>(
                &'a self,
                prefix: &'a str,
                max_keys: usize,
            ) -> BoxFuture<'a, Result<Option<Vec<String>>, ZarrError>> {
                self.inner.list_prefix_objects(prefix, max_keys)
            }
        }

        let node_temp: [u8; 8] = [0x12; 8];
        let snap_id: [u8; 12] = [0x22; 12];
        let man_id: [u8; 12] = [0x32; 12];
        let native_cid: [u8; 12] = [0x42; 12];
        let snap_id_str = encode_crockford(&snap_id);
        let man_id_str = encode_crockford(&man_id);
        let native_cid_str = encode_crockford(&native_cid);

        let arr_meta = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [1, 4],
            "data_type": "float32",
            "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": [1, 4] } },
            "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
            "fill_value": "NaN",
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [1, 2],
                    "codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                    "index_codecs": [{ "name": "bytes", "configuration": { "endian": "little" } }],
                    "index_location": "end"
                }
            }],
            "dimension_names": ["y", "x"]
        });
        let arr_meta_bytes = serde_json::to_vec(&arr_meta).unwrap();

        let mut shard_bytes = Vec::new();
        for v in [10.0f32, 20.0, 30.0, 40.0] {
            shard_bytes.extend_from_slice(&v.to_le_bytes());
        }
        // Shard index at end: two 8-byte inner chunks at offsets 0 and 8.
        shard_bytes.extend_from_slice(&0u64.to_le_bytes());
        shard_bytes.extend_from_slice(&8u64.to_le_bytes());
        shard_bytes.extend_from_slice(&8u64.to_le_bytes());
        shard_bytes.extend_from_slice(&8u64.to_le_bytes());

        let prefix_pad = 32u64;
        let mut blob = vec![0xAAu8; prefix_pad as usize];
        blob.extend_from_slice(&shard_bytes);
        blob.extend_from_slice(&[0xBBu8; 16]);

        let mut mem = MemoryStore::new();
        mem.insert(
            format!("snapshots/{snap_id_str}"),
            build_test_snapshot(
                snap_id,
                br#"{"attributes":{}}"#,
                &[TestArraySpec {
                    node_id: node_temp,
                    path: "/temp".into(),
                    zarr_json: arr_meta_bytes.clone(),
                    shape: vec![(1, 1), (4, 4)],
                    dim_names: vec!["y".into(), "x".into()],
                    manifests: vec![(man_id, vec![(0, 1), (0, 1)])],
                }],
            ),
        );
        mem.insert(
            format!("manifests/{man_id_str}"),
            build_test_manifest(
                man_id,
                node_temp,
                &[TestChunk::Native(
                    vec![0, 0],
                    native_cid,
                    prefix_pad,
                    shard_bytes.len() as u64,
                )],
            ),
        );
        mem.insert(format!("chunks/{native_cid_str}"), blob);
        mem.insert(
            "refs/branch.main/00000001.json",
            format!(r#"{{"snapshot":"{snap_id_str}"}}"#).into_bytes(),
        );

        let index_range = (prefix_pad + 16, prefix_pad + shard_bytes.len() as u64);
        let backing = Arc::new(CachingCountingBacking {
            inner: mem,
            range_cache: Mutex::new(HashMap::new()),
            index_range,
            index_range_misses: AtomicUsize::new(0),
            range_misses: AtomicUsize::new(0),
            range_with_validator_calls: AtomicUsize::new(0),
        });
        let store = IcechunkStore::open(
            Arc::clone(&backing) as Arc<dyn ZarrStore>,
            &IcechunkRef::Default,
        )
        .await
        .unwrap();

        let meta = ArrayMeta::from_v3(&arr_meta_bytes).unwrap();
        let scfg = ShardingConfig::from_meta(&meta).unwrap().unwrap();

        // First read populates the shard index + first inner chunk in the backing range cache.
        let idx1 = ShardIndexCache::new();
        let c0 = read_sharded_inner_chunk(store.as_ref(), "temp", &meta, &scfg, &idx1, &[0, 0])
            .await
            .unwrap()
            .expect("first inner chunk");
        assert_eq!(
            c0,
            [10.0f32, 20.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        );
        assert_eq!(backing.range_with_validator_calls.load(Ordering::Relaxed), 0);
        assert_eq!(backing.index_range_misses.load(Ordering::Relaxed), 1);
        let misses_after_first = backing.range_misses.load(Ordering::Relaxed);
        assert_eq!(misses_after_first, 2); // 1 shard index tail + 1 inner chunk

        // Second read with a fresh ShardIndexCache must hit the backing range cache (0 new misses).
        let idx2 = ShardIndexCache::new();
        let c0_again = read_sharded_inner_chunk(store.as_ref(), "temp", &meta, &scfg, &idx2, &[0, 0])
            .await
            .unwrap()
            .expect("second read");
        assert_eq!(c0_again, c0);
        assert_eq!(backing.range_misses.load(Ordering::Relaxed), misses_after_first);
        assert_eq!(backing.index_range_misses.load(Ordering::Relaxed), 1);
        assert_eq!(backing.range_with_validator_calls.load(Ordering::Relaxed), 0);

        // Parallel reads through read_chunk_window (which uses get_shard_index_tail) also
        // reuse the cached shard index without calling get_range_with_validator.
        let (w1, w2) = tokio::join!(
            read_chunk_window(store.as_ref(), "temp", &meta, 0, 0, 4, 1),
            read_chunk_window(store.as_ref(), "temp", &meta, 0, 0, 4, 1),
        );
        assert_eq!(w1.unwrap().blocks[1].as_ref().unwrap().data.get_f32(1), 40.0);
        assert_eq!(w2.unwrap().blocks[0].as_ref().unwrap().data.get_f32(0), 10.0);
        assert_eq!(backing.range_with_validator_calls.load(Ordering::Relaxed), 0);
        assert_eq!(backing.index_range_misses.load(Ordering::Relaxed), 1);
    }
}
