//! Pure-Rust cloud-ranged WMO GRIB2 + `.idx`/`.index` virtual Zarr store reader (`#781`).
//!
//! Opens operational NWP `.grib2`/`.grb2` files (or `.idx`/`.index` sidecars) over any [`ZarrStore`]:
//! - **1-GET sidecar open:** fetches NOAA colon-delimited `.idx` or ECMWF JSON-lines `.index`
//!   (bounded by [`MAX_GRIB2_INDEX_BYTES`]), probes 1 representative Section 3 header for grid
//!   geometry, and synthesizes a CF-compliant Zarr v3 [`ZarrHierarchy`] with inline 1-D
//!   coordinate arrays and virtual `Float32` data arrays backed by [`VirtualChunkResolver`] ->
//!   [`ChunkLocation::ByteRange`].
//! - **Missing-sidecar fallback:** when `.idx` and `.index` return `404`, performs a bounded
//!   ranged `GRIB..7777` header scan using Section 0 `total_length` jumps (capped by
//!   [`MAX_GRIB2_SCAN_MESSAGES`] and [`MAX_GRIB2_SCAN_BYTES`], skipping Section 7 payloads).
//! - **Same-origin SSRF safety:** target `.grib2` URIs are derived deterministically from the
//!   opened store URL (never from untrusted sidecar fields) and checked via
//!   [`ZarrStore::check_external_uri`].

pub mod parser;
pub mod unpack;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use serde_json::{Value, json};

use crate::hierarchy::{BoxFuture, GroupMeta, ZarrHierarchy, ZarrNode, ZarrStore};
use crate::virtual_store::{ChunkLocation, VirtualChunkResolver};
use crate::{ArrayMeta, ChunkKeyEncoding, CodecSpec, Endianness, SampleType, StringDtype, ZarrError, ZarrVersion};

pub use parser::{
    Grib2Ellipsoid, Grib2FieldEntry, GridGeometry, MAX_GRIB2_GRID_POINTS, MAX_GRIB2_GROUPS,
    MAX_GRIB2_INDEX_BYTES, MAX_GRIB2_SCAN_BYTES, MAX_GRIB2_SCAN_MESSAGES, ScanMode, Section0,
    SubmessageSections, extract_submessage, parse_ecmwf_index, parse_noaa_idx, parse_section0,
    parse_section3,
};
pub use unpack::unpack_grib2_submessage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IndexKind {
    NoaaIdx,
    EcmwfIndex,
}

#[derive(Debug, Clone)]
struct DerivedGrib2Uris {
    data_uri: String,
    explicit_index: Option<(String, IndexKind)>,
    candidate_sidecars: Vec<(String, IndexKind)>,
}

/// Returns `true` when `uri` (ignoring `?query` / `#fragment` and case) points to a GRIB2
/// binary (`.grib2` / `.grb2`) or a GRIB2 sidecar index (`.idx` / `.index`).
pub fn is_grib2_path(uri: &str) -> bool {
    let path_only = uri
        .trim()
        .split(['?', '#'])
        .next()
        .unwrap_or("")
        .trim_end_matches('/')
        .to_ascii_lowercase();
    path_only.ends_with(".grib2")
        || path_only.ends_with(".grb2")
        || path_only.ends_with(".grib2.idx")
        || path_only.ends_with(".grb2.idx")
        || path_only.ends_with(".grib2.index")
        || path_only.ends_with(".grb2.index")
        || path_only.ends_with(".idx")
        || path_only.ends_with(".index")
}

/// Deterministically derive the target `.grib2` data URI and sidecar URIs from `opened_uri`,
/// preserving presigned `?query` / `#fragment` and keeping origin/path deterministic.
fn derive_grib2_uris(opened_uri: &str) -> DerivedGrib2Uris {
    let trimmed = opened_uri.trim();
    let split_idx = trimmed.find(['?', '#']).unwrap_or(trimmed.len());
    let (base, tail) = trimmed.split_at(split_idx);
    let lower = base.to_ascii_lowercase();

    if lower.ends_with(".grib2.idx") || lower.ends_with(".grb2.idx") {
        let data_base = &base[..base.len() - 4];
        return DerivedGrib2Uris {
            data_uri: format!("{data_base}{tail}"),
            explicit_index: Some((trimmed.to_string(), IndexKind::NoaaIdx)),
            candidate_sidecars: Vec::new(),
        };
    }
    if lower.ends_with(".grib2.index") || lower.ends_with(".grb2.index") {
        let data_base = &base[..base.len() - 6];
        return DerivedGrib2Uris {
            data_uri: format!("{data_base}{tail}"),
            explicit_index: Some((trimmed.to_string(), IndexKind::EcmwfIndex)),
            candidate_sidecars: Vec::new(),
        };
    }
    if lower.ends_with(".idx") {
        let stem = &base[..base.len() - 4];
        return DerivedGrib2Uris {
            data_uri: format!("{stem}.grib2{tail}"),
            explicit_index: Some((trimmed.to_string(), IndexKind::NoaaIdx)),
            candidate_sidecars: Vec::new(),
        };
    }
    if lower.ends_with(".index") {
        let stem = &base[..base.len() - 6];
        return DerivedGrib2Uris {
            data_uri: format!("{stem}.grib2{tail}"),
            explicit_index: Some((trimmed.to_string(), IndexKind::EcmwfIndex)),
            candidate_sidecars: Vec::new(),
        };
    }

    DerivedGrib2Uris {
        data_uri: trimmed.to_string(),
        explicit_index: None,
        candidate_sidecars: vec![
            (format!("{base}.idx{tail}"), IndexKind::NoaaIdx),
            (format!("{base}.index{tail}"), IndexKind::EcmwfIndex),
        ],
    }
}

#[derive(Debug, Clone, Copy)]
struct Grib2ChunkRef {
    offset: u64,
    length: u64,
}

/// Virtual Zarr v3 store backed by a cloud-ranged GRIB2 file and its `.idx`/`.index` manifest
/// (or bounded header scan).
pub struct Grib2Store<S> {
    inner: S,
    data_uri: Arc<str>,
    hierarchy: ZarrHierarchy,
    chunk_refs: HashMap<String, Grib2ChunkRef>,
    inline_chunks: HashMap<String, Vec<u8>>,
    entry_count: usize,
    used_sidecar: bool,
}

impl<S: ZarrStore> Grib2Store<S> {
    /// Open a GRIB2 virtual store from `opened_uri` (a `.grib2`/`.grb2`, `.idx`, or `.index` URI)
    /// over `inner`.
    pub async fn open(inner: S, opened_uri: &str) -> Result<Self, ZarrError> {
        let uris = derive_grib2_uris(opened_uri);
        inner.check_external_uri(&uris.data_uri)?;

        let mut used_sidecar = false;
        let mut probed_sec3: Option<Vec<u8>> = None;
        let mut entries: Option<Vec<Grib2FieldEntry>> = None;

        if let Some((idx_uri, kind)) = &uris.explicit_index {
            inner.check_external_uri(idx_uri)?;
            let Some(bytes) = inner
                .get_external_object(idx_uri, MAX_GRIB2_INDEX_BYTES)
                .await?
            else {
                return Err(ZarrError::NotFound {
                    key: idx_uri.clone(),
                });
            };
            entries = Some(parse_index_bytes(&bytes, *kind, idx_uri)?);
            used_sidecar = true;
        } else {
            for (cand_uri, kind) in &uris.candidate_sidecars {
                inner.check_external_uri(cand_uri)?;
                match inner
                    .get_external_object(cand_uri, MAX_GRIB2_INDEX_BYTES)
                    .await
                {
                    Ok(Some(bytes)) => {
                        entries = Some(parse_index_bytes(&bytes, *kind, cand_uri)?);
                        used_sidecar = true;
                        break;
                    }
                    Ok(None) => continue,
                    Err(ZarrError::UpstreamRefused { status: 403, .. }) => {
                        // Public S3 buckets without ListBucket often return 403 on missing `.idx`
                        // keys; fall through to `.index` / bounded header scan.
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            }
        }

        let mut entries = match entries {
            Some(e) => e,
            None => {
                let (scanned, first_sec3) =
                    scan_grib2_headers(&inner, &uris.data_uri).await?;
                probed_sec3 = first_sec3;
                scanned
            }
        };

        if entries.is_empty() {
            return Err(ZarrError::NotAZarrStore {
                searched: "GRIB2 messages or .idx/.index entries",
            });
        }

        // Resolve the last NOAA `.idx` entry's byte length if missing.
        let needs_tail_len = entries.iter().any(|e| e.length.is_none());
        if needs_tail_len {
            resolve_missing_lengths(&inner, &uris.data_uri, &mut entries).await?;
        }

        // Probe representative Section 3 grid geometry if not already captured during header scan.
        let sec3_bytes = match probed_sec3 {
            Some(s) => s,
            None => probe_first_section3(&inner, &uris.data_uri, &entries[0]).await?,
        };
        let grid = parse_section3(&sec3_bytes, &uris.data_uri)?;
        let (gm_attrs, y_vals, x_vals) = grid.to_cf_coords_and_crs()?;

        let (hierarchy, chunk_refs, inline_chunks) =
            synthesize_hierarchy(&entries, &grid, gm_attrs, &y_vals, &x_vals)?;

        Ok(Self {
            inner,
            data_uri: Arc::from(uris.data_uri),
            hierarchy,
            chunk_refs,
            inline_chunks,
            entry_count: entries.len(),
            used_sidecar,
        })
    }

    pub fn hierarchy(&self) -> &ZarrHierarchy {
        &self.hierarchy
    }

    pub fn data_uri(&self) -> &str {
        &self.data_uri
    }

    pub fn entry_count(&self) -> usize {
        self.entry_count
    }

    pub fn used_sidecar(&self) -> bool {
        self.used_sidecar
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }
}

fn parse_index_bytes(bytes: &[u8], kind: IndexKind, context: &str) -> Result<Vec<Grib2FieldEntry>, ZarrError> {
    if bytes.len() > MAX_GRIB2_INDEX_BYTES {
        return Err(ZarrError::CapExceeded {
            kind: "grib2_index_bytes",
            computed: bytes.len(),
            cap: MAX_GRIB2_INDEX_BYTES,
        });
    }
    let text = std::str::from_utf8(bytes).map_err(|e| ZarrError::BadField {
        field: "grib2_index",
        detail: format!("GRIB2 index {context:?} is not valid UTF-8: {e}"),
    })?;
    match kind {
        IndexKind::NoaaIdx => parse_noaa_idx(text, context),
        IndexKind::EcmwfIndex => parse_ecmwf_index(text, context),
    }
}

async fn fetch_single_range<S: ZarrStore>(
    store: &S,
    uri: &str,
    offset: u64,
    len: u64,
) -> Result<Vec<u8>, ZarrError> {
    let mut payloads = store.get_external_ranges(uri, &[(offset, len)]).await?;
    payloads
        .pop()
        .flatten()
        .ok_or_else(|| ZarrError::NotFound {
            key: uri.to_string(),
        })
}

async fn resolve_missing_lengths<S: ZarrStore>(
    store: &S,
    data_uri: &str,
    entries: &mut [Grib2FieldEntry],
) -> Result<(), ZarrError> {
    let size_opt = store.external_size(data_uri).await?;
    for entry in entries.iter_mut() {
        if entry.length.is_none() {
            if let Some(total_sz) = size_opt
                && total_sz > entry.offset
            {
                entry.length = Some(total_sz - entry.offset);
            } else {
                let s0 = fetch_single_range(store, data_uri, entry.offset, 16).await?;
                let parsed = parse_section0(&s0, data_uri)?;
                entry.length = Some(parsed.total_length);
            }
        }
    }
    Ok(())
}

async fn probe_first_section3<S: ZarrStore>(
    store: &S,
    data_uri: &str,
    first: &Grib2FieldEntry,
) -> Result<Vec<u8>, ZarrError> {
    let max_probe = first.length.unwrap_or(4096).min(4096);
    if max_probe < 16 {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: data_uri.to_string(),
            detail: "GRIB2 message shorter than 16-byte Section 0".into(),
        });
    }
    let mut buf = fetch_single_range(store, data_uri, first.offset, max_probe).await?;
    let sec0 = parse_section0(&buf, data_uri)?;
    let msg_len = first.length.unwrap_or(sec0.total_length).min(sec0.total_length);
    let mut pos = 16usize;

    loop {
        if pos + 4 <= buf.len() && &buf[pos..pos + 4] == b"7777" {
            break;
        }
        if pos + 5 > buf.len() {
            let need_end = (pos as u64 + 64).min(msg_len);
            if need_end <= buf.len() as u64 {
                break;
            }
            let extra = fetch_single_range(
                store,
                data_uri,
                first.offset + buf.len() as u64,
                need_end - buf.len() as u64,
            )
            .await?;
            buf.extend_from_slice(&extra);
            continue;
        }
        let sec_len = u32::from_be_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
        let sec_num = buf[pos + 4];
        if sec_len < 5 || (pos as u64) + (sec_len as u64) > msg_len {
            return Err(ZarrError::Codec {
                codec: "grib2".into(),
                chunk_key: data_uri.to_string(),
                detail: format!("invalid GRIB2 Section {sec_num} length {sec_len}"),
            });
        }
        if sec_num == 3 {
            let sec_end = pos + sec_len;
            if sec_end > buf.len() {
                if sec_len > 1024 * 1024 {
                    return Err(ZarrError::CapExceeded {
                        kind: "grib2_section3_bytes",
                        computed: sec_len,
                        cap: 1024 * 1024,
                    });
                }
                let extra = fetch_single_range(
                    store,
                    data_uri,
                    first.offset + buf.len() as u64,
                    (sec_end - buf.len()) as u64,
                )
                .await?;
                buf.extend_from_slice(&extra);
            }
            return Ok(buf[pos..sec_end].to_vec());
        }
        let next_pos = pos + sec_len;
        if next_pos > buf.len() {
            // Skip past e.g. large Section 2 by starting next probe directly at `next_pos`.
            let rem = msg_len.saturating_sub(next_pos as u64);
            if rem == 0 {
                break;
            }
            let take = rem.min(4096);
            buf = fetch_single_range(store, data_uri, first.offset + next_pos as u64, take).await?;
            return probe_section3_from_offset(store, data_uri, first.offset, next_pos as u64, msg_len, buf).await;
        }
        pos = next_pos;
    }

    Err(ZarrError::Codec {
        codec: "grib2".into(),
        chunk_key: data_uri.to_string(),
        detail: "GRIB2 message contains no Section 3 Grid Definition Section".into(),
    })
}

async fn probe_section3_from_offset<S: ZarrStore>(
    store: &S,
    data_uri: &str,
    msg_start: u64,
    mut rel_pos: u64,
    msg_len: u64,
    mut buf: Vec<u8>,
) -> Result<Vec<u8>, ZarrError> {
    let mut buf_rel_start = rel_pos;
    while rel_pos + 4 <= msg_len {
        let local = (rel_pos - buf_rel_start) as usize;
        if local + 4 <= buf.len() && &buf[local..local + 4] == b"7777" {
            break;
        }
        if local + 5 > buf.len() {
            let take = (msg_len - rel_pos).min(4096);
            buf = fetch_single_range(store, data_uri, msg_start + rel_pos, take).await?;
            buf_rel_start = rel_pos;
            continue;
        }
        let sec_len = u32::from_be_bytes(buf[local..local + 4].try_into().unwrap()) as u64;
        let sec_num = buf[local + 4];
        if sec_len < 5 || rel_pos + sec_len > msg_len {
            return Err(ZarrError::Codec {
                codec: "grib2".into(),
                chunk_key: data_uri.to_string(),
                detail: format!("invalid GRIB2 Section {sec_num} length {sec_len}"),
            });
        }
        if sec_num == 3 {
            let sec_len_u = sec_len as usize;
            if sec_len_u > 1024 * 1024 {
                return Err(ZarrError::CapExceeded {
                    kind: "grib2_section3_bytes",
                    computed: sec_len_u,
                    cap: 1024 * 1024,
                });
            }
            if local + sec_len_u <= buf.len() {
                return Ok(buf[local..local + sec_len_u].to_vec());
            }
            return fetch_single_range(store, data_uri, msg_start + rel_pos, sec_len).await;
        }
        rel_pos += sec_len;
        if (rel_pos - buf_rel_start) as usize >= buf.len() && rel_pos < msg_len {
            let take = (msg_len - rel_pos).min(4096);
            buf = fetch_single_range(store, data_uri, msg_start + rel_pos, take).await?;
            buf_rel_start = rel_pos;
        }
    }
    Err(ZarrError::Codec {
        codec: "grib2".into(),
        chunk_key: data_uri.to_string(),
        detail: "GRIB2 message contains no Section 3 Grid Definition Section".into(),
    })
}

async fn scan_grib2_headers<S: ZarrStore>(
    store: &S,
    data_uri: &str,
) -> Result<(Vec<Grib2FieldEntry>, Option<Vec<u8>>), ZarrError> {
    let Some(file_size) = store.external_size(data_uri).await? else {
        return Err(ZarrError::NotFound {
            key: data_uri.to_string(),
        });
    };
    if file_size < 20 {
        return Err(ZarrError::NotAZarrStore {
            searched: "GRIB2 message header (file < 20 bytes)",
        });
    }

    let mut entries = Vec::new();
    let mut first_sec3: Option<Vec<u8>> = None;
    let mut offset = 0u64;
    let mut msgs_scanned = 0usize;
    let mut bytes_scanned = 0usize;

    let read_bounded = |store: &S,
                        uri: &str,
                        off: u64,
                        len: u64,
                        bytes_scanned: &mut usize|
     -> Result<u64, ZarrError> {
        let len_u = usize::try_from(len).unwrap_or(usize::MAX);
        let next = bytes_scanned.saturating_add(len_u);
        if next > MAX_GRIB2_SCAN_BYTES {
            return Err(ZarrError::CapExceeded {
                kind: "grib2_scan_bytes",
                computed: next,
                cap: MAX_GRIB2_SCAN_BYTES,
            });
        }
        *bytes_scanned = next;
        let _ = (store, uri, off);
        Ok(len)
    };

    while offset + 16 <= file_size {
        msgs_scanned += 1;
        if msgs_scanned > MAX_GRIB2_SCAN_MESSAGES {
            return Err(ZarrError::CapExceeded {
                kind: "grib2_scan_messages",
                computed: msgs_scanned,
                cap: MAX_GRIB2_SCAN_MESSAGES,
            });
        }

        let head_len = (file_size - offset).min(1024);
        let req_len = read_bounded(store, data_uri, offset, head_len, &mut bytes_scanned)?;
        let mut win = fetch_single_range(store, data_uri, offset, req_len).await?;
        let mut win_abs_start = offset;

        let sec0 = parse_section0(&win, data_uri)?;
        let msg_end = offset
            .checked_add(sec0.total_length)
            .filter(|&e| e <= file_size)
            .ok_or_else(|| ZarrError::Codec {
                codec: "grib2".into(),
                chunk_key: data_uri.to_string(),
                detail: format!(
                    "GRIB2 message at offset {offset} length {} exceeds file size {file_size}",
                    sec0.total_length
                ),
            })?;

        let mut abs_pos = offset + 16;
        let mut cur_sec1: Option<Vec<u8>> = None;
        let mut cur_sec4: Option<Vec<u8>> = None;
        let mut sub_idx = 0usize;

        while abs_pos + 4 <= msg_end {
            if abs_pos < win_abs_start || abs_pos + 5 > win_abs_start + win.len() as u64 {
                let rem = msg_end - abs_pos;
                let take = rem.min(1024);
                let rl = read_bounded(store, data_uri, abs_pos, take, &mut bytes_scanned)?;
                win = fetch_single_range(store, data_uri, abs_pos, rl).await?;
                win_abs_start = abs_pos;
            }
            let local = (abs_pos - win_abs_start) as usize;
            if local + 4 <= win.len() && &win[local..local + 4] == b"7777" {
                break;
            }
            if local + 5 > win.len() {
                return Err(ZarrError::Codec {
                    codec: "grib2".into(),
                    chunk_key: data_uri.to_string(),
                    detail: "truncated GRIB2 section header during scan".into(),
                });
            }
            let sec_len = u32::from_be_bytes(win[local..local + 4].try_into().unwrap()) as u64;
            let sec_num = win[local + 4];
            if sec_len < 5 || abs_pos + sec_len > msg_end {
                return Err(ZarrError::Codec {
                    codec: "grib2".into(),
                    chunk_key: data_uri.to_string(),
                    detail: format!("invalid GRIB2 Section {sec_num} length {sec_len}"),
                });
            }

            if matches!(sec_num, 1 | 3 | 4) {
                let sec_len_u = sec_len as usize;
                let sec_bytes = if local + sec_len_u <= win.len() {
                    win[local..local + sec_len_u].to_vec()
                } else {
                    let rl = read_bounded(store, data_uri, abs_pos, sec_len, &mut bytes_scanned)?;
                    fetch_single_range(store, data_uri, abs_pos, rl).await?
                };
                match sec_num {
                    1 => cur_sec1 = Some(sec_bytes),
                    3 if first_sec3.is_none() => {
                        first_sec3 = Some(sec_bytes);
                    }
                    4 => cur_sec4 = Some(sec_bytes),
                    _ => {}
                }
            } else if sec_num == 7 {
                let sec4 = cur_sec4.as_deref().ok_or_else(|| ZarrError::Codec {
                    codec: "grib2".into(),
                    chunk_key: data_uri.to_string(),
                    detail: "GRIB2 Section 7 encountered before Section 4".into(),
                })?;
                entries.push(parser::parse_section4_entry(
                    sec0.discipline,
                    cur_sec1.as_deref(),
                    sec4,
                    offset,
                    sec0.total_length,
                    sub_idx,
                )?);
                sub_idx += 1;
            }

            abs_pos += sec_len;
        }

        offset = msg_end;
    }

    Ok((entries, first_sec3))
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct F64Ord(u64);

impl F64Ord {
    fn from_f64(v: f64) -> Self {
        let norm = if v == 0.0 { 0.0_f64 } else { v };
        let bits = norm.to_bits();
        let key = if (bits >> 63) != 0 { !bits } else { bits ^ (1u64 << 63) };
        Self(key)
    }
}

fn dedup_sorted_f64(vals: Vec<f64>) -> Vec<f64> {
    let mut map: BTreeMap<F64Ord, f64> = BTreeMap::new();
    for v in vals {
        if v.is_finite() {
            map.insert(F64Ord::from_f64(v), v);
        }
    }
    map.into_values().collect()
}

fn encode_f64_le_bytes(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_vlen_utf8_bytes(strs: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(strs.len() as u32).to_le_bytes());
    for s in strs {
        let b = s.as_bytes();
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
    }
    out
}

fn synthesize_hierarchy(
    entries: &[Grib2FieldEntry],
    grid: &GridGeometry,
    gm_attrs: BTreeMap<String, Value>,
    y_vals: &[f64],
    x_vals: &[f64],
) -> Result<(ZarrHierarchy, HashMap<String, Grib2ChunkRef>, HashMap<String, Vec<u8>>), ZarrError> {
    let (ni, nj) = grid.dimensions();
    let (y_name, x_name) = grid.spatial_dim_names();

    let mut all_steps_raw = Vec::new();
    let mut level_axes_raw: BTreeMap<String, (Option<String>, Vec<f64>)> = BTreeMap::new();
    let mut all_members_set = BTreeSet::new();
    let mut ref_time: Option<String> = None;

    for e in entries {
        if ref_time.is_none() {
            ref_time.clone_from(&e.ref_time);
        }
        if let Some(s) = e.step_hours {
            all_steps_raw.push(s);
        }
        if let (Some(ldim), Some(lval)) = (&e.level_dim, e.level_value) {
            let slot = level_axes_raw
                .entry(ldim.clone())
                .or_insert_with(|| (e.level_units.clone(), Vec::new()));
            slot.1.push(lval);
        }
        if let Some(m) = &e.member {
            all_members_set.insert(m.clone());
        }
    }

    let steps = dedup_sorted_f64(all_steps_raw);
    let level_axes: BTreeMap<String, (Option<String>, Vec<f64>)> = level_axes_raw
        .into_iter()
        .map(|(k, (u, vals))| (k, (u, dedup_sorted_f64(vals))))
        .collect();

    let members_vec: Vec<String> = all_members_set.into_iter().collect();
    let members_numeric: Option<Vec<f64>> = if !members_vec.is_empty()
        && members_vec.iter().all(|m| m.parse::<f64>().is_ok())
    {
        Some(dedup_sorted_f64(
            members_vec.iter().filter_map(|m| m.parse::<f64>().ok()).collect(),
        ))
    } else {
        None
    };

    let mut nodes: BTreeMap<String, ZarrNode> = BTreeMap::new();
    let mut root_attrs = BTreeMap::new();
    root_attrs.insert("Conventions".into(), json!("CF-1.8"));
    root_attrs.insert("title".into(), json!("GRIB2 Virtual Zarr Store"));
    if let Some(ref rt) = ref_time {
        root_attrs.insert("forecast_reference_time".into(), json!(rt));
    }
    nodes.insert(String::new(), ZarrNode::Group(GroupMeta { attributes: root_attrs }));

    // 0-D CRS marker `spatial_ref`
    nodes.insert(
        "spatial_ref".into(),
        ZarrNode::Array(ArrayMeta {
            version: ZarrVersion::V3,
            shape: Vec::new(),
            chunk_shape: Vec::new(),
            dtype: SampleType::Int32,
            string_dtype: None,
            endianness: Endianness::Little,
            fill_value: Some(0.0),
            codecs: vec![CodecSpec {
                name: "bytes".into(),
                configuration: json!({"endian": "little"}),
            }],
            chunk_key: ChunkKeyEncoding::Default { separator: '/' },
            dimension_names: None,
            attributes: gm_attrs,
            order_f: false,
        }),
    );

    let mut inline_chunks: HashMap<String, Vec<u8>> = HashMap::new();
    let insert_f64_coord = |nodes: &mut BTreeMap<String, ZarrNode>,
                            inline: &mut HashMap<String, Vec<u8>>,
                            name: &str,
                            vals: &[f64],
                            attrs: BTreeMap<String, Value>| {
        nodes.insert(
            name.to_string(),
            ZarrNode::Array(ArrayMeta {
                version: ZarrVersion::V3,
                shape: vec![vals.len() as u64],
                chunk_shape: vec![vals.len().max(1) as u64],
                dtype: SampleType::Float64,
                string_dtype: None,
                endianness: Endianness::Little,
                fill_value: None,
                codecs: vec![CodecSpec {
                    name: "bytes".into(),
                    configuration: json!({"endian": "little"}),
                }],
                chunk_key: ChunkKeyEncoding::Default { separator: '/' },
                dimension_names: Some(vec![Some(name.to_string())]),
                attributes: attrs,
                order_f: false,
            }),
        );
        inline.insert(format!("{name}/c/0"), encode_f64_le_bytes(vals));
    };

    // Spatial 1-D coordinate arrays
    let mut x_attrs = BTreeMap::new();
    let mut y_attrs = BTreeMap::new();
    if grid.is_geographic() {
        x_attrs.insert("standard_name".into(), json!("longitude"));
        x_attrs.insert("units".into(), json!("degrees_east"));
        y_attrs.insert("standard_name".into(), json!("latitude"));
        y_attrs.insert("units".into(), json!("degrees_north"));
    } else {
        x_attrs.insert("standard_name".into(), json!("projection_x_coordinate"));
        x_attrs.insert("units".into(), json!("m"));
        y_attrs.insert("standard_name".into(), json!("projection_y_coordinate"));
        y_attrs.insert("units".into(), json!("m"));
    }
    x_attrs.insert("axis".into(), json!("X"));
    y_attrs.insert("axis".into(), json!("Y"));
    insert_f64_coord(&mut nodes, &mut inline_chunks, x_name, x_vals, x_attrs);
    insert_f64_coord(&mut nodes, &mut inline_chunks, y_name, y_vals, y_attrs);

    // Non-spatial coordinate arrays
    if !steps.is_empty() {
        let mut attrs = BTreeMap::new();
        attrs.insert("standard_name".into(), json!("forecast_period"));
        attrs.insert("units".into(), json!("hours"));
        insert_f64_coord(&mut nodes, &mut inline_chunks, "step", &steps, attrs);
    }
    for (ldim, (units, vals)) in &level_axes {
        let mut attrs = BTreeMap::new();
        if let Some(u) = units {
            attrs.insert("units".into(), json!(u));
        }
        if ldim == "isobaricInhPa" {
            attrs.insert("standard_name".into(), json!("air_pressure"));
            attrs.insert("positive".into(), json!("down"));
        }
        attrs.insert("axis".into(), json!("Z"));
        insert_f64_coord(&mut nodes, &mut inline_chunks, ldim, vals, attrs);
    }
    if let Some(ref mnums) = members_numeric {
        let mut attrs = BTreeMap::new();
        attrs.insert("standard_name".into(), json!("realization"));
        attrs.insert("units".into(), json!("1"));
        insert_f64_coord(&mut nodes, &mut inline_chunks, "member", mnums, attrs);
    } else if !members_vec.is_empty() {
        let mut attrs = BTreeMap::new();
        attrs.insert("standard_name".into(), json!("realization"));
        nodes.insert(
            "member".into(),
            ZarrNode::Array(ArrayMeta {
                version: ZarrVersion::V3,
                shape: vec![members_vec.len() as u64],
                chunk_shape: vec![members_vec.len().max(1) as u64],
                dtype: SampleType::Uint8,
                string_dtype: Some(StringDtype::VlenUtf8),
                endianness: Endianness::Little,
                fill_value: None,
                codecs: vec![CodecSpec {
                    name: "vlen-utf8".into(),
                    configuration: Value::Null,
                }],
                chunk_key: ChunkKeyEncoding::Default { separator: '/' },
                dimension_names: Some(vec![Some("member".into())]),
                attributes: attrs,
                order_f: false,
            }),
        );
        inline_chunks.insert("member/c/0".into(), encode_vlen_utf8_bytes(&members_vec));
    }

    // Group entries by `(short_name, level_key)` -> flat variable name.
    let mut grouped: BTreeMap<String, Vec<&Grib2FieldEntry>> = BTreeMap::new();
    for e in entries {
        let var_name = if e.level_key.is_empty() {
            e.short_name.clone()
        } else {
            format!("{}_{}", e.short_name, e.level_key)
        };
        grouped.entry(var_name).or_default().push(e);
    }

    let mut chunk_refs: HashMap<String, Grib2ChunkRef> = HashMap::new();
    let chunk_enc = ChunkKeyEncoding::Default { separator: '/' };

    for (var_name, group_entries) in grouped {
        let has_step = !steps.is_empty() && group_entries.iter().any(|e| e.step_hours.is_some());
        let has_member =
            !members_vec.is_empty() && group_entries.iter().any(|e| e.member.is_some());
        let level_dim = group_entries.iter().find_map(|e| e.level_dim.clone());

        let mut shape: Vec<u64> = Vec::new();
        let mut chunk_shape: Vec<u64> = Vec::new();
        let mut dim_names: Vec<Option<String>> = Vec::new();

        if has_step {
            shape.push(steps.len() as u64);
            chunk_shape.push(1);
            dim_names.push(Some("step".into()));
        }
        if let Some(ref ldim) = level_dim {
            let llen = level_axes.get(ldim).map(|(_, v)| v.len()).unwrap_or(1);
            shape.push(llen as u64);
            chunk_shape.push(1);
            dim_names.push(Some(ldim.clone()));
        }
        if has_member {
            let mlen = members_numeric
                .as_ref()
                .map(|v| v.len())
                .unwrap_or(members_vec.len());
            shape.push(mlen as u64);
            chunk_shape.push(1);
            dim_names.push(Some("member".into()));
        }
        shape.push(u64::from(nj));
        shape.push(u64::from(ni));
        chunk_shape.push(u64::from(nj));
        chunk_shape.push(u64::from(ni));
        dim_names.push(Some(y_name.into()));
        dim_names.push(Some(x_name.into()));

        let mut submessages_map = serde_json::Map::new();
        let default_sub = group_entries[0].submessage_index;
        let mut has_mixed_sub = false;

        for e in &group_entries {
            let mut idx_vec = Vec::with_capacity(shape.len());
            if has_step {
                let s_val = e.step_hours.unwrap_or(steps[0]);
                let s_idx = steps
                    .iter()
                    .position(|&s| F64Ord::from_f64(s) == F64Ord::from_f64(s_val))
                    .unwrap_or(0);
                idx_vec.push(s_idx as u64);
            }
            if let Some(ref ldim) = level_dim {
                let l_vals = &level_axes[ldim].1;
                let l_val = e.level_value.unwrap_or(l_vals[0]);
                let l_idx = l_vals
                    .iter()
                    .position(|&l| F64Ord::from_f64(l) == F64Ord::from_f64(l_val))
                    .unwrap_or(0);
                idx_vec.push(l_idx as u64);
            }
            if has_member {
                let m_idx = if let Some(ref mnums) = members_numeric {
                    let mv = e.member.as_deref().and_then(|s| s.parse::<f64>().ok()).unwrap_or(mnums[0]);
                    mnums
                        .iter()
                        .position(|&m| F64Ord::from_f64(m) == F64Ord::from_f64(mv))
                        .unwrap_or(0)
                } else {
                    let ms = e.member.as_deref().unwrap_or(&members_vec[0]);
                    members_vec.iter().position(|m| m == ms).unwrap_or(0)
                };
                idx_vec.push(m_idx as u64);
            }
            idx_vec.push(0);
            idx_vec.push(0);

            let rel_key = chunk_enc.key(&idx_vec);
            let full_key = format!("{var_name}/{rel_key}");
            if let Some(length) = e.length {
                chunk_refs.insert(
                    full_key.clone(),
                    Grib2ChunkRef {
                        offset: e.offset,
                        length,
                    },
                );
            }
            if e.submessage_index != default_sub {
                has_mixed_sub = true;
            }
            submessages_map.insert(full_key, json!(e.submessage_index));
        }

        let mut codec_cfg = serde_json::Map::new();
        codec_cfg.insert("expected_ni".into(), json!(ni));
        codec_cfg.insert("expected_nj".into(), json!(nj));
        codec_cfg.insert("submessage_index".into(), json!(default_sub));
        if has_mixed_sub {
            codec_cfg.insert("submessages".into(), Value::Object(submessages_map));
        }

        let mut var_attrs = BTreeMap::new();
        var_attrs.insert("grid_mapping".into(), json!("spatial_ref"));
        var_attrs.insert("short_name".into(), json!(group_entries[0].short_name));
        var_attrs.insert("level_type".into(), json!(group_entries[0].level_key));
        var_attrs.insert("_FillValue".into(), json!("NaN"));
        if let Some(ref rt) = group_entries[0].ref_time {
            var_attrs.insert("forecast_reference_time".into(), json!(rt));
        }

        nodes.insert(
            var_name,
            ZarrNode::Array(ArrayMeta {
                version: ZarrVersion::V3,
                shape,
                chunk_shape,
                dtype: SampleType::Float32,
                string_dtype: None,
                endianness: if cfg!(target_endian = "big") {
                    Endianness::Big
                } else {
                    Endianness::Little
                },
                fill_value: Some(f64::NAN),
                codecs: vec![CodecSpec {
                    name: "grib2".into(),
                    configuration: Value::Object(codec_cfg),
                }],
                chunk_key: chunk_enc.clone(),
                dimension_names: Some(dim_names),
                attributes: var_attrs,
                order_f: false,
            }),
        );
    }

    Ok((ZarrHierarchy::from_v3_nodes(nodes), chunk_refs, inline_chunks))
}

impl<S: ZarrStore> VirtualChunkResolver for Grib2Store<S> {
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        let loc = if let Some(inline) = self.inline_chunks.get(trimmed) {
            Some(ChunkLocation::Inline(inline.clone()))
        } else {
            self.chunk_refs.get(trimmed).map(|r| ChunkLocation::ByteRange {
                uri: Arc::clone(&self.data_uri),
                offset: r.offset,
                length: r.length,
            })
        };
        Box::pin(async move { Ok(loc) })
    }

    fn resolve_chunks<'a>(
        &'a self,
        keys: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Option<ChunkLocation>>, ZarrError>> {
        let out: Vec<Option<ChunkLocation>> = keys
            .iter()
            .map(|k| {
                let trimmed = k.trim_start_matches('/');
                if let Some(inline) = self.inline_chunks.get(trimmed) {
                    Some(ChunkLocation::Inline(inline.clone()))
                } else {
                    self.chunk_refs.get(trimmed).map(|r| ChunkLocation::ByteRange {
                        uri: Arc::clone(&self.data_uri),
                        offset: r.offset,
                        length: r.length,
                    })
                }
            })
            .collect();
        Box::pin(async move { Ok(out) })
    }
}

impl<S: ZarrStore> ZarrStore for Grib2Store<S> {
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        let trimmed = key.trim_start_matches('/');
        if let Some(inline) = self.inline_chunks.get(trimmed) {
            let bytes = inline.clone();
            return Box::pin(async move { Ok(Some(bytes)) });
        }
        Box::pin(async move { Ok(None) })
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

    fn external_size<'a>(&'a self, uri: &'a str) -> BoxFuture<'a, Result<Option<u64>, ZarrError>> {
        self.inner.external_size(uri)
    }
}
