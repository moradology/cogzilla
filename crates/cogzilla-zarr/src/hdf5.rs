//! Pure-Rust, read-only HDF5 & NetCDF-4 reader implementing [`ZarrStore`] +
//! [`VirtualChunkResolver`].
//!
//! Supports Superblock v0–v3, Object Headers v1/v2 (`OHDR`/`OCHK`), v1 groups (`TREE`+`SNOD`+`HEAP`),
//! v2 groups & dense attributes (`FRHP`/`FHDB`/`FHIB` + `BTHD`/`BTLF`/`BTIN`), Global Heap (`GCOL`)
//! `NC_STRING` & `DIMENSION_LIST` object references, Compact/Contiguous (with virtual strip chunking),
//! Chunked B-Tree v1, Chunked v4 Single/Implicit/Fixed-Array/Extensible-Array/B-Tree v2, per-chunk
//! `filter_mask`, and explicit `501 Not Implemented` on NetCDF-3 (`CDF\x01`/`CDF\x02`/`CDF\x05`) and
//! unsupported HDF5 filters.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::codecs::MAX_DECODED_CHUNK_BYTES;
use crate::hierarchy::{BoxFuture, GroupMeta, ZarrHierarchy, ZarrNode, ZarrStore};
use crate::virtual_store::{ChunkLocation, VirtualChunkResolver};
use crate::{
    ArrayMeta, ChunkKeyEncoding, CodecSpec, Endianness, SampleType, StringDtype, ZarrError,
    ZarrVersion,
};

/// Standard 8-byte HDF5 file signature (`\x89HDF\r\n\x1a\n`).
pub const HDF5_MAGIC: [u8; 8] = *b"\x89HDF\r\n\x1a\n";

/// Initial speculative Range GET size when opening an HDF5/NetCDF-4 file (64 KiB).
pub const SPECULATIVE_HEAD_BYTES: u64 = 64 * 1024;

const MAX_USER_BLOCK_OFFSET: usize = 32 * 1024;
const MAX_OHDR_CONTINUATIONS: usize = 32;
const MAX_BTREE_DEPTH: usize = 16;
const MAX_BTREE_ENTRIES: usize = 65_536;
const MAX_FRACTAL_INDIRECT_DEPTH: usize = 8;
const MAX_FRACTAL_ROWS: usize = 64;
const MAX_GROUP_NODES: usize = 16_384;
const MAX_ATTRS_PER_OBJECT: usize = 4_096;
const MAX_LINKS_PER_GROUP: usize = 16_384;
const MAX_GCOL_OBJECTS: usize = 65_536;
const MAX_META_READ_BYTES: usize = 16 * 1024 * 1024;
const MAX_CONTINUATION_BYTES: usize = 4 * 1024 * 1024;
const MAX_VISITED_ADDRS: usize = 65_536;

/// Locate [`HDF5_MAGIC`] at offset `0` or power-of-two user-block offsets (`512, 1024, ...`).
pub fn find_hdf5_signature(head: &[u8]) -> Option<usize> {
    if head.len() >= 8 && head[..8] == HDF5_MAGIC {
        return Some(0);
    }
    let mut off = 512usize;
    while off <= MAX_USER_BLOCK_OFFSET && off + 8 <= head.len() {
        if head[off..off + 8] == HDF5_MAGIC {
            return Some(off);
        }
        off *= 2;
    }
    None
}

/// Return `true` if `head` starts with (or contains at a valid user-block boundary) [`HDF5_MAGIC`].
pub fn has_hdf5_magic(head: &[u8]) -> bool {
    find_hdf5_signature(head).is_some()
}

/// Return `true` if `head` begins with NetCDF-3 classic (`CDF\x01`), 64-bit offset (`CDF\x02`),
/// or CDF-5 (`CDF\x05`) magic bytes.
pub fn is_netcdf3_magic(head: &[u8]) -> bool {
    head.len() >= 4 && matches!(&head[..4], b"CDF\x01" | b"CDF\x02" | b"CDF\x05")
}

/// Return `true` if `uri` (ignoring `?query` and `#fragment`) carries an HDF5 / NetCDF-4 file
/// extension (`.nc`, `.nc4`, `.h5`, `.he5`).
pub fn is_hdf5_path(uri: &str) -> bool {
    let base = uri.split(['?', '#']).next().unwrap_or(uri).trim();
    let lower = base.to_ascii_lowercase();
    lower.ends_with(".nc")
        || lower.ends_with(".nc4")
        || lower.ends_with(".h5")
        || lower.ends_with(".he5")
}

fn netcdf3_unsupported_error() -> ZarrError {
    ZarrError::UnsupportedOperation {
        detail: "NetCDF-3 classic/64-bit format (CDF) is not supported; convert to NetCDF-4/HDF5 or Zarr".into(),
    }
}

#[derive(Debug, Clone, Copy)]
struct Superblock {
    size_of_offsets: u8,
    size_of_lengths: u8,
    base_address: u64,
    root_group_addr: u64,
    undef_addr: u64,
}

impl Superblock {
    fn parse(buf: &[u8], sb_off: usize) -> Result<Self, ZarrError> {
        let s = buf.get(sb_off..).ok_or(ZarrError::NotAZarrStore {
            searched: "HDF5 superblock",
        })?;
        if s.len() < 16 || s[..8] != HDF5_MAGIC {
            return Err(ZarrError::NotAZarrStore {
                searched: "HDF5 superblock (\\x89HDF\\r\\n\\x1a\\n)",
            });
        }
        let version = s[8];
        match version {
            0 | 1 => {
                if s.len() < 24 {
                    return Err(ZarrError::Io {
                        key: "hdf5".into(),
                        message: "truncated HDF5 superblock v0/v1".into(),
                    });
                }
                let size_of_offsets = s[13];
                let size_of_lengths = s[14];
                validate_width("size_of_offsets", size_of_offsets)?;
                validate_width("size_of_lengths", size_of_lengths)?;
                let o = size_of_offsets as usize;
                let mut pos = if version == 0 { 24usize } else { 28usize };
                let need = pos + 4 * o + 2 * o + 24;
                if s.len() < need {
                    return Err(ZarrError::Io {
                        key: "hdf5".into(),
                        message: "truncated HDF5 superblock v0/v1 root entry".into(),
                    });
                }
                let base_address = read_uint(&s[pos..pos + o]);
                pos += 4 * o; // base + freespace + eof + driver
                let _link_name_off = read_uint(&s[pos..pos + o]);
                let root_group_addr = read_uint(&s[pos + o..pos + 2 * o]);
                Ok(Self {
                    size_of_offsets,
                    size_of_lengths,
                    base_address,
                    root_group_addr,
                    undef_addr: undef_for_width(size_of_offsets),
                })
            }
            2 | 3 => {
                let size_of_offsets = s[9];
                let size_of_lengths = s[10];
                validate_width("size_of_offsets", size_of_offsets)?;
                validate_width("size_of_lengths", size_of_lengths)?;
                let o = size_of_offsets as usize;
                let need = 12 + 4 * o + 4;
                if s.len() < need {
                    return Err(ZarrError::Io {
                        key: "hdf5".into(),
                        message: "truncated HDF5 superblock v2/v3".into(),
                    });
                }
                let base_address = read_uint(&s[12..12 + o]);
                let root_group_addr = read_uint(&s[12 + 3 * o..12 + 4 * o]);
                Ok(Self {
                    size_of_offsets,
                    size_of_lengths,
                    base_address,
                    root_group_addr,
                    undef_addr: undef_for_width(size_of_offsets),
                })
            }
            other => Err(ZarrError::UnsupportedVersion(other as u64)),
        }
    }

    #[inline]
    fn o(&self) -> usize {
        self.size_of_offsets as usize
    }

    #[inline]
    fn l(&self) -> usize {
        self.size_of_lengths as usize
    }

    #[inline]
    fn is_undef(&self, addr: u64) -> bool {
        addr == self.undef_addr
    }

    #[inline]
    fn to_phys(&self, rel_addr: u64) -> Result<u64, ZarrError> {
        self.base_address
            .checked_add(rel_addr)
            .ok_or_else(|| ZarrError::Io {
                key: "hdf5".into(),
                message: format!("address overflow: {} + {rel_addr}", self.base_address),
            })
    }

    #[inline]
    fn read_off(&self, slice: &[u8]) -> u64 {
        read_uint(&slice[..self.o()])
    }

    #[inline]
    fn read_len(&self, slice: &[u8]) -> u64 {
        read_uint(&slice[..self.l()])
    }
}

fn validate_width(field: &'static str, w: u8) -> Result<(), ZarrError> {
    if matches!(w, 2 | 4 | 8) {
        Ok(())
    } else {
        Err(ZarrError::BadField {
            field,
            detail: format!("invalid HDF5 integer width {w} (expected 2, 4, or 8)"),
        })
    }
}

#[inline]
fn undef_for_width(w: u8) -> u64 {
    match w {
        2 => 0xFFFF,
        4 => 0xFFFF_FFFF,
        _ => u64::MAX,
    }
}

#[inline]
fn read_uint(bytes: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let n = bytes.len().min(8);
    buf[..n].copy_from_slice(&bytes[..n]);
    u64::from_le_bytes(buf)
}

#[inline]
fn read_u16_le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

#[inline]
fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn read_u64_le(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}

#[inline]
fn align8(n: usize) -> usize {
    (n + 7) & !7
}

#[inline]
fn bytes_needed_for(val: u64) -> usize {
    if val == 0 {
        1
    } else {
        ((64 - val.leading_zeros()) as usize).div_ceil(8)
    }
}

/// Async metadata & index block reader over `S: ZarrStore` with zero-copy access to the initial
/// 64 KiB speculative head buffer and an in-memory block cache.
struct Hdf5Io<'a, S: ZarrStore> {
    store: &'a S,
    key: &'a str,
    head: &'a [u8],
    blocks: Mutex<HashMap<(u64, usize), Arc<[u8]>>>,
}

impl<'a, S: ZarrStore> Hdf5Io<'a, S> {
    fn new(store: &'a S, key: &'a str, head: &'a [u8]) -> Self {
        Self {
            store,
            key,
            head,
            blocks: Mutex::new(HashMap::new()),
        }
    }

    async fn read_exact(&self, phys: u64, len: usize) -> Result<Vec<u8>, ZarrError> {
        if len == 0 {
            return Ok(Vec::new());
        }
        if len > MAX_META_READ_BYTES {
            return Err(ZarrError::CapExceeded {
                kind: "hdf5_metadata_block_bytes",
                computed: len,
                cap: MAX_META_READ_BYTES,
            });
        }
        let end = phys.checked_add(len as u64).ok_or_else(|| ZarrError::Io {
            key: self.key.to_string(),
            message: format!("HDF5 read range {phys}+{len} overflows u64"),
        })?;
        if end <= self.head.len() as u64 {
            return Ok(self.head[phys as usize..end as usize].to_vec());
        }
        if let Some(hit) = self.blocks.lock().unwrap().get(&(phys, len)).cloned() {
            return Ok(hit.to_vec());
        }
        let mut res = self
            .store
            .get_ranges_for_key(self.key, &[(phys, len as u64)])
            .await?;
        let Some(bytes) = res.pop().flatten() else {
            return Err(ZarrError::Io {
                key: self.key.to_string(),
                message: format!("truncated HDF5 read at {phys}..{end}"),
            });
        };
        if bytes.len() < len {
            return Err(ZarrError::Io {
                key: self.key.to_string(),
                message: format!(
                    "short HDF5 read at {phys}: got {} bytes, expected {len}",
                    bytes.len()
                ),
            });
        }
        let arc: Arc<[u8]> = Arc::from(bytes.as_slice());
        let mut guard = self.blocks.lock().unwrap();
        if guard.len() < 4096 {
            guard.insert((phys, len), arc);
        }
        Ok(bytes)
    }

    async fn read_up_to(&self, phys: u64, max_len: usize) -> Result<Vec<u8>, ZarrError> {
        if max_len == 0 {
            return Ok(Vec::new());
        }
        let capped = max_len.min(MAX_META_READ_BYTES);
        if (phys as usize) < self.head.len() {
            let avail = self.head.len() - (phys as usize);
            if avail >= capped || self.head.len() < SPECULATIVE_HEAD_BYTES as usize {
                let take = avail.min(capped);
                return Ok(self.head[phys as usize..phys as usize + take].to_vec());
            }
        }
        let end = phys.checked_add(capped as u64).ok_or_else(|| ZarrError::Io {
            key: self.key.to_string(),
            message: format!("HDF5 read range {phys}+{capped} overflows u64"),
        })?;
        let bytes = match self.store.get_range(self.key, phys, end).await {
            Ok(Some(b)) => b,
            Ok(None) => {
                return Err(ZarrError::NotFound {
                    key: self.key.to_string(),
                });
            }
            Err(_) => {
                // Backends like MemoryStore/FsStore error when `end > total_len`; clamp via `size()`.
                let Some(total) = self.store.size(self.key).await? else {
                    return Err(ZarrError::NotFound {
                        key: self.key.to_string(),
                    });
                };
                if phys >= total {
                    return Ok(Vec::new());
                }
                let clamped_end = end.min(total);
                self.store
                    .get_range(self.key, phys, clamped_end)
                    .await?
                    .unwrap_or_default()
            }
        };
        Ok(bytes)
    }

    async fn read_batch(&self, reqs: &[(u64, usize)]) -> Result<Vec<Vec<u8>>, ZarrError> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = vec![Vec::new(); reqs.len()];
        let mut misses: Vec<(usize, u64, usize)> = Vec::new();
        for (idx, &(phys, len)) in reqs.iter().enumerate() {
            if len == 0 {
                continue;
            }
            if len > MAX_META_READ_BYTES {
                return Err(ZarrError::CapExceeded {
                    kind: "hdf5_metadata_block_bytes",
                    computed: len,
                    cap: MAX_META_READ_BYTES,
                });
            }
            let end = phys.checked_add(len as u64).ok_or_else(|| ZarrError::Io {
                key: self.key.to_string(),
                message: format!("HDF5 batch range {phys}+{len} overflows u64"),
            })?;
            if end <= self.head.len() as u64 {
                out[idx] = self.head[phys as usize..end as usize].to_vec();
            } else if let Some(hit) = self.blocks.lock().unwrap().get(&(phys, len)).cloned() {
                out[idx] = hit.to_vec();
            } else {
                misses.push((idx, phys, len));
            }
        }
        if !misses.is_empty() {
            let raw_reqs: Vec<(u64, u64)> =
                misses.iter().map(|&(_, p, l)| (p, l as u64)).collect();
            let fetched = self.store.get_ranges_for_key(self.key, &raw_reqs).await?;
            if fetched.len() != misses.len() {
                return Err(ZarrError::Io {
                    key: self.key.to_string(),
                    message: format!(
                        "HDF5 batch read returned {} items, expected {}",
                        fetched.len(),
                        misses.len()
                    ),
                });
            }
            let mut guard = self.blocks.lock().unwrap();
            for ((slot, phys, len), bytes_opt) in misses.into_iter().zip(fetched) {
                let Some(bytes) = bytes_opt else {
                    return Err(ZarrError::Io {
                        key: self.key.to_string(),
                        message: format!("missing HDF5 metadata range at {phys}..{}", phys + len as u64),
                    });
                };
                if bytes.len() < len {
                    return Err(ZarrError::Io {
                        key: self.key.to_string(),
                        message: format!(
                            "short HDF5 batch read at {phys}: {} < {len}",
                            bytes.len()
                        ),
                    });
                }
                if guard.len() < 4096 {
                    guard.insert((phys, len), Arc::from(bytes.as_slice()));
                }
                out[slot] = bytes;
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
enum Hdf5Datatype {
    Numeric {
        sample_type: SampleType,
        endianness: Endianness,
    },
    FixedString {
        len: usize,
        padding: u8,
    },
    VlenString,
    ObjectRef,
    VlenSeq {
        base: Box<Hdf5Datatype>,
    },
    Unsupported,
}

impl Hdf5Datatype {
    fn elem_size(&self, sb: &Superblock) -> Option<usize> {
        match self {
            Self::Numeric { sample_type, .. } => Some(sample_type.bytes_per_sample()),
            Self::FixedString { len, .. } => Some(*len),
            Self::VlenString | Self::VlenSeq { .. } => Some(sb.o() + 8),
            Self::ObjectRef => Some(sb.o()),
            Self::Unsupported => None,
        }
    }

    fn parse(bytes: &[u8], sb: &Superblock) -> Result<Self, ZarrError> {
        if bytes.len() < 8 {
            return Err(ZarrError::Io {
                key: "hdf5".into(),
                message: "truncated HDF5 datatype message".into(),
            });
        }
        let class = bytes[0] & 0x0F;
        let size = read_u32_le(&bytes[4..8]) as usize;
        let bf0 = bytes[1];
        match class {
            0 => {
                // Fixed-Point (integers)
                let endianness = if (bf0 & 0x01) != 0 {
                    Endianness::Big
                } else {
                    Endianness::Little
                };
                let signed = (bf0 & 0x08) != 0;
                let sample_type = match (size, signed) {
                    (1, false) => SampleType::Uint8,
                    (1, true) => SampleType::Int8,
                    (2, false) => SampleType::Uint16,
                    (2, true) => SampleType::Int16,
                    (4, false) => SampleType::Uint32,
                    (4, true) => SampleType::Int32,
                    (8, false) => SampleType::Uint64,
                    (8, true) => SampleType::Int64,
                    _ => return Ok(Self::Unsupported),
                };
                Ok(Self::Numeric {
                    sample_type,
                    endianness,
                })
            }
            1 => {
                // Floating-Point
                let endianness = if (bf0 & 0x01) != 0 {
                    Endianness::Big
                } else {
                    Endianness::Little
                };
                let sample_type = match size {
                    2 => SampleType::Float16,
                    4 => SampleType::Float32,
                    8 => SampleType::Float64,
                    _ => return Ok(Self::Unsupported),
                };
                Ok(Self::Numeric {
                    sample_type,
                    endianness,
                })
            }
            3 => {
                // Fixed-length String
                let padding = bf0 & 0x0F;
                Ok(Self::FixedString { len: size, padding })
            }
            7 => {
                // Reference
                let ref_type = bf0 & 0x0F;
                if ref_type == 0 && size == sb.o() {
                    Ok(Self::ObjectRef)
                } else {
                    Ok(Self::Unsupported)
                }
            }
            8 => {
                // Enum: 8-byte header followed by base datatype
                if bytes.len() >= 16 {
                    Self::parse(&bytes[8..], sb)
                } else {
                    Ok(Self::Unsupported)
                }
            }
            9 => {
                // Variable-Length
                let vlen_type = bf0 & 0x0F;
                if vlen_type == 1 {
                    Ok(Self::VlenString)
                } else if bytes.len() >= 16 {
                    let base = Self::parse(&bytes[8..], sb)?;
                    Ok(Self::VlenSeq {
                        base: Box::new(base),
                    })
                } else {
                    Ok(Self::Unsupported)
                }
            }
            _ => Ok(Self::Unsupported),
        }
    }
}

#[derive(Debug, Clone)]
enum Dataspace {
    Scalar,
    Simple(Vec<u64>),
    Null,
}

impl Dataspace {
    fn parse(bytes: &[u8], sb: &Superblock) -> Result<Self, ZarrError> {
        if bytes.len() < 4 {
            return Err(ZarrError::Io {
                key: "hdf5".into(),
                message: "truncated HDF5 dataspace message".into(),
            });
        }
        let version = bytes[0];
        let rank = bytes[1] as usize;
        if rank > 16 {
            return Err(ZarrError::BadField {
                field: "dataspace.rank",
                detail: format!("HDF5 dataspace rank {rank} exceeds limit 16"),
            });
        }
        let l = sb.l();
        match version {
            1 => {
                if bytes.len() < 8 + rank * l {
                    return Err(ZarrError::Io {
                        key: "hdf5".into(),
                        message: "truncated HDF5 dataspace v1 dims".into(),
                    });
                }
                if rank == 0 {
                    return Ok(Self::Scalar);
                }
                let mut dims = Vec::with_capacity(rank);
                for i in 0..rank {
                    dims.push(sb.read_len(&bytes[8 + i * l..]));
                }
                Ok(Self::Simple(dims))
            }
            2 => {
                let ds_type = bytes[3];
                match ds_type {
                    0 => Ok(Self::Scalar),
                    2 => Ok(Self::Null),
                    1 => {
                        if bytes.len() < 4 + rank * l {
                            return Err(ZarrError::Io {
                                key: "hdf5".into(),
                                message: "truncated HDF5 dataspace v2 dims".into(),
                            });
                        }
                        let mut dims = Vec::with_capacity(rank);
                        for i in 0..rank {
                            dims.push(sb.read_len(&bytes[4 + i * l..]));
                        }
                        Ok(Self::Simple(dims))
                    }
                    other => Err(ZarrError::BadField {
                        field: "dataspace.type",
                        detail: format!("unknown HDF5 dataspace v2 type {other}"),
                    }),
                }
            }
            other => Err(ZarrError::UnsupportedVersion(other as u64)),
        }
    }
}

#[derive(Debug, Clone)]
enum DataLayout {
    Compact(Vec<u8>),
    Contiguous {
        addr: u64,
    },
    ChunkedV1 {
        btree_addr: u64,
        chunk_shape: Vec<u64>,
    },
    ChunkedV4Single {
        addr: u64,
        filtered_size: Option<u64>,
        filter_mask: u32,
        chunk_shape: Vec<u64>,
    },
    ChunkedV4Implicit {
        addr: u64,
        chunk_shape: Vec<u64>,
    },
    ChunkedV4FixedArray {
        addr: u64,
        page_bits: u8,
        chunk_shape: Vec<u64>,
    },
    ChunkedV4ExtensibleArray {
        addr: u64,
        chunk_shape: Vec<u64>,
    },
    ChunkedV4BTreeV2 {
        addr: u64,
        chunk_shape: Vec<u64>,
    },
}

impl DataLayout {
    fn parse(bytes: &[u8], sb: &Superblock, shape_hint: &[u64]) -> Result<Self, ZarrError> {
        if bytes.len() < 2 {
            return Err(ZarrError::Io {
                key: "hdf5".into(),
                message: "truncated HDF5 data layout message".into(),
            });
        }
        let version = bytes[0];
        let o = sb.o();
        let l = sb.l();
        match version {
            1 | 2 => {
                if bytes.len() < 8 {
                    return Err(ZarrError::Io {
                        key: "hdf5".into(),
                        message: "truncated HDF5 data layout v1/v2".into(),
                    });
                }
                let rank = bytes[1] as usize;
                let class = bytes[2];
                let mut pos = 8usize;
                match class {
                    0 => {
                        pos += rank * 4;
                        if pos + 4 > bytes.len() {
                            return Err(ZarrError::Io {
                                key: "hdf5".into(),
                                message: "truncated compact v1/v2 layout".into(),
                            });
                        }
                        let sz = read_u32_le(&bytes[pos..pos + 4]) as usize;
                        pos += 4;
                        let end = pos.checked_add(sz).filter(|&e| e <= bytes.len()).ok_or_else(
                            || ZarrError::Io {
                                key: "hdf5".into(),
                                message: "compact v1/v2 payload out of bounds".into(),
                            },
                        )?;
                        Ok(Self::Compact(bytes[pos..end].to_vec()))
                    }
                    1 => {
                        if pos + o > bytes.len() {
                            return Err(ZarrError::Io {
                                key: "hdf5".into(),
                                message: "truncated contiguous v1/v2 layout".into(),
                            });
                        }
                        let addr = sb.read_off(&bytes[pos..]);
                        Ok(Self::Contiguous { addr })
                    }
                    2 => {
                        if pos + o + rank * 4 > bytes.len() || rank == 0 {
                            return Err(ZarrError::Io {
                                key: "hdf5".into(),
                                message: "truncated chunked v1/v2 layout".into(),
                            });
                        }
                        let btree_addr = sb.read_off(&bytes[pos..]);
                        pos += o;
                        let ndims = rank - 1;
                        let mut chunk_shape = Vec::with_capacity(ndims);
                        for i in 0..ndims {
                            chunk_shape.push(read_u32_le(&bytes[pos + i * 4..pos + i * 4 + 4]) as u64);
                        }
                        Ok(Self::ChunkedV1 {
                            btree_addr,
                            chunk_shape,
                        })
                    }
                    other => Err(ZarrError::BadField {
                        field: "layout.class",
                        detail: format!("unknown HDF5 layout class {other}"),
                    }),
                }
            }
            3 => {
                let class = bytes[1];
                match class {
                    0 => {
                        if bytes.len() < 4 {
                            return Err(ZarrError::Io {
                                key: "hdf5".into(),
                                message: "truncated compact v3 layout".into(),
                            });
                        }
                        let sz = read_u16_le(&bytes[2..4]) as usize;
                        if 4 + sz > bytes.len() {
                            return Err(ZarrError::Io {
                                key: "hdf5".into(),
                                message: "compact v3 payload out of bounds".into(),
                            });
                        }
                        Ok(Self::Compact(bytes[4..4 + sz].to_vec()))
                    }
                    1 => {
                        if bytes.len() < 2 + o + l {
                            return Err(ZarrError::Io {
                                key: "hdf5".into(),
                                message: "truncated contiguous v3 layout".into(),
                            });
                        }
                        let addr = sb.read_off(&bytes[2..]);
                        Ok(Self::Contiguous { addr })
                    }
                    2 => {
                        if bytes.len() < 3 + o {
                            return Err(ZarrError::Io {
                                key: "hdf5".into(),
                                message: "truncated chunked v3 layout".into(),
                            });
                        }
                        let rank = bytes[2] as usize;
                        if rank == 0 {
                            return Err(ZarrError::BadField {
                                field: "layout.rank",
                                detail: "chunked v3 layout rank cannot be 0".into(),
                            });
                        }
                        let btree_addr = sb.read_off(&bytes[3..]);
                        let pos = 3 + o;
                        if pos + rank * 4 > bytes.len() {
                            return Err(ZarrError::Io {
                                key: "hdf5".into(),
                                message: "truncated chunked v3 dims".into(),
                            });
                        }
                        let ndims = rank - 1;
                        let mut chunk_shape = Vec::with_capacity(ndims);
                        for i in 0..ndims {
                            chunk_shape
                                .push(read_u32_le(&bytes[pos + i * 4..pos + i * 4 + 4]) as u64);
                        }
                        Ok(Self::ChunkedV1 {
                            btree_addr,
                            chunk_shape,
                        })
                    }
                    other => Err(ZarrError::BadField {
                        field: "layout.class",
                        detail: format!("unknown HDF5 layout v3 class {other}"),
                    }),
                }
            }
            4 => {
                let class = bytes[1];
                match class {
                    0 => {
                        if bytes.len() < 4 {
                            return Err(ZarrError::Io {
                                key: "hdf5".into(),
                                message: "truncated compact v4 layout".into(),
                            });
                        }
                        let sz = read_u16_le(&bytes[2..4]) as usize;
                        if 4 + sz > bytes.len() {
                            return Err(ZarrError::Io {
                                key: "hdf5".into(),
                                message: "compact v4 payload out of bounds".into(),
                            });
                        }
                        Ok(Self::Compact(bytes[4..4 + sz].to_vec()))
                    }
                    1 => {
                        if bytes.len() < 2 + o + l {
                            return Err(ZarrError::Io {
                                key: "hdf5".into(),
                                message: "truncated contiguous v4 layout".into(),
                            });
                        }
                        let addr = sb.read_off(&bytes[2..]);
                        Ok(Self::Contiguous { addr })
                    }
                    2 => {
                        if bytes.len() < 6 {
                            return Err(ZarrError::Io {
                                key: "hdf5".into(),
                                message: "truncated chunked v4 layout".into(),
                            });
                        }
                        let flags = bytes[2];
                        let ndims = bytes[3] as usize;
                        let dim_enc_len = bytes[4] as usize;
                        if ndims > 16 || !(1..=8).contains(&dim_enc_len) {
                            return Err(ZarrError::BadField {
                                field: "layout.v4",
                                detail: format!(
                                    "invalid v4 chunked ndims={ndims}, dim_enc_len={dim_enc_len}"
                                ),
                            });
                        }
                        let mut pos = 5usize;
                        if pos + ndims * dim_enc_len + 1 > bytes.len() {
                            return Err(ZarrError::Io {
                                key: "hdf5".into(),
                                message: "truncated chunked v4 dimensions".into(),
                            });
                        }
                        let mut chunk_shape = Vec::with_capacity(ndims);
                        for _ in 0..ndims {
                            chunk_shape.push(read_uint(&bytes[pos..pos + dim_enc_len]));
                            pos += dim_enc_len;
                        }
                        let idx_type = bytes[pos];
                        pos += 1;
                        match idx_type {
                            1 => {
                                // Single Chunk
                                let (filtered_size, filter_mask) = if (flags & 0x02) != 0 {
                                    if pos + l + 4 > bytes.len() {
                                        return Err(ZarrError::Io {
                                            key: "hdf5".into(),
                                            message: "truncated v4 single filtered chunk".into(),
                                        });
                                    }
                                    let fsz = sb.read_len(&bytes[pos..]);
                                    pos += l;
                                    let fm = read_u32_le(&bytes[pos..pos + 4]);
                                    pos += 4;
                                    (Some(fsz), fm)
                                } else {
                                    (None, 0)
                                };
                                if pos + o > bytes.len() {
                                    return Err(ZarrError::Io {
                                        key: "hdf5".into(),
                                        message: "truncated v4 single chunk address".into(),
                                    });
                                }
                                let addr = sb.read_off(&bytes[pos..]);
                                let _ = shape_hint;
                                Ok(Self::ChunkedV4Single {
                                    addr,
                                    filtered_size,
                                    filter_mask,
                                    chunk_shape,
                                })
                            }
                            2 => {
                                if pos + o > bytes.len() {
                                    return Err(ZarrError::Io {
                                        key: "hdf5".into(),
                                        message: "truncated v4 implicit chunk address".into(),
                                    });
                                }
                                let addr = sb.read_off(&bytes[pos..]);
                                Ok(Self::ChunkedV4Implicit { addr, chunk_shape })
                            }
                            3 => {
                                if pos + 1 + o > bytes.len() {
                                    return Err(ZarrError::Io {
                                        key: "hdf5".into(),
                                        message: "truncated v4 fixed array layout".into(),
                                    });
                                }
                                let page_bits = bytes[pos];
                                let addr = sb.read_off(&bytes[pos + 1..]);
                                Ok(Self::ChunkedV4FixedArray {
                                    addr,
                                    page_bits,
                                    chunk_shape,
                                })
                            }
                            4 => {
                                if pos + 5 + o > bytes.len() {
                                    return Err(ZarrError::Io {
                                        key: "hdf5".into(),
                                        message: "truncated v4 extensible array layout".into(),
                                    });
                                }
                                let addr = sb.read_off(&bytes[pos + 5..]);
                                Ok(Self::ChunkedV4ExtensibleArray { addr, chunk_shape })
                            }
                            5 => {
                                if pos + 6 + o > bytes.len() {
                                    return Err(ZarrError::Io {
                                        key: "hdf5".into(),
                                        message: "truncated v4 btree v2 layout".into(),
                                    });
                                }
                                let addr = sb.read_off(&bytes[pos + 6..]);
                                Ok(Self::ChunkedV4BTreeV2 { addr, chunk_shape })
                            }
                            other => Err(ZarrError::BadField {
                                field: "layout.chunk_index",
                                detail: format!("unknown HDF5 v4 chunk indexing type {other}"),
                            }),
                        }
                    }
                    other => Err(ZarrError::BadField {
                        field: "layout.class",
                        detail: format!("unknown HDF5 layout v4 class {other}"),
                    }),
                }
            }
            other => Err(ZarrError::UnsupportedVersion(other as u64)),
        }
    }
}

fn parse_filter_pipeline(
    bytes: &[u8],
    elem_bytes: usize,
    dataset_path: &str,
) -> Result<Vec<CodecSpec>, ZarrError> {
    if bytes.len() < 2 {
        return Err(ZarrError::Io {
            key: dataset_path.to_string(),
            message: "truncated HDF5 filter pipeline message".into(),
        });
    }
    let version = bytes[0];
    let nfilters = bytes[1] as usize;
    if nfilters > 32 {
        return Err(ZarrError::BadField {
            field: "filter_pipeline.nfilters",
            detail: format!("filter count {nfilters} exceeds HDF5 32-filter mask limit"),
        });
    }
    let mut pos = match version {
        1 => 8usize,
        2 => 2usize,
        other => return Err(ZarrError::UnsupportedVersion(other as u64)),
    };
    let mut codecs = Vec::with_capacity(nfilters);
    for _ in 0..nfilters {
        if pos + 2 > bytes.len() {
            return Err(ZarrError::Io {
                key: dataset_path.to_string(),
                message: "truncated HDF5 filter entry".into(),
            });
        }
        let filter_id = read_u16_le(&bytes[pos..pos + 2]);
        pos += 2;
        let name_len = if version == 1 || filter_id >= 256 {
            if pos + 2 > bytes.len() {
                return Err(ZarrError::Io {
                    key: dataset_path.to_string(),
                    message: "truncated HDF5 filter name length".into(),
                });
            }
            let nl = read_u16_le(&bytes[pos..pos + 2]) as usize;
            pos += 2;
            nl
        } else {
            0
        };
        if pos + 4 > bytes.len() {
            return Err(ZarrError::Io {
                key: dataset_path.to_string(),
                message: "truncated HDF5 filter flags/cd_nelmts".into(),
            });
        }
        let _flags = read_u16_le(&bytes[pos..pos + 2]);
        let n_cd = read_u16_le(&bytes[pos + 2..pos + 4]) as usize;
        pos += 4;

        let name_step = if version == 1 { align8(name_len) } else { name_len };
        if pos + name_step > bytes.len() {
            return Err(ZarrError::Io {
                key: dataset_path.to_string(),
                message: "truncated HDF5 filter name".into(),
            });
        }
        let filter_name = std::str::from_utf8(&bytes[pos..pos + name_len])
            .unwrap_or("")
            .trim_end_matches('\0')
            .to_string();
        pos += name_step;

        if pos + n_cd * 4 > bytes.len() {
            return Err(ZarrError::Io {
                key: dataset_path.to_string(),
                message: "truncated HDF5 filter client data".into(),
            });
        }
        let mut cd = Vec::with_capacity(n_cd);
        for i in 0..n_cd {
            cd.push(read_u32_le(&bytes[pos + i * 4..pos + i * 4 + 4]));
        }
        pos += n_cd * 4;
        if version == 1 && n_cd % 2 == 1 {
            pos = pos.saturating_add(4);
        }

        let spec = match filter_id {
            1 => CodecSpec {
                name: "zlib".into(),
                configuration: serde_json::json!({ "level": cd.first().copied().unwrap_or(6) }),
            },
            2 => CodecSpec {
                name: "shuffle".into(),
                configuration: serde_json::json!({
                    "elementsize": cd.first().copied().filter(|&v| v > 0).unwrap_or(elem_bytes.max(1) as u32)
                }),
            },
            3 => CodecSpec {
                name: "fletcher32".into(),
                configuration: Value::Null,
            },
            32004 => CodecSpec {
                name: "lz4".into(),
                configuration: Value::Null,
            },
            32015 => CodecSpec {
                name: "zstd".into(),
                configuration: serde_json::json!({ "level": cd.first().copied().unwrap_or(3) }),
            },
            4 => {
                return Err(ZarrError::UnsupportedCodec {
                    codec: "szip (hdf5 filter 4)".into(),
                    chunk_key: dataset_path.to_string(),
                    supported: crate::SUPPORTED_CODECS,
                });
            }
            32000 => {
                return Err(ZarrError::UnsupportedCodec {
                    codec: "lzf (hdf5 filter 32000)".into(),
                    chunk_key: dataset_path.to_string(),
                    supported: crate::SUPPORTED_CODECS,
                });
            }
            other => {
                let label = if filter_name.is_empty() {
                    format!("hdf5-filter-{other}")
                } else {
                    format!("{filter_name} (hdf5 filter {other})")
                };
                return Err(ZarrError::UnsupportedCodec {
                    codec: label,
                    chunk_key: dataset_path.to_string(),
                    supported: crate::SUPPORTED_CODECS,
                });
            }
        };
        codecs.push(spec);
    }
    Ok(codecs)
}

#[derive(Debug, Clone)]
struct FillValueRaw {
    bytes: Vec<u8>,
}

fn parse_fill_value_new(bytes: &[u8]) -> Result<Option<FillValueRaw>, ZarrError> {
    if bytes.len() < 2 {
        return Ok(None);
    }
    let version = bytes[0];
    match version {
        1 | 2 => {
            if bytes.len() < 4 {
                return Ok(None);
            }
            let defined = bytes[3];
            if version == 2 && defined == 0 {
                return Ok(None);
            }
            if bytes.len() < 8 {
                return Ok(None);
            }
            let sz = read_u32_le(&bytes[4..8]) as usize;
            if sz == 0 || 8 + sz > bytes.len() {
                return Ok(None);
            }
            Ok(Some(FillValueRaw {
                bytes: bytes[8..8 + sz].to_vec(),
            }))
        }
        3 => {
            let flags = bytes[1];
            let has_val = (flags & 0x20) != 0;
            if !has_val || bytes.len() < 6 {
                return Ok(None);
            }
            let sz = read_u32_le(&bytes[2..6]) as usize;
            if sz == 0 || 6 + sz > bytes.len() {
                return Ok(None);
            }
            Ok(Some(FillValueRaw {
                bytes: bytes[6..6 + sz].to_vec(),
            }))
        }
        _ => Ok(None),
    }
}

fn parse_fill_value_old(bytes: &[u8]) -> Option<FillValueRaw> {
    if bytes.len() < 4 {
        return None;
    }
    let sz = read_u32_le(&bytes[0..4]) as usize;
    if sz == 0 || 4 + sz > bytes.len() {
        return None;
    }
    Some(FillValueRaw {
        bytes: bytes[4..4 + sz].to_vec(),
    })
}

fn decode_scalar_sample_f64(raw: &[u8], dtype: SampleType, endian: Endianness) -> Option<f64> {
    let b = raw.len();
    if b < dtype.bytes_per_sample() {
        return None;
    }
    let le = endian == Endianness::Little;
    let val = match dtype {
        SampleType::Bool => (raw[0] != 0) as u8 as f64,
        SampleType::Uint8 => raw[0] as f64,
        SampleType::Int8 => (raw[0] as i8) as f64,
        SampleType::Uint16 => {
            let a = [raw[0], raw[1]];
            (if le { u16::from_le_bytes(a) } else { u16::from_be_bytes(a) }) as f64
        }
        SampleType::Int16 => {
            let a = [raw[0], raw[1]];
            (if le { i16::from_le_bytes(a) } else { i16::from_be_bytes(a) }) as f64
        }
        SampleType::Uint32 => {
            let a = [raw[0], raw[1], raw[2], raw[3]];
            (if le { u32::from_le_bytes(a) } else { u32::from_be_bytes(a) }) as f64
        }
        SampleType::Int32 => {
            let a = [raw[0], raw[1], raw[2], raw[3]];
            (if le { i32::from_le_bytes(a) } else { i32::from_be_bytes(a) }) as f64
        }
        SampleType::Uint64 => {
            let a: [u8; 8] = raw[..8].try_into().ok()?;
            (if le { u64::from_le_bytes(a) } else { u64::from_be_bytes(a) }) as f64
        }
        SampleType::Int64 => {
            let a: [u8; 8] = raw[..8].try_into().ok()?;
            (if le { i64::from_le_bytes(a) } else { i64::from_be_bytes(a) }) as f64
        }
        SampleType::Float16 => {
            let a = [raw[0], raw[1]];
            let bits = if le { u16::from_le_bytes(a) } else { u16::from_be_bytes(a) };
            f16_bits_to_f64(bits)
        }
        SampleType::Float32 => {
            let a = [raw[0], raw[1], raw[2], raw[3]];
            (if le { f32::from_le_bytes(a) } else { f32::from_be_bytes(a) }) as f64
        }
        SampleType::Float64 => {
            let a: [u8; 8] = raw[..8].try_into().ok()?;
            if le { f64::from_le_bytes(a) } else { f64::from_be_bytes(a) }
        }
        SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint12 => return None,
    };
    Some(val)
}

fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits) as f64
}

fn f64_to_json_scalar(v: f64, dtype: SampleType, raw: &[u8], endian: Endianness) -> Value {
    if v.is_nan() {
        return Value::String("NaN".into());
    }
    if v == f64::INFINITY {
        return Value::String("Infinity".into());
    }
    if v == f64::NEG_INFINITY {
        return Value::String("-Infinity".into());
    }
    let le = endian == Endianness::Little;
    match dtype {
        SampleType::Int8 => Value::from(raw[0] as i8),
        SampleType::Uint8 | SampleType::Bool => Value::from(raw[0]),
        SampleType::Int16 => {
            let a = [raw[0], raw[1]];
            Value::from(if le { i16::from_le_bytes(a) } else { i16::from_be_bytes(a) })
        }
        SampleType::Uint16 => {
            let a = [raw[0], raw[1]];
            Value::from(if le { u16::from_le_bytes(a) } else { u16::from_be_bytes(a) })
        }
        SampleType::Int32 => {
            let a = [raw[0], raw[1], raw[2], raw[3]];
            Value::from(if le { i32::from_le_bytes(a) } else { i32::from_be_bytes(a) })
        }
        SampleType::Uint32 => {
            let a = [raw[0], raw[1], raw[2], raw[3]];
            Value::from(if le { u32::from_le_bytes(a) } else { u32::from_be_bytes(a) })
        }
        SampleType::Int64 => {
            let a: [u8; 8] = raw[..8].try_into().unwrap();
            Value::from(if le { i64::from_le_bytes(a) } else { i64::from_be_bytes(a) })
        }
        SampleType::Uint64 => {
            let a: [u8; 8] = raw[..8].try_into().unwrap();
            Value::from(if le { u64::from_le_bytes(a) } else { u64::from_be_bytes(a) })
        }
        _ => serde_json::Number::from_f64(v)
            .map(Value::Number)
            .unwrap_or(Value::Null),
    }
}

#[derive(Debug, Clone)]
enum ParsedLinkTarget {
    Hard(u64),
    Soft(String),
}

#[derive(Debug, Clone)]
struct ParsedLink {
    name: String,
    target: ParsedLinkTarget,
}

fn parse_link_message(bytes: &[u8], sb: &Superblock) -> Result<Option<ParsedLink>, ZarrError> {
    if bytes.len() < 2 {
        return Err(ZarrError::Io {
            key: "hdf5".into(),
            message: "truncated HDF5 link message".into(),
        });
    }
    let version = bytes[0];
    if version != 1 {
        return Err(ZarrError::UnsupportedVersion(version as u64));
    }
    let flags = bytes[1];
    let name_len_size = 1usize << (flags & 0x03);
    let mut pos = 2usize;
    if (flags & 0x04) != 0 {
        pos += 8; // creation order
    }
    let link_type = if (flags & 0x08) != 0 {
        if pos >= bytes.len() {
            return Err(ZarrError::Io {
                key: "hdf5".into(),
                message: "truncated link type".into(),
            });
        }
        let t = bytes[pos];
        pos += 1;
        t
    } else {
        0
    };
    if (flags & 0x10) != 0 {
        pos += 1; // charset
    }
    if pos + name_len_size > bytes.len() {
        return Err(ZarrError::Io {
            key: "hdf5".into(),
            message: "truncated link name len".into(),
        });
    }
    let name_len = read_uint(&bytes[pos..pos + name_len_size]) as usize;
    pos += name_len_size;
    if pos + name_len > bytes.len() {
        return Err(ZarrError::Io {
            key: "hdf5".into(),
            message: "truncated link name".into(),
        });
    }
    let name = String::from_utf8_lossy(&bytes[pos..pos + name_len]).into_owned();
    pos += name_len;
    match link_type {
        0 => {
            if pos + sb.o() > bytes.len() {
                return Err(ZarrError::Io {
                    key: "hdf5".into(),
                    message: "truncated hard link address".into(),
                });
            }
            let addr = sb.read_off(&bytes[pos..]);
            Ok(Some(ParsedLink {
                name,
                target: ParsedLinkTarget::Hard(addr),
            }))
        }
        1 => {
            if pos + 2 > bytes.len() {
                return Ok(None);
            }
            let slen = read_u16_le(&bytes[pos..pos + 2]) as usize;
            pos += 2;
            if pos + slen > bytes.len() {
                return Ok(None);
            }
            let target = String::from_utf8_lossy(&bytes[pos..pos + slen]).into_owned();
            Ok(Some(ParsedLink {
                name,
                target: ParsedLinkTarget::Soft(target),
            }))
        }
        _ => Ok(None), // External / user-defined links skipped cleanly
    }
}

#[derive(Debug, Clone)]
struct RawAttr {
    name: String,
    dtype: Hdf5Datatype,
    dataspace: Dataspace,
    data: Vec<u8>,
}

fn parse_attribute_message(bytes: &[u8], sb: &Superblock) -> Result<Option<RawAttr>, ZarrError> {
    if bytes.len() < 8 {
        return Ok(None);
    }
    let version = bytes[0];
    let flags = bytes[1];
    if (flags & 0x03) != 0 {
        // Shared datatype or shared dataspace in attribute — skip safely unless inline
        return Ok(None);
    }
    let name_sz = read_u16_le(&bytes[2..4]) as usize;
    let dt_sz = read_u16_le(&bytes[4..6]) as usize;
    let ds_sz = read_u16_le(&bytes[6..8]) as usize;
    let (mut pos, padded) = match version {
        1 => (8usize, true),
        2 => (8usize, false),
        3 => (9usize, false),
        _ => return Ok(None),
    };
    let name_step = if padded { align8(name_sz) } else { name_sz };
    let dt_step = if padded { align8(dt_sz) } else { dt_sz };
    let ds_step = if padded { align8(ds_sz) } else { ds_sz };
    if pos + name_step + dt_step + ds_step > bytes.len() {
        return Ok(None);
    }
    let name = std::str::from_utf8(&bytes[pos..pos + name_sz])
        .unwrap_or("")
        .trim_end_matches('\0')
        .to_string();
    pos += name_step;
    let dtype = Hdf5Datatype::parse(&bytes[pos..pos + dt_sz], sb)?;
    pos += dt_step;
    let dataspace = Dataspace::parse(&bytes[pos..pos + ds_sz], sb)?;
    pos += ds_step;
    let data = bytes[pos..].to_vec();
    Ok(Some(RawAttr {
        name,
        dtype,
        dataspace,
        data,
    }))
}

#[derive(Debug, Default)]
struct ParsedObjectHeader {
    dataspace: Option<Dataspace>,
    datatype: Option<Hdf5Datatype>,
    layout: Option<DataLayout>,
    filter_pipeline_raw: Option<Vec<u8>>,
    fill_value: Option<FillValueRaw>,
    symbol_table: Option<(u64, u64)>,
    link_info: Option<(u64, u64)>, // (fractal_heap_addr, name_btree_addr)
    attr_info: Option<(u64, u64)>, // (fractal_heap_addr, name_btree_addr)
    links: Vec<ParsedLink>,
    attrs: Vec<RawAttr>,
}

async fn parse_object_header<S: ZarrStore>(
    io: &Hdf5Io<'_, S>,
    sb: &Superblock,
    rel_addr: u64,
    visited: &mut HashSet<u64>,
) -> Result<ParsedObjectHeader, ZarrError> {
    let mut out = ParsedObjectHeader::default();
    let mut conts: Vec<(u64, u64)> = Vec::new();
    let mut is_v2 = false;
    let mut v2_track_attr_order = false;

    let root_phys = sb.to_phys(rel_addr)?;
    if !visited.insert(root_phys) || visited.len() > MAX_VISITED_ADDRS {
        return Err(ZarrError::BadField {
            field: "object_header",
            detail: format!("cycle or excessive object header count at 0x{root_phys:x}"),
        });
    }

    let initial = io.read_up_to(root_phys, 4096).await?;
    if initial.len() < 8 {
        return Err(ZarrError::Io {
            key: io.key.to_string(),
            message: format!("truncated HDF5 object header at 0x{root_phys:x}"),
        });
    }

    if initial.starts_with(b"OHDR") {
        is_v2 = true;
        let version = initial[4];
        if version != 2 {
            return Err(ZarrError::UnsupportedVersion(version as u64));
        }
        let flags = initial[5];
        v2_track_attr_order = (flags & 0x04) != 0;
        let mut pos = 6usize;
        if (flags & 0x20) != 0 {
            pos += 16;
        }
        if (flags & 0x10) != 0 {
            pos += 4;
        }
        let c0_sz_bytes = 1usize << (flags & 0x03);
        if pos + c0_sz_bytes > initial.len() {
            return Err(ZarrError::Io {
                key: io.key.to_string(),
                message: "truncated OHDR v2 size".into(),
            });
        }
        let c0_size = read_uint(&initial[pos..pos + c0_sz_bytes]) as usize;
        if c0_size > MAX_CONTINUATION_BYTES {
            return Err(ZarrError::CapExceeded {
                kind: "hdf5_ohdr_chunk_bytes",
                computed: c0_size,
                cap: MAX_CONTINUATION_BYTES,
            });
        }
        pos += c0_sz_bytes;
        let total_need = pos + c0_size;
        let buf = if total_need <= initial.len() {
            initial
        } else {
            io.read_exact(root_phys, total_need).await?
        };
        parse_v2_messages(
            &buf[pos..pos + c0_size],
            v2_track_attr_order,
            sb,
            &mut out,
            &mut conts,
        )?;
    } else if initial[0] == 1 {
        if initial.len() < 16 {
            return Err(ZarrError::Io {
                key: io.key.to_string(),
                message: "truncated HDF5 object header v1".into(),
            });
        }
        let hdr_size = read_u32_le(&initial[8..12]) as usize;
        if hdr_size > MAX_CONTINUATION_BYTES {
            return Err(ZarrError::CapExceeded {
                kind: "hdf5_ohdr_chunk_bytes",
                computed: hdr_size,
                cap: MAX_CONTINUATION_BYTES,
            });
        }
        let total_need = 16 + hdr_size;
        let buf = if total_need <= initial.len() {
            initial
        } else {
            io.read_exact(root_phys, total_need).await?
        };
        parse_v1_messages(&buf[16..16 + hdr_size], sb, &mut out, &mut conts)?;
    } else {
        return Err(ZarrError::BadField {
            field: "object_header",
            detail: format!(
                "invalid HDF5 object header signature at 0x{root_phys:x}: {:02x?}",
                &initial[..4]
            ),
        });
    }

    let mut cont_count = 0usize;
    let mut cont_visited = HashSet::new();
    while !conts.is_empty() {
        let batch = std::mem::take(&mut conts);
        let mut reqs = Vec::with_capacity(batch.len());
        for (rel_off, len) in batch {
            cont_count += 1;
            if cont_count > MAX_OHDR_CONTINUATIONS {
                return Err(ZarrError::CapExceeded {
                    kind: "hdf5_ohdr_continuations",
                    computed: cont_count,
                    cap: MAX_OHDR_CONTINUATIONS,
                });
            }
            if len as usize > MAX_CONTINUATION_BYTES {
                return Err(ZarrError::CapExceeded {
                    kind: "hdf5_ohdr_continuation_bytes",
                    computed: len as usize,
                    cap: MAX_CONTINUATION_BYTES,
                });
            }
            let phys = sb.to_phys(rel_off)?;
            if !cont_visited.insert(phys) {
                return Err(ZarrError::BadField {
                    field: "object_header.continuation",
                    detail: format!("cycle in object header continuation at 0x{phys:x}"),
                });
            }
            reqs.push((phys, len as usize));
        }
        let blocks = io.read_batch(&reqs).await?;
        for blk in blocks {
            if is_v2 {
                if blk.len() < 8 || &blk[..4] != b"OCHK" {
                    return Err(ZarrError::BadField {
                        field: "ochk",
                        detail: "invalid OCHK continuation signature".into(),
                    });
                }
                parse_v2_messages(
                    &blk[4..blk.len() - 4],
                    v2_track_attr_order,
                    sb,
                    &mut out,
                    &mut conts,
                )?;
            } else {
                parse_v1_messages(&blk, sb, &mut out, &mut conts)?;
            }
        }
    }

    Ok(out)
}

fn parse_v1_messages(
    buf: &[u8],
    sb: &Superblock,
    out: &mut ParsedObjectHeader,
    conts: &mut Vec<(u64, u64)>,
) -> Result<(), ZarrError> {
    let mut pos = 0usize;
    while pos + 8 <= buf.len() {
        let msg_type = read_u16_le(&buf[pos..pos + 2]);
        let msg_size = read_u16_le(&buf[pos + 2..pos + 4]) as usize;
        let msg_flags = buf[pos + 4];
        pos += 8;
        if pos + msg_size > buf.len() {
            break;
        }
        let data = &buf[pos..pos + msg_size];
        pos += msg_size;
        dispatch_message(msg_type, msg_flags, data, sb, out, conts)?;
    }
    Ok(())
}

fn parse_v2_messages(
    buf: &[u8],
    track_order: bool,
    sb: &Superblock,
    out: &mut ParsedObjectHeader,
    conts: &mut Vec<(u64, u64)>,
) -> Result<(), ZarrError> {
    let hdr_len = if track_order { 6usize } else { 4usize };
    let mut pos = 0usize;
    while pos + hdr_len <= buf.len() {
        let msg_type = buf[pos] as u16;
        let msg_size = read_u16_le(&buf[pos + 1..pos + 3]) as usize;
        let msg_flags = buf[pos + 3];
        pos += hdr_len;
        if pos + msg_size > buf.len() {
            break;
        }
        let data = &buf[pos..pos + msg_size];
        pos += msg_size;
        dispatch_message(msg_type, msg_flags, data, sb, out, conts)?;
    }
    Ok(())
}

fn dispatch_message(
    msg_type: u16,
    msg_flags: u8,
    data: &[u8],
    sb: &Superblock,
    out: &mut ParsedObjectHeader,
    conts: &mut Vec<(u64, u64)>,
) -> Result<(), ZarrError> {
    // Shared message flag (bit 1): skip inline decoding if shared pointer
    if (msg_flags & 0x02) != 0 && msg_type != 0x0010 {
        return Ok(());
    }
    match msg_type {
        0x0000 => {} // NIL
        0x0001 => {
            out.dataspace = Some(Dataspace::parse(data, sb)?);
        }
        0x0002 => {
            let o = sb.o();
            if data.len() >= 2 {
                let flags = data[1];
                let mut p = 2usize;
                if (flags & 0x01) != 0 {
                    p += 8;
                }
                if p + 2 * o <= data.len() {
                    let fheap = sb.read_off(&data[p..]);
                    let btree = sb.read_off(&data[p + o..]);
                    out.link_info = Some((fheap, btree));
                }
            }
        }
        0x0003 => {
            out.datatype = Some(Hdf5Datatype::parse(data, sb)?);
        }
        0x0004 => {
            if out.fill_value.is_none() {
                out.fill_value = parse_fill_value_old(data);
            }
        }
        0x0005 => {
            out.fill_value = parse_fill_value_new(data)?;
        }
        0x0006 => {
            if out.links.len() < MAX_LINKS_PER_GROUP
                && let Some(link) = parse_link_message(data, sb)?
            {
                out.links.push(link);
            }
        }
        0x0008 => {
            let shape_hint = match &out.dataspace {
                Some(Dataspace::Simple(s)) => s.as_slice(),
                _ => &[],
            };
            out.layout = Some(DataLayout::parse(data, sb, shape_hint)?);
        }
        0x000B => {
            out.filter_pipeline_raw = Some(data.to_vec());
        }
        0x000C => {
            if out.attrs.len() < MAX_ATTRS_PER_OBJECT
                && let Some(attr) = parse_attribute_message(data, sb)?
            {
                out.attrs.push(attr);
            }
        }
        0x0010 => {
            let o = sb.o();
            let l = sb.l();
            if data.len() >= o + l {
                let off = sb.read_off(data);
                let len = sb.read_len(&data[o..]);
                if !sb.is_undef(off) && len > 0 {
                    conts.push((off, len));
                }
            }
        }
        0x0011 => {
            let o = sb.o();
            if data.len() >= 2 * o {
                let btree_addr = sb.read_off(data);
                let heap_addr = sb.read_off(&data[o..]);
                out.symbol_table = Some((btree_addr, heap_addr));
            }
        }
        0x0015 => {
            let o = sb.o();
            if data.len() >= 2 {
                let flags = data[1];
                let mut p = 2usize;
                if (flags & 0x01) != 0 {
                    p += 2; // max creation index (u16)
                }
                if p + 2 * o <= data.len() {
                    let fheap = sb.read_off(&data[p..]);
                    let btree = sb.read_off(&data[p + o..]);
                    out.attr_info = Some((fheap, btree));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

// ============================================================================
// Global Heap (GCOL)
// ============================================================================

struct GlobalHeapCache {
    collections: HashMap<u64, HashMap<u32, Vec<u8>>>,
}

impl GlobalHeapCache {
    fn new() -> Self {
        Self {
            collections: HashMap::new(),
        }
    }

    async fn get_object<S: ZarrStore>(
        &mut self,
        io: &Hdf5Io<'_, S>,
        sb: &Superblock,
        rel_addr: u64,
        obj_idx: u32,
    ) -> Result<Option<Vec<u8>>, ZarrError> {
        if sb.is_undef(rel_addr) || obj_idx == 0 {
            return Ok(None);
        }
        let phys = sb.to_phys(rel_addr)?;
        if !self.collections.contains_key(&phys) {
            if self.collections.len() >= MAX_VISITED_ADDRS {
                return Err(ZarrError::CapExceeded {
                    kind: "hdf5_gcol_collections",
                    computed: self.collections.len(),
                    cap: MAX_VISITED_ADDRS,
                });
            }
            let l = sb.l();
            let hdr_len = 8 + l;
            let hdr = io.read_exact(phys, hdr_len).await?;
            if &hdr[..4] != b"GCOL" || hdr[4] != 1 {
                return Err(ZarrError::BadField {
                    field: "gcol",
                    detail: format!("invalid GCOL signature at 0x{phys:x}"),
                });
            }
            let col_sz = sb.read_len(&hdr[8..]) as usize;
            if col_sz < hdr_len || col_sz > MAX_META_READ_BYTES {
                return Err(ZarrError::CapExceeded {
                    kind: "hdf5_gcol_bytes",
                    computed: col_sz,
                    cap: MAX_META_READ_BYTES,
                });
            }
            let full = io.read_exact(phys, col_sz).await?;
            let mut map = HashMap::new();
            let mut pos = hdr_len;
            while pos + 8 + l <= full.len() {
                let idx = read_u16_le(&full[pos..pos + 2]) as u32;
                let obj_sz = sb.read_len(&full[pos + 8..]) as usize;
                pos += 8 + l;
                if idx == 0 {
                    break;
                }
                if pos + obj_sz > full.len() || map.len() >= MAX_GCOL_OBJECTS {
                    break;
                }
                map.insert(idx, full[pos..pos + obj_sz].to_vec());
                pos += align8(obj_sz);
            }
            self.collections.insert(phys, map);
        }
        Ok(self
            .collections
            .get(&phys)
            .and_then(|m| m.get(&obj_idx))
            .cloned())
    }
}

// ============================================================================
// v1 Groups: B-Tree v1 (type 0) + SNOD + Local Heap (HEAP)
// ============================================================================

async fn read_v1_group_links<S: ZarrStore>(
    io: &Hdf5Io<'_, S>,
    sb: &Superblock,
    btree_rel: u64,
    heap_rel: u64,
) -> Result<Vec<ParsedLink>, ZarrError> {
    if sb.is_undef(btree_rel) || sb.is_undef(heap_rel) {
        return Ok(Vec::new());
    }
    let l = sb.l();
    let o = sb.o();
    let heap_phys = sb.to_phys(heap_rel)?;
    let heap_hdr = io.read_exact(heap_phys, 8 + 2 * l + o).await?;
    if &heap_hdr[..4] != b"HEAP" || heap_hdr[4] != 0 {
        return Err(ZarrError::BadField {
            field: "heap",
            detail: format!("invalid HEAP signature at 0x{heap_phys:x}"),
        });
    }
    let data_seg_sz = sb.read_len(&heap_hdr[8..]) as usize;
    if data_seg_sz > MAX_META_READ_BYTES {
        return Err(ZarrError::CapExceeded {
            kind: "hdf5_local_heap_bytes",
            computed: data_seg_sz,
            cap: MAX_META_READ_BYTES,
        });
    }
    let data_seg_rel = sb.read_off(&heap_hdr[8 + 2 * l..]);
    let data_seg_phys = sb.to_phys(data_seg_rel)?;
    let heap_data = io.read_exact(data_seg_phys, data_seg_sz).await?;

    // Traverse B-tree v1 type 0 to collect SNOD addresses.
    let mut snod_addrs = Vec::new();
    let mut visited = HashSet::new();
    let mut queue = vec![(sb.to_phys(btree_rel)?, 0usize)];
    let key_size = l; // type 0 key = L-byte offset into local heap
    let node_hdr_len = 8 + 2 * o;
    while let Some((node_phys, depth)) = queue.pop() {
        if depth > MAX_BTREE_DEPTH {
            return Err(ZarrError::CapExceeded {
                kind: "hdf5_btree_depth",
                computed: depth,
                cap: MAX_BTREE_DEPTH,
            });
        }
        if !visited.insert(node_phys) || visited.len() > MAX_VISITED_ADDRS {
            return Err(ZarrError::BadField {
                field: "btree_v1",
                detail: format!("cycle in B-tree v1 at 0x{node_phys:x}"),
            });
        }
        let hdr_probe = io.read_up_to(node_phys, 4096).await?;
        if hdr_probe.len() < node_hdr_len || &hdr_probe[..4] != b"TREE" {
            return Err(ZarrError::BadField {
                field: "btree_v1",
                detail: format!("invalid TREE signature at 0x{node_phys:x}"),
            });
        }
        let node_type = hdr_probe[4];
        let node_level = hdr_probe[5];
        let entries_used = read_u16_le(&hdr_probe[6..8]) as usize;
        if node_type != 0 || entries_used > MAX_BTREE_ENTRIES {
            return Err(ZarrError::BadField {
                field: "btree_v1",
                detail: format!("unexpected B-tree v1 type={node_type} entries={entries_used}"),
            });
        }
        let need = node_hdr_len + entries_used * (key_size + o) + key_size;
        let node = if need <= hdr_probe.len() {
            hdr_probe
        } else {
            io.read_exact(node_phys, need).await?
        };
        for i in 0..entries_used {
            let child_off = node_hdr_len + i * (key_size + o) + key_size;
            let child_rel = sb.read_off(&node[child_off..]);
            if sb.is_undef(child_rel) {
                continue;
            }
            let child_phys = sb.to_phys(child_rel)?;
            if node_level == 0 {
                snod_addrs.push(child_phys);
            } else {
                queue.push((child_phys, depth + 1));
            }
        }
    }

    let mut links = Vec::new();
    let sym_entry_sz = 2 * o + 24;
    let snod_reqs: Vec<(u64, usize)> = snod_addrs.iter().map(|&p| (p, 8)).collect();
    let snod_hdrs = io.read_batch(&snod_reqs).await?;
    let mut full_reqs = Vec::new();
    for (phys, hdr) in snod_addrs.iter().zip(snod_hdrs) {
        if &hdr[..4] != b"SNOD" {
            return Err(ZarrError::BadField {
                field: "snod",
                detail: format!("invalid SNOD signature at 0x{phys:x}"),
            });
        }
        let nsym = read_u16_le(&hdr[6..8]) as usize;
        if nsym > MAX_LINKS_PER_GROUP {
            return Err(ZarrError::CapExceeded {
                kind: "hdf5_snod_entries",
                computed: nsym,
                cap: MAX_LINKS_PER_GROUP,
            });
        }
        full_reqs.push((*phys, 8 + nsym * sym_entry_sz));
    }
    let snods = io.read_batch(&full_reqs).await?;
    for blk in snods {
        let nsym = read_u16_le(&blk[6..8]) as usize;
        for i in 0..nsym {
            let e = &blk[8 + i * sym_entry_sz..8 + (i + 1) * sym_entry_sz];
            let name_off = sb.read_off(e) as usize;
            let obj_addr = sb.read_off(&e[o..]);
            let cache_type = read_u32_le(&e[2 * o..2 * o + 4]);
            let name = read_cstr_at(&heap_data, name_off);
            if name.is_empty() {
                continue;
            }
            if cache_type == 2 {
                let target_off = read_u32_le(&e[2 * o + 8..2 * o + 12]) as usize;
                let target = read_cstr_at(&heap_data, target_off);
                links.push(ParsedLink {
                    name,
                    target: ParsedLinkTarget::Soft(target),
                });
            } else {
                links.push(ParsedLink {
                    name,
                    target: ParsedLinkTarget::Hard(obj_addr),
                });
            }
            if links.len() >= MAX_LINKS_PER_GROUP {
                return Ok(links);
            }
        }
    }
    Ok(links)
}

fn read_cstr_at(buf: &[u8], off: usize) -> String {
    let Some(slice) = buf.get(off..) else {
        return String::new();
    };
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

// ============================================================================
// Fractal Heap (FRHP / FHDB / FHIB) & B-Tree v2 (BTHD / BTLF / BTIN)
// ============================================================================

struct FractalHeap {
    heap_id_len: u16,
    flags: u8,
    max_man_size: u32,
    huge_btree_addr: u64,
    table_width: u16,
    starting_block_size: u64,
    max_direct_block_size: u64,
    max_heap_size_bits: u16,
    offset_bytes: usize,
    len_bytes: usize,
    direct_blocks: HashMap<u64, Vec<u8>>, // block_offset -> FHDB bytes
}

impl FractalHeap {
    async fn load<S: ZarrStore>(
        io: &Hdf5Io<'_, S>,
        sb: &Superblock,
        rel_addr: u64,
    ) -> Result<Self, ZarrError> {
        let phys = sb.to_phys(rel_addr)?;
        let o = sb.o();
        let l = sb.l();
        let hdr_len = 14 + 10 * l + 2 * o + 8 + 2 * l + o + 4;
        let hdr = io.read_up_to(phys, hdr_len.max(256)).await?;
        if hdr.len() < 14 + 10 * l + 2 * o + 8 + 2 * l + o || &hdr[..4] != b"FRHP" {
            return Err(ZarrError::BadField {
                field: "frhp",
                detail: format!("invalid FRHP signature at 0x{phys:x}"),
            });
        }
        let heap_id_len = read_u16_le(&hdr[5..7]);
        let io_filter_len = read_u16_le(&hdr[7..9]);
        if io_filter_len > 0 {
            return Err(ZarrError::UnsupportedOperation {
                detail: "filtered HDF5 fractal heap metadata is not supported".into(),
            });
        }
        let flags = hdr[9];
        let max_man_size = read_u32_le(&hdr[10..14]);
        let huge_btree_addr = sb.read_off(&hdr[14 + l..]);
        let dt_off = 14 + 10 * l + 2 * o;
        let table_width = read_u16_le(&hdr[dt_off..dt_off + 2]);
        let starting_block_size = sb.read_len(&hdr[dt_off + 2..]);
        let max_direct_block_size = sb.read_len(&hdr[dt_off + 2 + l..]);
        let max_heap_size_bits = read_u16_le(&hdr[dt_off + 2 + 2 * l..dt_off + 4 + 2 * l]);
        let root_block_addr = sb.read_off(&hdr[dt_off + 6 + 2 * l..]);
        let current_nrows_root =
            read_u16_le(&hdr[dt_off + 6 + 2 * l + o..dt_off + 8 + 2 * l + o]);

        if table_width == 0 || starting_block_size == 0 || max_heap_size_bits > 64 {
            return Err(ZarrError::BadField {
                field: "frhp",
                detail: "invalid FRHP doubling table parameters".into(),
            });
        }
        let offset_bytes = (max_heap_size_bits as usize).div_ceil(8).max(1);
        let len_bytes = bytes_needed_for(max_man_size as u64)
            .min(bytes_needed_for(max_direct_block_size))
            .max(1);

        let mut fheap = Self {
            heap_id_len,
            flags,
            max_man_size,
            huge_btree_addr,
            table_width,
            starting_block_size,
            max_direct_block_size,
            max_heap_size_bits,
            offset_bytes,
            len_bytes,
            direct_blocks: HashMap::new(),
        };
        let _ = (fheap.heap_id_len, fheap.max_man_size, fheap.max_heap_size_bits);

        if !sb.is_undef(root_block_addr) {
            let mut visited = HashSet::new();
            fheap
                .collect_blocks(
                    io,
                    sb,
                    root_block_addr,
                    current_nrows_root,
                    0,
                    0,
                    &mut visited,
                )
                .await?;
        }
        Ok(fheap)
    }

    fn row_block_size(&self, row: u16) -> u64 {
        row_block_size(self.starting_block_size, row)
    }

    fn collect_blocks<'a, S: ZarrStore>(
        &'a mut self,
        io: &'a Hdf5Io<'_, S>,
        sb: &'a Superblock,
        rel_addr: u64,
        nrows: u16,
        base_offset: u64,
        depth: usize,
        visited: &'a mut HashSet<u64>,
    ) -> BoxFuture<'a, Result<(), ZarrError>> {
        Box::pin(async move {
            if depth > MAX_FRACTAL_INDIRECT_DEPTH {
                return Err(ZarrError::CapExceeded {
                    kind: "hdf5_fractal_heap_depth",
                    computed: depth,
                    cap: MAX_FRACTAL_INDIRECT_DEPTH,
                });
            }
            if nrows as usize > MAX_FRACTAL_ROWS {
                return Err(ZarrError::CapExceeded {
                    kind: "hdf5_fractal_heap_rows",
                    computed: nrows as usize,
                    cap: MAX_FRACTAL_ROWS,
                });
            }
            if sb.is_undef(rel_addr) {
                return Ok(());
            }
            let phys = sb.to_phys(rel_addr)?;
            if !visited.insert(phys) || visited.len() > MAX_VISITED_ADDRS {
                return Err(ZarrError::BadField {
                    field: "fractal_heap",
                    detail: format!("cycle in fractal heap at 0x{phys:x}"),
                });
            }

            if nrows == 0 {
                let sz = self.starting_block_size as usize;
                let blk = io.read_exact(phys, sz).await?;
                if &blk[..4] != b"FHDB" {
                    return Err(ZarrError::BadField {
                        field: "fhdb",
                        detail: format!("invalid FHDB signature at 0x{phys:x}"),
                    });
                }
                self.direct_blocks.insert(base_offset, blk);
                return Ok(());
            }

            let o = sb.o();
            let ib_hdr = 5 + o + self.offset_bytes;
            let n_entries = (nrows as usize) * (self.table_width as usize);
            let ib_sz = ib_hdr + n_entries * o + 4;
            let ib = io.read_exact(phys, ib_sz).await?;
            if &ib[..4] != b"FHIB" {
                return Err(ZarrError::BadField {
                    field: "fhib",
                    detail: format!("invalid FHIB signature at 0x{phys:x}"),
                });
            }

            let mut direct_reqs: Vec<(u64, u64, usize)> = Vec::new(); // (block_offset, phys, size)
            let mut indirect_children: Vec<(u64, u16, u64)> = Vec::new();
            let mut cur_off = base_offset;

            for r in 0..nrows {
                let bsize = self.row_block_size(r);
                for c in 0..self.table_width {
                    let e_idx = (r as usize) * (self.table_width as usize) + (c as usize);
                    let e_off = ib_hdr + e_idx * o;
                    let child_rel = sb.read_off(&ib[e_off..]);
                    if !sb.is_undef(child_rel) {
                        if bsize <= self.max_direct_block_size {
                            direct_reqs.push((cur_off, sb.to_phys(child_rel)?, bsize as usize));
                        } else {
                            // Indirect child block nrows = log2(bsize / starting_block_size) + ...
                            let child_nrows =
                                compute_indirect_nrows(bsize, self.starting_block_size, self.table_width);
                            indirect_children.push((child_rel, child_nrows, cur_off));
                        }
                    }
                    cur_off = cur_off.saturating_add(bsize);
                }
            }

            if !direct_reqs.is_empty() {
                let batch_reqs: Vec<(u64, usize)> =
                    direct_reqs.iter().map(|&(_, p, s)| (p, s)).collect();
                let fetched = io.read_batch(&batch_reqs).await?;
                for ((boff, phys, _), blk) in direct_reqs.into_iter().zip(fetched) {
                    if blk.len() < 4 || &blk[..4] != b"FHDB" {
                        return Err(ZarrError::BadField {
                            field: "fhdb",
                            detail: format!("invalid FHDB signature at 0x{phys:x}"),
                        });
                    }
                    self.direct_blocks.insert(boff, blk);
                }
            }

            for (child_rel, child_nrows, child_off) in indirect_children {
                self.collect_blocks(io, sb, child_rel, child_nrows, child_off, depth + 1, visited)
                    .await?;
            }
            Ok(())
        })
    }

    async fn decode_id<S: ZarrStore>(
        &self,
        io: &Hdf5Io<'_, S>,
        sb: &Superblock,
        heap_id: &[u8],
    ) -> Result<Vec<u8>, ZarrError> {
        if heap_id.is_empty() {
            return Err(ZarrError::Io {
                key: io.key.to_string(),
                message: "empty HDF5 fractal heap ID".into(),
            });
        }
        let b0 = heap_id[0];
        let id_type = (b0 >> 4) & 0x03;
        match id_type {
            0 => {
                // Managed
                if heap_id.len() < 1 + self.offset_bytes + self.len_bytes {
                    return Err(ZarrError::Io {
                        key: io.key.to_string(),
                        message: "truncated managed fractal heap ID".into(),
                    });
                }
                let off = read_uint(&heap_id[1..1 + self.offset_bytes]);
                let len =
                    read_uint(&heap_id[1 + self.offset_bytes..1 + self.offset_bytes + self.len_bytes])
                        as usize;
                for (&boff, blk) in &self.direct_blocks {
                    if off >= boff && off < boff + blk.len() as u64 {
                        let local = (off - boff) as usize;
                        if local + len <= blk.len() {
                            return Ok(blk[local..local + len].to_vec());
                        }
                    }
                }
                Err(ZarrError::Io {
                    key: io.key.to_string(),
                    message: format!("fractal heap managed offset 0x{off:x} len {len} not found"),
                })
            }
            1 => {
                // Huge
                let o = sb.o();
                let l = sb.l();
                if sb.is_undef(self.huge_btree_addr) {
                    if heap_id.len() < 1 + o + l {
                        return Err(ZarrError::Io {
                            key: io.key.to_string(),
                            message: "truncated direct huge fractal heap ID".into(),
                        });
                    }
                    let addr = sb.read_off(&heap_id[1..]);
                    let len = sb.read_len(&heap_id[1 + o..]) as usize;
                    io.read_exact(sb.to_phys(addr)?, len).await
                } else {
                    let id_val = read_uint(&heap_id[1..]);
                    let recs = read_btree_v2_records(io, sb, self.huge_btree_addr).await?;
                    for rec in recs {
                        if rec.len() >= o + l + l {
                            let rec_id = sb.read_len(&rec[o + l..]);
                            if rec_id == id_val {
                                let addr = sb.read_off(&rec);
                                let len = sb.read_len(&rec[o..]) as usize;
                                return io.read_exact(sb.to_phys(addr)?, len).await;
                            }
                        }
                    }
                    Err(ZarrError::Io {
                        key: io.key.to_string(),
                        message: format!("huge fractal heap ID {id_val} not found in B-tree"),
                    })
                }
            }
            2 => {
                // Tiny: embedded directly inside heap_id
                let extended = (self.flags & 0x02) != 0;
                let (hdr_bytes, payload_len) = if extended && heap_id.len() >= 2 {
                    let len = ((((b0 & 0x0F) as usize) << 8) | (heap_id[1] as usize)) + 1;
                    (2usize, len)
                } else {
                    let len = ((b0 & 0x0F) as usize) + 1;
                    (1usize, len)
                };
                if hdr_bytes + payload_len > heap_id.len() {
                    return Err(ZarrError::Io {
                        key: io.key.to_string(),
                        message: "truncated tiny fractal heap ID".into(),
                    });
                }
                Ok(heap_id[hdr_bytes..hdr_bytes + payload_len].to_vec())
            }
            other => Err(ZarrError::BadField {
                field: "fractal_heap.id_type",
                detail: format!("unknown fractal heap ID type {other}"),
            }),
        }
    }
}

fn row_block_size(starting_block_size: u64, row: u16) -> u64 {
    if row <= 1 {
        starting_block_size
    } else {
        1u64.checked_shl((row - 1) as u32)
            .map(|m| starting_block_size.saturating_mul(m))
            .unwrap_or(u64::MAX)
    }
}

fn compute_indirect_nrows(target_size: u64, starting_block_size: u64, table_width: u16) -> u16 {
    let mut total = 0u64;
    let mut row = 0u16;
    while total < target_size && (row as usize) < MAX_FRACTAL_ROWS {
        let bsize = row_block_size(starting_block_size, row);
        total = total.saturating_add(bsize.saturating_mul(table_width as u64));
        row += 1;
    }
    row
}

struct BTreeV2Meta {
    bt_type: u8,
    node_size: u32,
    record_size: u16,
    depth: u16,
    root_addr: u64,
    root_nrec: u16,
    child_nrec_sizes: Vec<usize>,
    total_nrec_sizes: Vec<usize>,
}

impl BTreeV2Meta {
    fn parse(hdr: &[u8], sb: &Superblock) -> Result<Self, ZarrError> {
        let o = sb.o();
        let l = sb.l();
        if hdr.len() < 18 + o + l || &hdr[..4] != b"BTHD" || hdr[4] != 0 {
            return Err(ZarrError::BadField {
                field: "bthd",
                detail: "invalid BTHD header".into(),
            });
        }
        let bt_type = hdr[5];
        let node_size = read_u32_le(&hdr[6..10]);
        let record_size = read_u16_le(&hdr[10..12]);
        let depth = read_u16_le(&hdr[12..14]);
        if depth as usize > MAX_BTREE_DEPTH {
            return Err(ZarrError::CapExceeded {
                kind: "hdf5_btree_v2_depth",
                computed: depth as usize,
                cap: MAX_BTREE_DEPTH,
            });
        }
        let root_addr = sb.read_off(&hdr[16..]);
        let root_nrec = read_u16_le(&hdr[16 + o..18 + o]);

        // Precompute per-depth record-count widths matching H5B2_hdr_init
        let mut max_nrec = vec![0u64; depth as usize + 1];
        let mut cum_max = vec![0u64; depth as usize + 1];
        let mut child_nrec_sizes = vec![0usize; depth as usize + 1];
        let mut total_nrec_sizes = vec![0usize; depth as usize + 1];
        let overhead = 10u64; // 6-byte node header + 4-byte checksum
        let rsz = record_size as u64;
        if rsz == 0 || (node_size as u64) < overhead + rsz {
            return Err(ZarrError::BadField {
                field: "bthd",
                detail: format!("invalid BTHD node_size={node_size} record_size={record_size}"),
            });
        }
        max_nrec[0] = (node_size as u64 - overhead) / rsz;
        cum_max[0] = max_nrec[0];
        for d in 1..=(depth as usize) {
            let c_sz = bytes_needed_for(max_nrec[d - 1]);
            let t_sz = if d > 1 {
                bytes_needed_for(cum_max[d - 1])
            } else {
                0
            };
            child_nrec_sizes[d] = c_sz;
            total_nrec_sizes[d] = t_sz;
            let ptr_sz = o as u64 + c_sz as u64 + t_sz as u64;
            let denom = rsz + ptr_sz;
            let avail = (node_size as u64).saturating_sub(overhead + ptr_sz);
            max_nrec[d] = avail / denom;
            cum_max[d] = max_nrec[d]
                .saturating_add((max_nrec[d] + 1).saturating_mul(cum_max[d - 1]));
        }

        Ok(Self {
            bt_type,
            node_size,
            record_size,
            depth,
            root_addr,
            root_nrec,
            child_nrec_sizes,
            total_nrec_sizes,
        })
    }

    fn node_read_len(&self, depth: u16, nrec: u16) -> usize {
        let rsz = self.record_size as usize;
        if depth == 0 {
            6 + (nrec as usize) * rsz + 4
        } else {
            let d = depth as usize;
            let ptr_sz = self.child_nrec_sizes[d] + self.total_nrec_sizes[d];
            // Full node size is capped at node_size
            let _ = ptr_sz;
            self.node_size as usize
        }
    }
}

async fn read_btree_v2_records<S: ZarrStore>(
    io: &Hdf5Io<'_, S>,
    sb: &Superblock,
    bthd_rel: u64,
) -> Result<Vec<Vec<u8>>, ZarrError> {
    if sb.is_undef(bthd_rel) {
        return Ok(Vec::new());
    }
    let o = sb.o();
    let l = sb.l();
    let bthd_phys = sb.to_phys(bthd_rel)?;
    let hdr = io.read_exact(bthd_phys, 22 + o + l).await?;
    let meta = BTreeV2Meta::parse(&hdr, sb)?;
    if sb.is_undef(meta.root_addr) || meta.root_nrec == 0 {
        return Ok(Vec::new());
    }

    let mut out = Vec::new();
    let mut visited = HashSet::new();
    let mut level_nodes = vec![(meta.root_addr, meta.depth, meta.root_nrec)];
    while !level_nodes.is_empty() {
        let mut reqs = Vec::with_capacity(level_nodes.len());
        for &(rel_addr, depth, nrec) in &level_nodes {
            let phys = sb.to_phys(rel_addr)?;
            if !visited.insert(phys) || visited.len() > MAX_VISITED_ADDRS {
                return Err(ZarrError::BadField {
                    field: "btree_v2",
                    detail: format!("cycle in B-tree v2 at 0x{phys:x}"),
                });
            }
            reqs.push((phys, meta.node_read_len(depth, nrec)));
        }
        let fetched = io.read_batch(&reqs).await?;
        let mut next_level = Vec::new();
        for ((_, depth, nrec), blk) in level_nodes.into_iter().zip(fetched) {
            let rsz = meta.record_size as usize;
            let n = nrec as usize;
            if blk.len() < 6 + n * rsz {
                return Err(ZarrError::Io {
                    key: io.key.to_string(),
                    message: "truncated B-tree v2 node".into(),
                });
            }
            let expected_sig = if depth == 0 { b"BTLF" } else { b"BTIN" };
            if &blk[..4] != expected_sig || blk[5] != meta.bt_type {
                return Err(ZarrError::BadField {
                    field: "btree_v2",
                    detail: format!("unexpected B-tree v2 node signature {:?}", &blk[..4]),
                });
            }
            for i in 0..n {
                if out.len() >= MAX_BTREE_ENTRIES {
                    return Err(ZarrError::CapExceeded {
                        kind: "hdf5_btree_v2_records",
                        computed: out.len(),
                        cap: MAX_BTREE_ENTRIES,
                    });
                }
                out.push(blk[6 + i * rsz..6 + (i + 1) * rsz].to_vec());
            }
            if depth > 0 {
                let d = depth as usize;
                let c_sz = meta.child_nrec_sizes[d];
                let t_sz = meta.total_nrec_sizes[d];
                let mut pos = 6 + n * rsz;
                for _ in 0..=n {
                    if pos + o + c_sz + t_sz > blk.len() {
                        break;
                    }
                    let c_addr = sb.read_off(&blk[pos..]);
                    let c_nrec = read_uint(&blk[pos + o..pos + o + c_sz]) as u16;
                    pos += o + c_sz + t_sz;
                    if !sb.is_undef(c_addr) && c_nrec > 0 {
                        next_level.push((c_addr, depth - 1, c_nrec));
                    }
                }
            }
        }
        level_nodes = next_level;
    }
    Ok(out)
}

async fn read_v2_group_links<S: ZarrStore>(
    io: &Hdf5Io<'_, S>,
    sb: &Superblock,
    fheap_rel: u64,
    btree_rel: u64,
) -> Result<Vec<ParsedLink>, ZarrError> {
    if sb.is_undef(fheap_rel) || sb.is_undef(btree_rel) {
        return Ok(Vec::new());
    }
    let fheap = FractalHeap::load(io, sb, fheap_rel).await?;
    let recs = read_btree_v2_records(io, sb, btree_rel).await?;
    let mut links = Vec::with_capacity(recs.len());
    for rec in recs {
        if rec.len() <= 4 {
            continue;
        }
        let raw_link = fheap.decode_id(io, sb, &rec[4..]).await?;
        if let Some(link) = parse_link_message(&raw_link, sb)? {
            links.push(link);
        }
    }
    Ok(links)
}

async fn read_v2_dense_attrs<S: ZarrStore>(
    io: &Hdf5Io<'_, S>,
    sb: &Superblock,
    fheap_rel: u64,
    btree_rel: u64,
) -> Result<Vec<RawAttr>, ZarrError> {
    if sb.is_undef(fheap_rel) || sb.is_undef(btree_rel) {
        return Ok(Vec::new());
    }
    let fheap = FractalHeap::load(io, sb, fheap_rel).await?;
    let recs = read_btree_v2_records(io, sb, btree_rel).await?;
    let mut attrs = Vec::with_capacity(recs.len());
    for rec in recs {
        if rec.len() <= 9 {
            continue;
        }
        let id_len = rec.len() - 9;
        let msg_flags = rec[id_len];
        if (msg_flags & 0x02) != 0 {
            continue;
        }
        let raw_attr = fheap.decode_id(io, sb, &rec[..id_len]).await?;
        if let Some(attr) = parse_attribute_message(&raw_attr, sb)? {
            attrs.push(attr);
        }
    }
    Ok(attrs)
}

// ============================================================================
// Attribute value decoding & NetCDF-4 CF / DIMENSION_LIST synthesis
// ============================================================================

async fn decode_attr_value<S: ZarrStore>(
    io: &Hdf5Io<'_, S>,
    sb: &Superblock,
    gcol: &mut GlobalHeapCache,
    attr: &RawAttr,
) -> Result<Option<Value>, ZarrError> {
    let count = match &attr.dataspace {
        Dataspace::Null => return Ok(None),
        Dataspace::Scalar => 1usize,
        Dataspace::Simple(dims) => {
            let mut prod = 1usize;
            for &d in dims {
                prod = prod.saturating_mul(d as usize);
            }
            if prod == 0 {
                return Ok(None);
            }
            prod
        }
    };
    let mut items = Vec::with_capacity(count.min(4096));
    match &attr.dtype {
        Hdf5Datatype::Numeric {
            sample_type,
            endianness,
        } => {
            let esz = sample_type.bytes_per_sample();
            for i in 0..count {
                let off = i * esz;
                if off + esz > attr.data.len() {
                    break;
                }
                let slice = &attr.data[off..off + esz];
                if let Some(fv) = decode_scalar_sample_f64(slice, *sample_type, *endianness) {
                    items.push(f64_to_json_scalar(fv, *sample_type, slice, *endianness));
                }
            }
        }
        Hdf5Datatype::FixedString { len, padding } => {
            let esz = *len;
            if esz == 0 {
                items.extend(std::iter::repeat_n(Value::String(String::new()), count));
            } else {
                for i in 0..count {
                    let off = i * esz;
                    if off + esz > attr.data.len() {
                        break;
                    }
                    let s = decode_fixed_str(&attr.data[off..off + esz], *padding);
                    items.push(Value::String(s));
                }
            }
        }
        Hdf5Datatype::VlenString => {
            let o = sb.o();
            let esz = o + 8;
            for i in 0..count {
                let off = i * esz;
                if off + esz > attr.data.len() {
                    break;
                }
                let _slen = read_u32_le(&attr.data[off..off + 4]);
                let gcol_addr = sb.read_off(&attr.data[off + 4..]);
                let obj_idx = read_u32_le(&attr.data[off + 4 + o..off + 8 + o]);
                let raw = gcol
                    .get_object(io, sb, gcol_addr, obj_idx)
                    .await?
                    .unwrap_or_default();
                let s = decode_fixed_str(&raw, 0);
                items.push(Value::String(s));
            }
        }
        Hdf5Datatype::ObjectRef | Hdf5Datatype::VlenSeq { .. } | Hdf5Datatype::Unsupported => {
            return Ok(None);
        }
    }
    if items.is_empty() {
        return Ok(None);
    }
    // Scalar and 1-element rank-1 numeric/string attributes normalize to scalar JSON values so
    // `ArrayMeta::effective_nodata`, `scale_offset`, `valid_min_max`, and CF strings match Zarr.
    if count == 1 || items.len() == 1 {
        Ok(Some(items.into_iter().next().unwrap()))
    } else {
        Ok(Some(Value::Array(items)))
    }
}

fn decode_fixed_str(bytes: &[u8], padding: u8) -> String {
    let nul_trimmed = match bytes.iter().position(|&b| b == 0) {
        Some(idx) => &bytes[..idx],
        None => bytes,
    };
    let s = String::from_utf8_lossy(nul_trimmed);
    if padding == 2 {
        s.trim_end_matches(' ').to_string()
    } else {
        s.into_owned()
    }
}

async fn decode_dimension_list_refs<S: ZarrStore>(
    io: &Hdf5Io<'_, S>,
    sb: &Superblock,
    gcol: &mut GlobalHeapCache,
    attr: &RawAttr,
) -> Result<Option<Vec<Option<u64>>>, ZarrError> {
    let Dataspace::Simple(dims) = &attr.dataspace else {
        return Ok(None);
    };
    if dims.len() != 1 {
        return Ok(None);
    }
    let rank = dims[0] as usize;
    let Hdf5Datatype::VlenSeq { base } = &attr.dtype else {
        return Ok(None);
    };
    if !matches!(**base, Hdf5Datatype::ObjectRef) {
        return Ok(None);
    }
    let o = sb.o();
    let esz = o + 8;
    let mut out = Vec::with_capacity(rank);
    for i in 0..rank {
        let off = i * esz;
        if off + esz > attr.data.len() {
            out.push(None);
            continue;
        }
        let seq_len = read_u32_le(&attr.data[off..off + 4]) as usize;
        let gcol_addr = sb.read_off(&attr.data[off + 4..]);
        let obj_idx = read_u32_le(&attr.data[off + 4 + o..off + 8 + o]);
        if seq_len == 0 || sb.is_undef(gcol_addr) || obj_idx == 0 {
            out.push(None);
            continue;
        }
        if let Some(raw) = gcol.get_object(io, sb, gcol_addr, obj_idx).await?
            && raw.len() >= o
        {
            let target_rel = sb.read_off(&raw[..o]);
            if !sb.is_undef(target_rel) {
                out.push(Some(sb.to_phys(target_rel)?));
            } else {
                out.push(None);
            }
        } else {
            out.push(None);
        }
    }
    Ok(Some(out))
}

// ============================================================================
// Chunk Index & Dataset Layout Descriptor
// ============================================================================

#[derive(Debug, Clone)]
enum DatasetBacking {
    Compact {
        bytes: Vec<u8>,
        is_vlen_str: bool,
    },
    Contiguous {
        phys_addr: u64,
        elem_bytes: usize,
        is_vlen_str: bool,
    },
    ChunkedV1 {
        btree_rel: u64,
        chunk_shape: Vec<u64>,
        elem_bytes: usize,
        is_vlen_str: bool,
    },
    ChunkedV4Single {
        phys_addr: Option<u64>,
        length: u64,
        filter_mask: u32,
        is_vlen_str: bool,
    },
    ChunkedV4Implicit {
        phys_addr: Option<u64>,
        chunk_bytes: u64,
        chunks_per_dim: Vec<u64>,
        is_vlen_str: bool,
    },
    ChunkedV4FixedArray {
        fahd_rel: u64,
        page_bits: u8,
        chunk_bytes: u64,
        chunks_per_dim: Vec<u64>,
        is_vlen_str: bool,
    },
    ChunkedV4ExtensibleArray {
        eahd_rel: u64,
        chunk_bytes: u64,
        chunks_per_dim: Vec<u64>,
        is_vlen_str: bool,
    },
    ChunkedV4BTreeV2 {
        bthd_rel: u64,
        chunk_bytes: u64,
        ndims: usize,
        is_vlen_str: bool,
    },
}

#[derive(Debug, Clone)]
struct DatasetEntry {
    meta: ArrayMeta,
    backing: DatasetBacking,
    /// `Some(fill_bytes)` when unallocated sparse chunks represent a valid non-nodata HDF5 fill
    /// value (like implicit `0` when no CF `_FillValue` is present) rather than an all-nodata hole.
    sparse_fill_bytes: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
struct ResolvedChunkSlot {
    phys_addr: u64,
    length: u64,
    filter_mask: u32,
}

/// Pure-Rust, read-only HDF5 / NetCDF-4 store implementing [`ZarrStore`] and
/// [`VirtualChunkResolver`].
pub struct Hdf5Store<S> {
    inner: Arc<S>,
    object_key: String,
    target_uri: Arc<str>,
    sb: Superblock,
    head: Arc<[u8]>,
    hierarchy: ZarrHierarchy,
    datasets: HashMap<String, DatasetEntry>,
    chunk_meta_cache: Mutex<HashMap<(u64, usize), Arc<[u8]>>>,
}

impl<S: ZarrStore> Hdf5Store<S> {
    /// Open an HDF5 / NetCDF-4 object from `inner` at `target_uri` (for `SingleObjectZarrStore`,
    /// `object_key` is `""`; for `MemoryStore`/`FsStore`, pass the store key).
    pub async fn open(inner: S, target_uri: &str) -> Result<Self, ZarrError> {
        Self::open_key(inner, "", target_uri).await
    }

    /// Open an HDF5 / NetCDF-4 object stored at `object_key` inside `inner`.
    pub async fn open_key(
        inner: S,
        object_key: &str,
        target_uri: &str,
    ) -> Result<Self, ZarrError> {
        let head = fetch_head_bytes(&inner, object_key, target_uri).await?;
        Self::open_with_head(inner, object_key, target_uri, head).await
    }

    /// Open using already-sniffed head bytes (avoids a second head read when caller sniffed magic).
    pub async fn open_with_head(
        inner: S,
        object_key: &str,
        target_uri: &str,
        head: Vec<u8>,
    ) -> Result<Self, ZarrError> {
        if is_netcdf3_magic(&head) {
            return Err(netcdf3_unsupported_error());
        }
        let Some(sb_off) = find_hdf5_signature(&head) else {
            return Err(ZarrError::NotAZarrStore {
                searched: "HDF5 superblock (\\x89HDF\\r\\n\\x1a\\n)",
            });
        };
        let sb = Superblock::parse(&head, sb_off)?;
        let head_arc: Arc<[u8]> = Arc::from(head.as_slice());
        let io = Hdf5Io::new(&inner, object_key, &head_arc);
        let mut gcol = GlobalHeapCache::new();
        let mut visited_objs = HashSet::new();

        // Walk hierarchy from root group.
        let mut nodes: BTreeMap<String, ZarrNode> = BTreeMap::new();
        let mut raw_datasets: Vec<(String, ParsedObjectHeader, u64)> = Vec::new();
        let mut obj_addr_to_name: HashMap<u64, String> = HashMap::new();
        let mut soft_links: Vec<(String, String)> = Vec::new();

        let mut stack: Vec<(String, u64)> = vec![(String::new(), sb.root_group_addr)];
        let mut visited_count = 0usize;

        while let Some((path, rel_addr)) = stack.pop() {
            if sb.is_undef(rel_addr) {
                continue;
            }
            visited_count += 1;
            if visited_count > MAX_GROUP_NODES {
                return Err(ZarrError::CapExceeded {
                    kind: "hdf5_hierarchy_nodes",
                    computed: visited_count,
                    cap: MAX_GROUP_NODES,
                });
            }
            let phys = sb.to_phys(rel_addr)?;
            let mut oh = parse_object_header(&io, &sb, rel_addr, &mut visited_objs).await?;
            if let Some((fh_rel, bt_rel)) = oh.attr_info {
                let dense_attrs = read_v2_dense_attrs(&io, &sb, fh_rel, bt_rel).await?;
                oh.attrs.extend(dense_attrs);
            }

            let is_group = path.is_empty()
                || oh.symbol_table.is_some()
                || oh.link_info.is_some()
                || !oh.links.is_empty()
                || (oh.dataspace.is_none() && oh.datatype.is_none());

            if is_group {
                let mut links = std::mem::take(&mut oh.links);
                if let Some((bt_rel, heap_rel)) = oh.symbol_table {
                    let sym_links = read_v1_group_links(&io, &sb, bt_rel, heap_rel).await?;
                    links.extend(sym_links);
                }
                if let Some((fh_rel, bt_rel)) = oh.link_info {
                    let v2_links = read_v2_group_links(&io, &sb, fh_rel, bt_rel).await?;
                    links.extend(v2_links);
                }

                let mut attrs = BTreeMap::new();
                for attr in &oh.attrs {
                    if let Some(val) = decode_attr_value(&io, &sb, &mut gcol, attr).await? {
                        attrs.insert(attr.name.clone(), val);
                    }
                }
                nodes.insert(path.clone(), ZarrNode::Group(GroupMeta { attributes: attrs }));

                for link in links {
                    let child_path = if path.is_empty() {
                        link.name
                    } else {
                        format!("{path}/{}", link.name)
                    };
                    match link.target {
                        ParsedLinkTarget::Hard(child_rel) => {
                            stack.push((child_path, child_rel));
                        }
                        ParsedLinkTarget::Soft(target) => {
                            soft_links.push((child_path, target));
                        }
                    }
                }
            } else {
                let base_name = path.rsplit('/').next().unwrap_or(&path).to_string();
                obj_addr_to_name.insert(phys, base_name);
                raw_datasets.push((path, oh, phys));
            }
        }

        // Resolve soft links if any point to parsed datasets or groups
        let _ = soft_links;

        // Synthesize `ArrayMeta` and `DatasetEntry` for every discovered dataset.
        let mut datasets: HashMap<String, DatasetEntry> = HashMap::with_capacity(raw_datasets.len());
        for (path, oh, _phys) in raw_datasets {
            let Some(entry) =
                build_dataset_entry(&io, &sb, &mut gcol, &path, &oh, &obj_addr_to_name).await?
            else {
                continue;
            };
            nodes.insert(path.clone(), ZarrNode::Array(entry.meta.clone()));
            datasets.insert(path, entry);
        }

        if nodes.is_empty() {
            return Err(ZarrError::NotAZarrStore {
                searched: "HDF5 groups and datasets",
            });
        }

        Ok(Self {
            inner: Arc::new(inner),
            object_key: object_key.to_string(),
            target_uri: Arc::from(target_uri),
            sb,
            head: head_arc,
            hierarchy: ZarrHierarchy::from_v2_nodes(nodes),
            datasets,
            chunk_meta_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Borrow the synthesized [`ZarrHierarchy`].
    pub fn hierarchy(&self) -> &ZarrHierarchy {
        &self.hierarchy
    }

    /// Underlying store reference.
    pub fn inner(&self) -> &S {
        &self.inner
    }

    fn split_chunk_key<'k>(&self, key: &'k str) -> Option<(&'k str, &'k str)> {
        let trimmed = key.trim_start_matches('/');
        let slash = trimmed.rfind('/')?;
        let ds_path = &trimmed[..slash];
        let chunk_rel = &trimmed[slash + 1..];
        if self.datasets.contains_key(ds_path) {
            Some((ds_path, chunk_rel))
        } else {
            None
        }
    }

    fn parse_chunk_indices(chunk_rel: &str, rank: usize) -> Option<Vec<u64>> {
        if rank == 0 {
            return (chunk_rel == "0").then(Vec::new);
        }
        let mut idxs = Vec::with_capacity(rank);
        for part in chunk_rel.split('.') {
            idxs.push(part.parse::<u64>().ok()?);
        }
        (idxs.len() == rank).then_some(idxs)
    }

    async fn read_index_bytes(&self, phys: u64, len: usize) -> Result<Vec<u8>, ZarrError> {
        let end = phys.checked_add(len as u64).ok_or_else(|| ZarrError::Io {
            key: self.object_key.clone(),
            message: format!("HDF5 index range {phys}+{len} overflows u64"),
        })?;
        if end <= self.head.len() as u64 {
            return Ok(self.head[phys as usize..end as usize].to_vec());
        }
        if let Some(hit) = self
            .chunk_meta_cache
            .lock()
            .unwrap()
            .get(&(phys, len))
            .cloned()
        {
            return Ok(hit.to_vec());
        }
        let io = Hdf5Io::new(self.inner.as_ref(), &self.object_key, &self.head);
        let bytes = io.read_exact(phys, len).await?;
        let mut guard = self.chunk_meta_cache.lock().unwrap();
        if guard.len() < 4096 {
            guard.insert((phys, len), Arc::from(bytes.as_slice()));
        }
        Ok(bytes)
    }

    async fn resolve_dataset_chunks(
        &self,
        ds_path: &str,
        entry: &DatasetEntry,
        coords_list: &[Vec<u64>],
    ) -> Result<Vec<Option<ChunkLocation>>, ZarrError> {
        let mut out = vec![None; coords_list.len()];
        match &entry.backing {
            DatasetBacking::Compact { bytes, is_vlen_str } => {
                let resolved_bytes = if *is_vlen_str {
                    self.resolve_vlen_string_payload(bytes, entry.meta.shape.iter().product::<u64>() as usize)
                        .await?
                } else {
                    bytes.clone()
                };
                for slot in &mut out {
                    *slot = Some(ChunkLocation::Inline(resolved_bytes.clone()));
                }
            }
            DatasetBacking::Contiguous {
                phys_addr,
                elem_bytes,
                is_vlen_str,
            } => {
                let rank = entry.meta.rank();
                let mut row_elems = 1u64;
                if rank >= 2 {
                    row_elems = entry.meta.shape[rank - 1];
                }
                let expected_chunk_bytes = entry
                    .meta
                    .chunk_shape
                    .iter()
                    .product::<u64>()
                    .saturating_mul(*elem_bytes as u64);

                for (slot, coords) in out.iter_mut().zip(coords_list) {
                    let (elem_off, valid_elems) = if rank == 0 {
                        (0u64, 1u64)
                    } else if rank == 1 {
                        let start = coords[0].saturating_mul(entry.meta.chunk_shape[0]);
                        let rem = entry.meta.shape[0].saturating_sub(start);
                        (start, rem.min(entry.meta.chunk_shape[0]))
                    } else {
                        // Compute C-order element offset for `coords` with `chunk_shape`
                        let mut linear = 0u64;
                        let mut stride = 1u64;
                        for ax in (0..rank).rev() {
                            let start = coords[ax].saturating_mul(entry.meta.chunk_shape[ax]);
                            linear = linear.saturating_add(start.saturating_mul(stride));
                            stride = stride.saturating_mul(entry.meta.shape[ax]);
                        }
                        let y_start = coords[rank - 2].saturating_mul(entry.meta.chunk_shape[rank - 2]);
                        let rem_rows = entry.meta.shape[rank - 2]
                            .saturating_sub(y_start)
                            .min(entry.meta.chunk_shape[rank - 2]);
                        (linear, rem_rows.saturating_mul(row_elems))
                    };

                    let byte_off = phys_addr
                        .checked_add(elem_off.saturating_mul(*elem_bytes as u64))
                        .ok_or_else(|| ZarrError::Io {
                            key: ds_path.to_string(),
                            message: "contiguous offset overflow".into(),
                        })?;
                    let byte_len = valid_elems.saturating_mul(*elem_bytes as u64);
                    if *is_vlen_str {
                        let raw = self.read_index_bytes(byte_off, byte_len as usize).await?;
                        let packed = self
                            .resolve_vlen_string_payload(&raw, valid_elems as usize)
                            .await?;
                        *slot = Some(ChunkLocation::Inline(packed));
                    } else if byte_len == expected_chunk_bytes {
                        *slot = Some(ChunkLocation::ByteRange {
                            uri: Arc::clone(&self.target_uri),
                            offset: byte_off,
                            length: byte_len,
                        });
                    } else {
                        // Trailing partial strip of an unchunked contiguous raster whose height is
                        // not divisible by `strip_rows`: fetch once and pad to `chunk_shape`.
                        let mut raw = self.read_index_bytes(byte_off, byte_len as usize).await?;
                        raw.resize(expected_chunk_bytes as usize, 0);
                        *slot = Some(ChunkLocation::Inline(raw));
                    }
                }
            }
            DatasetBacking::ChunkedV4Single {
                phys_addr,
                length,
                filter_mask,
                is_vlen_str,
            } => {
                for slot in &mut out {
                    *slot = match phys_addr {
                        None => self.sparse_location(entry),
                        Some(addr) if *is_vlen_str => {
                            let raw = self.read_index_bytes(*addr, *length as usize).await?;
                            let packed = self
                                .resolve_vlen_string_payload(
                                    &raw,
                                    entry.meta.chunk_shape.iter().product::<u64>() as usize,
                                )
                                .await?;
                            Some(ChunkLocation::FilteredInline {
                                bytes: packed,
                                filter_mask: *filter_mask,
                            })
                        }
                        Some(addr) => Some(ChunkLocation::FilteredByteRange {
                            uri: Arc::clone(&self.target_uri),
                            offset: *addr,
                            length: *length,
                            filter_mask: *filter_mask,
                        }),
                    };
                }
            }
            DatasetBacking::ChunkedV4Implicit {
                phys_addr,
                chunk_bytes,
                chunks_per_dim,
                is_vlen_str,
            } => {
                let Some(base_addr) = phys_addr else {
                    for slot in &mut out {
                        *slot = self.sparse_location(entry);
                    }
                    return Ok(out);
                };
                for (slot, coords) in out.iter_mut().zip(coords_list) {
                    let linear = linear_chunk_index(coords, chunks_per_dim);
                    let off = base_addr + linear.saturating_mul(*chunk_bytes);
                    if *is_vlen_str {
                        let raw = self.read_index_bytes(off, *chunk_bytes as usize).await?;
                        let packed = self
                            .resolve_vlen_string_payload(
                                &raw,
                                entry.meta.chunk_shape.iter().product::<u64>() as usize,
                            )
                            .await?;
                        *slot = Some(ChunkLocation::Inline(packed));
                    } else {
                        *slot = Some(ChunkLocation::ByteRange {
                            uri: Arc::clone(&self.target_uri),
                            offset: off,
                            length: *chunk_bytes,
                        });
                    }
                }
            }
            DatasetBacking::ChunkedV1 {
                btree_rel,
                chunk_shape,
                elem_bytes,
                is_vlen_str,
            } => {
                let resolved = self
                    .resolve_btree_v1_chunks(*btree_rel, chunk_shape, *elem_bytes, coords_list)
                    .await?;
                self.finish_resolved_slots(entry, resolved, *is_vlen_str, &mut out)
                    .await?;
            }
            DatasetBacking::ChunkedV4FixedArray {
                fahd_rel,
                page_bits,
                chunk_bytes,
                chunks_per_dim,
                is_vlen_str,
            } => {
                let resolved = self
                    .resolve_fixed_array_chunks(
                        *fahd_rel,
                        *page_bits,
                        *chunk_bytes,
                        chunks_per_dim,
                        coords_list,
                    )
                    .await?;
                self.finish_resolved_slots(entry, resolved, *is_vlen_str, &mut out)
                    .await?;
            }
            DatasetBacking::ChunkedV4ExtensibleArray {
                eahd_rel,
                chunk_bytes,
                chunks_per_dim,
                is_vlen_str,
            } => {
                let resolved = self
                    .resolve_extensible_array_chunks(
                        *eahd_rel,
                        *chunk_bytes,
                        chunks_per_dim,
                        coords_list,
                    )
                    .await?;
                self.finish_resolved_slots(entry, resolved, *is_vlen_str, &mut out)
                    .await?;
            }
            DatasetBacking::ChunkedV4BTreeV2 {
                bthd_rel,
                chunk_bytes,
                ndims,
                is_vlen_str,
            } => {
                let resolved = self
                    .resolve_btree_v2_chunks(*bthd_rel, *chunk_bytes, *ndims, coords_list)
                    .await?;
                self.finish_resolved_slots(entry, resolved, *is_vlen_str, &mut out)
                    .await?;
            }
        }
        Ok(out)
    }

    async fn finish_resolved_slots(
        &self,
        entry: &DatasetEntry,
        resolved: Vec<Option<ResolvedChunkSlot>>,
        is_vlen_str: bool,
        out: &mut [Option<ChunkLocation>],
    ) -> Result<(), ZarrError> {
        for (slot, r_opt) in out.iter_mut().zip(resolved) {
            *slot = match r_opt {
                None => self.sparse_location(entry),
                Some(r) if is_vlen_str => {
                    let raw = self.read_index_bytes(r.phys_addr, r.length as usize).await?;
                    let packed = self
                        .resolve_vlen_string_payload(
                            &raw,
                            entry.meta.chunk_shape.iter().product::<u64>() as usize,
                        )
                        .await?;
                    Some(ChunkLocation::FilteredInline {
                        bytes: packed,
                        filter_mask: r.filter_mask,
                    })
                }
                Some(r) => Some(ChunkLocation::FilteredByteRange {
                    uri: Arc::clone(&self.target_uri),
                    offset: r.phys_addr,
                    length: r.length,
                    filter_mask: r.filter_mask,
                }),
            };
        }
        Ok(())
    }

    fn sparse_location(&self, entry: &DatasetEntry) -> Option<ChunkLocation> {
        entry
            .sparse_fill_bytes
            .as_ref()
            .map(|bytes| ChunkLocation::FilteredInline {
                bytes: bytes.clone(),
                filter_mask: u32::MAX,
            })
    }

    async fn resolve_vlen_string_payload(
        &self,
        raw: &[u8],
        count: usize,
    ) -> Result<Vec<u8>, ZarrError> {
        let io = Hdf5Io::new(self.inner.as_ref(), &self.object_key, &self.head);
        let mut gcol = GlobalHeapCache::new();
        let o = self.sb.o();
        let esz = o + 8;
        let mut packed = Vec::with_capacity(4 + count * 16);
        packed.extend_from_slice(&(count as u32).to_le_bytes());
        for i in 0..count {
            let off = i * esz;
            if off + esz > raw.len() {
                packed.extend_from_slice(&0u32.to_le_bytes());
                continue;
            }
            let gcol_addr = self.sb.read_off(&raw[off + 4..]);
            let obj_idx = read_u32_le(&raw[off + 4 + o..off + 8 + o]);
            let s_bytes = gcol
                .get_object(&io, &self.sb, gcol_addr, obj_idx)
                .await?
                .unwrap_or_default();
            let s = decode_fixed_str(&s_bytes, 0);
            packed.extend_from_slice(&(s.len() as u32).to_le_bytes());
            packed.extend_from_slice(s.as_bytes());
        }
        Ok(packed)
    }

    async fn resolve_btree_v1_chunks(
        &self,
        btree_rel: u64,
        chunk_shape: &[u64],
        _elem_bytes: usize,
        coords_list: &[Vec<u64>],
    ) -> Result<Vec<Option<ResolvedChunkSlot>>, ZarrError> {
        let mut out = vec![None; coords_list.len()];
        if self.sb.is_undef(btree_rel) {
            return Ok(out);
        }
        let ndims = chunk_shape.len();
        let o = self.sb.o();
        let key_size = 8 + (ndims + 1) * 8;
        let hdr_len = 8 + 2 * o;

        let targets: Vec<Vec<u64>> = coords_list
            .iter()
            .map(|c| {
                c.iter()
                    .zip(chunk_shape)
                    .map(|(&idx, &cs)| idx.saturating_mul(cs))
                    .collect()
            })
            .collect();

        let io = Hdf5Io::new(self.inner.as_ref(), &self.object_key, &self.head);
        let root_phys = self.sb.to_phys(btree_rel)?;
        let mut active: Vec<(u64, Vec<usize>)> = vec![(root_phys, (0..targets.len()).collect())];
        let mut visited = HashSet::new();
        let mut depth = 0usize;

        while !active.is_empty() {
            depth += 1;
            if depth > MAX_BTREE_DEPTH {
                return Err(ZarrError::CapExceeded {
                    kind: "hdf5_btree_v1_depth",
                    computed: depth,
                    cap: MAX_BTREE_DEPTH,
                });
            }
            for &(phys, _) in &active {
                if !visited.insert(phys) || visited.len() > MAX_VISITED_ADDRS {
                    return Err(ZarrError::BadField {
                        field: "btree_v1",
                        detail: format!("cycle in chunk B-tree v1 at 0x{phys:x}"),
                    });
                }
            }

            // Read node headers first, or full speculative 4 KiB
            let mut nodes_bytes = Vec::with_capacity(active.len());
            if active.len() == 1 {
                let probe = io.read_up_to(active[0].0, 4096).await?;
                if probe.len() < hdr_len || &probe[..4] != b"TREE" {
                    return Err(ZarrError::BadField {
                        field: "btree_v1",
                        detail: format!("invalid TREE signature at 0x{:x}", active[0].0),
                    });
                }
                let entries_used = read_u16_le(&probe[6..8]) as usize;
                if entries_used > MAX_BTREE_ENTRIES {
                    return Err(ZarrError::CapExceeded {
                        kind: "hdf5_btree_entries",
                        computed: entries_used,
                        cap: MAX_BTREE_ENTRIES,
                    });
                }
                let need = hdr_len + entries_used * (key_size + o) + key_size;
                let full = if need <= probe.len() {
                    probe
                } else {
                    self.read_index_bytes(active[0].0, need).await?
                };
                nodes_bytes.push(full);
            } else {
                let hdr_reqs: Vec<(u64, usize)> =
                    active.iter().map(|&(p, _)| (p, hdr_len)).collect();
                let hdrs = io.read_batch(&hdr_reqs).await?;
                let mut full_reqs = Vec::with_capacity(active.len());
                for (&(phys, _), hdr) in active.iter().zip(hdrs) {
                    if &hdr[..4] != b"TREE" {
                        return Err(ZarrError::BadField {
                            field: "btree_v1",
                            detail: format!("invalid TREE signature at 0x{phys:x}"),
                        });
                    }
                    let entries_used = read_u16_le(&hdr[6..8]) as usize;
                    if entries_used > MAX_BTREE_ENTRIES {
                        return Err(ZarrError::CapExceeded {
                            kind: "hdf5_btree_entries",
                            computed: entries_used,
                            cap: MAX_BTREE_ENTRIES,
                        });
                    }
                    full_reqs.push((phys, hdr_len + entries_used * (key_size + o) + key_size));
                }
                nodes_bytes = io.read_batch(&full_reqs).await?;
            }

            let mut next_map: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
            for ((_, slot_idxs), node) in active.into_iter().zip(nodes_bytes) {
                let node_type = node[4];
                let node_level = node[5];
                let entries_used = read_u16_le(&node[6..8]) as usize;
                if node_type != 1 {
                    return Err(ZarrError::BadField {
                        field: "btree_v1",
                        detail: format!("expected chunk B-tree type 1, got {node_type}"),
                    });
                }
                if entries_used == 0 {
                    continue;
                }

                // Parse all `entries_used` keys (and trailing key if needed).
                let mut keys: Vec<(u32, u32, Vec<u64>, u64)> = Vec::with_capacity(entries_used);
                for i in 0..entries_used {
                    let k_off = hdr_len + i * (key_size + o);
                    let chunk_size = read_u32_le(&node[k_off..k_off + 4]);
                    let filter_mask = read_u32_le(&node[k_off + 4..k_off + 8]);
                    let mut coords = Vec::with_capacity(ndims);
                    for d in 0..ndims {
                        coords.push(read_u64_le(&node[k_off + 8 + d * 8..k_off + 16 + d * 8]));
                    }
                    let child_rel = self.sb.read_off(&node[k_off + key_size..]);
                    keys.push((chunk_size, filter_mask, coords, child_rel));
                }

                for slot in slot_idxs {
                    let target = &targets[slot];
                    // Binary search for largest i with keys[i].coords <= target
                    let pos = keys.partition_point(|k| k.2.as_slice() <= target.as_slice());
                    if pos == 0 {
                        continue;
                    }
                    let idx = pos - 1;
                    let (chunk_size, filter_mask, ref kcoords, child_rel) = keys[idx];
                    if self.sb.is_undef(child_rel) {
                        continue;
                    }
                    if node_level == 0 {
                        if kcoords.as_slice() == target.as_slice() {
                            out[slot] = Some(ResolvedChunkSlot {
                                phys_addr: self.sb.to_phys(child_rel)?,
                                length: chunk_size as u64,
                                filter_mask,
                            });
                        }
                    } else {
                        let child_phys = self.sb.to_phys(child_rel)?;
                        next_map.entry(child_phys).or_default().push(slot);
                    }
                }
            }
            active = next_map.into_iter().collect();
        }

        Ok(out)
    }

    async fn resolve_btree_v2_chunks(
        &self,
        bthd_rel: u64,
        chunk_bytes: u64,
        ndims: usize,
        coords_list: &[Vec<u64>],
    ) -> Result<Vec<Option<ResolvedChunkSlot>>, ZarrError> {
        let mut out = vec![None; coords_list.len()];
        if self.sb.is_undef(bthd_rel) {
            return Ok(out);
        }
        let o = self.sb.o();
        let l = self.sb.l();
        let bthd_phys = self.sb.to_phys(bthd_rel)?;
        let hdr = self.read_index_bytes(bthd_phys, 22 + o + l).await?;
        let meta = BTreeV2Meta::parse(&hdr, &self.sb)?;
        if self.sb.is_undef(meta.root_addr) || meta.root_nrec == 0 {
            return Ok(out);
        }
        if meta.bt_type != 10 && meta.bt_type != 11 {
            return Err(ZarrError::BadField {
                field: "bthd.type",
                detail: format!("expected chunked B-tree v2 type 10/11, got {}", meta.bt_type),
            });
        }
        let filtered = meta.bt_type == 11;
        let rsz = meta.record_size as usize;
        let expected_min = o + if filtered { 4 } else { 0 } + ndims * 8;
        if rsz < expected_min {
            return Err(ZarrError::BadField {
                field: "bthd.record_size",
                detail: format!("B-tree v2 record_size {rsz} < expected {expected_min}"),
            });
        }
        let chunk_sz_width = rsz - expected_min;

        let io = Hdf5Io::new(self.inner.as_ref(), &self.object_key, &self.head);
        let mut active: Vec<(u64, u16, u16, Vec<usize>)> = vec![(
            self.sb.to_phys(meta.root_addr)?,
            meta.depth,
            meta.root_nrec,
            (0..coords_list.len()).collect(),
        )];
        let mut visited = HashSet::new();

        while !active.is_empty() {
            let mut reqs = Vec::with_capacity(active.len());
            for &(phys, depth, nrec, _) in &active {
                if !visited.insert(phys) || visited.len() > MAX_VISITED_ADDRS {
                    return Err(ZarrError::BadField {
                        field: "btree_v2",
                        detail: format!("cycle in B-tree v2 at 0x{phys:x}"),
                    });
                }
                reqs.push((phys, meta.node_read_len(depth, nrec)));
            }
            let fetched = io.read_batch(&reqs).await?;
            let mut next_map: BTreeMap<u64, (u16, u16, Vec<usize>)> = BTreeMap::new();

            for ((_, depth, nrec, slots), blk) in active.into_iter().zip(fetched) {
                let n = nrec as usize;
                let expected_sig = if depth == 0 { b"BTLF" } else { b"BTIN" };
                if blk.len() < 6 + n * rsz || &blk[..4] != expected_sig {
                    return Err(ZarrError::BadField {
                        field: "btree_v2",
                        detail: "invalid B-tree v2 node".into(),
                    });
                }
                let mut rec_coords = Vec::with_capacity(n);
                let mut rec_vals = Vec::with_capacity(n);
                for i in 0..n {
                    let rec = &blk[6 + i * rsz..6 + (i + 1) * rsz];
                    let addr = self.sb.read_off(rec);
                    let (csz, fmask, coords_off) = if filtered {
                        let csz = if chunk_sz_width == 0 {
                            chunk_bytes
                        } else {
                            read_uint(&rec[o..o + chunk_sz_width])
                        };
                        let fm = read_u32_le(&rec[o + chunk_sz_width..o + chunk_sz_width + 4]);
                        (csz, fm, o + chunk_sz_width + 4)
                    } else {
                        (chunk_bytes, 0, o)
                    };
                    let mut coords = Vec::with_capacity(ndims);
                    for d in 0..ndims {
                        coords.push(read_u64_le(&rec[coords_off + d * 8..coords_off + d * 8 + 8]));
                    }
                    rec_coords.push(coords);
                    rec_vals.push((addr, csz, fmask));
                }

                for slot in slots {
                    let target = &coords_list[slot];
                    match rec_coords.binary_search_by(|c| c.as_slice().cmp(target.as_slice())) {
                        Ok(idx) => {
                            let (addr, csz, fmask) = rec_vals[idx];
                            if !self.sb.is_undef(addr) {
                                out[slot] = Some(ResolvedChunkSlot {
                                    phys_addr: self.sb.to_phys(addr)?,
                                    length: csz,
                                    filter_mask: fmask,
                                });
                            }
                        }
                        Err(child_idx) => {
                            if depth > 0 {
                                let d = depth as usize;
                                let c_sz = meta.child_nrec_sizes[d];
                                let t_sz = meta.total_nrec_sizes[d];
                                let ptr_sz = o + c_sz + t_sz;
                                let ptr_off = 6 + n * rsz + child_idx * ptr_sz;
                                if ptr_off + ptr_sz <= blk.len() {
                                    let c_addr = self.sb.read_off(&blk[ptr_off..]);
                                    let c_nrec = read_uint(&blk[ptr_off + o..ptr_off + o + c_sz]) as u16;
                                    if !self.sb.is_undef(c_addr) && c_nrec > 0 {
                                        let c_phys = self.sb.to_phys(c_addr)?;
                                        next_map
                                            .entry(c_phys)
                                            .or_insert_with(|| (depth - 1, c_nrec, Vec::new()))
                                            .2
                                            .push(slot);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            active = next_map
                .into_iter()
                .map(|(p, (d, nr, s))| (p, d, nr, s))
                .collect();
        }
        Ok(out)
    }

    async fn resolve_fixed_array_chunks(
        &self,
        fahd_rel: u64,
        _page_bits: u8,
        chunk_bytes: u64,
        chunks_per_dim: &[u64],
        coords_list: &[Vec<u64>],
    ) -> Result<Vec<Option<ResolvedChunkSlot>>, ZarrError> {
        let mut out = vec![None; coords_list.len()];
        if self.sb.is_undef(fahd_rel) {
            return Ok(out);
        }
        let o = self.sb.o();
        let l = self.sb.l();
        let fahd_phys = self.sb.to_phys(fahd_rel)?;
        let hdr = self.read_index_bytes(fahd_phys, 12 + l + o).await?;
        if &hdr[..4] != b"FAHD" || hdr[4] != 0 {
            return Err(ZarrError::BadField {
                field: "fahd",
                detail: format!("invalid FAHD signature at 0x{fahd_phys:x}"),
            });
        }
        let client_id = hdr[5];
        let entry_sz = hdr[6] as usize;
        let page_bits = hdr[7];
        let max_entries = self.sb.read_len(&hdr[8..]) as usize;
        let dblk_rel = self.sb.read_off(&hdr[8 + l..]);
        if self.sb.is_undef(dblk_rel) || max_entries == 0 {
            return Ok(out);
        }

        let dblk_phys = self.sb.to_phys(dblk_rel)?;
        let dblk_hdr_len = 6 + o;
        let page_size = 1usize.checked_shl(page_bits as u32).unwrap_or(usize::MAX);
        let is_paged = max_entries > page_size;

        if !is_paged {
            let need = dblk_hdr_len + max_entries * entry_sz + 4;
            let dblk = self.read_index_bytes(dblk_phys, need).await?;
            if &dblk[..4] != b"FADB" {
                return Err(ZarrError::BadField {
                    field: "fadb",
                    detail: format!("invalid FADB signature at 0x{dblk_phys:x}"),
                });
            }
            for (slot, coords) in out.iter_mut().zip(coords_list) {
                let idx = linear_chunk_index(coords, chunks_per_dim) as usize;
                if idx < max_entries {
                    let e = &dblk[dblk_hdr_len + idx * entry_sz..dblk_hdr_len + (idx + 1) * entry_sz];
                    *slot = decode_array_entry(&self.sb, e, client_id, chunk_bytes)?;
                }
            }
        } else {
            let num_pages = max_entries.div_ceil(page_size);
            let bitmap_bytes = num_pages.div_ceil(8);
            let hdr_blk = self
                .read_index_bytes(dblk_phys, dblk_hdr_len + bitmap_bytes + 4)
                .await?;
            if &hdr_blk[..4] != b"FADB" {
                return Err(ZarrError::BadField {
                    field: "fadb",
                    detail: format!("invalid paged FADB signature at 0x{dblk_phys:x}"),
                });
            }
            let bitmap = &hdr_blk[dblk_hdr_len..dblk_hdr_len + bitmap_bytes];
            let pages_base = dblk_phys + (dblk_hdr_len + bitmap_bytes + 4) as u64;

            let mut page_slots: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
            for (slot, coords) in coords_list.iter().enumerate() {
                let idx = linear_chunk_index(coords, chunks_per_dim) as usize;
                if idx >= max_entries {
                    continue;
                }
                let p = idx / page_size;
                if (bitmap[p / 8] & (1u8 << (p % 8))) == 0 {
                    continue;
                }
                page_slots.entry(p).or_default().push((slot, idx % page_size));
            }
            let io = Hdf5Io::new(self.inner.as_ref(), &self.object_key, &self.head);
            let mut reqs = Vec::with_capacity(page_slots.len());
            let mut pages_order = Vec::with_capacity(page_slots.len());
            for (p, slots) in page_slots {
                let p_entries = page_size.min(max_entries - p * page_size);
                let p_off = pages_base + (p * (page_size * entry_sz + 4)) as u64;
                let p_len = p_entries * entry_sz + 4;
                reqs.push((p_off, p_len));
                pages_order.push(slots);
            }
            let fetched = io.read_batch(&reqs).await?;
            for (slots, page_buf) in pages_order.into_iter().zip(fetched) {
                for (slot, local_idx) in slots {
                    let e = &page_buf[local_idx * entry_sz..(local_idx + 1) * entry_sz];
                    out[slot] = decode_array_entry(&self.sb, e, client_id, chunk_bytes)?;
                }
            }
        }
        Ok(out)
    }

    async fn resolve_extensible_array_chunks(
        &self,
        eahd_rel: u64,
        chunk_bytes: u64,
        chunks_per_dim: &[u64],
        coords_list: &[Vec<u64>],
    ) -> Result<Vec<Option<ResolvedChunkSlot>>, ZarrError> {
        let mut out = vec![None; coords_list.len()];
        if self.sb.is_undef(eahd_rel) {
            return Ok(out);
        }
        let o = self.sb.o();
        let l = self.sb.l();
        let eahd_phys = self.sb.to_phys(eahd_rel)?;
        let hdr = self.read_index_bytes(eahd_phys, 16 + 6 * l + o).await?;
        if &hdr[..4] != b"EAHD" || hdr[4] != 0 {
            return Err(ZarrError::BadField {
                field: "eahd",
                detail: format!("invalid EAHD signature at 0x{eahd_phys:x}"),
            });
        }
        let client_id = hdr[5];
        let elem_sz = hdr[6] as usize;
        let max_nelmts_bits = hdr[7];
        let idx_blk_elmts = hdr[8] as usize;
        let dblk_min_elmts = hdr[9] as usize;
        let sblk_min_dptrs = hdr[10] as usize;
        let _dblk_page_max_bits = hdr[11];
        let iblk_rel = self.sb.read_off(&hdr[12 + 6 * l..]);
        if self.sb.is_undef(iblk_rel) || dblk_min_elmts == 0 || sblk_min_dptrs == 0 {
            return Ok(out);
        }

        let offset_bytes = (max_nelmts_bits as usize).div_ceil(8).max(1);
        let ndblk_addrs = 2 * sblk_min_dptrs.saturating_sub(1);
        // Estimate nsblk_addrs from max_nelmts_bits and starting sblk
        let max_elmts = if max_nelmts_bits >= 64 {
            u64::MAX
        } else {
            1u64 << max_nelmts_bits
        };
        let mut sblk_table: Vec<(u64, usize, usize, usize)> = Vec::new(); // (start_idx, ndblks, dblk_nelmts, sblk_idx_or_direct)
        let mut cur = idx_blk_elmts as u64;
        let mut s = 0usize;
        let mut nsblk_addrs = 0usize;
        while cur < max_elmts && s < 128 {
            let s_ndblks = 1usize.checked_shl((s / 2) as u32).unwrap_or(usize::MAX);
            let s_nelmts = dblk_min_elmts
                .checked_shl(((s + 1) / 2) as u32)
                .unwrap_or(usize::MAX);
            sblk_table.push((cur, s_ndblks, s_nelmts, s));
            if s_ndblks >= sblk_min_dptrs {
                nsblk_addrs += 1;
            }
            cur = cur.saturating_add((s_ndblks as u64).saturating_mul(s_nelmts as u64));
            s += 1;
        }

        let iblk_phys = self.sb.to_phys(iblk_rel)?;
        let ib_hdr = 6 + o;
        let ib_sz = ib_hdr + idx_blk_elmts * elem_sz + ndblk_addrs * o + nsblk_addrs * o + 4;
        let ib = self.read_index_bytes(iblk_phys, ib_sz).await?;
        if &ib[..4] != b"EAIB" {
            return Err(ZarrError::BadField {
                field: "eaib",
                detail: format!("invalid EAIB signature at 0x{iblk_phys:x}"),
            });
        }

        let dblk_addrs_off = ib_hdr + idx_blk_elmts * elem_sz;
        let sblk_addrs_off = dblk_addrs_off + ndblk_addrs * o;
        let mut direct_dblk_prefix = 0usize;
        let mut sblk_prefix = 0usize;
        let mut sblk_map: Vec<(u64, u64, usize, usize, Option<usize>, usize)> =
            Vec::with_capacity(sblk_table.len());
        for (start_idx, s_ndblks, s_nelmts, _) in sblk_table {
            let end_idx = start_idx.saturating_add((s_ndblks as u64).saturating_mul(s_nelmts as u64));
            if s_ndblks < sblk_min_dptrs {
                sblk_map.push((start_idx, end_idx, s_ndblks, s_nelmts, None, direct_dblk_prefix));
                direct_dblk_prefix += s_ndblks;
            } else {
                sblk_map.push((start_idx, end_idx, s_ndblks, s_nelmts, Some(sblk_prefix), 0));
                sblk_prefix += 1;
            }
        }

        // Map each requested chunk index to either direct EAIB element, direct EADB, or EASB->EADB
        let mut pending_sblk: BTreeMap<u64, (usize, Vec<(usize, usize, usize)>)> = BTreeMap::new();
        let mut pending_dblk: BTreeMap<u64, (usize, Vec<(usize, usize)>)> = BTreeMap::new();

        for (slot, coords) in coords_list.iter().enumerate() {
            let idx = linear_chunk_index(coords, chunks_per_dim);
            if (idx as usize) < idx_blk_elmts {
                let off = ib_hdr + (idx as usize) * elem_sz;
                out[slot] = decode_array_entry(&self.sb, &ib[off..off + elem_sz], client_id, chunk_bytes)?;
                continue;
            }
            let Some(&(start_idx, _, s_ndblks, s_nelmts, sblk_opt, direct_base)) =
                sblk_map.iter().find(|&&(st, en, _, _, _, _)| idx >= st && idx < en)
            else {
                continue;
            };
            let local_in_sblk = (idx - start_idx) as usize;
            let d_idx = local_in_sblk / s_nelmts;
            let el_idx = local_in_sblk % s_nelmts;
            match sblk_opt {
                None => {
                    let a_off = dblk_addrs_off + (direct_base + d_idx) * o;
                    let d_rel = self.sb.read_off(&ib[a_off..]);
                    if !self.sb.is_undef(d_rel) {
                        let d_phys = self.sb.to_phys(d_rel)?;
                        pending_dblk
                            .entry(d_phys)
                            .or_insert_with(|| (s_nelmts, Vec::new()))
                            .1
                            .push((slot, el_idx));
                    }
                }
                Some(sb_idx) => {
                    let a_off = sblk_addrs_off + sb_idx * o;
                    let sb_rel = self.sb.read_off(&ib[a_off..]);
                    if !self.sb.is_undef(sb_rel) {
                        let sb_phys = self.sb.to_phys(sb_rel)?;
                        pending_sblk
                            .entry(sb_phys)
                            .or_insert_with(|| (s_ndblks, Vec::new()))
                            .1
                            .push((slot, d_idx, el_idx));
                        let _ = s_nelmts;
                        // Store s_nelmts in dblk below using sblk_map lookup
                    }
                }
            }
            let _ = (start_idx, s_ndblks, s_nelmts);
        }

        // Fetch any needed EASB superblocks
        let io = Hdf5Io::new(self.inner.as_ref(), &self.object_key, &self.head);
        if !pending_sblk.is_empty() {
            let sb_hdr = 6 + o + offset_bytes;
            let mut reqs = Vec::with_capacity(pending_sblk.len());
            let mut items = Vec::with_capacity(pending_sblk.len());
            for (phys, (ndblks, lookups)) in pending_sblk {
                reqs.push((phys, sb_hdr + ndblks * o + 4));
                items.push((phys, lookups));
            }
            let fetched = io.read_batch(&reqs).await?;
            for ((phys, lookups), sb_buf) in items.into_iter().zip(fetched) {
                if &sb_buf[..4] != b"EASB" {
                    return Err(ZarrError::BadField {
                        field: "easb",
                        detail: format!("invalid EASB signature at 0x{phys:x}"),
                    });
                }
                for (slot, d_idx, el_idx) in lookups {
                    let d_rel = self.sb.read_off(&sb_buf[sb_hdr + d_idx * o..]);
                    if !self.sb.is_undef(d_rel) {
                        let idx = linear_chunk_index(&coords_list[slot], chunks_per_dim);
                        let s_nelmts = sblk_map
                            .iter()
                            .find(|&&(st, en, _, _, _, _)| idx >= st && idx < en)
                            .map(|x| x.3)
                            .unwrap_or(dblk_min_elmts);
                        let d_phys = self.sb.to_phys(d_rel)?;
                        pending_dblk
                            .entry(d_phys)
                            .or_insert_with(|| (s_nelmts, Vec::new()))
                            .1
                            .push((slot, el_idx));
                    }
                }
            }
        }

        // Fetch all needed EADB data blocks
        if !pending_dblk.is_empty() {
            let db_hdr = 6 + o + offset_bytes;
            let mut reqs = Vec::with_capacity(pending_dblk.len());
            let mut items = Vec::with_capacity(pending_dblk.len());
            for (phys, (nelmts, lookups)) in pending_dblk {
                reqs.push((phys, db_hdr + nelmts * elem_sz + 4));
                items.push((phys, lookups));
            }
            let fetched = io.read_batch(&reqs).await?;
            for ((phys, lookups), db_buf) in items.into_iter().zip(fetched) {
                if &db_buf[..4] != b"EADB" {
                    return Err(ZarrError::BadField {
                        field: "eadb",
                        detail: format!("invalid EADB signature at 0x{phys:x}"),
                    });
                }
                for (slot, el_idx) in lookups {
                    let off = db_hdr + el_idx * elem_sz;
                    out[slot] = decode_array_entry(
                        &self.sb,
                        &db_buf[off..off + elem_sz],
                        client_id,
                        chunk_bytes,
                    )?;
                }
            }
        }
        Ok(out)
    }
}

fn decode_array_entry(
    sb: &Superblock,
    entry: &[u8],
    client_id: u8,
    unfiltered_chunk_bytes: u64,
) -> Result<Option<ResolvedChunkSlot>, ZarrError> {
    let o = sb.o();
    let addr = sb.read_off(entry);
    if sb.is_undef(addr) {
        return Ok(None);
    }
    let (length, filter_mask) = if client_id == 0 {
        (unfiltered_chunk_bytes, 0)
    } else {
        let csz_width = entry.len().saturating_sub(o + 4);
        let csz = if csz_width == 0 {
            unfiltered_chunk_bytes
        } else {
            read_uint(&entry[o..o + csz_width])
        };
        let fm = read_u32_le(&entry[o + csz_width..o + csz_width + 4]);
        (csz, fm)
    };
    Ok(Some(ResolvedChunkSlot {
        phys_addr: sb.to_phys(addr)?,
        length,
        filter_mask,
    }))
}

#[inline]
fn linear_chunk_index(coords: &[u64], chunks_per_dim: &[u64]) -> u64 {
    let mut linear = 0u64;
    let mut stride = 1u64;
    for (&c, &n) in coords.iter().rev().zip(chunks_per_dim.iter().rev()) {
        linear = linear.saturating_add(c.saturating_mul(stride));
        stride = stride.saturating_mul(n.max(1));
    }
    linear
}

impl<S: ZarrStore> VirtualChunkResolver for Hdf5Store<S> {
    fn resolve_chunk<'a>(
        &'a self,
        key: &'a str,
    ) -> BoxFuture<'a, Result<Option<ChunkLocation>, ZarrError>> {
        Box::pin(async move {
            let keys = [key.to_string()];
            let mut res = self.resolve_chunks(&keys).await?;
            Ok(res.pop().flatten())
        })
    }

    fn resolve_chunks<'a>(
        &'a self,
        keys: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Option<ChunkLocation>>, ZarrError>> {
        Box::pin(async move {
            let mut out = vec![None; keys.len()];
            let mut grouped: BTreeMap<&str, Vec<(usize, Vec<u64>)>> = BTreeMap::new();
            for (slot, key) in keys.iter().enumerate() {
                let Some((ds_path, chunk_rel)) = self.split_chunk_key(key) else {
                    continue;
                };
                let entry = &self.datasets[ds_path];
                let Some(coords) = Self::parse_chunk_indices(chunk_rel, entry.meta.rank()) else {
                    continue;
                };
                grouped.entry(ds_path).or_default().push((slot, coords));
            }
            for (ds_path, items) in grouped {
                let entry = &self.datasets[ds_path];
                let coords_only: Vec<Vec<u64>> = items.iter().map(|(_, c)| c.clone()).collect();
                let locs = self
                    .resolve_dataset_chunks(ds_path, entry, &coords_only)
                    .await?;
                for ((slot, _), loc) in items.into_iter().zip(locs) {
                    out[slot] = loc;
                }
            }
            Ok(out)
        })
    }
}

impl<S: ZarrStore> ZarrStore for Hdf5Store<S> {
    fn get<'a>(&'a self, key: &'a str) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        Box::pin(async move {
            let Some(loc) = self.resolve_chunk(key).await? else {
                return Ok(None);
            };
            match loc {
                ChunkLocation::Inline(bytes) | ChunkLocation::FilteredInline { bytes, .. } => {
                    Ok(Some(bytes))
                }
                ChunkLocation::ByteRange {
                    offset, length, ..
                }
                | ChunkLocation::FilteredByteRange {
                    offset, length, ..
                } => {
                    if length > MAX_DECODED_CHUNK_BYTES as u64 {
                        return Err(ZarrError::ChunkTooLarge {
                            chunk_key: key.to_string(),
                            bytes: usize::try_from(length).unwrap_or(usize::MAX),
                            cap: MAX_DECODED_CHUNK_BYTES,
                        });
                    }
                    let mut res = self
                        .inner
                        .get_ranges_for_key(&self.object_key, &[(offset, length)])
                        .await?;
                    Ok(res.pop().flatten())
                }
                ChunkLocation::StoreKey(k) => self.inner.get(&k).await,
                ChunkLocation::WholeObject { uri } => {
                    self.inner
                        .get_external_object(&uri, MAX_DECODED_CHUNK_BYTES)
                        .await
                }
            }
        })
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
        Box::pin(async move {
            self.inner.check_external_uri(uri)?;
            if uri == self.target_uri.as_ref() {
                return self.inner.get_ranges_for_key(&self.object_key, ranges).await;
            }
            self.inner.get_external_ranges(uri, ranges).await
        })
    }

    fn get_external_object<'a>(
        &'a self,
        uri: &'a str,
        max_bytes: usize,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, ZarrError>> {
        self.inner.get_external_object(uri, max_bytes)
    }
}

async fn fetch_head_bytes<S: ZarrStore>(
    store: &S,
    key: &str,
    target_uri: &str,
) -> Result<Vec<u8>, ZarrError> {
    if let Ok(Some(bytes)) = store.get_range(key, 0, SPECULATIVE_HEAD_BYTES).await {
        return Ok(bytes);
    }
    let Some(total) = store.size(key).await? else {
        return Err(ZarrError::NotFound {
            key: target_uri.to_string(),
        });
    };
    let read_len = total.min(SPECULATIVE_HEAD_BYTES);
    store
        .get_range(key, 0, read_len)
        .await?
        .ok_or_else(|| ZarrError::NotFound {
            key: target_uri.to_string(),
        })
}

async fn build_dataset_entry<S: ZarrStore>(
    io: &Hdf5Io<'_, S>,
    sb: &Superblock,
    gcol: &mut GlobalHeapCache,
    path: &str,
    oh: &ParsedObjectHeader,
    obj_addr_to_name: &HashMap<u64, String>,
) -> Result<Option<DatasetEntry>, ZarrError> {
    let Some(ds) = &oh.dataspace else {
        return Ok(None);
    };
    let shape = match ds {
        Dataspace::Null => return Ok(None),
        Dataspace::Scalar => Vec::new(),
        Dataspace::Simple(s) => s.clone(),
    };
    let Some(dt) = &oh.datatype else {
        return Ok(None);
    };
    let Some(layout) = &oh.layout else {
        return Ok(None);
    };

    let (dtype, string_dtype, endianness, elem_bytes, is_vlen_str) = match dt {
        Hdf5Datatype::Numeric {
            sample_type,
            endianness,
        } => (
            *sample_type,
            None,
            *endianness,
            sample_type.bytes_per_sample(),
            false,
        ),
        Hdf5Datatype::FixedString { len, .. } => (
            SampleType::Uint8,
            Some(StringDtype::FixedBytes(*len)),
            Endianness::Little,
            *len,
            false,
        ),
        Hdf5Datatype::VlenString => (
            SampleType::Uint8,
            Some(StringDtype::VlenUtf8),
            Endianness::Little,
            dt.elem_size(sb).unwrap_or(16),
            true,
        ),
        Hdf5Datatype::ObjectRef | Hdf5Datatype::VlenSeq { .. } | Hdf5Datatype::Unsupported => {
            return Ok(None);
        }
    };

    let mut attributes = BTreeMap::new();
    let mut dim_list_names: Option<Vec<Option<String>>> = None;
    for attr in &oh.attrs {
        if attr.name == "DIMENSION_LIST" {
            if let Some(refs) = decode_dimension_list_refs(io, sb, gcol, attr).await? {
                dim_list_names = Some(
                    refs.into_iter()
                        .map(|opt| opt.and_then(|phys| obj_addr_to_name.get(&phys).cloned()))
                        .collect(),
                );
            }
            continue;
        }
        if matches!(
            attr.name.as_str(),
            "REFERENCE_LIST" | "_Netcdf4Dimid" | "_Netcdf4Coordinates"
        ) {
            continue;
        }
        if let Some(val) = decode_attr_value(io, sb, gcol, attr).await? {
            attributes.insert(attr.name.clone(), val);
        }
    }

    if attributes
        .get("CLASS")
        .and_then(Value::as_str)
        == Some("DIMENSION_SCALE")
    {
        attributes.remove("CLASS");
        attributes.remove("NAME");
    }

    let dimension_names = dim_list_names.or_else(|| {
        attributes
            .get("_ARRAY_DIMENSIONS")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(|n| n.as_str().map(str::to_string)).collect())
    });

    let codecs = if let Some(fp_raw) = &oh.filter_pipeline_raw {
        parse_filter_pipeline(fp_raw, elem_bytes, path)?
    } else {
        Vec::new()
    };

    let (chunk_shape, backing) = match layout {
        DataLayout::Compact(bytes) => (
            shape.clone(),
            DatasetBacking::Compact {
                bytes: bytes.clone(),
                is_vlen_str,
            },
        ),
        DataLayout::Contiguous { addr } => {
            if sb.is_undef(*addr) {
                // Unallocated contiguous dataset -> treat as sparse/empty chunked
                let cshape = choose_contiguous_chunk_shape(&shape, elem_bytes);
                let chunks_per_dim: Vec<u64> = shape
                    .iter()
                    .zip(&cshape)
                    .map(|(&s, &c)| if c == 0 { 0 } else { s.div_ceil(c) })
                    .collect();
                (
                    cshape,
                    DatasetBacking::ChunkedV4Implicit {
                        phys_addr: None,
                        chunk_bytes: 0,
                        chunks_per_dim,
                        is_vlen_str,
                    },
                )
            } else {
                let cshape = choose_contiguous_chunk_shape(&shape, elem_bytes);
                (
                    cshape,
                    DatasetBacking::Contiguous {
                        phys_addr: sb.to_phys(*addr)?,
                        elem_bytes,
                        is_vlen_str,
                    },
                )
            }
        }
        DataLayout::ChunkedV1 {
            btree_addr,
            chunk_shape,
        } => (
            chunk_shape.clone(),
            DatasetBacking::ChunkedV1 {
                btree_rel: *btree_addr,
                chunk_shape: chunk_shape.clone(),
                elem_bytes,
                is_vlen_str,
            },
        ),
        DataLayout::ChunkedV4Single {
            addr,
            filtered_size,
            filter_mask,
            chunk_shape,
        } => {
            let chunk_bytes = chunk_shape
                .iter()
                .product::<u64>()
                .saturating_mul(elem_bytes as u64);
            let phys_addr = (!sb.is_undef(*addr)).then(|| sb.to_phys(*addr)).transpose()?;
            (
                chunk_shape.clone(),
                DatasetBacking::ChunkedV4Single {
                    phys_addr,
                    length: filtered_size.unwrap_or(chunk_bytes),
                    filter_mask: *filter_mask,
                    is_vlen_str,
                },
            )
        }
        DataLayout::ChunkedV4Implicit { addr, chunk_shape } => {
            let chunk_bytes = chunk_shape
                .iter()
                .product::<u64>()
                .saturating_mul(elem_bytes as u64);
            let chunks_per_dim = chunks_per_dim(&shape, chunk_shape);
            let phys_addr = (!sb.is_undef(*addr)).then(|| sb.to_phys(*addr)).transpose()?;
            (
                chunk_shape.clone(),
                DatasetBacking::ChunkedV4Implicit {
                    phys_addr,
                    chunk_bytes,
                    chunks_per_dim,
                    is_vlen_str,
                },
            )
        }
        DataLayout::ChunkedV4FixedArray {
            addr,
            page_bits,
            chunk_shape,
        } => {
            let chunk_bytes = chunk_shape
                .iter()
                .product::<u64>()
                .saturating_mul(elem_bytes as u64);
            let chunks_per_dim = chunks_per_dim(&shape, chunk_shape);
            (
                chunk_shape.clone(),
                DatasetBacking::ChunkedV4FixedArray {
                    fahd_rel: *addr,
                    page_bits: *page_bits,
                    chunk_bytes,
                    chunks_per_dim,
                    is_vlen_str,
                },
            )
        }
        DataLayout::ChunkedV4ExtensibleArray { addr, chunk_shape } => {
            let chunk_bytes = chunk_shape
                .iter()
                .product::<u64>()
                .saturating_mul(elem_bytes as u64);
            let chunks_per_dim = chunks_per_dim(&shape, chunk_shape);
            (
                chunk_shape.clone(),
                DatasetBacking::ChunkedV4ExtensibleArray {
                    eahd_rel: *addr,
                    chunk_bytes,
                    chunks_per_dim,
                    is_vlen_str,
                },
            )
        }
        DataLayout::ChunkedV4BTreeV2 { addr, chunk_shape } => {
            let chunk_bytes = chunk_shape
                .iter()
                .product::<u64>()
                .saturating_mul(elem_bytes as u64);
            (
                chunk_shape.clone(),
                DatasetBacking::ChunkedV4BTreeV2 {
                    bthd_rel: *addr,
                    chunk_bytes,
                    ndims: chunk_shape.len(),
                    is_vlen_str,
                },
            )
        }
    };

    // Reconcile HDF5 Fill Value (0x0004/0x0005) with CF `_FillValue` / `missing_value` so that:
    // - Unallocated chunks matching CF nodata resolve to `Ok(None)` (O(1) nodata hole);
    // - Implicit HDF5 `0` fill values without CF `_FillValue` stay valid `0` bytes (`sparse_fill_bytes`)
    //   and never set `ArrayMeta.fill_value = Some(0.0)` (which would mask valid `0.0` pixels as NaN!).
    let cf_nodata = crate::fill_value(attributes.get("_FillValue"))
        .or_else(|| crate::fill_value(attributes.get("missing_value")));
    let hdf5_fill_f64 = oh
        .fill_value
        .as_ref()
        .and_then(|fv| decode_scalar_sample_f64(&fv.bytes, dtype, endianness));

    let fill_value = match cf_nodata {
        Some(v) => Some(v),
        None => match hdf5_fill_f64 {
            Some(v) if v.is_nan() => Some(f64::NAN),
            _ => None,
        },
    };

    let unallocated_matches_nodata = match (cf_nodata, hdf5_fill_f64) {
        (Some(cf), Some(hf)) => (cf.is_nan() && hf.is_nan()) || cf == hf,
        (Some(cf), None) => cf == 0.0,
        (None, Some(hf)) => hf.is_nan(),
        (None, None) => false,
    };

    let sparse_fill_bytes = if !unallocated_matches_nodata && string_dtype.is_none() {
        let total_elems = chunk_shape.iter().product::<u64>();
        let total_bytes = total_elems.saturating_mul(elem_bytes as u64);
        if total_bytes <= MAX_DECODED_CHUNK_BYTES as u64 {
            let n = total_bytes as usize;
            if let Some(fv) = &oh.fill_value
                && fv.bytes.len() == elem_bytes
            {
                let mut buf = Vec::with_capacity(n);
                for _ in 0..total_elems {
                    buf.extend_from_slice(&fv.bytes);
                }
                Some(buf)
            } else {
                Some(vec![0u8; n])
            }
        } else {
            None
        }
    } else {
        None
    };

    let meta = ArrayMeta {
        version: ZarrVersion::V2,
        shape,
        chunk_shape,
        dtype,
        string_dtype,
        endianness,
        fill_value,
        codecs,
        chunk_key: ChunkKeyEncoding::V2 { separator: '.' },
        dimension_names,
        attributes,
        order_f: false,
    };

    Ok(Some(DatasetEntry {
        meta,
        backing,
        sparse_fill_bytes,
    }))
}

fn chunks_per_dim(shape: &[u64], chunk_shape: &[u64]) -> Vec<u64> {
    shape
        .iter()
        .zip(chunk_shape)
        .map(|(&s, &c)| if c == 0 { 0 } else { s.div_ceil(c) })
        .collect()
}

fn choose_contiguous_chunk_shape(shape: &[u64], elem_bytes: usize) -> Vec<u64> {
    let rank = shape.len();
    if rank == 0 {
        return Vec::new();
    }
    let eb = elem_bytes.max(1) as u64;
    if rank == 1 {
        let max_elems = (16 * 1024 * 1024 / eb).max(1);
        return vec![shape[0].min(max_elems).max(1)];
    }
    let total_bytes = shape.iter().try_fold(eb, |acc, &d| acc.checked_mul(d));
    // Small 2-D/3-D contiguous arrays (<= 4 MiB) keep unit outer dims and full spatial plane
    if rank == 2 && total_bytes.is_some_and(|b| b <= 4 * 1024 * 1024) {
        return shape.to_vec();
    }
    let width = shape[rank - 1].max(1);
    let height = shape[rank - 2].max(1);
    let row_bytes = width.saturating_mul(eb).max(1);
    let target_bytes = 2 * 1024 * 1024;
    let max_rows = (target_bytes / row_bytes).clamp(1, 512).min(height);
    // Prefer an exact divisor of `height` near `max_rows` so trailing strips match `ByteRange`
    let strip_rows = (1..=max_rows)
        .rev()
        .find(|&d| height % d == 0 && d * row_bytes <= MAX_DECODED_CHUNK_BYTES as u64)
        .unwrap_or_else(|| {
            if height * row_bytes <= 16 * 1024 * 1024 {
                height
            } else {
                max_rows
            }
        });
    let mut cshape = vec![1u64; rank];
    cshape[rank - 2] = strip_rows;
    cshape[rank - 1] = shape[rank - 1];
    cshape
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codecs::hdf5_fletcher32;
    use crate::geo::resolve_geo;
    use crate::hierarchy::MemoryStore;
    use crate::reader::read_chunk_window;
    use crate::select::select_variable;

    fn run_async<F: std::future::Future>(fut: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(fut)
    }

    // Minimal pure-Rust HDF5 builder for deterministic test fixtures covering Superblock v0 & v2,
    // v1/v2 Object Headers, B-Tree v1/v2, Fixed Array, Extensible Array, Fractal Heap, GCOL,
    // filter_mask, sparse chunks, and NetCDF-4 DIMENSION_LIST + CF attributes.
    struct Hdf5Builder {
        buf: Vec<u8>,
        gcol_addr: Option<u64>,
        gcol_items: Vec<Vec<u8>>,
    }

    impl Hdf5Builder {
        fn new(reserve_head: usize) -> Self {
            Self {
                buf: vec![0u8; reserve_head],
                gcol_addr: None,
                gcol_items: Vec::new(),
            }
        }

        fn alloc_bytes(&mut self, data: &[u8]) -> u64 {
            let off = align8(self.buf.len());
            self.buf.resize(off, 0);
            self.buf.extend_from_slice(data);
            off as u64
        }

        fn alloc_gcol_str(&mut self, s: &str) -> (u64, u32) {
            let mut bytes = s.as_bytes().to_vec();
            bytes.push(0);
            let idx = (self.gcol_items.len() + 1) as u32;
            self.gcol_items.push(bytes);
            if self.gcol_addr.is_none() {
                self.gcol_addr = Some(0); // patched at finalize
            }
            (0, idx)
        }

        fn alloc_gcol_refs(&mut self, addrs: &[u64]) -> (u64, u32) {
            let mut bytes = Vec::with_capacity(addrs.len() * 8);
            for &a in addrs {
                bytes.extend_from_slice(&a.to_le_bytes());
            }
            let idx = (self.gcol_items.len() + 1) as u32;
            self.gcol_items.push(bytes);
            (0, idx)
        }

        fn finalize_gcol(&mut self) -> u64 {
            if self.gcol_items.is_empty() {
                return u64::MAX;
            }
            let mut body = Vec::new();
            for (i, item) in self.gcol_items.iter().enumerate() {
                let idx = (i + 1) as u16;
                body.extend_from_slice(&idx.to_le_bytes());
                body.extend_from_slice(&1u16.to_le_bytes()); // refcount
                body.extend_from_slice(&0u32.to_le_bytes());
                body.extend_from_slice(&(item.len() as u64).to_le_bytes());
                body.extend_from_slice(item);
                let pad = align8(item.len()) - item.len();
                body.resize(body.len() + pad, 0);
            }
            let total_sz = 16 + body.len();
            let mut col = Vec::with_capacity(total_sz);
            col.extend_from_slice(b"GCOL");
            col.push(1);
            col.extend_from_slice(&[0u8; 3]);
            col.extend_from_slice(&(total_sz as u64).to_le_bytes());
            col.extend_from_slice(&body);
            self.alloc_bytes(&col)
        }

        fn write_superblock_v2(&mut self, sb_off: usize, root_addr: u64) {
            let eof = self.buf.len() as u64;
            let mut sb = Vec::with_capacity(48);
            sb.extend_from_slice(&HDF5_MAGIC);
            sb.push(2); // version
            sb.push(8); // size_of_offsets
            sb.push(8); // size_of_lengths
            sb.push(0); // consistency flags
            sb.extend_from_slice(&0u64.to_le_bytes()); // base_address
            sb.extend_from_slice(&u64::MAX.to_le_bytes()); // superblock ext
            sb.extend_from_slice(&eof.to_le_bytes()); // eof
            sb.extend_from_slice(&root_addr.to_le_bytes());
            sb.extend_from_slice(&0u32.to_le_bytes()); // cksum
            self.buf[sb_off..sb_off + sb.len()].copy_from_slice(&sb);
        }

        fn write_superblock_v0(&mut self, root_addr: u64) {
            let eof = self.buf.len() as u64;
            let mut sb = Vec::new();
            sb.extend_from_slice(&HDF5_MAGIC);
            sb.push(0); // version 0
            sb.push(0); // freespace ver
            sb.push(0); // root sym ver
            sb.push(0);
            sb.push(0); // shared msg ver
            sb.push(8); // size_of_offsets
            sb.push(8); // size_of_lengths
            sb.push(0);
            sb.extend_from_slice(&4u16.to_le_bytes()); // group leaf K
            sb.extend_from_slice(&16u16.to_le_bytes()); // group internal K
            sb.extend_from_slice(&0u32.to_le_bytes()); // consistency
            sb.extend_from_slice(&0u64.to_le_bytes()); // base_address
            sb.extend_from_slice(&u64::MAX.to_le_bytes()); // freespace
            sb.extend_from_slice(&eof.to_le_bytes()); // eof
            sb.extend_from_slice(&u64::MAX.to_le_bytes()); // driver
            // Root symbol table entry
            sb.extend_from_slice(&0u64.to_le_bytes()); // link name off
            sb.extend_from_slice(&root_addr.to_le_bytes());
            sb.extend_from_slice(&0u32.to_le_bytes()); // cache type
            sb.extend_from_slice(&0u32.to_le_bytes());
            sb.extend_from_slice(&[0u8; 16]);
            self.buf[0..sb.len()].copy_from_slice(&sb);
        }
    }

    fn msg_dataspace_v2(dims: &[u64]) -> Vec<u8> {
        let mut v = vec![2, dims.len() as u8, 0, if dims.is_empty() { 0 } else { 1 }];
        for &d in dims {
            v.extend_from_slice(&d.to_le_bytes());
        }
        v
    }

    fn msg_dtype_f32() -> Vec<u8> {
        let mut v = vec![0x11, 0x20, 0x1F, 0x00]; // class 1 (float), v1, LE
        v.extend_from_slice(&4u32.to_le_bytes());
        v.extend_from_slice(&[0u8; 12]);
        v
    }

    fn msg_dtype_f64() -> Vec<u8> {
        let mut v = vec![0x11, 0x20, 0x3F, 0x00];
        v.extend_from_slice(&8u32.to_le_bytes());
        v.extend_from_slice(&[0u8; 12]);
        v
    }

    fn msg_dtype_i16() -> Vec<u8> {
        let mut v = vec![0x10, 0x08, 0x00, 0x00]; // class 0 (int), signed, LE
        v.extend_from_slice(&2u32.to_le_bytes());
        v.extend_from_slice(&[0u8; 4]);
        v
    }

    fn msg_dtype_obj_ref() -> Vec<u8> {
        let mut v = vec![0x17, 0x00, 0x00, 0x00];
        v.extend_from_slice(&8u32.to_le_bytes());
        v
    }

    fn msg_dtype_vlen_str() -> Vec<u8> {
        let mut v = vec![0x19, 0x11, 0x00, 0x00]; // class 9, vlen_type=1 (str), utf8
        v.extend_from_slice(&16u32.to_le_bytes());
        v.extend_from_slice(&[0x10, 0x00, 0x00, 0x00, 1, 0, 0, 0, 0, 0, 0, 0]);
        v
    }

    fn msg_dtype_vlen_seq(base: &[u8]) -> Vec<u8> {
        let mut v = vec![0x19, 0x00, 0x00, 0x00];
        v.extend_from_slice(&16u32.to_le_bytes());
        v.extend_from_slice(base);
        v
    }

    fn msg_attr_v2(name: &str, dtype: &[u8], ds: &[u8], data: &[u8]) -> Vec<u8> {
        let mut n = name.as_bytes().to_vec();
        n.push(0);
        let mut v = vec![2, 0];
        v.extend_from_slice(&(n.len() as u16).to_le_bytes());
        v.extend_from_slice(&(dtype.len() as u16).to_le_bytes());
        v.extend_from_slice(&(ds.len() as u16).to_le_bytes());
        v.extend_from_slice(&n);
        v.extend_from_slice(dtype);
        v.extend_from_slice(ds);
        v.extend_from_slice(data);
        v
    }

    fn msg_link_hard(name: &str, addr: u64) -> Vec<u8> {
        let nb = name.as_bytes();
        let mut v = vec![1, 0x00]; // flags: hard link, 1-byte name len
        v.push(nb.len() as u8);
        v.extend_from_slice(nb);
        v.extend_from_slice(&addr.to_le_bytes());
        v
    }

    fn build_ohdr_v2(msgs: &[(u8, Vec<u8>)]) -> Vec<u8> {
        let mut body = Vec::new();
        for (ty, data) in msgs {
            body.push(*ty);
            body.extend_from_slice(&(data.len() as u16).to_le_bytes());
            body.push(0); // flags
            body.extend_from_slice(data);
        }
        let mut hdr = Vec::with_capacity(8 + body.len() + 4);
        hdr.extend_from_slice(b"OHDR");
        hdr.push(2);
        hdr.push(0x01); // 2-byte chunk0 size
        hdr.extend_from_slice(&(body.len() as u16).to_le_bytes());
        hdr.extend_from_slice(&body);
        hdr.extend_from_slice(&0u32.to_le_bytes()); // checksum
        hdr
    }

    fn build_ohdr_v1(msgs: &[(u16, Vec<u8>)]) -> Vec<u8> {
        let mut body = Vec::new();
        for (ty, data) in msgs {
            let aligned_len = align8(data.len());
            body.extend_from_slice(&ty.to_le_bytes());
            body.extend_from_slice(&(aligned_len as u16).to_le_bytes());
            body.push(0);
            body.extend_from_slice(&[0u8; 3]);
            body.extend_from_slice(data);
            body.resize(body.len() + (aligned_len - data.len()), 0);
        }
        let mut hdr = Vec::with_capacity(16 + body.len());
        hdr.push(1);
        hdr.push(0);
        hdr.extend_from_slice(&(msgs.len() as u16).to_le_bytes());
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&(body.len() as u32).to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&body);
        hdr
    }

    fn msg_filter_pipeline_v2(filters: &[(u16, &[u32])]) -> Vec<u8> {
        let mut v = vec![2, filters.len() as u8];
        for &(id, cd) in filters {
            v.extend_from_slice(&id.to_le_bytes());
            if id >= 256 {
                v.extend_from_slice(&0u16.to_le_bytes());
            }
            v.extend_from_slice(&0u16.to_le_bytes()); // flags
            v.extend_from_slice(&(cd.len() as u16).to_le_bytes());
            for &c in cd {
                v.extend_from_slice(&c.to_le_bytes());
            }
        }
        v
    }

    #[test]
    fn hdf5_v0_btree_v1_shuffle_zlib_fletcher32_filter_mask_sparse_and_nc4_dims() {
        let mut b = Hdf5Builder::new(128);

        // Coordinate arrays: lat=[20.0, 10.0], lon=[-10.0, 0.0, 10.0, 20.0] (contiguous)
        let lat_bytes: Vec<u8> = [20.0f64, 10.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let lon_bytes: Vec<u8> = [-10.0f64, 0.0, 10.0, 20.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let lat_data_addr = b.alloc_bytes(&lat_bytes);
        let lon_data_addr = b.alloc_bytes(&lon_bytes);

        let mut lat_layout = vec![3, 1];
        lat_layout.extend_from_slice(&lat_data_addr.to_le_bytes());
        lat_layout.extend_from_slice(&(lat_bytes.len() as u64).to_le_bytes());
        let mut lon_layout = vec![3, 1];
        lon_layout.extend_from_slice(&lon_data_addr.to_le_bytes());
        lon_layout.extend_from_slice(&(lon_bytes.len() as u64).to_le_bytes());

        let (_, g_lat_class) = b.alloc_gcol_str("DIMENSION_SCALE");
        let (_, g_units_k) = b.alloc_gcol_str("K");

        // Chunked 2x4 int16 dataset with 2x2 chunks -> 2 chunks: (0,0) compressed+shuffled+fletcher32,
        // (0,1) unallocated sparse chunk! Also test filter_mask != 0 on a 3rd test.
        // Raw values for chunk (0,0) = [[100, 200], [300, 400]]
        let c0_vals: [i16; 4] = [100, 200, 300, 400];
        let raw0: Vec<u8> = c0_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        // Encode: shuffle(2) -> zlib -> fletcher32
        let mut shuf0 = vec![0u8; raw0.len()];
        for i in 0..4 {
            for byte_i in 0..2 {
                shuf0[byte_i * 4 + i] = raw0[i * 2 + byte_i];
            }
        }
        let zlib0 = cogzilla_codec::compress_zlib(&shuf0).unwrap();
        let mut c0_encoded = zlib0.clone();
        c0_encoded.extend_from_slice(&hdf5_fletcher32(&zlib0).to_le_bytes());
        let c0_addr = b.alloc_bytes(&c0_encoded);

        // B-tree v1 type 1 with 1 entry (chunk (0,0)), chunk (0,1) absent = sparse _FillValue (-9999)
        let mut btree = Vec::new();
        btree.extend_from_slice(b"TREE");
        btree.push(1); // type 1 (chunks)
        btree.push(0); // level 0 (leaf)
        btree.extend_from_slice(&1u16.to_le_bytes()); // entries_used
        btree.extend_from_slice(&u64::MAX.to_le_bytes());
        btree.extend_from_slice(&u64::MAX.to_le_bytes());
        // Key 0
        btree.extend_from_slice(&(c0_encoded.len() as u32).to_le_bytes());
        btree.extend_from_slice(&0u32.to_le_bytes()); // filter_mask = 0
        btree.extend_from_slice(&0u64.to_le_bytes()); // row offset 0
        btree.extend_from_slice(&0u64.to_le_bytes()); // col offset 0
        btree.extend_from_slice(&0u64.to_le_bytes()); // trailing 0
        // Child 0
        btree.extend_from_slice(&c0_addr.to_le_bytes());
        // Trailing key 1
        btree.extend_from_slice(&[0u8; 32]);
        let btree_addr = b.alloc_bytes(&btree);

        // Patch GCOL now? Wait: DIMENSION_LIST needs lat_ohdr and lon_ohdr addresses first!
        // Build lat & lon ohdrs without GCOL-dependent attrs, or allocate GCOL after!
        // We'll build lat/lon ohdrs first so we know their addresses, then patch GCOL!
        let mut lat_ohdr_bytes = build_ohdr_v1(&[
            (0x0001, msg_dataspace_v2(&[2])),
            (0x0003, msg_dtype_f64()),
            (0x0008, lat_layout),
        ]);
        let _ = &mut lat_ohdr_bytes;
        let lat_ohdr_addr = b.alloc_bytes(&lat_ohdr_bytes);
        let lon_ohdr_addr = b.alloc_bytes(&build_ohdr_v1(&[
            (0x0001, msg_dataspace_v2(&[4])),
            (0x0003, msg_dtype_f64()),
            (0x0008, lon_layout),
        ]));

        let (_, g_dim_lat) = b.alloc_gcol_refs(&[lat_ohdr_addr]);
        let (_, g_dim_lon) = b.alloc_gcol_refs(&[lon_ohdr_addr]);
        let gcol_addr = b.finalize_gcol();

        let mk_vlen_entry = |idx: u32| -> Vec<u8> {
            let mut v = Vec::new();
            v.extend_from_slice(&1u32.to_le_bytes());
            v.extend_from_slice(&gcol_addr.to_le_bytes());
            v.extend_from_slice(&idx.to_le_bytes());
            v
        };
        let mut dim_list_data = Vec::new();
        dim_list_data.extend_from_slice(&mk_vlen_entry(g_dim_lat));
        dim_list_data.extend_from_slice(&mk_vlen_entry(g_dim_lon));

        // Chunked v3 layout for `temp`
        let mut temp_layout = vec![3, 2, 3]; // ver 3, class 2, rank=3 (ndims+1)
        temp_layout.extend_from_slice(&btree_addr.to_le_bytes());
        temp_layout.extend_from_slice(&2u32.to_le_bytes());
        temp_layout.extend_from_slice(&2u32.to_le_bytes());
        temp_layout.extend_from_slice(&2u32.to_le_bytes());

        // Fill value message 0x0005 v2: -9999i16
        let mut fv_msg = vec![2, 2, 2, 1];
        fv_msg.extend_from_slice(&2u32.to_le_bytes());
        fv_msg.extend_from_slice(&(-9999i16).to_le_bytes());

        let temp_ohdr_addr = b.alloc_bytes(&build_ohdr_v2(&[
            (0x0001, msg_dataspace_v2(&[2, 4])),
            (0x0003, msg_dtype_i16()),
            (0x0005, fv_msg),
            (0x0008, temp_layout),
            (0x000B, msg_filter_pipeline_v2(&[(2, &[2]), (1, &[6]), (3, &[])])),
            (
                0x000C,
                msg_attr_v2(
                    "DIMENSION_LIST",
                    &msg_dtype_vlen_seq(&msg_dtype_obj_ref()),
                    &msg_dataspace_v2(&[2]),
                    &dim_list_data,
                ),
            ),
            (
                0x000C,
                msg_attr_v2(
                    "_FillValue",
                    &msg_dtype_i16(),
                    &msg_dataspace_v2(&[1]), // rank-1 1-element array (must normalize to scalar!)
                    &(-9999i16).to_le_bytes(),
                ),
            ),
            (
                0x000C,
                msg_attr_v2(
                    "scale_factor",
                    &msg_dtype_f64(),
                    &msg_dataspace_v2(&[1]),
                    &0.1f64.to_le_bytes(),
                ),
            ),
            (
                0x000C,
                msg_attr_v2(
                    "add_offset",
                    &msg_dtype_f64(),
                    &msg_dataspace_v2(&[1]),
                    &273.15f64.to_le_bytes(),
                ),
            ),
            (
                0x000C,
                msg_attr_v2(
                    "units",
                    &msg_dtype_vlen_str(),
                    &msg_dataspace_v2(&[]),
                    &mk_vlen_entry(g_units_k),
                ),
            ),
            (
                0x000C,
                msg_attr_v2(
                    "CLASS",
                    &msg_dtype_vlen_str(),
                    &msg_dataspace_v2(&[]),
                    &mk_vlen_entry(g_lat_class),
                ),
            ),
        ]));

        let root_ohdr_addr = b.alloc_bytes(&build_ohdr_v2(&[
            (0x0006, msg_link_hard("lat", lat_ohdr_addr)),
            (0x0006, msg_link_hard("lon", lon_ohdr_addr)),
            (0x0006, msg_link_hard("temp", temp_ohdr_addr)),
        ]));
        b.write_superblock_v0(root_ohdr_addr);

        let mut mem = MemoryStore::new();
        mem.insert("granule.nc", b.buf);
        let h5 = run_async(Hdf5Store::open_key(mem, "granule.nc", "granule.nc")).unwrap();

        let h = h5.hierarchy();
        let grp = h.group(None).unwrap();
        assert_eq!(grp.data_variables(), vec!["temp"]);

        let sel = select_variable(h, None, None).unwrap();
        assert_eq!(
            sel.meta.dimension_names,
            Some(vec![Some("lat".into()), Some("lon".into())])
        );
        assert_eq!(sel.meta.effective_nodata(), Some(-9999.0));
        assert_eq!(sel.meta.scale_offset(), Some((0.1, 273.15)));
        assert_eq!(sel.meta.attributes.get("units").and_then(Value::as_str), Some("K"));

        let geo = run_async(resolve_geo(&h5, &grp, sel.meta)).unwrap();
        assert_eq!(geo.x_dim, "lon");
        assert_eq!(geo.y_dim, "lat");
        assert_eq!(geo.bounds, [-15.0, 5.0, 25.0, 25.0]);

        let wb = run_async(read_chunk_window(&h5, "temp", sel.meta, 0, 0, 4, 2)).unwrap();
        assert_eq!(wb.blocks.len(), 2);
        // Chunk (0,0) decoded via shuffle+zlib+fletcher32 and unscaled by scale_factor=0.1, add_offset=273.15
        let refs = wb.block_refs();
        let src = wb.as_band_source(&refs);
        assert!((src.sample_checked(0, 0) - 283.15).abs() < 1e-4);
        assert!((src.sample_checked(1, 0) - 293.15).abs() < 1e-4);
        assert!((src.sample_checked(0, 1) - 303.15).abs() < 1e-4);
        assert!((src.sample_checked(1, 1) - 313.15).abs() < 1e-4);
        // Chunk (0,1) sparse unallocated -> Ok(None) -> NaN nodata!
        assert!(wb.blocks[1].is_none());
        assert!(src.sample_checked(2, 0).is_nan());
    }

    #[test]
    fn hdf5_multilevel_btree_v1_and_btree_v2_and_strip_chunked_contiguous() {
        let mut b = Hdf5Builder::new(64);

        // 1. Multi-level B-tree v1 (depth 1: root TREE level 1 -> 2 leaf TREE level 0)
        // 2x4 f32 with 2x2 chunks -> chunk (0,0) in leaf0, chunk (0,1) in leaf1
        let c0: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let c1: Vec<u8> = [5.0f32, 6.0, 7.0, 8.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let c0_addr = b.alloc_bytes(&c0);
        let c1_addr = b.alloc_bytes(&c1);

        let mk_tree_key = |sz: u32, r: u64, c: u64| -> Vec<u8> {
            let mut k = Vec::new();
            k.extend_from_slice(&sz.to_le_bytes());
            k.extend_from_slice(&0u32.to_le_bytes());
            k.extend_from_slice(&r.to_le_bytes());
            k.extend_from_slice(&c.to_le_bytes());
            k.extend_from_slice(&0u64.to_le_bytes());
            k
        };
        let mut leaf0 = Vec::new();
        leaf0.extend_from_slice(b"TREE\x01\x00");
        leaf0.extend_from_slice(&1u16.to_le_bytes());
        leaf0.extend_from_slice(&u64::MAX.to_le_bytes());
        leaf0.extend_from_slice(&u64::MAX.to_le_bytes());
        leaf0.extend_from_slice(&mk_tree_key(16, 0, 0));
        leaf0.extend_from_slice(&c0_addr.to_le_bytes());
        leaf0.extend_from_slice(&mk_tree_key(16, 0, 2));
        let leaf0_addr = b.alloc_bytes(&leaf0);

        let mut leaf1 = Vec::new();
        leaf1.extend_from_slice(b"TREE\x01\x00");
        leaf1.extend_from_slice(&1u16.to_le_bytes());
        leaf1.extend_from_slice(&u64::MAX.to_le_bytes());
        leaf1.extend_from_slice(&u64::MAX.to_le_bytes());
        leaf1.extend_from_slice(&mk_tree_key(16, 0, 2));
        leaf1.extend_from_slice(&c1_addr.to_le_bytes());
        leaf1.extend_from_slice(&mk_tree_key(16, 0, 4));
        let leaf1_addr = b.alloc_bytes(&leaf1);

        let mut root_bt1 = Vec::new();
        root_bt1.extend_from_slice(b"TREE\x01\x01"); // level 1!
        root_bt1.extend_from_slice(&2u16.to_le_bytes());
        root_bt1.extend_from_slice(&u64::MAX.to_le_bytes());
        root_bt1.extend_from_slice(&u64::MAX.to_le_bytes());
        root_bt1.extend_from_slice(&mk_tree_key(16, 0, 0));
        root_bt1.extend_from_slice(&leaf0_addr.to_le_bytes());
        root_bt1.extend_from_slice(&mk_tree_key(16, 0, 2));
        root_bt1.extend_from_slice(&leaf1_addr.to_le_bytes());
        root_bt1.extend_from_slice(&mk_tree_key(16, 0, 4));
        let root_bt1_addr = b.alloc_bytes(&root_bt1);

        let mut l1 = vec![3, 2, 3];
        l1.extend_from_slice(&root_bt1_addr.to_le_bytes());
        l1.extend_from_slice(&2u32.to_le_bytes());
        l1.extend_from_slice(&2u32.to_le_bytes());
        l1.extend_from_slice(&4u32.to_le_bytes());

        // 2. Multi-level B-tree v2 (depth 1: BTIN -> 2 BTLF leaves) for 2x4 f32 (2x2 chunks)
        let mut b2_lf0 = Vec::new();
        b2_lf0.extend_from_slice(b"BTLF\x00\x0a"); // type 10
        b2_lf0.extend_from_slice(&c0_addr.to_le_bytes());
        b2_lf0.extend_from_slice(&0u64.to_le_bytes());
        b2_lf0.extend_from_slice(&0u64.to_le_bytes());
        b2_lf0.extend_from_slice(&0u32.to_le_bytes());
        let b2_lf0_addr = b.alloc_bytes(&b2_lf0);

        let mut b2_lf1 = Vec::new();
        b2_lf1.extend_from_slice(b"BTLF\x00\x0a");
        b2_lf1.extend_from_slice(&c1_addr.to_le_bytes());
        b2_lf1.extend_from_slice(&0u64.to_le_bytes());
        b2_lf1.extend_from_slice(&1u64.to_le_bytes());
        b2_lf1.extend_from_slice(&0u32.to_le_bytes());
        let b2_lf1_addr = b.alloc_bytes(&b2_lf1);

        // BTIN with node_size=128 (max_nrec[0] = (128-10)/24 = 4 -> 1-byte child nrec!)
        let mut b2_in = Vec::new();
        b2_in.extend_from_slice(b"BTIN\x00\x0a");
        // separator record: coord (0, 1) -> in BTIN, records are keys separating children!
        // Put dummy separator (0, 0) pointing to leaf 1? No, use (0, 1) as separator?
        // Actually if BTIN has 1 record (0, 1) -> c1_addr, child 0 is lf0 (for < (0,1)), child 1 is lf1!
        b2_in.extend_from_slice(&c1_addr.to_le_bytes());
        b2_in.extend_from_slice(&0u64.to_le_bytes());
        b2_in.extend_from_slice(&1u64.to_le_bytes());
        // Child 0: lf0, nrec=1 (1 byte)
        b2_in.extend_from_slice(&b2_lf0_addr.to_le_bytes());
        b2_in.push(1);
        // Child 1: lf1, nrec=1 (1 byte)
        b2_in.extend_from_slice(&b2_lf1_addr.to_le_bytes());
        b2_in.push(1);
        b2_in.resize(128, 0);
        let b2_in_addr = b.alloc_bytes(&b2_in);

        let mut b2_hd = Vec::new();
        b2_hd.extend_from_slice(b"BTHD\x00\x0a");
        b2_hd.extend_from_slice(&128u32.to_le_bytes()); // node_size
        b2_hd.extend_from_slice(&24u16.to_le_bytes()); // record_size
        b2_hd.extend_from_slice(&1u16.to_le_bytes()); // depth = 1!
        b2_hd.push(100);
        b2_hd.push(40);
        b2_hd.extend_from_slice(&b2_in_addr.to_le_bytes());
        b2_hd.extend_from_slice(&1u16.to_le_bytes()); // root_nrec = 1
        b2_hd.extend_from_slice(&3u64.to_le_bytes());
        b2_hd.extend_from_slice(&0u32.to_le_bytes());
        let b2_hd_addr = b.alloc_bytes(&b2_hd);

        let mut l2 = vec![4, 2, 0, 2, 1, 2, 2, 5];
        l2.extend_from_slice(&128u32.to_le_bytes());
        l2.push(100);
        l2.push(40);
        l2.extend_from_slice(&b2_hd_addr.to_le_bytes());

        let o1 = b.alloc_bytes(&build_ohdr_v2(&[
            (0x0001, msg_dataspace_v2(&[2, 4])),
            (0x0003, msg_dtype_f32()),
            (0x0008, l1),
        ]));
        let o2 = b.alloc_bytes(&build_ohdr_v2(&[
            (0x0001, msg_dataspace_v2(&[2, 4])),
            (0x0003, msg_dtype_f32()),
            (0x0008, l2),
        ]));
        let root_ohdr = b.alloc_bytes(&build_ohdr_v2(&[
            (0x0006, msg_link_hard("bt1", o1)),
            (0x0006, msg_link_hard("bt2", o2)),
        ]));
        b.write_superblock_v2(0, root_ohdr);

        let mut mem = MemoryStore::new();
        mem.insert("deep.h5", b.buf);
        let h5 = run_async(Hdf5Store::open_key(mem, "deep.h5", "deep.h5")).unwrap();

        for name in ["bt1", "bt2"] {
            let meta = h5.hierarchy().array(name).unwrap();
            let wb = run_async(read_chunk_window(&h5, name, meta, 0, 0, 4, 2)).unwrap();
            let refs = wb.block_refs();
            let src = wb.as_band_source(&refs);
            assert_eq!(src.sample_checked(0, 0), 1.0, "{name}");
            assert_eq!(src.sample_checked(2, 0), 5.0, "{name}");
            assert_eq!(src.sample_checked(3, 1), 8.0, "{name}");
        }
    }

    #[test]
    fn hdf5_v2_fixed_array_btree_v2_filter_mask_and_implicit_zero_fill() {
        let mut b = Hdf5Builder::new(512 + 64); // 512-byte user block!

        // Two 2x2 f32 chunks in a 2x4 array:
        // chunk (0,0): filter_mask = 0 (zlib compressed)
        // chunk (0,1): filter_mask = 0b01 (zlib bypassed -> raw uncompressed!)
        let c0_vals: [f32; 4] = [0.0, 2.0, 3.0, 4.0];
        let c1_vals: [f32; 4] = [5.0, 6.0, 7.0, 8.0];
        let raw0: Vec<u8> = c0_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let comp0 = cogzilla_codec::compress_zlib(&raw0).unwrap();
        let raw1: Vec<u8> = c1_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

        let c0_addr = b.alloc_bytes(&comp0);
        let c1_addr = b.alloc_bytes(&raw1);

        // Fixed Array (Client ID 1 = filtered): 2 entries, entry_sz = 8 (addr) + 4 (chunk_size) + 4 (filter_mask) = 16
        let mut fadb = Vec::new();
        fadb.extend_from_slice(b"FADB");
        fadb.push(0); // ver
        fadb.push(1); // client_id = filtered
        fadb.extend_from_slice(&0u64.to_le_bytes()); // header addr (ignored)
        // entry 0
        fadb.extend_from_slice(&c0_addr.to_le_bytes());
        fadb.extend_from_slice(&(comp0.len() as u32).to_le_bytes());
        fadb.extend_from_slice(&0u32.to_le_bytes()); // filter_mask = 0
        // entry 1
        fadb.extend_from_slice(&c1_addr.to_le_bytes());
        fadb.extend_from_slice(&(raw1.len() as u32).to_le_bytes());
        fadb.extend_from_slice(&1u32.to_le_bytes()); // filter_mask = 1 (zlib bypassed!)
        fadb.extend_from_slice(&0u32.to_le_bytes()); // cksum
        let fadb_addr = b.alloc_bytes(&fadb);

        let mut fahd = Vec::new();
        fahd.extend_from_slice(b"FAHD");
        fahd.push(0);
        fahd.push(1); // client_id = filtered
        fahd.push(16); // entry_sz
        fahd.push(4); // page_bits = 4 (16 entries/page -> non-paged)
        fahd.extend_from_slice(&2u64.to_le_bytes()); // max_entries
        fahd.extend_from_slice(&fadb_addr.to_le_bytes());
        fahd.extend_from_slice(&0u32.to_le_bytes());
        let fahd_addr = b.alloc_bytes(&fahd);

        // Layout v4 Fixed Array for `fa_var`
        let mut fa_layout = vec![4, 2, 0, 2, 1]; // v4, chunked, flags=0, ndims=2, dim_enc_len=1
        fa_layout.push(2);
        fa_layout.push(2);
        fa_layout.push(3); // indexing = Fixed Array
        fa_layout.push(4); // page_bits
        fa_layout.extend_from_slice(&fahd_addr.to_le_bytes());

        // B-Tree v2 (Type 10 = non-filtered) for a 2x4 array where chunk (0,0) is present and chunk (0,1)
        // is sparse/unallocated with NO _FillValue attribute -> must return valid 0.0, NOT NaN!
        let bt_c0_addr = b.alloc_bytes(&raw0);
        let mut btlf = Vec::new();
        btlf.extend_from_slice(b"BTLF");
        btlf.push(0);
        btlf.push(10); // type 10
        btlf.extend_from_slice(&bt_c0_addr.to_le_bytes());
        btlf.extend_from_slice(&0u64.to_le_bytes()); // coord[0] = 0
        btlf.extend_from_slice(&0u64.to_le_bytes()); // coord[1] = 0
        btlf.extend_from_slice(&0u32.to_le_bytes());
        let btlf_addr = b.alloc_bytes(&btlf);

        let mut bthd = Vec::new();
        bthd.extend_from_slice(b"BTHD");
        bthd.push(0);
        bthd.push(10); // type 10
        bthd.extend_from_slice(&512u32.to_le_bytes()); // node_size
        bthd.extend_from_slice(&24u16.to_le_bytes()); // record_size = 8 + 16
        bthd.extend_from_slice(&0u16.to_le_bytes()); // depth = 0
        bthd.push(100);
        bthd.push(40);
        bthd.extend_from_slice(&btlf_addr.to_le_bytes());
        bthd.extend_from_slice(&1u16.to_le_bytes()); // root_nrec = 1
        bthd.extend_from_slice(&1u64.to_le_bytes()); // total_nrec = 1
        bthd.extend_from_slice(&0u32.to_le_bytes());
        let bthd_addr = b.alloc_bytes(&bthd);

        let mut bt_layout = vec![4, 2, 0, 2, 1, 2, 2, 5]; // indexing = B-tree v2
        bt_layout.extend_from_slice(&512u32.to_le_bytes());
        bt_layout.push(100);
        bt_layout.push(40);
        bt_layout.extend_from_slice(&bthd_addr.to_le_bytes());

        let fa_ohdr = b.alloc_bytes(&build_ohdr_v2(&[
            (0x0001, msg_dataspace_v2(&[2, 4])),
            (0x0003, msg_dtype_f32()),
            (0x0008, fa_layout),
            (0x000B, msg_filter_pipeline_v2(&[(1, &[6])])),
        ]));
        let bt_ohdr = b.alloc_bytes(&build_ohdr_v2(&[
            (0x0001, msg_dataspace_v2(&[2, 4])),
            (0x0003, msg_dtype_f32()),
            (0x0008, bt_layout),
        ]));
        let root_ohdr = b.alloc_bytes(&build_ohdr_v2(&[
            (0x0006, msg_link_hard("fa_var", fa_ohdr)),
            (0x0006, msg_link_hard("bt_var", bt_ohdr)),
        ]));
        b.write_superblock_v2(512, root_ohdr);

        let mut mem = MemoryStore::new();
        mem.insert("file.h5", b.buf);
        let h5 = run_async(Hdf5Store::open_key(mem, "file.h5", "file.h5")).unwrap();

        // 1. Fixed array with mixed filter_mask (0 vs 1)
        let fa_meta = h5.hierarchy().array("fa_var").unwrap();
        let wb_fa = run_async(read_chunk_window(&h5, "fa_var", fa_meta, 0, 0, 4, 2)).unwrap();
        let refs_fa = wb_fa.block_refs();
        let src_fa = wb_fa.as_band_source(&refs_fa);
        assert_eq!(src_fa.sample_checked(0, 0), 0.0);
        assert_eq!(src_fa.sample_checked(2, 0), 5.0);
        assert_eq!(src_fa.sample_checked(3, 1), 8.0);

        // 2. B-Tree v2 with sparse unallocated chunk & NO _FillValue -> valid 0.0 (not NaN!)
        let bt_meta = h5.hierarchy().array("bt_var").unwrap();
        assert_eq!(bt_meta.effective_nodata(), None);
        let wb_bt = run_async(read_chunk_window(&h5, "bt_var", bt_meta, 0, 0, 4, 2)).unwrap();
        let refs_bt = wb_bt.block_refs();
        let src_bt = wb_bt.as_band_source(&refs_bt);
        assert_eq!(src_bt.sample_checked(0, 0), 0.0); // real 0.0 preserved!
        assert_eq!(src_bt.sample_checked(2, 0), 0.0); // sparse default 0.0 preserved!
    }

    #[test]
    fn netcdf3_and_szip_filters_and_cycle_attacks_are_rejected_cleanly() {
        // 1. NetCDF-3 classic/64-bit/CDF-5 -> UnsupportedOperation (maps to 501)
        for magic in [b"CDF\x01".as_slice(), b"CDF\x02", b"CDF\x05"] {
            let mut mem = MemoryStore::new();
            mem.insert("legacy.nc", magic.to_vec());
            let err = match run_async(Hdf5Store::open_key(mem, "legacy.nc", "legacy.nc")) {
                Ok(_) => panic!("expected NetCDF-3 error"),
                Err(e) => e,
            };
            assert!(
                matches!(err, ZarrError::UnsupportedOperation { ref detail } if detail.contains("NetCDF-3")),
                "{err}"
            );
        }

        // 2. SZIP (filter id 4) -> UnsupportedCodec (maps to 501)
        let mut b = Hdf5Builder::new(64);
        let ds_ohdr = b.alloc_bytes(&build_ohdr_v2(&[
            (0x0001, msg_dataspace_v2(&[4, 4])),
            (0x0003, msg_dtype_f32()),
            (0x0008, vec![4, 2, 0, 2, 1, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0]),
            (0x000B, msg_filter_pipeline_v2(&[(4, &[32, 8])])),
        ]));
        let root_ohdr = b.alloc_bytes(&build_ohdr_v2(&[(0x0006, msg_link_hard("sz", ds_ohdr))]));
        b.write_superblock_v2(0, root_ohdr);
        let mut mem = MemoryStore::new();
        mem.insert("szip.h5", b.buf);
        let err = match run_async(Hdf5Store::open_key(mem, "szip.h5", "szip.h5")) {
            Ok(_) => panic!("expected SZIP UnsupportedCodec"),
            Err(e) => e,
        };
        assert!(
            matches!(err, ZarrError::UnsupportedCodec { ref codec, .. } if codec.contains("szip")),
            "{err}"
        );

        // 3. Hostile object header cycle -> clean BadField error, no infinite loop
        let mut cyc = Hdf5Builder::new(64);
        let group_ohdr = build_ohdr_v2(&[(0x0006, msg_link_hard("self_loop", 0))]);
        let actual_addr = cyc.alloc_bytes(&group_ohdr);
        let patched = build_ohdr_v2(&[(0x0006, msg_link_hard("self_loop", actual_addr))]);
        let len = patched.len();
        cyc.buf[actual_addr as usize..actual_addr as usize + len].copy_from_slice(&patched);
        cyc.write_superblock_v2(0, actual_addr);
        let mut mem_cyc = MemoryStore::new();
        mem_cyc.insert("cycle.h5", cyc.buf);
        let err_cyc = match run_async(Hdf5Store::open_key(mem_cyc, "cycle.h5", "cycle.h5")) {
            Ok(_) => panic!("expected cycle rejection"),
            Err(e) => e,
        };
        assert!(matches!(err_cyc, ZarrError::BadField { .. }), "{err_cyc}");
    }

    #[test]
    fn hdf5_v1_groups_v2_fractal_heap_extensible_array_contiguous_compact_and_nc_string() {
        use crate::geo::read_coord_1d_values;
        use crate::CoordValues;

        let mut b = Hdf5Builder::new(64);

        // 1. Compact 1-D NC_STRING coordinate array: ["hist", "ssp245"]
        let (_, g_s0) = b.alloc_gcol_str("hist");
        let (_, g_s1) = b.alloc_gcol_str("ssp245");

        // 2. Contiguous 4x4 f32 raster
        let contig_vals: Vec<f32> = (0..16).map(|i| i as f32 * 2.5).collect();
        let contig_bytes: Vec<u8> = contig_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let contig_addr = b.alloc_bytes(&contig_bytes);
        let mut contig_layout = vec![4, 1];
        contig_layout.extend_from_slice(&contig_addr.to_le_bytes());
        contig_layout.extend_from_slice(&(contig_bytes.len() as u64).to_le_bytes());

        // 3. Extensible Array (client_id=0, non-filtered) 2x2 f32 with 1x2 chunks -> 2 chunks in EAIB direct elems
        let ea_c0: Vec<u8> = [11.0f32, 12.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let ea_c1: Vec<u8> = [13.0f32, 14.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let ea_c0_addr = b.alloc_bytes(&ea_c0);
        let ea_c1_addr = b.alloc_bytes(&ea_c1);

        let mut eaib = Vec::new();
        eaib.extend_from_slice(b"EAIB");
        eaib.push(0);
        eaib.push(0); // client_id = 0
        eaib.extend_from_slice(&0u64.to_le_bytes());
        // 4 direct elements (idx_blk_elmts = 4)
        eaib.extend_from_slice(&ea_c0_addr.to_le_bytes());
        eaib.extend_from_slice(&ea_c1_addr.to_le_bytes());
        eaib.extend_from_slice(&u64::MAX.to_le_bytes());
        eaib.extend_from_slice(&u64::MAX.to_le_bytes());
        eaib.extend_from_slice(&[0u8; 4]); // cksum
        let eaib_addr = b.alloc_bytes(&eaib);

        let mut eahd = Vec::new();
        eahd.extend_from_slice(b"EAHD");
        eahd.push(0);
        eahd.push(0); // client_id = 0
        eahd.push(8); // elem_sz = 8
        eahd.push(2); // max_nelmts_bits = 2 (max 4 elements -> nsblk_addrs = 0)
        eahd.push(4); // idx_blk_elmts = 4
        eahd.push(4); // dblk_min_elmts = 4
        eahd.push(1); // sblk_min_dptrs = 1 (ndblk_addrs = 0)
        eahd.push(4); // dblk_page_max_elmts_bits
        eahd.extend_from_slice(&[0u8; 48]); // 6 * 8 stats
        eahd.extend_from_slice(&eaib_addr.to_le_bytes());
        eahd.extend_from_slice(&0u32.to_le_bytes());
        let eahd_addr = b.alloc_bytes(&eahd);

        let mut ea_layout = vec![4, 2, 0, 2, 1, 1, 2, 4]; // v4 chunked, EA indexing (4)
        ea_layout.extend_from_slice(&[2, 4, 4, 1, 4]);
        ea_layout.extend_from_slice(&eahd_addr.to_le_bytes());

        // 4. Fractal Heap (Managed + Tiny IDs) + B-Tree v2 (type 8 dense attr & type 5 dense link)
        // Build a Tiny Attribute Message (`long_name` -> `"SST"`) inside a 16-byte heap ID (max 15 bytes? Wait: attr msg is >16 bytes, so Managed for attr, Tiny for short link? No, link msg for `"a"` is 1+1+1+1+8 = 12 bytes -> fits in Tiny ID!)
        let mut fhdb = vec![0u8; 256];
        fhdb[0..4].copy_from_slice(b"FHDB");
        fhdb[4] = 0;
        // Write a v2 Attribute Message for `units = "C"` at offset 32 inside FHDB!
        let attr_msg = msg_attr_v2(
            "units",
            &msg_dtype_vlen_str(),
            &msg_dataspace_v2(&[]),
            &{
                let gcol_placeholder_off = 0usize;
                let _ = gcol_placeholder_off;
                vec![0u8; 16] // patched below once gcol_addr known
            },
        );
        let (_, g_c) = b.alloc_gcol_str("C");
        let gcol_addr = b.finalize_gcol();

        let mk_vlen = |idx: u32| -> Vec<u8> {
            let mut v = Vec::new();
            v.extend_from_slice(&1u32.to_le_bytes());
            v.extend_from_slice(&gcol_addr.to_le_bytes());
            v.extend_from_slice(&idx.to_le_bytes());
            v
        };
        let mut compact_sc = vec![4, 0];
        let mut sc_payload = Vec::new();
        sc_payload.extend_from_slice(&mk_vlen(g_s0));
        sc_payload.extend_from_slice(&mk_vlen(g_s1));
        compact_sc.extend_from_slice(&(sc_payload.len() as u16).to_le_bytes());
        compact_sc.extend_from_slice(&sc_payload);

        let scen_ohdr = b.alloc_bytes(&build_ohdr_v2(&[
            (0x0001, msg_dataspace_v2(&[2])),
            (0x0003, msg_dtype_vlen_str()),
            (0x0008, compact_sc),
        ]));

        // Finalize FHDB with real gcol_addr inside `units` attr at offset 32
        let real_attr = msg_attr_v2("units", &msg_dtype_vlen_str(), &msg_dataspace_v2(&[]), &mk_vlen(g_c));
        let _ = attr_msg;
        fhdb[32..32 + real_attr.len()].copy_from_slice(&real_attr);
        let fhdb_addr = b.alloc_bytes(&fhdb);

        let mut frhp = Vec::new();
        frhp.extend_from_slice(b"FRHP");
        frhp.push(0);
        frhp.extend_from_slice(&8u16.to_le_bytes()); // heap_id_len = 8
        frhp.extend_from_slice(&0u16.to_le_bytes()); // io_filter_len
        frhp.push(0); // flags
        frhp.extend_from_slice(&65535u32.to_le_bytes()); // max_man_size (2 bytes len)
        frhp.extend_from_slice(&0u64.to_le_bytes()); // next huge id
        frhp.extend_from_slice(&u64::MAX.to_le_bytes()); // huge btree
        frhp.extend_from_slice(&[0u8; 8 * 8]); // 8 L fields (free, freespace_addr, ...)
        // Wait: 10*L + 2*O! Let's write exact 14 + 10*8 + 2*8 = 110 bytes before doubling table:
        frhp.truncate(14);
        frhp.extend_from_slice(&0u64.to_le_bytes()); // next huge id (L)
        frhp.extend_from_slice(&u64::MAX.to_le_bytes()); // huge btree (O)
        frhp.extend_from_slice(&0u64.to_le_bytes()); // free space (L)
        frhp.extend_from_slice(&u64::MAX.to_le_bytes()); // free space mgr (O)
        for _ in 0..8 {
            frhp.extend_from_slice(&0u64.to_le_bytes()); // 8 L fields
        }
        // Doubling table
        frhp.extend_from_slice(&2u16.to_le_bytes()); // table_width = 2
        frhp.extend_from_slice(&256u64.to_le_bytes()); // starting_block_size = 256
        frhp.extend_from_slice(&4096u64.to_le_bytes()); // max_direct_block_size
        frhp.extend_from_slice(&32u16.to_le_bytes()); // max_heap_size_bits = 32 (4-byte offset)
        frhp.extend_from_slice(&1u16.to_le_bytes());
        frhp.extend_from_slice(&fhdb_addr.to_le_bytes()); // root_block_addr = FHDB
        frhp.extend_from_slice(&0u16.to_le_bytes()); // current_nrows_root = 0 (direct root!)
        frhp.extend_from_slice(&0u32.to_le_bytes());
        let frhp_addr = b.alloc_bytes(&frhp);

        // B-tree v2 type 8 pointing to Managed Heap ID (offset=32, len=real_attr.len())
        let mut bt8_lf = Vec::new();
        bt8_lf.extend_from_slice(b"BTLF");
        bt8_lf.push(0);
        bt8_lf.push(8);
        // 8-byte heap ID: [0x00, off(4 LE), len(2 LE), 0]
        bt8_lf.push(0x00);
        bt8_lf.extend_from_slice(&32u32.to_le_bytes());
        bt8_lf.extend_from_slice(&(real_attr.len() as u16).to_le_bytes());
        bt8_lf.push(0);
        bt8_lf.push(0); // msg_flags
        bt8_lf.extend_from_slice(&0u32.to_le_bytes()); // creation_order
        bt8_lf.extend_from_slice(&0u32.to_le_bytes()); // hash
        bt8_lf.extend_from_slice(&0u32.to_le_bytes()); // cksum
        let bt8_lf_addr = b.alloc_bytes(&bt8_lf);

        let mut bt8_hd = Vec::new();
        bt8_hd.extend_from_slice(b"BTHD");
        bt8_hd.push(0);
        bt8_hd.push(8);
        bt8_hd.extend_from_slice(&512u32.to_le_bytes());
        bt8_hd.extend_from_slice(&17u16.to_le_bytes()); // 8 + 9
        bt8_hd.extend_from_slice(&0u16.to_le_bytes());
        bt8_hd.push(100);
        bt8_hd.push(40);
        bt8_hd.extend_from_slice(&bt8_lf_addr.to_le_bytes());
        bt8_hd.extend_from_slice(&1u16.to_le_bytes());
        bt8_hd.extend_from_slice(&1u64.to_le_bytes());
        bt8_hd.extend_from_slice(&0u32.to_le_bytes());
        let bt8_hd_addr = b.alloc_bytes(&bt8_hd);

        let mut attr_info_msg = vec![0, 0];
        attr_info_msg.extend_from_slice(&frhp_addr.to_le_bytes());
        attr_info_msg.extend_from_slice(&bt8_hd_addr.to_le_bytes());

        let contig_ohdr = b.alloc_bytes(&build_ohdr_v2(&[
            (0x0001, msg_dataspace_v2(&[4, 4])),
            (0x0003, msg_dtype_f32()),
            (0x0008, contig_layout),
            (0x0015, attr_info_msg),
        ]));
        let ea_ohdr = b.alloc_bytes(&build_ohdr_v2(&[
            (0x0001, msg_dataspace_v2(&[2, 2])),
            (0x0003, msg_dtype_f32()),
            (0x0008, ea_layout),
        ]));

        // 5. v2 group using Fractal Heap Tiny ID for link `"s"` -> scen_ohdr
        let tiny_link = msg_link_hard("s", scen_ohdr); // 1 + 1 + 1 + 1 + 8 = 12 bytes (fits in 15-byte tiny ID!)
        assert!(tiny_link.len() <= 15);
        let mut bt5_lf = Vec::new();
        bt5_lf.extend_from_slice(b"BTLF");
        bt5_lf.push(0);
        bt5_lf.push(5);
        bt5_lf.extend_from_slice(&0u32.to_le_bytes()); // hash
        bt5_lf.push(0x20 | ((tiny_link.len() as u8) - 1)); // id_type=2 (Tiny), len-1
        bt5_lf.extend_from_slice(&tiny_link);
        bt5_lf.resize(bt5_lf.len() + (15 - tiny_link.len()), 0);
        bt5_lf.extend_from_slice(&0u32.to_le_bytes());
        let bt5_lf_addr = b.alloc_bytes(&bt5_lf);

        let mut bt5_hd = Vec::new();
        bt5_hd.extend_from_slice(b"BTHD");
        bt5_hd.push(0);
        bt5_hd.push(5);
        bt5_hd.extend_from_slice(&512u32.to_le_bytes());
        bt5_hd.extend_from_slice(&20u16.to_le_bytes()); // 4 + 16
        bt5_hd.extend_from_slice(&0u16.to_le_bytes());
        bt5_hd.push(100);
        bt5_hd.push(40);
        bt5_hd.extend_from_slice(&bt5_lf_addr.to_le_bytes());
        bt5_hd.extend_from_slice(&1u16.to_le_bytes());
        bt5_hd.extend_from_slice(&1u64.to_le_bytes());
        bt5_hd.extend_from_slice(&0u32.to_le_bytes());
        let bt5_hd_addr = b.alloc_bytes(&bt5_hd);

        let mut link_info_msg = vec![0, 0];
        link_info_msg.extend_from_slice(&frhp_addr.to_le_bytes());
        link_info_msg.extend_from_slice(&bt5_hd_addr.to_le_bytes());

        // 6. v1 subgroup `grp1` via Symbol Table (0x0011) + TREE type 0 + SNOD + HEAP
        let mut lheap_data = Vec::new();
        lheap_data.extend_from_slice(b"ea\0");
        let lheap_data_addr = b.alloc_bytes(&lheap_data);
        let mut lheap = Vec::new();
        lheap.extend_from_slice(b"HEAP");
        lheap.push(0);
        lheap.extend_from_slice(&[0u8; 3]);
        lheap.extend_from_slice(&(lheap_data.len() as u64).to_le_bytes());
        lheap.extend_from_slice(&0u64.to_le_bytes());
        lheap.extend_from_slice(&lheap_data_addr.to_le_bytes());
        let lheap_addr = b.alloc_bytes(&lheap);

        let mut snod = Vec::new();
        snod.extend_from_slice(b"SNOD");
        snod.push(1);
        snod.push(0);
        snod.extend_from_slice(&1u16.to_le_bytes());
        snod.extend_from_slice(&0u64.to_le_bytes()); // name_off = 0 ("ea")
        snod.extend_from_slice(&ea_ohdr.to_le_bytes());
        snod.extend_from_slice(&0u32.to_le_bytes());
        snod.extend_from_slice(&0u32.to_le_bytes());
        snod.extend_from_slice(&[0u8; 16]);
        let snod_addr = b.alloc_bytes(&snod);

        let mut bt0 = Vec::new();
        bt0.extend_from_slice(b"TREE");
        bt0.push(0);
        bt0.push(0);
        bt0.extend_from_slice(&1u16.to_le_bytes());
        bt0.extend_from_slice(&u64::MAX.to_le_bytes());
        bt0.extend_from_slice(&u64::MAX.to_le_bytes());
        bt0.extend_from_slice(&0u64.to_le_bytes()); // key 0
        bt0.extend_from_slice(&snod_addr.to_le_bytes());
        bt0.extend_from_slice(&3u64.to_le_bytes()); // trailing key
        let bt0_addr = b.alloc_bytes(&bt0);

        let mut sym_msg = Vec::new();
        sym_msg.extend_from_slice(&bt0_addr.to_le_bytes());
        sym_msg.extend_from_slice(&lheap_addr.to_le_bytes());
        let grp1_ohdr = b.alloc_bytes(&build_ohdr_v1(&[(0x0011, sym_msg)]));

        let root_ohdr = b.alloc_bytes(&build_ohdr_v2(&[
            (0x0002, link_info_msg),
            (0x0006, msg_link_hard("contig", contig_ohdr)),
            (0x0006, msg_link_hard("grp1", grp1_ohdr)),
        ]));
        b.write_superblock_v2(0, root_ohdr);

        let mut mem = MemoryStore::new();
        mem.insert("combo.h5", b.buf);
        let h5 = run_async(Hdf5Store::open_key(mem, "combo.h5", "combo.h5")).unwrap();

        // Check dense attr on contig
        let cm = h5.hierarchy().array("contig").unwrap();
        assert_eq!(cm.attributes.get("units").and_then(Value::as_str), Some("C"));
        let wb_c = run_async(read_chunk_window(&h5, "contig", cm, 0, 0, 4, 4)).unwrap();
        let refs_c = wb_c.block_refs();
        assert_eq!(wb_c.as_band_source(&refs_c).sample_checked(3, 3), 15.0 * 2.5);

        // Check Tiny ID link -> Compact NC_STRING 1-D coordinate array!
        let sm = h5.hierarchy().array("s").unwrap();
        assert_eq!(
            run_async(read_coord_1d_values(&h5, "s", sm)).unwrap(),
            CoordValues::String(vec!["hist".into(), "ssp245".into()])
        );

        // Check v1 group `grp1` -> Extensible Array `ea`!
        let em = h5.hierarchy().array("grp1/ea").unwrap();
        let wb_e = run_async(read_chunk_window(&h5, "grp1/ea", em, 0, 0, 2, 2)).unwrap();
        let refs_e = wb_e.block_refs();
        let src_e = wb_e.as_band_source(&refs_e);
        assert_eq!(src_e.sample_checked(0, 0), 11.0);
        assert_eq!(src_e.sample_checked(1, 0), 12.0);
        assert_eq!(src_e.sample_checked(0, 1), 13.0);
        assert_eq!(src_e.sample_checked(1, 1), 14.0);
    }
}
