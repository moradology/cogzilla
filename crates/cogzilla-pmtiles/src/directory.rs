//! PMTiles v3 varint-encoded directory parser, binary lookup, and bounded decompression.

use crate::PmTilesError;
use crate::header::Compression;

/// Hard cap on decompressed directory payload size (16 MiB).
pub const MAX_DECOMPRESSED_DIR_BYTES: usize = 16 * 1024 * 1024;
/// Hard cap on entries in a single PMTiles v3 directory.
pub const MAX_DIR_ENTRIES: usize = 1_000_000;
/// Maximum allowed recursion depth across leaf directories (`root -> leaf`).
pub const MAX_LEAF_DEPTH: usize = 4;

/// A single entry in a PMTiles v3 root or leaf directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirEntry {
    pub tile_id: u64,
    /// Relative byte offset (`leaf_dirs_offset` if `run_length == 0`, else `tile_data_offset`).
    pub offset: u64,
    pub length: u64,
    /// `0` denotes a leaf directory pointer; `>= 1` denotes a run of identical tiles.
    pub run_length: u64,
}

/// Internal row view shared by [`DirEntry`] (32 B) and streaming [`DirRun`] (24 B) encoders.
pub(crate) trait DirRow {
    fn tile_id(&self) -> u64;
    fn offset(&self) -> u64;
    fn length(&self) -> u64;
    fn run_length(&self) -> u64;
}

impl DirRow for DirEntry {
    #[inline]
    fn tile_id(&self) -> u64 {
        self.tile_id
    }
    #[inline]
    fn offset(&self) -> u64 {
        self.offset
    }
    #[inline]
    fn length(&self) -> u64 {
        self.length
    }
    #[inline]
    fn run_length(&self) -> u64 {
        self.run_length
    }
}

/// Result of looking up `tile_id` inside one directory table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirLookup {
    Tile { offset: u64, length: u64 },
    Leaf { offset: u64, length: u64 },
    Missing,
}

#[inline]
fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64, PmTilesError> {
    let mut out = 0u64;
    let mut shift = 0u32;
    for step in 0..10 {
        let Some(&b) = buf.get(*pos) else {
            return Err(PmTilesError::InvalidDirectory(
                "truncated varint in PMTiles directory".into(),
            ));
        };
        *pos += 1;
        if step == 9 && b > 1 {
            return Err(PmTilesError::InvalidDirectory(
                "varint overflow (> 64 bits) in PMTiles directory".into(),
            ));
        }
        out |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
    }
    Err(PmTilesError::InvalidDirectory(
        "unterminated varint in PMTiles directory".into(),
    ))
}

#[inline]
pub(crate) fn write_varint(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Decompress a PMTiles internal section (root directory, leaf directory, or JSON metadata) or
/// tile payload with a strict decoded byte cap `max_out_bytes`.
pub fn decompress_pmtiles_bytes(
    src: &[u8],
    compression: Compression,
    max_out_bytes: usize,
) -> Result<Vec<u8>, PmTilesError> {
    match compression {
        Compression::None => {
            if src.len() > max_out_bytes {
                return Err(PmTilesError::SizeCapExceeded {
                    limit: max_out_bytes,
                    actual: src.len(),
                });
            }
            Ok(src.to_vec())
        }
        Compression::Gzip => cogzilla_codec::decompress_gzip_limited(src, max_out_bytes)
            .map_err(PmTilesError::Decompress),
        Compression::Brotli => cogzilla_codec::decompress_brotli_limited(src, max_out_bytes)
            .map_err(PmTilesError::Decompress),
        Compression::Zstd => cogzilla_codec::decompress_zstd_limited(src, max_out_bytes)
            .map_err(|e| PmTilesError::Decompress(e.to_string())),
        Compression::Unknown | Compression::Other(_) => {
            Err(PmTilesError::UnsupportedCompression(compression))
        }
    }
}

/// Compress a PMTiles payload using `compression`.
pub fn compress_pmtiles_bytes(
    src: &[u8],
    compression: Compression,
) -> Result<Vec<u8>, PmTilesError> {
    match compression {
        Compression::None => Ok(src.to_vec()),
        Compression::Gzip => {
            cogzilla_codec::compress_gzip(src).map_err(PmTilesError::Decompress)
        }
        Compression::Brotli => {
            cogzilla_codec::compress_brotli(src).map_err(PmTilesError::Decompress)
        }
        Compression::Zstd => {
            cogzilla_codec::compress_zstd(src, 3).map_err(PmTilesError::Decompress)
        }
        Compression::Unknown | Compression::Other(_) => {
            Err(PmTilesError::UnsupportedCompression(compression))
        }
    }
}

/// Decompress and decode a PMTiles v3 directory payload.
pub fn parse_directory(
    compressed: &[u8],
    compression: Compression,
) -> Result<Vec<DirEntry>, PmTilesError> {
    let raw = decompress_pmtiles_bytes(compressed, compression, MAX_DECOMPRESSED_DIR_BYTES)?;
    parse_uncompressed_directory(&raw)
}

/// Decode an already-decompressed PMTiles v3 directory buffer.
pub fn parse_uncompressed_directory(raw: &[u8]) -> Result<Vec<DirEntry>, PmTilesError> {
    let mut pos = 0usize;
    let count_u64 = read_varint(raw, &mut pos)?;
    let count = usize::try_from(count_u64).map_err(|_| {
        PmTilesError::InvalidDirectory(format!("directory entry count {count_u64} overflows usize"))
    })?;
    if count > MAX_DIR_ENTRIES {
        return Err(PmTilesError::SizeCapExceeded {
            limit: MAX_DIR_ENTRIES,
            actual: count,
        });
    }
    // Each entry requires at least 4 bytes across the 4 arrays (tile_id, run_length, length, offset).
    if count.saturating_mul(4) > raw.len().saturating_sub(pos) {
        return Err(PmTilesError::InvalidDirectory(format!(
            "directory declares {count} entries in {} remaining bytes",
            raw.len().saturating_sub(pos)
        )));
    }

    let mut entries = Vec::with_capacity(count);
    let mut last_id = 0u64;
    for _ in 0..count {
        let delta = read_varint(raw, &mut pos)?;
        last_id = last_id.checked_add(delta).ok_or_else(|| {
            PmTilesError::InvalidDirectory("tile_id delta overflow in PMTiles directory".into())
        })?;
        entries.push(DirEntry {
            tile_id: last_id,
            offset: 0,
            length: 0,
            run_length: 0,
        });
    }
    for e in &mut entries {
        e.run_length = read_varint(raw, &mut pos)?;
    }
    for e in &mut entries {
        e.length = read_varint(raw, &mut pos)?;
    }
    for i in 0..count {
        let tmp = read_varint(raw, &mut pos)?;
        let offset = if i > 0 && tmp == 0 {
            entries[i - 1]
                .offset
                .checked_add(entries[i - 1].length)
                .ok_or_else(|| {
                    PmTilesError::InvalidDirectory("contiguous entry offset overflow".into())
                })?
        } else if tmp == 0 {
            return Err(PmTilesError::InvalidDirectory(
                "first PMTiles directory entry cannot have encoded offset 0".into(),
            ));
        } else {
            tmp - 1
        };
        if offset.checked_add(entries[i].length).is_none() {
            return Err(PmTilesError::InvalidDirectory(
                "PMTiles directory entry offset + length overflow".into(),
            ));
        }
        entries[i].offset = offset;
    }

    Ok(entries)
}

/// Encode sorted [`DirEntry`] rows into the PMTiles v3 binary directory format and compress.
pub fn encode_directory(
    entries: &[DirEntry],
    compression: Compression,
) -> Result<Vec<u8>, PmTilesError> {
    encode_directory_rows(entries, compression)
}

/// Encode sorted [`DirRow`] rows into the PMTiles v3 binary directory format and compress.
pub(crate) fn encode_directory_rows<T: DirRow>(
    entries: &[T],
    compression: Compression,
) -> Result<Vec<u8>, PmTilesError> {
    let raw = encode_uncompressed_directory_rows(entries)?;
    compress_pmtiles_bytes(&raw, compression)
}

/// Encode sorted [`DirEntry`] rows into an uncompressed PMTiles v3 binary directory buffer.
pub fn encode_uncompressed_directory(entries: &[DirEntry]) -> Result<Vec<u8>, PmTilesError> {
    encode_uncompressed_directory_rows(entries)
}

/// Encode sorted [`DirRow`] rows into an uncompressed PMTiles v3 binary directory buffer.
pub(crate) fn encode_uncompressed_directory_rows<T: DirRow>(
    entries: &[T],
) -> Result<Vec<u8>, PmTilesError> {
    let mut out = Vec::with_capacity(entries.len() * 6 + 8);
    write_varint(&mut out, entries.len() as u64);

    let mut last_id = 0u64;
    for e in entries {
        let tid = e.tile_id();
        if tid < last_id {
            return Err(PmTilesError::InvalidDirectory(
                "directory entries must be sorted by ascending tile_id".into(),
            ));
        }
        write_varint(&mut out, tid - last_id);
        last_id = tid;
    }
    for e in entries {
        write_varint(&mut out, e.run_length());
    }
    for e in entries {
        write_varint(&mut out, e.length());
    }
    for (i, e) in entries.iter().enumerate() {
        if i > 0
            && e.offset()
                == entries[i - 1]
                    .offset()
                    .saturating_add(entries[i - 1].length())
        {
            write_varint(&mut out, 0);
        } else {
            let encoded = e.offset().checked_add(1).ok_or_else(|| {
                PmTilesError::InvalidDirectory("entry offset + 1 overflow".into())
            })?;
            write_varint(&mut out, encoded);
        }
    }
    Ok(out)
}

/// Binary-search a sorted PMTiles v3 directory slice for `tile_id`.
pub fn lookup_entry(entries: &[DirEntry], tile_id: u64) -> DirLookup {
    if entries.is_empty() {
        return DirLookup::Missing;
    }
    let idx = entries.partition_point(|e| e.tile_id <= tile_id);
    if idx == 0 {
        return DirLookup::Missing;
    }
    let e = &entries[idx - 1];
    if e.run_length == 0 {
        DirLookup::Leaf {
            offset: e.offset,
            length: e.length,
        }
    } else if tile_id < e.tile_id.saturating_add(e.run_length) {
        if e.length == 0 {
            DirLookup::Missing
        } else {
            DirLookup::Tile {
                offset: e.offset,
                length: e.length,
            }
        }
    } else {
        DirLookup::Missing
    }
}
