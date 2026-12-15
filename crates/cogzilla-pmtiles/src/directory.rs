//! PMTiles v3 varint-encoded directory parser, binary lookup, and bounded decompression.

use crate::PmTilesError;
use crate::header::{Compression, PmTilesHeader, TileType};
use crate::hilbert::zxy_to_tile_id;
use cogzilla_raster::{ByteRange, TileCoord};
use thiserror::Error;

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
    /// Stored bytes. A zero-length tile denotes a missing run. Leaf pointers must be nonempty.
    pub length: u64,
    /// `0` denotes a leaf directory pointer; `>= 1` denotes a run of identical tiles.
    pub run_length: u64,
}

fn check_entry_length(length: u64) -> Result<(), PmTilesError> {
    if length == 0 {
        return Err(PmTilesError::InvalidDirectory(
            "directory entry has zero length".into(),
        ));
    }
    Ok(())
}

/// Readers accept sparse tile runs and empty roots. Writers emit nonempty entries.
fn validate_directory_entries(entries: &[DirEntry], writing: bool) -> Result<(), PmTilesError> {
    if writing && entries.is_empty() {
        return Err(PmTilesError::InvalidDirectory(
            "directory must contain at least one entry".into(),
        ));
    }
    if entries.len() > MAX_DIR_ENTRIES {
        return Err(PmTilesError::SizeCapExceeded {
            limit: MAX_DIR_ENTRIES,
            actual: entries.len(),
        });
    }
    let mut prev_id: Option<u64> = None;
    for e in entries {
        if let Some(prev) = prev_id {
            if e.tile_id == prev {
                return Err(PmTilesError::InvalidDirectory(format!(
                    "duplicate tile_id {} in PMTiles directory",
                    e.tile_id
                )));
            }
            if e.tile_id < prev {
                return Err(PmTilesError::InvalidDirectory(
                    "directory entries must be sorted by ascending tile_id".into(),
                ));
            }
        }
        prev_id = Some(e.tile_id);
        if writing || e.run_length == 0 {
            check_entry_length(e.length)?;
        }
        if e.offset.checked_add(e.length).is_none() {
            return Err(PmTilesError::InvalidDirectory(
                "PMTiles directory entry offset + length overflow".into(),
            ));
        }
    }
    Ok(())
}

/// Result of looking up `tile_id` inside one directory table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirLookup {
    Tile { offset: u64, length: u64 },
    Leaf { offset: u64, length: u64 },
    Missing,
}

/// Resolved archive-relative byte range (`start..end`) for one step of a PMTiles v3 tile lookup.
///
/// Unlike [`DirLookup`], whose offsets are relative to either `tile_data_offset` or
/// `leaf_dirs_offset`, every range here is an absolute archive byte range ready for an HTTP
/// `Range` request or slice index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileLookupStep {
    /// Tile payload lives at `start..end` (`header.tile_data_offset + entry.offset`).
    Tile { start: u64, end: u64 },
    /// Leaf directory payload lives at `start..end` (`header.leaf_dirs_offset + entry.offset`).
    Leaf { start: u64, end: u64 },
    /// Tile is not present in the archive (or has zero length).
    Missing,
}

#[inline]
fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64, PmTilesError> {
    cogzilla_codec::decode_varint_u64(buf, pos).map_err(|e| match e {
        cogzilla_codec::VarintError::UnexpectedEof => {
            PmTilesError::InvalidDirectory("truncated varint in PMTiles directory".into())
        }
        cogzilla_codec::VarintError::Overflow => PmTilesError::InvalidDirectory(
            "varint overflow (> 64 bits) in PMTiles directory".into(),
        ),
        other => {
            PmTilesError::InvalidDirectory(format!("invalid varint in PMTiles directory: {other}"))
        }
    })
}

#[inline]
pub(crate) fn write_varint(out: &mut Vec<u8>, val: u64) {
    cogzilla_codec::encode_varint_u64(val, out);
}

/// Decompress a PMTiles internal section (root directory, leaf directory, or JSON metadata) or
/// tile payload with a strict decoded byte cap `max_out_bytes`.
pub fn decompress_pmtiles_bytes(
    src: &[u8],
    compression: Compression,
    max_out_bytes: usize,
) -> Result<Vec<u8>, PmTilesError> {
    let comp = compression.normalize();
    match comp {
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
            .map_err(|e| decompress_error(e, comp)),
        Compression::Brotli => cogzilla_codec::decompress_brotli_limited(src, max_out_bytes)
            .map_err(|e| decompress_error(e, comp)),
        Compression::Zstd => cogzilla_codec::decompress_zstd_limited(src, max_out_bytes)
            .map_err(|e| decompress_error(e, comp)),
        Compression::Unknown | Compression::Other(_) => {
            Err(PmTilesError::UnsupportedCompression(comp))
        }
    }
}

/// Map a bounded-decompression failure onto the matching [`PmTilesError`], keeping its
/// [`ErrorKind`](cogzilla_codec::ErrorKind): cap overruns stay `LimitExceeded`, codecs compiled
/// out stay `Unsupported`, and everything else is a corrupt payload.
fn decompress_error(err: cogzilla_codec::CodecError, comp: Compression) -> PmTilesError {
    match err {
        // The decoder stops at the cap, so the true size is unknown: report the smallest
        // size that proves the overrun.
        cogzilla_codec::CodecError::OutputLimitExceeded { limit } => {
            PmTilesError::SizeCapExceeded {
                limit,
                actual: limit.saturating_add(1),
            }
        }
        cogzilla_codec::CodecError::Unsupported(_) => PmTilesError::UnsupportedCompression(comp),
        other => PmTilesError::Decompress(other.to_string()),
    }
}

/// Compress a PMTiles payload using `compression`.
pub fn compress_pmtiles_bytes(
    src: &[u8],
    compression: Compression,
) -> Result<Vec<u8>, PmTilesError> {
    let comp = compression.normalize();
    match comp {
        Compression::None => Ok(src.to_vec()),
        Compression::Gzip => {
            cogzilla_codec::compress_gzip(src).map_err(|e| PmTilesError::Compress(e.to_string()))
        }
        Compression::Brotli => {
            cogzilla_codec::compress_brotli(src).map_err(|e| PmTilesError::Compress(e.to_string()))
        }
        Compression::Zstd => {
            cogzilla_codec::compress_zstd(src, 3).map_err(|e| PmTilesError::Compress(e.to_string()))
        }
        Compression::Unknown | Compression::Other(_) => {
            Err(PmTilesError::UnsupportedCompression(comp))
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
    decode_entries(raw, false)
}

fn decode_entries(raw: &[u8], allow_empty: bool) -> Result<Vec<DirEntry>, PmTilesError> {
    let mut pos = 0usize;
    let count_u64 = read_varint(raw, &mut pos)?;
    let count = usize::try_from(count_u64).map_err(|_| {
        PmTilesError::InvalidDirectory(format!("directory entry count {count_u64} overflows usize"))
    })?;
    if count == 0 && (!allow_empty || pos != raw.len()) {
        return Err(PmTilesError::InvalidDirectory(
            "unexpected empty directory".into(),
        ));
    }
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

    validate_directory_entries(&entries, false)?;
    Ok(entries)
}

/// Encode sorted [`DirEntry`] rows into the PMTiles v3 binary directory format and compress.
pub fn encode_directory(
    entries: &[DirEntry],
    compression: Compression,
) -> Result<Vec<u8>, PmTilesError> {
    let raw = encode_uncompressed_directory(entries)?;
    compress_pmtiles_bytes(&raw, compression)
}

/// Encode sorted [`DirEntry`] rows into an uncompressed PMTiles v3 binary directory buffer.
pub fn encode_uncompressed_directory(entries: &[DirEntry]) -> Result<Vec<u8>, PmTilesError> {
    validate_directory_entries(entries, true)?;

    let mut out = Vec::with_capacity(entries.len() * 6 + 8);
    write_varint(&mut out, entries.len() as u64);

    let mut last_id = 0u64;
    for e in entries {
        write_varint(&mut out, e.tile_id - last_id);
        last_id = e.tile_id;
    }
    for e in entries {
        write_varint(&mut out, e.run_length);
    }
    for e in entries {
        write_varint(&mut out, e.length);
    }
    for (i, e) in entries.iter().enumerate() {
        if i > 0 && Some(e.offset) == entries[i - 1].offset.checked_add(entries[i - 1].length) {
            write_varint(&mut out, 0);
        } else {
            let encoded = e.offset.checked_add(1).ok_or_else(|| {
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
    } else if tile_id
        .checked_sub(e.tile_id)
        .is_some_and(|delta| delta < e.run_length)
    {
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

/// Validate and resolve a tile-relative `(offset, length)` against `header`, returning
/// the absolute `(start, end)` archive byte range.
fn resolve_tile_span(
    header: &PmTilesHeader,
    offset: u64,
    length: u64,
) -> Result<(u64, u64), PmTilesError> {
    check_entry_length(length)?;
    let rel_end = offset.checked_add(length).ok_or_else(|| {
        PmTilesError::InvalidDirectory("tile entry offset + length overflow".into())
    })?;
    if rel_end > header.tile_data_bytes {
        return Err(PmTilesError::InvalidDirectory(format!(
            "tile entry range {offset}..{rel_end} exceeds tile_data_bytes ({})",
            header.tile_data_bytes
        )));
    }
    let start = header.tile_data_offset.checked_add(offset).ok_or_else(|| {
        PmTilesError::InvalidDirectory("tile_data_offset + entry.offset overflow".into())
    })?;
    let end = start
        .checked_add(length)
        .ok_or_else(|| PmTilesError::InvalidDirectory("tile byte range end overflow".into()))?;
    Ok((start, end))
}

/// Resolve a tile [`DirEntry`] against `header` into an overflow-checked `(abs_offset, length)`
/// pair ready for range reads.
///
/// Rejects leaf directory pointers (`run_length == 0`), `u64` offset/end overflows, and
/// entries extending past `tile_data_bytes`.
pub fn resolve_tile(header: &PmTilesHeader, entry: &DirEntry) -> Result<(u64, u64), PmTilesError> {
    if entry.run_length == 0 {
        return Err(PmTilesError::InvalidDirectory(
            "cannot resolve leaf directory entry as a tile".into(),
        ));
    }
    let (start, _end) = resolve_tile_span(header, entry.offset, entry.length)?;
    Ok((start, entry.length))
}

/// Resolve a relative [`DirLookup`] result against `header` into an absolute archive byte range
/// (`tile_data_offset + offset` for tiles vs `leaf_dirs_offset + offset` for leaf directories).
///
/// Rejects `u64` offset overflows and ranges that extend past the declared section bounds.
pub fn resolve_dir_lookup(
    header: &PmTilesHeader,
    lookup: DirLookup,
) -> Result<TileLookupStep, PmTilesError> {
    match lookup {
        DirLookup::Missing => Ok(TileLookupStep::Missing),
        DirLookup::Tile { offset, length } => {
            if length == 0 {
                return Ok(TileLookupStep::Missing);
            }
            let (start, end) = resolve_tile_span(header, offset, length)?;
            Ok(TileLookupStep::Tile { start, end })
        }
        DirLookup::Leaf { offset, length } => {
            check_entry_length(length)?;
            let rel_end = offset.checked_add(length).ok_or_else(|| {
                PmTilesError::InvalidDirectory("leaf entry offset + length overflow".into())
            })?;
            if rel_end > header.leaf_dirs_bytes {
                return Err(PmTilesError::InvalidDirectory(format!(
                    "leaf entry range {offset}..{rel_end} exceeds leaf_dirs_bytes ({})",
                    header.leaf_dirs_bytes
                )));
            }
            let start = header.leaf_dirs_offset.checked_add(offset).ok_or_else(|| {
                PmTilesError::InvalidDirectory("leaf_dirs_offset + entry.offset overflow".into())
            })?;
            let end = start.checked_add(length).ok_or_else(|| {
                PmTilesError::InvalidDirectory("leaf byte range end overflow".into())
            })?;
            Ok(TileLookupStep::Leaf { start, end })
        }
    }
}

/// Compute the exact absolute archive byte range for a single [`DirEntry`] using `header`'s
/// `tile_data_offset` (when `run_length > 0`) or `leaf_dirs_offset` (when `run_length == 0`).
pub fn lookup_entry_byte_range(
    header: &PmTilesHeader,
    entry: &DirEntry,
) -> Result<TileLookupStep, PmTilesError> {
    let lookup = if entry.run_length == 0 {
        DirLookup::Leaf {
            offset: entry.offset,
            length: entry.length,
        }
    } else if entry.length == 0 {
        DirLookup::Missing
    } else {
        DirLookup::Tile {
            offset: entry.offset,
            length: entry.length,
        }
    };
    resolve_dir_lookup(header, lookup)
}

/// Binary-search `entries` for `tile_id` and immediately resolve the resulting relative offset
/// against `header` into an absolute archive byte range [`TileLookupStep`].
pub fn lookup_tile_step(
    header: &PmTilesHeader,
    entries: &[DirEntry],
    tile_id: u64,
) -> Result<TileLookupStep, PmTilesError> {
    resolve_dir_lookup(header, lookup_entry(entries, tile_id))
}

/// Located PMTiles v3 tile payload descriptor returned by checked tile lookups.
///
/// Carries the exact absolute archive [`ByteRange`], payload [`Compression`], and stored
/// [`TileType`], together with a bounded decompression helper ([`Self::decode_payload`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileDescriptor {
    range: ByteRange,
    compression: Compression,
    tile_type: TileType,
}

impl TileDescriptor {
    /// Absolute archive byte range covering the stored (possibly compressed) tile payload.
    #[inline]
    pub const fn range(&self) -> ByteRange {
        self.range
    }

    /// Compression applied to the stored tile payload bytes.
    #[inline]
    pub const fn compression(&self) -> Compression {
        self.compression
    }

    /// Stored tile payload format declared by the archive header.
    #[inline]
    pub const fn tile_type(&self) -> TileType {
        self.tile_type
    }

    /// Decompress `stored` tile bytes according to [`Self::compression`], enforcing a strict
    /// `max_out_bytes` decoded size cap.
    pub fn decode_payload(
        &self,
        stored: &[u8],
        max_out_bytes: usize,
    ) -> Result<Vec<u8>, PmTilesError> {
        decompress_pmtiles_bytes(stored, self.compression, max_out_bytes)
    }
}

/// Errors returned by [`PmTilesHeader::find_tile_async`] when resolving a tile coordinate.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum LookupError<E> {
    /// The caller's range-read callback failed while fetching a directory slice.
    #[error("PMTiles range fetch failed for {range}: {source}")]
    Fetch {
        /// Exact archive-relative byte range requested from the caller.
        range: ByteRange,
        /// Underlying transport or I/O error returned by the caller.
        #[source]
        source: E,
    },
    /// A PMTiles format, coordinate, directory, or decompression error occurred.
    #[error(transparent)]
    PmTiles(#[from] PmTilesError),
}

impl<E> LookupError<E> {
    /// Classify this error into a high-level [`crate::ErrorKind`] cause.
    pub fn kind(&self) -> crate::ErrorKind {
        match self {
            Self::Fetch { .. } => crate::ErrorKind::Io,
            Self::PmTiles(e) => e.kind(),
        }
    }
}

fn checked_dir_range(offset: u64, len: u64, label: &str) -> Result<ByteRange, PmTilesError> {
    if len == 0 {
        return Err(PmTilesError::InvalidDirectory(format!(
            "PMTiles {label} has zero length"
        )));
    }
    if len > MAX_DECOMPRESSED_DIR_BYTES as u64 {
        return Err(PmTilesError::SizeCapExceeded {
            limit: MAX_DECOMPRESSED_DIR_BYTES,
            actual: usize::try_from(len).unwrap_or(usize::MAX),
        });
    }
    ByteRange::from_offset_len(offset, len).ok_or_else(|| {
        PmTilesError::InvalidDirectory(format!(
            "PMTiles {label} byte range ({offset} + {len}) overflows u64"
        ))
    })
}

enum ResolvedStep {
    Missing,
    Tile(TileDescriptor),
    NextLeaf(ByteRange),
}

impl PmTilesHeader {
    /// An empty root is valid only when the archive declares no addressed tiles.
    /// A leaf directory or a root claiming addressed tiles must contain entries.
    pub fn parse_root_directory(&self, compressed: &[u8]) -> Result<Vec<DirEntry>, PmTilesError> {
        let raw = decompress_pmtiles_bytes(
            compressed,
            self.internal_compression,
            MAX_DECOMPRESSED_DIR_BYTES,
        )?;
        decode_entries(&raw, self.addressed_tiles_count == 0)
    }

    fn decode_directory_step(
        &self,
        dir_range: ByteRange,
        expected_len: usize,
        raw: &[u8],
        tile_id: u64,
        depth: usize,
    ) -> Result<ResolvedStep, PmTilesError> {
        if raw.len() < expected_len {
            return Err(PmTilesError::InvalidDirectory(format!(
                "PMTiles directory read for {dir_range} truncated: expected {expected_len} bytes, got {}",
                raw.len()
            )));
        }
        let entries = if depth == 0 {
            self.parse_root_directory(&raw[..expected_len])?
        } else {
            parse_directory(&raw[..expected_len], self.internal_compression)?
        };
        match lookup_tile_step(self, &entries, tile_id)? {
            TileLookupStep::Missing => Ok(ResolvedStep::Missing),
            TileLookupStep::Tile { start, end } => {
                let range = ByteRange::from_start_end(start, end).ok_or_else(|| {
                    PmTilesError::InvalidDirectory(format!(
                        "invalid tile byte range {start}..{end}"
                    ))
                })?;
                Ok(ResolvedStep::Tile(TileDescriptor {
                    range,
                    compression: self.tile_compression,
                    tile_type: self.tile_type,
                }))
            }
            TileLookupStep::Leaf { start, end } => {
                if depth == MAX_LEAF_DEPTH {
                    return Err(PmTilesError::InvalidDirectory(format!(
                        "PMTiles leaf directory depth exceeded maximum allowed nesting ({MAX_LEAF_DEPTH})"
                    )));
                }
                let len = end.checked_sub(start).ok_or_else(|| {
                    PmTilesError::InvalidDirectory(format!(
                        "invalid leaf directory byte range {start}..{end}"
                    ))
                })?;
                Ok(ResolvedStep::NextLeaf(checked_dir_range(
                    start,
                    len,
                    "leaf directory",
                )?))
            }
        }
    }

    /// Resolve an XYZ [`TileCoord`] against this archive header using a caller-supplied
    /// synchronous range reader.
    ///
    /// This method is transport-neutral: it asks `fetch` for exact, overflow-checked archive
    /// [`ByteRange`] slices starting from the root directory and following at most
    /// [`MAX_LEAF_DEPTH`] leaf directories.
    ///
    /// - Returns `Ok(Some(tile))` with a [`TileDescriptor`] carrying the stored payload's
    ///   absolute [`ByteRange`], [`Compression`], and [`TileType`] when the tile exists.
    /// - Returns `Ok(None)` when `coord` is a valid XYZ coordinate that is absent from the
    ///   archive.
    /// - Returns `Err(PmTilesError::InvalidTileCoord(_))` for out-of-range XYZ coordinates
    ///   without invoking `fetch`.
    /// - Returns `Err(_)` for malformed or truncated directories, decompression failures,
    ///   size-cap violations, excessive leaf directory nesting, or errors returned by `fetch`.
    pub fn find_tile<F, B>(
        &self,
        coord: TileCoord,
        mut fetch: F,
    ) -> Result<Option<TileDescriptor>, PmTilesError>
    where
        F: FnMut(ByteRange) -> Result<B, PmTilesError>,
        B: AsRef<[u8]>,
    {
        let tile_id = zxy_to_tile_id(coord.z, coord.x, coord.y)?;
        let mut dir_range =
            checked_dir_range(self.root_dir_offset, self.root_dir_bytes, "root directory")?;

        for depth in 0.. {
            let expected_len = usize::try_from(dir_range.len()).map_err(|_| {
                PmTilesError::InvalidDirectory(format!(
                    "PMTiles directory range {dir_range} length exceeds usize"
                ))
            })?;
            let fetched = fetch(dir_range)?;
            match self.decode_directory_step(
                dir_range,
                expected_len,
                fetched.as_ref(),
                tile_id,
                depth,
            )? {
                ResolvedStep::Missing => return Ok(None),
                ResolvedStep::Tile(tile) => return Ok(Some(tile)),
                ResolvedStep::NextLeaf(next_range) => dir_range = next_range,
            }
        }

        unreachable!("unbounded depth iterator exhausted")
    }

    /// Resolve an XYZ [`TileCoord`] against this archive header using a caller-supplied async
    /// range reader.
    ///
    /// This method is runtime- and transport-agnostic: it depends only on
    /// [`core::future::Future`] and asks `fetch` for exact, overflow-checked archive
    /// [`ByteRange`] slices starting from the root directory and following at most
    /// [`MAX_LEAF_DEPTH`] leaf directories.
    ///
    /// - Returns `Ok(Some(tile))` with a [`TileDescriptor`] carrying the stored payload's
    ///   absolute [`ByteRange`], [`Compression`], and [`TileType`] when the tile exists.
    /// - Returns `Ok(None)` when `coord` is a valid XYZ coordinate that is absent from the
    ///   archive.
    /// - Returns `Err(LookupError::Fetch { range, source })` when `fetch` fails, preserving
    ///   the exact requested [`ByteRange`] and underlying error `source`.
    /// - Returns `Err(LookupError::PmTiles(_))` for invalid XYZ coordinates, malformed or
    ///   truncated directories, decompression failures, size-cap violations, or excessive leaf
    ///   directory nesting.
    pub async fn find_tile_async<F, Fut, B, E>(
        &self,
        coord: TileCoord,
        mut fetch: F,
    ) -> Result<Option<TileDescriptor>, LookupError<E>>
    where
        F: FnMut(ByteRange) -> Fut,
        Fut: core::future::Future<Output = Result<B, E>>,
        B: AsRef<[u8]>,
    {
        let tile_id = zxy_to_tile_id(coord.z, coord.x, coord.y)?;
        let mut dir_range =
            checked_dir_range(self.root_dir_offset, self.root_dir_bytes, "root directory")?;

        for depth in 0.. {
            let expected_len = usize::try_from(dir_range.len()).map_err(|_| {
                PmTilesError::InvalidDirectory(format!(
                    "PMTiles directory range {dir_range} length exceeds usize"
                ))
            })?;
            let fetched = fetch(dir_range)
                .await
                .map_err(|source| LookupError::Fetch {
                    range: dir_range,
                    source,
                })?;
            match self.decode_directory_step(
                dir_range,
                expected_len,
                fetched.as_ref(),
                tile_id,
                depth,
            )? {
                ResolvedStep::Missing => return Ok(None),
                ResolvedStep::Tile(tile) => return Ok(Some(tile)),
                ResolvedStep::NextLeaf(next_range) => dir_range = next_range,
            }
        }

        unreachable!("unbounded depth iterator exhausted")
    }
}

#[cfg(test)]
mod tests;
