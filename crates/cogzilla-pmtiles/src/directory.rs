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
    /// Stored byte length, which must be positive for both tiles and leaf pointers.
    pub length: u64,
    /// `0` denotes a leaf directory pointer; `>= 1` denotes a run of identical tiles.
    pub run_length: u64,
}

fn check_entry_length(length: u64) -> Result<(), PmTilesError> {
    if length == 0 {
        return Err(PmTilesError::InvalidDirectory("directory entry has zero length".into()));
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
        cogzilla_codec::VarintError::Overflow => {
            PmTilesError::InvalidDirectory("varint overflow (> 64 bits) in PMTiles directory".into())
        }
        other => PmTilesError::InvalidDirectory(format!("invalid varint in PMTiles directory: {other}")),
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
            .map_err(|e| PmTilesError::Decompress(e.to_string())),
        Compression::Brotli => cogzilla_codec::decompress_brotli_limited(src, max_out_bytes)
            .map_err(|e| PmTilesError::Decompress(e.to_string())),
        Compression::Zstd => cogzilla_codec::decompress_zstd_limited(src, max_out_bytes)
            .map_err(|e| PmTilesError::Decompress(e.to_string())),
        Compression::Unknown | Compression::Other(_) => {
            Err(PmTilesError::UnsupportedCompression(comp))
        }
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
            cogzilla_codec::compress_gzip(src).map_err(|e| PmTilesError::Decompress(e.to_string()))
        }
        Compression::Brotli => cogzilla_codec::compress_brotli(src)
            .map_err(|e| PmTilesError::Decompress(e.to_string())),
        Compression::Zstd => cogzilla_codec::compress_zstd(src, 3)
            .map_err(|e| PmTilesError::Decompress(e.to_string())),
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
        check_entry_length(e.length)?;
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
    let raw = encode_uncompressed_directory(entries)?;
    compress_pmtiles_bytes(&raw, compression)
}

/// Encode sorted [`DirEntry`] rows into an uncompressed PMTiles v3 binary directory buffer.
pub fn encode_uncompressed_directory(entries: &[DirEntry]) -> Result<Vec<u8>, PmTilesError> {
    let mut out = Vec::with_capacity(entries.len() * 6 + 8);
    write_varint(&mut out, entries.len() as u64);

    let mut last_id = 0u64;
    for e in entries {
        if e.tile_id < last_id {
            return Err(PmTilesError::InvalidDirectory(
                "directory entries must be sorted by ascending tile_id".into(),
            ));
        }
        write_varint(&mut out, e.tile_id - last_id);
        last_id = e.tile_id;
    }
    for e in entries {
        write_varint(&mut out, e.run_length);
    }
    for e in entries {
        check_entry_length(e.length)?;
        write_varint(&mut out, e.length);
    }
    for (i, e) in entries.iter().enumerate() {
        if i > 0 && e.offset == entries[i - 1].offset.saturating_add(entries[i - 1].length) {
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
    let end = start.checked_add(length).ok_or_else(|| {
        PmTilesError::InvalidDirectory("tile byte range end overflow".into())
    })?;
    Ok((start, end))
}

/// Resolve a tile [`DirEntry`] against `header` into an overflow-checked `(abs_offset, length)`
/// pair ready for range reads.
///
/// Rejects leaf directory pointers (`run_length == 0`), `u64` offset/end overflows, and
/// entries extending past `tile_data_bytes`.
pub fn resolve_tile(
    header: &PmTilesHeader,
    entry: &DirEntry,
) -> Result<(u64, u64), PmTilesError> {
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
        let entries = parse_directory(&raw[..expected_len], self.internal_compression)?;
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

        for depth in 0..=MAX_LEAF_DEPTH {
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

        Err(PmTilesError::InvalidDirectory(format!(
            "PMTiles leaf directory depth exceeded maximum allowed nesting ({MAX_LEAF_DEPTH})"
        )))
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

        for depth in 0..=MAX_LEAF_DEPTH {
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

        Err(LookupError::PmTiles(PmTilesError::InvalidDirectory(
            format!(
                "PMTiles leaf directory depth exceeded maximum allowed nesting ({MAX_LEAF_DEPTH})"
            ),
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::writer::PmTilesBuilder;
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};

    fn block_on_ready<F: Future>(fut: F) -> F::Output {
        let mut cx = Context::from_waker(Waker::noop());
        let mut fut = Box::pin(fut);
        match Pin::as_mut(&mut fut).poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("expected synchronous ready future"),
        }
    }

    fn test_header() -> PmTilesHeader {
        PmTilesHeader {
            root_dir_offset: 127,
            root_dir_bytes: 32,
            json_metadata_offset: 0,
            json_metadata_bytes: 0,
            leaf_dirs_offset: 500,
            leaf_dirs_bytes: 200,
            tile_data_offset: 1000,
            tile_data_bytes: 500,
            addressed_tiles_count: 1,
            tile_entries_count: 1,
            tile_contents_count: 1,
            clustered: true,
            internal_compression: Compression::None,
            tile_compression: Compression::None,
            tile_type: TileType::Png,
            min_zoom: 0,
            max_zoom: 4,
            min_lon_e7: -180_0000000,
            min_lat_e7: -85_0000000,
            max_lon_e7: 180_0000000,
            max_lat_e7: 85_0000000,
            center_zoom: 2,
            center_lon_e7: 0,
            center_lat_e7: 0,
        }
    }

    #[test]
    fn encode_and_parse_empty_contiguous_and_noncontiguous_directories() {
        let empty = encode_uncompressed_directory(&[]).unwrap();
        assert_eq!(empty, vec![0]);
        assert!(parse_uncompressed_directory(&empty).unwrap().is_empty());

        let entries = vec![
            DirEntry {
                tile_id: 0,
                offset: 0,
                length: 100,
                run_length: 1,
            },
            // Contiguous with previous (offset == 0 + 100): encoded as 0
            DirEntry {
                tile_id: 1,
                offset: 100,
                length: 50,
                run_length: 3,
            },
            // Deduplicated non-contiguous offset (reuses offset 0)
            DirEntry {
                tile_id: 10,
                offset: 0,
                length: 100,
                run_length: 1,
            },
            // Leaf directory pointer
            DirEntry {
                tile_id: 25,
                offset: 12,
                length: 40,
                run_length: 0,
            },
        ];

        let raw = encode_uncompressed_directory(&entries).unwrap();
        let decoded = parse_uncompressed_directory(&raw).unwrap();
        assert_eq!(decoded, entries);

        for comp in [
            Compression::None,
            Compression::Gzip,
            Compression::Brotli,
            Compression::Zstd,
        ] {
            let encoded = encode_directory(&entries, comp).unwrap();
            assert_eq!(parse_directory(&encoded, comp).unwrap(), entries);
        }
    }

    #[test]
    fn encode_uncompressed_directory_rejects_unsorted_and_offset_overflow() {
        let unsorted = [
            DirEntry {
                tile_id: 5,
                offset: 0,
                length: 10,
                run_length: 1,
            },
            DirEntry {
                tile_id: 3,
                offset: 10,
                length: 10,
                run_length: 1,
            },
        ];
        assert!(matches!(
            encode_uncompressed_directory(&unsorted),
            Err(PmTilesError::InvalidDirectory(_))
        ));

        let overflow = [DirEntry {
            tile_id: 0,
            offset: u64::MAX,
            length: 1,
            run_length: 1,
        }];
        assert!(matches!(
            encode_uncompressed_directory(&overflow),
            Err(PmTilesError::InvalidDirectory(_))
        ));
    }

    #[test]
    fn directory_rejects_zero_stored_length_for_tiles_and_leaves() {
        for run_length in [0, 1] {
            let entry = DirEntry { tile_id: 0, offset: 0, length: 0, run_length };
            assert!(matches!(
                encode_uncompressed_directory(&[entry]),
                Err(PmTilesError::InvalidDirectory(_))
            ));
            let raw = [1, 0, run_length as u8, 0, 1];
            assert!(matches!(
                parse_uncompressed_directory(&raw),
                Err(PmTilesError::InvalidDirectory(_))
            ));
        }
    }

    #[test]
    fn parse_uncompressed_directory_rejects_corrupt_and_overflow_inputs() {
        // Empty input (truncated count varint)
        assert!(matches!(
            parse_uncompressed_directory(&[]),
            Err(PmTilesError::InvalidDirectory(_))
        ));

        // Varint overflow (> 64 bits)
        let bad_varint = [0x80u8, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02];
        assert!(matches!(
            parse_uncompressed_directory(&bad_varint),
            Err(PmTilesError::InvalidDirectory(_))
        ));

        // Entry count > MAX_DIR_ENTRIES
        let mut too_many = Vec::new();
        write_varint(&mut too_many, (MAX_DIR_ENTRIES + 1) as u64);
        assert!(matches!(
            parse_uncompressed_directory(&too_many),
            Err(PmTilesError::SizeCapExceeded { .. })
        ));

        // Declared count exceeds remaining bytes (count * 4 > remaining)
        let mut short_buf = Vec::new();
        write_varint(&mut short_buf, 2);
        short_buf.extend_from_slice(&[0, 1, 2]);
        assert!(matches!(
            parse_uncompressed_directory(&short_buf),
            Err(PmTilesError::InvalidDirectory(_))
        ));

        // First entry with encoded offset 0 is invalid
        let mut zero_first_offset = Vec::new();
        write_varint(&mut zero_first_offset, 1); // count
        write_varint(&mut zero_first_offset, 0); // tile_id delta
        write_varint(&mut zero_first_offset, 1); // run_length
        write_varint(&mut zero_first_offset, 10); // length
        write_varint(&mut zero_first_offset, 0); // invalid offset=0 for i==0
        assert!(matches!(
            parse_uncompressed_directory(&zero_first_offset),
            Err(PmTilesError::InvalidDirectory(_))
        ));

        // tile_id delta overflow (u64::MAX + 1)
        let mut id_overflow = Vec::new();
        write_varint(&mut id_overflow, 2);
        write_varint(&mut id_overflow, u64::MAX);
        write_varint(&mut id_overflow, 1);
        id_overflow.extend_from_slice(&[1, 1, 1, 1, 1, 1]);
        assert!(matches!(
            parse_uncompressed_directory(&id_overflow),
            Err(PmTilesError::InvalidDirectory(_))
        ));

        // offset + length overflow
        let mut span_overflow = Vec::new();
        write_varint(&mut span_overflow, 1);
        write_varint(&mut span_overflow, 0); // tile_id
        write_varint(&mut span_overflow, 1); // run_length
        write_varint(&mut span_overflow, 10); // length
        write_varint(&mut span_overflow, u64::MAX); // offset = u64::MAX - 1 -> + 10 overflows
        assert!(matches!(
            parse_uncompressed_directory(&span_overflow),
            Err(PmTilesError::InvalidDirectory(_))
        ));
    }

    #[test]
    fn compression_helpers_enforce_size_caps_and_reject_corrupt_or_unsupported() {
        assert!(matches!(
            decompress_pmtiles_bytes(b"12345", Compression::None, 4),
            Err(PmTilesError::SizeCapExceeded {
                limit: 4,
                actual: 5
            })
        ));
        assert!(matches!(
            decompress_pmtiles_bytes(b"abc", Compression::Unknown, 16),
            Err(PmTilesError::UnsupportedCompression(Compression::Unknown))
        ));
        assert!(matches!(
            compress_pmtiles_bytes(b"abc", Compression::Other(42)),
            Err(PmTilesError::UnsupportedCompression(Compression::Other(42)))
        ));

        let payload = vec![b'A'; 128];
        for comp in [Compression::Gzip, Compression::Brotli, Compression::Zstd] {
            let compressed = compress_pmtiles_bytes(&payload, comp).unwrap();
            assert!(matches!(
                decompress_pmtiles_bytes(&compressed, comp, 32),
                Err(PmTilesError::Decompress(_))
            ));
            assert!(matches!(
                decompress_pmtiles_bytes(b"not-a-valid-stream", comp, 1024),
                Err(PmTilesError::Decompress(_))
            ));
        }
    }

    #[test]
    fn lookup_entry_handles_empty_runs_gaps_zero_length_and_leaves() {
        assert_eq!(lookup_entry(&[], 0), DirLookup::Missing);

        let entries = [
            DirEntry {
                tile_id: 5,
                offset: 10,
                length: 20,
                run_length: 3, // covers 5, 6, 7
            },
            DirEntry {
                tile_id: 10,
                offset: 30,
                length: 0,
                run_length: 1, // zero-length tile -> Missing
            },
            DirEntry {
                tile_id: 20,
                offset: 40,
                length: 64,
                run_length: 0, // leaf covering >= 20
            },
        ];

        assert_eq!(lookup_entry(&entries, 4), DirLookup::Missing);
        assert_eq!(
            lookup_entry(&entries, 5),
            DirLookup::Tile {
                offset: 10,
                length: 20
            }
        );
        assert_eq!(
            lookup_entry(&entries, 7),
            DirLookup::Tile {
                offset: 10,
                length: 20
            }
        );
        assert_eq!(lookup_entry(&entries, 8), DirLookup::Missing);
        assert_eq!(lookup_entry(&entries, 10), DirLookup::Missing);
        assert_eq!(
            lookup_entry(&entries, 20),
            DirLookup::Leaf {
                offset: 40,
                length: 64
            }
        );
        assert_eq!(
            lookup_entry(&entries, 999),
            DirLookup::Leaf {
                offset: 40,
                length: 64
            }
        );
    }

    #[test]
    fn resolve_dir_lookup_validates_leaf_length_bounds_and_overflows() {
        let mut hdr = test_header();
        assert_eq!(
            resolve_dir_lookup(&hdr, DirLookup::Missing).unwrap(),
            TileLookupStep::Missing
        );
        assert_eq!(
            resolve_dir_lookup(
                &hdr,
                DirLookup::Tile {
                    offset: 0,
                    length: 0
                }
            )
            .unwrap(),
            TileLookupStep::Missing
        );
        assert!(matches!(
            resolve_dir_lookup(
                &hdr,
                DirLookup::Leaf {
                    offset: 0,
                    length: 0
                }
            ),
            Err(PmTilesError::InvalidDirectory(_))
        ));
        assert!(matches!(
            resolve_dir_lookup(
                &hdr,
                DirLookup::Leaf {
                    offset: 180,
                    length: 30
                }
            ),
            Err(PmTilesError::InvalidDirectory(_))
        ));
        assert!(matches!(
            resolve_dir_lookup(
                &hdr,
                DirLookup::Leaf {
                    offset: u64::MAX - 5,
                    length: 10
                }
            ),
            Err(PmTilesError::InvalidDirectory(_))
        ));

        hdr.leaf_dirs_offset = u64::MAX - 5;
        assert!(matches!(
            resolve_dir_lookup(
                &hdr,
                DirLookup::Leaf {
                    offset: 10,
                    length: 4
                }
            ),
            Err(PmTilesError::InvalidDirectory(_))
        ));
    }

    #[test]
    fn empty_sections_reject_one_byte_entries() {
        let mut hdr = test_header();
        hdr.tile_data_bytes = 0;
        hdr.leaf_dirs_bytes = 0;
        for entry in [
            DirLookup::Tile { offset: 0, length: 1 },
            DirLookup::Leaf { offset: 0, length: 1 },
        ] {
            assert!(matches!(
                resolve_dir_lookup(&hdr, entry),
                Err(PmTilesError::InvalidDirectory(_))
            ));
        }
    }

    #[test]
    fn find_tile_and_find_tile_async_cover_hits_misses_errors_and_leaf_depth() {
        let mut b = PmTilesBuilder::new(TileType::Mvt)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::Gzip)
            .with_max_root_bytes(16);
        for x in 0..8u32 {
            for y in 0..4u32 {
                b.add_tile(4, x, y, vec![x as u8, y as u8, 7]).unwrap();
            }
        }
        let archive = b.build().unwrap();
        let hdr = PmTilesHeader::parse(&archive).unwrap();
        assert!(hdr.leaf_dirs_bytes > 0);

        // Hit via sync find_tile
        let desc = hdr
            .find_tile(TileCoord { z: 4, x: 5, y: 2 }, |r| {
                Ok(&archive[r.start as usize..r.end as usize])
            })
            .unwrap()
            .expect("tile should exist");
        assert_eq!(desc.tile_type(), TileType::Mvt);
        assert_eq!(desc.compression(), Compression::Gzip);
        let stored = &archive[desc.range().start as usize..desc.range().end as usize];
        assert_eq!(desc.decode_payload(stored, 1024).unwrap(), vec![5, 2, 7]);

        // Miss via sync find_tile
        let missing = hdr
            .find_tile(TileCoord { z: 4, x: 15, y: 15 }, |r| {
                Ok(&archive[r.start as usize..r.end as usize])
            })
            .unwrap();
        assert!(missing.is_none());

        // Invalid coordinate rejected without invoking fetch
        let mut fetched = false;
        let bad_coord = hdr.find_tile(TileCoord { z: 32, x: 0, y: 0 }, |_| {
            fetched = true;
            Ok(&archive[..0])
        });
        assert!(matches!(bad_coord, Err(PmTilesError::InvalidTileCoord(_))));
        assert!(!fetched);

        // Truncated directory read rejected
        let truncated = hdr.find_tile(TileCoord { z: 4, x: 0, y: 0 }, |_| Ok(&[][..]));
        assert!(matches!(truncated, Err(PmTilesError::InvalidDirectory(_))));

        // Async hit, miss, and Fetch error preservation
        let async_desc = block_on_ready(hdr.find_tile_async(
            TileCoord { z: 4, x: 5, y: 2 },
            |r| core::future::ready(Ok::<_, &'static str>(&archive[r.start as usize..r.end as usize])),
        ))
        .unwrap()
        .expect("async tile should exist");
        assert_eq!(async_desc, desc);

        let async_miss = block_on_ready(hdr.find_tile_async(
            TileCoord { z: 4, x: 15, y: 15 },
            |r| core::future::ready(Ok::<_, &'static str>(&archive[r.start as usize..r.end as usize])),
        ))
        .unwrap();
        assert!(async_miss.is_none());

        let async_err = block_on_ready(hdr.find_tile_async(
            TileCoord { z: 4, x: 0, y: 0 },
            |_| core::future::ready(Err::<&[u8], _>("io timeout")),
        ));
        assert!(matches!(
            async_err,
            Err(LookupError::Fetch {
                range,
                source: "io timeout"
            }) if range.start == hdr.root_dir_offset && range.len() == hdr.root_dir_bytes
        ));

        // Leaf directory cycle exceeds MAX_LEAF_DEPTH
        let self_leaf = encode_uncompressed_directory(&[DirEntry {
            tile_id: 0,
            offset: 0,
            length: 16,
            run_length: 0,
        }])
        .unwrap();
        let leaf_len = self_leaf.len() as u64;
        let cyclic_dir = encode_uncompressed_directory(&[DirEntry {
            tile_id: 0,
            offset: 0,
            length: leaf_len,
            run_length: 0,
        }])
        .unwrap();
        let mut cyclic_hdr = test_header();
        cyclic_hdr.root_dir_offset = 127;
        cyclic_hdr.root_dir_bytes = cyclic_dir.len() as u64;
        cyclic_hdr.leaf_dirs_offset = 500;
        cyclic_hdr.leaf_dirs_bytes = cyclic_dir.len() as u64;

        let mut hops = 0usize;
        let cycle_err = cyclic_hdr.find_tile(TileCoord { z: 0, x: 0, y: 0 }, |_| {
            hops += 1;
            Ok(cyclic_dir.as_slice())
        });
        assert!(matches!(cycle_err, Err(PmTilesError::InvalidDirectory(_))));
        assert_eq!(hops, MAX_LEAF_DEPTH + 1);
    }
}
