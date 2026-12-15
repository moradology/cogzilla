#![forbid(unsafe_code)]
#![warn(missing_debug_implementations)]
#![warn(unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

//! PMTiles v3 parser, Hilbert curve mapper, directory decoder, and writer.
//!
//! Decodes PMTiles v3 headers, root/leaf directories, JSON metadata, and tile payloads over
//! arbitrary byte slices or caller-supplied sync/async range-read callbacks without tying
//! callers to a specific HTTP client, filesystem, or async runtime.
//!
//! # Where to Find Common Operations
//!
//! | Operation | Where to find it |
//! |---|---|
//! | Parse, validate, and encode 127-byte v3 headers | [`PmTilesHeader`], [`PmTilesHeader::parse`], [`PmTilesHeader::encode`], [`PMTILES_HEADER_LEN`], [`SPECULATIVE_OPEN_BYTES`] |
//! | Inspect archive bounds, compression, and tile format | [`PmTilesHeader::wgs84_bounds`], [`PmTilesHeader::tile_within_bounds`], [`Compression`], [`TileType`], [`xyz_wgs84_bounds`] |
//! | Checked sync & async tile lookup across root/leaf dirs | [`PmTilesHeader::find_tile`], [`PmTilesHeader::find_tile_async`], [`TileDescriptor`], [`TileDescriptor::decode_payload`], [`LookupError`] |
//! | Low-level directory decoding and single-step lookup | [`DirEntry`], [`DirLookup`], [`TileLookupStep`], [`parse_directory`], [`encode_directory`], [`lookup_entry`], [`lookup_tile_step`], [`resolve_tile`] |
//! | Bounded payload compression and decompression | [`compress_pmtiles_bytes`], [`decompress_pmtiles_bytes`] |
//! | Map between XYZ `(z, x, y)` and Hilbert `tile_id` | [`zxy_to_tile_id`], [`tile_id_to_zxy`], [`zoom_base_tile_id`] |
//! | Parse JSON metadata and detect terrain elevation encodings | [`PmTilesMetadata`], [`TerrainEncoding`], [`MAX_METADATA_BYTES`] |
//! | Build clustered PMTiles v3 archives in memory or streamed to disk | [`PmTilesBuilder`], [`PmTilesStreamWriter`] |
//! | Handle parsing, bounds, and size-cap errors | [`PmTilesError`] |
//!
//! # Example
//!
//! Build an in-memory PMTiles v3 archive, parse its header and metadata, look up a tile via
//! [`PmTilesHeader::find_tile`], and decode its payload (no external files or network required):
//!
//! ```
//! use cogzilla_pmtiles::{
//!     Compression, PmTilesBuilder, PmTilesHeader, PmTilesMetadata, TerrainEncoding, TileCoord, TileType,
//!     tile_id_to_zxy, zxy_to_tile_id,
//! };
//!
//! let mut builder = PmTilesBuilder::new(TileType::Png)
//!     .with_internal_compression(Compression::None)
//!     .with_tile_compression(Compression::None)
//!     .with_metadata(serde_json::json!({
//!         "name": "demo-dem",
//!         "encoding": "terrarium",
//!     }));
//! builder.add_tile(0, 0, 0, b"tile-bytes".to_vec())?;
//! let archive = builder.build()?;
//!
//! let hdr = PmTilesHeader::parse(&archive)?;
//! let meta_slice = &archive[hdr.json_metadata_offset as usize
//!     ..(hdr.json_metadata_offset + hdr.json_metadata_bytes) as usize];
//! let meta = PmTilesMetadata::from_compressed(meta_slice, hdr.internal_compression)?;
//! assert_eq!(meta.terrain_encoding, Some(TerrainEncoding::Terrarium));
//!
//! // Checked range-callback lookup resolves root and leaf directories automatically.
//! let tile = hdr
//!     .find_tile(TileCoord::new(0, 0, 0), |range| {
//!         Ok(&archive[range.start as usize..range.end as usize])
//!     })?
//!     .expect("tile (0, 0, 0) exists");
//! let raw = &archive[tile.range().start as usize..tile.range().end as usize];
//! assert_eq!(tile.decode_payload(raw, 1024)?, b"tile-bytes");
//!
//! // Hilbert curve coordinates round-trip bijectively.
//! let id = zxy_to_tile_id(4, 5, 3)?;
//! assert_eq!(tile_id_to_zxy(id)?, (4, 5, 3));
//! # Ok::<(), cogzilla_pmtiles::PmTilesError>(())
//! ```

pub mod directory;
pub mod header;
pub mod hilbert;
pub mod metadata;
pub mod writer;

use thiserror::Error;

pub use cogzilla_codec::TerrainEncoding;
pub use directory::{
    DirEntry, DirLookup, LookupError, MAX_DECOMPRESSED_DIR_BYTES, MAX_DIR_ENTRIES, MAX_LEAF_DEPTH,
    TileDescriptor, TileLookupStep, compress_pmtiles_bytes, decompress_pmtiles_bytes,
    encode_directory, encode_uncompressed_directory, lookup_entry, lookup_entry_byte_range,
    lookup_tile_step, parse_directory, parse_uncompressed_directory, resolve_dir_lookup,
    resolve_tile,
};
pub use header::{
    Compression, PMTILES_HEADER_LEN, PmTilesHeader, SPECULATIVE_OPEN_BYTES, TileType,
    xyz_wgs84_bounds,
};
pub use hilbert::{tile_id_to_zxy, zoom_base_tile_id, zxy_to_tile_id};
pub use metadata::{MAX_METADATA_BYTES, PmTilesMetadata};
pub use writer::{PmTilesBuilder, PmTilesStreamWriter};

pub use cogzilla_raster::{ByteRange, TileCoord};
pub use cogzilla_rt::ErrorKind;

/// Errors produced when parsing, validating, or building a PMTiles v3 archive.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PmTilesError {
    #[error("invalid PMTiles header: {0}")]
    InvalidHeader(String),
    #[error("unsupported PMTiles version {0} (expected v3)")]
    UnsupportedVersion(u8),
    #[error("unsupported PMTiles compression: {0:?}")]
    UnsupportedCompression(Compression),
    #[error("PMTiles compression failed: {0}")]
    Compress(String),
    #[error("PMTiles decompression failed: {0}")]
    Decompress(String),
    #[error("invalid PMTiles directory: {0}")]
    InvalidDirectory(String),
    #[error("invalid PMTiles JSON metadata: {0}")]
    InvalidMetadata(String),
    #[error("invalid PMTiles tile coordinate: {0}")]
    InvalidTileCoord(String),
    #[error("PMTiles payload exceeds limit ({actual} > {limit})")]
    SizeCapExceeded { limit: usize, actual: usize },
    #[error("PMTiles I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl PmTilesError {
    /// Classify this error into a high-level [`ErrorKind`] cause.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::InvalidHeader(_)
            | Self::Decompress(_)
            | Self::InvalidDirectory(_)
            | Self::InvalidMetadata(_) => ErrorKind::Corrupt,
            Self::UnsupportedVersion(_) | Self::UnsupportedCompression(_) => ErrorKind::Unsupported,
            Self::InvalidTileCoord(_) => ErrorKind::OutOfBounds,
            Self::SizeCapExceeded { .. } => ErrorKind::LimitExceeded,
            Self::Compress(_) => ErrorKind::Internal,
            Self::Io(_) => ErrorKind::Io,
        }
    }
}

#[cfg(test)]
mod tests;
