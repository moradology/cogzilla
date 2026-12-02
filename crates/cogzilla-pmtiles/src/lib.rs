#![forbid(unsafe_code)]
#![warn(missing_debug_implementations)]
#![warn(unreachable_pub)]
#![cfg_attr(not(test), warn(clippy::unwrap_used, clippy::expect_used))]

//! Pure-Rust, IO-free PMTiles v3 parser, Hilbert curve mapper, directory decoder, and writer.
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
//! | Build clustered PMTiles v3 archives in memory | [`PmTilesBuilder`] |
//! | Handle parsing, bounds, and size-cap errors | [`PmTilesError`] |
//!
//! # Example
//!
//! Build an in-memory PMTiles v3 archive, parse its header and metadata, look up a tile via
//! [`PmTilesHeader::find_tile`], and decode its payload (no external files or network required):
//!
//! ```
//! use cogzilla_pmtiles::{
//!     Compression, PmTilesBuilder, PmTilesHeader, PmTilesMetadata, TerrainEncoding, TileType,
//!     tile_id_to_zxy, zxy_to_tile_id,
//! };
//! use cogzilla_raster::TileCoord;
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
//!     .find_tile(TileCoord { z: 0, x: 0, y: 0 }, |range| {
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
pub use writer::PmTilesBuilder;

/// High-level cause classification for [`PmTilesError`] and [`LookupError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Malformed or invalid caller input.
    InvalidInput,
    /// Requested object or entry does not exist.
    NotFound,
    /// Tile coordinate or zoom level falls outside the PMTiles v3 range.
    OutOfBounds,
    /// Access refused by policy or authorization.
    Forbidden,
    /// Archive version or compression algorithm is not supported.
    Unsupported,
    /// Payload or directory exceeded a configured size cap.
    LimitExceeded,
    /// Remote origin or upstream service failed.
    Upstream,
    /// Request or upstream operation timed out.
    Timeout,
    /// Archive header, directory, metadata, or compressed stream is structurally corrupt or truncated.
    Corrupt,
    /// Underlying range-read or I/O callback failed.
    Io,
    /// Unexpected internal error.
    Internal,
}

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
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hilbert_curve_matches_pmtiles_v3_spec_vectors_and_roundtrips() {
        assert_eq!(zxy_to_tile_id(0, 0, 0).unwrap(), 0);
        assert_eq!(zxy_to_tile_id(1, 0, 0).unwrap(), 1);
        assert_eq!(zxy_to_tile_id(1, 0, 1).unwrap(), 2);
        assert_eq!(zxy_to_tile_id(1, 1, 1).unwrap(), 3);
        assert_eq!(zxy_to_tile_id(1, 1, 0).unwrap(), 4);
        assert_eq!(zxy_to_tile_id(2, 0, 0).unwrap(), 5);

        for z in 0..=5u8 {
            let n = 1u32 << z;
            for x in 0..n {
                for y in 0..n {
                    let id = zxy_to_tile_id(z, x, y).unwrap();
                    assert_eq!(tile_id_to_zxy(id).unwrap(), (z, x, y));
                }
            }
        }
        // High-zoom check (z=22)
        let id22 = zxy_to_tile_id(22, 673_421, 1_482_110).unwrap();
        assert_eq!(tile_id_to_zxy(id22).unwrap(), (22, 673_421, 1_482_110));
    }

    #[test]
    fn builder_and_reader_roundtrip_across_compressions_runs_and_leaf_dirs() {
        for comp in [Compression::None, Compression::Gzip, Compression::Brotli, Compression::Zstd] {
            let mut b = PmTilesBuilder::new(TileType::Png)
                .with_internal_compression(comp)
                .with_tile_compression(comp)
                .with_metadata(serde_json::json!({
                    "name": "test-terrarium",
                    "encoding": "terrarium"
                }))
                .with_max_root_bytes(32); // force leaf directories!

            // Add 256 tiles at z=5 (with varied lengths so gzip/zstd/brotli dirs exceed 32 B)
            let identical = vec![1, 2, 3, 4];
            for x in 0..16u32 {
                for y in 0..16u32 {
                    let payload = if x < 4 {
                        identical.clone()
                    } else {
                        let extra_len = ((x * 17 + y * 31) % 29) as usize;
                        let mut v = vec![x as u8, y as u8, 99, 100];
                        v.resize(4 + extra_len, (x ^ y) as u8);
                        v
                    };
                    b.add_tile(5, x, y, payload).unwrap();
                }
            }
            let archive = b.build().unwrap();
            let hdr = PmTilesHeader::parse(&archive).unwrap();
            assert_eq!(hdr.tile_type, TileType::Png);
            assert_eq!(hdr.internal_compression, comp);
            assert_eq!(hdr.tile_compression, comp);
            assert_eq!(hdr.addressed_tiles_count, 256);
            assert!(hdr.leaf_dirs_bytes > 0, "expected leaf dirs for {comp:?}");

            let meta_slice = &archive[hdr.json_metadata_offset as usize
                ..(hdr.json_metadata_offset + hdr.json_metadata_bytes) as usize];
            let meta = PmTilesMetadata::from_compressed(meta_slice, hdr.internal_compression).unwrap();
            assert_eq!(meta.terrain_encoding, Some(TerrainEncoding::Terrarium));

            let root_slice = &archive[hdr.root_dir_offset as usize
                ..(hdr.root_dir_offset + hdr.root_dir_bytes) as usize];
            let root = parse_directory(root_slice, hdr.internal_compression).unwrap();

            for x in 0..16u32 {
                for y in 0..16u32 {
                    let tid = zxy_to_tile_id(5, x, y).unwrap();
                    let (off, len) = match lookup_entry(&root, tid) {
                        DirLookup::Tile { offset, length } => (offset, length),
                        DirLookup::Leaf { offset, length } => {
                            let ls = (hdr.leaf_dirs_offset + offset) as usize;
                            let leaf = parse_directory(&archive[ls..ls + length as usize], hdr.internal_compression).unwrap();
                            match lookup_entry(&leaf, tid) {
                                DirLookup::Tile { offset, length } => (offset, length),
                                other => panic!("expected tile in leaf for {x},{y}, got {other:?}"),
                            }
                        }
                        DirLookup::Missing => panic!("missing tile {x},{y}"),
                    };
                    let ts = (hdr.tile_data_offset + off) as usize;
                    let dec = decompress_pmtiles_bytes(
                        &archive[ts..ts + len as usize],
                        hdr.tile_compression,
                        1024 * 1024,
                    )
                    .unwrap();
                    if x < 4 {
                        assert_eq!(dec, identical);
                    } else {
                        let extra_len = ((x * 17 + y * 31) % 29) as usize;
                        let mut expected = vec![x as u8, y as u8, 99, 100];
                        expected.resize(4 + extra_len, (x ^ y) as u8);
                        assert_eq!(dec, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn hostile_header_and_directory_caps_reject_safely() {
        let mut bad_magic = [0u8; 127];
        bad_magic[0..7].copy_from_slice(b"NotPMT!");
        assert!(PmTilesHeader::parse(&bad_magic).is_err());

        // Hostile directory declaring 10_000_000 entries in 10 bytes must reject without OOM.
        let mut bad_dir = Vec::new();
        crate::directory::write_varint(&mut bad_dir, 10_000_000);
        assert!(parse_uncompressed_directory(&bad_dir).is_err());
    }

    #[test]
    fn compression_other_one_normalizes_in_codec_helpers() {
        let payload = b"hello pmtiles";
        let encoded = compress_pmtiles_bytes(payload, Compression::Other(1)).unwrap();
        assert_eq!(encoded, payload);
        let decoded = decompress_pmtiles_bytes(&encoded, Compression::Other(1), 64).unwrap();
        assert_eq!(decoded, payload);
        assert!(matches!(
            decompress_pmtiles_bytes(payload, Compression::Other(99), 64),
            Err(PmTilesError::UnsupportedCompression(Compression::Other(99)))
        ));
    }

    #[test]
    fn lookup_entry_byte_range_and_tile_step_use_distinct_base_offsets() {
        let mut b = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_max_root_bytes(16); // force leaf directories
        for x in 0..8u32 {
            for y in 0..8u32 {
                b.add_tile(4, x, y, vec![x as u8, y as u8, 42]).unwrap();
            }
        }
        let archive = b.build().unwrap();
        let hdr = PmTilesHeader::parse(&archive).unwrap();
        assert!(hdr.leaf_dirs_bytes > 0);
        assert_ne!(hdr.leaf_dirs_offset, hdr.tile_data_offset);

        let root = parse_directory(
            &archive[hdr.root_dir_offset as usize..(hdr.root_dir_offset + hdr.root_dir_bytes) as usize],
            hdr.internal_compression,
        )
        .unwrap();

        // Verify lookup_entry_byte_range directly on a leaf entry vs tile entry.
        let leaf_entry = root.iter().find(|e| e.run_length == 0).expect("expected leaf entry");
        assert_eq!(
            lookup_entry_byte_range(&hdr, leaf_entry).unwrap(),
            TileLookupStep::Leaf {
                start: hdr.leaf_dirs_offset + leaf_entry.offset,
                end: hdr.leaf_dirs_offset + leaf_entry.offset + leaf_entry.length,
            }
        );

        // End-to-end lookup using lookup_tile_step never touches base offsets manually.
        let tid = zxy_to_tile_id(4, 5, 3).unwrap();
        let tile_range = match lookup_tile_step(&hdr, &root, tid).unwrap() {
            TileLookupStep::Tile { start, end } => (start, end),
            TileLookupStep::Leaf { start, end } => {
                let leaf = parse_directory(
                    &archive[start as usize..end as usize],
                    hdr.internal_compression,
                )
                .unwrap();
                match lookup_tile_step(&hdr, &leaf, tid).unwrap() {
                    TileLookupStep::Tile { start, end } => (start, end),
                    other => panic!("expected Tile in leaf, got {other:?}"),
                }
            }
            TileLookupStep::Missing => panic!("expected tile (4, 5, 3)"),
        };
        assert_eq!(
            &archive[tile_range.0 as usize..tile_range.1 as usize],
            &[5u8, 3u8, 42u8]
        );

        // Out-of-bounds entry past tile_data_bytes is rejected safely.
        let oob_entry = DirEntry {
            tile_id: 0,
            offset: hdr.tile_data_bytes,
            length: 4,
            run_length: 1,
        };
        assert!(matches!(
            lookup_entry_byte_range(&hdr, &oob_entry),
            Err(PmTilesError::InvalidDirectory(_))
        ));

        // Zero-length tile entry resolves to Missing.
        let empty_tile = DirEntry {
            tile_id: 0,
            offset: 0,
            length: 0,
            run_length: 1,
        };
        assert_eq!(
            lookup_entry_byte_range(&hdr, &empty_tile).unwrap(),
            TileLookupStep::Missing
        );
    }

    #[test]
    fn resolve_tile_checks_overflow_bounds_and_leaf_entries() {
        let mut hdr = PmTilesHeader {
            root_dir_offset: 127,
            root_dir_bytes: 16,
            json_metadata_offset: 0,
            json_metadata_bytes: 0,
            leaf_dirs_offset: 0,
            leaf_dirs_bytes: 0,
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
            max_zoom: 0,
            min_lon_e7: -180_0000000,
            min_lat_e7: -85_0000000,
            max_lon_e7: 180_0000000,
            max_lat_e7: 85_0000000,
            center_zoom: 0,
            center_lon_e7: 0,
            center_lat_e7: 0,
        };

        // Valid tile entry resolves to (tile_data_offset + offset, length).
        let ok_entry = DirEntry {
            tile_id: 0,
            offset: 20,
            length: 80,
            run_length: 1,
        };
        assert_eq!(resolve_tile(&hdr, &ok_entry).unwrap(), (1020, 80));

        // Leaf pointer (run_length == 0) is rejected.
        let leaf_entry = DirEntry {
            tile_id: 0,
            offset: 0,
            length: 16,
            run_length: 0,
        };
        assert!(matches!(
            resolve_tile(&hdr, &leaf_entry),
            Err(PmTilesError::InvalidDirectory(_))
        ));

        // Entry extending past header.tile_data_bytes is rejected.
        let past_section = DirEntry {
            tile_id: 0,
            offset: 450,
            length: 100,
            run_length: 1,
        };
        assert!(matches!(
            resolve_tile(&hdr, &past_section),
            Err(PmTilesError::InvalidDirectory(_))
        ));

        // Relative offset + length overflow is rejected.
        let rel_overflow = DirEntry {
            tile_id: 0,
            offset: u64::MAX - 10,
            length: 20,
            run_length: 1,
        };
        assert!(matches!(
            resolve_tile(&hdr, &rel_overflow),
            Err(PmTilesError::InvalidDirectory(_))
        ));

        // Absolute tile_data_offset + entry.offset overflow is rejected (even when tile_data_bytes == 0).
        hdr.tile_data_offset = u64::MAX - 5;
        hdr.tile_data_bytes = 0;
        let abs_off_overflow = DirEntry {
            tile_id: 0,
            offset: 10,
            length: 4,
            run_length: 1,
        };
        assert!(matches!(
            resolve_tile(&hdr, &abs_off_overflow),
            Err(PmTilesError::InvalidDirectory(_))
        ));

        // Absolute start + length overflow is rejected.
        let abs_end_overflow = DirEntry {
            tile_id: 0,
            offset: 2,
            length: 10,
            run_length: 1,
        };
        assert!(matches!(
            resolve_tile(&hdr, &abs_end_overflow),
            Err(PmTilesError::InvalidDirectory(_))
        ));
    }

    #[test]
    fn pmtiles_error_kind_classifies_every_variant() {
        assert_eq!(
            PmTilesError::InvalidHeader("bad magic".into()).kind(),
            ErrorKind::Corrupt
        );
        assert_eq!(
            PmTilesError::UnsupportedVersion(2).kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            PmTilesError::UnsupportedCompression(Compression::Other(99)).kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            PmTilesError::Decompress("truncated gzip".into()).kind(),
            ErrorKind::Corrupt
        );
        assert_eq!(
            PmTilesError::InvalidDirectory("varint overflow".into()).kind(),
            ErrorKind::Corrupt
        );
        assert_eq!(
            PmTilesError::InvalidMetadata("not JSON object".into()).kind(),
            ErrorKind::Corrupt
        );
        assert_eq!(
            PmTilesError::InvalidTileCoord("zoom 32 out of range".into()).kind(),
            ErrorKind::OutOfBounds
        );
        assert_eq!(
            PmTilesError::SizeCapExceeded {
                limit: 1024,
                actual: 2048,
            }
            .kind(),
            ErrorKind::LimitExceeded
        );
    }

    #[test]
    fn lookup_error_kind_classifies_every_variant() {
        let range = cogzilla_raster::ByteRange::from_start_end(127, 256).unwrap();
        let fetch_err: LookupError<&'static str> = LookupError::Fetch {
            range,
            source: "connection reset",
        };
        assert_eq!(fetch_err.kind(), ErrorKind::Io);

        let wrapped_corrupt: LookupError<&'static str> =
            LookupError::PmTiles(PmTilesError::InvalidDirectory("bad dir".into()));
        assert_eq!(wrapped_corrupt.kind(), ErrorKind::Corrupt);

        let wrapped_unsupported: LookupError<&'static str> =
            LookupError::PmTiles(PmTilesError::UnsupportedVersion(2));
        assert_eq!(wrapped_unsupported.kind(), ErrorKind::Unsupported);

        let wrapped_oob: LookupError<&'static str> =
            LookupError::PmTiles(PmTilesError::InvalidTileCoord("z=32".into()));
        assert_eq!(wrapped_oob.kind(), ErrorKind::OutOfBounds);

        let wrapped_cap: LookupError<&'static str> = LookupError::PmTiles(
            PmTilesError::SizeCapExceeded {
                limit: 64,
                actual: 128,
            },
        );
        assert_eq!(wrapped_cap.kind(), ErrorKind::LimitExceeded);
    }
}
