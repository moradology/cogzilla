//! Pure-Rust PMTiles v3 archive writer for tests, fixtures, and real-Earth demos.
//!
//! Produces clustered, Hilbert-sorted, run-length-merged PMTiles v3 archives, automatically
//! splitting into root + leaf directories whenever the compressed root directory exceeds
//! `max_root_bytes` (default `14_336` bytes so open fits inside the 16 KiB speculative GET).

use std::collections::HashMap;

use serde_json::Value;

use crate::PmTilesError;
use crate::directory::{DirEntry, compress_pmtiles_bytes, encode_directory};
use crate::header::{Compression, PMTILES_HEADER_LEN, PmTilesHeader, TileType, xyz_wgs84_bounds};
use crate::hilbert::zxy_to_tile_id;

const MAX_ROOT_BYTES: usize = 16_384 - PMTILES_HEADER_LEN;

/// Builder assembling a clustered PMTiles v3 binary archive in memory.
#[derive(Debug)]
pub struct PmTilesBuilder {
    tile_type: TileType,
    internal_compression: Compression,
    tile_compression: Compression,
    metadata: Value,
    tiles: Vec<(u64, Vec<u8>, u8, u32, u32)>,
    max_root_bytes: usize,
    deduplicate: bool,
}

impl PmTilesBuilder {
    pub fn new(tile_type: TileType) -> Self {
        Self {
            tile_type,
            internal_compression: Compression::Gzip,
            tile_compression: Compression::None,
            metadata: Value::Object(serde_json::Map::new()),
            tiles: Vec::new(),
            max_root_bytes: 14_336,
            deduplicate: true,
        }
    }

    pub fn with_internal_compression(mut self, comp: Compression) -> Self {
        self.internal_compression = comp;
        self
    }

    pub fn with_tile_compression(mut self, comp: Compression) -> Self {
        self.tile_compression = comp;
        self
    }

    pub fn with_metadata(mut self, metadata: Value) -> Self {
        self.metadata = metadata;
        self
    }

    /// Set the root splitting threshold in bytes, clamped to `16..=16_257`.
    pub fn with_max_root_bytes(mut self, max_root_bytes: usize) -> Self {
        self.max_root_bytes = max_root_bytes.clamp(16, MAX_ROOT_BYTES);
        self
    }

    pub fn with_deduplicate(mut self, deduplicate: bool) -> Self {
        self.deduplicate = deduplicate;
        self
    }

    /// Add one tile at WebMercator XYZ `(z, x, y)` with uncompressed raw tile payload `data`
    /// (automatically wrapped with `tile_compression` if non-`None`).
    pub fn add_tile(&mut self, z: u8, x: u32, y: u32, data: Vec<u8>) -> Result<(), PmTilesError> {
        let tile_id = zxy_to_tile_id(z, x, y)?;
        self.tiles.push((tile_id, data, z, x, y));
        Ok(())
    }

    /// Serialize all added tiles into a complete spec-compliant PMTiles v3 byte buffer.
    pub fn build(mut self) -> Result<Vec<u8>, PmTilesError> {
        if self.tiles.is_empty() {
            return Err(PmTilesError::InvalidHeader(
                "cannot build an empty PMTiles archive with zero tiles".into(),
            ));
        }
        self.tiles.sort_by_key(|t| t.0);

        let mut min_zoom = u8::MAX;
        let mut max_zoom = 0u8;
        let mut min_lon = f64::INFINITY;
        let mut min_lat = f64::INFINITY;
        let mut max_lon = f64::NEG_INFINITY;
        let mut max_lat = f64::NEG_INFINITY;

        let mut tile_data = Vec::new();
        let mut entries: Vec<DirEntry> = Vec::with_capacity(self.tiles.len());
        let mut content_map: HashMap<Vec<u8>, (u64, u64)> = HashMap::new();
        let mut addressed_tiles_count = 0u64;
        let mut tile_contents_count = 0u64;

        let mut previous_id = None;
        for (tile_id, raw_payload, z, x, y) in self.tiles {
            if previous_id.replace(tile_id) == Some(tile_id) {
                return Err(PmTilesError::InvalidDirectory(format!(
                    "duplicate tile_id {tile_id} ({z}/{x}/{y})"
                )));
            }
            min_zoom = min_zoom.min(z);
            max_zoom = max_zoom.max(z);
            let [w, s, e, n] = xyz_wgs84_bounds(z, x, y);
            min_lon = min_lon.min(w);
            min_lat = min_lat.min(s);
            max_lon = max_lon.max(e);
            max_lat = max_lat.max(n);

            let stored = compress_pmtiles_bytes(&raw_payload, self.tile_compression)?;
            let (offset, length) = if self.deduplicate {
                if let Some(&(off, len)) = content_map.get(&stored) {
                    (off, len)
                } else {
                    let off = tile_data.len() as u64;
                    let len = stored.len() as u64;
                    tile_data.extend_from_slice(&stored);
                    content_map.insert(stored, (off, len));
                    tile_contents_count += 1;
                    (off, len)
                }
            } else {
                let off = tile_data.len() as u64;
                let len = stored.len() as u64;
                tile_data.extend_from_slice(&stored);
                tile_contents_count += 1;
                (off, len)
            };

            addressed_tiles_count += 1;
            if let Some(last) = entries.last_mut()
                && last.offset == offset
                && last.length == length
                && last.tile_id + last.run_length == tile_id
            {
                last.run_length += 1;
            } else {
                entries.push(DirEntry {
                    tile_id,
                    offset,
                    length,
                    run_length: 1,
                });
            }
        }

        let tile_entries_count = entries.len() as u64;
        let meta_json = serde_json::to_vec(&self.metadata)
            .map_err(|e| PmTilesError::InvalidMetadata(e.to_string()))?;
        let compressed_meta = compress_pmtiles_bytes(&meta_json, self.internal_compression)?;

        // Build root directory; if larger than `max_root_bytes`, split into leaf directories.
        let mut leaf_dirs_bytes = Vec::new();
        let mut root_bytes = encode_directory(&entries, self.internal_compression)?;
        if root_bytes.len() > self.max_root_bytes && entries.len() > 1 {
            let mut leaf_size = entries.len().div_ceil(16).clamp(1, 4096);
            loop {
                leaf_dirs_bytes.clear();
                let mut root_entries = Vec::new();
                for chunk in entries.chunks(leaf_size) {
                    let leaf_enc = encode_directory(chunk, self.internal_compression)?;
                    let leaf_off = leaf_dirs_bytes.len() as u64;
                    let leaf_len = leaf_enc.len() as u64;
                    leaf_dirs_bytes.extend_from_slice(&leaf_enc);
                    root_entries.push(DirEntry {
                        tile_id: chunk[0].tile_id,
                        offset: leaf_off,
                        length: leaf_len,
                        run_length: 0,
                    });
                }
                let candidate_root = encode_directory(&root_entries, self.internal_compression)?;
                if candidate_root.len() <= self.max_root_bytes || leaf_size >= entries.len() {
                    root_bytes = candidate_root;
                    break;
                }
                leaf_size = leaf_size.saturating_mul(2).min(entries.len());
            }
        }

        let root_dir_offset = PMTILES_HEADER_LEN as u64;
        let root_dir_bytes = root_bytes.len() as u64;
        let json_metadata_offset = root_dir_offset + root_dir_bytes;
        let json_metadata_bytes = compressed_meta.len() as u64;
        let leaf_dirs_offset = json_metadata_offset + json_metadata_bytes;
        let leaf_dirs_len = leaf_dirs_bytes.len() as u64;
        let tile_data_offset = leaf_dirs_offset + leaf_dirs_len;
        let tile_data_len = tile_data.len() as u64;

        let header = PmTilesHeader {
            root_dir_offset,
            root_dir_bytes,
            json_metadata_offset,
            json_metadata_bytes,
            leaf_dirs_offset,
            leaf_dirs_bytes: leaf_dirs_len,
            tile_data_offset,
            tile_data_bytes: tile_data_len,
            addressed_tiles_count,
            tile_entries_count,
            tile_contents_count,
            clustered: true,
            internal_compression: self.internal_compression,
            tile_compression: self.tile_compression,
            tile_type: self.tile_type,
            min_zoom,
            max_zoom,
            min_lon_e7: (min_lon * 1e7).floor() as i32,
            min_lat_e7: (min_lat * 1e7).floor() as i32,
            max_lon_e7: (max_lon * 1e7).ceil() as i32,
            max_lat_e7: (max_lat * 1e7).ceil() as i32,
            center_zoom: ((min_zoom as u16 + max_zoom as u16) / 2) as u8,
            center_lon_e7: (0.5 * (min_lon + max_lon) * 1e7).round() as i32,
            center_lat_e7: (0.5 * (min_lat + max_lat) * 1e7).round() as i32,
        };

        let total_len = (tile_data_offset + tile_data_len) as usize;
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&header.encode());
        out.extend_from_slice(&root_bytes);
        out.extend_from_slice(&compressed_meta);
        out.extend_from_slice(&leaf_dirs_bytes);
        out.extend_from_slice(&tile_data);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::PmTilesMetadata;
    use cogzilla_raster::TileCoord;

    #[test]
    fn build_rejects_empty_archive_duplicate_tiles_and_invalid_coords() {
        assert!(matches!(
            PmTilesBuilder::new(TileType::Png).build(),
            Err(PmTilesError::InvalidHeader(_))
        ));

        let mut b = PmTilesBuilder::new(TileType::Png);
        assert!(matches!(
            b.add_tile(32, 0, 0, vec![1]),
            Err(PmTilesError::InvalidTileCoord(_))
        ));
        assert!(matches!(
            b.add_tile(1, 2, 0, vec![1]),
            Err(PmTilesError::InvalidTileCoord(_))
        ));

        b.add_tile(0, 0, 0, vec![1]).unwrap();
        b.add_tile(1, 0, 0, vec![1]).unwrap(); // merges into the run starting at ID 0
        b.add_tile(1, 0, 0, vec![2]).unwrap();
        assert!(matches!(b.build(), Err(PmTilesError::InvalidDirectory(msg))
            if msg.contains("duplicate tile_id 1")));
    }

    #[test]
    fn build_rejects_empty_stored_payload() {
        let mut b = PmTilesBuilder::new(TileType::Mvt).with_tile_compression(Compression::None);
        b.add_tile(0, 0, 0, vec![]).unwrap();
        assert!(matches!(b.build(), Err(PmTilesError::InvalidDirectory(_))));

        let mut b = PmTilesBuilder::new(TileType::Mvt).with_tile_compression(Compression::Gzip);
        b.add_tile(0, 0, 0, vec![]).unwrap();
        let hdr = PmTilesHeader::parse(&b.build().unwrap()).unwrap();
        assert!(hdr.tile_data_bytes > 0);
    }

    #[test]
    fn zoom_31_header_round_trips_and_accepts_its_tile() {
        let mut b = PmTilesBuilder::new(TileType::Png);
        b.add_tile(31, 0, 0, vec![1]).unwrap();
        let mut hdr = PmTilesHeader::parse(&b.build().unwrap()).unwrap();
        assert_eq!((hdr.min_zoom, hdr.max_zoom), (31, 31));
        assert!(hdr.tile_within_bounds(31, 0, 0));
        hdr.max_zoom = 32;
        assert!(matches!(
            PmTilesHeader::parse(&hdr.encode()),
            Err(PmTilesError::InvalidHeader(_))
        ));
        assert!(!hdr.tile_within_bounds(32, 0, 0));
    }

    #[test]
    fn polar_tile_bounds_round_outwards_and_center_rounds_to_nearest_e7() {
        let mut b = PmTilesBuilder::new(TileType::Png);
        b.add_tile(30, 0, 0, vec![1]).unwrap();
        let hdr = PmTilesHeader::parse(&b.build().unwrap()).unwrap();
        assert_eq!((hdr.min_lon_e7, hdr.max_lon_e7), (-1_800_000_000, -1_799_999_996));
        assert_eq!((hdr.min_lat_e7, hdr.max_lat_e7), (850_511_287, 850_511_288));
        assert_eq!((hdr.center_lon_e7, hdr.center_lat_e7), (-1_799_999_998, 850_511_288));
    }

    #[test]
    fn oversized_root_budget_still_keeps_root_in_first_16_kib() {
        let mut b = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_deduplicate(false)
            .with_max_root_bytes(20_000);
        for id in 0..4096 {
            let (z, x, y) = crate::tile_id_to_zxy(id).unwrap();
            b.add_tile(z, x, y, vec![1]).unwrap();
        }
        let hdr = PmTilesHeader::parse(&b.build().unwrap()).unwrap();
        assert!(hdr.root_dir_offset + hdr.root_dir_bytes <= 16_384);
        assert!(hdr.leaf_dirs_bytes > 0);
    }

    #[test]
    fn deduplicate_controls_content_sharing_and_run_length_merging() {
        let payload = b"uniform-ocean-tile".to_vec();

        // Deduplicated: 4 consecutive Hilbert tiles at z=1 collapse to 1 entry + 1 content blob.
        let mut dedup_builder = PmTilesBuilder::new(TileType::Webp)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_deduplicate(true);
        for (x, y) in [(0, 0), (0, 1), (1, 1), (1, 0)] {
            dedup_builder.add_tile(1, x, y, payload.clone()).unwrap();
        }
        let dedup_archive = dedup_builder.build().unwrap();
        let dedup_hdr = PmTilesHeader::parse(&dedup_archive).unwrap();
        assert_eq!(dedup_hdr.addressed_tiles_count, 4);
        assert_eq!(dedup_hdr.tile_contents_count, 1);
        assert_eq!(dedup_hdr.tile_entries_count, 1);
        assert_eq!(dedup_hdr.tile_data_bytes, payload.len() as u64);

        // Non-deduplicated: 4 distinct content blobs and 4 directory entries.
        let mut raw_builder = PmTilesBuilder::new(TileType::Webp)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_deduplicate(false);
        for (x, y) in [(0, 0), (0, 1), (1, 1), (1, 0)] {
            raw_builder.add_tile(1, x, y, payload.clone()).unwrap();
        }
        let raw_archive = raw_builder.build().unwrap();
        let raw_hdr = PmTilesHeader::parse(&raw_archive).unwrap();
        assert_eq!(raw_hdr.addressed_tiles_count, 4);
        assert_eq!(raw_hdr.tile_contents_count, 4);
        assert_eq!(raw_hdr.tile_entries_count, 4);
        assert_eq!(raw_hdr.tile_data_bytes, (payload.len() * 4) as u64);

        // Non-consecutive identical tiles with dedup=true share 1 content blob across 2 entries.
        let mut gap_builder = PmTilesBuilder::new(TileType::Webp)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_deduplicate(true);
        gap_builder.add_tile(1, 0, 0, payload.clone()).unwrap(); // tile_id = 1
        gap_builder.add_tile(1, 1, 0, payload.clone()).unwrap(); // tile_id = 4
        let gap_archive = gap_builder.build().unwrap();
        let gap_hdr = PmTilesHeader::parse(&gap_archive).unwrap();
        assert_eq!(gap_hdr.addressed_tiles_count, 2);
        assert_eq!(gap_hdr.tile_contents_count, 1);
        assert_eq!(gap_hdr.tile_entries_count, 2);
    }

    #[test]
    fn unsorted_insertion_sorts_by_hilbert_and_populates_header_and_metadata() {
        let mut b = PmTilesBuilder::new(TileType::Mvt)
            .with_internal_compression(Compression::Gzip)
            .with_tile_compression(Compression::Gzip)
            .with_metadata(serde_json::json!({"name": "multi-zoom", "format": "pbf"}));

        let tiles = [
            (4u8, 10u32, 6u32, b"tile-4-10-6".to_vec()),
            (2u8, 1u32, 2u32, b"tile-2-1-2".to_vec()),
            (4u8, 2u32, 1u32, b"tile-4-2-1".to_vec()),
            (2u8, 0u32, 0u32, b"tile-2-0-0".to_vec()),
        ];
        for (z, x, y, data) in &tiles {
            b.add_tile(*z, *x, *y, data.clone()).unwrap();
        }
        let archive = b.build().unwrap();
        let hdr = PmTilesHeader::parse(&archive).unwrap();

        assert!(hdr.clustered);
        assert_eq!(hdr.min_zoom, 2);
        assert_eq!(hdr.max_zoom, 4);
        assert_eq!(hdr.center_zoom, 3);
        assert_eq!(hdr.addressed_tiles_count, 4);

        let meta_slice = &archive[hdr.json_metadata_offset as usize
            ..(hdr.json_metadata_offset + hdr.json_metadata_bytes) as usize];
        let meta = PmTilesMetadata::from_compressed(meta_slice, hdr.internal_compression).unwrap();
        assert_eq!(meta.name.as_deref(), Some("multi-zoom"));
        assert_eq!(meta.format.as_deref(), Some("pbf"));

        for (z, x, y, expected) in &tiles {
            let desc = hdr
                .find_tile(TileCoord { z: *z, x: *x, y: *y }, |r| {
                    Ok(&archive[r.start as usize..r.end as usize])
                })
                .unwrap()
                .expect("inserted tile should be found");
            let stored = &archive[desc.range().start as usize..desc.range().end as usize];
            assert_eq!(&desc.decode_payload(stored, 1024).unwrap(), expected);
        }
    }

    #[test]
    fn small_max_root_bytes_clamps_and_splits_into_valid_leaf_directories() {
        let mut b = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_max_root_bytes(0); // clamps to 16

        for i in 0..32u32 {
            b.add_tile(5, i, i % 8, vec![i as u8, (i * 3) as u8]).unwrap();
        }
        let archive = b.build().unwrap();
        let hdr = PmTilesHeader::parse(&archive).unwrap();
        assert!(hdr.leaf_dirs_bytes > 0);

        for i in 0..32u32 {
            let desc = hdr
                .find_tile(TileCoord { z: 5, x: i, y: i % 8 }, |r| {
                    Ok(&archive[r.start as usize..r.end as usize])
                })
                .unwrap()
                .expect("tile in leaf directory");
            let stored = &archive[desc.range().start as usize..desc.range().end as usize];
            assert_eq!(desc.decode_payload(stored, 64).unwrap(), vec![i as u8, (i * 3) as u8]);
        }
    }
}
