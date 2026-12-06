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

        let addressed_tiles = self.tiles.len();
        let mut tile_data = Vec::new();
        let mut entries: Vec<DirEntry> = Vec::with_capacity(addressed_tiles);
        let mut content_map: HashMap<Vec<u8>, (u64, u64)> = HashMap::new();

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
                    (off, len)
                }
            } else {
                let off = tile_data.len() as u64;
                let len = stored.len() as u64;
                tile_data.extend_from_slice(&stored);
                (off, len)
            };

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

        let tile_contents = if self.deduplicate {
            content_map.len()
        } else {
            addressed_tiles
        };
        let header = PmTilesHeader {
            root_dir_offset,
            root_dir_bytes,
            json_metadata_offset,
            json_metadata_bytes,
            leaf_dirs_offset,
            leaf_dirs_bytes: leaf_dirs_len,
            tile_data_offset,
            tile_data_bytes: tile_data_len,
            addressed_tiles_count: addressed_tiles as u64,
            tile_entries_count,
            tile_contents_count: tile_contents as u64,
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
mod tests;
