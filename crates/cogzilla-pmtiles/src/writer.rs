//! Pure-Rust PMTiles v3 archive writer for tests, fixtures, and real-Earth demos.
//!
//! Produces clustered, Hilbert-sorted, run-length-merged PMTiles v3 archives, automatically
//! splitting into root + leaf directories whenever the compressed root directory exceeds
//! `max_root_bytes` (default `14_336` bytes so open fits inside the 16 KiB speculative GET).

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::Hasher;
use std::io::{self, Read, Seek, SeekFrom, Write};

use serde_json::Value;

use crate::PmTilesError;
use crate::directory::{DirEntry, MAX_DIR_ENTRIES, compress_pmtiles_bytes, encode_directory};
use crate::header::{
    Compression, PMTILES_HEADER_LEN, PmTilesHeader, TileType, check_root_dir_span, xyz_wgs84_bounds,
};
use crate::hilbert::{tile_id_to_zxy, zxy_to_tile_id};
use crate::metadata::{MAX_METADATA_BYTES, validate_archive_metadata};

const MAX_ROOT_BYTES: usize = 16_384 - PMTILES_HEADER_LEN;

fn empty_tile_error() -> PmTilesError {
    PmTilesError::InvalidDirectory(
        "empty (0-byte) tile payloads cannot be stored: PMTiles directory entries require a positive length".into(),
    )
}

/// An empty raw payload stores as 0 bytes only without tile compression.
fn reject_empty_stored_tile(raw_len: usize, comp: Compression) -> Result<(), PmTilesError> {
    if raw_len == 0 && comp == Compression::None {
        return Err(empty_tile_error());
    }
    Ok(())
}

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

    /// Set the root byte limit, clamped to `16..=16_257`.
    /// Writing fails if the root cannot fit even after splitting into leaves.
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
        reject_empty_stored_tile(data.len(), self.tile_compression)?;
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

        let tile_contents = if self.deduplicate {
            content_map.len()
        } else {
            addressed_tiles
        };
        let layout = ArchiveLayout {
            internal_compression: self.internal_compression,
            tile_compression: self.tile_compression,
            tile_type: self.tile_type,
            max_root_bytes: self.max_root_bytes,
            addressed_tiles: addressed_tiles as u64,
            tile_contents: tile_contents as u64,
            min_zoom,
            max_zoom,
            bounds: [min_lon, min_lat, max_lon, max_lat],
        };
        let (_, mut out) = layout.encode(&entries, &self.metadata, tile_data.len() as u64)?;
        out.extend_from_slice(&tile_data);
        Ok(out)
    }
}

/// Everything except tile payloads needed to lay out a v3 archive.
struct ArchiveLayout {
    internal_compression: Compression,
    tile_compression: Compression,
    tile_type: TileType,
    max_root_bytes: usize,
    addressed_tiles: u64,
    tile_contents: u64,
    min_zoom: u8,
    max_zoom: u8,
    bounds: [f64; 4],
}

impl ArchiveLayout {
    /// Encode `header | root_dir | metadata | leaf_dirs`; tile data (`tile_data_len` bytes)
    /// must follow immediately.
    fn encode(
        &self,
        entries: &[DirEntry],
        metadata: &Value,
        tile_data_len: u64,
    ) -> Result<(PmTilesHeader, Vec<u8>), PmTilesError> {
        validate_archive_metadata(metadata, self.tile_type)?;
        let comp = self.internal_compression;
        let meta_json = serde_json::to_vec(metadata)
            .map_err(|e| PmTilesError::InvalidMetadata(e.to_string()))?;
        if meta_json.len() > MAX_METADATA_BYTES {
            return Err(PmTilesError::SizeCapExceeded {
                limit: MAX_METADATA_BYTES,
                actual: meta_json.len(),
            });
        }
        let compressed_meta = compress_pmtiles_bytes(&meta_json, comp)?;

        // Entry limits apply to each directory, not to the entire archive.
        let mut leaf_dirs_bytes = Vec::new();
        let single_root = (entries.len() <= MAX_DIR_ENTRIES)
            .then(|| encode_directory(entries, comp))
            .transpose()?;
        let root_bytes = if let Some(root) = single_root
            && (root.len() <= self.max_root_bytes || entries.len() <= 1)
        {
            root
        } else {
            let max_leaf_size = entries.len().min(MAX_DIR_ENTRIES);
            let mut leaf_size = entries
                .len()
                .div_ceil(16)
                .clamp(1, 4096)
                .max(entries.len().div_ceil(MAX_DIR_ENTRIES))
                .min(max_leaf_size);
            loop {
                leaf_dirs_bytes.clear();
                let mut root_entries = Vec::new();
                for chunk in entries.chunks(leaf_size) {
                    let leaf_enc = encode_directory(chunk, comp)?;
                    root_entries.push(DirEntry {
                        tile_id: chunk[0].tile_id,
                        offset: leaf_dirs_bytes.len() as u64,
                        length: leaf_enc.len() as u64,
                        run_length: 0,
                    });
                    leaf_dirs_bytes.extend_from_slice(&leaf_enc);
                }
                let candidate_root = encode_directory(&root_entries, comp)?;
                if candidate_root.len() <= self.max_root_bytes || leaf_size >= max_leaf_size {
                    break candidate_root;
                }
                leaf_size = (leaf_size * 2).min(max_leaf_size);
            }
        };

        if root_bytes.len() > self.max_root_bytes {
            return Err(PmTilesError::InvalidDirectory(format!(
                "root directory requires {} bytes, exceeding max_root_bytes={}",
                root_bytes.len(),
                self.max_root_bytes
            )));
        }
        let root_dir_offset = PMTILES_HEADER_LEN as u64;
        check_root_dir_span(root_dir_offset, root_bytes.len() as u64)?;
        let json_metadata_offset = root_dir_offset + root_bytes.len() as u64;
        let leaf_dirs_offset = json_metadata_offset + compressed_meta.len() as u64;
        let tile_data_offset = leaf_dirs_offset + leaf_dirs_bytes.len() as u64;
        let [min_lon, min_lat, max_lon, max_lat] = self.bounds;
        let header = PmTilesHeader {
            root_dir_offset,
            root_dir_bytes: root_bytes.len() as u64,
            json_metadata_offset,
            json_metadata_bytes: compressed_meta.len() as u64,
            leaf_dirs_offset,
            leaf_dirs_bytes: leaf_dirs_bytes.len() as u64,
            tile_data_offset,
            tile_data_bytes: tile_data_len,
            addressed_tiles_count: self.addressed_tiles,
            tile_entries_count: entries.len() as u64,
            tile_contents_count: self.tile_contents,
            clustered: true,
            internal_compression: comp,
            tile_compression: self.tile_compression,
            tile_type: self.tile_type,
            min_zoom: self.min_zoom,
            max_zoom: self.max_zoom,
            min_lon_e7: (min_lon * 1e7).floor() as i32,
            min_lat_e7: (min_lat * 1e7).floor() as i32,
            max_lon_e7: (max_lon * 1e7).ceil() as i32,
            max_lat_e7: (max_lat * 1e7).ceil() as i32,
            center_zoom: ((self.min_zoom as u16 + self.max_zoom as u16) / 2) as u8,
            center_lon_e7: (0.5 * (min_lon + max_lon) * 1e7).round() as i32,
            center_lat_e7: (0.5 * (min_lat + max_lat) * 1e7).round() as i32,
        };

        let mut out = Vec::with_capacity(tile_data_offset as usize);
        out.extend_from_slice(&header.encode());
        out.extend_from_slice(&root_bytes);
        out.extend_from_slice(&compressed_meta);
        out.extend_from_slice(&leaf_dirs_bytes);
        Ok((header, out))
    }
}

/// Streaming PMTiles v3 writer with bounded memory.
///
/// Tiles arrive in strictly ascending `tile_id` order and their (tile-compressed) payloads are
/// appended to the `spill` scratch stream; only directory entries and a 128-bit content hash per
/// distinct payload stay in RAM. [`finish`](Self::finish) writes the canonical v3 section order
/// `header | root_dir | metadata | leaf_dirs | tile_data` to `out`, copying tile data from `spill`.
#[derive(Debug)]
pub struct PmTilesStreamWriter<W: Write, T: Read + Write + Seek = std::fs::File> {
    out: W,
    spill: T,
    spill_len: u64,
    entries: Vec<DirEntry>,
    content: HashMap<([u8; 16], u32), u64>,
    /// Set when a spill I/O error leaves the scratch stream in an unknown state.
    poisoned: bool,
    /// Distinct payloads written to `spill`.
    contents: u64,
    addressed: u64,
    zooms: Option<(u8, u8)>,
    extent: [f64; 4],
    bounds: Option<[f64; 4]>,
    tile_type: TileType,
    internal_compression: Compression,
    tile_compression: Compression,
    metadata: Value,
    max_root_bytes: usize,
}

/// Seeded SipHash-1-3 over `data`; two seeds give a 128-bit content fingerprint.
fn content_hash(data: &[u8]) -> [u8; 16] {
    let half = |seed: u64| {
        let mut h = DefaultHasher::new();
        h.write_u64(seed);
        h.write(data);
        h.finish().to_le_bytes()
    };
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&half(0x9E37_79B9_7F4A_7C15));
    out[8..].copy_from_slice(&half(0xC2B2_AE3D_27D4_EB4F));
    out
}

impl<W: Write, T: Read + Write + Seek> PmTilesStreamWriter<W, T> {
    /// Write the archive to `out`, staging tile payloads in the empty scratch stream `spill`.
    pub fn new(out: W, spill: T, tile_type: TileType) -> Self {
        Self {
            out,
            spill,
            spill_len: 0,
            entries: Vec::new(),
            content: HashMap::new(),
            poisoned: false,
            contents: 0,
            addressed: 0,
            zooms: None,
            extent: [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ],
            bounds: None,
            tile_type,
            internal_compression: Compression::Gzip,
            tile_compression: Compression::None,
            metadata: Value::Object(serde_json::Map::new()),
            max_root_bytes: 14_336,
        }
    }

    pub fn with_internal_compression(mut self, comp: Compression) -> Self {
        self.internal_compression = comp;
        self
    }

    /// Set the tile payload compression; errors once any tile has been added.
    pub fn with_tile_compression(mut self, comp: Compression) -> Result<Self, PmTilesError> {
        if self.addressed > 0 {
            return Err(PmTilesError::InvalidHeader(
                "tile compression cannot change after tiles were added".into(),
            ));
        }
        self.tile_compression = comp;
        Ok(self)
    }

    pub fn with_metadata(mut self, metadata: Value) -> Self {
        self.metadata = metadata;
        self
    }

    /// Header WGS84 bounds `[min_lon, min_lat, max_lon, max_lat]`; defaults to the union of
    /// added tile extents.
    /// Longitudes are clamped to `[-180, 180]` and latitudes to `[-90, 90]`.
    /// [`Self::finish`] rejects non-finite coordinates and bounds with non-positive
    /// width or height after clamping.
    pub fn with_bounds(mut self, bounds: [f64; 4]) -> Self {
        self.bounds = Some(bounds);
        self
    }

    /// Set the root byte limit, clamped to `16..=16_257`.
    /// Writing fails if the root cannot fit even after splitting into leaves.
    pub fn with_max_root_bytes(mut self, max_root_bytes: usize) -> Self {
        self.max_root_bytes = max_root_bytes.clamp(16, MAX_ROOT_BYTES);
        self
    }

    /// Append one tile; `tile_id` must be strictly greater than every previous one.
    ///
    /// A spill I/O failure poisons the writer: every later `add_tile`/`finish` errors.
    pub fn add_tile(&mut self, tile_id: u64, data: &[u8]) -> Result<(), PmTilesError> {
        self.check_poisoned()?;
        let (z, x, y) = tile_id_to_zxy(tile_id)?;
        if let Some(last) = self.entries.last()
            && tile_id < last.tile_id + last.run_length
        {
            return Err(PmTilesError::InvalidTileCoord(format!(
                "tile_id {tile_id} is not strictly ascending (after {})",
                last.tile_id + last.run_length - 1
            )));
        }
        let stored = compress_pmtiles_bytes(data, self.tile_compression)?;
        if stored.is_empty() {
            return Err(empty_tile_error());
        }
        let length = u32::try_from(stored.len()).map_err(|_| PmTilesError::SizeCapExceeded {
            limit: u32::MAX as usize,
            actual: stored.len(),
        })?;
        let offset = match self.stage(&stored, length) {
            Ok(off) => off,
            Err(e) => {
                self.poisoned = true;
                return Err(e);
            }
        };
        self.addressed += 1;
        self.zooms = Some(self.zooms.map_or((z, z), |(lo, hi)| (lo.min(z), hi.max(z))));
        let [w, s, e, n] = xyz_wgs84_bounds(z, x, y);
        let ext = &mut self.extent;
        *ext = [ext[0].min(w), ext[1].min(s), ext[2].max(e), ext[3].max(n)];
        let length = u64::from(length);
        if let Some(last) = self.entries.last_mut()
            && last.offset == offset
            && last.length == length
            && last.tile_id + last.run_length == tile_id
        {
            last.run_length += 1;
        } else {
            self.entries.push(DirEntry {
                tile_id,
                offset,
                length,
                run_length: 1,
            });
        }
        Ok(())
    }

    /// Spill offset of `stored`: an existing byte-identical payload, or a fresh append.
    fn stage(&mut self, stored: &[u8], length: u32) -> Result<u64, PmTilesError> {
        let key = (content_hash(stored), length);
        if let Some(&off) = self.content.get(&key) {
            // Verify on hit so a hash collision can never alias two different payloads.
            let mut existing = vec![0u8; stored.len()];
            self.spill.seek(SeekFrom::Start(off))?;
            self.spill.read_exact(&mut existing)?;
            self.spill.seek(SeekFrom::Start(self.spill_len))?;
            if existing == stored {
                return Ok(off);
            }
        }
        let off = self.spill_len;
        self.spill.write_all(stored)?;
        self.spill_len += u64::from(length);
        self.contents += 1;
        self.content.entry(key).or_insert(off);
        Ok(off)
    }

    fn check_poisoned(&self) -> Result<(), PmTilesError> {
        if self.poisoned {
            return Err(PmTilesError::Io(io::Error::other(
                "PMTiles stream writer is poisoned by an earlier spill I/O error",
            )));
        }
        Ok(())
    }

    /// Number of tiles added so far.
    pub fn addressed_tiles(&self) -> u64 {
        self.addressed
    }

    /// Write directories, metadata, and staged tile data to the output; returns the output
    /// writer and the encoded header.
    pub fn finish(mut self) -> Result<(W, PmTilesHeader), PmTilesError> {
        self.check_poisoned()?;
        let Some((min_zoom, max_zoom)) = self.zooms else {
            return Err(PmTilesError::InvalidHeader(
                "cannot build an empty PMTiles archive with zero tiles".into(),
            ));
        };
        let bounds = if let Some([w, s, e, n]) = self.bounds {
            let lon = |v: f64| v.clamp(-180.0, 180.0);
            let lat = |v: f64| v.clamp(-90.0, 90.0);
            if ![w, s, e, n].into_iter().all(f64::is_finite) || lon(w) >= lon(e) || lat(s) >= lat(n)
            {
                return Err(PmTilesError::InvalidHeader(
                    "bounds must be finite with west < east and south < north after clamping"
                        .into(),
                ));
            }
            [lon(w), lat(s), lon(e), lat(n)]
        } else {
            self.extent
        };
        let layout = ArchiveLayout {
            internal_compression: self.internal_compression,
            tile_compression: self.tile_compression,
            tile_type: self.tile_type,
            max_root_bytes: self.max_root_bytes,
            addressed_tiles: self.addressed,
            tile_contents: self.contents,
            min_zoom,
            max_zoom,
            bounds,
        };
        let (header, dirs) = layout.encode(&self.entries, &self.metadata, self.spill_len)?;
        self.out.write_all(&dirs)?;
        self.spill.flush()?;
        self.spill.seek(SeekFrom::Start(0))?;
        let copied = io::copy(&mut (&mut self.spill).take(self.spill_len), &mut self.out)?;
        if copied != self.spill_len {
            return Err(PmTilesError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("tile spill truncated: {copied} of {} bytes", self.spill_len),
            )));
        }
        self.out.flush()?;
        Ok((self.out, header))
    }
}

#[cfg(test)]
mod tests;
