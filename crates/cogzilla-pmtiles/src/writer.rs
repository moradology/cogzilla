//! Pure-Rust PMTiles v3 archive writers:
//! - [`PmTilesBuilder`]: in-memory builder for small fixtures and tests.
//! - [`StreamingPmTilesWriter`]: bounded-RAM Hilbert-order streaming writer for 100k–10M+ tile
//!   archives using a temporary payload file, 24-byte [`DirRun`] entries, and 128-bit content-hash
//!   deduplication.
//!
//! Both writers share directory-splitting and header-assembly helpers so they produce identical,
//! clustered, spec-compliant PMTiles v3 archives with root directories `<= max_root_bytes`
//! (default `14_336` bytes so open fits inside the 16 KiB speculative GET).

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::PmTilesError;
use crate::directory::{
    DirEntry, DirRow, compress_pmtiles_bytes, encode_directory_rows,
};
use crate::header::{Compression, PMTILES_HEADER_LEN, PmTilesHeader, TileType, xyz_wgs84_bounds};
use crate::hilbert::zxy_to_tile_id;

const DEFAULT_MAX_ROOT_BYTES: usize = 14_336;
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Compact 24-byte directory run entry used during streaming archive assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DirRun {
    tile_id: u64,
    offset: u64,
    length: u32,
    run_length: u32,
}

const _: () = assert!(std::mem::size_of::<DirRun>() == 24);

impl DirRow for DirRun {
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
        self.length as u64
    }
    #[inline]
    fn run_length(&self) -> u64 {
        self.run_length as u64
    }
}

/// Fast zero-overhead hasher for `[u8; 16]` truncated SHA-256 keys (already uniformly distributed).
#[derive(Clone, Default)]
struct Identity128BuildHasher;

#[derive(Default)]
struct Identity128Hasher(u64);

impl Hasher for Identity128Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        if bytes.len() >= 8 {
            self.0 = u64::from_ne_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
        } else {
            let mut acc = 0u64;
            for (i, &b) in bytes.iter().enumerate() {
                acc |= (b as u64) << (i * 8);
            }
            self.0 = acc;
        }
    }
}

impl BuildHasher for Identity128BuildHasher {
    type Hasher = Identity128Hasher;
    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        Identity128Hasher::default()
    }
}

/// RAII guard deleting a temporary file on drop unless explicitly disarmed.
struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn create_unique_temp_file(dir: &Path, tag: &str) -> Result<(File, TempFileGuard), PmTilesError> {
    if !dir.as_os_str().is_empty() {
        std::fs::create_dir_all(dir)?;
    }
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!(".cogzilla-pmtiles-{pid}-{seq}.{tag}.tmp"));
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => return Ok((file, TempFileGuard::new(path))),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(PmTilesError::Io(e)),
        }
    }
    Err(PmTilesError::Io(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "failed to allocate unique temporary file for PMTiles writer",
    )))
}

#[derive(Clone, Copy, Debug)]
struct BoundsTracker {
    min_zoom: u8,
    max_zoom: u8,
    min_lon: f64,
    min_lat: f64,
    max_lon: f64,
    max_lat: f64,
}

impl Default for BoundsTracker {
    fn default() -> Self {
        Self {
            min_zoom: u8::MAX,
            max_zoom: 0,
            min_lon: f64::INFINITY,
            min_lat: f64::INFINITY,
            max_lon: f64::NEG_INFINITY,
            max_lat: f64::NEG_INFINITY,
        }
    }
}

impl BoundsTracker {
    #[inline]
    fn record_tile(&mut self, z: u8, x: u32, y: u32) {
        self.min_zoom = self.min_zoom.min(z);
        self.max_zoom = self.max_zoom.max(z);
        let [w, s, e, n] = xyz_wgs84_bounds(z, x, y);
        self.min_lon = self.min_lon.min(w);
        self.min_lat = self.min_lat.min(s);
        self.max_lon = self.max_lon.max(e);
        self.max_lat = self.max_lat.max(n);
    }
}

#[inline]
fn clamp_e7(deg: f64) -> i32 {
    (deg * 1e7)
        .round()
        .clamp(i32::MIN as f64, i32::MAX as f64) as i32
}

/// Encode sorted directory rows into `(root_dir_bytes, leaf_dirs_bytes)`, automatically splitting
/// into leaf directories whenever the compressed root directory exceeds `max_root_bytes`.
fn encode_root_and_leaves<T: DirRow>(
    entries: &[T],
    internal_compression: Compression,
    max_root_bytes: usize,
) -> Result<(Vec<u8>, Vec<u8>), PmTilesError> {
    let mut leaf_dirs_bytes = Vec::new();
    let mut root_bytes = encode_directory_rows(entries, internal_compression)?;
    if root_bytes.len() > max_root_bytes && entries.len() > 1 {
        let mut leaf_size = entries.len().div_ceil(16).clamp(1, 4096);
        loop {
            leaf_dirs_bytes.clear();
            let mut root_entries = Vec::new();
            for chunk in entries.chunks(leaf_size) {
                let leaf_enc = encode_directory_rows(chunk, internal_compression)?;
                let leaf_off = leaf_dirs_bytes.len() as u64;
                let leaf_len = leaf_enc.len() as u64;
                leaf_dirs_bytes.extend_from_slice(&leaf_enc);
                root_entries.push(DirEntry {
                    tile_id: chunk[0].tile_id(),
                    offset: leaf_off,
                    length: leaf_len,
                    run_length: 0,
                });
            }
            let candidate_root = encode_directory_rows(&root_entries, internal_compression)?;
            if candidate_root.len() <= max_root_bytes || leaf_size >= entries.len() {
                root_bytes = candidate_root;
                break;
            }
            leaf_size = leaf_size.saturating_mul(2).min(entries.len());
        }
    }
    Ok((root_bytes, leaf_dirs_bytes))
}

struct HeaderParams {
    root_dir_bytes: u64,
    json_metadata_bytes: u64,
    leaf_dirs_bytes: u64,
    tile_data_bytes: u64,
    addressed_tiles_count: u64,
    tile_entries_count: u64,
    tile_contents_count: u64,
    internal_compression: Compression,
    tile_compression: Compression,
    tile_type: TileType,
    min_zoom: u8,
    max_zoom: u8,
    bounds: [f64; 4],
    center: Option<[f64; 3]>,
}

fn build_pmtiles_header(params: HeaderParams) -> PmTilesHeader {
    let root_dir_offset = PMTILES_HEADER_LEN as u64;
    let json_metadata_offset = root_dir_offset + params.root_dir_bytes;
    let leaf_dirs_offset = json_metadata_offset + params.json_metadata_bytes;
    let tile_data_offset = leaf_dirs_offset + params.leaf_dirs_bytes;

    let [min_lon, min_lat, max_lon, max_lat] = params.bounds;
    let (center_lon, center_lat, center_zoom) = if let Some([clon, clat, cz]) = params.center {
        let z = if cz.is_finite() {
            cz.round().clamp(params.min_zoom as f64, params.max_zoom as f64) as u8
        } else {
            ((params.min_zoom as u16 + params.max_zoom as u16) / 2) as u8
        };
        (clon, clat, z)
    } else {
        (
            0.5 * (min_lon + max_lon),
            0.5 * (min_lat + max_lat),
            ((params.min_zoom as u16 + params.max_zoom as u16) / 2) as u8,
        )
    };

    PmTilesHeader {
        root_dir_offset,
        root_dir_bytes: params.root_dir_bytes,
        json_metadata_offset,
        json_metadata_bytes: params.json_metadata_bytes,
        leaf_dirs_offset,
        leaf_dirs_bytes: params.leaf_dirs_bytes,
        tile_data_offset,
        tile_data_bytes: params.tile_data_bytes,
        addressed_tiles_count: params.addressed_tiles_count,
        tile_entries_count: params.tile_entries_count,
        tile_contents_count: params.tile_contents_count,
        clustered: true,
        internal_compression: params.internal_compression,
        tile_compression: params.tile_compression,
        tile_type: params.tile_type,
        min_zoom: params.min_zoom,
        max_zoom: params.max_zoom,
        min_lon_e7: clamp_e7(min_lon),
        min_lat_e7: clamp_e7(min_lat),
        max_lon_e7: clamp_e7(max_lon),
        max_lat_e7: clamp_e7(max_lat),
        center_zoom,
        center_lon_e7: clamp_e7(center_lon),
        center_lat_e7: clamp_e7(center_lat),
    }
}

fn encode_metadata(metadata: &Value, compression: Compression) -> Result<Vec<u8>, PmTilesError> {
    let meta_json =
        serde_json::to_vec(metadata).map_err(|e| PmTilesError::InvalidMetadata(e.to_string()))?;
    compress_pmtiles_bytes(&meta_json, compression)
}

/// Builder assembling a clustered PMTiles v3 binary archive in memory.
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
            max_root_bytes: DEFAULT_MAX_ROOT_BYTES,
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

    pub fn with_max_root_bytes(mut self, max_root_bytes: usize) -> Self {
        self.max_root_bytes = max_root_bytes.max(16);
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

        let mut bounds = BoundsTracker::default();
        let mut tile_data = Vec::new();
        let mut entries: Vec<DirEntry> = Vec::with_capacity(self.tiles.len());
        let mut content_map: HashMap<Vec<u8>, (u64, u64)> = HashMap::new();
        let mut addressed_tiles_count = 0u64;
        let mut tile_contents_count = 0u64;

        for (tile_id, raw_payload, z, x, y) in self.tiles {
            if let Some(prev) = entries.last()
                && prev.tile_id == tile_id
            {
                return Err(PmTilesError::InvalidDirectory(format!(
                    "duplicate tile_id {tile_id} ({z}/{x}/{y})"
                )));
            }
            bounds.record_tile(z, x, y);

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
        let compressed_meta = encode_metadata(&self.metadata, self.internal_compression)?;
        let (root_bytes, leaf_dirs_bytes) =
            encode_root_and_leaves(&entries, self.internal_compression, self.max_root_bytes)?;

        let header = build_pmtiles_header(HeaderParams {
            root_dir_bytes: root_bytes.len() as u64,
            json_metadata_bytes: compressed_meta.len() as u64,
            leaf_dirs_bytes: leaf_dirs_bytes.len() as u64,
            tile_data_bytes: tile_data.len() as u64,
            addressed_tiles_count,
            tile_entries_count,
            tile_contents_count,
            internal_compression: self.internal_compression,
            tile_compression: self.tile_compression,
            tile_type: self.tile_type,
            min_zoom: bounds.min_zoom,
            max_zoom: bounds.max_zoom,
            bounds: [bounds.min_lon, bounds.min_lat, bounds.max_lon, bounds.max_lat],
            center: None,
        });

        let total_len = (header.tile_data_offset + header.tile_data_bytes) as usize;
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&header.encode());
        out.extend_from_slice(&root_bytes);
        out.extend_from_slice(&compressed_meta);
        out.extend_from_slice(&leaf_dirs_bytes);
        out.extend_from_slice(&tile_data);
        Ok(out)
    }
}

/// Live counters exposed by [`StreamingPmTilesWriter::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamingWriterStats {
    pub addressed_tiles_count: u64,
    pub tile_entries_count: u64,
    pub tile_contents_count: u64,
    pub tile_data_bytes: u64,
    pub deduplicated_tiles: u64,
}

/// Bounded-RAM Hilbert-order streaming PMTiles v3 archive writer.
///
/// Streams compressed tile payloads sequentially into a temporary file on disk while keeping only
/// 24-byte [`DirRun`] entries and 128-bit truncated SHA-256 deduplication keys in memory. On
/// [`StreamingPmTilesWriter::finish`], encodes `[127B Header][Root Dir][Metadata][Leaf Dirs]` into
/// `<output>.tmp`, copies the payload temp file via [`std::io::copy`], and atomically renames to
/// `output_path`.
pub struct StreamingPmTilesWriter {
    output_path: PathBuf,
    output_dir: PathBuf,
    payload_writer: BufWriter<File>,
    _payload_guard: TempFileGuard,
    tile_type: TileType,
    internal_compression: Compression,
    tile_compression: Compression,
    metadata: Value,
    max_root_bytes: usize,
    deduplicate: bool,
    dedup_max_entries: Option<usize>,
    runs: Vec<DirRun>,
    content_map: HashMap<[u8; 16], (u64, u32), Identity128BuildHasher>,
    last_tile_id: Option<u64>,
    payload_bytes_written: u64,
    addressed_tiles_count: u64,
    tile_contents_count: u64,
    deduplicated_tiles: u64,
    bounds: BoundsTracker,
    explicit_bounds: Option<[f64; 4]>,
    explicit_center: Option<[f64; 3]>,
}

impl StreamingPmTilesWriter {
    /// Create a streaming writer writing `output_path` atomically on [`Self::finish`], placing the
    /// temporary tile payload file alongside `output_path`.
    pub fn create(
        output_path: impl AsRef<Path>,
        tile_type: TileType,
    ) -> Result<Self, PmTilesError> {
        Self::create_with_temp_dir(output_path, None, tile_type)
    }

    /// Create a streaming writer using `temp_dir` (if `Some`) for the temporary tile payload file,
    /// falling back to `output_path.parent()` (or `std::env::temp_dir()`).
    pub fn create_with_temp_dir(
        output_path: impl AsRef<Path>,
        temp_dir: Option<&Path>,
        tile_type: TileType,
    ) -> Result<Self, PmTilesError> {
        let output_path = output_path.as_ref().to_path_buf();
        let output_dir = output_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        if !output_dir.as_os_str().is_empty() {
            std::fs::create_dir_all(&output_dir)?;
        }
        let payload_dir = match temp_dir {
            Some(d) => d.to_path_buf(),
            None => {
                if output_dir.exists() {
                    output_dir.clone()
                } else {
                    std::env::temp_dir()
                }
            }
        };
        let (payload_file, payload_guard) = create_unique_temp_file(&payload_dir, "payload")?;

        Ok(Self {
            output_path,
            output_dir,
            payload_writer: BufWriter::with_capacity(256 * 1024, payload_file),
            _payload_guard: payload_guard,
            tile_type,
            internal_compression: Compression::Gzip,
            tile_compression: Compression::None,
            metadata: Value::Object(serde_json::Map::new()),
            max_root_bytes: DEFAULT_MAX_ROOT_BYTES,
            deduplicate: true,
            dedup_max_entries: None,
            runs: Vec::new(),
            content_map: HashMap::with_hasher(Identity128BuildHasher),
            last_tile_id: None,
            payload_bytes_written: 0,
            addressed_tiles_count: 0,
            tile_contents_count: 0,
            deduplicated_tiles: 0,
            bounds: BoundsTracker::default(),
            explicit_bounds: None,
            explicit_center: None,
        })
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

    pub fn with_max_root_bytes(mut self, max_root_bytes: usize) -> Self {
        self.max_root_bytes = max_root_bytes.max(16);
        self
    }

    pub fn with_deduplicate(mut self, deduplicate: bool) -> Self {
        self.deduplicate = deduplicate;
        self
    }

    /// Cap the number of entries retained in the content-dedup hash table (leaving existing keys
    /// active for constant-tile deduplication while bounding worst-case heap growth).
    pub fn with_dedup_max_entries(mut self, max_entries: Option<usize>) -> Self {
        self.dedup_max_entries = max_entries;
        self
    }

    /// Override the geographic `[min_lon, min_lat, max_lon, max_lat]` WGS84 bounds written to the
    /// PMTiles header (instead of the union of emitted WebMercator tile footprints).
    pub fn with_bounds(mut self, bounds: [f64; 4]) -> Self {
        self.explicit_bounds = Some(bounds);
        self
    }

    /// Override the `[lon, lat, zoom]` center written to the PMTiles header.
    pub fn with_center(mut self, center: [f64; 3]) -> Self {
        self.explicit_center = Some(center);
        self
    }

    /// Live progress and deduplication statistics.
    pub fn stats(&self) -> StreamingWriterStats {
        StreamingWriterStats {
            addressed_tiles_count: self.addressed_tiles_count,
            tile_entries_count: self.runs.len() as u64,
            tile_contents_count: self.tile_contents_count,
            tile_data_bytes: self.payload_bytes_written,
            deduplicated_tiles: self.deduplicated_tiles,
        }
    }

    /// Append one tile at `(z, x, y)` in strictly ascending Hilbert `tile_id` order.
    pub fn add_tile(&mut self, z: u8, x: u32, y: u32, data: &[u8]) -> Result<(), PmTilesError> {
        let tile_id = zxy_to_tile_id(z, x, y)?;
        self.add_tile_with_id(tile_id, z, x, y, data)
    }

    /// Append one tile with precomputed `tile_id = zxy_to_tile_id(z, x, y)` in strictly ascending
    /// Hilbert `tile_id` order.
    pub fn add_tile_with_id(
        &mut self,
        tile_id: u64,
        z: u8,
        x: u32,
        y: u32,
        data: &[u8],
    ) -> Result<(), PmTilesError> {
        if let Some(prev) = self.last_tile_id {
            if tile_id == prev {
                return Err(PmTilesError::InvalidDirectory(format!(
                    "duplicate tile_id {tile_id} ({z}/{x}/{y})"
                )));
            }
            if tile_id < prev {
                return Err(PmTilesError::InvalidDirectory(format!(
                    "out-of-order tile_id {tile_id} < {prev} ({z}/{x}/{y}); StreamingPmTilesWriter requires ascending Hilbert order"
                )));
            }
        }
        self.last_tile_id = Some(tile_id);
        self.bounds.record_tile(z, x, y);

        let compressed_buf;
        let stored: &[u8] = if self.tile_compression == Compression::None {
            data
        } else {
            compressed_buf = compress_pmtiles_bytes(data, self.tile_compression)?;
            &compressed_buf
        };

        let stored_len = u32::try_from(stored.len()).map_err(|_| PmTilesError::SizeCapExceeded {
            limit: u32::MAX as usize,
            actual: stored.len(),
        })?;

        let (offset, length) = if self.deduplicate {
            let full_digest = Sha256::digest(stored);
            let mut key = [0u8; 16];
            key.copy_from_slice(&full_digest[..16]);

            if let Some(&(off, len)) = self.content_map.get(&key)
                && len == stored_len
            {
                self.deduplicated_tiles += 1;
                (off, len)
            } else {
                let off = self.payload_bytes_written;
                self.payload_writer.write_all(stored)?;
                self.payload_bytes_written = self
                    .payload_bytes_written
                    .checked_add(stored_len as u64)
                    .ok_or_else(|| {
                        PmTilesError::InvalidHeader("PMTiles payload size overflows u64".into())
                    })?;
                let can_insert = self
                    .dedup_max_entries
                    .is_none_or(|cap| self.content_map.len() < cap);
                if can_insert {
                    self.content_map.insert(key, (off, stored_len));
                }
                self.tile_contents_count += 1;
                (off, stored_len)
            }
        } else {
            let off = self.payload_bytes_written;
            self.payload_writer.write_all(stored)?;
            self.payload_bytes_written = self
                .payload_bytes_written
                .checked_add(stored_len as u64)
                .ok_or_else(|| {
                    PmTilesError::InvalidHeader("PMTiles payload size overflows u64".into())
                })?;
            self.tile_contents_count += 1;
            (off, stored_len)
        };

        self.addressed_tiles_count += 1;
        if let Some(last) = self.runs.last_mut()
            && last.offset == offset
            && last.length == length
            && last.run_length < u32::MAX
            && last.tile_id + last.run_length as u64 == tile_id
        {
            last.run_length += 1;
        } else {
            self.runs.push(DirRun {
                tile_id,
                offset,
                length,
                run_length: 1,
            });
        }

        Ok(())
    }

    /// Finalize the PMTiles v3 archive, writing `[Header][Root Dir][Metadata][Leaf Dirs][Tile Data]`
    /// to `<output>.tmp` and atomically renaming onto `output_path`.
    pub fn finish(mut self) -> Result<PmTilesHeader, PmTilesError> {
        if self.runs.is_empty() {
            return Err(PmTilesError::InvalidHeader(
                "cannot build an empty PMTiles archive with zero tiles".into(),
            ));
        }

        // Free dedup hash table before directory assembly to keep peak heap minimal.
        self.content_map.clear();
        self.content_map.shrink_to_fit();

        self.payload_writer.flush()?;
        let mut payload_file = self.payload_writer.into_inner().map_err(|e| {
            PmTilesError::Io(e.into_error())
        })?;
        payload_file.seek(SeekFrom::Start(0))?;
        let mut payload_reader = BufReader::with_capacity(256 * 1024, payload_file);

        let compressed_meta = encode_metadata(&self.metadata, self.internal_compression)?;
        let (root_bytes, leaf_dirs_bytes) =
            encode_root_and_leaves(&self.runs, self.internal_compression, self.max_root_bytes)?;

        let bounds = self.explicit_bounds.unwrap_or([
            self.bounds.min_lon,
            self.bounds.min_lat,
            self.bounds.max_lon,
            self.bounds.max_lat,
        ]);
        let header = build_pmtiles_header(HeaderParams {
            root_dir_bytes: root_bytes.len() as u64,
            json_metadata_bytes: compressed_meta.len() as u64,
            leaf_dirs_bytes: leaf_dirs_bytes.len() as u64,
            tile_data_bytes: self.payload_bytes_written,
            addressed_tiles_count: self.addressed_tiles_count,
            tile_entries_count: self.runs.len() as u64,
            tile_contents_count: self.tile_contents_count,
            internal_compression: self.internal_compression,
            tile_compression: self.tile_compression,
            tile_type: self.tile_type,
            min_zoom: self.bounds.min_zoom,
            max_zoom: self.bounds.max_zoom,
            bounds,
            center: self.explicit_center,
        });

        let (out_file, mut out_guard) = create_unique_temp_file(&self.output_dir, "archive")?;
        let tmp_out_path = out_guard
            .path()
            .ok_or_else(|| PmTilesError::InvalidHeader("missing temp archive path".into()))?
            .to_path_buf();

        let mut out_writer = BufWriter::with_capacity(256 * 1024, out_file);
        out_writer.write_all(&header.encode())?;
        out_writer.write_all(&root_bytes)?;
        out_writer.write_all(&compressed_meta)?;
        out_writer.write_all(&leaf_dirs_bytes)?;
        let copied = std::io::copy(&mut payload_reader, &mut out_writer)?;
        if copied != self.payload_bytes_written {
            return Err(PmTilesError::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!(
                    "short copy from payload temp file: copied {copied} != expected {}",
                    self.payload_bytes_written
                ),
            )));
        }
        out_writer.flush()?;
        drop(out_writer);

        std::fs::rename(&tmp_out_path, &self.output_path)?;
        out_guard.disarm();
        Ok(header)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::directory::{DirLookup, decompress_pmtiles_bytes, lookup_entry, parse_directory};
    use crate::hilbert::tile_id_to_zxy;
    use crate::metadata::PmTilesMetadata;

    fn temp_test_dir(tag: &str) -> PathBuf {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cogzilla-pmtiles-test-{}-{tag}-{seq}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn streaming_writer_matches_builder_byte_for_byte_across_compressions_and_splits() {
        let dir = temp_test_dir("parity");
        let identical = vec![1, 2, 3, 4, 5, 6];

        for comp in [
            Compression::None,
            Compression::Gzip,
            Compression::Brotli,
            Compression::Zstd,
        ] {
            let meta = serde_json::json!({
                "name": "parity-test",
                "encoding": "terrarium"
            });

            let mut mem = PmTilesBuilder::new(TileType::Png)
                .with_internal_compression(comp)
                .with_tile_compression(comp)
                .with_metadata(meta.clone())
                .with_max_root_bytes(32);

            let out_path = dir.join(format!("out-{}.pmtiles", comp.as_str()));
            let mut stream = StreamingPmTilesWriter::create(&out_path, TileType::Png)
                .unwrap()
                .with_internal_compression(comp)
                .with_tile_compression(comp)
                .with_metadata(meta)
                .with_max_root_bytes(32);

            // Emit in ascending Hilbert tile_id order across z=4..=5 with sparse gaps and runs.
            let mut coords = Vec::new();
            for z in 4u8..=5 {
                let n = 1u32 << z;
                for x in 0..n.min(12) {
                    for y in 0..n.min(12) {
                        if (x + y) % 5 == 0 {
                            continue; // sparse hole
                        }
                        let tid = zxy_to_tile_id(z, x, y).unwrap();
                        coords.push((tid, z, x, y));
                    }
                }
            }
            coords.sort_by_key(|c| c.0);

            for &(tid, z, x, y) in &coords {
                let payload = if x < 4 {
                    identical.clone()
                } else {
                    let extra_len = ((x * 13 + y * 29) % 23) as usize;
                    let mut v = vec![z, x as u8, y as u8, 42];
                    v.resize(4 + extra_len, (x ^ y) as u8);
                    v
                };
                mem.add_tile(z, x, y, payload.clone()).unwrap();
                stream.add_tile_with_id(tid, z, x, y, &payload).unwrap();
            }

            let expected = mem.build().unwrap();
            let hdr = stream.finish().unwrap();
            let actual = std::fs::read(&out_path).unwrap();

            assert_eq!(actual, expected, "byte-for-byte mismatch for {comp:?}");
            assert!(hdr.leaf_dirs_bytes > 0, "expected leaf dirs for {comp:?}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_writer_rejects_out_of_order_and_cleans_temp_files_on_drop() {
        let dir = temp_test_dir("drop");
        let out_path = dir.join("aborted.pmtiles");
        let temp_dir = dir.join("scratch");

        {
            let mut w = StreamingPmTilesWriter::create_with_temp_dir(
                &out_path,
                Some(&temp_dir),
                TileType::Webp,
            )
            .unwrap();
            w.add_tile(2, 0, 0, b"tile-a").unwrap();
            let err = w.add_tile(1, 0, 0, b"tile-earlier").unwrap_err();
            assert!(matches!(err, PmTilesError::InvalidDirectory(_)));
            // Drop without finish().
        }

        assert!(!out_path.exists());
        let leftover: Vec<_> = std::fs::read_dir(&temp_dir)
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert!(
            leftover.is_empty(),
            "expected temp files cleaned up on drop, found {leftover:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_writer_100k_entries_bounded_overhead_and_lookup_roundtrip() {
        let dir = temp_test_dir("100k");
        let out_path = dir.join("100k.pmtiles");
        let base_id = crate::hilbert::zoom_base_tile_id(9).unwrap();

        let mut writer = StreamingPmTilesWriter::create(&out_path, TileType::Webp)
            .unwrap()
            .with_internal_compression(Compression::Gzip)
            .with_tile_compression(Compression::None)
            .with_metadata(serde_json::json!({ "name": "100k-test" }));

        let total = 100_000u64;
        // Mix repeated constant runs with unique payloads to exercise both RLE & leaf dirs.
        let flat = vec![0xAAu8; 64];
        for i in 0..total {
            let tid = base_id + i;
            let (z, x, y) = tile_id_to_zxy(tid).unwrap();
            if i % 3 == 0 {
                let mut buf = Vec::with_capacity(16);
                buf.extend_from_slice(&i.to_le_bytes());
                buf.extend_from_slice(b"tile-hdr");
                writer.add_tile_with_id(tid, z, x, y, &buf).unwrap();
            } else {
                writer.add_tile_with_id(tid, z, x, y, &flat).unwrap();
            }
        }

        let stats = writer.stats();
        assert_eq!(stats.addressed_tiles_count, total);
        // 100k * 24 B DirRun < 2.4 MiB even unmerged; with RLE merging it's smaller.
        assert!(
            stats.tile_entries_count * (std::mem::size_of::<DirRun>() as u64)
                <= total * 24,
        );
        assert!(stats.deduplicated_tiles > 60_000);

        let hdr = writer.finish().unwrap();
        assert_eq!(hdr.addressed_tiles_count, total);
        assert!(hdr.root_dir_bytes <= DEFAULT_MAX_ROOT_BYTES as u64);
        assert!(hdr.leaf_dirs_bytes > 0);

        let bytes = std::fs::read(&out_path).unwrap();
        let parsed_hdr = PmTilesHeader::parse(&bytes).unwrap();
        assert_eq!(parsed_hdr, hdr);

        let meta_slice = &bytes[hdr.json_metadata_offset as usize
            ..(hdr.json_metadata_offset + hdr.json_metadata_bytes) as usize];
        let meta = PmTilesMetadata::from_compressed(meta_slice, hdr.internal_compression).unwrap();
        assert_eq!(meta.name.as_deref(), Some("100k-test"));

        let root_slice = &bytes[hdr.root_dir_offset as usize
            ..(hdr.root_dir_offset + hdr.root_dir_bytes) as usize];
        let root = parse_directory(root_slice, hdr.internal_compression).unwrap();

        for probe in [0u64, 1, 33_333, 50_000, 99_999] {
            let tid = base_id + probe;
            let (off, len) = match lookup_entry(&root, tid) {
                DirLookup::Tile { offset, length } => (offset, length),
                DirLookup::Leaf { offset, length } => {
                    let ls = (hdr.leaf_dirs_offset + offset) as usize;
                    let leaf = parse_directory(
                        &bytes[ls..ls + length as usize],
                        hdr.internal_compression,
                    )
                    .unwrap();
                    match lookup_entry(&leaf, tid) {
                        DirLookup::Tile { offset, length } => (offset, length),
                        other => panic!("expected tile in leaf for {tid}, got {other:?}"),
                    }
                }
                DirLookup::Missing => panic!("missing tile_id {tid}"),
            };
            let ts = (hdr.tile_data_offset + off) as usize;
            let dec = decompress_pmtiles_bytes(
                &bytes[ts..ts + len as usize],
                hdr.tile_compression,
                1024,
            )
            .unwrap();
            if probe % 3 == 0 {
                let mut expected = Vec::with_capacity(16);
                expected.extend_from_slice(&probe.to_le_bytes());
                expected.extend_from_slice(b"tile-hdr");
                assert_eq!(dec, expected);
            } else {
                assert_eq!(dec, flat);
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
