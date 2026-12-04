//! PMTiles archive opening, directory lookup, tile fetching, decoding, and point sampling.

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use bytes::Bytes;
use cogzilla_codec::{
    DecodedBand, DecodedTile, TerrainEncoding, decode_raster_tile, decode_terrain_tile,
};
use cogzilla_io::{ByteStore, CogSource, IoError, RangeResponse, RemoteValidator};
use cogzilla_pmtiles::{
    Compression, DirEntry, MAX_DECOMPRESSED_DIR_BYTES, MAX_LEAF_DEPTH, PmTilesHeader,
    PmTilesMetadata, SPECULATIVE_OPEN_BYTES, TileLookupStep, TileType, lookup_tile_step,
    parse_directory, zxy_to_tile_id,
};
use cogzilla_proj::mercator::lonlat_deg_to_mercator;

use super::cache::{
    CachedDecodedTile, OpenedPmTiles, PmTilesBackend, PmTilesFreshness, PmTilesRangeReader,
    archive_cache_key, file_inode, is_cached_archive_fresh,
};
use super::{
    MAX_PMTILES_TILE_BYTES, PmTilesState, ensure_supported_archive_header, is_source_changed,
    map_codec_err, map_pmtiles_err, tile_type_image_hint,
};
use crate::block_store::CogBlockStore;
use crate::error::TilerError;

struct ByteStoreRangeReader<S: ByteStore> {
    store: S,
    uri: String,
}

impl<S: ByteStore> PmTilesRangeReader for ByteStoreRangeReader<S> {
    fn fetch_range_validated<'a>(
        &'a self,
        start: u64,
        end: u64,
        validator: Option<&'a RemoteValidator>,
    ) -> Pin<Box<dyn Future<Output = Result<RangeResponse, IoError>> + Send + 'a>> {
        let len = end.saturating_sub(start);
        Box::pin(
            self.store
                .get_range_validated(&self.uri, start, len, validator),
        )
    }
}

pub async fn open_pmtiles<S: CogBlockStore>(
    io: &S,
    pmtiles: &PmTilesState,
    raw_url: &str,
) -> Result<Arc<OpenedPmTiles>, TilerError> {
    let url = raw_url.trim();
    if url.is_empty() {
        return Err(TilerError::BadRequest(
            "missing required 'url' parameter".into(),
        ));
    }
    let store_id = io.store_id();
    let cache = &pmtiles.archive_cache;
    if let Some(existing) = cache.get_entry(store_id, url)
        && is_cached_archive_fresh(io, pmtiles, &existing).await?
    {
        cache.touch(&existing);
        ensure_supported_archive_header(&existing.header)?;
        return Ok(existing);
    }

    let _guard = cache.lock_inflight(store_id, url).await;
    if let Some(existing) = cache.get_entry(store_id, url)
        && is_cached_archive_fresh(io, pmtiles, &existing).await?
    {
        cache.touch(&existing);
        ensure_supported_archive_header(&existing.header)?;
        return Ok(existing);
    }
    let start_epoch = cache.clear_epoch();

    let opened_res: Result<Arc<OpenedPmTiles>, TilerError> = async {
        let Some(source) = io.try_open_native_source(url)? else {
            // Generic ByteStore speculative 16 KiB single-GET archive open.
            cogzilla_io::check_uri_allowed(url)?;
            let first = io
                .get_range_validated(url, 0, SPECULATIVE_OPEN_BYTES, None)
                .await?;
            let rv = RemoteValidator {
                etag: first.etag.clone(),
                last_modified: first.last_modified.clone(),
            };
            let header = PmTilesHeader::parse(&first.bytes).map_err(map_pmtiles_err)?;
            ensure_supported_archive_header(&header)?;
            let root_end = header
                .root_dir_offset
                .checked_add(header.root_dir_bytes)
                .ok_or_else(|| {
                    TilerError::BadRequest("PMTiles root directory span overflow".into())
                })?;
            let root_bytes = if root_end <= first.bytes.len() as u64 {
                first
                    .bytes
                    .slice(header.root_dir_offset as usize..root_end as usize)
            } else {
                if header.root_dir_bytes > MAX_DECOMPRESSED_DIR_BYTES as u64 {
                    return Err(TilerError::BadRequest(
                        "PMTiles root directory exceeds maximum size limit".into(),
                    ));
                }
                let fetched = io
                    .get_range_validated(
                        url,
                        header.root_dir_offset,
                        header.root_dir_bytes,
                        Some(&rv),
                    )
                    .await?
                    .bytes;
                if (fetched.len() as u64) < header.root_dir_bytes {
                    return Err(TilerError::BadGateway(
                        "PMTiles root directory read truncated".into(),
                    ));
                }
                fetched
            };
            let root_dir = parse_directory(&root_bytes, header.internal_compression)
                .map_err(map_pmtiles_err)?;

            let cell = tokio::sync::OnceCell::new();
            if header.json_metadata_bytes == 0 {
                let _ = cell.set(Arc::new(PmTilesMetadata::default()));
            } else if let Some(meta_end) = header
                .json_metadata_offset
                .checked_add(header.json_metadata_bytes)
                .filter(|&e| e <= first.bytes.len() as u64)
            {
                let md = PmTilesMetadata::from_compressed(
                    &first.bytes[header.json_metadata_offset as usize..meta_end as usize],
                    header.internal_compression,
                )
                .map_err(map_pmtiles_err)?;
                let _ = cell.set(Arc::new(md));
            }

            let open_gen = pmtiles.metrics.archives_opened.load(Ordering::Relaxed) + 1;
            let validator = if rv.etag.is_some() || rv.last_modified.is_some() {
                format!(
                    "store:{}:{}:{}",
                    rv.etag.as_deref().unwrap_or(""),
                    rv.last_modified.as_deref().unwrap_or(""),
                    first.total_size.unwrap_or(0)
                )
            } else {
                format!("store:gen:{open_gen}")
            };
            let remote_validator =
                (rv.etag.is_some() || rv.last_modified.is_some()).then_some(rv.clone());
            let freshness = if rv.is_present() {
                PmTilesFreshness::Revalidatable {
                    validator: rv,
                    opened_at: Instant::now(),
                    last_checked_ms: AtomicU64::new(0),
                    revalidate_lock: tokio::sync::Mutex::new(()),
                }
            } else {
                PmTilesFreshness::Unversioned {
                    opened_at: Instant::now(),
                }
            };
            let backend = PmTilesBackend::Generic(Arc::new(ByteStoreRangeReader {
                store: io.clone(),
                uri: url.to_string(),
            }));
            return Ok(Arc::new(OpenedPmTiles {
                store_id,
                url: url.to_string(),
                backend,
                header,
                root_dir,
                metadata: cell,
                validator,
                remote_validator,
                freshness,
                last_used: AtomicU64::new(cache.budget.touch()),
            }));
        };
        match &source {
            CogSource::LocalFile { .. } => {
                let local_path = cogzilla_io::resolve_local_or_reject_scheme(url)?;
                let meta = source.local_metadata()?.ok_or_else(|| {
                    IoError::Fs(std::io::Error::other("missing local file descriptor"))
                })?;
                let first = source
                    .read_local_up_to(0, SPECULATIVE_OPEN_BYTES)?
                    .unwrap_or_default();
                let header = PmTilesHeader::parse(&first).map_err(map_pmtiles_err)?;
                ensure_supported_archive_header(&header)?;
                let root_end = header
                    .root_dir_offset
                    .checked_add(header.root_dir_bytes)
                    .filter(|&e| e <= meta.len())
                    .ok_or_else(|| {
                        TilerError::BadRequest(
                            "PMTiles root directory extends past end of local file".into(),
                        )
                    })?;
                let root_bytes = if root_end <= first.len() as u64 {
                    first[header.root_dir_offset as usize..root_end as usize].to_vec()
                } else {
                    if header.root_dir_bytes > MAX_DECOMPRESSED_DIR_BYTES as u64 {
                        return Err(TilerError::BadRequest(
                            "PMTiles root directory exceeds maximum size limit".into(),
                        ));
                    }
                    let root_len = u32::try_from(header.root_dir_bytes).map_err(|_| {
                        TilerError::BadRequest(
                            "PMTiles root directory exceeds maximum size limit".into(),
                        )
                    })?;
                    source
                        .read_local_exact(header.root_dir_offset, root_len)?
                        .unwrap_or_default()
                };
                let root_dir = parse_directory(&root_bytes, header.internal_compression)
                    .map_err(map_pmtiles_err)?;
                let cell = tokio::sync::OnceCell::new();
                if header.json_metadata_bytes == 0 {
                    let _ = cell.set(Arc::new(PmTilesMetadata::default()));
                } else if let Some(meta_end) = header
                    .json_metadata_offset
                    .checked_add(header.json_metadata_bytes)
                    .filter(|&e| e <= meta.len())
                {
                    let md_bytes = if meta_end <= first.len() as u64 {
                        Some(first[header.json_metadata_offset as usize..meta_end as usize].to_vec())
                    } else if let Ok(md_len) = u32::try_from(header.json_metadata_bytes) {
                        source.read_local_exact(header.json_metadata_offset, md_len)?
                    } else {
                        None
                    };
                    if let Some(md_bytes) = md_bytes {
                        let md = PmTilesMetadata::from_compressed(
                            &md_bytes,
                            header.internal_compression,
                        )
                        .map_err(map_pmtiles_err)?;
                        let _ = cell.set(Arc::new(md));
                    }
                }
                let mtime_ns = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                let validator = format!("fs:{}:{mtime_ns}:{}", meta.len(), file_inode(&meta));
                let freshness = PmTilesFreshness::Local {
                    path: PathBuf::from(local_path),
                    len: meta.len(),
                    mtime: meta.modified().ok(),
                    inode: file_inode(&meta),
                };
                Ok(Arc::new(OpenedPmTiles {
                    store_id,
                    url: url.to_string(),
                    backend: PmTilesBackend::Native(source),
                    header,
                    root_dir,
                    metadata: cell,
                    validator,
                    remote_validator: None,
                    freshness,
                    last_used: AtomicU64::new(cache.budget.touch()),
                }))
            }
            CogSource::RemoteHttp { .. }
            | CogSource::RemoteS3 { .. }
            | CogSource::RemoteGcs { .. }
            | CogSource::RemoteAzure { .. } => {
                // Speculative 16 KiB single-GET archive open.
                let first = source
                    .fetch_range_with_meta(0, SPECULATIVE_OPEN_BYTES, None)
                    .await?;
                let rv = RemoteValidator {
                    etag: first.etag.clone(),
                    last_modified: first.last_modified.clone(),
                };
                let header = PmTilesHeader::parse(&first.bytes).map_err(map_pmtiles_err)?;
                ensure_supported_archive_header(&header)?;
                let root_end = header
                    .root_dir_offset
                    .checked_add(header.root_dir_bytes)
                    .ok_or_else(|| {
                        TilerError::BadRequest("PMTiles root directory span overflow".into())
                    })?;
                let root_bytes = if root_end <= first.bytes.len() as u64 {
                    first
                        .bytes
                        .slice(header.root_dir_offset as usize..root_end as usize)
                } else {
                    if header.root_dir_bytes > MAX_DECOMPRESSED_DIR_BYTES as u64 {
                        return Err(TilerError::BadRequest(
                            "PMTiles root directory exceeds maximum size limit".into(),
                        ));
                    }
                    let fetched = source
                        .fetch_range_with_meta(header.root_dir_offset, root_end, Some(&rv))
                        .await?
                        .bytes;
                    if (fetched.len() as u64) < header.root_dir_bytes {
                        return Err(TilerError::BadGateway(
                            "PMTiles root directory read truncated".into(),
                        ));
                    }
                    fetched
                };
                let root_dir = parse_directory(&root_bytes, header.internal_compression)
                    .map_err(map_pmtiles_err)?;

                let cell = tokio::sync::OnceCell::new();
                if header.json_metadata_bytes == 0 {
                    let _ = cell.set(Arc::new(PmTilesMetadata::default()));
                } else if let Some(meta_end) = header
                    .json_metadata_offset
                    .checked_add(header.json_metadata_bytes)
                    .filter(|&e| e <= first.bytes.len() as u64)
                {
                    let md = PmTilesMetadata::from_compressed(
                        &first.bytes[header.json_metadata_offset as usize..meta_end as usize],
                        header.internal_compression,
                    )
                    .map_err(map_pmtiles_err)?;
                    let _ = cell.set(Arc::new(md));
                }

                let open_gen = pmtiles.metrics.archives_opened.load(Ordering::Relaxed) + 1;
                let scheme_tag = match source {
                    CogSource::RemoteHttp { .. } => "http",
                    CogSource::RemoteS3 { .. } => "s3",
                    CogSource::RemoteGcs { .. } => "gcs",
                    CogSource::RemoteAzure { .. } => "azure",
                    CogSource::LocalFile { .. } => "local",
                };
                let validator = if rv.etag.is_some() || rv.last_modified.is_some() {
                    format!(
                        "{scheme_tag}:{}:{}:{}",
                        rv.etag.as_deref().unwrap_or(""),
                        rv.last_modified.as_deref().unwrap_or(""),
                        first.total_size.unwrap_or(0)
                    )
                } else {
                    format!("remote:gen:{open_gen}")
                };
                let remote_validator =
                    (rv.etag.is_some() || rv.last_modified.is_some()).then_some(rv.clone());
                let freshness = if rv.is_present() {
                    PmTilesFreshness::Revalidatable {
                        validator: rv,
                        opened_at: Instant::now(),
                        last_checked_ms: AtomicU64::new(0),
                        revalidate_lock: tokio::sync::Mutex::new(()),
                    }
                } else {
                    PmTilesFreshness::Unversioned {
                        opened_at: Instant::now(),
                    }
                };
                Ok(Arc::new(OpenedPmTiles {
                    store_id,
                    url: url.to_string(),
                    backend: PmTilesBackend::Native(source),
                    header,
                    root_dir,
                    metadata: cell,
                    validator,
                    remote_validator,
                    freshness,
                    last_used: AtomicU64::new(cache.budget.touch()),
                }))
            }
        }
    }
    .await;

    match opened_res {
        Ok(arc) => {
            pmtiles
                .metrics
                .archives_opened
                .fetch_add(1, Ordering::Relaxed);
            cache.insert_if_epoch(
                start_epoch,
                archive_cache_key(store_id, url),
                Arc::clone(&arc),
                io.max_open_uris(),
            );
            Ok(arc)
        }
        Err(e) => Err(e),
    }
}

pub async fn lookup_tile_byte_range(
    pmtiles: &PmTilesState,
    archive: &OpenedPmTiles,
    z: u8,
    x: u32,
    y: u32,
) -> Result<Option<(u64, u64)>, TilerError> {
    let tid = zxy_to_tile_id(z, x, y).map_err(map_pmtiles_err)?;
    let mut cur_dir: Option<Arc<Vec<DirEntry>>> = None;
    for depth in 0..=MAX_LEAF_DEPTH {
        let entries: &[DirEntry] = match cur_dir {
            Some(ref arc) => arc.as_slice(),
            None => &archive.root_dir,
        };
        match lookup_tile_step(&archive.header, entries, tid).map_err(map_pmtiles_err)? {
            TileLookupStep::Tile { start, end } => {
                let length = end - start;
                if length > MAX_PMTILES_TILE_BYTES as u64 {
                    return Err(TilerError::BadRequest(format!(
                        "PMTiles tile length {length} exceeds {MAX_PMTILES_TILE_BYTES} byte limit"
                    )));
                }
                return Ok(Some((start, length)));
            }
            TileLookupStep::Missing => return Ok(None),
            TileLookupStep::Leaf { start, end } => {
                if depth == MAX_LEAF_DEPTH {
                    return Err(TilerError::BadRequest(format!(
                        "PMTiles leaf directory depth exceeded maximum allowed nesting ({MAX_LEAF_DEPTH})"
                    )));
                }
                let length = end - start;
                if length > MAX_DECOMPRESSED_DIR_BYTES as u64 {
                    return Err(TilerError::BadRequest(format!(
                        "PMTiles leaf directory length {length} exceeds limit"
                    )));
                }
                let cache_key = format!(
                    "s{}:{}#{}@{start}:{length}",
                    archive.store_id, archive.url, archive.validator
                );
                let leaf = pmtiles
                    .leaf_dir_cache
                    .get_or_fetch(&cache_key, || async {
                        let raw = archive.fetch_range(pmtiles, start, end).await?;
                        if (raw.len() as u64) < length {
                            return Err(TilerError::BadGateway(format!(
                                "PMTiles leaf directory truncated: expected {length} bytes, got {}",
                                raw.len()
                            )));
                        }
                        pmtiles
                            .metrics
                            .leaf_dir_fetches
                            .fetch_add(1, Ordering::Relaxed);
                        let parsed = parse_directory(
                            &raw[..length as usize],
                            archive.header.internal_compression,
                        )
                        .map_err(map_pmtiles_err)?;
                        Ok(Arc::new(parsed))
                    })
                    .await?;
                cur_dir = Some(leaf);
            }
        }
    }
    Err(TilerError::BadRequest(
        "PMTiles leaf directory depth exceeded maximum allowed nesting".into(),
    ))
}

pub async fn fetch_raw_tile_payload(
    pmtiles: &PmTilesState,
    archive: &OpenedPmTiles,
    abs_offset: u64,
    length: u64,
) -> Result<Bytes, TilerError> {
    let end = abs_offset
        .checked_add(length)
        .ok_or_else(|| TilerError::BadRequest("PMTiles tile byte range overflow".into()))?;
    let raw = archive.fetch_range(pmtiles, abs_offset, end).await?;
    if (raw.len() as u64) < length {
        return Err(TilerError::BadGateway(format!(
            "PMTiles tile payload truncated: expected {length} bytes, got {}",
            raw.len()
        )));
    }
    pmtiles
        .metrics
        .tiles_fetched
        .fetch_add(1, Ordering::Relaxed);
    Ok(raw.slice(..length as usize))
}

pub async fn fetch_uncompressed_tile_payload(
    pmtiles: &PmTilesState,
    archive: &OpenedPmTiles,
    abs_offset: u64,
    length: u64,
) -> Result<Bytes, TilerError> {
    let raw = fetch_raw_tile_payload(pmtiles, archive, abs_offset, length).await?;
    if archive.header.tile_compression == Compression::None {
        return Ok(raw);
    }
    let dec = cogzilla_pmtiles::decompress_pmtiles_bytes(
        &raw,
        archive.header.tile_compression,
        MAX_PMTILES_TILE_BYTES,
    )
    .map_err(map_pmtiles_err)?;
    Ok(Bytes::from(dec))
}

/// Fetch a zero-decode pass-through tile payload from `archive` without swallowing
/// [`IoError::SourceChanged`], so callers caching by `archive.validator` can reopen and retry
/// with the updated validator and cache key.
pub async fn fetch_passthrough_tile(
    pmtiles: &PmTilesState,
    archive: &OpenedPmTiles,
    z: u8,
    x: u32,
    y: u32,
) -> Result<Bytes, TilerError> {
    let Some((off, len)) = lookup_tile_byte_range(pmtiles, archive, z, x, y).await? else {
        pmtiles.metrics.tile_holes.fetch_add(1, Ordering::Relaxed);
        return Err(TilerError::NoContent);
    };
    let bytes = fetch_uncompressed_tile_payload(pmtiles, archive, off, len).await?;
    pmtiles
        .metrics
        .passthrough_hits
        .fetch_add(1, Ordering::Relaxed);
    Ok(bytes)
}

/// Fetch a zero-decode pass-through tile payload, retrying once if the remote archive changed.
pub async fn fetch_passthrough_tile_with_retry<S: CogBlockStore>(
    io: &S,
    pmtiles: &PmTilesState,
    url: &str,
    archive: &OpenedPmTiles,
    z: u8,
    x: u32,
    y: u32,
) -> Result<Bytes, TilerError> {
    match fetch_passthrough_tile(pmtiles, archive, z, x, y).await {
        Ok(bytes) => Ok(bytes),
        Err(e) if is_source_changed(&e) => {
            pmtiles
                .archive_cache
                .remove_if_same(io.store_id(), url.trim(), archive);
            let fresh = open_pmtiles(io, pmtiles, url).await?;
            fetch_passthrough_tile(pmtiles, &fresh, z, x, y).await
        }
        Err(e) => Err(e),
    }
}

pub async fn fetch_and_decode_elevation(
    pmtiles: &PmTilesState,
    archive: &OpenedPmTiles,
    z: u8,
    x: u32,
    y: u32,
    encoding: TerrainEncoding,
) -> Result<Option<Arc<DecodedBand>>, TilerError> {
    if !archive.header.tile_within_bounds(z, x, y) {
        return Ok(None);
    }
    let hint = tile_type_image_hint(archive.header.tile_type)?;
    let enc_lbl = encoding.as_str();
    let cache_key = format!(
        "s{}:elev:{enc_lbl}:{}#{}:{z}/{x}/{y}",
        archive.store_id, archive.url, archive.validator
    );
    let cached = pmtiles
        .decoded_tile_cache
        .get_or_decode(&cache_key, || async {
            let Some((off, len)) = lookup_tile_byte_range(pmtiles, archive, z, x, y).await? else {
                return Ok(None);
            };
            let bytes = fetch_uncompressed_tile_payload(pmtiles, archive, off, len).await?;
            let (_, _, band) =
                decode_terrain_tile(&bytes, hint, encoding).map_err(map_codec_err)?;
            pmtiles
                .metrics
                .bytes_decoded
                .fetch_add(band.data.byte_len() as u64, Ordering::Relaxed);
            Ok(Some(CachedDecodedTile::Elevation(Arc::new(band))))
        })
        .await?;
    Ok(cached.and_then(|c| match c {
        CachedDecodedTile::Elevation(b) => Some(b),
        CachedDecodedTile::Raster(_) => None,
    }))
}

pub async fn fetch_and_decode_raster(
    pmtiles: &PmTilesState,
    archive: &OpenedPmTiles,
    z: u8,
    x: u32,
    y: u32,
    apply_alpha_mask: bool,
) -> Result<Option<Arc<DecodedTile>>, TilerError> {
    if !archive.header.tile_within_bounds(z, x, y) {
        return Ok(None);
    }
    let hint = tile_type_image_hint(archive.header.tile_type)?;
    let mask_tag = u8::from(apply_alpha_mask);
    let cache_key = format!(
        "s{}:rast:{mask_tag}:{}#{}:{z}/{x}/{y}",
        archive.store_id, archive.url, archive.validator
    );
    let cached = pmtiles
        .decoded_tile_cache
        .get_or_decode(&cache_key, || async {
            let Some((off, len)) = lookup_tile_byte_range(pmtiles, archive, z, x, y).await? else {
                return Ok(None);
            };
            let bytes = fetch_uncompressed_tile_payload(pmtiles, archive, off, len).await?;
            let tile =
                decode_raster_tile(&bytes, hint, apply_alpha_mask).map_err(map_codec_err)?;
            let byte_len: usize = tile.bands.iter().map(|b| b.data.byte_len()).sum();
            pmtiles
                .metrics
                .bytes_decoded
                .fetch_add(byte_len as u64, Ordering::Relaxed);
            Ok(Some(CachedDecodedTile::Raster(Arc::new(tile))))
        })
        .await?;
    Ok(cached.and_then(|c| match c {
        CachedDecodedTile::Raster(t) => Some(t),
        CachedDecodedTile::Elevation(_) => None,
    }))
}

/// Result of sampling a single elevation point from a terrain PMTiles archive.
#[derive(Debug, Clone, Copy)]
pub struct PmTilesPointSample {
    pub elevation: f32,
    pub zoom: u8,
}

/// Sampled pixel values returned by [`sample_pmtiles_point`].
#[derive(Debug, Clone, PartialEq)]
pub enum PmTilesPointValues {
    /// Single elevation value in meters decoded from a terrain PMTiles archive.
    Elevation(f32),
    /// Per-band raster pixel values (e.g. `[R, G, B]` or `[Gray]`) decoded from an ordinary
    /// raster PMTiles archive (`f32::NAN` for transparent / nodata pixels).
    Raster(Vec<f32>),
}

/// Result of sampling a point from a raster or terrain PMTiles archive.
#[derive(Debug, Clone, PartialEq)]
pub struct PmTilesPointResult {
    pub values: PmTilesPointValues,
    pub zoom: u8,
}

#[allow(clippy::too_many_arguments)]
async fn sample_pmtiles_point_inner<S: CogBlockStore>(
    io: &S,
    pmtiles: &PmTilesState,
    url: &str,
    orig_px: f64,
    orig_py: f64,
    norm_lon: f64,
    lat: f64,
    z_override: Option<u8>,
    encoding_override: Option<TerrainEncoding>,
    nodata: Option<f64>,
    require_terrain: bool,
) -> Result<PmTilesPointResult, TilerError> {
    for attempt in 0..2 {
        let archive = match open_pmtiles(io, pmtiles, url).await {
            Ok(a) => a,
            Err(e) if attempt == 0 && is_source_changed(&e) => continue,
            Err(e) => return Err(e),
        };
        if archive.header.tile_type == TileType::Mvt {
            return Err(TilerError::BadRequest(
                "PMTiles archive contains MVT vector tiles; point sampling is only supported on raster and terrain archives".into(),
            ));
        }
        let meta = match archive.metadata(pmtiles).await {
            Ok(m) => m,
            Err(e) if attempt == 0 && is_source_changed(&e) => {
                pmtiles
                    .archive_cache
                    .remove_if_same(io.store_id(), url.trim(), &archive);
                continue;
            }
            Err(e) => return Err(e),
        };
        let encoding = encoding_override.or(meta.terrain_encoding);
        if require_terrain && encoding.is_none() {
            return Err(TilerError::BadRequest(
                "PMTiles archive has no terrain encoding (metadata 'encoding' or terrain_encoding='terrarium'|'terrainrgb' required for point sampling)".into(),
            ));
        }
        if !archive.header.point_within_bounds(norm_lon, lat) {
            return Err(TilerError::NotFound(format!(
                "point ({orig_px}, {orig_py}) is outside PMTiles archive bounds"
            )));
        }

        let z = match z_override {
            Some(zv) => {
                if zv < archive.header.min_zoom || zv > archive.header.max_zoom {
                    return Err(TilerError::NotFound(format!(
                        "zoom z={zv} outside PMTiles zoom range {}..={}",
                        archive.header.min_zoom, archive.header.max_zoom
                    )));
                }
                zv
            }
            None => archive.header.max_zoom,
        };
        let n = (1u64 << (z as u32)) as f64;
        let (mx, my) = lonlat_deg_to_mercator(norm_lon, lat);
        let fx = ((mx + cogzilla_proj::ORIGIN_SHIFT) / (2.0 * cogzilla_proj::ORIGIN_SHIFT)) * n;
        let fy = ((cogzilla_proj::ORIGIN_SHIFT - my) / (2.0 * cogzilla_proj::ORIGIN_SHIFT)) * n;
        let tx = (fx.floor() as i64).clamp(0, (n as i64) - 1) as u32;
        let ty = (fy.floor() as i64).clamp(0, (n as i64) - 1) as u32;

        if let Some(encoding) = encoding {
            let band =
                match fetch_and_decode_elevation(pmtiles, &archive, z, tx, ty, encoding).await {
                    Ok(b) => b,
                    Err(e) if attempt == 0 && is_source_changed(&e) => {
                        pmtiles
                            .archive_cache
                            .remove_if_same(io.store_id(), url.trim(), &archive);
                        continue;
                    }
                    Err(e) => return Err(e),
                };
            let Some(band) = band else {
                return Err(TilerError::NoContent);
            };

            let tw = band.width.max(1) as usize;
            let th = band.height.max(1) as usize;
            let lx = (((fx - tx as f64) * (tw as f64)).floor() as usize).min(tw - 1);
            let ly = (((fy - ty as f64) * (th as f64)).floor() as usize).min(th - 1);
            let idx = ly * tw + lx;
            let mut elev = band.data.get_f32(idx);
            if let Some(nd) = nodata
                && !nd.is_nan()
                && f64::from(elev) == nd
            {
                elev = f32::NAN;
            }

            return Ok(PmTilesPointResult {
                values: PmTilesPointValues::Elevation(elev),
                zoom: z,
            });
        }

        let tile = match fetch_and_decode_raster(pmtiles, &archive, z, tx, ty, true).await {
            Ok(t) => t,
            Err(e) if attempt == 0 && is_source_changed(&e) => {
                pmtiles
                    .archive_cache
                    .remove_if_same(io.store_id(), url.trim(), &archive);
                continue;
            }
            Err(e) => return Err(e),
        };
        let Some(tile) = tile else {
            return Err(TilerError::NoContent);
        };
        let n_channels = tile.bands.len();
        if n_channels == 0 {
            return Err(TilerError::BadGateway(
                "decoded raster tile has 0 bands".into(),
            ));
        }
        let data_bands = if n_channels == 4 { 3 } else { n_channels };
        let tw = tile.bands[0].width.max(1) as usize;
        let th = tile.bands[0].height.max(1) as usize;
        let lx = (((fx - tx as f64) * (tw as f64)).floor() as usize).min(tw - 1);
        let ly = (((fy - ty as f64) * (th as f64)).floor() as usize).min(th - 1);
        let idx = ly * tw + lx;

        let mut vals = Vec::with_capacity(data_bands);
        for band in &tile.bands[..data_bands] {
            let mut v = band.data.get_f32(idx);
            if let Some(nd) = nodata
                && !nd.is_nan()
                && f64::from(v) == nd
            {
                v = f32::NAN;
            }
            vals.push(v);
        }

        return Ok(PmTilesPointResult {
            values: PmTilesPointValues::Raster(vals),
            zoom: z,
        });
    }
    unreachable!("point sampling loop returns on attempt 0 or 1")
}

/// Sample a point at `(norm_lon, lat)` from a terrain or ordinary raster PMTiles archive.
///
/// When `encoding_override` or the archive metadata specifies a terrain encoding, returns
/// [`PmTilesPointValues::Elevation`] in meters. Otherwise decodes the raster tile and returns
/// [`PmTilesPointValues::Raster`] (with alpha-zero and `nodata` pixels mapped to `f32::NAN`).
#[allow(clippy::too_many_arguments)]
pub async fn sample_pmtiles_point<S: CogBlockStore>(
    io: &S,
    pmtiles: &PmTilesState,
    url: &str,
    orig_px: f64,
    orig_py: f64,
    norm_lon: f64,
    lat: f64,
    z_override: Option<u8>,
    encoding_override: Option<TerrainEncoding>,
    nodata: Option<f64>,
) -> Result<PmTilesPointResult, TilerError> {
    sample_pmtiles_point_inner(
        io,
        pmtiles,
        url,
        orig_px,
        orig_py,
        norm_lon,
        lat,
        z_override,
        encoding_override,
        nodata,
        false,
    )
    .await
}

/// Sample a single elevation value at `(norm_lon, lat)` from a terrain PMTiles archive.
#[allow(clippy::too_many_arguments)]
pub async fn sample_pmtiles_point_elevation<S: CogBlockStore>(
    io: &S,
    pmtiles: &PmTilesState,
    url: &str,
    orig_px: f64,
    orig_py: f64,
    norm_lon: f64,
    lat: f64,
    z_override: Option<u8>,
    encoding_override: Option<TerrainEncoding>,
    nodata: Option<f64>,
) -> Result<PmTilesPointSample, TilerError> {
    let res = sample_pmtiles_point_inner(
        io,
        pmtiles,
        url,
        orig_px,
        orig_py,
        norm_lon,
        lat,
        z_override,
        encoding_override,
        nodata,
        true,
    )
    .await?;
    match res.values {
        PmTilesPointValues::Elevation(elevation) => Ok(PmTilesPointSample {
            elevation,
            zoom: res.zoom,
        }),
        PmTilesPointValues::Raster(_) => {
            unreachable!("require_terrain=true only returns Elevation")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_pmtiles::PMTILES_HEADER_LEN;

    #[tokio::test]
    async fn pmtiles_open_isolates_distinct_cog_stores() {
        let header = PmTilesHeader {
            root_dir_offset: PMTILES_HEADER_LEN as u64,
            root_dir_bytes: 1,
            json_metadata_offset: 0,
            json_metadata_bytes: 0,
            leaf_dirs_offset: 0,
            leaf_dirs_bytes: 0,
            tile_data_offset: (PMTILES_HEADER_LEN + 1) as u64,
            tile_data_bytes: 0,
            addressed_tiles_count: 0,
            tile_entries_count: 0,
            tile_contents_count: 0,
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
        let mut bytes = header.encode().to_vec();
        bytes.push(0); // empty root directory (num_entries = 0)

        let tmp = std::env::temp_dir().join(format!(
            "cogzilla_pmtiles_iso_{}_{}.pmtiles",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&tmp, &bytes).expect("write temp pmtiles");
        let path_str = tmp.to_string_lossy().into_owned();

        let store_a = cogzilla_io::CogStore::new(1024 * 1024);
        let store_b = cogzilla_io::CogStore::new(1024 * 1024);
        let pmtiles_shared = PmTilesState::new();
        assert_ne!(store_a.store_id(), store_b.store_id());

        let arch_a1 = open_pmtiles(&store_a, &pmtiles_shared, &path_str)
            .await
            .expect("open archive with store_a");
        let arch_a2 = open_pmtiles(&store_a, &pmtiles_shared, &path_str)
            .await
            .expect("re-open archive with store_a");
        let arch_b = open_pmtiles(&store_b, &pmtiles_shared, &path_str)
            .await
            .expect("open archive with store_b");

        assert_eq!(arch_a1.store_id, store_a.store_id());
        assert_eq!(arch_b.store_id, store_b.store_id());
        assert!(
            Arc::ptr_eq(&arch_a1, &arch_a2),
            "same CogStore should reuse its cached OpenedPmTiles"
        );
        assert!(
            !Arc::ptr_eq(&arch_a1, &arch_b),
            "distinct CogStore instances must not share cached OpenedPmTiles"
        );
        assert_eq!(
            pmtiles_shared.metrics.archives_opened.load(Ordering::Relaxed),
            2
        );

        // Two distinct PmTilesState instances (as owned by two TilerContexts) have completely
        // independent caches and metrics even when using the same CogStore.
        let pmtiles_other = PmTilesState::new();
        assert_eq!(pmtiles_other.archive_cache.len(), 0);
        assert_eq!(
            pmtiles_other.metrics.archives_opened.load(Ordering::Relaxed),
            0
        );
        let arch_other = open_pmtiles(&store_a, &pmtiles_other, &path_str)
            .await
            .expect("open archive with independent PmTilesState");
        assert!(!Arc::ptr_eq(&arch_a1, &arch_other));
        assert_eq!(pmtiles_other.archive_cache.len(), 1);
        assert_eq!(
            pmtiles_other.metrics.archives_opened.load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            pmtiles_shared.metrics.archives_opened.load(Ordering::Relaxed),
            2
        );

        let _ = std::fs::remove_file(&tmp);
    }

    #[tokio::test]
    async fn pmtiles_open_and_tile_read_over_memory_byte_store() {
        use cogzilla_io::MemoryByteStore;
        use cogzilla_pmtiles::PmTilesBuilder;

        let payload_z0 = b"fake-png-tile-z0-x0-y0".to_vec();
        let payload_z1 = b"fake-png-tile-z1-x1-y0".to_vec();
        let mut writer = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_metadata(serde_json::json!({
                "name": "memory-test-archive",
                "attribution": "cogzilla"
            }));
        writer
            .add_tile(0, 0, 0, payload_z0.clone())
            .expect("add z0 tile");
        writer
            .add_tile(1, 1, 0, payload_z1.clone())
            .expect("add z1 tile");
        let archive_bytes = writer.build().expect("build pmtiles");

        let store_a = MemoryByteStore::new();
        let store_b = MemoryByteStore::new();
        assert_ne!(store_a.store_id(), store_b.store_id());
        store_a.insert("mem://tiles/sample.pmtiles", archive_bytes.clone());
        store_b.insert("mem://tiles/sample.pmtiles", archive_bytes);

        let pmtiles = PmTilesState::new();
        let arch_a1 = open_pmtiles(&store_a, &pmtiles, "mem://tiles/sample.pmtiles")
            .await
            .expect("open pmtiles from MemoryByteStore");
        let arch_a2 = open_pmtiles(&store_a, &pmtiles, "mem://tiles/sample.pmtiles")
            .await
            .expect("reopen cached pmtiles from same MemoryByteStore");
        let arch_b = open_pmtiles(&store_b, &pmtiles, "mem://tiles/sample.pmtiles")
            .await
            .expect("open pmtiles from distinct MemoryByteStore");

        assert!(
            Arc::ptr_eq(&arch_a1, &arch_a2),
            "same MemoryByteStore should reuse cached OpenedPmTiles"
        );
        assert!(
            !Arc::ptr_eq(&arch_a1, &arch_b),
            "distinct MemoryByteStore instances must not share cached OpenedPmTiles"
        );
        assert_eq!(arch_a1.header.tile_type, TileType::Png);
        assert_eq!(arch_a1.header.min_zoom, 0);
        assert_eq!(arch_a1.header.max_zoom, 1);

        let meta = arch_a1.metadata(&pmtiles).await.expect("read metadata");
        assert_eq!(meta.name.as_deref(), Some("memory-test-archive"));

        // Read tiles via lookup + passthrough fetch with zero sockets or files.
        let got_z0 = fetch_passthrough_tile_with_retry(
            &store_a,
            &pmtiles,
            "mem://tiles/sample.pmtiles",
            &arch_a1,
            0,
            0,
            0,
        )
        .await
        .expect("fetch z0 tile");
        assert_eq!(got_z0.as_ref(), payload_z0.as_slice());

        let got_z1 = fetch_passthrough_tile_with_retry(
            &store_a,
            &pmtiles,
            "mem://tiles/sample.pmtiles",
            &arch_a1,
            1,
            1,
            0,
        )
        .await
        .expect("fetch z1 tile");
        assert_eq!(got_z1.as_ref(), payload_z1.as_slice());

        // Missing tile returns NoContent.
        let missing = fetch_passthrough_tile_with_retry(
            &store_a,
            &pmtiles,
            "mem://tiles/sample.pmtiles",
            &arch_a1,
            1,
            0,
            1,
        )
        .await;
        assert!(matches!(missing, Err(TilerError::NoContent)));

        assert!(store_a.requests() > 0);
        assert!(store_a.bytes_read() > 0);
    }

    #[tokio::test]
    async fn local_pmtiles_fd_identity_survives_atomic_rename_race() {
        use cogzilla_pmtiles::PmTilesBuilder;
        use std::sync::atomic::AtomicBool;

        let build_archive = |payload: &[u8]| -> Vec<u8> {
            let mut b = PmTilesBuilder::new(TileType::Png)
                .with_internal_compression(Compression::None)
                .with_tile_compression(Compression::None);
            b.add_tile(0, 0, 0, payload.to_vec()).unwrap();
            b.build().unwrap()
        };

        let bytes_a = build_archive(b"AAAA-EQUAL-SIZE-TILE");
        let bytes_b = build_archive(b"BBBB-EQUAL-SIZE-TILE");
        assert_eq!(bytes_a.len(), bytes_b.len(), "archives must be equal-sized");

        let uniq = format!(
            "{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let path_a = std::env::temp_dir().join(format!("cogzilla_pmtiles_fd_a_{uniq}.pmtiles"));
        let path_b = std::env::temp_dir().join(format!("cogzilla_pmtiles_fd_b_{uniq}.pmtiles"));
        std::fs::write(&path_a, &bytes_a).unwrap();
        std::fs::write(&path_b, &bytes_b).unwrap();

        let meta_a = std::fs::metadata(&path_a).unwrap();
        let meta_b = std::fs::metadata(&path_b).unwrap();
        let inode_a = file_inode(&meta_a);
        let inode_b = file_inode(&meta_b);

        /// Store wrapper that opens `path_a`'s FD and immediately atomically renames `path_b`
        /// over `path_a` before `open_pmtiles` captures FD metadata — reproducing the TOCTOU
        /// window deterministically.
        #[derive(Clone)]
        struct RenameAfterOpenStore {
            inner: cogzilla_io::CogStore,
            src_b: PathBuf,
            dst_a: PathBuf,
            renamed: Arc<AtomicBool>,
        }

        impl ByteStore for RenameAfterOpenStore {
            fn get_range(
                &self,
                uri: &str,
                offset: u64,
                len: u64,
            ) -> impl Future<Output = Result<RangeResponse, IoError>> + cogzilla_io::MaybeSend
            {
                self.inner.get_range(uri, offset, len)
            }
            fn get_suffix(
                &self,
                uri: &str,
                suffix_len: u64,
            ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + cogzilla_io::MaybeSend
            {
                self.inner.get_suffix(uri, suffix_len)
            }
            fn get_size(
                &self,
                uri: &str,
            ) -> impl Future<Output = Result<Option<u64>, IoError>> + cogzilla_io::MaybeSend
            {
                self.inner.get_size(uri)
            }
            fn get_bytes_capped(
                &self,
                uri: &str,
                max_bytes: usize,
            ) -> impl Future<Output = Result<Bytes, IoError>> + cogzilla_io::MaybeSend {
                self.inner.get_bytes_capped(uri, max_bytes)
            }
            fn store_id(&self) -> u64 {
                self.inner.store_id()
            }
        }

        impl CogBlockStore for RenameAfterOpenStore {
            fn try_open_native_source(&self, uri: &str) -> Result<Option<CogSource>, IoError> {
                let src = self.inner.try_open_native_source(uri)?;
                if !self.renamed.swap(true, Ordering::SeqCst) {
                    std::fs::rename(&self.src_b, &self.dst_a).map_err(IoError::Fs)?;
                }
                Ok(src)
            }
        }

        let store = RenameAfterOpenStore {
            inner: cogzilla_io::CogStore::new(1024 * 1024),
            src_b: path_b.clone(),
            dst_a: path_a.clone(),
            renamed: Arc::new(AtomicBool::new(false)),
        };
        let pmtiles = PmTilesState::new();
        let path_str = path_a.to_string_lossy().into_owned();

        // First open holds A's FD while path_a already points to B on disk.
        let arch_a = open_pmtiles(&store, &pmtiles, &path_str)
            .await
            .expect("open archive A during rename race");
        let got_a = fetch_passthrough_tile(&pmtiles, &arch_a, 0, 0, 0)
            .await
            .expect("read tile from A");
        assert_eq!(got_a.as_ref(), b"AAAA-EQUAL-SIZE-TILE");
        assert!(
            arch_a.validator.ends_with(&format!(":{inode_a}")),
            "validator '{}' must match opened FD inode {inode_a}, not renamed inode {inode_b}",
            arch_a.validator
        );

        // Next open must detect that path_a now points to B and open B.
        let arch_b = open_pmtiles(&store, &pmtiles, &path_str)
            .await
            .expect("reopen sees replaced archive B");
        assert!(!Arc::ptr_eq(&arch_a, &arch_b));
        assert!(
            arch_b.validator.ends_with(&format!(":{inode_b}")),
            "validator '{}' must match B's inode {inode_b}",
            arch_b.validator
        );
        let got_b = fetch_passthrough_tile(&pmtiles, &arch_b, 0, 0, 0)
            .await
            .expect("read tile from B");
        assert_eq!(got_b.as_ref(), b"BBBB-EQUAL-SIZE-TILE");

        let _ = std::fs::remove_file(&path_a);
        let _ = std::fs::remove_file(&path_b);
    }

    #[tokio::test]
    async fn memory_byte_store_and_unversioned_store_detect_replacement_with_ttl_zero() {
        use cogzilla_io::MemoryByteStore;
        use cogzilla_pmtiles::PmTilesBuilder;

        let mut builder_a = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None);
        builder_a.add_tile(0, 0, 0, b"tile-a-z0".to_vec()).unwrap();
        let bytes_a = builder_a.build().unwrap();

        let mut builder_b = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None);
        builder_b.add_tile(0, 0, 0, b"tile-b-z0".to_vec()).unwrap();
        builder_b.add_tile(1, 0, 0, b"tile-b-z1".to_vec()).unwrap();
        let bytes_b = builder_b.build().unwrap();

        // 1. Revalidatable MemoryByteStore (default TTL 0):
        let store = MemoryByteStore::new();
        let uri = "mem://replace/archive.pmtiles";
        store.insert(uri, bytes_a.clone());
        let pmtiles = PmTilesState::new();

        let arch_a = open_pmtiles(&store, &pmtiles, uri).await.expect("open A");
        assert!(matches!(arch_a.freshness, PmTilesFreshness::Revalidatable { .. }));
        assert_eq!(arch_a.header.max_zoom, 0);
        assert!(
            lookup_tile_byte_range(&pmtiles, &arch_a, 1, 0, 0)
                .await
                .unwrap()
                .is_none(),
            "tile 1/0/0 must be missing in A"
        );

        // Replace same URI with B containing formerly missing tile 1/0/0.
        store.insert(uri, bytes_b.clone());
        let arch_b = open_pmtiles(&store, &pmtiles, uri)
            .await
            .expect("reopen B with TTL 0");
        assert!(!Arc::ptr_eq(&arch_a, &arch_b));
        assert_eq!(arch_b.header.max_zoom, 1);
        let got_b_z1 = fetch_passthrough_tile(&pmtiles, &arch_b, 1, 0, 0)
            .await
            .expect("read formerly missing tile 1/0/0 from B");
        assert_eq!(got_b_z1.as_ref(), b"tile-b-z1");

        // 2. Truly unversioned generic ByteStore (no etag / last_modified, TTL 0):
        #[derive(Clone)]
        struct UnversionedStore(MemoryByteStore);

        impl ByteStore for UnversionedStore {
            fn get_range(
                &self,
                uri: &str,
                offset: u64,
                len: u64,
            ) -> impl Future<Output = Result<RangeResponse, IoError>> + cogzilla_io::MaybeSend
            {
                let fut = self.0.get_range(uri, offset, len);
                async move {
                    let mut resp = fut.await?;
                    resp.etag = None;
                    resp.last_modified = None;
                    Ok(resp)
                }
            }
            fn get_suffix(
                &self,
                uri: &str,
                suffix_len: u64,
            ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + cogzilla_io::MaybeSend
            {
                let fut = self.0.get_suffix(uri, suffix_len);
                async move {
                    let mut opt = fut.await?;
                    if let Some(ref mut r) = opt {
                        r.etag = None;
                        r.last_modified = None;
                    }
                    Ok(opt)
                }
            }
            fn get_size(
                &self,
                uri: &str,
            ) -> impl Future<Output = Result<Option<u64>, IoError>> + cogzilla_io::MaybeSend
            {
                self.0.get_size(uri)
            }
            fn get_bytes_capped(
                &self,
                uri: &str,
                max_bytes: usize,
            ) -> impl Future<Output = Result<Bytes, IoError>> + cogzilla_io::MaybeSend {
                self.0.get_bytes_capped(uri, max_bytes)
            }
            fn store_id(&self) -> u64 {
                self.0.store_id()
            }
        }
        impl CogBlockStore for UnversionedStore {}

        let unv_inner = MemoryByteStore::new();
        unv_inner.insert(uri, bytes_a);
        let unv = UnversionedStore(unv_inner.clone());
        let pmtiles_unv = PmTilesState::new();

        let u_a = open_pmtiles(&unv, &pmtiles_unv, uri).await.unwrap();
        assert!(matches!(u_a.freshness, PmTilesFreshness::Unversioned { .. }));
        assert_eq!(u_a.header.max_zoom, 0);

        unv_inner.insert(uri, bytes_b);
        let u_b = open_pmtiles(&unv, &pmtiles_unv, uri).await.unwrap();
        assert!(!Arc::ptr_eq(&u_a, &u_b));
        assert_eq!(u_b.header.max_zoom, 1);
        let got_u_z1 = fetch_passthrough_tile(&pmtiles_unv, &u_b, 1, 0, 0)
            .await
            .unwrap();
        assert_eq!(got_u_z1.as_ref(), b"tile-b-z1");
    }

    #[tokio::test]
    async fn depth_four_leaf_directory_succeeds_and_depth_five_fails_without_extra_fetch() {
        use cogzilla_io::MemoryByteStore;
        use cogzilla_pmtiles::encode_directory;

        /// Build a valid PMTiles archive whose tile (0,0,0) sits behind `leaf_depth` nested leaf
        /// directories (`root -> leaf_1 -> ... -> leaf_{leaf_depth} -> tile`).
        fn build_nested_leaf_archive(leaf_depth: usize, payload: &[u8]) -> Vec<u8> {
            assert!(leaf_depth >= 1);
            // Build directories bottom-up so each parent knows its child's exact offset & length.
            let mut leaf_blobs: Vec<Vec<u8>> = Vec::with_capacity(leaf_depth);
            let bottom = encode_directory(
                &[DirEntry {
                    tile_id: 0,
                    offset: 0,
                    length: payload.len() as u64,
                    run_length: 1,
                }],
                Compression::None,
            )
            .unwrap();
            leaf_blobs.push(bottom);

            // Lay out leaves sequentially in leaf_dirs section: leaf_1, leaf_2, ..., leaf_{N}.
            // Build from leaf_{N} back to leaf_1, then compute final offsets.
            // Each intermediate leaf has a single entry pointing to the next leaf.
            // Because varint length depends on offset magnitude (all tiny < 128 here), two passes
            // stabilize offsets cleanly.
            let mut offsets = vec![0u64; leaf_depth];
            let mut lengths = vec![0u64; leaf_depth];
            lengths[leaf_depth - 1] = leaf_blobs[0].len() as u64;
            // Iterative fixed-point for tiny directories (< 128 bytes total).
            let mut dirs: Vec<Vec<u8>> = vec![Vec::new(); leaf_depth];
            dirs[leaf_depth - 1] = leaf_blobs.pop().unwrap();
            for _ in 0..4 {
                for i in (0..leaf_depth - 1).rev() {
                    let next_off = offsets[i + 1];
                    let next_len = lengths[i + 1];
                    let encoded = encode_directory(
                        &[DirEntry {
                            tile_id: 0,
                            offset: next_off,
                            length: next_len,
                            run_length: 0,
                        }],
                        Compression::None,
                    )
                    .unwrap();
                    lengths[i] = encoded.len() as u64;
                    dirs[i] = encoded;
                }
                let mut cur = 0u64;
                for i in 0..leaf_depth {
                    offsets[i] = cur;
                    cur += lengths[i];
                }
            }
            let leaf_section: Vec<u8> = dirs.into_iter().flatten().collect();
            let root_dir = encode_directory(
                &[DirEntry {
                    tile_id: 0,
                    offset: offsets[0],
                    length: lengths[0],
                    run_length: 0,
                }],
                Compression::None,
            )
            .unwrap();

            let root_dir_offset = PMTILES_HEADER_LEN as u64;
            let leaf_dirs_offset = root_dir_offset + root_dir.len() as u64;
            let tile_data_offset = leaf_dirs_offset + leaf_section.len() as u64;
            let header = PmTilesHeader {
                root_dir_offset,
                root_dir_bytes: root_dir.len() as u64,
                json_metadata_offset: 0,
                json_metadata_bytes: 0,
                leaf_dirs_offset,
                leaf_dirs_bytes: leaf_section.len() as u64,
                tile_data_offset,
                tile_data_bytes: payload.len() as u64,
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
            let mut out = header.encode().to_vec();
            out.extend_from_slice(&root_dir);
            out.extend_from_slice(&leaf_section);
            out.extend_from_slice(payload);
            out
        }

        let store = MemoryByteStore::new();
        let pmtiles = PmTilesState::new();

        // Depth 4 (== MAX_LEAF_DEPTH) must succeed in tiler and match cogzilla-pmtiles.
        let depth4_bytes = build_nested_leaf_archive(MAX_LEAF_DEPTH, b"depth4-tile-ok");
        store.insert("mem://leaf/depth4.pmtiles", depth4_bytes);
        let arch4 = open_pmtiles(&store, &pmtiles, "mem://leaf/depth4.pmtiles")
            .await
            .expect("open depth-4 archive");
        let got4 = fetch_passthrough_tile(&pmtiles, &arch4, 0, 0, 0)
            .await
            .expect("depth-4 leaf lookup must succeed");
        assert_eq!(got4.as_ref(), b"depth4-tile-ok");
        assert_eq!(
            pmtiles.metrics.leaf_dir_fetches.load(Ordering::Relaxed),
            MAX_LEAF_DEPTH as u64
        );

        // Depth 5 (> MAX_LEAF_DEPTH) must fail after exactly MAX_LEAF_DEPTH leaf fetches
        // without wasting a 5th fetch.
        let pmtiles5 = PmTilesState::new();
        let depth5_bytes = build_nested_leaf_archive(MAX_LEAF_DEPTH + 1, b"depth5-too-deep");
        store.insert("mem://leaf/depth5.pmtiles", depth5_bytes);
        let arch5 = open_pmtiles(&store, &pmtiles5, "mem://leaf/depth5.pmtiles")
            .await
            .expect("open depth-5 archive");
        let err5 = lookup_tile_byte_range(&pmtiles5, &arch5, 0, 0, 0)
            .await
            .unwrap_err();
        assert!(matches!(err5, TilerError::BadRequest(_)));
        assert_eq!(
            pmtiles5.metrics.leaf_dir_fetches.load(Ordering::Relaxed),
            MAX_LEAF_DEPTH as u64,
            "depth-5 rejection must not waste a 5th leaf directory fetch"
        );
    }

    #[tokio::test]
    async fn point_query_source_changed_retry_recomputes_zoom_and_encoding_from_b() {
        use cogzilla_io::MemoryByteStore;
        use cogzilla_kernel::OutputFormat;
        use cogzilla_pmtiles::PmTilesBuilder;
        use std::sync::atomic::AtomicBool;

        // Also verify is_source_changed unwraps TilerError::Shared.
        let shared_sc = TilerError::Shared(Arc::new(TilerError::Io(IoError::SourceChanged {
            url: "mem://shared".into(),
        })));
        assert!(is_source_changed(&shared_sc));

        let make_terrarium_png = |elev_m: f64| -> Vec<u8> {
            let v = elev_m + 32_768.0;
            let r = (v / 256.0).floor().clamp(0.0, 255.0) as u8;
            let rem = v - f64::from(r) * 256.0;
            let g = rem.floor().clamp(0.0, 255.0) as u8;
            let b = ((rem - f64::from(g)) * 256.0).round().clamp(0.0, 255.0) as u8;
            let mut px = Vec::with_capacity(4 * 4 * 4);
            for _ in 0..16 {
                px.extend_from_slice(&[r, g, b, 255]);
            }
            crate::encode_rgba_output(4, 4, &px, OutputFormat::Png, true).to_vec()
        };

        let make_terrainrgb_png = |elev_m: f64| -> Vec<u8> {
            // TerrainRGB: elev = -10000 + (R*65536 + G*256 + B) * 0.1
            let units = ((elev_m + 10_000.0) * 10.0).round().clamp(0.0, 16_777_215.0) as u32;
            let r = ((units >> 16) & 0xFF) as u8;
            let g = ((units >> 8) & 0xFF) as u8;
            let b = (units & 0xFF) as u8;
            let mut px = Vec::with_capacity(4 * 4 * 4);
            for _ in 0..16 {
                px.extend_from_slice(&[r, g, b, 255]);
            }
            crate::encode_rgba_output(4, 4, &px, OutputFormat::Png, true).to_vec()
        };

        // Archive A: max_zoom = 0, Terrarium encoding, 100 m.
        let mut ba = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_metadata(serde_json::json!({ "encoding": "terrarium" }));
        ba.add_tile(0, 0, 0, make_terrarium_png(100.0)).unwrap();
        let bytes_a = ba.build().unwrap();

        // Archive B: max_zoom = 1, TerrainRGB encoding, 450 m on all z=1 tiles.
        let mut bb = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_metadata(serde_json::json!({ "encoding": "terrainrgb" }));
        let tile_b = make_terrainrgb_png(450.0);
        for x in 0..2 {
            for y in 0..2 {
                bb.add_tile(1, x, y, tile_b.clone()).unwrap();
            }
        }
        let bytes_b = bb.build().unwrap();

        /// Store that swaps URI from A to B right before the first validated tile fetch,
        /// deterministically triggering `IoError::SourceChanged` mid-point-query.
        #[derive(Clone)]
        struct SwapOnValidatedFetchStore {
            inner: MemoryByteStore,
            uri: String,
            bytes_b: Bytes,
            swapped: Arc<AtomicBool>,
        }

        impl ByteStore for SwapOnValidatedFetchStore {
            fn get_range(
                &self,
                uri: &str,
                offset: u64,
                len: u64,
            ) -> impl Future<Output = Result<RangeResponse, IoError>> + cogzilla_io::MaybeSend
            {
                self.inner.get_range(uri, offset, len)
            }
            fn get_range_validated(
                &self,
                uri: &str,
                offset: u64,
                len: u64,
                validator: Option<&RemoteValidator>,
            ) -> impl Future<Output = Result<RangeResponse, IoError>> + cogzilla_io::MaybeSend
            {
                if validator.is_some() && !self.swapped.swap(true, Ordering::SeqCst) {
                    self.inner.insert(self.uri.clone(), self.bytes_b.clone());
                }
                self.inner.get_range_validated(uri, offset, len, validator)
            }
            fn get_suffix(
                &self,
                uri: &str,
                suffix_len: u64,
            ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + cogzilla_io::MaybeSend
            {
                self.inner.get_suffix(uri, suffix_len)
            }
            fn get_size(
                &self,
                uri: &str,
            ) -> impl Future<Output = Result<Option<u64>, IoError>> + cogzilla_io::MaybeSend
            {
                self.inner.get_size(uri)
            }
            fn get_bytes_capped(
                &self,
                uri: &str,
                max_bytes: usize,
            ) -> impl Future<Output = Result<Bytes, IoError>> + cogzilla_io::MaybeSend {
                self.inner.get_bytes_capped(uri, max_bytes)
            }
            fn store_id(&self) -> u64 {
                self.inner.store_id()
            }
        }
        impl CogBlockStore for SwapOnValidatedFetchStore {}

        let uri = "mem://terrain/swap.pmtiles";
        let mem = MemoryByteStore::new();
        mem.insert(uri, bytes_a);
        let store = SwapOnValidatedFetchStore {
            inner: mem,
            uri: uri.to_string(),
            bytes_b: Bytes::from(bytes_b),
            swapped: Arc::new(AtomicBool::new(false)),
        };
        let pmtiles = PmTilesState::new();

        let sample = sample_pmtiles_point_elevation(
            &store, &pmtiles, uri, 10.0, 10.0, 10.0, 10.0, None, None, None,
        )
        .await
        .expect("point query should retry on SourceChanged and recompute zoom & encoding from B");
        assert_eq!(sample.zoom, 1, "retry must recompute max_zoom from archive B");
        assert!(
            (sample.elevation - 450.0).abs() < 0.25,
            "retry must decode with B's terrainrgb encoding (~450 m), got {}",
            sample.elevation
        );
    }

    #[tokio::test]
    async fn open_pmtiles_root_dir_source_changed_retries_in_point_query_and_preserves_b() {
        use cogzilla_io::MemoryByteStore;
        use cogzilla_kernel::OutputFormat;
        use cogzilla_pmtiles::{PmTilesBuilder, encode_directory};
        use std::sync::atomic::AtomicBool;

        let make_terrainrgb_png = |elev_m: f64| -> Vec<u8> {
            let units = ((elev_m + 10_000.0) * 10.0).round().clamp(0.0, 16_777_215.0) as u32;
            let r = ((units >> 16) & 0xFF) as u8;
            let g = ((units >> 8) & 0xFF) as u8;
            let b = (units & 0xFF) as u8;
            let mut px = Vec::with_capacity(4 * 4 * 4);
            for _ in 0..16 {
                px.extend_from_slice(&[r, g, b, 255]);
            }
            crate::encode_rgba_output(4, 4, &px, OutputFormat::Png, true).to_vec()
        };

        // Archive A: root directory sits past SPECULATIVE_OPEN_BYTES (16 KiB) so `open_pmtiles`
        // must issue a second validated fetch for the root directory.
        let tile_a = make_terrainrgb_png(100.0);
        let root_dir_a = encode_directory(
            &[DirEntry {
                tile_id: 0,
                offset: 0,
                length: tile_a.len() as u64,
                run_length: 1,
            }],
            Compression::None,
        )
        .unwrap();
        let meta_a = br#"{"encoding":"terrainrgb"}"#;
        let root_dir_offset_a = SPECULATIVE_OPEN_BYTES + 4096;
        let meta_offset_a = root_dir_offset_a + root_dir_a.len() as u64;
        let tile_offset_a = meta_offset_a + meta_a.len() as u64;
        let header_a = PmTilesHeader {
            root_dir_offset: root_dir_offset_a,
            root_dir_bytes: root_dir_a.len() as u64,
            json_metadata_offset: meta_offset_a,
            json_metadata_bytes: meta_a.len() as u64,
            leaf_dirs_offset: 0,
            leaf_dirs_bytes: 0,
            tile_data_offset: tile_offset_a,
            tile_data_bytes: tile_a.len() as u64,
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
        let mut bytes_a = header_a.encode().to_vec();
        bytes_a.resize(root_dir_offset_a as usize, 0);
        bytes_a.extend_from_slice(&root_dir_a);
        bytes_a.extend_from_slice(meta_a);
        bytes_a.extend_from_slice(&tile_a);

        // Archive B: normal archive with 625 m elevation.
        let mut bb = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None)
            .with_metadata(serde_json::json!({ "encoding": "terrainrgb" }));
        bb.add_tile(0, 0, 0, make_terrainrgb_png(625.0)).unwrap();
        let bytes_b = bb.build().unwrap();

        #[derive(Clone)]
        struct SwapOnRootDirFetchStore {
            inner: MemoryByteStore,
            uri: String,
            bytes_b: Bytes,
            swapped: Arc<AtomicBool>,
        }

        impl ByteStore for SwapOnRootDirFetchStore {
            fn get_range(
                &self,
                uri: &str,
                offset: u64,
                len: u64,
            ) -> impl Future<Output = Result<RangeResponse, IoError>> + cogzilla_io::MaybeSend
            {
                self.inner.get_range(uri, offset, len)
            }
            fn get_range_validated(
                &self,
                uri: &str,
                offset: u64,
                len: u64,
                validator: Option<&RemoteValidator>,
            ) -> impl Future<Output = Result<RangeResponse, IoError>> + cogzilla_io::MaybeSend
            {
                if validator.is_some() && !self.swapped.swap(true, Ordering::SeqCst) {
                    self.inner.insert(self.uri.clone(), self.bytes_b.clone());
                }
                self.inner.get_range_validated(uri, offset, len, validator)
            }
            fn get_suffix(
                &self,
                uri: &str,
                suffix_len: u64,
            ) -> impl Future<Output = Result<Option<RangeResponse>, IoError>> + cogzilla_io::MaybeSend
            {
                self.inner.get_suffix(uri, suffix_len)
            }
            fn get_size(
                &self,
                uri: &str,
            ) -> impl Future<Output = Result<Option<u64>, IoError>> + cogzilla_io::MaybeSend
            {
                self.inner.get_size(uri)
            }
            fn get_bytes_capped(
                &self,
                uri: &str,
                max_bytes: usize,
            ) -> impl Future<Output = Result<Bytes, IoError>> + cogzilla_io::MaybeSend {
                self.inner.get_bytes_capped(uri, max_bytes)
            }
            fn store_id(&self) -> u64 {
                self.inner.store_id()
            }
        }
        impl CogBlockStore for SwapOnRootDirFetchStore {}

        let uri = "mem://terrain/root-dir-swap.pmtiles";
        let mem = MemoryByteStore::new();
        mem.insert(uri, bytes_a);
        let store = SwapOnRootDirFetchStore {
            inner: mem,
            uri: uri.to_string(),
            bytes_b: Bytes::from(bytes_b),
            swapped: Arc::new(AtomicBool::new(false)),
        };
        let pmtiles = PmTilesState::new();

        // Point query must catch SourceChanged raised inside open_pmtiles (root dir fetch),
        // retry once, and succeed with archive B.
        let sample = sample_pmtiles_point_elevation(
            &store, &pmtiles, uri, 0.0, 0.0, 0.0, 0.0, None, None, None,
        )
        .await
        .expect("point query should retry SourceChanged from open_pmtiles root dir fetch");
        assert!(
            (sample.elevation - 625.0).abs() < 0.25,
            "expected ~625 m from archive B, got {}",
            sample.elevation
        );
        assert!(store.swapped.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn open_archive_drop_mid_fetch_prunes_inflight_1661() {
        use std::future::Future;
        use std::task::{Context, Poll, Waker};
        use tokio::net::TcpListener;

        // Local TCP server that accepts a connection and stalls without replying.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let accepted = Arc::new(tokio::sync::Notify::new());
        let accepted_srv = accepted.clone();
        let srv = tokio::spawn(async move {
            if let Ok((_sock, _)) = listener.accept().await {
                accepted_srv.notify_one();
                std::future::pending::<()>().await;
            }
        });

        let store = cogzilla_io::CogStore::new(1024 * 1024);
        let pmtiles = PmTilesState::new();
        let url = format!("http://{addr}/hung.pmtiles");
        let mut cx = Context::from_waker(Waker::noop());

        let mut fut = Box::pin(open_pmtiles(&store, &pmtiles, &url));
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        assert_eq!(pmtiles.archive_cache.inflight_len(), 1);
        drop(fut);
        assert_eq!(
            pmtiles.archive_cache.inflight_len(),
            0,
            "dropping open_pmtiles mid-fetch must prune archive_cache.inflight"
        );
        srv.abort();
    }

    #[tokio::test]
    async fn sample_pmtiles_point_rgb_rgba_terrain_and_mvt() {
        use cogzilla_io::MemoryByteStore;
        use cogzilla_kernel::OutputFormat;
        use cogzilla_pmtiles::PmTilesBuilder;

        // 1. Ordinary 3-channel RGB PNG at 1/1/0 with pixel [100, 150, 200] (exact #1875 repro).
        let mut rgb_px = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            rgb_px.extend_from_slice(&[100, 150, 200, 255]);
        }
        let rgb_png = crate::encode_rgba_output(4, 4, &rgb_px, OutputFormat::Png, false).to_vec();
        let mut rgb_builder = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None);
        rgb_builder.add_tile(1, 1, 0, rgb_png).unwrap();
        let rgb_bytes = rgb_builder.build().unwrap();

        let store = MemoryByteStore::new();
        let rgb_uri = "mem://pmtiles/rgb.pmtiles";
        store.insert(rgb_uri, rgb_bytes);
        let pmtiles = PmTilesState::new();

        // Point (45, 30) falls inside 1/1/0.
        let sample = sample_pmtiles_point(
            &store, &pmtiles, rgb_uri, 45.0, 30.0, 45.0, 30.0, None, None, None,
        )
        .await
        .expect("RGB point sample should succeed");
        assert_eq!(sample.zoom, 1);
        assert_eq!(
            sample.values,
            PmTilesPointValues::Raster(vec![100.0, 150.0, 200.0])
        );

        // Nodata masks matching channel value to NaN.
        let sample_nd = sample_pmtiles_point(
            &store,
            &pmtiles,
            rgb_uri,
            45.0,
            30.0,
            45.0,
            30.0,
            None,
            None,
            Some(150.0),
        )
        .await
        .expect("RGB point sample with nodata should succeed");
        match sample_nd.values {
            PmTilesPointValues::Raster(v) => {
                assert_eq!(v.len(), 3);
                assert_eq!(v[0], 100.0);
                assert!(v[1].is_nan(), "expected G=150 masked to NaN, got {}", v[1]);
                assert_eq!(v[2], 200.0);
            }
            other => panic!("expected Raster values, got {other:?}"),
        }

        // Explicit terrain_encoding override on the same archive decodes elevation.
        let sample_terr = sample_pmtiles_point(
            &store,
            &pmtiles,
            rgb_uri,
            45.0,
            30.0,
            45.0,
            30.0,
            None,
            Some(TerrainEncoding::Terrarium),
            None,
        )
        .await
        .expect("terrarium override should decode elevation");
        match sample_terr.values {
            PmTilesPointValues::Elevation(elev) => {
                let expected = 100.0 * 256.0 + 150.0 + 200.0 / 256.0 - 32_768.0;
                assert!(
                    (elev - expected).abs() < 1e-3,
                    "expected {expected}, got {elev}"
                );
            }
            other => panic!("expected Elevation, got {other:?}"),
        }

        // Point outside single-tile archive bounds -> NotFound.
        let oob_err = sample_pmtiles_point(
            &store, &pmtiles, rgb_uri, -90.0, 45.0, -90.0, 45.0, None, None, None,
        )
        .await
        .unwrap_err();
        assert!(matches!(oob_err, TilerError::NotFound(_)));

        // Interior sparse hole (1/0/0 absent inside bounds spanning 1/1/0 and 1/0/1) -> NoContent.
        let mut sparse_builder = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None);
        let tile_png = crate::encode_rgba_output(4, 4, &rgb_px, OutputFormat::Png, false).to_vec();
        sparse_builder.add_tile(1, 1, 0, tile_png.clone()).unwrap();
        sparse_builder.add_tile(1, 0, 1, tile_png).unwrap();
        let sparse_uri = "mem://pmtiles/rgb-sparse.pmtiles";
        store.insert(sparse_uri, sparse_builder.build().unwrap());
        let hole_err = sample_pmtiles_point(
            &store, &pmtiles, sparse_uri, -90.0, 45.0, -90.0, 45.0, None, None, None,
        )
        .await
        .unwrap_err();
        assert!(matches!(hole_err, TilerError::NoContent));

        // 2. 4-channel RGBA PNG at 0/0/0: left half opaque [10, 20, 30, 255], right half transparent [10, 20, 30, 0].
        let mut rgba_px = Vec::with_capacity(4 * 4 * 4);
        for _y in 0..4 {
            for x in 0..4 {
                if x < 2 {
                    rgba_px.extend_from_slice(&[10, 20, 30, 255]);
                } else {
                    rgba_px.extend_from_slice(&[10, 20, 30, 0]);
                }
            }
        }
        let rgba_png = crate::encode_rgba_output(4, 4, &rgba_px, OutputFormat::Png, true).to_vec();
        let mut rgba_builder = PmTilesBuilder::new(TileType::Png)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None);
        rgba_builder.add_tile(0, 0, 0, rgba_png).unwrap();
        let rgba_uri = "mem://pmtiles/rgba.pmtiles";
        store.insert(rgba_uri, rgba_builder.build().unwrap());

        // Left half (lon=-90) -> opaque pixel [10, 20, 30].
        let opaque = sample_pmtiles_point(
            &store, &pmtiles, rgba_uri, -90.0, 0.0, -90.0, 0.0, None, None, None,
        )
        .await
        .expect("RGBA opaque sample");
        assert_eq!(
            opaque.values,
            PmTilesPointValues::Raster(vec![10.0, 20.0, 30.0])
        );

        // Right half (lon=90) -> transparent pixel [NaN, NaN, NaN].
        let transparent = sample_pmtiles_point(
            &store, &pmtiles, rgba_uri, 90.0, 0.0, 90.0, 0.0, None, None, None,
        )
        .await
        .expect("RGBA transparent sample");
        match transparent.values {
            PmTilesPointValues::Raster(v) => {
                assert_eq!(v.len(), 3);
                assert!(v.iter().all(|x| x.is_nan()), "expected all NaN, got {v:?}");
            }
            other => panic!("expected Raster values, got {other:?}"),
        }

        // 3. MVT vector archive -> BadRequest.
        let mut mvt_builder = PmTilesBuilder::new(TileType::Mvt)
            .with_internal_compression(Compression::None)
            .with_tile_compression(Compression::None);
        mvt_builder.add_tile(0, 0, 0, vec![0x1a, 0x00]).unwrap();
        let mvt_uri = "mem://pmtiles/vec.pmtiles";
        store.insert(mvt_uri, mvt_builder.build().unwrap());
        let mvt_err = sample_pmtiles_point(
            &store, &pmtiles, mvt_uri, 0.0, 0.0, 0.0, 0.0, None, None, None,
        )
        .await
        .unwrap_err();
        assert!(matches!(mvt_err, TilerError::BadRequest(_)));
    }
}
