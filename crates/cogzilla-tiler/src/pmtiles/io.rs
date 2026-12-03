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
                (rv.etag.is_some() || rv.last_modified.is_some()).then_some(rv);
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
                freshness: PmTilesFreshness::Cloud,
                last_used: AtomicU64::new(cache.budget.touch()),
            }));
        };
        match &source {
            CogSource::LocalFile { .. } => {
                let local_path = cogzilla_io::resolve_local_or_reject_scheme(url)?;
                let meta = std::fs::metadata(local_path).map_err(IoError::Fs)?;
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
                let freshness = PmTilesFreshness::Remote {
                    validator: rv,
                    opened_at: Instant::now(),
                    last_checked_ms: AtomicU64::new(0),
                    revalidate_lock: tokio::sync::Mutex::new(()),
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
            cache.insert_and_evict(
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
    for _depth in 0..MAX_LEAF_DEPTH {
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
    let range = match lookup_tile_byte_range(pmtiles, archive, z, x, y).await {
        Ok(r) => r,
        Err(e) if is_source_changed(&e) => {
            pmtiles.archive_cache.remove_entry(io.store_id(), url.trim());
            let fresh = open_pmtiles(io, pmtiles, url).await?;
            lookup_tile_byte_range(pmtiles, &fresh, z, x, y).await?
        }
        Err(e) => return Err(e),
    };
    let Some((off, len)) = range else {
        pmtiles.metrics.tile_holes.fetch_add(1, Ordering::Relaxed);
        return Err(TilerError::NoContent);
    };
    let bytes = match fetch_uncompressed_tile_payload(pmtiles, archive, off, len).await {
        Ok(b) => b,
        Err(e) if is_source_changed(&e) => {
            pmtiles.archive_cache.remove_entry(io.store_id(), url.trim());
            let fresh = open_pmtiles(io, pmtiles, url).await?;
            let Some((f_off, f_len)) = lookup_tile_byte_range(pmtiles, &fresh, z, x, y).await?
            else {
                pmtiles.metrics.tile_holes.fetch_add(1, Ordering::Relaxed);
                return Err(TilerError::NoContent);
            };
            fetch_uncompressed_tile_payload(pmtiles, &fresh, f_off, f_len).await?
        }
        Err(e) => return Err(e),
    };
    pmtiles
        .metrics
        .passthrough_hits
        .fetch_add(1, Ordering::Relaxed);
    Ok(bytes)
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
    let archive = open_pmtiles(io, pmtiles, url).await?;
    if archive.header.tile_type == TileType::Mvt {
        return Err(TilerError::BadRequest(
            "PMTiles archive contains MVT vector tiles; point sampling is only supported on raster and terrain archives".into(),
        ));
    }
    let meta = archive.metadata(pmtiles).await?;
    let encoding = encoding_override.or(meta.terrain_encoding).ok_or_else(|| {
        TilerError::BadRequest(
            "PMTiles archive has no terrain encoding (metadata 'encoding' or terrain_encoding='terrarium'|'terrainrgb' required for point sampling)".into(),
        )
    })?;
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

    let band = match fetch_and_decode_elevation(pmtiles, &archive, z, tx, ty, encoding).await {
        Ok(b) => b,
        Err(e) if is_source_changed(&e) => {
            pmtiles.archive_cache.remove_entry(io.store_id(), url.trim());
            let fresh = open_pmtiles(io, pmtiles, url).await?;
            fetch_and_decode_elevation(pmtiles, &fresh, z, tx, ty, encoding).await?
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

    Ok(PmTilesPointSample {
        elevation: elev,
        zoom: z,
    })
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
    async fn open_archive_drop_mid_fetch_prunes_inflight_1661() {
        use std::future::Future;
        use std::task::{Context, Poll, Wake, Waker};
        use tokio::net::TcpListener;

        struct NoopWake;
        impl Wake for NoopWake {
            fn wake(self: Arc<Self>) {}
        }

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
        let waker = Waker::from(Arc::new(NoopWake));
        let mut cx = Context::from_waker(&waker);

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
}
