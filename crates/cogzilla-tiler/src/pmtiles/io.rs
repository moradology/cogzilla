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
use cogzilla_proj::lonlat_deg_to_mercator;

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

async fn try_get_fresh_cached<S: CogBlockStore>(
    io: &S,
    pmtiles: &PmTilesState,
    store_id: u64,
    url: &str,
) -> Result<Option<Arc<OpenedPmTiles>>, TilerError> {
    let cache = &pmtiles.archive_cache;
    if let Some(existing) = cache.get_entry(store_id, url)
        && is_cached_archive_fresh(io, pmtiles, &existing).await?
    {
        cache.touch(&existing);
        ensure_supported_archive_header(&existing.header)?;
        return Ok(Some(existing));
    }
    Ok(None)
}

async fn open_speculative_pmtiles(
    store_id: u64,
    url: &str,
    cache_url: &str,
    backend: PmTilesBackend,
    scheme_tag: &str,
    unversioned_tag: &str,
    pmtiles: &PmTilesState,
) -> Result<Arc<OpenedPmTiles>, TilerError> {
    // Speculative 16 KiB single-GET archive open.
    let first = backend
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
        .ok_or_else(|| TilerError::BadRequest("PMTiles root directory span overflow".into()))?;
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
        let fetched = backend
            .fetch_range_with_meta(header.root_dir_offset, root_end, Some(&rv))
            .await?
            .bytes;
        if (fetched.len() as u64) < header.root_dir_bytes {
            return Err(TilerError::Upstream(
                "PMTiles root directory read truncated".into(),
            ));
        }
        fetched
    };
    let root_dir = header
        .parse_root_directory(&root_bytes)
        .map_err(map_pmtiles_err)?;

    let metadata = tokio::sync::OnceCell::new();
    if header.json_metadata_bytes == 0 {
        let _ = metadata.set(Arc::new(PmTilesMetadata::default()));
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
        let _ = metadata.set(Arc::new(md));
    }

    let open_gen = pmtiles.metrics.archives_opened.load(Ordering::Relaxed) + 1;
    let has_validator = rv.is_present();
    let validator = if has_validator {
        format!(
            "{scheme_tag}:{}:{}:{}",
            rv.etag.as_deref().unwrap_or(""),
            rv.last_modified.as_deref().unwrap_or(""),
            first.total_size.unwrap_or(0)
        )
    } else {
        format!("{unversioned_tag}:gen:{open_gen}")
    };
    let remote_validator = has_validator.then_some(rv.clone());
    let freshness = if has_validator {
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
        cache_url: cache_url.to_string(),
        backend,
        header,
        root_dir,
        metadata,
        validator,
        remote_validator,
        freshness,
        last_used: AtomicU64::new(pmtiles.archive_cache.budget.touch()),
    }))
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
    // Namespace PMTiles cache & inflight keys by the active provider mount ID so scheme remounts
    // immediately isolate new providers across all engines sharing the store (#3400).
    let cache_url: std::borrow::Cow<'_, str> = match io.provider_mount_id(url) {
        Some(mid) => std::borrow::Cow::Owned(format!("{url}\0m={mid}")),
        None => std::borrow::Cow::Borrowed(url),
    };
    if let Some(existing) = try_get_fresh_cached(io, pmtiles, store_id, &cache_url).await? {
        return Ok(existing);
    }

    let guard = cache.lock_inflight(store_id, &cache_url).await;
    if let Some(existing) = try_get_fresh_cached(io, pmtiles, store_id, &cache_url).await? {
        return Ok(existing);
    }

    let opened_res: Result<Arc<OpenedPmTiles>, TilerError> = async {
        let Some(source) = io.try_open_native_source(url)? else {
            cogzilla_io::check_uri_allowed(url)?;
            let backend = PmTilesBackend::Generic(Arc::new(ByteStoreRangeReader {
                store: io.clone(),
                uri: url.to_string(),
            }));
            return open_speculative_pmtiles(
                store_id, url, &cache_url, backend, "store", "store", pmtiles,
            )
            .await;
        };
        match &source {
            CogSource::LocalFile { .. } => {
                let local_path = cogzilla_io::internal::resolve_local_or_reject_scheme(url)?;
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
                let root_dir = header
                    .parse_root_directory(&root_bytes)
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
                        Some(
                            first[header.json_metadata_offset as usize..meta_end as usize].to_vec(),
                        )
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
                    cache_url: cache_url.to_string(),
                    backend: PmTilesBackend::Native(Box::new(source)),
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
            | CogSource::RemoteAzure { .. }
            | CogSource::Custom { .. } => {
                let scheme_tag = match source {
                    CogSource::RemoteHttp { .. } => "http",
                    CogSource::RemoteS3 { .. } => "s3",
                    CogSource::RemoteGcs { .. } => "gcs",
                    CogSource::RemoteAzure { .. } => "azure",
                    CogSource::Custom { .. } => "custom",
                    CogSource::LocalFile { .. } => unreachable!(),
                };
                open_speculative_pmtiles(
                    store_id,
                    url,
                    &cache_url,
                    PmTilesBackend::Native(Box::new(source)),
                    scheme_tag,
                    "remote",
                    pmtiles,
                )
                .await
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
                guard.epoch(),
                archive_cache_key(store_id, &cache_url),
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
                    archive.store_id, archive.cache_url, archive.validator
                );
                let leaf = pmtiles
                    .leaf_dir_cache
                    .get_or_fetch(&cache_key, || async {
                        let raw = archive.fetch_range(pmtiles, start, end).await?;
                        if (raw.len() as u64) < length {
                            return Err(TilerError::Upstream(format!(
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
        return Err(TilerError::Upstream(format!(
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
    crate::work::current_cancel_probe().check()?;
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
        return Err(TilerError::Empty);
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
                .remove_if_same(io.store_id(), &archive.cache_url, archive);
            let fresh = open_pmtiles(io, pmtiles, url).await?;
            fetch_passthrough_tile(pmtiles, &fresh, z, x, y).await
        }
        Err(e) => Err(e),
    }
}

pub(super) struct GridDecodeBudget<'a> {
    budget: &'a Arc<cogzilla_rt::WorkingMemoryBudget>,
    retained: std::sync::Mutex<Vec<cogzilla_rt::WorkingMemoryLease>>,
}

impl<'a> GridDecodeBudget<'a> {
    pub(super) fn new(budget: &'a Arc<cogzilla_rt::WorkingMemoryBudget>) -> Self {
        Self {
            budget,
            retained: Default::default(),
        }
    }
}

async fn fetch_and_decode_cached<F>(
    pmtiles: &PmTilesState,
    archive: &OpenedPmTiles,
    (z, x, y): (u8, u32, u32),
    grid: Option<&GridDecodeBudget<'_>>,
    key_tag: &str,
    decode: F,
) -> Result<Option<CachedDecodedTile>, TilerError>
where
    F: FnOnce(
        &[u8],
        cogzilla_codec::ImageFormatHint,
    ) -> Result<(CachedDecodedTile, usize), TilerError>,
{
    if !archive.header.tile_within_bounds(z, x, y) {
        return Ok(None);
    }
    let probe = crate::work::current_cancel_probe();
    probe.check()?;
    let hint = tile_type_image_hint(archive.header.tile_type)?;
    let cache_key = format!(
        "s{}:{key_tag}:{}#{}:{z}/{x}/{y}",
        archive.store_id, archive.cache_url, archive.validator
    );
    let mut lease = None;
    let cached = pmtiles
        .decoded_tile_cache
        .get_or_decode(&cache_key, || async {
            let Some((off, len)) = lookup_tile_byte_range(pmtiles, archive, z, x, y).await? else {
                return Ok(None);
            };
            let bytes = fetch_uncompressed_tile_payload(pmtiles, archive, off, len).await?;
            if let Some(grid) = grid {
                let (w, h) =
                    cogzilla_codec::raster_image_dimensions(&bytes, hint).map_err(map_codec_err)?;
                // Filtered scanlines, interleaved image and alpha-expanded bands overlap.
                lease = Some(
                    grid.budget
                        .try_acquire(u64::from(w).saturating_mul(h.into()).saturating_mul(24))?,
                );
            }
            probe.check()?;
            let (entry, byte_len) = decode(&bytes, hint)?;
            pmtiles
                .metrics
                .bytes_decoded
                .fetch_add(byte_len as u64, Ordering::Relaxed);
            Ok(Some(entry))
        })
        .await?;
    if let (Some(grid), Some(tile)) = (grid, &cached) {
        let bytes = tile.byte_len() as u64;
        let retained = match lease {
            Some(mut lease) => {
                lease.try_grow_to(bytes)?;
                lease.shrink_to(bytes);
                lease
            }
            None => grid.budget.try_acquire(bytes)?,
        };
        grid.retained
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(retained);
    }
    Ok(cached)
}

pub async fn fetch_and_decode_elevation(
    pmtiles: &PmTilesState,
    archive: &OpenedPmTiles,
    z: u8,
    x: u32,
    y: u32,
    encoding: TerrainEncoding,
) -> Result<Option<Arc<DecodedBand>>, TilerError> {
    fetch_grid_elevation(pmtiles, archive, z, x, y, encoding, None).await
}

pub(super) async fn fetch_grid_elevation(
    pmtiles: &PmTilesState,
    archive: &OpenedPmTiles,
    z: u8,
    x: u32,
    y: u32,
    encoding: TerrainEncoding,
    grid: Option<&GridDecodeBudget<'_>>,
) -> Result<Option<Arc<DecodedBand>>, TilerError> {
    let tag = format!("elev:{}", encoding.as_str());
    let cached = fetch_and_decode_cached(pmtiles, archive, (z, x, y), grid, &tag, |bytes, hint| {
        let (_, _, band) = decode_terrain_tile(bytes, hint, encoding).map_err(map_codec_err)?;
        let len = band.data.byte_len();
        Ok((CachedDecodedTile::Elevation(Arc::new(band)), len))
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
    fetch_grid_raster(pmtiles, archive, z, x, y, apply_alpha_mask, None).await
}

pub(super) async fn fetch_grid_raster(
    pmtiles: &PmTilesState,
    archive: &OpenedPmTiles,
    z: u8,
    x: u32,
    y: u32,
    apply_alpha_mask: bool,
    grid: Option<&GridDecodeBudget<'_>>,
) -> Result<Option<Arc<DecodedTile>>, TilerError> {
    let tag = format!("rast:{}", u8::from(apply_alpha_mask));
    let cached = fetch_and_decode_cached(pmtiles, archive, (z, x, y), grid, &tag, |bytes, hint| {
        let tile = decode_raster_tile(bytes, hint, apply_alpha_mask).map_err(map_codec_err)?;
        let len: usize = tile.bands.iter().map(|b| b.data.byte_len()).sum();
        Ok((CachedDecodedTile::Raster(Arc::new(tile)), len))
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

fn tile_pixel_idx(fx: f64, fy: f64, tx: u32, ty: u32, width: u32, height: u32) -> usize {
    let tw = width.max(1) as usize;
    let th = height.max(1) as usize;
    let lx = (((fx - tx as f64) * (tw as f64)).floor() as usize).min(tw - 1);
    let ly = (((fy - ty as f64) * (th as f64)).floor() as usize).min(th - 1);
    ly * tw + lx
}

fn mask_point_nodata(val: f32, nodata: Option<f64>) -> f32 {
    match nodata {
        Some(nd) if !nd.is_nan() && f64::from(val) == nd => f32::NAN,
        _ => val,
    }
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
        macro_rules! retry_if_changed {
            ($expr:expr) => {
                match $expr {
                    Ok(v) => v,
                    Err(e) if attempt == 0 && is_source_changed(&e) => {
                        pmtiles.archive_cache.remove_if_same(
                            io.store_id(),
                            &archive.cache_url,
                            &archive,
                        );
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            };
        }
        if archive.header.tile_type == TileType::Mvt {
            return Err(TilerError::BadRequest(
                "PMTiles archive contains MVT vector tiles; point sampling is only supported on raster and terrain archives".into(),
            ));
        }
        let meta = retry_if_changed!(archive.metadata(pmtiles).await);
        let encoding = encoding_override.or(meta.terrain_encoding);
        if require_terrain && encoding.is_none() {
            return Err(TilerError::BadRequest(
                "PMTiles archive has no terrain encoding (metadata 'encoding' or terrain_encoding='terrarium'|'terrainrgb' required for point sampling)".into(),
            ));
        }
        if !archive.header.point_within_bounds(norm_lon, lat) {
            return Err(TilerError::OutOfBounds(format!(
                "point ({orig_px}, {orig_py}) is outside PMTiles archive bounds"
            )));
        }

        let z = match z_override {
            Some(zv) => {
                if zv < archive.header.min_zoom || zv > archive.header.max_zoom {
                    return Err(TilerError::OutOfBounds(format!(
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
            let Some(band) = retry_if_changed!(
                fetch_and_decode_elevation(pmtiles, &archive, z, tx, ty, encoding).await
            ) else {
                return Err(TilerError::Empty);
            };
            let idx = tile_pixel_idx(fx, fy, tx, ty, band.width, band.height);
            let elev = mask_point_nodata(band.data.get_f32(idx), nodata);
            return Ok(PmTilesPointResult {
                values: PmTilesPointValues::Elevation(elev),
                zoom: z,
            });
        }

        let Some(tile) =
            retry_if_changed!(fetch_and_decode_raster(pmtiles, &archive, z, tx, ty, true).await)
        else {
            return Err(TilerError::Empty);
        };
        let n_channels = tile.bands.len();
        if n_channels == 0 {
            return Err(TilerError::Upstream(
                "decoded raster tile has 0 bands".into(),
            ));
        }
        let data_bands = if n_channels == 4 { 3 } else { n_channels };
        let idx = tile_pixel_idx(fx, fy, tx, ty, tile.bands[0].width, tile.bands[0].height);
        let vals = tile.bands[..data_bands]
            .iter()
            .map(|band| mask_point_nodata(band.data.get_f32(idx), nodata))
            .collect();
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
mod tests;
