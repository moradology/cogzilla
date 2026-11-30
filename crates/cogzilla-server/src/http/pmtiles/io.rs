use super::*;

pub(super) async fn open_pmtiles(
    io: &cogzilla_io::CogStore,
    raw_url: &str,
) -> Result<Arc<OpenedPmTiles>, PmTilesRouteError> {
    let url = raw_url.trim();
    if url.is_empty() {
        return Err(PmTilesRouteError::BadRequest(
            "missing required query parameter 'url'".into(),
        ));
    }
    let cache = pmtiles_archive_cache();
    if let Some(existing) = cache.map.get(url).map(|e| Arc::clone(e.value()))
        && is_cached_archive_fresh(io, &existing).await?
    {
        cache.touch(&existing);
        ensure_supported_archive_header(&existing.header)?;
        return Ok(existing);
    }

    let lock = cache.acquire_lock(url);
    let _guard = lock.lock().await;
    if let Some(existing) = cache.map.get(url).map(|e| Arc::clone(e.value()))
        && is_cached_archive_fresh(io, &existing).await?
    {
        cache.touch(&existing);
        drop(_guard);
        cache.release_lock(url, &lock);
        ensure_supported_archive_header(&existing.header)?;
        return Ok(existing);
    }

        let opened_res: Result<Arc<OpenedPmTiles>, PmTilesRouteError> = async {
            let source = io.open_source(url)?;
            match &source {
                CogSource::LocalMmap { mmap } => {
                    let local_path = cogzilla_io::resolve_local_or_reject_scheme(url)?;
                    let meta = std::fs::metadata(local_path).map_err(IoError::Fs)?;
                    let header = PmTilesHeader::parse(mmap)?;
                    ensure_supported_archive_header(&header)?;
                    let root_end = header
                        .root_dir_offset
                        .checked_add(header.root_dir_bytes)
                        .and_then(|e| usize::try_from(e).ok())
                        .filter(|&e| e <= mmap.len())
                        .ok_or_else(|| {
                            PmTilesRouteError::BadRequest(
                                "PMTiles root directory extends past end of local file".into(),
                            )
                        })?;
                    let root_dir = parse_directory(
                        &mmap[header.root_dir_offset as usize..root_end],
                        header.internal_compression,
                    )?;
                    let cell = tokio::sync::OnceCell::new();
                    if header.json_metadata_bytes == 0 {
                        let _ = cell.set(Arc::new(PmTilesMetadata::default()));
                    } else if let Some(meta_end) = header
                        .json_metadata_offset
                        .checked_add(header.json_metadata_bytes)
                        .and_then(|e| usize::try_from(e).ok())
                        .filter(|&e| e <= mmap.len())
                    {
                        let md = PmTilesMetadata::from_compressed(
                            &mmap[header.json_metadata_offset as usize..meta_end],
                            header.internal_compression,
                        )?;
                        let _ = cell.set(Arc::new(md));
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
                        url: url.to_string(),
                        source,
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
                    let header = PmTilesHeader::parse(&first.bytes)?;
                    ensure_supported_archive_header(&header)?;
                    let root_end = header
                        .root_dir_offset
                        .checked_add(header.root_dir_bytes)
                        .ok_or_else(|| {
                            PmTilesRouteError::BadRequest("PMTiles root directory span overflow".into())
                        })?;
                    let root_bytes = if root_end <= first.bytes.len() as u64 {
                        first.bytes.slice(header.root_dir_offset as usize..root_end as usize)
                    } else {
                        if header.root_dir_bytes > MAX_DECOMPRESSED_DIR_BYTES as u64 {
                            return Err(PmTilesRouteError::BadRequest(
                                "PMTiles root directory exceeds maximum size limit".into(),
                            ));
                        }
                        let fetched = source
                            .fetch_range_with_meta(header.root_dir_offset, root_end, Some(&rv))
                            .await?
                            .bytes;
                        if (fetched.len() as u64) < header.root_dir_bytes {
                            return Err(PmTilesRouteError::BadGateway(
                                "PMTiles root directory read truncated".into(),
                            ));
                        }
                        fetched
                    };
                    let root_dir =
                        parse_directory(&root_bytes, header.internal_compression)?;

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
                        )?;
                        let _ = cell.set(Arc::new(md));
                    }

                    let open_gen = PMTILES_METRICS.archives_opened.load(Ordering::Relaxed) + 1;
                    let validator = if rv.etag.is_some() || rv.last_modified.is_some() {
                        format!(
                            "http:{}:{}:{}",
                            rv.etag.as_deref().unwrap_or(""),
                            rv.last_modified.as_deref().unwrap_or(""),
                            first.total_size.unwrap_or(0)
                        )
                    } else {
                        format!("remote:gen:{open_gen}")
                    };
                    let is_http = matches!(source, CogSource::RemoteHttp { .. });
                    let remote_validator = (rv.etag.is_some() || rv.last_modified.is_some()).then_some(rv.clone());
                    let freshness = if is_http {
                        PmTilesFreshness::Remote {
                            validator: rv,
                            opened_at: Instant::now(),
                            last_checked_ms: AtomicU64::new(0),
                            revalidate_lock: tokio::sync::Mutex::new(()),
                        }
                    } else {
                        PmTilesFreshness::Cloud
                    };
                    Ok(Arc::new(OpenedPmTiles {
                        url: url.to_string(),
                        source,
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
            PMTILES_METRICS.archives_opened.fetch_add(1, Ordering::Relaxed);
            cache.insert_and_evict(url.to_string(), Arc::clone(&arc), io.max_open_uris());
            drop(_guard);
            cache.release_lock(url, &lock);
            Ok(arc)
        }
        Err(e) => {
            drop(_guard);
            cache.release_lock(url, &lock);
            Err(e)
        }
    }
}

pub(super) async fn lookup_tile_byte_range(
    archive: &OpenedPmTiles,
    z: u8,
    x: u32,
    y: u32,
) -> Result<Option<(u64, u64)>, PmTilesRouteError> {
    let tid = zxy_to_tile_id(z, x, y)?;
    let mut cur_dir: Option<Arc<Vec<DirEntry>>> = None;
    for _depth in 0..MAX_LEAF_DEPTH {
        let entries: &[DirEntry] = match cur_dir {
            Some(ref arc) => arc.as_slice(),
            None => &archive.root_dir,
        };
        match lookup_entry(entries, tid) {
            DirLookup::Tile { offset, length } => {
                let abs_off = archive.header.tile_data_offset.checked_add(offset).ok_or_else(|| {
                    PmTilesRouteError::BadRequest("PMTiles tile offset overflow".into())
                })?;
                if length > MAX_PMTILES_TILE_BYTES as u64 {
                    return Err(PmTilesRouteError::BadRequest(format!(
                        "PMTiles tile length {length} exceeds {MAX_PMTILES_TILE_BYTES} byte limit"
                    )));
                }
                return Ok(Some((abs_off, length)));
            }
            DirLookup::Missing => return Ok(None),
            DirLookup::Leaf { offset, length } => {
                if length > MAX_DECOMPRESSED_DIR_BYTES as u64 {
                    return Err(PmTilesRouteError::BadRequest(format!(
                        "PMTiles leaf directory length {length} exceeds limit"
                    )));
                }
                let cache_key = format!("{}#{}@{offset}:{length}", archive.url, archive.validator);
                let leaf = pmtiles_leaf_dir_cache()
                    .get_or_fetch(&cache_key, || async {
                        let start = archive.header.leaf_dirs_offset.checked_add(offset).ok_or_else(|| {
                            PmTilesRouteError::BadRequest("PMTiles leaf directory offset overflow".into())
                        })?;
                        let end = start.checked_add(length).ok_or_else(|| {
                            PmTilesRouteError::BadRequest("PMTiles leaf directory end overflow".into())
                        })?;
                        let raw = archive.fetch_range(start, end).await?;
                        if (raw.len() as u64) < length {
                            return Err(PmTilesRouteError::BadGateway(format!(
                                "PMTiles leaf directory truncated: expected {length} bytes, got {}",
                                raw.len()
                            )));
                        }
                        PMTILES_METRICS.leaf_dir_fetches.fetch_add(1, Ordering::Relaxed);
                        let parsed = parse_directory(
                            &raw[..length as usize],
                            archive.header.internal_compression,
                        )?;
                        Ok(Arc::new(parsed))
                    })
                    .await?;
                cur_dir = Some(leaf);
            }
        }
    }
    Err(PmTilesRouteError::BadRequest(
        "PMTiles leaf directory depth exceeded maximum allowed nesting".into(),
    ))
}

pub(super) async fn fetch_raw_tile_payload(
    archive: &OpenedPmTiles,
    abs_offset: u64,
    length: u64,
) -> Result<Bytes, PmTilesRouteError> {
    let end = abs_offset.checked_add(length).ok_or_else(|| {
        PmTilesRouteError::BadRequest("PMTiles tile byte range overflow".into())
    })?;
    let raw = archive.fetch_range(abs_offset, end).await?;
    if (raw.len() as u64) < length {
        return Err(PmTilesRouteError::BadGateway(format!(
            "PMTiles tile payload truncated: expected {length} bytes, got {}",
            raw.len()
        )));
    }
    PMTILES_METRICS.tiles_fetched.fetch_add(1, Ordering::Relaxed);
    Ok(raw.slice(..length as usize))
}

pub(super) async fn fetch_uncompressed_tile_payload(
    archive: &OpenedPmTiles,
    abs_offset: u64,
    length: u64,
) -> Result<Bytes, PmTilesRouteError> {
    let raw = fetch_raw_tile_payload(archive, abs_offset, length).await?;
    if archive.header.tile_compression == Compression::None {
        return Ok(raw);
    }
    let dec = cogzilla_pmtiles::decompress_pmtiles_bytes(
        &raw,
        archive.header.tile_compression,
        MAX_PMTILES_TILE_BYTES,
    )?;
    Ok(Bytes::from(dec))
}

pub(super) fn tile_type_image_hint(tile_type: TileType) -> Result<ImageFormatHint, PmTilesRouteError> {
    match tile_type {
        TileType::Png => Ok(ImageFormatHint::Png),
        TileType::Jpeg => Ok(ImageFormatHint::Jpeg),
        TileType::Webp => Ok(ImageFormatHint::Webp),
        TileType::Mvt => Err(PmTilesRouteError::BadRequest(
            "PMTiles archive contains MVT vector tiles; raster decoding, image conversion, and terrain algorithms are not supported on vector archives".into(),
        )),
        TileType::Avif => Err(PmTilesRouteError::NotImplemented(
            "AVIF image decoding is not implemented; only PNG, JPEG, and WebP PMTiles support decoding and dynamic rendering".into(),
        )),
        other => Err(PmTilesRouteError::NotImplemented(format!(
            "unsupported PMTiles tile_type {other:?}"
        ))),
    }
}

pub(super) async fn fetch_and_decode_elevation(
    archive: &OpenedPmTiles,
    z: u8,
    x: u32,
    y: u32,
    encoding: TerrainEncoding,
) -> Result<Option<Arc<DecodedBand>>, PmTilesRouteError> {
    if !archive.header.tile_within_bounds(z, x, y) {
        return Ok(None);
    }
    let hint = tile_type_image_hint(archive.header.tile_type)?;
    let enc_lbl = terrain_encoding_name(encoding);
    let cache_key = format!("elev:{enc_lbl}:{}#{}:{z}/{x}/{y}", archive.url, archive.validator);
    let cached = pmtiles_decoded_tile_cache()
        .get_or_decode(&cache_key, || async {
            let Some((off, len)) = lookup_tile_byte_range(archive, z, x, y).await? else {
                return Ok(None);
            };
            let bytes = fetch_uncompressed_tile_payload(archive, off, len).await?;
            let (_, _, band) = decode_terrain_tile(&bytes, hint, encoding)?;
            PMTILES_METRICS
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

pub(super) async fn fetch_and_decode_raster(
    archive: &OpenedPmTiles,
    z: u8,
    x: u32,
    y: u32,
    apply_alpha_mask: bool,
) -> Result<Option<Arc<DecodedTile>>, PmTilesRouteError> {
    if !archive.header.tile_within_bounds(z, x, y) {
        return Ok(None);
    }
    let hint = tile_type_image_hint(archive.header.tile_type)?;
    let mask_tag = u8::from(apply_alpha_mask);
    let cache_key = format!("rast:{mask_tag}:{}#{}:{z}/{x}/{y}", archive.url, archive.validator);
    let cached = pmtiles_decoded_tile_cache()
        .get_or_decode(&cache_key, || async {
            let Some((off, len)) = lookup_tile_byte_range(archive, z, x, y).await? else {
                return Ok(None);
            };
            let bytes = fetch_uncompressed_tile_payload(archive, off, len).await?;
            let tile = decode_raster_tile(&bytes, hint, apply_alpha_mask)?;
            let byte_len: usize = tile.bands.iter().map(|b| b.data.byte_len()).sum();
            PMTILES_METRICS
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

// ============================================================================
// HTTP Dispatcher
// ============================================================================

