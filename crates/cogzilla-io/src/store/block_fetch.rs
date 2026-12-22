use super::blocks::{
    BatchRangeTarget, SidecarBatch, cog_tile_nodata, decode_tile_rows_for_mode, finish_block_guard,
    synthetic_tile_for_ifd, validate_block_request_caps, wait_for_block,
};
use super::blocks::{
    apply_local_sidecar_to_tile, clone_for_decode, record_decode_join, with_local_block_bytes,
};
use super::builder::run_heavy_cpu_with_sem;
use super::ranges::MAX_COALESCED_SPAN;
use super::{CoarseBlockSample, OpenedCog, pick_strided_coords, sparse_tile_for_cog};
use super::{CogStore, GapStashContext, range_gap_threshold_bytes, stash_gap_blocks_indexed};
use crate::backend::{CogSource, coalesce_ranges};
use crate::backend::{IoError, TileByteReq};
use crate::cache::{BlockKey, InFlightGuard, LookupResult};
use crate::disk_cache::DiskBlockCache;
use cogzilla_codec::DecodedTile;
use cogzilla_tiff::{IfdMeta, PlanarConfig, TiffError};
use rustc_hash::FxHashMap;
use std::sync::Arc;

impl CogStore {
    fn sparse_tile(&self, cog: &OpenedCog, ifd_idx: usize) -> Option<Arc<DecodedTile>> {
        sparse_tile_for_cog(&self.cache, cog, ifd_idx)
    }
}

impl CogStore {
    /// Synchronous fast path for fully cached blocks or a single local `pread` miss.
    /// Returns `Ok(Some(blocks))` if satisfied immediately without awaiting; `Ok(None)` if async I/O
    /// or multi-block parallel decoding is needed.
    pub fn try_get_blocks_sync(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Option<Vec<Option<Arc<DecodedTile>>>>, IoError> {
        let ifd = cog
            .index
            .ifds
            .get(ifd_idx)
            .ok_or_else(|| IoError::Tiff(TiffError::Corrupt("IFD index out of range")))?;
        let mut out = Vec::with_capacity(tile_indices.len());
        let mut single_local_miss: Option<(usize, u32, BlockKey, u64, u32)> = None;

        for (slot, &opt_idx) in tile_indices.iter().enumerate() {
            let Some(tile_idx) = opt_idx else {
                out.push(None);
                continue;
            };
            let count = ifd
                .tile_byte_counts
                .get(tile_idx as usize)
                .copied()
                .ok_or_else(|| IoError::Tiff(TiffError::Corrupt("tile index out of bounds")))?;
            if count == 0 {
                out.push(self.sparse_tile(cog, ifd_idx));
                continue;
            }
            let key = BlockKey {
                dataset_id: cog.id,
                ifd_idx,
                tile_idx,
            };
            if let Some(hit) = self.cache.try_get_fast(&key) {
                out.push(Some(hit));
                continue;
            }

            let offset = ifd
                .tile_offsets
                .get(tile_idx as usize)
                .copied()
                .ok_or_else(|| IoError::Tiff(TiffError::Corrupt("tile index out of bounds")))?;
            let Some(cog_src) = cog.source.as_ref() else {
                return Ok(None);
            };
            if cog_src.is_local() {
                // If >= 2 local blocks missed, hand off to `get_blocks` so they decode in parallel!
                if single_local_miss.is_some() {
                    return Ok(None);
                }
                single_local_miss = Some((slot, tile_idx, key, offset, count));
                out.push(None);
            } else {
                return Ok(None);
            }
        }

        if let Some((slot, tile_idx, key, offset, count)) = single_local_miss {
            let Some(cog_src) = cog.source.as_ref() else {
                return Ok(None);
            };
            match self.cache.acquire_for_source(key, cog.source_id) {
                LookupResult::Hit(hit) => out[slot] = Some(hit),
                LookupResult::Owner(flight) => {
                    let guard = self.cache.guard_for_source(key, cog.source_id, flight);
                    let rows = ifd.block_height(tile_idx);
                    let decode_res: Result<DecodedTile, IoError> = (|| {
                        let mut decoded =
                            with_local_block_bytes(cog_src, offset, count, |bytes| {
                                Ok(decode_tile_rows_for_mode::<true>(
                                    bytes,
                                    ifd,
                                    cog.index.byte_order,
                                    cog_tile_nodata(&cog.index),
                                    Some(tile_idx),
                                    rows,
                                )?)
                            })?;
                        let mut decoded_mask_cache = FxHashMap::default();
                        apply_local_sidecar_to_tile(
                            &mut decoded,
                            cog_src,
                            ifd,
                            cog.index.byte_order,
                            tile_idx,
                            rows,
                            ifd.planar_alpha_plane(),
                            &mut decoded_mask_cache,
                        )?;
                        Ok(decoded)
                    })();
                    out[slot] = Some(finish_block_guard(Some(guard), decode_res)?);
                }
                LookupResult::Wait(_) => {
                    return Ok(None);
                }
            }
        }

        Ok(Some(out))
    }

    /// Fetch decoded blocks intersecting a half-open pixel window, clipped to the IFD.
    /// Blocks are ordered by plane, then tile row and column, with the same masking,
    /// sparse-block handling and request limits as [`Self::get_blocks`]. A missing IFD
    /// or a window outside the image yields an empty vector.
    pub async fn blocks_for_window(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        window: crate::PixelWindow,
    ) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
        let Some(indices) = cog.window_indices(ifd_idx, window.to_xy_bounds()) else {
            return Ok(Vec::new());
        };
        // Let get_blocks enforce its batch cap without allocating the full window first.
        let indices: Vec<_> = indices
            .take(crate::MAX_BLOCKS_PER_REQUEST + 1)
            .map(Some)
            .collect();
        self.get_blocks(cog, ifd_idx, &indices).await
    }

    /// Async path: satisfies any mix of cache hits, singleflight waiters, local mmap,
    /// and coalesced concurrent remote HTTP/S3 Range requests!
    pub async fn get_blocks(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
        self.get_blocks_inner::<true>(cog, ifd_idx, tile_indices)
            .await
    }

    /// Like [`Self::get_blocks`], but skips internal 1-bit mask and `ExtraSamples` alpha zeroing
    /// so `return_mask=false` preserves raw underlying RGB/band samples (#620). Cached under a
    /// distinct `BlockKey` namespace so it never pollutes masked tiles.
    pub async fn get_blocks_unmasked(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
        self.get_blocks_inner::<false>(cog, ifd_idx, tile_indices)
            .await
    }

    /// Sample at most `max_tiles` (clamped to `1..=64`) evenly distributed `(tx, ty)` blocks from
    /// the coarsest overview IFD (`ifds.last()`, falling back to `ifds[0]` on overview-less COGs)
    /// in a single coalesced `get_blocks` batch.
    pub async fn sample_coarse_blocks(
        &self,
        cog: &OpenedCog,
        bands_1based: &[u16],
        max_tiles: usize,
        apply_mask: bool,
    ) -> Result<CoarseBlockSample, IoError> {
        let ifd_idx = cog.index.ifds.len().saturating_sub(1);
        let ifd = &cog.index.ifds[ifd_idx];
        let tile_coords =
            pick_strided_coords(ifd.tiles_across, ifd.tiles_down, max_tiles.clamp(1, 64));
        if tile_coords.is_empty() || bands_1based.is_empty() {
            return Ok(CoarseBlockSample {
                ifd_idx,
                tile_coords: Vec::new(),
                planar: matches!(ifd.planar_config, cogzilla_tiff::PlanarConfig::Planar),
                planes: Vec::new(),
                tiles: Vec::new(),
            });
        }
        let planar = matches!(ifd.planar_config, cogzilla_tiff::PlanarConfig::Planar);
        let planes: Vec<u16> = if planar {
            let mut p: Vec<u16> = bands_1based
                .iter()
                .filter_map(|&b| (b >= 1 && b <= ifd.samples_per_pixel).then_some(b - 1))
                .collect();
            p.sort_unstable();
            p.dedup();
            p
        } else {
            vec![0]
        };
        if planes.is_empty() {
            return Ok(CoarseBlockSample {
                ifd_idx,
                tile_coords: Vec::new(),
                planar,
                planes: Vec::new(),
                tiles: Vec::new(),
            });
        }
        let mut indices = Vec::with_capacity(planes.len() * tile_coords.len());
        for &plane in &planes {
            for &(tx, ty) in &tile_coords {
                indices.push(Some(ifd.tile_index(tx, ty, plane) as u32));
            }
        }
        let tiles = if apply_mask {
            self.get_blocks(cog, ifd_idx, &indices).await?
        } else {
            self.get_blocks_unmasked(cog, ifd_idx, &indices).await?
        };
        Ok(CoarseBlockSample {
            ifd_idx,
            tile_coords,
            planar,
            planes,
            tiles,
        })
    }

    async fn get_blocks_inner<const APPLY_MASK: bool>(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
        let ifd = cog
            .index
            .ifds
            .get(ifd_idx)
            .ok_or_else(|| IoError::Tiff(TiffError::Corrupt("IFD index out of range")))?;
        validate_block_request_caps(ifd, tile_indices.iter().flatten().copied())?;

        // Fast path: if local or already warm in cache, zero async overhead!
        if APPLY_MASK && let Some(fast) = self.try_get_blocks_sync(cog, ifd_idx, tile_indices)? {
            return Ok(fast);
        }

        let BlockProbeOutcome {
            mut results,
            mut owned,
            waiters,
            seen_owned,
        } = self.probe_block_cache::<APPLY_MASK>(cog, ifd_idx, tile_indices)?;

        if !owned.is_empty() {
            let cog_source = self.resolve_cog_source(cog)?;
            let ctx = BlockFetchContext::new::<APPLY_MASK>(
                cog,
                &cog_source,
                ifd,
                ifd_idx,
                tile_indices,
                self.raw_cache.epoch(),
            );
            if cog_source.is_local() {
                self.fetch_local_owned_blocks::<APPLY_MASK>(&ctx, &mut owned, &mut results)
                    .await?;
            } else {
                self.fetch_remote_owned_blocks::<APPLY_MASK>(&ctx, &mut owned, &mut results)
                    .await?;
            }
        }

        if !waiters.is_empty() {
            self.resolve_block_waiters::<APPLY_MASK>(cog, ifd_idx, waiters, &mut results)
                .await?;
        }

        // Fill any duplicate slots that shared a tile_idx with an owned slot.
        for (slot, &opt_idx) in tile_indices.iter().enumerate() {
            if results[slot].is_none()
                && let Some(tile_idx) = opt_idx
                && let Some(&first_slot) = seen_owned.get(&tile_idx)
            {
                results[slot] = results[first_slot].clone();
            }
        }

        Ok(results)
    }

    /// Phase 1: probe the L1 singleflight block cache, resolve sparse blocks,
    /// deduplicate repeated tile indices, and partition misses into owned vs waiter slots.
    fn probe_block_cache<const APPLY_MASK: bool>(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<BlockProbeOutcome, IoError> {
        let ifd = cog
            .index
            .ifds
            .get(ifd_idx)
            .ok_or_else(|| IoError::Tiff(TiffError::Corrupt("IFD index out of range")))?;
        let mut results: Vec<Option<Arc<DecodedTile>>> = vec![None; tile_indices.len()];
        let mut owned: Vec<OwnedBlockSlot> = Vec::new();
        let mut waiters: Vec<BlockWaiter> = Vec::new();
        let mut seen_owned: FxHashMap<u32, usize> = FxHashMap::default();

        for (slot, &opt_idx) in tile_indices.iter().enumerate() {
            let Some(tile_idx) = opt_idx else { continue };
            let count = ifd
                .tile_byte_counts
                .get(tile_idx as usize)
                .copied()
                .ok_or_else(|| IoError::Tiff(TiffError::Corrupt("tile index out of bounds")))?;
            if count == 0 {
                results[slot] = self.sparse_tile(cog, ifd_idx);
                continue;
            }
            if seen_owned.contains_key(&tile_idx) {
                continue;
            }
            let key = BlockKey {
                dataset_id: cog.id,
                ifd_idx,
                tile_idx,
            };
            let key = if APPLY_MASK { key } else { key.unmasked() };
            match self.cache.acquire_for_source(key, cog.source_id) {
                LookupResult::Hit(tile) => {
                    results[slot] = Some(tile);
                }
                LookupResult::Owner(flight) => {
                    // Arm the RAII guard immediately before any fallible lookup so warm hits
                    // stay untouched while an out-of-bounds offset still aborts the slot (#1662).
                    let guard = self.cache.guard_for_source(key, cog.source_id, flight);
                    let offset = ifd
                        .tile_offsets
                        .get(tile_idx as usize)
                        .copied()
                        .ok_or_else(|| {
                            IoError::Tiff(TiffError::Corrupt("tile index out of bounds"))
                        })?;
                    seen_owned.insert(tile_idx, slot);
                    owned.push(OwnedBlockSlot {
                        slot,
                        guard: Some(guard),
                        offset,
                        count,
                    });
                }
                LookupResult::Wait(flight) => {
                    waiters.push(BlockWaiter { slot, key, flight });
                }
            }
        }

        Ok(BlockProbeOutcome {
            results,
            owned,
            waiters,
            seen_owned,
        })
    }

    /// Phase 2 (local): decode owned misses from a memory-mapped local file.
    async fn fetch_local_owned_blocks<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        owned: &mut Vec<OwnedBlockSlot>,
        results: &mut [Option<Arc<DecodedTile>>],
    ) -> Result<(), IoError> {
        // Walk local mmap page faults in ascending file byte-offset order rather than
        // caller order (e.g. Morton-sorted sparse point batches or non-row-major TIFFs)
        // so OS kernel readahead and cold disk/NFS/FUSE mounts see forward-only access.
        // `slot` preserves the caller's output slot order; `owned.len() <= 512`.
        if owned.len() > 1 {
            owned.sort_unstable_by_key(|item| item.offset);
        }
        if ctx.heavy_block && ctx.no_sidecar_mask {
            self.decode_local_concurrent_blocks::<APPLY_MASK>(ctx, owned, results, true)
                .await
        } else if ctx.num_workers >= 2
            && owned.len() >= 2
            && !ctx.trivial_block
            && ctx.no_sidecar_mask
        {
            self.decode_local_concurrent_blocks::<APPLY_MASK>(ctx, owned, results, false)
                .await
        } else {
            self.decode_local_inline_blocks::<APPLY_MASK>(ctx, owned, results)
        }
    }

    async fn decode_local_concurrent_blocks<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        owned: &mut Vec<OwnedBlockSlot>,
        results: &mut [Option<Arc<DecodedTile>>],
        heavy: bool,
    ) -> Result<(), IoError> {
        let decode_meta = Arc::new(clone_for_decode(ctx.ifd));
        let byte_order = ctx.cog.index.byte_order;
        let nodata = cog_tile_nodata(&ctx.cog.index);
        let mut decode_set = tokio::task::JoinSet::new();
        let mut decode_err: Option<IoError> = None;
        let err_label = if heavy {
            "heavy local decode task failed"
        } else {
            "local decode task failed"
        };

        for item in owned.drain(..) {
            if !heavy
                && decode_set.len() >= ctx.num_workers
                && let Some(res) = decode_set.join_next().await
            {
                record_decode_join(res, results, &mut decode_err, err_label);
            }
            let rows = ctx.block_rows(item.slot);
            let tidx = ctx.tile_indices.get(item.slot).and_then(|o| *o);
            let src = ctx.cog_source.clone();
            let meta = decode_meta.clone();
            let sem = heavy.then(|| self.heavy_cpu_sem.clone());
            decode_set.spawn(async move {
                let decode = move || {
                    with_local_block_bytes(&src, item.offset, item.count, |bytes| {
                        Ok(decode_tile_rows_for_mode::<APPLY_MASK>(
                            bytes, &meta, byte_order, nodata, tidx, rows,
                        )?)
                    })
                };
                let res = if let Some(sem) = sem {
                    run_heavy_cpu_with_sem(sem, err_label, decode)
                        .await
                        .and_then(|inner| inner)
                } else {
                    decode()
                };
                finish_block_guard(item.guard, res).map(|arc| (item.slot, arc))
            });
        }

        while let Some(res) = decode_set.join_next().await {
            record_decode_join(res, results, &mut decode_err, err_label);
        }
        if let Some(e) = decode_err {
            return Err(e);
        }
        Ok(())
    }

    fn decode_local_inline_blocks<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        owned: &mut Vec<OwnedBlockSlot>,
        results: &mut [Option<Arc<DecodedTile>>],
    ) -> Result<(), IoError> {
        // Zero-copy inline mmap decode (covers single-block, 1-vCPU, trivial
        // uncompressed blocks, and local COGs with an internal mask_ifd).
        let byte_order = ctx.cog.index.byte_order;
        let nodata = cog_tile_nodata(&ctx.cog.index);
        let mut decoded_mask_cache: FxHashMap<usize, Vec<u8>> = FxHashMap::default();
        for item in owned.drain(..) {
            let decode_res: Result<DecodedTile, IoError> = (|| {
                let rows = ctx.block_rows(item.slot);
                let tidx = ctx.tile_indices.get(item.slot).and_then(|o| *o);
                let mut decoded =
                    with_local_block_bytes(ctx.cog_source, item.offset, item.count, |bytes| {
                        Ok(decode_tile_rows_for_mode::<APPLY_MASK>(
                            bytes, ctx.ifd, byte_order, nodata, tidx, rows,
                        )?)
                    })?;
                if APPLY_MASK && let Some(Some(tidx)) = ctx.tile_indices.get(item.slot) {
                    apply_local_sidecar_to_tile(
                        &mut decoded,
                        ctx.cog_source,
                        ctx.ifd,
                        byte_order,
                        *tidx,
                        rows,
                        ctx.alpha_plane,
                        &mut decoded_mask_cache,
                    )?;
                }
                Ok(decoded)
            })();
            results[item.slot] = Some(finish_block_guard(item.guard, decode_res)?);
        }
        Ok(())
    }

    /// Phase 2 (remote): probe L2 compressed RAM cache, tier-2 disk cache, then fetch
    /// remaining misses via the range coalescer or direct coalesced span fetches.
    async fn fetch_remote_owned_blocks<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        owned: &mut Vec<OwnedBlockSlot>,
        results: &mut [Option<Arc<DecodedTile>>],
    ) -> Result<(), IoError> {
        self.probe_remote_raw_cache::<APPLY_MASK>(ctx, owned, results);
        self.probe_remote_disk_cache::<APPLY_MASK>(ctx, owned, results)
            .await?;
        if owned.is_empty() {
            return Ok(());
        }
        if self.range_coalescer.is_enabled() {
            // Resolve mask/alpha ranges lazily, only when sparse bypass needs
            // to check a live object for an already-covered read.
            let ranges = owned.iter().flat_map(|item| {
                let (primary, masked) = if ctx.no_sidecar_mask {
                    (Some((item.offset, item.count)), Vec::new())
                } else {
                    let (_, reqs, _) = ctx.masked_block_plan::<APPLY_MASK>(item);
                    (None, reqs)
                };
                primary
                    .into_iter()
                    .chain(masked.into_iter().map(|r| (r.offset, r.len)))
            });
            match self.range_coalescer.try_bypass_sparse(
                ctx.cog_source,
                ctx.cog.remote_validator(),
                ranges,
            ) {
                Ok(bypass) => {
                    self.fetch_remote_coalesced_spans::<APPLY_MASK>(
                        ctx,
                        owned,
                        results,
                        Some(bypass),
                    )
                    .await
                }
                Err(origin) => {
                    self.fetch_remote_via_coalescer::<APPLY_MASK>(ctx, owned, results, origin)
                        .await
                }
            }
        } else {
            self.fetch_remote_coalesced_spans::<APPLY_MASK>(ctx, owned, results, None)
                .await
        }
    }

    /// Tier-1.5 compressed-in-RAM block cache lookup for remote sources (L1 decoded miss -> L2 compressed hit).
    /// Decodes locally in ~0.2ms with zero network or disk I/O and promotes back into L1.
    fn probe_remote_raw_cache<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        owned: &mut Vec<OwnedBlockSlot>,
        results: &mut [Option<Arc<DecodedTile>>],
    ) {
        if !ctx.no_sidecar_mask || owned.is_empty() {
            return;
        }
        let prev_owned = std::mem::take(owned);
        for item in prev_owned {
            if let Some(Some(tidx)) = ctx.tile_indices.get(item.slot) {
                let bkey = BlockKey {
                    dataset_id: ctx.cog.source_id,
                    ifd_idx: ctx.ifd_idx,
                    tile_idx: *tidx,
                };
                if let Some(compressed) = self.raw_cache.get(&bkey)
                    && compressed.len() == item.count as usize
                {
                    let rows = ctx.ifd.block_height(*tidx);
                    if let Ok(decoded) = decode_tile_rows_for_mode::<APPLY_MASK>(
                        &compressed,
                        ctx.ifd,
                        ctx.cog.index.byte_order,
                        cog_tile_nodata(&ctx.cog.index),
                        Some(*tidx),
                        rows,
                    ) {
                        let arc = Arc::new(decoded);
                        if let Some(guard) = item.guard {
                            guard.complete(arc.clone());
                        }
                        results[item.slot] = Some(arc);
                        continue;
                    }
                }
            }
            owned.push(item);
        }
    }

    /// Tier-2 compressed-block disk cache lookup for remote sources (RAM miss -> disk hit).
    /// Synchronously probes the in-memory index first so 100% cold misses do 0 JoinSet/spawn_blocking hops.
    async fn probe_remote_disk_cache<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        owned: &mut Vec<OwnedBlockSlot>,
        results: &mut [Option<Arc<DecodedTile>>],
    ) -> Result<(), IoError> {
        if !ctx.no_sidecar_mask || owned.is_empty() {
            return Ok(());
        }
        let (Some(dc), Some(dc_uri)) = (&self.disk_cache, ctx.cog.disk_cache_uri()) else {
            return Ok(());
        };

        let prev_owned = std::mem::take(owned);
        let mut disk_candidates = Vec::new();
        for item in prev_owned {
            if let Some(tidx) = ctx.tile_indices[item.slot]
                && let Some((key, path)) = dc.lookup_path(&dc_uri, ctx.ifd_idx, tidx)
            {
                disk_candidates.push((item, key, path));
            } else {
                owned.push(item);
            }
        }

        if disk_candidates.is_empty() {
            return Ok(());
        }

        let meta = Arc::new(clone_for_decode(ctx.ifd));
        let byte_order = ctx.cog.index.byte_order;
        let nodata = cog_tile_nodata(&ctx.cog.index);
        let max_disk_conc = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 16);
        let mut disk_set = tokio::task::JoinSet::new();
        let mut iter = disk_candidates.into_iter();
        let spawn_one =
            |disk_set: &mut tokio::task::JoinSet<_>,
             (item, key, path): (OwnedBlockSlot, [u8; 16], std::path::PathBuf)| {
                let rows = ctx.block_rows(item.slot);
                let tidx = ctx.tile_indices.get(item.slot).and_then(|o| *o);
                let dc_c = dc.clone();
                let m = meta.clone();
                let sem = if ctx.heavy_block {
                    Some(self.heavy_cpu_sem.clone())
                } else {
                    None
                };
                disk_set.spawn(async move {
                    let permit = match sem {
                        Some(s) => match s.acquire_owned().await {
                            Ok(p) => Some(p),
                            Err(_) => {
                                let err = Arc::new(IoError::Fs(std::io::Error::other(
                                    "heavy CPU semaphore closed",
                                )));
                                if let Some(guard) = item.guard {
                                    guard.fail(Arc::clone(&err));
                                }
                                return Err(Err(IoError::Shared(err)));
                            }
                        },
                        None => None,
                    };
                    let count = item.count;
                    let decoded_opt = tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let (compressed, generation) = dc_c.read_verified_with_gen(key, &path)?;
                        if compressed.len() == count as usize
                            && let Ok(decoded) = decode_tile_rows_for_mode::<APPLY_MASK>(
                                &compressed,
                                &m,
                                byte_order,
                                nodata,
                                tidx,
                                rows,
                            )
                        {
                            return Some(Arc::new(decoded));
                        }
                        // Stale length or undecodable payload: evict from disk cache
                        // so the remote refetch can persist the fresh block.
                        dc_c.invalidate_if_gen(key, generation);
                        None
                    })
                    .await
                    .ok()
                    .flatten();
                    if let Some(arc) = decoded_opt {
                        if let Some(guard) = item.guard {
                            guard.complete(arc.clone());
                        }
                        return Ok::<_, Result<OwnedBlockSlot, IoError>>((item.slot, arc));
                    }
                    // Corrupt/evicted disk entry: fail-open and refetch from remote!
                    Err(Ok(item))
                });
            };
        for cand in iter.by_ref().take(max_disk_conc) {
            spawn_one(&mut disk_set, cand);
        }
        while let Some(res) = disk_set.join_next().await {
            match res {
                Ok(Ok((orig_slot, arc))) => {
                    results[orig_slot] = Some(arc);
                }
                Ok(Err(Ok(miss))) => {
                    owned.push(miss);
                }
                Ok(Err(Err(fatal))) => {
                    return Err(fatal);
                }
                Err(e) => {
                    return Err(IoError::Fs(std::io::Error::other(format!(
                        "disk cache decode task failed: {e}"
                    ))));
                }
            }
            if let Some(next_cand) = iter.next() {
                spawn_one(&mut disk_set, next_cand);
            }
        }
        Ok(())
    }

    fn cache_remote_compressed_block(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_idx: u32,
        compressed: bytes::Bytes,
        decoded: &DecodedTile,
        raw_cache_epoch: u64,
    ) {
        let decoded_bytes: usize = decoded.bands.iter().map(|b| b.data.byte_len()).sum();
        self.raw_cache.put_if_epoch(
            raw_cache_epoch,
            BlockKey {
                dataset_id: cog.source_id,
                ifd_idx,
                tile_idx,
            },
            compressed.clone(),
            decoded_bytes,
        );
        if let Some(dc) = &self.disk_cache
            && let Some(dc_uri) = cog.disk_cache_uri()
        {
            dc.put_async(&dc_uri, ifd_idx, tile_idx, compressed);
        }
    }

    /// Fetch remaining remote misses through the cross-request `range_coalescer`.
    async fn fetch_remote_via_coalescer<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        owned: &mut Vec<OwnedBlockSlot>,
        results: &mut [Option<Arc<DecodedTile>>],
        origin: Option<Arc<crate::coalescer::batching::OriginState>>,
    ) -> Result<(), IoError> {
        if !ctx.no_sidecar_mask {
            return self
                .fetch_coalesced_masked_blocks::<APPLY_MASK>(ctx, owned, results, origin)
                .await;
        }
        let remote_val = ctx.cog.remote_validator().cloned();
        let ranges: Vec<(u64, u32)> = owned.iter().map(|item| (item.offset, item.count)).collect();
        let gap_stash = if self.raw_cache.is_enabled() {
            ctx.cog.physical_index_for_ifd(ctx.ifd_idx).map(|phys_idx| {
                crate::coalescer::GapStashTarget {
                    raw_cache: self.raw_cache.clone(),
                    raw_cache_epoch: ctx.raw_cache_epoch,
                    dataset_id: ctx.cog.source_id,
                    ifd_idx: ctx.ifd_idx,
                    decoded_block_bytes: (ctx.ifd.tile_width as usize)
                        .saturating_mul(ctx.ifd.tile_height as usize)
                        .saturating_mul(ctx.ifd.samples_per_pixel.max(1) as usize)
                        .saturating_mul(ctx.ifd.sample_type.bytes_per_sample().max(1)),
                    index: ctx.cog.index.clone(),
                    phys_index: phys_idx.clone(),
                }
            })
        } else {
            None
        };
        let receivers = self.range_coalescer.fetch_ranges_streaming(
            ctx.cog.source_id,
            ctx.cog_source.clone(),
            remote_val,
            &ranges,
            gap_stash,
            origin,
        );

        let byte_order = ctx.cog.index.byte_order;
        let nodata = cog_tile_nodata(&ctx.cog.index);
        let mut fetch_err: Option<IoError> = None;

        // Stream receivers as each coalesced span lands; multi-block non-trivial tiles decode
        // in parallel across workers so waiting sibling tiles wake without head-of-line blocking.
        let parallel = owned.len() >= 2 && !ctx.trivial_block && ctx.num_workers >= 2;
        let meta = parallel.then(|| Arc::new(clone_for_decode(ctx.ifd)));
        let mut decode_set: tokio::task::JoinSet<Result<(usize, Arc<DecodedTile>), IoError>> =
            tokio::task::JoinSet::new();

        use futures_util::stream::{FuturesUnordered, StreamExt};
        let mut owned_slots: Vec<Option<OwnedBlockSlot>> = owned.drain(..).map(Some).collect();
        let mut pending_rx = FuturesUnordered::new();
        for (oi, rx) in receivers.into_iter().enumerate() {
            pending_rx.push(async move { (oi, crate::coalescer::recv_coalesced(rx.await)) });
        }

        while let Some((oi, slice_res)) = {
            let _upstream_wait = crate::upstream_wait::track_upstream_wait();
            pending_rx.next().await
        } {
            let Some(item) = owned_slots[oi].take() else {
                continue;
            };
            let slice = match slice_res {
                Ok(s) => s,
                Err(shared) => {
                    if matches!(shared.root(), IoError::SourceChanged { .. }) {
                        self.invalidate_uri(&ctx.cog.uri, Some(ctx.cog.source_id));
                    }
                    if let Some(g) = item.guard {
                        g.fail(shared.clone());
                    }
                    merge_remote_fetch_error(&mut fetch_err, IoError::Shared(shared));
                    continue;
                }
            };
            let orig_slot = item.slot;
            let rows = ctx.block_rows(orig_slot);
            let tidx = ctx.tile_indices.get(orig_slot).and_then(|o| *o);
            if let Some(m) = meta.clone() {
                if decode_set.len() >= ctx.num_workers
                    && let Some(res) = decode_set.join_next().await
                {
                    let mut decode_err = None;
                    record_decode_join(
                        res,
                        results,
                        &mut decode_err,
                        "remote coalesced decode task failed",
                    );
                    if let Some(e) = decode_err {
                        merge_remote_fetch_error(&mut fetch_err, e);
                    }
                }
                self.spawn_remote_block_decode::<APPLY_MASK>(
                    ctx,
                    m,
                    &mut decode_set,
                    orig_slot,
                    slice,
                    item.guard,
                );
            } else {
                let decode_res: Result<DecodedTile, IoError> = if ctx.heavy_block {
                    let (m, s_clone) = (clone_for_decode(ctx.ifd), slice.clone());
                    run_heavy_cpu_with_sem(
                        Arc::clone(&self.heavy_cpu_sem),
                        "heavy remote decode task failed",
                        move || {
                            decode_tile_rows_for_mode::<APPLY_MASK>(
                                &s_clone, &m, byte_order, nodata, tidx, rows,
                            )
                        },
                    )
                    .await
                    .and_then(|r| r.map_err(IoError::from))
                } else {
                    decode_tile_rows_for_mode::<APPLY_MASK>(
                        &slice, ctx.ifd, byte_order, nodata, tidx, rows,
                    )
                    .map_err(IoError::from)
                };
                if let (Ok(decoded), Some(tidx)) = (&decode_res, tidx) {
                    self.cache_remote_compressed_block(
                        ctx.cog,
                        ctx.ifd_idx,
                        tidx,
                        slice,
                        decoded,
                        ctx.raw_cache_epoch,
                    );
                }
                match finish_block_guard(item.guard, decode_res) {
                    Ok(arc) => results[orig_slot] = Some(arc),
                    Err(e) => {
                        merge_remote_fetch_error(&mut fetch_err, e);
                    }
                }
            }
        }
        while let Some(res) = decode_set.join_next().await {
            let mut decode_err = None;
            record_decode_join(
                res,
                results,
                &mut decode_err,
                "remote coalesced decode task failed",
            );
            if let Some(e) = decode_err {
                merge_remote_fetch_error(&mut fetch_err, e);
            }
        }
        fetch_err.map_or(Ok(()), Err)
    }

    async fn fetch_coalesced_masked_blocks<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        owned: &mut Vec<OwnedBlockSlot>,
        results: &mut [Option<Arc<DecodedTile>>],
        origin: Option<Arc<crate::coalescer::batching::OriginState>>,
    ) -> Result<(), IoError> {
        use futures_util::FutureExt;
        use futures_util::stream::{FuturesUnordered, StreamExt};

        // Plan each tile independently so it can decode as soon as its last mask
        // piece arrives. Neighbouring tiles can share the same stitched-mask input.
        let mut plans = Vec::with_capacity(owned.len());
        let mut ranges = Vec::new();
        let mut slots = FxHashMap::default();
        for item in owned.iter() {
            let (sidecars, reqs, targets) = ctx.masked_block_plan::<APPLY_MASK>(item);
            let tidx = ctx.tile_indices[item.slot];
            let inputs: Vec<_> = reqs
                .into_iter()
                .map(|r| {
                    let range = (r.offset, r.len);
                    let slot = *slots.entry(range).or_insert_with(|| {
                        ranges.push(range);
                        ranges.len() - 1
                    });
                    (targets[r.slot], slot)
                })
                .collect();
            plans.push((sidecars, inputs, tidx));
        }
        let receivers: Vec<_> = self
            .range_coalescer
            .fetch_ranges_streaming(
                ctx.cog.source_id,
                ctx.cog_source.clone(),
                ctx.cog.remote_validator().cloned(),
                &ranges,
                None,
                origin,
            )
            .into_iter()
            .map(|rx| async move { crate::coalescer::recv_coalesced(rx.await) }.shared())
            .collect();
        let mut pending = FuturesUnordered::new();
        for (item, (mut sidecars, inputs, tidx)) in owned.drain(..).zip(plans) {
            let inputs: Vec<_> = inputs
                .into_iter()
                .map(|(target, slot)| (target, receivers[slot].clone()))
                .collect();
            let rows = ctx.block_rows(item.slot);
            pending.push(async move {
                let read_decode = async {
                    let mut primary = [None];
                    let mut input_err: Option<IoError> = None;
                    {
                        let _wait = crate::upstream_wait::track_upstream_wait();
                        for (target, input) in inputs {
                            match input.await {
                                Ok(bytes) => {
                                    sidecars.record_target(target, bytes, Some(&mut primary));
                                }
                                Err(shared) => {
                                    merge_remote_fetch_error(
                                        &mut input_err,
                                        IoError::Shared(shared),
                                    );
                                }
                            }
                        }
                    }
                    if let Some(err) = input_err {
                        return Err(err);
                    }
                    if sidecars.sparse_transparent[0] {
                        return Ok(synthetic_tile_for_ifd(ctx.ifd, rows, None));
                    }
                    let bytes =
                        primary[0]
                            .take()
                            .ok_or(IoError::Tiff(TiffError::NeedMoreBytes {
                                required: item.offset.saturating_add(u64::from(item.count)),
                                available: 0,
                            }))?;
                    let index = ctx.cog.index.clone();
                    let ifd_idx = ctx.ifd_idx;
                    let nodata = cog_tile_nodata(&index);
                    run_heavy_cpu_with_sem(
                        self.heavy_cpu_sem.clone(),
                        "masked block decode failed",
                        move || {
                            let ifd = &index.ifds[ifd_idx];
                            let mut tile = decode_tile_rows_for_mode::<APPLY_MASK>(
                                &bytes,
                                ifd,
                                index.byte_order,
                                nodata,
                                tidx,
                                rows,
                            )?;
                            sidecars.apply_to_tile(
                                0,
                                &mut tile,
                                ifd,
                                index.byte_order,
                                tidx,
                                rows,
                            )?;
                            Ok(tile)
                        },
                    )
                    .await?
                }
                .await;
                (item.slot, finish_block_guard(item.guard, read_decode))
            });
        }
        drop(receivers);
        let mut error: Option<IoError> = None;
        while let Some((slot, result)) = pending.next().await {
            match result {
                Ok(tile) => results[slot] = Some(tile),
                Err(e) => {
                    if matches!(e.root(), IoError::SourceChanged { .. }) {
                        self.invalidate_uri(&ctx.cog.uri, Some(ctx.cog.source_id));
                    }
                    merge_remote_fetch_error(&mut error, e);
                }
            }
        }
        error.map_or(Ok(()), Err)
    }

    /// Fetch primary imagery + internal `mask_ifd` + `planar_alpha` sidecar ranges in ONE
    /// unified `coalesce_ranges` wave, collapsing adjacent image/mask pairs into 1 GET / 1 RTT
    /// and fetching distant sidecars concurrently in 1 RTT instead of 2–3 serial rounds.
    async fn fetch_remote_joint_sidecars<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        owned: &mut Vec<OwnedBlockSlot>,
        results: &mut [Option<Arc<DecodedTile>>],
    ) -> Result<(), IoError> {
        let n = owned.len();
        let mut reqs: Vec<TileByteReq> = Vec::with_capacity(n * 2);
        let mut targets: Vec<BatchRangeTarget> = Vec::with_capacity(n * 2);
        let mut sidecars = SidecarBatch::new(n);
        let sidecar = ctx.ifd.validity_sidecar(APPLY_MASK);

        for (i, item) in owned.iter().enumerate() {
            if let Some(Some(tidx)) = ctx.tile_indices.get(item.slot)
                && sidecars.plan_slot(i, ctx.ifd, sidecar, *tidx, &mut reqs, &mut targets)
            {
                continue;
            }
            targets.push(BatchRangeTarget::Primary(i));
            reqs.push(TileByteReq {
                slot: targets.len() - 1,
                offset: item.offset,
                len: item.count,
            });
        }

        let mut spans = coalesce_ranges(reqs, range_gap_threshold_bytes(), MAX_COALESCED_SPAN);
        let remote_val = ctx.cog.remote_validator().cloned();
        let mut primary_bytes: Vec<Option<bytes::Bytes>> = vec![None; n];
        let mut fetch_err: Option<IoError> = None;

        let mut record_span = |span: crate::backend::CoalescedSpan,
                               data: bytes::Bytes,
                               fetch_err: &mut Option<IoError>| {
            for item in span.items {
                let rel_start = (item.offset - span.start) as usize;
                let rel_end = rel_start.saturating_add(item.len as usize);
                if rel_end > data.len() {
                    merge_remote_fetch_error(
                        fetch_err,
                        IoError::Tiff(TiffError::NeedMoreBytes {
                            required: item.offset.saturating_add(item.len as u64),
                            available: span.start.saturating_add(data.len() as u64),
                        }),
                    );
                    continue;
                }
                sidecars.record_target(
                    targets[item.slot],
                    data.slice(rel_start..rel_end),
                    Some(&mut primary_bytes),
                );
            }
        };

        if spans.len() == 1
            && let Some(span) = spans.pop()
        {
            let res = {
                let _upstream_wait = crate::upstream_wait::track_upstream_wait();
                ctx.cog_source
                    .fetch_range_with_meta(span.start, span.end, remote_val.as_ref())
                    .await
            };
            match res {
                Ok(resp) => record_span(span, resp.bytes, &mut fetch_err),
                Err(e) => fetch_err = Some(e),
            }
        } else {
            let mut join_set = tokio::task::JoinSet::new();
            for span in spans {
                let src = ctx.cog_source.clone();
                let rv = remote_val.clone();
                join_set.spawn(async move {
                    let resp = src
                        .fetch_range_with_meta(span.start, span.end, rv.as_ref())
                        .await?;
                    Ok::<_, IoError>((span, resp.bytes))
                });
            }
            loop {
                let joined = {
                    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
                    join_set.join_next().await
                };
                let Some(joined) = joined else {
                    break;
                };
                match joined {
                    Ok(Ok((span, data))) => record_span(span, data, &mut fetch_err),
                    Ok(Err(e)) => {
                        if matches!(e.root(), IoError::SourceChanged { .. }) {
                            self.invalidate_uri(&ctx.cog.uri, Some(ctx.cog.source_id));
                        }
                        merge_remote_fetch_error(&mut fetch_err, e);
                    }
                    Err(e) => merge_remote_fetch_error(
                        &mut fetch_err,
                        IoError::Fs(std::io::Error::other(format!(
                            "remote joint fetch task failed: {e}"
                        ))),
                    ),
                }
            }
        }

        if fetch_err.is_none() {
            let byte_order = ctx.cog.index.byte_order;
            let nodata = cog_tile_nodata(&ctx.cog.index);
            for (i, owned_slot) in owned.iter_mut().enumerate() {
                let orig_slot = owned_slot.slot;
                let rows = ctx.block_rows(orig_slot);
                if sidecars.sparse_transparent[i] {
                    let arc = Arc::new(synthetic_tile_for_ifd(ctx.ifd, rows, None));
                    if let Some(guard) = owned_slot.guard.take() {
                        guard.complete(arc.clone());
                    }
                    results[orig_slot] = Some(arc);
                    continue;
                }
                let Some(ref raw_primary) = primary_bytes[i] else {
                    fetch_err = Some(IoError::Tiff(TiffError::NeedMoreBytes {
                        required: owned_slot.offset.saturating_add(owned_slot.count as u64),
                        available: 0,
                    }));
                    break;
                };
                let tidx = ctx.tile_indices.get(orig_slot).and_then(|o| *o);
                match decode_tile_rows_for_mode::<APPLY_MASK>(
                    raw_primary,
                    ctx.ifd,
                    byte_order,
                    nodata,
                    tidx,
                    rows,
                ) {
                    Ok(mut decoded) => {
                        if let Err(e) =
                            sidecars.apply_to_tile(i, &mut decoded, ctx.ifd, byte_order, tidx, rows)
                        {
                            fetch_err = Some(e);
                            break;
                        }
                        let arc = Arc::new(decoded);
                        if let Some(guard) = owned_slot.guard.take() {
                            guard.complete(arc.clone());
                        }
                        results[orig_slot] = Some(arc);
                    }
                    Err(e) => {
                        fetch_err = Some(IoError::Codec(e));
                        break;
                    }
                }
            }
        }

        if let Some(e) = fetch_err {
            if matches!(e.root(), IoError::SourceChanged { .. }) {
                self.invalidate_uri(&ctx.cog.uri, Some(ctx.cog.source_id));
            }
            let shared = Arc::new(e);
            for item in owned.drain(..) {
                if let Some(guard) = item.guard {
                    guard.fail(shared.clone());
                }
            }
            return Err(IoError::Shared(shared));
        }

        Ok(())
    }

    /// Fetch remote misses directly when batching is disabled or a sparse read bypasses it.
    async fn fetch_remote_coalesced_spans<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        owned: &mut Vec<OwnedBlockSlot>,
        results: &mut [Option<Arc<DecodedTile>>],
        mut bypass: Option<crate::coalescer::batching::SparseBypassGuard>,
    ) -> Result<(), IoError> {
        // When an internal `mask_ifd` or `planar_alpha` sidecar is active, batch primary +
        // sidecar byte ranges into ONE `coalesce_ranges` wave so adjacent image/mask pairs
        // collapse to 1 GET / 1 RTT and distant sidecars fetch in parallel in 1 RTT.
        if !ctx.no_sidecar_mask {
            self.fetch_remote_joint_sidecars::<APPLY_MASK>(ctx, owned, results)
                .await?;
            if let Some(guard) = bypass {
                guard.finish_ok();
            }
            return Ok(());
        }

        let reqs: Vec<TileByteReq> = owned
            .iter()
            .enumerate()
            .map(|(i, item)| TileByteReq {
                slot: i,
                offset: item.offset,
                len: item.count,
            })
            .collect();
        let mut spans = coalesce_ranges(reqs, range_gap_threshold_bytes(), MAX_COALESCED_SPAN);

        // Parallel decode set capped at `num_workers` in-flight so wide requests
        // overlap download+decode without flooding Tokio's async workers.
        let mut decode_set: tokio::task::JoinSet<Result<(usize, Arc<DecodedTile>), IoError>> =
            tokio::task::JoinSet::new();
        let mut decode_meta_opt: Option<Arc<IfdMeta>> = None;
        let mut fetch_err: Option<IoError> = None;

        let remote_val = ctx.cog.remote_validator().cloned();
        // Fast path: 1 coalesced span -> await fetch_range_with_meta directly (no JoinSet spawn).
        // Capture Err into `fetch_err` (instead of early `?`) so `guard.fail(...)`
        // broadcasts the error to all parked singleflight waiters in 1 RTT.
        let mut single_span = if spans.len() == 1
            && let Some(span) = spans.pop()
        {
            match ctx
                .cog_source
                .fetch_range_with_meta(span.start, span.end, remote_val.as_ref())
                .await
            {
                Ok(resp) => {
                    if let Some(b) = bypass.take() {
                        b.finish_ok();
                    }
                    Some((span, resp.bytes))
                }
                Err(e) => {
                    if matches!(e.root(), IoError::SourceChanged { .. }) {
                        self.invalidate_uri(&ctx.cog.uri, Some(ctx.cog.source_id));
                    }
                    fetch_err = Some(e);
                    None
                }
            }
        } else {
            None
        };

        let mut join_set = tokio::task::JoinSet::new();
        if single_span.is_none() && fetch_err.is_none() {
            for span in spans {
                let src = ctx.cog_source.clone();
                let rv = remote_val.clone();
                join_set.spawn(async move {
                    let resp = src
                        .fetch_range_with_meta(span.start, span.end, rv.as_ref())
                        .await?;
                    Ok::<_, IoError>((span, resp.bytes))
                });
            }
        }

        loop {
            let next_span = if let Some(pair) = single_span.take() {
                Some(Ok(pair))
            } else {
                let joined = {
                    let _upstream_wait = crate::upstream_wait::track_upstream_wait();
                    join_set.join_next().await
                };
                match joined {
                    Some(Ok(r)) => Some(r),
                    Some(Err(e)) => {
                        merge_remote_fetch_error(
                            &mut fetch_err,
                            IoError::Fs(std::io::Error::other(format!(
                                "remote fetch task failed: {e}"
                            ))),
                        );
                        continue;
                    }
                    None => None,
                }
            };
            let Some(span_res) = next_span else {
                break;
            };
            match span_res {
                Ok((span, data)) => {
                    if join_set.is_empty()
                        && fetch_err.is_none()
                        && let Some(b) = bypass.take()
                    {
                        b.finish_ok();
                    }
                    if span.items.len() >= 2
                        && self.raw_cache.is_enabled()
                        && let Some(phys_idx) = ctx.cog.physical_index_for_ifd(ctx.ifd_idx)
                    {
                        let decoded_block_bytes = (ctx.ifd.tile_width as usize)
                            .saturating_mul(ctx.ifd.tile_height as usize)
                            .saturating_mul(ctx.ifd.samples_per_pixel.max(1) as usize)
                            .saturating_mul(ctx.ifd.sample_type.bytes_per_sample().max(1));
                        let stash_ctx = GapStashContext {
                            raw_cache: &self.raw_cache,
                            raw_cache_epoch: ctx.raw_cache_epoch,
                            dataset_id: ctx.cog.source_id,
                            ifd_idx: ctx.ifd_idx,
                            decoded_block_bytes,
                            tile_offsets: &ctx.ifd.tile_offsets,
                            tile_byte_counts: &ctx.ifd.tile_byte_counts,
                            phys_index: phys_idx,
                        };
                        stash_gap_blocks_indexed(&stash_ctx, &span, &data);
                    }
                    let has_more_fetches = !join_set.is_empty();
                    let can_parallel = ctx.heavy_block
                        || (!ctx.trivial_block
                            && ((ctx.num_workers >= 2 && span.items.len() >= 2)
                                || has_more_fetches));
                    if can_parallel {
                        let meta = decode_meta_opt
                            .get_or_insert_with(|| Arc::new(clone_for_decode(ctx.ifd)))
                            .clone();
                        self.enqueue_parallel_remote_span_decodes::<APPLY_MASK>(
                            ctx,
                            RemoteSpanPayload { span, data },
                            &meta,
                            &mut decode_set,
                            RemoteSpanDecodeState {
                                owned,
                                results,
                                fetch_err: &mut fetch_err,
                            },
                        )
                        .await;
                    } else {
                        self.decode_remote_span_inline::<APPLY_MASK>(
                            ctx,
                            RemoteSpanPayload { span, data },
                            RemoteSpanDecodeState {
                                owned,
                                results,
                                fetch_err: &mut fetch_err,
                            },
                        );
                    }
                }
                Err(e) => {
                    if matches!(e.root(), IoError::SourceChanged { .. }) {
                        self.invalidate_uri(&ctx.cog.uri, Some(ctx.cog.source_id));
                    }
                    merge_remote_fetch_error(&mut fetch_err, e);
                }
            }
        }

        while let Some(res) = decode_set.join_next().await {
            let mut decode_err = None;
            record_decode_join(res, results, &mut decode_err, "remote decode task failed");
            if let Some(e) = decode_err {
                merge_remote_fetch_error(&mut fetch_err, e);
            }
        }

        if let Some(e) = fetch_err {
            if matches!(e.root(), IoError::SourceChanged { .. }) {
                self.invalidate_uri(&ctx.cog.uri, Some(ctx.cog.source_id));
            }
            let shared = Arc::new(e);
            // Broadcast the explicit upstream/decode error to all parked waiters for
            // any still-owned guards so they fail in 1 RTT instead of retrying serially.
            for item in owned.drain(..) {
                if let Some(guard) = item.guard {
                    guard.fail(shared.clone());
                }
            }
            return Err(IoError::Shared(shared));
        }

        Ok(())
    }

    fn spawn_remote_block_decode<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        meta: Arc<IfdMeta>,
        decode_set: &mut tokio::task::JoinSet<Result<(usize, Arc<DecodedTile>), IoError>>,
        orig_slot: usize,
        slice: bytes::Bytes,
        guard: Option<InFlightGuard>,
    ) {
        let byte_order = ctx.cog.index.byte_order;
        let nodata = cog_tile_nodata(&ctx.cog.index);
        let rows = ctx.block_rows(orig_slot);
        let tidx = ctx.tile_indices.get(orig_slot).and_then(|o| *o);
        let raw_put = tidx.map(|tidx| {
            (
                self.raw_cache.clone(),
                ctx.raw_cache_epoch,
                BlockKey {
                    dataset_id: ctx.cog.source_id,
                    ifd_idx: ctx.ifd_idx,
                    tile_idx: tidx,
                },
            )
        });
        let disk_put = self.disk_cache.as_ref().and_then(|dc| {
            let dc_uri = ctx.cog.disk_cache_uri()?.into_owned();
            tidx.map(|tidx| (dc.clone(), dc_uri, ctx.ifd_idx, tidx))
        });
        let sem = ctx.heavy_block.then(|| self.heavy_cpu_sem.clone());
        decode_set.spawn(async move {
            let raw_for_cache = (disk_put.is_some() || raw_put.is_some()).then(|| slice.clone());
            let decode_res: Result<DecodedTile, IoError> = if let Some(sem) = sem {
                run_heavy_cpu_with_sem(sem, "heavy remote decode task failed", move || {
                    decode_tile_rows_for_mode::<APPLY_MASK>(
                        &slice, &meta, byte_order, nodata, tidx, rows,
                    )
                })
                .await
                .and_then(|r| r.map_err(IoError::from))
            } else {
                decode_tile_rows_for_mode::<APPLY_MASK>(
                    &slice, &meta, byte_order, nodata, tidx, rows,
                )
                .map_err(IoError::from)
            };
            // Persist to L2 compressed RAM & tier-2 disk cache only AFTER decode succeeds
            // so corrupt upstream payloads never poison caches.
            if let (Ok(decoded), Some(raw_bytes)) = (&decode_res, raw_for_cache) {
                if let Some((rc, raw_epoch, bkey)) = raw_put {
                    let db: usize = decoded.bands.iter().map(|b| b.data.byte_len()).sum();
                    rc.put_if_epoch(raw_epoch, bkey, raw_bytes.clone(), db);
                }
                if let Some((dc, dc_uri, ifd_idx, tidx)) = disk_put {
                    dc.put_async(&dc_uri, ifd_idx, tidx, raw_bytes);
                }
            }
            Ok((orig_slot, finish_block_guard(guard, decode_res)?))
        });
    }

    async fn enqueue_parallel_remote_span_decodes<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        payload: RemoteSpanPayload,
        meta: &Arc<IfdMeta>,
        decode_set: &mut tokio::task::JoinSet<Result<(usize, Arc<DecodedTile>), IoError>>,
        state: RemoteSpanDecodeState<'_>,
    ) {
        let RemoteSpanPayload { span, data } = payload;
        let RemoteSpanDecodeState {
            owned,
            results,
            fetch_err,
        } = state;
        for item in span.items {
            if decode_set.len() >= ctx.num_workers
                && let Some(res) = decode_set.join_next().await
            {
                let mut decode_err = None;
                record_decode_join(res, results, &mut decode_err, "remote decode task failed");
                if let Some(e) = decode_err {
                    merge_remote_fetch_error(fetch_err, e);
                }
            }
            let owned_slot = &mut owned[item.slot];
            let orig_slot = owned_slot.slot;
            let rel_start = (item.offset - span.start) as usize;
            let rel_end = rel_start + item.len as usize;
            if rel_end > data.len() {
                merge_remote_fetch_error(
                    fetch_err,
                    IoError::Tiff(TiffError::NeedMoreBytes {
                        required: item.offset.saturating_add(item.len as u64),
                        available: span.start.saturating_add(data.len() as u64),
                    }),
                );
                continue;
            }
            self.spawn_remote_block_decode::<APPLY_MASK>(
                ctx,
                meta.clone(),
                decode_set,
                orig_slot,
                tight_slice(&data, rel_start, rel_end),
                owned_slot.guard.take(),
            );
        }
    }

    fn decode_remote_span_inline<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        payload: RemoteSpanPayload,
        state: RemoteSpanDecodeState<'_>,
    ) {
        let RemoteSpanPayload { span, data } = payload;
        let RemoteSpanDecodeState {
            owned,
            results,
            fetch_err,
        } = state;
        let byte_order = ctx.cog.index.byte_order;
        let nodata = cog_tile_nodata(&ctx.cog.index);

        for item in span.items {
            let owned_slot = &mut owned[item.slot];
            let orig_slot = owned_slot.slot;
            let rel_start = (item.offset - span.start) as usize;
            let rel_end = rel_start + item.len as usize;
            if rel_end > data.len() {
                merge_remote_fetch_error(
                    fetch_err,
                    IoError::Tiff(TiffError::NeedMoreBytes {
                        required: item.offset.saturating_add(item.len as u64),
                        available: span.start.saturating_add(data.len() as u64),
                    }),
                );
                continue;
            }
            let rows = ctx.block_rows(orig_slot);
            let tidx = ctx.tile_indices.get(orig_slot).and_then(|o| *o);
            match decode_tile_rows_for_mode::<APPLY_MASK>(
                &data[rel_start..rel_end],
                ctx.ifd,
                byte_order,
                nodata,
                tidx,
                rows,
            ) {
                Ok(decoded) => {
                    if let Some(Some(tidx)) = ctx.tile_indices.get(orig_slot) {
                        self.cache_remote_compressed_block(
                            ctx.cog,
                            ctx.ifd_idx,
                            *tidx,
                            tight_slice(&data, rel_start, rel_end),
                            &decoded,
                            ctx.raw_cache_epoch,
                        );
                    }
                    let arc = Arc::new(decoded);
                    if let Some(guard) = owned_slot.guard.take() {
                        guard.complete(arc.clone());
                    }
                    results[orig_slot] = Some(arc);
                }
                Err(e) => {
                    merge_remote_fetch_error(fetch_err, IoError::Codec(e));
                }
            }
        }
    }

    /// Phase 3: resolve singleflight waiters; reads the leader's shared outcome directly so
    /// hits survive immediate eviction, errors propagate in 1 RTT, and true leader cancellations
    /// seamlessly retry via `get_blocks_inner`.
    async fn resolve_block_waiters<const APPLY_MASK: bool>(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        waiters: Vec<BlockWaiter>,
        results: &mut [Option<Arc<DecodedTile>>],
    ) -> Result<(), IoError> {
        let mut retry_slots: Vec<(usize, u32)> = Vec::new();
        for BlockWaiter { slot, key, flight } in waiters {
            if let Some(hit) = wait_for_block(&self.cache, key, flight, &cog.uri, || {
                retry_slots.push((slot, key.tile_idx));
                std::future::ready(Ok(None))
            })
            .await?
            {
                results[slot] = Some(hit);
            }
        }

        if !retry_slots.is_empty() {
            let retry_indices: Vec<Option<u32>> =
                retry_slots.iter().map(|&(_, tidx)| Some(tidx)).collect();
            let recovered =
                Box::pin(self.get_blocks_inner::<APPLY_MASK>(cog, ifd_idx, &retry_indices)).await?;
            for ((slot, _), tile) in retry_slots.into_iter().zip(recovered) {
                results[slot] = tile;
            }
        }

        Ok(())
    }

    /// Fetch raw compressed bytes for a single COG internal tile, bypassing decoding.
    ///
    /// Used by zero-decode pass-through for WebMercator-aligned JPEG/WebP COGs.
    /// Respects the tier-2 persistent disk cache for remote sources and zero-copy mmap
    /// slicing for local files.
    pub async fn get_raw_block(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_idx: u32,
        offset: u64,
        byte_len: u32,
    ) -> Result<bytes::Bytes, IoError> {
        const MAX_RAW_PASSTHROUGH_BYTES: u32 = 16 * 1024 * 1024;
        if byte_len > MAX_RAW_PASSTHROUGH_BYTES {
            return Err(IoError::LimitExceeded {
                what: "raw passthrough tile bytes",
                limit: MAX_RAW_PASSTHROUGH_BYTES as u64,
                actual: byte_len as u64,
            });
        }
        let want = byte_len as usize;
        let dc_uri = cog.disk_cache_uri();
        if let (Some(dc), Some(dcu)) = (&self.disk_cache, &dc_uri)
            && let Some((cached, generation)) = dc.get_with_gen(dcu, ifd_idx, tile_idx).await
        {
            if cached.len() == want {
                return Ok(cached);
            }
            let key = DiskBlockCache::key_bytes(dcu, ifd_idx, tile_idx);
            dc.invalidate_if_gen(key, generation);
        }
        let end = offset.checked_add(byte_len as u64).ok_or_else(|| {
            IoError::Tiff(TiffError::NeedMoreBytes {
                required: u64::MAX,
                available: 0,
            })
        })?;
        let cog_source = self.resolve_cog_source(cog)?;
        let raw = match cog_source
            .fetch_range_with_meta(offset, end, cog.remote_validator())
            .await
        {
            Ok(resp) => resp.bytes,
            Err(e @ IoError::SourceChanged { .. }) => {
                self.invalidate_uri(&cog.uri, Some(cog.source_id));
                return Err(e);
            }
            Err(e) => return Err(e),
        };
        if raw.len() < want {
            return Err(IoError::Tiff(TiffError::NeedMoreBytes {
                required: end,
                available: offset.saturating_add(raw.len() as u64),
            }));
        }
        let raw = if raw.len() > want {
            raw.slice(..want)
        } else {
            raw
        };
        if let (Some(dc), Some(dcu)) = (&self.disk_cache, &dc_uri) {
            let valid_passthrough_magic = (raw.len() >= 2 && raw[0] == 0xFF && raw[1] == 0xD8)
                || (raw.len() >= 12 && &raw[0..4] == b"RIFF" && &raw[8..12] == b"WEBP");
            if valid_passthrough_magic {
                dc.put_async(dcu, ifd_idx, tile_idx, raw.clone());
            }
        }
        Ok(raw)
    }
}

/// Reduce errors across concurrent spans/decodes for a single source read so that:
/// 1. Cancellation (`ErrorKind::Cancelled`) is always terminal and never masked.
/// 2. `IoError::SourceChanged` takes order-independent precedence over transient/decode errors,
///    guaranteeing generation retirement and retry regardless of which sibling span finished first.
/// 3. Otherwise, the first observed error is preserved.
pub(super) fn merge_remote_fetch_error(slot: &mut Option<IoError>, next: IoError) {
    match slot {
        None => *slot = Some(next),
        Some(existing) => {
            if existing.kind() == crate::error::ErrorKind::Cancelled {
                return;
            }
            if next.kind() == crate::error::ErrorKind::Cancelled {
                *existing = next;
                return;
            }
            if matches!(next.root(), IoError::SourceChanged { .. })
                && !matches!(existing.root(), IoError::SourceChanged { .. })
            {
                *existing = next;
            }
        }
    }
}

/// Tight-copy slices from oversized coalesced spans so caching a small block
/// never pins an entire multi-MiB response buffer in `RawBlockCache`.
#[inline]
fn tight_slice(data: &bytes::Bytes, start: usize, end: usize) -> bytes::Bytes {
    let len = end - start;
    if data.len() > len.saturating_mul(2) {
        bytes::Bytes::copy_from_slice(&data[start..end])
    } else {
        data.slice(start..end)
    }
}

struct OwnedBlockSlot {
    slot: usize,
    /// Holds `Option<InFlightGuard>` so cancellation or panic auto-aborts the singleflight slot.
    guard: Option<InFlightGuard>,
    offset: u64,
    count: u32,
}

struct BlockWaiter {
    slot: usize,
    key: BlockKey,
    flight: Arc<crate::cache::InFlightBlock>,
}

struct BlockProbeOutcome {
    results: Vec<Option<Arc<DecodedTile>>>,
    owned: Vec<OwnedBlockSlot>,
    waiters: Vec<BlockWaiter>,
    /// Deduplicates identical `tile_indices` within a single `get_blocks_inner` call.
    seen_owned: FxHashMap<u32, usize>,
}

struct RemoteSpanPayload {
    span: crate::backend::CoalescedSpan,
    data: bytes::Bytes,
}

struct RemoteSpanDecodeState<'a> {
    owned: &'a mut [OwnedBlockSlot],
    results: &'a mut [Option<Arc<DecodedTile>>],
    fetch_err: &'a mut Option<IoError>,
}

struct BlockFetchContext<'a> {
    cog: &'a OpenedCog,
    cog_source: &'a CogSource,
    ifd: &'a IfdMeta,
    ifd_idx: usize,
    tile_indices: &'a [Option<u32>],
    num_workers: usize,
    heavy_block: bool,
    trivial_block: bool,
    alpha_plane: Option<usize>,
    no_sidecar_mask: bool,
    raw_cache_epoch: u64,
}

impl<'a> BlockFetchContext<'a> {
    fn masked_block_plan<const APPLY_MASK: bool>(
        &self,
        item: &OwnedBlockSlot,
    ) -> (SidecarBatch, Vec<TileByteReq>, Vec<BatchRangeTarget>) {
        let mut sidecars = SidecarBatch::new(1);
        let mut reqs = Vec::new();
        let mut targets = Vec::new();
        let tidx = self.tile_indices[item.slot];
        let sparse = tidx.is_some_and(|tidx| {
            sidecars.plan_slot(
                0,
                self.ifd,
                self.ifd.validity_sidecar(APPLY_MASK),
                tidx,
                &mut reqs,
                &mut targets,
            )
        });
        if !sparse {
            targets.push(BatchRangeTarget::Primary(0));
            reqs.push(TileByteReq {
                slot: targets.len() - 1,
                offset: item.offset,
                len: item.count,
            });
        }
        (sidecars, reqs, targets)
    }

    fn new<const APPLY_MASK: bool>(
        cog: &'a OpenedCog,
        cog_source: &'a CogSource,
        ifd: &'a IfdMeta,
        ifd_idx: usize,
        tile_indices: &'a [Option<u32>],
        raw_cache_epoch: u64,
    ) -> Self {
        let bands_per_block = match ifd.planar_config {
            PlanarConfig::Chunky => ifd.samples_per_pixel as usize,
            PlanarConfig::Planar => 1,
        };
        let num_workers = tokio::runtime::Handle::current()
            .metrics()
            .num_workers()
            .max(1);
        let expected_bytes = (ifd.tile_width as usize)
            .saturating_mul(ifd.tile_height as usize)
            .saturating_mul(bands_per_block)
            .saturating_mul(ifd.sample_type.bytes_per_sample());
        const HEAVY_DECODE_BYTES: usize = 2 * 1024 * 1024;
        let heavy_block = expected_bytes > HEAVY_DECODE_BYTES;
        let trivial_block = ifd.compression == cogzilla_tiff::Compression::None
            && ifd.predictor == cogzilla_tiff::Predictor::None
            && expected_bytes <= 256 * 1024;
        let alpha_plane = if APPLY_MASK {
            ifd.planar_alpha_plane()
        } else {
            None
        };
        let no_sidecar_mask = !APPLY_MASK || (ifd.mask_ifd.is_none() && alpha_plane.is_none());
        Self {
            cog,
            cog_source,
            ifd,
            ifd_idx,
            tile_indices,
            num_workers,
            heavy_block,
            trivial_block,
            alpha_plane,
            no_sidecar_mask,
            raw_cache_epoch,
        }
    }

    #[inline]
    fn block_rows(&self, orig_slot: usize) -> u32 {
        self.tile_indices
            .get(orig_slot)
            .and_then(|o| *o)
            .map(|tidx| self.ifd.block_height(tidx))
            .unwrap_or(self.ifd.tile_height)
    }
}
