//! Zarr chunk window reader (#365) and [`BandSource`] bridge (#367).
//!
//! Fetches covering chunks concurrently through [`ZarrStore`], decodes them into
//! [`cogzilla_codec::DecodedBand`] with exact edge dimensions and [`BlockStats`], maps unwritten
//! chunks (when `fill_value` is present) to `None` so the kernel's sparse all-nodata fast path
//! applies unchanged, and hands the result straight to [`cogzilla_kernel::BandSource::new`].

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand};
use cogzilla_kernel::BandSource;
use futures_util::stream::{self, StreamExt};

use crate::select::ArrangedDims;
use crate::sharding::{ShardIndexCache, ShardingConfig, read_sharded_inner_chunk};
use crate::temporal::{TemporalOp, TemporalSlice, TileWelford, decode_sample_f64};
use crate::{ArrayMeta, SampleType, ZarrError, ZarrStore, decode_chunk_bytes};

/// Default concurrency limit for chunk fetches inside a single window read.
pub const DEFAULT_CHUNK_CONCURRENCY: usize = 16;

/// Default maximum number of chunks a single Zarr request may fan out to (#386).
pub const DEFAULT_MAX_CHUNKS_PER_REQUEST: usize = 256;

/// Default maximum total decoded bytes across all covering chunks in one Zarr request (256 MiB, #386).
pub const DEFAULT_MAX_DECODED_WINDOW_BYTES: usize = 256 * 1024 * 1024;

/// Pre-fetch fan-out and decoded-byte safety caps (#386).
#[derive(Debug, Clone, Copy)]
pub struct ZarrCaps {
    pub max_chunks_per_request: usize,
    pub max_decoded_window_bytes: usize,
}

impl Default for ZarrCaps {
    fn default() -> Self {
        Self {
            max_chunks_per_request: DEFAULT_MAX_CHUNKS_PER_REQUEST,
            max_decoded_window_bytes: DEFAULT_MAX_DECODED_WINDOW_BYTES,
        }
    }
}

impl ZarrCaps {
    /// Load caps from `COGZILLA_ZARR_MAX_CHUNKS_PER_REQUEST` and
    /// `COGZILLA_ZARR_MAX_DECODED_WINDOW_BYTES`, falling back to defaults.
    pub fn from_env() -> Self {
        let max_chunks = std::env::var("COGZILLA_ZARR_MAX_CHUNKS_PER_REQUEST")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_MAX_CHUNKS_PER_REQUEST);
        let max_bytes = std::env::var("COGZILLA_ZARR_MAX_DECODED_WINDOW_BYTES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_MAX_DECODED_WINDOW_BYTES);
        Self {
            max_chunks_per_request: max_chunks,
            max_decoded_window_bytes: max_bytes,
        }
    }
}

/// Rectangular chunk-grid window covering a requested pixel-space rectangle `[x0..x1, y0..y1]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkWindow {
    pub ifd_w: u32,
    pub ifd_h: u32,
    pub tile_w: u32,
    pub tile_h: u32,
    pub tx0: u32,
    pub ty0: u32,
    pub grid_w: u32,
    pub grid_h: u32,
}

impl ChunkWindow {
    /// Compute the covering chunk grid for pixel window `[x0..x1, y0..y1]` on a 2-D or 3-D array.
    ///
    /// For 2-D arrays, axes are `(y, x)`; for 3-D arrays, axes are `(band/z, y, x)`.
    pub fn from_pixel_window(
        meta: &ArrayMeta,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
    ) -> Result<Self, ZarrError> {
        Self::from_pixel_window_with_dims(meta, None, x0, y0, x1, y1)
    }

    /// Compute the covering chunk grid respecting [`ArrangedDims`] spatial axis ordering.
    pub fn from_pixel_window_dims(
        meta: &ArrayMeta,
        dims: &ArrangedDims,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
    ) -> Result<Self, ZarrError> {
        Self::from_pixel_window_with_dims(meta, Some(dims), x0, y0, x1, y1)
    }

    fn from_pixel_window_with_dims(
        meta: &ArrayMeta,
        dims: Option<&ArrangedDims>,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
    ) -> Result<Self, ZarrError> {
        meta.require_renderable_rank()?;
        let sharding = ShardingConfig::from_meta(meta)?;
        let effective_chunk_shape = sharding
            .as_ref()
            .map(|s| s.inner_chunk_shape.as_slice())
            .unwrap_or(&meta.chunk_shape);
        let (h_u64, w_u64, ch_u64, cw_u64) = match dims {
            Some(d) => (
                meta.shape[d.y_axis],
                meta.shape[d.x_axis],
                effective_chunk_shape[d.y_axis],
                effective_chunk_shape[d.x_axis],
            ),
            None => spatial_dims(meta, effective_chunk_shape)?,
        };
        let ifd_w = u32::try_from(w_u64).map_err(|_| ZarrError::InvalidSelection {
            detail: format!("array width {w_u64} exceeds u32"),
        })?;
        let ifd_h = u32::try_from(h_u64).map_err(|_| ZarrError::InvalidSelection {
            detail: format!("array height {h_u64} exceeds u32"),
        })?;
        let tile_w = u32::try_from(cw_u64).map_err(|_| ZarrError::InvalidSelection {
            detail: format!("chunk width {cw_u64} exceeds u32"),
        })?;
        let tile_h = u32::try_from(ch_u64).map_err(|_| ZarrError::InvalidSelection {
            detail: format!("chunk height {ch_u64} exceeds u32"),
        })?;
        if tile_w == 0 || tile_h == 0 || ifd_w == 0 || ifd_h == 0 {
            return Err(ZarrError::InvalidSelection {
                detail: "array or chunk spatial dimension is zero".into(),
            });
        }

        let cx0 = x0.min(ifd_w);
        let cy0 = y0.min(ifd_h);
        let cx1 = x1.min(ifd_w);
        let cy1 = y1.min(ifd_h);
        if cx0 >= cx1 || cy0 >= cy1 {
            return Ok(Self {
                ifd_w,
                ifd_h,
                tile_w,
                tile_h,
                tx0: 0,
                ty0: 0,
                grid_w: 0,
                grid_h: 0,
            });
        }

        let tx0 = cx0 / tile_w;
        let ty0 = cy0 / tile_h;
        let tx1 = (cx1 - 1) / tile_w;
        let ty1 = (cy1 - 1) / tile_h;
        Ok(Self {
            ifd_w,
            ifd_h,
            tile_w,
            tile_h,
            tx0,
            ty0,
            grid_w: tx1 - tx0 + 1,
            grid_h: ty1 - ty0 + 1,
        })
    }

    /// Total number of chunks in this window (`grid_w * grid_h`).
    pub fn chunk_count(&self) -> usize {
        (self.grid_w as usize) * (self.grid_h as usize)
    }

    /// Enforce fan-out and total decoded-byte caps from metadata BEFORE issuing any upstream GET (#386).
    pub fn check_caps(&self, meta: &ArrayMeta, caps: &ZarrCaps) -> Result<(), ZarrError> {
        self.check_caps_for_time_chunks(meta, caps, 1)
    }

    /// Enforce fan-out and total decoded-byte caps across `num_time_chunks` unique temporal
    /// chunk groups before issuing any upstream GET (#386, #729).
    pub fn check_caps_for_time_chunks(
        &self,
        meta: &ArrayMeta,
        caps: &ZarrCaps,
        num_time_chunks: usize,
    ) -> Result<(), ZarrError> {
        let count = self.chunk_count().saturating_mul(num_time_chunks);
        if count > caps.max_chunks_per_request {
            return Err(ZarrError::CapExceeded {
                kind: "covering chunk count",
                computed: count,
                cap: caps.max_chunks_per_request,
            });
        }
        let sharding = ShardingConfig::from_meta(meta)?;
        let chunk_shape = sharding
            .as_ref()
            .map(|s| s.inner_chunk_shape.as_slice())
            .unwrap_or(&meta.chunk_shape);
        let chunk_elems = chunk_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
            .unwrap_or(usize::MAX);
        let chunk_bytes = chunk_elems.saturating_mul(meta.dtype.bytes_per_sample());
        let window_bytes = count.saturating_mul(chunk_bytes);
        if window_bytes > caps.max_decoded_window_bytes {
            return Err(ZarrError::CapExceeded {
                kind: "decoded window bytes",
                computed: window_bytes,
                cap: caps.max_decoded_window_bytes,
            });
        }
        Ok(())
    }

    /// Valid (edge-truncated) `(width, height)` for chunk `(tx, ty)`.
    pub fn valid_chunk_dims(&self, tx: u32, ty: u32) -> (u32, u32) {
        let ox = tx * self.tile_w;
        let oy = ty * self.tile_h;
        let w = self.ifd_w.saturating_sub(ox).min(self.tile_w);
        let h = self.ifd_h.saturating_sub(oy).min(self.tile_h);
        (w, h)
    }
}

/// Decoded chunk blocks for a window, ready to borrow as a [`BandSource`] with zero copies.
pub struct ZarrWindowBlocks {
    pub window: ChunkWindow,
    pub blocks: Vec<Option<DecodedBand>>,
    pub scale_offset: Option<(f32, f32)>,
}

impl ZarrWindowBlocks {
    /// Borrow the decoded chunks as a [`BandSource`] for `cogzilla-kernel`.
    ///
    /// Pass a temporary `Vec<Option<&DecodedBand>>` slice buffer (`refs`) owned by the caller so
    /// the returned [`BandSource`] borrows from `self` and `refs` without extra indirection.
    pub fn block_refs(&self) -> Vec<Option<&DecodedBand>> {
        self.blocks.iter().map(|b| b.as_ref()).collect()
    }

    /// Construct a [`BandSource`] pointing at the same kernel seam the COG reader uses.
    pub fn as_band_source<'a>(&self, block_refs: &'a [Option<&'a DecodedBand>]) -> BandSource<'a> {
        let mut src = BandSource::new(
            self.window.ifd_w,
            self.window.ifd_h,
            self.window.tile_w,
            self.window.tile_h,
            self.window.tx0,
            self.window.ty0,
            self.window.grid_w,
            self.window.grid_h,
            block_refs,
        );
        if let Some((scale, offset)) = self.scale_offset {
            src = src.with_scale_offset(scale, offset);
        }
        src
    }
}

/// Read all covering chunks for pixel window `[x0..x1, y0..y1]` of a 2-D array.
pub async fn read_chunk_window(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
) -> Result<ZarrWindowBlocks, ZarrError> {
    read_chunk_window_for_band(
        store,
        array_prefix,
        meta,
        None,
        x0,
        y0,
        x1,
        y1,
        DEFAULT_CHUNK_CONCURRENCY,
    )
    .await
}

/// Read all covering chunks for pixel window `[x0..x1, y0..y1]` of a 2-D or 3-D array.
///
/// - For 2-D arrays, `band_idx` must be `None` (or `Some(0)`).
/// - For 3-D arrays `(depth, height, width)`, `band_idx` selects the 0-based index along axis 0
///   (defaulting to `0` if `None`).
#[allow(clippy::too_many_arguments)]
pub async fn read_chunk_window_for_band(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    band_idx: Option<u64>,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    max_concurrency: usize,
) -> Result<ZarrWindowBlocks, ZarrError> {
    read_chunk_window_for_band_with_caps(
        store,
        array_prefix,
        meta,
        band_idx,
        x0,
        y0,
        x1,
        y1,
        max_concurrency,
        &ZarrCaps::default(),
    )
    .await
}

/// Read all covering chunks for pixel window `[x0..x1, y0..y1]` of a 2-D or 3-D array, enforcing
/// `caps` on metadata before issuing any upstream GET (#386).
#[allow(clippy::too_many_arguments)]
pub async fn read_chunk_window_for_band_with_caps(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    band_idx: Option<u64>,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    max_concurrency: usize,
    caps: &ZarrCaps,
) -> Result<ZarrWindowBlocks, ZarrError> {
    let window = ChunkWindow::from_pixel_window(meta, x0, y0, x1, y1)?;
    window.check_caps(meta, caps)?;
    let scale_offset = meta.scale_offset();
    if window.chunk_count() == 0 {
        return Ok(ZarrWindowBlocks {
            window,
            blocks: Vec::new(),
            scale_offset,
        });
    }
    let mut coords = Vec::with_capacity(window.chunk_count());
    for gy in 0..window.grid_h {
        let ty = window.ty0 + gy;
        for gx in 0..window.grid_w {
            coords.push((window.tx0 + gx, ty));
        }
    }
    let blocks = read_chunk_coords_for_band_with_caps(
        store,
        array_prefix,
        meta,
        band_idx,
        window.ifd_w,
        window.ifd_h,
        window.tile_w,
        window.tile_h,
        &coords,
        max_concurrency,
        caps,
    )
    .await?;
    Ok(ZarrWindowBlocks {
        window,
        blocks,
        scale_offset,
    })
}

/// Decoded strided chunk sample across an array (at most `max_chunks`, e.g. 16), used for
/// overview/multiscale-free percentile estimation (#730).
pub struct ZarrSampledBlocks {
    pub tile_w: u32,
    pub blocks: Vec<Option<DecodedBand>>,
    pub scale_offset: Option<(f32, f32)>,
}

/// Sample at most `max_chunks` (clamped to `1..=64`) evenly strided chunks across the entire
/// 2-D spatial extent of a Zarr array, honoring `ZarrCaps` before fetching.
pub async fn read_strided_chunk_sample_for_band_with_caps(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    band_idx: Option<u64>,
    max_chunks: usize,
    max_concurrency: usize,
    caps: &ZarrCaps,
) -> Result<ZarrSampledBlocks, ZarrError> {
    let probe = ChunkWindow::from_pixel_window(meta, 0, 0, 1, 1)?;
    let chunks_across = probe.ifd_w.div_ceil(probe.tile_w);
    let chunks_down = probe.ifd_h.div_ceil(probe.tile_h);
    let cap = max_chunks.clamp(1, 64);
    let total = (chunks_across as usize).saturating_mul(chunks_down as usize);
    let mut coords = Vec::with_capacity(total.min(cap));
    if total <= cap {
        for ty in 0..chunks_down {
            for tx in 0..chunks_across {
                coords.push((tx, ty));
            }
        }
    } else {
        let pick_axis = |len: u32, count: usize| -> Vec<u32> {
            if count <= 1 {
                return vec![len / 2];
            }
            let max_idx = (len - 1) as usize;
            (0..count).map(|i| ((i * max_idx) / (count - 1)) as u32).collect()
        };
        let ratio = (chunks_across as f64) / (chunks_down as f64);
        let mut ny = ((cap as f64 / ratio).sqrt().round() as usize)
            .clamp(1, (chunks_down as usize).min(cap));
        let nx = (cap / ny).clamp(1, chunks_across as usize);
        if nx * ny < cap && (ny as u32) < chunks_down {
            ny = (cap / nx).clamp(1, chunks_down as usize);
        }
        let xs = pick_axis(chunks_across, nx);
        let ys = pick_axis(chunks_down, ny);
        for &ty in &ys {
            for &tx in &xs {
                coords.push((tx, ty));
            }
        }
    }
    let blocks = if coords.is_empty() {
        Vec::new()
    } else {
        read_chunk_coords_for_band_with_caps(
            store,
            array_prefix,
            meta,
            band_idx,
            probe.ifd_w,
            probe.ifd_h,
            probe.tile_w,
            probe.tile_h,
            &coords,
            max_concurrency,
            caps,
        )
        .await?
    };
    Ok(ZarrSampledBlocks {
        tile_w: probe.tile_w,
        blocks,
        scale_offset: meta.scale_offset(),
    })
}

/// Decoded sparse chunks for a Zarr 2-D/3-D band keyed by `(tx, ty)` chunk indices.
pub struct ZarrSparseChunks {
    pub ifd_w: u32,
    pub ifd_h: u32,
    pub tile_w: u32,
    pub tile_h: u32,
    pub scale_offset: Option<(f32, f32)>,
    pub chunks: HashMap<(u32, u32), Option<DecodedBand>>,
}

/// Read an explicit list of `(tx, ty)` chunks for a 2-D/3-D Zarr array, enforcing pre-fetch
/// chunk and decoded-byte safety caps without materializing the covering bounding box rectangle.
pub async fn read_sparse_chunks_for_band_with_caps(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    band_idx: Option<u64>,
    chunks: &[(u32, u32)],
    max_concurrency: usize,
    caps: &ZarrCaps,
) -> Result<ZarrSparseChunks, ZarrError> {
    let probe = ChunkWindow::from_pixel_window(meta, 0, 0, 1, 1)?;
    let scale_offset = meta.scale_offset();
    if chunks.is_empty() {
        return Ok(ZarrSparseChunks {
            ifd_w: probe.ifd_w,
            ifd_h: probe.ifd_h,
            tile_w: probe.tile_w,
            tile_h: probe.tile_h,
            scale_offset,
            chunks: HashMap::new(),
        });
    }
    let blocks = read_chunk_coords_for_band_with_caps(
        store,
        array_prefix,
        meta,
        band_idx,
        probe.ifd_w,
        probe.ifd_h,
        probe.tile_w,
        probe.tile_h,
        chunks,
        max_concurrency,
        caps,
    )
    .await?;
    let map = chunks.iter().copied().zip(blocks).collect();
    Ok(ZarrSparseChunks {
        ifd_w: probe.ifd_w,
        ifd_h: probe.ifd_h,
        tile_w: probe.tile_w,
        tile_h: probe.tile_h,
        scale_offset,
        chunks: map,
    })
}

#[allow(clippy::too_many_arguments)]
async fn read_chunk_coords_for_band_with_caps(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    band_idx: Option<u64>,
    ifd_w: u32,
    ifd_h: u32,
    tile_w: u32,
    tile_h: u32,
    coords: &[(u32, u32)],
    max_concurrency: usize,
    caps: &ZarrCaps,
) -> Result<Vec<Option<DecodedBand>>, ZarrError> {
    let count = coords.len();
    if count > caps.max_chunks_per_request {
        return Err(ZarrError::CapExceeded {
            kind: "covering chunk count",
            computed: count,
            cap: caps.max_chunks_per_request,
        });
    }
    let sharding = ShardingConfig::from_meta(meta)?.map(Arc::new);
    let effective_chunk_shape: &[u64] = sharding
        .as_ref()
        .map(|s| s.inner_chunk_shape.as_slice())
        .unwrap_or(&meta.chunk_shape);
    let chunk_elems = effective_chunk_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
        .unwrap_or(usize::MAX);
    let chunk_bytes = chunk_elems.saturating_mul(meta.dtype.bytes_per_sample());
    let window_bytes = count.saturating_mul(chunk_bytes);
    if window_bytes > caps.max_decoded_window_bytes {
        return Err(ZarrError::CapExceeded {
            kind: "decoded window bytes",
            computed: window_bytes,
            cap: caps.max_decoded_window_bytes,
        });
    }

    let rank = meta.rank();
    let (tz, lz) = if rank == 3 {
        let depth = meta.shape[0];
        let cd = effective_chunk_shape[0];
        let b = band_idx.unwrap_or(0);
        if b >= depth {
            return Err(ZarrError::InvalidSelection {
                detail: format!("band index {b} out of range for depth {depth}"),
            });
        }
        if cd == 0 {
            return Err(ZarrError::InvalidSelection {
                detail: "3D array has chunk depth 0".into(),
            });
        }
        (Some(b / cd), (b % cd) as usize)
    } else {
        if let Some(b) = band_idx
            && b != 0
        {
            return Err(ZarrError::InvalidSelection {
                detail: format!("band index {b} invalid for 2D array"),
            });
        }
        (None, 0)
    };

    let nodata = meta.effective_nodata();
    let has_fill = meta.fill_value.is_some();
    let prefix = array_prefix.trim_matches('/');
    let concurrency = max_concurrency.max(1);
    let index_cache = Arc::new(ShardIndexCache::new());

    let jobs: Vec<(usize, u32, u32)> = coords
        .iter()
        .enumerate()
        .map(|(slot, &(tx, ty))| (slot, tx, ty))
        .collect();

    let mut blocks: Vec<Option<DecodedBand>> = (0..count).map(|_| None).collect();

    if let Some(ref scfg) = sharding {
        let results: Vec<Result<(usize, Option<DecodedBand>), ZarrError>> = stream::iter(jobs)
            .map(|(slot, tx, ty)| {
                let scfg = Arc::clone(scfg);
                let index_cache = Arc::clone(&index_cache);
                async move {
                    let idx: Vec<u64> = match tz {
                        Some(z) => vec![z, ty as u64, tx as u64],
                        None => vec![ty as u64, tx as u64],
                    };
                    let decoded_opt =
                        read_sharded_inner_chunk(store, prefix, meta, &scfg, &index_cache, &idx)
                            .await?;
                    let Some(decoded_bytes) = decoded_opt else {
                        return Ok((slot, None));
                    };
                    let plane_bytes =
                        extract_2d_plane(meta, tile_h as usize, tile_w as usize, &decoded_bytes, lz)?;
                    let valid_w = ifd_w.saturating_sub(tx * tile_w).min(tile_w);
                    let valid_h = ifd_h.saturating_sub(ty * tile_h).min(tile_h);
                    let band = bytes_to_decoded_band(
                        plane_bytes,
                        meta.dtype,
                        tile_w,
                        tile_h,
                        valid_w,
                        valid_h,
                        nodata,
                    );
                    Ok((slot, Some(band)))
                }
            })
            .buffer_unordered(concurrency)
            .collect()
            .await;

        for res in results {
            let (slot, band_opt) = res?;
            blocks[slot] = band_opt;
        }
    } else {
        let keys: Vec<String> = jobs
            .iter()
            .map(|&(_, tx, ty)| {
                let rel_key = match tz {
                    Some(z) => meta.chunk_key(&[z, ty as u64, tx as u64]),
                    None => meta.chunk_key(&[ty as u64, tx as u64]),
                };
                if prefix.is_empty() {
                    rel_key
                } else {
                    format!("{prefix}/{rel_key}")
                }
            })
            .collect();
        let payloads =
            crate::virtual_store::fetch_chunk_payloads(store, &keys, has_fill, concurrency).await?;
        for (((slot, tx, ty), key), raw_opt) in jobs.into_iter().zip(keys).zip(payloads) {
            let Some(raw) = raw_opt else {
                continue;
            };
            let decoded_bytes = decode_chunk_bytes(meta, &raw, &key)?;
            let plane_bytes =
                extract_2d_plane(meta, tile_h as usize, tile_w as usize, &decoded_bytes, lz)?;
            let valid_w = ifd_w.saturating_sub(tx * tile_w).min(tile_w);
            let valid_h = ifd_h.saturating_sub(ty * tile_h).min(tile_h);
            blocks[slot] = Some(bytes_to_decoded_band(
                plane_bytes,
                meta.dtype,
                tile_w,
                tile_h,
                valid_w,
                valid_h,
                nodata,
            ));
        }
    }

    Ok(blocks)
}

async fn fetch_and_decode_nd_chunk(
    store: &dyn ZarrStore,
    prefix: &str,
    meta: &ArrayMeta,
    sharding: Option<&ShardingConfig>,
    index_cache: &ShardIndexCache,
    idx: &[u64],
    has_fill: bool,
) -> Result<Option<Vec<u8>>, ZarrError> {
    if let Some(scfg) = sharding {
        return read_sharded_inner_chunk(store, prefix, meta, scfg, index_cache, idx).await;
    }
    let rel_key = meta.chunk_key(idx);
    let full_key = if prefix.is_empty() {
        rel_key
    } else {
        format!("{prefix}/{rel_key}")
    };
    let Some(raw) = store.get(&full_key).await? else {
        if has_fill {
            return Ok(None);
        }
        return Err(ZarrError::MissingChunk {
            chunk_key: full_key,
        });
    };
    decode_chunk_bytes(meta, &raw, &full_key).map(Some)
}

/// Stream-reduce a 3-D Zarr temporal window in `O(W * H)` pixel memory via single-pass
/// `f64` Welford, fetching and decoding each unique `(tz, ty, tx)` chunk at most once after
/// validating `caps` up front (#729).
#[allow(clippy::too_many_arguments)]
pub async fn read_temporal_window_with_caps(
    store: &dyn ZarrStore,
    array_prefix: &str,
    meta: &ArrayMeta,
    dims: &ArrangedDims,
    op: TemporalOp,
    slices: &[TemporalSlice],
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    max_concurrency: usize,
    caps: &ZarrCaps,
    nodata_override: Option<f64>,
    unscale: bool,
) -> Result<ZarrWindowBlocks, ZarrError> {
    if meta.rank() != 3 {
        return Err(ZarrError::InvalidSelection {
            detail: format!("temporal_op requires a 3-D array, got {}D", meta.rank()),
        });
    }
    let ea = dims.extra_axis.ok_or_else(|| ZarrError::InvalidSelection {
        detail: "3-D array has no extra/temporal axis".into(),
    })?;
    let ya = dims.y_axis;
    let xa = dims.x_axis;

    let window = ChunkWindow::from_pixel_window_dims(meta, dims, x0, y0, x1, y1)?;
    let sharding = ShardingConfig::from_meta(meta)?.map(Arc::new);
    let effective_chunk_shape: &[u64] = sharding
        .as_ref()
        .map(|s| s.inner_chunk_shape.as_slice())
        .unwrap_or(&meta.chunk_shape);
    let depth = meta.shape[ea];
    let ce = effective_chunk_shape[ea];
    if ce == 0 {
        return Err(ZarrError::InvalidSelection {
            detail: "3D array has temporal chunk size 0".into(),
        });
    }

    if slices.is_empty() {
        return Err(ZarrError::InvalidSelection {
            detail: "temporal reduction matched zero slices".into(),
        });
    }
    let mut tz_groups: BTreeMap<u64, Vec<(usize, f64, bool)>> = BTreeMap::new();
    for s in slices {
        let idx_u64 = s.slice_idx as u64;
        if idx_u64 >= depth {
            return Err(ZarrError::InvalidSelection {
                detail: format!("temporal slice index {} out of range for depth {depth}", s.slice_idx),
            });
        }
        let tz = idx_u64 / ce;
        let lz = (idx_u64 % ce) as usize;
        tz_groups.entry(tz).or_default().push((lz, s.t_val, s.is_last));
    }

    // Check aggregate fan-out + decoded bytes over all unique (tz, ty, tx) chunks BEFORE fetching!
    window.check_caps_for_time_chunks(meta, caps, tz_groups.len())?;
    if window.chunk_count() == 0 {
        return Ok(ZarrWindowBlocks {
            window,
            blocks: Vec::new(),
            scale_offset: None,
        });
    }

    let c0 = effective_chunk_shape[0] as usize;
    let c1 = effective_chunk_shape[1] as usize;
    let c2 = effective_chunk_shape[2] as usize;
    let chunk_elems = c0
        .checked_mul(c1)
        .and_then(|v| v.checked_mul(c2))
        .ok_or_else(|| ZarrError::InvalidSelection {
            detail: "3D chunk element count overflow".into(),
        })?;
    let expected_bytes = chunk_elems * meta.dtype.bytes_per_sample();
    let strides = [c1 * c2, c2, 1usize];

    let nodata = nodata_override.or_else(|| meta.effective_nodata());
    let nd_f16 = (meta.dtype == SampleType::Float16)
        .then(|| nodata.map(|v| cogzilla_codec::quantize_f16_nodata(v as f32)))
        .flatten();
    let scale_offset_f64 = if unscale {
        let scale = meta
            .attributes
            .get("scale_factor")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(1.0);
        let offset = meta
            .attributes
            .get("add_offset")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        if scale != 1.0 || offset != 0.0 {
            Some((scale, offset))
        } else {
            None
        }
    } else {
        None
    };

    let tw = window.tile_w as usize;
    let th = window.tile_h as usize;
    let mut accumulators = Vec::with_capacity(window.chunk_count());
    let mut slot_dims = Vec::with_capacity(window.chunk_count());
    for gy in 0..window.grid_h {
        let ty = window.ty0 + gy;
        for gx in 0..window.grid_w {
            let tx = window.tx0 + gx;
            let (vw, vh) = window.valid_chunk_dims(tx, ty);
            accumulators.push(TileWelford::new(op, tw, th, vw as usize, vh as usize));
            slot_dims.push((tx, ty, vw as usize, vh as usize));
        }
    }

    let has_fill = meta.fill_value.is_some();
    let prefix = array_prefix.trim_matches('/');
    let concurrency = max_concurrency.max(1);
    let index_cache = Arc::new(ShardIndexCache::new());

    // Build jobs ordered by `tz` so `.buffered(concurrency)` downloads/decodes up to
    // `concurrency` chunks in parallel while yielding chunks in deterministic chronological order.
    let tz_list: Vec<(u64, Vec<(usize, f64, bool)>)> = tz_groups.into_iter().collect();
    let mut jobs = Vec::with_capacity(tz_list.len() * slot_dims.len());
    for (tz_pos, (tz, _)) in tz_list.iter().enumerate() {
        for (slot, &(tx, ty, _, _)) in slot_dims.iter().enumerate() {
            let mut idx = [0u64; 3];
            idx[ea] = *tz;
            idx[ya] = ty as u64;
            idx[xa] = tx as u64;
            jobs.push((tz_pos, slot, idx));
        }
    }

    let mut chunk_stream = stream::iter(jobs)
        .map(|(tz_pos, slot, idx)| {
            let sharding = sharding.clone();
            let index_cache = Arc::clone(&index_cache);
            async move {
                let decoded = fetch_and_decode_nd_chunk(
                    store,
                    prefix,
                    meta,
                    sharding.as_deref(),
                    &index_cache,
                    &idx,
                    has_fill,
                )
                .await?;
                Ok::<_, ZarrError>((tz_pos, slot, decoded))
            }
        })
        .buffered(concurrency);

    let se = strides[ea];
    let sy = strides[ya];
    let sx = strides[xa];
    while let Some(res) = chunk_stream.next().await {
        let (tz_pos, slot, Some(bytes)) = res? else {
            continue;
        };
        if bytes.len() < expected_bytes {
            return Err(ZarrError::Codec {
                codec: "chunk".into(),
                chunk_key: format!("tz[{tz_pos}] slot[{slot}]"),
                detail: format!(
                    "decoded 3D chunk len {} < expected {expected_bytes}",
                    bytes.len()
                ),
            });
        }
        let (_, _, vw, vh) = slot_dims[slot];
        let acc = &mut accumulators[slot];
        for &(lz, t_val, is_last) in &tz_list[tz_pos].1 {
            let z_base = lz * se;
            for r in 0..vh {
                let zy_base = z_base + r * sy;
                let px_row = r * tw;
                for c in 0..vw {
                    let y = decode_sample_f64(
                        &bytes,
                        zy_base + c * sx,
                        meta.dtype,
                        nodata,
                        nd_f16,
                        scale_offset_f64,
                    );
                    acc.update_pixel(px_row + c, y, t_val, is_last);
                }
            }
        }
    }

    let blocks = accumulators.into_iter().map(TileWelford::finalize).collect();
    Ok(ZarrWindowBlocks {
        window,
        blocks,
        // Both `scale_offset` and `nodata` were already applied per sample during folding.
        scale_offset: None,
    })
}

fn spatial_dims(meta: &ArrayMeta, chunk_shape: &[u64]) -> Result<(u64, u64, u64, u64), ZarrError> {
    match meta.rank() {
        2 => Ok((meta.shape[0], meta.shape[1], chunk_shape[0], chunk_shape[1])),
        3 => Ok((meta.shape[1], meta.shape[2], chunk_shape[1], chunk_shape[2])),
        other => Err(ZarrError::UnsupportedRank(other)),
    }
}

pub(crate) fn extract_2d_plane<'a>(
    meta: &ArrayMeta,
    ch: usize,
    cw: usize,
    decoded: &'a [u8],
    lz: usize,
) -> Result<&'a [u8], ZarrError> {
    if meta.rank() == 2 {
        return Ok(decoded);
    }
    let plane_bytes = ch * cw * meta.dtype.bytes_per_sample();
    let start = lz * plane_bytes;
    let end = start + plane_bytes;
    if end > decoded.len() {
        return Err(ZarrError::Codec {
            codec: "chunk".into(),
            chunk_key: format!("slice[{lz}]"),
            detail: format!(
                "3D slice {lz} out of bounds for decoded chunk len {}",
                decoded.len()
            ),
        });
    }
    Ok(&decoded[start..end])
}

/// Convert native-endian C-order 2-D chunk bytes (stride `tile_w`, rows `tile_h`) into a
/// [`DecodedBand`] with exact edge dimensions `(valid_w, valid_h)` and accurate [`BlockStats`]
/// computed strictly over `0..valid_h, 0..valid_w`.
pub(crate) fn bytes_to_decoded_band(
    bytes: &[u8],
    dtype: SampleType,
    tile_w: u32,
    tile_h: u32,
    valid_w: u32,
    valid_h: u32,
    nodata: Option<f64>,
) -> DecodedBand {
    let tw = tile_w as usize;
    let th = tile_h as usize;
    let vw = valid_w as usize;
    let vh = valid_h as usize;
    let total = tw * th;

    match dtype {
        SampleType::Uint8 | SampleType::Bool => {
            let nd_u8 = nodata.and_then(|v| {
                if v.is_finite() && (0.0..=255.0).contains(&v) && v.fract() == 0.0 {
                    Some(v as u8)
                } else {
                    None
                }
            });
            let data: Box<[u8]> = bytes[..total].into();
            let stats = compute_stats_u8(&data, tw, vw, vh, nd_u8);
            DecodedBand {
                data: BandData::U8 { data, nodata: nd_u8 },
                width: valid_w,
                height: valid_h,
                stats,
            }
        }
        SampleType::Uint16 => {
            let nd_u16 = nodata.and_then(|v| {
                if v.is_finite() && (0.0..=65535.0).contains(&v) && v.fract() == 0.0 {
                    Some(v as u16)
                } else {
                    None
                }
            });
            let mut data = Vec::with_capacity(total);
            for chunk in bytes[..total * 2].chunks_exact(2) {
                data.push(u16::from_ne_bytes([chunk[0], chunk[1]]));
            }
            let data = data.into_boxed_slice();
            let stats = compute_stats_u16(&data, tw, vw, vh, nd_u16);
            DecodedBand {
                data: BandData::U16 { data, nodata: nd_u16 },
                width: valid_w,
                height: valid_h,
                stats,
            }
        }
        SampleType::Float32 | SampleType::Float16 | SampleType::Int8 | SampleType::Int16 => {
            let mut slab = AlignedF32Slab::new_uninit(total);
            let dst = slab.as_mut_slice();
            let nd_f32 = nodata.and_then(|v| if v.is_nan() { None } else { Some(v as f32) });
            match dtype {
                SampleType::Float32 => {
                    for (d, c) in dst.iter_mut().zip(bytes[..total * 4].chunks_exact(4)) {
                        let v = f32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                        *d = if nd_f32 == Some(v) { f32::NAN } else { v };
                    }
                }
                SampleType::Float16 => {
                    let nd_f16 = nd_f32.map(cogzilla_codec::quantize_f16_nodata);
                    for (d, c) in dst.iter_mut().zip(bytes[..total * 2].chunks_exact(2)) {
                        let v = f16_to_f32(u16::from_ne_bytes([c[0], c[1]]));
                        *d = if nd_f16 == Some(v) { f32::NAN } else { v };
                    }
                }
                SampleType::Int8 => {
                    for (d, &b) in dst.iter_mut().zip(&bytes[..total]) {
                        let v = (b as i8) as f32;
                        *d = if nd_f32 == Some(v) { f32::NAN } else { v };
                    }
                }
                SampleType::Int16 => {
                    for (d, c) in dst.iter_mut().zip(bytes[..total * 2].chunks_exact(2)) {
                        let v = i16::from_ne_bytes([c[0], c[1]]) as f32;
                        *d = if nd_f32 == Some(v) { f32::NAN } else { v };
                    }
                }
                _ => unreachable!(),
            }
            let stats = compute_stats_f32(slab.as_slice(), tw, vw, vh);
            DecodedBand {
                data: BandData::F32(slab),
                width: valid_w,
                height: valid_h,
                stats,
            }
        }
        // Wide dtypes stay exact in `BandData::F64` (never truncated through `f32`).
        SampleType::Int32
        | SampleType::Uint32
        | SampleType::Int64
        | SampleType::Uint64
        | SampleType::Float64 => {
            let mut data = Vec::with_capacity(total);
            let nd_f64 = nodata.filter(|v| !v.is_nan());
            match dtype {
                SampleType::Int32 => {
                    for c in bytes[..total * 4].chunks_exact(4) {
                        let v = i32::from_ne_bytes([c[0], c[1], c[2], c[3]]) as f64;
                        data.push(if nd_f64 == Some(v) { f64::NAN } else { v });
                    }
                }
                SampleType::Uint32 => {
                    for c in bytes[..total * 4].chunks_exact(4) {
                        let v = u32::from_ne_bytes([c[0], c[1], c[2], c[3]]) as f64;
                        data.push(if nd_f64 == Some(v) { f64::NAN } else { v });
                    }
                }
                SampleType::Int64 => {
                    for c in bytes[..total * 8].chunks_exact(8) {
                        let v = i64::from_ne_bytes(c.try_into().unwrap()) as f64;
                        data.push(if nd_f64 == Some(v) { f64::NAN } else { v });
                    }
                }
                SampleType::Uint64 => {
                    for c in bytes[..total * 8].chunks_exact(8) {
                        let v = u64::from_ne_bytes(c.try_into().unwrap()) as f64;
                        data.push(if nd_f64 == Some(v) { f64::NAN } else { v });
                    }
                }
                SampleType::Float64 => {
                    for c in bytes[..total * 8].chunks_exact(8) {
                        let v = f64::from_ne_bytes(c.try_into().unwrap());
                        data.push(if nd_f64 == Some(v) { f64::NAN } else { v });
                    }
                }
                _ => unreachable!(),
            }
            let data = data.into_boxed_slice();
            let stats = compute_stats_f64(&data, tw, vw, vh);
            DecodedBand {
                data: BandData::F64(data),
                width: valid_w,
                height: valid_h,
                stats,
            }
        }
        SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint12 => {
            unreachable!("Zarr stores never produce bit-packed TIFF sample types")
        }
    }
}

fn compute_stats_u8(data: &[u8], stride: usize, vw: usize, vh: usize, nd: Option<u8>) -> BlockStats {
    let mut all_nodata = true;
    let mut no_nodata = true;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for r in 0..vh {
        let row = &data[r * stride..r * stride + vw];
        for &v in row {
            if nd == Some(v) {
                no_nodata = false;
            } else {
                all_nodata = false;
                let vf = v as f32;
                if vf < min {
                    min = vf;
                }
                if vf > max {
                    max = vf;
                }
            }
        }
    }
    if all_nodata {
        BlockStats::ALL_NODATA
    } else {
        BlockStats {
            all_nodata,
            no_nodata,
            min,
            max,
        }
    }
}

fn compute_stats_u16(
    data: &[u16],
    stride: usize,
    vw: usize,
    vh: usize,
    nd: Option<u16>,
) -> BlockStats {
    let mut all_nodata = true;
    let mut no_nodata = true;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for r in 0..vh {
        let row = &data[r * stride..r * stride + vw];
        for &v in row {
            if nd == Some(v) {
                no_nodata = false;
            } else {
                all_nodata = false;
                let vf = v as f32;
                if vf < min {
                    min = vf;
                }
                if vf > max {
                    max = vf;
                }
            }
        }
    }
    if all_nodata {
        BlockStats::ALL_NODATA
    } else {
        BlockStats {
            all_nodata,
            no_nodata,
            min,
            max,
        }
    }
}

fn compute_stats_f32(data: &[f32], stride: usize, vw: usize, vh: usize) -> BlockStats {
    let mut all_nodata = true;
    let mut no_nodata = true;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for r in 0..vh {
        let row = &data[r * stride..r * stride + vw];
        for &v in row {
            if v.is_nan() {
                no_nodata = false;
            } else {
                all_nodata = false;
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
            }
        }
    }
    if all_nodata {
        BlockStats::ALL_NODATA
    } else {
        BlockStats {
            all_nodata,
            no_nodata,
            min,
            max,
        }
    }
}

pub(crate) fn compute_stats_f64(data: &[f64], stride: usize, vw: usize, vh: usize) -> BlockStats {
    let mut all_nodata = true;
    let mut no_nodata = true;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for r in 0..vh {
        let row = &data[r * stride..r * stride + vw];
        for &v in row {
            if v.is_nan() {
                no_nodata = false;
            } else {
                all_nodata = false;
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
            }
        }
    }
    if all_nodata {
        BlockStats::ALL_NODATA
    } else {
        BlockStats {
            all_nodata,
            no_nodata,
            min: min as f32,
            max: max as f32,
        }
    }
}

/// Convert IEEE 754 binary16 bits to `f32`.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChunkKeyEncoding, Endianness, MemoryStore, ZarrVersion};

    fn make_2d_meta(h: u64, w: u64, ch: u64, cw: u64, dtype: SampleType, fill: Option<f64>) -> ArrayMeta {
        ArrayMeta {
            version: ZarrVersion::V3,
            shape: vec![h, w],
            chunk_shape: vec![ch, cw],
            dtype,
            endianness: Endianness::Little,
            fill_value: fill,
            codecs: vec![],
            chunk_key: ChunkKeyEncoding::Default { separator: '/' },
            dimension_names: Some(vec![Some("y".into()), Some("x".into())]),
            attributes: Default::default(),
            order_f: false,
        }
    }

    #[tokio::test]
    async fn edge_chunk_returns_truncated_dims_and_exact_stats() {
        // 10x10 array with 8x8 chunks -> chunk (1,1) has valid dims (2, 2)
        let meta = make_2d_meta(10, 10, 8, 8, SampleType::Float32, Some(f64::NAN));
        let mut store = MemoryStore::new();
        let mut chunk = vec![999.0f32; 64]; // overhang sentinel must NOT pollute stats
        chunk[0] = 10.0;
        chunk[1] = 20.0;
        chunk[8] = 30.0;
        chunk[9] = f32::NAN;
        let bytes: Vec<u8> = chunk.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert("arr/c/1/1", bytes);

        let wb = read_chunk_window(&store, "arr", &meta, 8, 8, 10, 10).await.unwrap();
        assert_eq!(wb.blocks.len(), 1);
        let blk = wb.blocks[0].as_ref().unwrap();
        assert_eq!((blk.width, blk.height), (2, 2));
        assert!(!blk.stats.all_nodata);
        assert!(!blk.stats.no_nodata);
        assert_eq!(blk.stats.min, 10.0);
        assert_eq!(blk.stats.max, 30.0);

        let refs = wb.block_refs();
        let src = wb.as_band_source(&refs);
        assert_eq!(src.sample_checked(8, 8), 10.0);
        assert_eq!(src.sample_checked(9, 8), 20.0);
        assert_eq!(src.sample_checked(8, 9), 30.0);
        assert!(src.sample_checked(9, 9).is_nan());
        assert!(src.sample_checked(10, 8).is_nan()); // out of array bounds
    }

    #[tokio::test]
    async fn missing_chunk_with_no_fill_value_is_error() {
        let meta = make_2d_meta(16, 16, 8, 8, SampleType::Float32, None);
        let store = MemoryStore::new();
        let err = read_chunk_window(&store, "arr", &meta, 0, 0, 8, 8)
            .await
            .err()
            .expect("expected MissingChunk");
        assert!(matches!(err, ZarrError::MissingChunk { .. }), "{err}");
    }

    #[tokio::test]
    async fn wide_dtype_int32_stays_exact_in_f64_band_data() {
        let meta = make_2d_meta(4, 4, 4, 4, SampleType::Int32, Some(-9999.0));
        let mut store = MemoryStore::new();
        // Value > 2^24 that would lose precision if cast through f32!
        let exact_val: i32 = 16_777_217;
        let mut vals = [exact_val; 16];
        vals[0] = -9999;
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert("wide/c/0/0", bytes);

        let wb = read_chunk_window(&store, "wide", &meta, 0, 0, 4, 4).await.unwrap();
        let blk = wb.blocks[0].as_ref().unwrap();
        assert!(matches!(blk.data, BandData::F64(_)));
        let refs = wb.block_refs();
        let src = wb.as_band_source(&refs);
        assert!(src.sample_f64_checked(0, 0).is_nan());
        assert_eq!(src.sample_f64_checked(1, 0), exact_val as f64);
    }

    #[tokio::test]
    async fn caps_refuse_oversized_fanout_before_first_fetch() {
        // 1024x1024 array with 16x16 chunks = 64x64 = 4096 chunks
        let meta = make_2d_meta(1024, 1024, 16, 16, SampleType::Float32, Some(f64::NAN));
        let store = MemoryStore::new();
        let caps = ZarrCaps {
            max_chunks_per_request: 16,
            max_decoded_window_bytes: 1024 * 1024,
        };
        let err = read_chunk_window_for_band_with_caps(
            &store, "arr", &meta, None, 0, 0, 1024, 1024, 4, &caps,
        )
        .await
        .err()
        .expect("expected CapExceeded");
        assert!(
            matches!(err, ZarrError::CapExceeded { computed: 4096, cap: 16, .. }),
            "{err}"
        );
        assert_eq!(
            store.get_count(),
            0,
            "cap refusal must happen before any upstream GET"
        );
    }

    #[tokio::test]
    async fn float16_fill_value_quantizes_to_binary16() {
        // fill_value = -9999.0 quantizes to -10000.0 (0xF0E2) in IEEE-754 binary16.
        let meta = make_2d_meta(4, 4, 4, 4, SampleType::Float16, Some(-9999.0));
        let mut store = MemoryStore::new();
        let mut bits = [0x4900u16; 16]; // 10.0 in binary16
        bits[0] = 0xF0E2; // -10000.0 in binary16 (nearest f16 to -9999.0)
        let bytes: Vec<u8> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
        store.insert("f16/c/0/0", bytes);

        let wb = read_chunk_window(&store, "f16", &meta, 0, 0, 4, 4).await.unwrap();
        let refs = wb.block_refs();
        let src = wb.as_band_source(&refs);
        assert!(src.sample_checked(0, 0).is_nan(), "binary16 -10000.0 must match fill_value -9999.0");
        assert_eq!(src.sample_checked(1, 0), 10.0);
    }

    #[tokio::test]
    async fn temporal_window_fetches_unique_chunks_once_handles_scale_and_enforces_caps() {
        use crate::temporal::{TrendUnit, normalize_temporal_slices};
        use crate::{CfCalendar, CfTimeUnits};

        // 36 monthly slices chunked as [12, 4, 4] -> exactly 3 unique chunks total!
        let mut attrs = std::collections::BTreeMap::new();
        attrs.insert("scale_factor".into(), serde_json::json!(0.1));
        attrs.insert("add_offset".into(), serde_json::json!(273.15));
        let meta = ArrayMeta {
            version: crate::ZarrVersion::V3,
            shape: vec![36, 4, 4],
            chunk_shape: vec![12, 4, 4],
            dtype: SampleType::Float64,
            endianness: crate::Endianness::Little,
            fill_value: Some(f64::NAN),
            codecs: vec![],
            chunk_key: crate::ChunkKeyEncoding::Default { separator: '/' },
            dimension_names: Some(vec![Some("time".into()), Some("y".into()), Some("x".into())]),
            attributes: attrs,
            order_f: false,
        };
        let dims = ArrangedDims {
            y_axis: 1,
            x_axis: 2,
            extra_axis: Some(0),
            y_name: Some("y".into()),
            x_name: Some("x".into()),
            extra_name: Some("time".into()),
        };

        let mut store = MemoryStore::new();
        for tz in 0..3usize {
            let mut vals = Vec::with_capacity(12 * 4 * 4);
            for lz in 0..12usize {
                let m = tz * 12 + lz;
                let t_yr = (m as f64) / 12.0;
                for r in 0..4usize {
                    for c in 0..4usize {
                        // Raw value unscaled by scale_factor=0.1, add_offset=273.15:
                        // physical y = 10.0 + 0.25 * t_yr (+ 1.5 * sin(2*pi*m/12) orthogonal over exact whole years!)
                        let phys = if r == 0 && c == 0 && matches!(m % 12, 0 | 1 | 11) {
                            f64::NAN
                        } else {
                            // Orthogonal 1-yr harmonic on (r==1) vs pure linear on others
                            let seasonal = if r == 1 {
                                1.5 * (2.0 * std::f64::consts::PI * (m as f64) / 12.0).sin()
                            } else {
                                0.0
                            };
                            10.0 + 0.25 * t_yr + seasonal
                        };
                        let raw = if phys.is_nan() {
                            f64::NAN
                        } else {
                            (phys - 273.15) / 0.1
                        };
                        vals.push(raw);
                    }
                }
            }
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            store.insert(format!("var/c/{tz}/0/0"), bytes);
        }

        let cf = CfTimeUnits {
            step_seconds: 86400.0,
            ref_days: 0,
            ref_sec_of_day: 0,
            calendar: CfCalendar::Days360,
        };
        let raw_slices: Vec<(usize, f64)> = (0..36).map(|m| (m, (m as f64) * 30.0)).collect();
        let slices = normalize_temporal_slices(&raw_slices, TrendUnit::Year, Some(&cf)).unwrap();

        // 1. Cap enforcement stops BEFORE any GET!
        let small_caps = ZarrCaps {
            max_chunks_per_request: 2,
            max_decoded_window_bytes: 1024 * 1024,
        };
        let err = read_temporal_window_with_caps(
            &store,
            "var",
            &meta,
            &dims,
            TemporalOp::TrendSlope,
            &slices,
            0,
            0,
            4,
            4,
            4,
            &small_caps,
            None,
            true,
        )
        .await
        .err()
        .expect("3 time chunks exceed cap=2");
        assert!(matches!(err, ZarrError::CapExceeded { computed: 3, cap: 2, .. }));
        assert_eq!(store.get_count(), 0, "cap refusal must not fetch chunks");

        // 2. Full 36-step temporal reduction reads ONLY 3 unique chunks total and yields F64 slope!
        let wb = read_temporal_window_with_caps(
            &store,
            "var",
            &meta,
            &dims,
            TemporalOp::TrendSlope,
            &slices,
            0,
            0,
            4,
            4,
            4,
            &ZarrCaps::default(),
            None,
            true,
        )
        .await
        .unwrap();
        assert_eq!(store.get_count(), 3, "must read each (tz, ty, tx) chunk exactly once");
        assert!(wb.scale_offset.is_none(), "scale_offset must not be reapplied downstream");
        let refs = wb.block_refs();
        let src = wb.as_band_source(&refs);
        // Pixel (2, 0): pure linear 0.25/yr; pixel (0, 0) has winter NaN gaps; pixel (0, 1) has sinusoid.
        assert!((src.sample_f64_checked(2, 0) - 0.25).abs() < 1e-12);
        assert!((src.sample_f64_checked(0, 0) - 0.25).abs() < 1e-12);
        // Harmonic at full integer years has slight residual covariance with t -> exact analytical slope match check:
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        let tm = 35.0 / 24.0;
        for m in 0..36 {
            let t = (m as f64) / 12.0;
            let y = 10.0 + 0.25 * t + 1.5 * (2.0 * std::f64::consts::PI * (m as f64) / 12.0).sin();
            num += (t - tm) * y;
            den += (t - tm) * (t - tm);
        }
        assert!((src.sample_f64_checked(0, 1) - (num / den)).abs() < 1e-12);
    }
}
