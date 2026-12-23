use super::{OpenedCog, sparse_tile_for_cog};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::backend::CogSource;
use crate::backend::{IoError, TileByteReq};
use crate::byte_store::ByteStore;
use crate::cache::{BlockKey, InFlightGuard, LookupResult, SingleflightBlockCache};
use cogzilla_codec::{
    BandData, DecodedTile, TileNodata, apply_alpha_band_to_tile, apply_mask_to_tile,
    decode_mask_tile_rows, decode_tile_rows_exact_unmasked as decode_tile_rows_unmasked,
    decode_tile_rows_with_mode,
};
use cogzilla_tiff::{
    CogIndex, IfdMeta, MaskBlockPlan, MaskOverlapPiece, PlanarConfig, SidecarTileRange, TiffError,
    ValiditySidecar,
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

#[inline]
pub(super) fn cog_tile_nodata(index: &CogIndex) -> TileNodata {
    TileNodata {
        f64: index.nodata_f64,
        i64: index.nodata_i64,
        u64: index.nodata_u64,
    }
}

/// Returns `true` if `ifd` carries an internal 1-bit transparency mask (`mask_ifd`) or an
/// `ExtraSamples` alpha channel (e.g. RGBA / Gray+Alpha) whose zeroed pixels should be preserved
/// verbatim when a caller requests `return_mask=false` (#620).
#[inline]
pub fn ifd_has_alpha_or_mask(ifd: &IfdMeta) -> bool {
    ifd.mask_ifd.is_some()
        || cogzilla_codec::alpha_channel_index(ifd.samples_per_pixel as usize, &ifd.extra_samples)
            .is_some()
}

/// Compute the heavy background CPU lane permit count from `total` available CPU permits.
///
/// Caps heavy background CPU work (large block decodes, full-dataset statistics, bbox crops,
/// pgSTAC warps) at 75% of available cores while keeping 2 permits on 2-core hosts so an
/// interactive decode is not serialized behind a single heavy analytics job, and always
/// returning at least 1 permit (`0 -> 1, 1 -> 1, 2 -> 2, 3 -> 2, 4 -> 3, 48 -> 36`).
#[inline]
pub fn heavy_lane_permits(total: usize) -> usize {
    (total.saturating_mul(3) / 4).max(total.min(2)).max(1)
}

#[inline(always)]
pub(super) fn decode_tile_rows_for_mode<const APPLY_MASK: bool>(
    compressed: &[u8],
    ifd: &IfdMeta,
    _byte_order: cogzilla_tiff::ByteOrder,
    nodata: TileNodata,
    tile_idx: Option<u32>,
    actual_rows: u32,
) -> Result<DecodedTile, cogzilla_codec::CodecError> {
    let (nodata, mode) =
        ifd.tile_decode_policy(tile_idx.map(|idx| idx as usize), nodata, APPLY_MASK);
    decode_tile_rows_with_mode(compressed, &ifd.layout, nodata, actual_rows as usize, mode)
}

pub(super) fn finish_block_guard(
    guard: Option<InFlightGuard>,
    res: Result<DecodedTile, IoError>,
) -> Result<Arc<DecodedTile>, IoError> {
    match res {
        Ok(decoded) => {
            let arc = Arc::new(decoded);
            if let Some(g) = guard {
                g.complete(arc.clone());
            }
            Ok(arc)
        }
        Err(e) => {
            let shared = Arc::new(e);
            if let Some(g) = guard {
                g.fail(shared.clone());
            }
            Err(IoError::Shared(shared))
        }
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[inline]
pub(super) fn with_local_block_bytes<T>(
    src: &CogSource,
    offset: u64,
    count: u32,
    f: impl FnOnce(&[u8]) -> Result<T, IoError>,
) -> Result<T, IoError> {
    src.with_local_exact(offset, count, f)?.ok_or_else(|| {
        IoError::Tiff(TiffError::NeedMoreBytes {
            required: offset.saturating_add(count as u64),
            available: 0,
        })
    })
}

pub(super) fn decoded_block_bytes(ifd: &IfdMeta) -> usize {
    (ifd.tile_width as usize)
        .saturating_mul(ifd.tile_height as usize)
        .saturating_mul(ifd.samples_per_pixel.max(1) as usize)
        .saturating_mul(ifd.sample_type.bytes_per_sample().max(1))
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(super) fn record_decode_join(
    res: Result<Result<(usize, Arc<DecodedTile>), IoError>, tokio::task::JoinError>,
    results: &mut [Option<Arc<DecodedTile>>],
    err_slot: &mut Option<IoError>,
    label: &str,
) {
    match res {
        Ok(Ok((s, arc))) => results[s] = Some(arc),
        Ok(Err(e)) => *err_slot = Some(e),
        Err(e) => *err_slot = Some(IoError::Fs(std::io::Error::other(format!("{label}: {e}")))),
    }
}

fn mark_tile_all_nodata(tile: &mut DecodedTile) {
    for b in &mut tile.bands {
        match b.data {
            BandData::F64(ref mut s) => s.fill(f64::NAN),
            BandData::I64 {
                ref data,
                ref mut valid,
                ..
            } => {
                *valid = Some(vec![0u8; data.len()].into_boxed_slice());
            }
            BandData::U64 {
                ref data,
                ref mut valid,
                ..
            } => {
                *valid = Some(vec![0u8; data.len()].into_boxed_slice());
            }
            _ => b.data.make_f32_mut().fill(f32::NAN),
        }
        b.stats = cogzilla_codec::BlockStats::ALL_NODATA;
    }
}

/// Lightweight `'static` clone of `IfdMeta` carrying only the fields `decode_tile` reads
/// (omitting large `tile_offsets`/`tile_byte_counts` vectors) so multi-block decodes can fan out
/// across Tokio worker threads with negligible allocation.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(super) fn clone_for_decode(ifd: &IfdMeta) -> IfdMeta {
    IfdMeta {
        width: ifd.width,
        height: ifd.height,
        tile_width: ifd.tile_width,
        tile_height: ifd.tile_height,
        tiles_across: ifd.tiles_across,
        tiles_down: ifd.tiles_down,
        sample_type: ifd.sample_type,
        samples_per_pixel: ifd.samples_per_pixel,
        planar_config: ifd.planar_config,
        compression: ifd.compression,
        predictor: ifd.predictor,
        photometric: ifd.photometric,
        extra_samples: ifd.extra_samples.clone(),
        jpeg_tables: ifd.jpeg_tables.clone(),
        mask_ifd: None,
        is_stripped: ifd.is_stripped,
        layout: ifd.layout.clone(),
        pixel_to_crs: ifd.pixel_to_crs,
        crs_to_pixel: ifd.crs_to_pixel,
        gcp_poly: None,
        tile_offsets: Box::default(),
        tile_byte_counts: Box::default(),
    }
}

/// Per-request source block and byte caps enforced by both `CogStore` and generic `ByteStore`
/// pipelines so a hostile overview-less TIFF cannot force unbounded block decodes or transfers.
use crate::byte_store::MAX_BLOCKS_PER_REQUEST;
const MAX_DECODED_BYTES_PER_REQUEST: usize = 256 * 1024 * 1024;
const MAX_COMPRESSED_TILE_BYTES: u32 = 64 * 1024 * 1024;
const MAX_COMPRESSED_BYTES_PER_REQUEST: u64 = 256 * 1024 * 1024;

#[inline]
pub(super) fn validate_block_request_caps(
    ifd: &IfdMeta,
    active_tile_indices: impl Iterator<Item = u32> + Clone,
) -> Result<(), IoError> {
    let active_blocks = active_tile_indices.clone().count();
    if active_blocks > MAX_BLOCKS_PER_REQUEST {
        return Err(IoError::LimitExceeded {
            what: "source blocks per operation",
            limit: MAX_BLOCKS_PER_REQUEST as u64,
            actual: active_blocks as u64,
        });
    }
    let bands_per_block = match ifd.planar_config {
        PlanarConfig::Chunky => ifd.samples_per_pixel as usize,
        PlanarConfig::Planar => 1,
    };
    let bytes_per_sample = cogzilla_codec::decoded_bytes_per_sample(ifd.sample_type);
    let per_block_bytes = (ifd.tile_width as usize)
        .saturating_mul(ifd.tile_height as usize)
        .saturating_mul(bands_per_block)
        .saturating_mul(bytes_per_sample);
    let total_decoded = active_blocks.saturating_mul(per_block_bytes);
    if total_decoded > MAX_DECODED_BYTES_PER_REQUEST {
        return Err(IoError::LimitExceeded {
            what: "decoded blocks per operation",
            limit: MAX_DECODED_BYTES_PER_REQUEST as u64,
            actual: total_decoded as u64,
        });
    }
    let sidecar = ifd.validity_sidecar(true);
    let mut seen_mask_indices: Option<FxHashSet<usize>> = None;
    let mut total_compressed: u64 = 0;
    for tidx in active_tile_indices {
        let bc = ifd
            .tile_byte_counts
            .get(tidx as usize)
            .copied()
            .unwrap_or(0);
        if bc > MAX_COMPRESSED_TILE_BYTES {
            return Err(IoError::LimitExceeded {
                what: "compressed tile bytes",
                limit: MAX_COMPRESSED_TILE_BYTES as u64,
                actual: bc as u64,
            });
        }
        total_compressed = total_compressed.saturating_add(bc as u64);
        match sidecar {
            ValiditySidecar::Mask(_) => match sidecar.mask_block_plan(ifd, tidx) {
                Some(MaskBlockPlan::SameGrid(SidecarTileRange::Present { len: sbc, .. })) => {
                    let per_plane =
                        ((ifd.tiles_across as usize) * (ifd.tiles_down as usize)).max(1);
                    let mask_idx = (tidx as usize) % per_plane;
                    if seen_mask_indices
                        .get_or_insert_with(FxHashSet::default)
                        .insert(mask_idx)
                    {
                        if sbc > MAX_COMPRESSED_TILE_BYTES {
                            return Err(IoError::LimitExceeded {
                                what: "compressed mask tile bytes",
                                limit: MAX_COMPRESSED_TILE_BYTES as u64,
                                actual: sbc as u64,
                            });
                        }
                        total_compressed = total_compressed.saturating_add(sbc as u64);
                    }
                }
                Some(MaskBlockPlan::Stitched { pieces, .. }) => {
                    let seen = seen_mask_indices.get_or_insert_with(FxHashSet::default);
                    for piece in pieces {
                        if !seen.insert(piece.mask_idx) {
                            continue;
                        }
                        if piece.len > MAX_COMPRESSED_TILE_BYTES {
                            return Err(IoError::LimitExceeded {
                                what: "compressed mask tile bytes",
                                limit: MAX_COMPRESSED_TILE_BYTES as u64,
                                actual: piece.len as u64,
                            });
                        }
                        total_compressed = total_compressed.saturating_add(piece.len as u64);
                    }
                }
                _ => {}
            },
            ValiditySidecar::PlanarAlpha(_) => {
                if let SidecarTileRange::Present { len: sbc, .. } = sidecar.tile_range(ifd, tidx) {
                    if sbc > MAX_COMPRESSED_TILE_BYTES {
                        return Err(IoError::LimitExceeded {
                            what: "compressed alpha tile bytes",
                            limit: MAX_COMPRESSED_TILE_BYTES as u64,
                            actual: sbc as u64,
                        });
                    }
                    total_compressed = total_compressed.saturating_add(sbc as u64);
                }
            }
            ValiditySidecar::None => {}
        }
        if total_compressed > MAX_COMPRESSED_BYTES_PER_REQUEST {
            return Err(IoError::LimitExceeded {
                what: "compressed tiles per operation",
                limit: MAX_COMPRESSED_BYTES_PER_REQUEST,
                actual: total_compressed,
            });
        }
    }
    Ok(())
}

/// Pre-fetched sidecar mask/alpha payload for a single decoded tile (zero-allocation view).
struct SidecarBytes<'a> {
    sparse_transparent: bool,
    mask: Option<&'a [u8]>,
    predecoded_mask: Option<&'a [u8]>,
    alpha: Option<&'a [u8]>,
}

/// Apply an internal 1-bit `mask_ifd` tile and/or planar alpha-plane tile (or sparse-transparent
/// all-nodata shortcut) onto `tile`. Shared by both generic `ByteStore` and native `CogStore` paths.
#[inline]
fn apply_sidecar_bytes_to_tile(
    tile: &mut DecodedTile,
    ifd: &IfdMeta,
    byte_order: cogzilla_tiff::ByteOrder,
    tile_idx: Option<u32>,
    rows: u32,
    sidecar: SidecarBytes<'_>,
) -> Result<(), IoError> {
    if sidecar.sparse_transparent {
        mark_tile_all_nodata(tile);
        return Ok(());
    }
    if let Some(mask) = sidecar.predecoded_mask {
        apply_mask_to_tile(tile, mask);
    } else if let (Some(mask_ifd), Some(mbytes)) = (ifd.mask_ifd.as_deref(), sidecar.mask) {
        let mask_rows = tile_idx
            .map(|tidx| {
                let per_plane = ((ifd.tiles_across as usize) * (ifd.tiles_down as usize)).max(1);
                mask_ifd.block_height((tidx as usize) % per_plane)
            })
            .unwrap_or(mask_ifd.tile_height);
        let mask = decode_mask_tile_rows(mbytes, &mask_ifd.layout, mask_rows)?;
        apply_mask_to_tile(tile, &mask);
    }
    if let Some(abytes) = sidecar.alpha {
        let _ = byte_order;
        let alpha_tile = decode_tile_rows_unmasked(abytes, &ifd.layout, None, rows)?;
        if let Some(ab) = alpha_tile.bands.first() {
            apply_alpha_band_to_tile(tile, ab);
        }
    }
    Ok(())
}

/// Target slot for a coalesced/batched primary + validity-sidecar byte-range request.
#[derive(Clone, Copy)]
pub(super) enum BatchRangeTarget {
    Primary(usize),
    Mask(usize),
    Alpha(usize),
    StitchedMask(usize),
}

/// Sans-I/O batch planner, byte buffer table, and stitched-mask decode cache shared by
/// `fetch_cog_blocks_with_store`, `fetch_remote_joint_sidecars`, and `decode_remote_span_inline`.
pub(super) struct SidecarBatch {
    pub(super) sparse_transparent: Vec<bool>,
    stitched_plans: Vec<Option<(u32, u32, Vec<MaskOverlapPiece>)>>,
    unique_mask_seen: FxHashSet<usize>,
    mask_bytes: Vec<Option<bytes::Bytes>>,
    alpha_bytes: Vec<Option<bytes::Bytes>>,
    unique_mask_bytes: FxHashMap<usize, bytes::Bytes>,
    decoded_mask_cache: FxHashMap<usize, Vec<u8>>,
}

impl SidecarBatch {
    pub(super) fn new(slots: usize) -> Self {
        Self {
            sparse_transparent: vec![false; slots],
            stitched_plans: vec![None; slots],
            unique_mask_seen: FxHashSet::default(),
            mask_bytes: vec![None; slots],
            alpha_bytes: vec![None; slots],
            unique_mask_bytes: FxHashMap::default(),
            decoded_mask_cache: FxHashMap::default(),
        }
    }

    /// Append any required sidecar byte-range requests for `slot` / `tile_idx`.
    /// Returns `true` if the tile is sparse-transparent (all nodata).
    pub(super) fn plan_slot(
        &mut self,
        slot: usize,
        ifd: &IfdMeta,
        sidecar: ValiditySidecar<'_>,
        tile_idx: u32,
        reqs: &mut Vec<TileByteReq>,
        targets: &mut Vec<BatchRangeTarget>,
    ) -> bool {
        match sidecar {
            ValiditySidecar::Mask(_) => match sidecar.mask_block_plan(ifd, tile_idx) {
                Some(MaskBlockPlan::SameGrid(SidecarTileRange::Present { offset, len })) => {
                    targets.push(BatchRangeTarget::Mask(slot));
                    reqs.push(TileByteReq {
                        slot: targets.len() - 1,
                        offset,
                        len,
                    });
                }
                Some(MaskBlockPlan::SameGrid(SidecarTileRange::SparseTransparent))
                | Some(MaskBlockPlan::SparseTransparent) => {
                    self.sparse_transparent[slot] = true;
                    return true;
                }
                Some(MaskBlockPlan::Stitched {
                    dst_width,
                    dst_height,
                    pieces,
                }) => {
                    for piece in &pieces {
                        if self.unique_mask_seen.insert(piece.mask_idx) {
                            targets.push(BatchRangeTarget::StitchedMask(piece.mask_idx));
                            reqs.push(TileByteReq {
                                slot: targets.len() - 1,
                                offset: piece.offset,
                                len: piece.len,
                            });
                        }
                    }
                    self.stitched_plans[slot] = Some((dst_width, dst_height, pieces));
                }
                _ => {}
            },
            ValiditySidecar::PlanarAlpha(_) => match sidecar.tile_range(ifd, tile_idx) {
                SidecarTileRange::Present { offset, len } => {
                    targets.push(BatchRangeTarget::Alpha(slot));
                    reqs.push(TileByteReq {
                        slot: targets.len() - 1,
                        offset,
                        len,
                    });
                }
                SidecarTileRange::SparseTransparent => {
                    self.sparse_transparent[slot] = true;
                    return true;
                }
                SidecarTileRange::NotApplicable => {}
            },
            ValiditySidecar::None => {}
        }
        false
    }

    #[inline]
    pub(super) fn record_target(
        &mut self,
        target: BatchRangeTarget,
        data: bytes::Bytes,
        primary_bytes: Option<&mut [Option<bytes::Bytes>]>,
    ) {
        match target {
            BatchRangeTarget::Primary(i) => {
                if let Some(primary) = primary_bytes {
                    primary[i] = Some(data);
                }
            }
            BatchRangeTarget::Mask(i) => self.mask_bytes[i] = Some(data),
            BatchRangeTarget::Alpha(i) => self.alpha_bytes[i] = Some(data),
            BatchRangeTarget::StitchedMask(mask_idx) => {
                self.unique_mask_bytes.insert(mask_idx, data);
            }
        }
    }

    pub(super) fn apply_to_tile(
        &mut self,
        slot: usize,
        tile: &mut DecodedTile,
        ifd: &IfdMeta,
        byte_order: cogzilla_tiff::ByteOrder,
        tile_idx: Option<u32>,
        rows: u32,
    ) -> Result<(), IoError> {
        let predecoded_mask_buf = if let (Some(mask_ifd), Some((dst_width, dst_height, pieces))) =
            (ifd.mask_ifd.as_deref(), &self.stitched_plans[slot])
        {
            for piece in pieces {
                if let std::collections::hash_map::Entry::Vacant(e) =
                    self.decoded_mask_cache.entry(piece.mask_idx)
                {
                    let Some(raw_m) = self.unique_mask_bytes.get(&piece.mask_idx) else {
                        return Err(IoError::Tiff(TiffError::NeedMoreBytes {
                            required: piece.offset.saturating_add(piece.len as u64),
                            available: 0,
                        }));
                    };
                    let decoded = decode_mask_tile_rows(raw_m, &mask_ifd.layout, piece.mask_rows)?;
                    e.insert(decoded);
                }
            }
            Some(MaskBlockPlan::stitch_from_decoded(
                mask_ifd,
                *dst_width,
                *dst_height,
                pieces,
                |midx| self.decoded_mask_cache.get(&midx).map(Vec::as_slice),
            )?)
        } else {
            None
        };
        apply_sidecar_bytes_to_tile(
            tile,
            ifd,
            byte_order,
            tile_idx,
            rows,
            SidecarBytes {
                sparse_transparent: self.sparse_transparent[slot],
                mask: self.mask_bytes[slot].as_deref(),
                predecoded_mask: predecoded_mask_buf.as_deref(),
                alpha: self.alpha_bytes[slot].as_deref(),
            },
        )
    }
}

/// Resolve the selected validity sidecar (`mask_ifd` or `planar_alpha`) from a local
/// `CogSource` via reusable scratch reads and apply it via [`apply_sidecar_bytes_to_tile`].
///
/// `decoded_mask_cache` memoizes decoded mismatched-grid mask blocks by `mask_idx` across all
/// tiles in a batch so a single-strip or coarse-tiled mask is read and decoded at most once.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_local_sidecar_to_tile(
    tile: &mut DecodedTile,
    cog_src: &CogSource,
    ifd: &IfdMeta,
    byte_order: cogzilla_tiff::ByteOrder,
    tile_idx: u32,
    rows: u32,
    _alpha_plane: Option<usize>,
    decoded_mask_cache: &mut FxHashMap<usize, Vec<u8>>,
) -> Result<(), IoError> {
    let sidecar = ifd.validity_sidecar(true);
    match sidecar {
        ValiditySidecar::Mask(mask_ifd) => match sidecar.mask_block_plan(ifd, tile_idx) {
            Some(MaskBlockPlan::SameGrid(SidecarTileRange::Present {
                offset: moff,
                len: mlen,
            })) => with_local_block_bytes(cog_src, moff, mlen, |mbytes| {
                apply_sidecar_bytes_to_tile(
                    tile,
                    ifd,
                    byte_order,
                    Some(tile_idx),
                    rows,
                    SidecarBytes {
                        sparse_transparent: false,
                        mask: Some(mbytes),
                        predecoded_mask: None,
                        alpha: None,
                    },
                )
            }),
            Some(MaskBlockPlan::SameGrid(SidecarTileRange::SparseTransparent))
            | Some(MaskBlockPlan::SparseTransparent) => apply_sidecar_bytes_to_tile(
                tile,
                ifd,
                byte_order,
                Some(tile_idx),
                rows,
                SidecarBytes {
                    sparse_transparent: true,
                    mask: None,
                    predecoded_mask: None,
                    alpha: None,
                },
            ),
            Some(MaskBlockPlan::Stitched {
                dst_width,
                dst_height,
                pieces,
            }) => {
                for piece in &pieces {
                    if let std::collections::hash_map::Entry::Vacant(e) =
                        decoded_mask_cache.entry(piece.mask_idx)
                    {
                        let decoded =
                            with_local_block_bytes(cog_src, piece.offset, piece.len, |mbytes| {
                                Ok(decode_mask_tile_rows(
                                    mbytes,
                                    &mask_ifd.layout,
                                    piece.mask_rows,
                                )?)
                            })?;
                        e.insert(decoded);
                    }
                }
                let stitched = MaskBlockPlan::stitch_from_decoded(
                    mask_ifd,
                    dst_width,
                    dst_height,
                    &pieces,
                    |midx| decoded_mask_cache.get(&midx).map(Vec::as_slice),
                )?;
                apply_sidecar_bytes_to_tile(
                    tile,
                    ifd,
                    byte_order,
                    Some(tile_idx),
                    rows,
                    SidecarBytes {
                        sparse_transparent: false,
                        mask: None,
                        predecoded_mask: Some(&stitched),
                        alpha: None,
                    },
                )
            }
            _ => Ok(()),
        },
        ValiditySidecar::PlanarAlpha(_) => match sidecar.tile_range(ifd, tile_idx) {
            SidecarTileRange::Present {
                offset: aoff,
                len: alen,
            } => with_local_block_bytes(cog_src, aoff, alen, |abytes| {
                apply_sidecar_bytes_to_tile(
                    tile,
                    ifd,
                    byte_order,
                    Some(tile_idx),
                    rows,
                    SidecarBytes {
                        sparse_transparent: false,
                        mask: None,
                        predecoded_mask: None,
                        alpha: Some(abytes),
                    },
                )
            }),
            SidecarTileRange::SparseTransparent => apply_sidecar_bytes_to_tile(
                tile,
                ifd,
                byte_order,
                Some(tile_idx),
                rows,
                SidecarBytes {
                    sparse_transparent: true,
                    mask: None,
                    predecoded_mask: None,
                    alpha: None,
                },
            ),
            SidecarTileRange::NotApplicable => Ok(()),
        },
        ValiditySidecar::None => Ok(()),
    }
}

/// Construct a synthetic uniform tile for `ifd` (`fill = Some(v)` for sparse unwritten-tile fill,
/// or `fill = None` for an all-nodata / sparse-transparent tile) matching all 6 `BandData` types.
pub(super) fn synthetic_tile_for_ifd(
    ifd: &IfdMeta,
    actual_rows: u32,
    fill: Option<f64>,
) -> DecodedTile {
    synthetic_tile_for_ifd_scalar(
        ifd,
        actual_rows,
        fill.map(cogzilla_raster::ScalarValue::F64),
    )
}

/// Exact-scalar variant of [`synthetic_tile_for_ifd`] preserving 64-bit integer fills above `2^53`
/// without rounding through `f64` (#3353).
pub(super) fn synthetic_tile_for_ifd_scalar(
    ifd: &IfdMeta,
    actual_rows: u32,
    fill: Option<cogzilla_raster::ScalarValue>,
) -> DecodedTile {
    let fill_f64 = fill.map(cogzilla_raster::ScalarValue::as_f64);
    let bands = match ifd.planar_config {
        PlanarConfig::Chunky => ifd.samples_per_pixel.max(1) as usize,
        _ => 1,
    };
    let px = (ifd.tile_width as usize) * (actual_rows as usize);
    let wide = ifd.sample_type.needs_f64();
    let complex = ifd.sample_type.is_complex();
    let stats = match fill_f64 {
        Some(v) => cogzilla_codec::BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: v.abs() as f32,
            max: v.abs() as f32,
        },
        None => cogzilla_codec::BlockStats::ALL_NODATA,
    };
    let band = || cogzilla_codec::DecodedBand {
        data: if complex && wide {
            let (re_v, im_v) = fill_f64.map_or((f64::NAN, f64::NAN), |v| (v, 0.0));
            BandData::ComplexF64 {
                re: vec![re_v; px].into_boxed_slice(),
                im: vec![im_v; px].into_boxed_slice(),
            }
        } else if complex {
            let (re_v, im_v) = fill_f64.map_or((f32::NAN, f32::NAN), |v| (v as f32, 0.0));
            BandData::ComplexF32 {
                re: cogzilla_codec::AlignedF32Slab::filled(px, re_v),
                im: cogzilla_codec::AlignedF32Slab::filled(px, im_v),
            }
        } else if ifd.sample_type == cogzilla_raster::SampleType::Int64 {
            let v = match fill {
                Some(cogzilla_raster::ScalarValue::I64(i)) => i,
                Some(cogzilla_raster::ScalarValue::U64(u)) => u as i64,
                Some(cogzilla_raster::ScalarValue::F64(f)) => f as i64,
                None => 0,
            };
            BandData::I64 {
                data: vec![v; px].into_boxed_slice(),
                nodata: None,
                valid: fill.is_none().then(|| vec![0u8; px].into_boxed_slice()),
            }
        } else if ifd.sample_type == cogzilla_raster::SampleType::Uint64 {
            let v = match fill {
                Some(cogzilla_raster::ScalarValue::U64(u)) => u,
                Some(cogzilla_raster::ScalarValue::I64(i)) => i as u64,
                Some(cogzilla_raster::ScalarValue::F64(f)) => f as u64,
                None => 0,
            };
            BandData::U64 {
                data: vec![v; px].into_boxed_slice(),
                nodata: None,
                valid: fill.is_none().then(|| vec![0u8; px].into_boxed_slice()),
            }
        } else if wide {
            BandData::F64(vec![fill_f64.unwrap_or(f64::NAN); px].into_boxed_slice())
        } else {
            BandData::F32(cogzilla_codec::AlignedF32Slab::filled(
                px,
                fill_f64.map_or(f32::NAN, |v| v as f32),
            ))
        },
        width: ifd.tile_width,
        height: actual_rows,
        stats,
    };
    DecodedTile {
        bands: (0..bands).map(|_| band()).collect(),
    }
}

/// Target-agnostic COG block fetch & decode over any [`ByteStore`], using L1
/// [`SingleflightBlockCache`], optional L2 [`crate::cache::RawBlockCache`], sparse fill tiles,
/// internal `mask_ifd`, and `planar_alpha_plane` sidecar ranges via [`ByteStore::get_ranges`].
pub async fn fetch_cog_blocks_with_store<S: ByteStore, const APPLY_MASK: bool>(
    store: &S,
    cache: &Arc<SingleflightBlockCache>,
    raw_cache: Option<&Arc<crate::cache::RawBlockCache>>,
    cog: &OpenedCog,
    ifd_idx: usize,
    tile_indices: &[u32],
    max_concurrency: usize,
) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
    let Some(ifd) = cog.index.ifds.get(ifd_idx) else {
        return Err(IoError::Tiff(TiffError::Corrupt("IFD index out of range")));
    };
    validate_block_request_caps(ifd, tile_indices.iter().copied())?;
    let mut results: Vec<Option<Arc<DecodedTile>>> = vec![None; tile_indices.len()];
    let mut owned: Vec<(usize, Option<InFlightGuard>, u64, u32)> = Vec::new();
    let mut waiting: Vec<(usize, BlockKey, Arc<crate::cache::InFlightBlock>)> = Vec::new();

    for (slot, &tile_idx) in tile_indices.iter().enumerate() {
        let idx = tile_idx as usize;
        if idx >= ifd.tile_offsets.len() || idx >= ifd.tile_byte_counts.len() {
            continue;
        }
        let offset = ifd.tile_offsets[idx];
        let count = ifd.tile_byte_counts[idx];
        if count == 0 {
            results[slot] = sparse_tile_for_cog(cache, cog, ifd_idx);
            continue;
        }
        if !APPLY_MASK {
            owned.push((slot, None, offset, count));
            continue;
        }
        let key = BlockKey {
            dataset_id: cog.id,
            ifd_idx,
            tile_idx,
        };
        match cache.acquire_for_source(key, cog.source_id) {
            LookupResult::Hit(hit) => {
                results[slot] = Some(hit);
            }
            LookupResult::Owner(flight) => {
                owned.push((
                    slot,
                    Some(cache.guard_for_source(key, cog.source_id, flight)),
                    offset,
                    count,
                ));
            }
            LookupResult::Wait(flight) => {
                waiting.push((slot, key, flight));
            }
        }
    }

    if !owned.is_empty() {
        let sidecar = ifd.validity_sidecar(APPLY_MASK);
        let decoded_block_bytes = decoded_block_bytes(ifd);

        let mut primary_bytes: Vec<Option<bytes::Bytes>> = vec![None; owned.len()];
        let mut reqs: Vec<TileByteReq> = Vec::new();
        let mut req_targets: Vec<BatchRangeTarget> = Vec::new();
        let mut sidecars = SidecarBatch::new(owned.len());

        let raw_fetch = raw_cache.map(|rc| rc.begin_fetch(cog.source_id));
        let mut from_raw_cache = vec![false; owned.len()];
        for (oi, &(slot, _, offset, count)) in owned.iter().enumerate() {
            let tile_idx = tile_indices[slot];
            if sidecars.plan_slot(oi, ifd, sidecar, tile_idx, &mut reqs, &mut req_targets) {
                continue;
            }
            let bkey = BlockKey {
                dataset_id: cog.source_id,
                ifd_idx,
                tile_idx,
            };
            if let Some(rc) = raw_cache
                && let Some(hit) = rc.get(&bkey)
            {
                primary_bytes[oi] = Some(hit);
                from_raw_cache[oi] = true;
            } else {
                req_targets.push(BatchRangeTarget::Primary(oi));
                reqs.push(TileByteReq {
                    slot: req_targets.len() - 1,
                    offset,
                    len: count,
                });
            }
        }

        if !reqs.is_empty() {
            match store
                .get_ranges_validated(&cog.uri, &reqs, max_concurrency, cog.remote_validator())
                .await
            {
                Ok(fetched) => {
                    for (ri, bytes) in fetched.into_iter().enumerate() {
                        sidecars.record_target(req_targets[ri], bytes, Some(&mut primary_bytes));
                    }
                }
                Err(err) => {
                    let shared = Arc::new(err);
                    for (_, guard, _, _) in owned {
                        if let Some(g) = guard {
                            g.fail(shared.clone());
                        }
                    }
                    return Err(IoError::Shared(shared));
                }
            }
        }

        for (oi, (slot, guard, _, _)) in owned.into_iter().enumerate() {
            let tile_idx = tile_indices[slot];
            let actual_rows = ifd.block_height(tile_idx);

            if sidecars.sparse_transparent[oi] {
                let arc = Arc::new(synthetic_tile_for_ifd(ifd, actual_rows, None));
                if let Some(g) = guard {
                    g.complete(arc.clone());
                }
                results[slot] = Some(arc);
                continue;
            }

            let Some(raw) = primary_bytes[oi].take() else {
                continue;
            };

            let decoded_res = decode_tile_rows_for_mode::<APPLY_MASK>(
                &raw,
                ifd,
                cog.index.byte_order,
                cog_tile_nodata(&cog.index),
                Some(tile_idx),
                actual_rows,
            )
            .map_err(IoError::Codec)
            .and_then(|mut tile| {
                sidecars.apply_to_tile(
                    oi,
                    &mut tile,
                    ifd,
                    cog.index.byte_order,
                    Some(tile_idx),
                    actual_rows,
                )?;
                Ok(tile)
            });

            let arc = finish_block_guard(guard, decoded_res)?;
            if !from_raw_cache[oi]
                && let (Some(rc), Some(fetch)) = (raw_cache, &raw_fetch)
            {
                let bkey = BlockKey {
                    dataset_id: cog.source_id,
                    ifd_idx,
                    tile_idx,
                };
                rc.put_if_current(fetch, bkey, raw, decoded_block_bytes);
            }
            results[slot] = Some(arc);
        }
    }

    for (slot, key, flight) in waiting {
        results[slot] = wait_for_block(cache, key, flight, &cog.uri, || async {
            let retry = Box::pin(fetch_cog_blocks_with_store::<S, APPLY_MASK>(
                store,
                cache,
                raw_cache,
                cog,
                ifd_idx,
                &[key.tile_idx],
                1,
            ))
            .await?;
            Ok(retry.into_iter().next().flatten())
        })
        .await?;
    }

    Ok(results)
}

pub(super) async fn wait_for_block<Fut>(
    cache: &SingleflightBlockCache,
    key: BlockKey,
    mut flight: Arc<crate::cache::InFlightBlock>,
    #[cfg_attr(
        not(all(feature = "native-io", not(target_arch = "wasm32"))),
        allow(unused_variables)
    )]
    uri: &str,
    on_absent: impl FnOnce() -> Fut,
) -> Result<Option<Arc<DecodedTile>>, IoError>
where
    Fut: std::future::Future<Output = Result<Option<Arc<DecodedTile>>, IoError>>,
{
    loop {
        if let Some(outcome) = cache
            .wait_flight(&key, &flight, || {
                #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                {
                    crate::allowlist::is_remote_uri(uri)
                        .then(crate::upstream_wait::track_upstream_wait)
                }
            })
            .await
        {
            return outcome.map(Some).map_err(IoError::Shared);
        }
        match cache.peek_state(&key) {
            Some(Ok(hit)) => {
                if let Some(Err(err)) = flight.take_outcome() {
                    return Err(IoError::Shared(err));
                }
                return Ok(Some(hit));
            }
            Some(Err(live_flight)) => {
                if let Some(outcome) = flight.take_outcome() {
                    return outcome.map(Some).map_err(IoError::Shared);
                }
                flight = live_flight;
            }
            None => {
                if let Some(outcome) = flight.take_outcome() {
                    return outcome.map(Some).map_err(IoError::Shared);
                }
                return on_absent().await;
            }
        }
    }
}
