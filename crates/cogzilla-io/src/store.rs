#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::collections::HashMap;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::path::Path;
use std::sync::Arc;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::time::Duration;

use cogzilla_codec::{
    BandData, DecodedTile, TileNodata, apply_alpha_band_to_tile, apply_mask_to_tile,
    decode_mask_tile_rows, decode_tile_rows_exact_unmasked as decode_tile_rows_unmasked,
    decode_tile_rows_unmasked_with_nodata, decode_tile_rows_with_nodata,
};

#[inline]
fn cog_tile_nodata(index: &CogIndex) -> TileNodata {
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
fn decode_tile_rows_for_mode<const APPLY_MASK: bool>(
    compressed: &[u8],
    ifd: &IfdMeta,
    _byte_order: cogzilla_tiff::ByteOrder,
    nodata: TileNodata,
    tile_idx: Option<u32>,
    actual_rows: u32,
) -> Result<DecodedTile, cogzilla_codec::CodecError> {
    // Never apply GDAL_NODATA when reading a planar ExtraSamples alpha plane directly
    // (e.g. GDAL_NODATA=255 must keep opaque alpha=255 valid, matching TiffBlock).
    let effective_nodata =
        if let (Some(tidx), Some(alpha_plane)) = (tile_idx, ifd.planar_alpha_plane()) {
            let per_plane = ((ifd.tiles_across as usize) * (ifd.tiles_down as usize)).max(1);
            if (tidx as usize) / per_plane == alpha_plane {
                TileNodata::default()
            } else {
                nodata
            }
        } else {
            nodata
        };
    if !APPLY_MASK {
        return decode_tile_rows_unmasked_with_nodata(
            compressed,
            &ifd.layout,
            effective_nodata,
            actual_rows,
        );
    }
    // When an internal transparency mask IFD governs validity, suppress chunky alpha masking
    // during tile decode (while preserving intrinsic LERC validity) so the internal mask has
    // exclusive precedence over conflicting alpha.
    let has_authoritative_mask = matches!(ifd.validity_sidecar(true), ValiditySidecar::Mask(_));
    if has_authoritative_mask && !ifd.layout.extra_samples.is_empty() {
        cogzilla_codec::decode_tile_rows_ignoring_alpha_with_nodata(
            compressed,
            &ifd.layout,
            effective_nodata,
            actual_rows,
        )
    } else {
        decode_tile_rows_with_nodata(compressed, &ifd.layout, effective_nodata, actual_rows)
    }
}
#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_tiff::parse_cog;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_tiff::parse_cog_sparse;
use cogzilla_tiff::{
    CogIndex, IfdMeta, MaskBlockPlan, MaskOverlapPiece, PlanarConfig, SidecarTileRange,
    SparseParseResult, TiffError, ValiditySidecar, parse_cog_sparse_batch,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use dashmap::DashMap;

fn mark_tile_all_nodata(tile: &mut DecodedTile) {
    for b in &mut tile.bands {
        match b.data {
            BandData::F64(ref mut s) => s.fill(f64::NAN),
            BandData::I64 { ref data, ref mut valid, .. } => {
                *valid = Some(vec![0u8; data.len()].into_boxed_slice());
            }
            BandData::U64 { ref data, ref mut valid, .. } => {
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
fn clone_for_decode(ifd: &IfdMeta) -> IfdMeta {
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

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::backend::{CogSource, IoMetrics, coalesce_ranges};
use crate::backend::{IoError, TileByteReq};
use crate::byte_store::ByteStore;
use crate::cache::{BlockKey, InFlightGuard, LookupResult, SingleflightBlockCache};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::disk_cache::DiskBlockCache;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::limiter::{AimdLimiter, OriginLimiterPool, upstream_origin_key};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::s3::S3Config;

const INITIAL_HEADER_FETCH_BYTES: u64 = 128 * 1024;
/// Maximum cumulative bytes fetched during incremental TIFF header/IFD discovery
/// (`open_cog_with_store` and `CogStore` remote open).
pub const MAX_HEADER_DISCOVERY_BYTES: u64 = 32 * 1024 * 1024;
/// Maximum incremental range-fetch iterations permitted during TIFF header/IFD discovery
/// (`open_cog_with_store` and `CogStore` remote open).
pub const MAX_HEADER_DISCOVERY_ITERS: u32 = 64;
/// Per-request source block and byte caps enforced by both `CogStore` and generic `ByteStore`
/// pipelines so a hostile overview-less TIFF cannot force unbounded block decodes or transfers.
use crate::byte_store::MAX_BLOCKS_PER_REQUEST;
const MAX_DECODED_BYTES_PER_REQUEST: usize = 256 * 1024 * 1024;
const MAX_COMPRESSED_TILE_BYTES: u32 = 64 * 1024 * 1024;
const MAX_COMPRESSED_BYTES_PER_REQUEST: u64 = 256 * 1024 * 1024;

#[inline]
fn validate_block_request_caps(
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
    let mut seen_mask_indices: Option<std::collections::HashSet<usize>> = None;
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
                        .get_or_insert_with(std::collections::HashSet::new)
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
                    let seen = seen_mask_indices.get_or_insert_with(std::collections::HashSet::new);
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

/// Resolve the selected validity sidecar (`mask_ifd` or `planar_alpha`) from a local mmap
/// `CogSource` and apply it via [`apply_sidecar_bytes_to_tile`].
///
/// `decoded_mask_cache` memoizes decoded mismatched-grid mask blocks by `mask_idx` across all
/// tiles in a batch so a single-strip or coarse-tiled mask is read and decoded at most once.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_local_sidecar_to_tile(
    tile: &mut DecodedTile,
    cog_src: &CogSource,
    ifd: &IfdMeta,
    byte_order: cogzilla_tiff::ByteOrder,
    tile_idx: u32,
    rows: u32,
    _alpha_plane: Option<usize>,
    decoded_mask_cache: &mut HashMap<usize, Vec<u8>>,
) -> Result<(), IoError> {
    let mut sparse_transparent = false;
    let mut mask_buf: Option<Vec<u8>> = None;
    let mut predecoded_mask_buf: Option<Vec<u8>> = None;
    let mut alpha_buf: Option<Vec<u8>> = None;
    let sidecar = ifd.validity_sidecar(true);
    match sidecar {
        ValiditySidecar::Mask(mask_ifd) => match sidecar.mask_block_plan(ifd, tile_idx) {
            Some(MaskBlockPlan::SameGrid(SidecarTileRange::Present {
                offset: moff,
                len: mlen,
            })) => {
                let Some(mbytes) = cog_src.read_local_exact(moff, mlen)? else {
                    return Err(IoError::Tiff(TiffError::NeedMoreBytes {
                        required: moff.saturating_add(mlen as u64),
                        available: 0,
                    }));
                };
                mask_buf = Some(mbytes);
            }
            Some(MaskBlockPlan::SameGrid(SidecarTileRange::SparseTransparent))
            | Some(MaskBlockPlan::SparseTransparent) => {
                sparse_transparent = true;
            }
            Some(MaskBlockPlan::Stitched {
                dst_width,
                dst_height,
                pieces,
            }) => {
                for piece in &pieces {
                    if let std::collections::hash_map::Entry::Vacant(e) =
                        decoded_mask_cache.entry(piece.mask_idx)
                    {
                        let Some(mbytes) = cog_src.read_local_exact(piece.offset, piece.len)?
                        else {
                            return Err(IoError::Tiff(TiffError::NeedMoreBytes {
                                required: piece.offset.saturating_add(piece.len as u64),
                                available: 0,
                            }));
                        };
                        let decoded =
                            decode_mask_tile_rows(&mbytes, &mask_ifd.layout, piece.mask_rows)?;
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
                predecoded_mask_buf = Some(stitched);
            }
            _ => {}
        },
        ValiditySidecar::PlanarAlpha(_) => match sidecar.tile_range(ifd, tile_idx) {
            SidecarTileRange::Present {
                offset: aoff,
                len: alen,
            } => {
                let Some(abytes) = cog_src.read_local_exact(aoff, alen)? else {
                    return Err(IoError::Tiff(TiffError::NeedMoreBytes {
                        required: aoff.saturating_add(alen as u64),
                        available: 0,
                    }));
                };
                alpha_buf = Some(abytes);
            }
            SidecarTileRange::SparseTransparent => {
                sparse_transparent = true;
            }
            SidecarTileRange::NotApplicable => {}
        },
        ValiditySidecar::None => {}
    }
    apply_sidecar_bytes_to_tile(
        tile,
        ifd,
        byte_order,
        Some(tile_idx),
        rows,
        SidecarBytes {
            sparse_transparent,
            mask: mask_buf.as_deref(),
            predecoded_mask: predecoded_mask_buf.as_deref(),
            alpha: alpha_buf.as_deref(),
        },
    )
}
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub const RANGE_GAP_KB_ENV: &str = "COGZILLA_RANGE_GAP_KB";
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub const DEFAULT_RANGE_GAP_KB: u64 = 32;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub const MAX_RANGE_GAP_KB: u64 = 1024;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const MAX_COALESCED_SPAN: u64 = 4 * 1024 * 1024;

/// Parse `COGZILLA_RANGE_GAP_KB` from an arbitrary lookup function into bytes (clamped to
/// `0..=MAX_RANGE_GAP_KB` KiB), warning and falling back to [`DEFAULT_RANGE_GAP_KB`] on
/// unparseable non-empty values.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub fn range_gap_threshold_bytes_from_lookup(get: &dyn Fn(&str) -> Option<String>) -> u64 {
    let kb = match get(RANGE_GAP_KB_ENV) {
        Some(raw) if !raw.trim().is_empty() => match raw.trim().parse::<u64>() {
            Ok(v) => v,
            Err(_) => {
                eprintln!(
                    "cogzilla-io: warning: {RANGE_GAP_KB_ENV}={raw:?} ignored (expected non-negative integer; using default {DEFAULT_RANGE_GAP_KB})"
                );
                DEFAULT_RANGE_GAP_KB
            }
        },
        _ => DEFAULT_RANGE_GAP_KB,
    };
    kb.min(MAX_RANGE_GAP_KB).saturating_mul(1024)
}

/// Process-wide range coalescing gap threshold in bytes, parsed once from `COGZILLA_RANGE_GAP_KB`.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub fn range_gap_threshold_bytes() -> u64 {
    static THRESHOLD: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *THRESHOLD.get_or_init(|| range_gap_threshold_bytes_from_lookup(&|k| std::env::var(k).ok()))
}

/// Lazily-initialized physical byte-offset index for a single IFD's tile/strip table.
///
/// Built on the first coalesced span that actually bridges a gap, so single-block opens and
/// non-gapped reads pay zero construction cost.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) enum PhysicalBlockIndex {
    /// Non-empty blocks are already monotone non-decreasing by physical offset in tile-index
    /// order (standard GDAL COG layout): binary-search `tile_offsets` directly with zero extra RAM.
    Monotone,
    /// Non-monotone (shuffled or sparse-with-zero-offsets) layout: sorted permutation of
    /// non-empty tile indices ordered by `(tile_offsets[id], id)`. At 65,536 blocks this is
    /// only 256 KiB (`Box<[u32]>`).
    Sorted(Box<[u32]>),
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl PhysicalBlockIndex {
    pub(crate) fn build(offsets: &[u64], counts: &[u32]) -> Self {
        let n = offsets.len().min(counts.len());
        let mut monotone = true;
        let mut prev = 0u64;
        for (i, &off) in offsets[..n].iter().enumerate() {
            if i > 0 && off < prev {
                monotone = false;
                break;
            }
            prev = off;
        }
        if monotone {
            return Self::Monotone;
        }
        let mut perm: Vec<u32> = (0..n)
            .filter(|&i| counts[i] > 0)
            .map(|i| i as u32)
            .collect();
        perm.sort_unstable_by_key(|&id| (offsets[id as usize], id));
        Self::Sorted(perm.into_boxed_slice())
    }
}

/// Borrowed IFD and cache context for [`stash_gap_blocks_indexed`].
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) struct GapStashContext<'a> {
    pub raw_cache: &'a crate::cache::RawBlockCache,
    pub dataset_id: u64,
    pub ifd_idx: u16,
    pub decoded_block_bytes: usize,
    pub tile_offsets: &'a [u64],
    pub tile_byte_counts: &'a [u32],
    pub phys_index: &'a PhysicalBlockIndex,
}

/// Opportunistically stash complete unrequested IFD blocks that fell inside a coalesced
/// remote byte span `[span.start, span.end)` into `RawBlockCache` (L2) in `O(log N + K + M)`.
///
/// - Computes gaps from the **union** of demanded intervals in `span.items` (sorted by offset).
/// - Uses `PhysicalBlockIndex` (`Monotone` binary search or `Sorted` permutation) with NO
///   16,384-block cutoff, capped per span (`MAX_STASH_BLOCKS_PER_SPAN` / `MAX_STASH_BYTES_PER_SPAN`).
/// - Runs non-touching `raw_cache.would_admit` BEFORE copying compressed bytes, and tight-copies
///   admitted blocks so a 4 KiB L2 entry never pins a multi-MiB span buffer.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub(crate) fn stash_gap_blocks_indexed(
    ctx: &GapStashContext<'_>,
    span: &crate::backend::CoalescedSpan,
    data: &bytes::Bytes,
) -> usize {
    const MAX_STASH_BLOCKS_PER_SPAN: usize = 64;
    const MAX_STASH_BYTES_PER_SPAN: usize = 2 * 1024 * 1024;

    if !ctx.raw_cache.is_enabled() || span.items.len() < 2 {
        return 0;
    }

    // Compute union of demanded byte intervals (`span.items` is sorted by `offset` from `coalesce_ranges`).
    let mut covered_bytes = 0u64;
    let mut cur_start = span.items[0].offset;
    let mut cur_end = cur_start.saturating_add(span.items[0].len as u64);
    for item in &span.items[1..] {
        let s = item.offset;
        let e = s.saturating_add(item.len as u64);
        if s <= cur_end {
            cur_end = cur_end.max(e);
        } else {
            covered_bytes = covered_bytes.saturating_add(cur_end.saturating_sub(cur_start));
            cur_start = s;
            cur_end = e;
        }
    }
    covered_bytes = covered_bytes.saturating_add(cur_end.saturating_sub(cur_start));
    if span.end.saturating_sub(span.start) <= covered_bytes {
        return 0;
    }

    let n_blocks = ctx.tile_offsets.len().min(ctx.tile_byte_counts.len());
    if n_blocks == 0 {
        return 0;
    }

    let mut req_i = 0usize;
    let mut stashed_blocks = 0usize;
    let mut stashed_bytes = 0usize;

    let mut try_stash = |tidx: usize| -> bool {
        let off = ctx.tile_offsets[tidx];
        let len = ctx.tile_byte_counts[tidx];
        if len == 0 {
            return true;
        }
        let Some(end) = off.checked_add(len as u64) else {
            return true;
        };
        if end > span.end {
            return true;
        }
        // Advance sorted demand cursor in amortized O(M).
        while req_i < span.items.len() && span.items[req_i].offset < off {
            req_i += 1;
        }
        let mut j = req_i;
        while j < span.items.len() && span.items[j].offset == off {
            if span.items[j].len == len {
                return true;
            }
            j += 1;
        }
        let rel_start = (off - span.start) as usize;
        let rel_end = rel_start.saturating_add(len as usize);
        if rel_end > data.len() {
            return true;
        }
        let bkey = BlockKey {
            dataset_id: ctx.dataset_id,
            ifd_idx: ctx.ifd_idx,
            tile_idx: tidx as u32,
        };
        if !ctx
            .raw_cache
            .would_admit(&bkey, len as usize, ctx.decoded_block_bytes)
        {
            return true;
        }
        // Tight copy so we never pin the entire coalesced span buffer in L2.
        ctx.raw_cache.put(
            bkey,
            bytes::Bytes::copy_from_slice(&data[rel_start..rel_end]),
            ctx.decoded_block_bytes,
        );
        stashed_blocks += 1;
        stashed_bytes = stashed_bytes.saturating_add(len as usize);
        stashed_blocks < MAX_STASH_BLOCKS_PER_SPAN && stashed_bytes < MAX_STASH_BYTES_PER_SPAN
    };

    match ctx.phys_index {
        PhysicalBlockIndex::Monotone => {
            let start_pos = ctx.tile_offsets[..n_blocks].partition_point(|&o| o < span.start);
            for tidx in start_pos..n_blocks {
                if ctx.tile_offsets[tidx] >= span.end {
                    break;
                }
                if !try_stash(tidx) {
                    break;
                }
            }
        }
        PhysicalBlockIndex::Sorted(perm) => {
            let start_pos = perm.partition_point(|&id| ctx.tile_offsets[id as usize] < span.start);
            for &id in &perm[start_pos..] {
                let tidx = id as usize;
                if ctx.tile_offsets[tidx] >= span.end {
                    break;
                }
                if !try_stash(tidx) {
                    break;
                }
            }
        }
    }

    stashed_blocks
}
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const DEFAULT_MAX_OPEN_URIS: usize = 4096;
/// Default remote cache revalidation TTL in seconds (`COGZILLA_CACHE_TTL_SECS`).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const DEFAULT_REMOTE_CACHE_TTL_SECS: u64 = 5;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), unix))]
fn file_inode(meta: &std::fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    meta.ino()
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32"), not(unix)))]
fn file_inode(_meta: &std::fs::Metadata) -> u64 {
    0
}

/// Source freshness metadata used to detect overwritten/deleted local files and replaced remote
/// objects (`ETag` / `Last-Modified` / bounded TTL).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Debug)]
pub enum SourceFreshness {
    Local {
        path: std::path::PathBuf,
        len: u64,
        mtime: Option<std::time::SystemTime>,
        inode: u64,
    },
    /// Remote HTTP or cloud (`s3://`, `gs://`, `az://`, `abfs(s)://`) object store:
    /// carries the object's `ETag` / `Last-Modified` validator for `If-Match` range reads,
    /// TTL-bounded conditional revalidation, and validator-scoped disk-cache keys.
    Remote {
        store_id: u64,
        validator: crate::backend::RemoteValidator,
        opened_at: std::time::Instant,
        last_checked_ms: AtomicU64,
        /// Serializes TTL-expired conditional revalidation so N concurrent requests don't fire N
        /// simultaneous `Range: bytes=0-0` GETs when the TTL ticks over.
        revalidate_lock: tokio::sync::Mutex<()>,
    },
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl SourceFreshness {
    /// Independent copy of these validators (fresh atomics and lock) for a derived view.
    fn snapshot(&self) -> Self {
        match self {
            SourceFreshness::Local { path, len, mtime, inode } => SourceFreshness::Local {
                path: path.clone(),
                len: *len,
                mtime: *mtime,
                inode: *inode,
            },
            SourceFreshness::Remote { store_id, validator, opened_at, last_checked_ms, .. } => SourceFreshness::Remote {
                store_id: *store_id,
                validator: validator.clone(),
                opened_at: *opened_at,
                last_checked_ms: AtomicU64::new(last_checked_ms.load(Ordering::Relaxed)),
                revalidate_lock: tokio::sync::Mutex::new(()),
            },
        }
    }
}

#[derive(Debug)]
pub struct CoarseBlockSample {
    pub ifd_idx: usize,
    pub tile_coords: Vec<(u32, u32)>,
    pub planar: bool,
    pub planes: Vec<u16>,
    pub tiles: Vec<Option<Arc<DecodedTile>>>,
}

impl CoarseBlockSample {
    /// Look up the decoded band for `(coord_pos, band_1based)`.
    pub fn band_at(&self, coord_pos: usize, band_1based: u16) -> Option<&cogzilla_codec::DecodedBand> {
        let per_plane = self.tile_coords.len();
        if coord_pos >= per_plane || band_1based == 0 {
            return None;
        }
        if self.planar {
            let plane = band_1based - 1;
            let p_idx = self.planes.iter().position(|&p| p == plane)?;
            let tile = self.tiles.get(p_idx * per_plane + coord_pos)?.as_ref()?;
            tile.bands.first()
        } else {
            let tile = self.tiles.get(coord_pos)?.as_ref()?;
            tile.bands.get(usize::from(band_1based - 1))
        }
    }
}

/// Choose at most `max_tiles` evenly spaced `(tx, ty)` coordinates across a `(tiles_across x tiles_down)` grid.
pub fn pick_strided_coords(tiles_across: u32, tiles_down: u32, max_tiles: usize) -> Vec<(u32, u32)> {
    if tiles_across == 0 || tiles_down == 0 || max_tiles == 0 {
        return Vec::new();
    }
    let total = (tiles_across as usize).saturating_mul(tiles_down as usize);
    if total <= max_tiles {
        let mut out = Vec::with_capacity(total);
        for ty in 0..tiles_down {
            for tx in 0..tiles_across {
                out.push((tx, ty));
            }
        }
        return out;
    }
    let pick_axis = |len: u32, count: usize| -> Vec<u32> {
        if count <= 1 {
            return vec![len / 2];
        }
        let max_idx = (len - 1) as usize;
        (0..count).map(|i| ((i * max_idx) / (count - 1)) as u32).collect()
    };
    let ratio = (tiles_across as f64) / (tiles_down as f64);
    let mut ny = ((max_tiles as f64 / ratio).sqrt().round() as usize)
        .clamp(1, (tiles_down as usize).min(max_tiles));
    let mut nx = (max_tiles / ny).clamp(1, tiles_across as usize);
    if nx * ny < max_tiles && (nx as u32) < tiles_across {
        nx = (max_tiles / ny).clamp(1, tiles_across as usize);
    }
    if nx * ny < max_tiles && (ny as u32) < tiles_down {
        ny = (max_tiles / nx).clamp(1, tiles_down as usize);
    }
    let xs = pick_axis(tiles_across, nx);
    let ys = pick_axis(tiles_down, ny);
    let mut out = Vec::with_capacity(xs.len() * ys.len());
    for &ty in &ys {
        for &tx in &xs {
            out.push((tx, ty));
        }
    }
    out
}

static NEXT_DATASET_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Allocate an [`OpenedCog::id`] that is unique in this process.
///
/// Block caches and GPU slab caches key on the id alone and can be shared between stores and
/// contexts (a GPU backend shared by several `TilerContext`s, for example), so every opener
/// must draw from this one counter.
#[inline]
pub fn next_dataset_id() -> u64 {
    NEXT_DATASET_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

pub struct OpenedCog {
    /// Identity of these decoded blocks in the block and GPU caches. Unique in the process;
    /// see [`next_dataset_id`].
    pub id: u64,
    /// `id` of the opened source the URI cache holds: `id` itself, but a `?nodata=` view's
    /// parent's, so a source found changed through a view evicts the parent.
    pub source_id: u64,
    /// Value for tiles the file leaves unwritten (`byte_count == 0`), when GDAL treats them as
    /// valid data rather than no data: `Some(0.0)` when the file declares no `GDAL_NODATA` and no
    /// mask/alpha band, or `Some(file_nodata)` on a `?nodata=` view whose override differs from it.
    pub sparse_fill: Option<f64>,
    pub uri: String,
    pub index: Arc<CogIndex>,
    /// HTTP cache validators (`ETag` / `Last-Modified`) captured when opening a remote source.
    pub validator: Option<crate::backend::RemoteValidator>,
    /// Lazily-computed WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds cached per opened COG
    /// so warm tile requests avoid repeating the 68-point inverse-projection edge walk (#955).
    wgs84_bounds: std::sync::OnceLock<[f64; 4]>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) physical_indices: Arc<[std::sync::OnceLock<Arc<PhysicalBlockIndex>>]>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) source: Option<CogSource>,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) freshness: Option<SourceFreshness>,
}

impl std::fmt::Debug for OpenedCog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenedCog")
            .field("id", &self.id)
            .field("source_id", &self.source_id)
            .field("uri", &self.uri)
            .field("ifds", &self.index.ifds.len())
            .field("sparse_fill", &self.sparse_fill)
            .finish_non_exhaustive()
    }
}

/// Per GDAL `SPARSE_OK` semantics, an unwritten sparse tile (`TileByteCounts == 0`) is filled
/// with the file's `GDAL_NODATA` (masked -> `None`), or with `0.0` as valid data when the file
/// declares no `GDAL_NODATA` and no mask/alpha band.
fn default_sparse_fill(index: &CogIndex) -> Option<f64> {
    if index.nodata_f64.is_some() || index.nodata.is_some() {
        return None;
    }
    let masked = index.ifds.iter().any(|ifd| {
        ifd.mask_ifd.is_some()
            || cogzilla_codec::alpha_channel_index(
                ifd.samples_per_pixel as usize,
                &ifd.extra_samples,
            )
            .is_some()
    });
    (!masked).then_some(0.0)
}

impl OpenedCog {
    /// Construct a store-agnostic [`OpenedCog`] from an already-parsed [`CogIndex`].
    pub fn from_index(id: u64, uri: impl Into<String>, index: CogIndex) -> Self {
        let sparse_fill = default_sparse_fill(&index);
        #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
        let n_ifds = index.ifds.len();
        Self {
            id,
            source_id: id,
            sparse_fill,
            uri: uri.into(),
            index: Arc::new(index),
            validator: None,
            wgs84_bounds: std::sync::OnceLock::new(),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            physical_indices: Arc::from_iter((0..n_ifds).map(|_| std::sync::OnceLock::new())),
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            source: None,
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            freshness: None,
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub(crate) fn physical_index_for_ifd(&self, ifd_idx: usize) -> Option<&Arc<PhysicalBlockIndex>> {
        let ifd = self.index.ifds.get(ifd_idx)?;
        let cell = self.physical_indices.get(ifd_idx)?;
        Some(cell.get_or_init(|| {
            Arc::new(PhysicalBlockIndex::build(
                &ifd.tile_offsets,
                &ifd.tile_byte_counts,
            ))
        }))
    }

    /// Return the cached WGS84 `[min_lon, min_lat, max_lon, max_lat]` bounds for this opened
    /// COG, computing them once via `compute` on the first call (#955).
    #[inline]
    pub fn cached_wgs84_bounds(&self, compute: impl FnOnce() -> [f64; 4]) -> [f64; 4] {
        *self.wgs84_bounds.get_or_init(compute)
    }

    /// Compute the TIFF tile or strip indices covering pixel window `[x0..x1, y0..y1]` in IFD
    /// `ifd_idx`.
    ///
    /// Coordinates are half-open (`x0..x1`, `y0..y1`) and clamped to the IFD dimensions; an
    /// out-of-range `ifd_idx` or empty/inverted window returns an empty `Vec`. For planar TIFFs
    /// (`PlanarConfig::Planar`), indices for every band plane (`0..samples_per_pixel`) are
    /// returned in plane-major, then row-major order. The returned indices can be passed directly
    /// (wrapped in `Some`) to `CogStore::get_blocks` or [`fetch_cog_blocks_with_store`].
    pub fn block_indices_for_window(
        &self,
        ifd_idx: usize,
        x0: u32,
        y0: u32,
        x1: u32,
        y1: u32,
    ) -> Vec<u32> {
        let Some(ifd) = self.index.ifds.get(ifd_idx) else {
            return Vec::new();
        };
        if ifd.width == 0
            || ifd.height == 0
            || ifd.tile_width == 0
            || ifd.tile_height == 0
            || ifd.tiles_across == 0
            || ifd.tiles_down == 0
        {
            return Vec::new();
        }
        let x_start = x0.min(ifd.width);
        let x_end = x1.min(ifd.width);
        let y_start = y0.min(ifd.height);
        let y_end = y1.min(ifd.height);
        if x_start >= x_end || y_start >= y_end {
            return Vec::new();
        }
        let tx0 = (x_start / ifd.tile_width).min(ifd.tiles_across - 1);
        let tx1 = ((x_end - 1) / ifd.tile_width).min(ifd.tiles_across - 1);
        let ty0 = (y_start / ifd.tile_height).min(ifd.tiles_down - 1);
        let ty1 = ((y_end - 1) / ifd.tile_height).min(ifd.tiles_down - 1);

        let planes: u16 = match ifd.planar_config {
            cogzilla_tiff::PlanarConfig::Chunky => 1,
            cogzilla_tiff::PlanarConfig::Planar => ifd.samples_per_pixel,
        };
        let count = (planes as usize)
            .saturating_mul((ty1 - ty0 + 1) as usize)
            .saturating_mul((tx1 - tx0 + 1) as usize);
        let mut out = Vec::with_capacity(count);
        for band in 0..planes {
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    if let Ok(idx) = u32::try_from(ifd.tile_index(tx, ty, band)) {
                        out.push(idx);
                    }
                }
            }
        }
        out
    }

    pub fn with_validator(mut self, validator: Option<crate::backend::RemoteValidator>) -> Self {
        self.validator = validator;
        self
    }

    pub fn remote_validator(&self) -> Option<&crate::backend::RemoteValidator> {
        self.validator.as_ref()
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub fn source(&self) -> Option<&CogSource> {
        self.source.as_ref()
    }

    /// Key for tier-2 `DiskBlockCache`: incorporates the remote `ETag`/`Last-Modified` validator
    /// when present (for HTTP, S3, GCS, and Azure sources) so replaced remote objects never serve
    /// stale disk-cached blocks; returns `None` for local files.
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    pub fn disk_cache_uri(&self) -> Option<std::borrow::Cow<'_, str>> {
        match self.freshness.as_ref()? {
            SourceFreshness::Local { .. } => None,
            SourceFreshness::Remote { store_id, validator, .. } => {
                match validator
                    .etag
                    .as_deref()
                    .or(validator.last_modified.as_deref())
                {
                    Some(tag) => Some(std::borrow::Cow::Owned(format!("{}#v={tag}", self.uri))),
                    // Without an ETag or Last-Modified validator, scope the disk cache key to this
                    // process instance, `CogStore::store_id`, and `OpenedCog::id` so distinct
                    // stores sharing a disk cache never collide on identical first-open IDs.
                    None => {
                        static PROCESS_NONCE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                        let nonce = *PROCESS_NONCE.get_or_init(|| {
                            let nanos = std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .map(|d| d.as_nanos() as u64)
                                .unwrap_or(0);
                            nanos ^ ((std::process::id() as u64).rotate_left(32))
                        });
                        Some(std::borrow::Cow::Owned(format!(
                            "{}#g={nonce:x}-{store_id}-{}",
                            self.uri, self.id
                        )))
                    }
                }
            }
        }
    }
}

/// Build or fetch from `cache` the shared fill tile for an unwritten (`byte_count == 0`) sparse
/// tile of `cog`'s IFD `ifd_idx`.
pub(crate) fn sparse_tile_for_cog(
    cache: &SingleflightBlockCache,
    cog: &OpenedCog,
    ifd_idx: usize,
) -> Option<Arc<DecodedTile>> {
    let fill = cog.sparse_fill?;
    let key = BlockKey {
        dataset_id: cog.source_id,
        ifd_idx: ifd_idx as u16,
        tile_idx: u32::MAX,
    };
    if let Some(t) = cache.try_get_fast(&key) {
        return Some(t);
    }
    let ifd = &cog.index.ifds[ifd_idx];
    let bands = match ifd.planar_config {
        PlanarConfig::Chunky => ifd.samples_per_pixel.max(1) as usize,
        _ => 1,
    };
    let px = (ifd.tile_width as usize) * (ifd.tile_height as usize);
    let wide = ifd.sample_type.needs_f64();
    let complex = ifd.sample_type.is_complex();
    let band = || cogzilla_codec::DecodedBand {
        data: if complex && wide {
            BandData::ComplexF64 {
                re: vec![fill; px].into_boxed_slice(),
                im: vec![0.0; px].into_boxed_slice(),
            }
        } else if complex {
            BandData::ComplexF32 {
                re: cogzilla_codec::AlignedF32Slab::filled(px, fill as f32),
                im: cogzilla_codec::AlignedF32Slab::filled(px, 0.0),
            }
        } else if ifd.sample_type == cogzilla_raster::SampleType::Int64 {
            BandData::I64 {
                data: vec![fill as i64; px].into_boxed_slice(),
                nodata: None,
                valid: None,
            }
        } else if ifd.sample_type == cogzilla_raster::SampleType::Uint64 {
            BandData::U64 {
                data: vec![fill as u64; px].into_boxed_slice(),
                nodata: None,
                valid: None,
            }
        } else if wide {
            BandData::F64(vec![fill; px].into_boxed_slice())
        } else {
            BandData::F32(cogzilla_codec::AlignedF32Slab::filled(px, fill as f32))
        },
        width: ifd.tile_width,
        height: ifd.tile_height,
        stats: cogzilla_codec::BlockStats {
            all_nodata: false,
            no_nodata: true,
            min: fill.abs() as f32,
            max: fill.abs() as f32,
        },
    };
    let tile = Arc::new(DecodedTile {
        bands: (0..bands).map(|_| band()).collect(),
    });
    cache.complete(key, tile.clone());
    Some(tile)
}

/// Incrementally parse a local COG header via `pread`, without memory-mapping the file
/// (eliminating `SIGBUS` if the file is truncated in place) and without reading the entire file
/// into RAM.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn parse_local_cog(source: &CogSource) -> Result<CogIndex, IoError> {
    const MIN_SEEK_WINDOW: u64 = 32 * 1024;

    let first_chunk = source
        .read_local_up_to(0, INITIAL_HEADER_FETCH_BYTES)?
        .ok_or_else(|| IoError::Tiff(TiffError::Corrupt("expected local COG source")))?;
    let mut total_fetched = first_chunk.len() as u64;
    let mut chunks: Vec<(u64, Vec<u8>)> = vec![(0, first_chunk)];
    let mut header_fetches = 0u32;

    loop {
        match parse_cog_sparse(&chunks) {
            Ok(idx) => return Ok(idx),
            Err(TiffError::NeedRange { offset, end }) => {
                let needed_len = end.saturating_sub(offset);
                if needed_len > MAX_HEADER_DISCOVERY_BYTES {
                    return Err(IoError::LimitExceeded {
                        what: "TIFF header/IFD bytes",
                        limit: MAX_HEADER_DISCOVERY_BYTES,
                        actual: needed_len,
                    });
                }
                header_fetches += 1;
                if header_fetches > MAX_HEADER_DISCOVERY_ITERS {
                    return Err(IoError::LimitExceeded {
                        what: "TIFF header incremental range fetches",
                        limit: MAX_HEADER_DISCOVERY_ITERS as u64,
                        actual: header_fetches as u64,
                    });
                }
                let extend_idx = chunks.iter().position(|(base, data)| {
                    let cend = base.saturating_add(data.len() as u64);
                    *base <= offset && offset <= cend && end > cend
                });
                let seek_window =
                    (MIN_SEEK_WINDOW << header_fetches.min(5)).min(1024 * 1024);
                let (fetch_start, fetch_end) = if let Some(idx) = extend_idx {
                    let cend = chunks[idx]
                        .0
                        .saturating_add(chunks[idx].1.len() as u64);
                    let want_end = end.max(cend.saturating_add(seek_window));
                    (cend, want_end)
                } else {
                    let want_end = end.max(offset.saturating_add(seek_window));
                    (offset, want_end)
                };
                let fetch_len = fetch_end.saturating_sub(fetch_start);
                let next_total = total_fetched.saturating_add(fetch_len);
                if next_total > MAX_HEADER_DISCOVERY_BYTES {
                    return Err(IoError::LimitExceeded {
                        what: "TIFF header/IFD bytes",
                        limit: MAX_HEADER_DISCOVERY_BYTES,
                        actual: next_total,
                    });
                }
                let more = source
                    .read_local_up_to(fetch_start, fetch_len)?
                    .unwrap_or_default();
                if more.is_empty() || fetch_start.saturating_add(more.len() as u64) < end {
                    return Err(IoError::Tiff(TiffError::NeedMoreBytes {
                        required: end,
                        available: fetch_start.saturating_add(more.len() as u64),
                    }));
                }
                total_fetched = total_fetched.saturating_add(more.len() as u64);
                if let Some(idx) = extend_idx {
                    chunks[idx].1.extend_from_slice(&more);
                } else {
                    chunks.push((fetch_start, more));
                }
            }
            Err(e) => return Err(IoError::Tiff(e)),
        }
    }
}

/// Insert a newly fetched `(start, bytes)` chunk into a sorted, non-overlapping, non-adjacent
/// chunk list, merging any overlapping or touching chunks into one contiguous `Vec<u8>` so
/// `Backing::Sparse` never re-requests an extent that straddles two chunks.
fn merge_sparse_chunk(chunks: &mut Vec<(u64, Vec<u8>)>, start: u64, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    let end = start.saturating_add(data.len() as u64);
    // Find first chunk that overlaps or touches `[start, end]`.
    let mut i = 0;
    while i < chunks.len() {
        let cend = chunks[i].0.saturating_add(chunks[i].1.len() as u64);
        if cend >= start {
            break;
        }
        i += 1;
    }
    // Check if the chunk at `i` is strictly after `end` (no overlap/touch).
    if i == chunks.len() || chunks[i].0 > end {
        chunks.insert(i, (start, data.to_vec()));
        return;
    }
    // Merge all chunks `[i..j)` that overlap or touch `[start, end]`.
    let mut j = i;
    let mut merged_start = start.min(chunks[i].0);
    let mut merged_end = end;
    while j < chunks.len() && chunks[j].0 <= merged_end {
        let cend = chunks[j].0.saturating_add(chunks[j].1.len() as u64);
        merged_start = merged_start.min(chunks[j].0);
        merged_end = merged_end.max(cend);
        j += 1;
    }
    // Fast path: pure append to the single chunk `chunks[i]`.
    if j == i + 1 && chunks[i].0 == merged_start {
        let cur_end = chunks[i].0.saturating_add(chunks[i].1.len() as u64);
        if start <= cur_end && end > cur_end {
            let skip = (cur_end - start) as usize;
            chunks[i].1.extend_from_slice(&data[skip..]);
        }
        return;
    }
    // General merge of 2+ chunks + new slice.
    let mut buf = vec![0u8; (merged_end - merged_start) as usize];
    for (base, bytes) in &chunks[i..j] {
        let dst_off = (*base - merged_start) as usize;
        buf[dst_off..dst_off + bytes.len()].copy_from_slice(bytes);
    }
    let new_off = (start - merged_start) as usize;
    buf[new_off..new_off + data.len()].copy_from_slice(data);
    chunks.splice(i..j, std::iter::once((merged_start, buf)));
}

/// Subtract already-resident coverage in sorted `chunks` from `[start, end)`.
fn subtract_resident_ranges(
    chunks: &[(u64, Vec<u8>)],
    mut start: u64,
    end: u64,
    out: &mut Vec<(u64, u64)>,
) {
    if start >= end {
        return;
    }
    for (base, data) in chunks {
        let cend = base.saturating_add(data.len() as u64);
        if cend <= start {
            continue;
        }
        if *base >= end {
            break;
        }
        if *base > start {
            out.push((start, *base));
        }
        start = cend;
        if start >= end {
            return;
        }
    }
    if start < end {
        out.push((start, end));
    }
}

/// Check if `[start, end)` is fully covered by one contiguous chunk in `chunks`.
fn is_range_covered(chunks: &[(u64, Vec<u8>)], start: u64, end: u64) -> bool {
    chunks
        .iter()
        .any(|(base, data)| *base <= start && base.saturating_add(data.len() as u64) >= end)
}

/// Coalesce sorted `(start, end)` ranges separated by `<= gap` (up to `max_span`).
fn coalesce_discovery_spans(
    mut ranges: Vec<(u64, u64)>,
    gap: u64,
    max_span: u64,
) -> Vec<(u64, u64)> {
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges {
        if s >= e {
            continue;
        }
        if let Some(last) = merged.last_mut() {
            let new_end = last.1.max(e);
            if s <= last.1.saturating_add(gap) && new_end.saturating_sub(last.0) <= max_span {
                last.1 = new_end;
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

/// Incrementally parse a COG header from an initial chunk at offset 0, discovering ALL
/// currently-knowable missing IFD/tag ranges in each wave via `parse_cog_sparse_batch`
/// and fetching them concurrently via `fetch_more(start, end)`.
async fn parse_cog_with_growing_header<F, Fut>(
    first_chunk: Vec<u8>,
    fetch_more: F,
) -> Result<CogIndex, IoError>
where
    F: Fn(u64, u64) -> Fut,
    Fut: std::future::Future<Output = Result<bytes::Bytes, IoError>>,
{
    use futures_util::stream::{self, StreamExt};

    const MIN_SEEK_WINDOW: u64 = 32 * 1024;
    const WAVE_COALESCE_GAP: u64 = 64 * 1024;
    const WAVE_MAX_SPAN: u64 = 2 * 1024 * 1024;
    const WAVE_CONCURRENCY: usize = 8;
    const MAX_HEADER_DISCOVERY_SPANS_PER_WAVE: usize = 128;
    const MAX_HEADER_DISCOVERY_TOTAL_SPANS: usize = 256;

    let mut total_fetched = first_chunk.len() as u64;
    let mut chunks: Vec<(u64, Vec<u8>)> = vec![(0, first_chunk)];
    let mut header_waves = 0u32;
    let mut total_header_spans = 0usize;

    loop {
        match parse_cog_sparse_batch(&chunks) {
            Ok(SparseParseResult::Complete(idx)) => return Ok(*idx),
            Ok(SparseParseResult::NeedsRanges(mut mandatory)) => {
                mandatory.sort_unstable();
                mandatory.dedup();
                for &(offset, end) in &mandatory {
                    let needed_len = end.saturating_sub(offset);
                    if needed_len > MAX_HEADER_DISCOVERY_BYTES {
                        return Err(IoError::LimitExceeded {
                            what: "TIFF header/IFD bytes",
                            limit: MAX_HEADER_DISCOVERY_BYTES,
                            actual: needed_len,
                        });
                    }
                }
                header_waves += 1;
                if header_waves > MAX_HEADER_DISCOVERY_ITERS {
                    return Err(IoError::LimitExceeded {
                        what: "TIFF header incremental range fetches",
                        limit: MAX_HEADER_DISCOVERY_ITERS as u64,
                        actual: header_waves as u64,
                    });
                }

                // Subtract resident bytes from mandatory ranges first.
                let mut exact_missing = Vec::with_capacity(mandatory.len());
                for &(s, e) in &mandatory {
                    subtract_resident_ranges(&chunks, s, e, &mut exact_missing);
                }
                if exact_missing.is_empty() {
                    return Err(IoError::Tiff(TiffError::Corrupt(
                        "TIFF header discovery made no progress",
                    )));
                }

                // Apply bounded lookahead: exponentially growing window for single-range growth
                // (preserving classic growing-header behavior), or modest 32 KiB lookahead only on
                // small directory probes (<= 4 KiB) when fetching a multi-range batch.
                let seek_window = (MIN_SEEK_WINDOW << header_waves.min(5)).min(1024 * 1024);
                let expanded: Vec<(u64, u64)> = exact_missing
                    .iter()
                    .map(|&(s, e)| {
                        let len = e.saturating_sub(s);
                        if exact_missing.len() == 1 {
                            (s, e.max(s.saturating_add(seek_window)))
                        } else if len <= 4096 {
                            (s, e.max(s.saturating_add(MIN_SEEK_WINDOW)))
                        } else {
                            (s, e)
                        }
                    })
                    .collect();

                // Coalesce nearby expanded spans, then clip again against resident chunks so we
                // never re-fetch already-resident bytes.
                let coalesced_expanded =
                    coalesce_discovery_spans(expanded, WAVE_COALESCE_GAP, WAVE_MAX_SPAN);
                let mut spans = Vec::with_capacity(coalesced_expanded.len());
                for (s, e) in coalesced_expanded {
                    subtract_resident_ranges(&chunks, s, e, &mut spans);
                }

                // Reserve aggregate discovery byte budget BEFORE launching the wave.
                let planned_bytes: u64 = spans
                    .iter()
                    .fold(0u64, |acc, &(s, e)| acc.saturating_add(e.saturating_sub(s)));
                if total_fetched.saturating_add(planned_bytes) > MAX_HEADER_DISCOVERY_BYTES {
                    // Fall back to exact un-expanded missing ranges before failing the 32 MiB cap.
                    spans = coalesce_discovery_spans(exact_missing, 0, WAVE_MAX_SPAN);
                    let exact_bytes: u64 = spans
                        .iter()
                        .fold(0u64, |acc, &(s, e)| acc.saturating_add(e.saturating_sub(s)));
                    let next_total = total_fetched.saturating_add(exact_bytes);
                    if next_total > MAX_HEADER_DISCOVERY_BYTES {
                        return Err(IoError::LimitExceeded {
                            what: "TIFF header/IFD bytes",
                            limit: MAX_HEADER_DISCOVERY_BYTES,
                            actual: next_total,
                        });
                    }
                }

                // Cap total GETs per wave and across all waves so hostile files with scattered
                // out-of-line tags cannot amplify header discovery into thousands of HTTP requests.
                if spans.len() > MAX_HEADER_DISCOVERY_SPANS_PER_WAVE {
                    return Err(IoError::LimitExceeded {
                        what: "TIFF header/IFD ranges per wave",
                        limit: MAX_HEADER_DISCOVERY_SPANS_PER_WAVE as u64,
                        actual: spans.len() as u64,
                    });
                }
                let next_total_spans = total_header_spans.saturating_add(spans.len());
                if next_total_spans > MAX_HEADER_DISCOVERY_TOTAL_SPANS {
                    return Err(IoError::LimitExceeded {
                        what: "TIFF header/IFD total range fetches",
                        limit: MAX_HEADER_DISCOVERY_TOTAL_SPANS as u64,
                        actual: next_total_spans as u64,
                    });
                }
                total_header_spans = next_total_spans;

                // Fetch all spans in this wave concurrently (direct await for 1 span).
                if spans.len() == 1 {
                    let (fetch_start, fetch_end) = spans[0];
                    let more = fetch_more(fetch_start, fetch_end).await?;
                    total_fetched = total_fetched.saturating_add(more.len() as u64);
                    merge_sparse_chunk(&mut chunks, fetch_start, &more);
                } else {
                    let fetch_ref = &fetch_more;
                    let fetched: Vec<Result<(u64, bytes::Bytes), IoError>> = stream::iter(spans)
                        .map(|(fetch_start, fetch_end)| async move {
                            let more = fetch_ref(fetch_start, fetch_end).await?;
                            Ok((fetch_start, more))
                        })
                        .buffer_unordered(WAVE_CONCURRENCY)
                        .collect()
                        .await;
                    for res in fetched {
                        let (fetch_start, more) = res?;
                        total_fetched = total_fetched.saturating_add(more.len() as u64);
                        merge_sparse_chunk(&mut chunks, fetch_start, &more);
                    }
                }

                // Verify every mandatory range requested by `parse_cog_sparse_batch` is now covered.
                for &(offset, end) in &mandatory {
                    if !is_range_covered(&chunks, offset, end) {
                        let available = chunks
                            .iter()
                            .filter(|(b, _)| *b <= offset)
                            .map(|(b, d)| b.saturating_add(d.len() as u64))
                            .max()
                            .unwrap_or(0);
                        return Err(IoError::Tiff(TiffError::NeedMoreBytes {
                            required: end,
                            available,
                        }));
                    }
                }
            }
            Err(e) => return Err(IoError::Tiff(e)),
        }
    }
}

/// Open a COG from any [`ByteStore`] (native or `wasm32`) via a speculative 128 KiB header read
/// and incremental sparse range fetches (`parse_cog_sparse`).
pub async fn open_cog_with_store<S: ByteStore>(
    store: &S,
    uri: &str,
    id: u64,
) -> Result<OpenedCog, IoError> {
    let first_resp = store.get_range(uri, 0, INITIAL_HEADER_FETCH_BYTES).await?;
    let validator = if first_resp.etag.is_some() || first_resp.last_modified.is_some() {
        Some(crate::backend::RemoteValidator {
            etag: first_resp.etag,
            last_modified: first_resp.last_modified,
        })
    } else {
        None
    };

    let validator_ref = validator.as_ref();
    let index = parse_cog_with_growing_header(
        first_resp.bytes.to_vec(),
        |fetch_start, fetch_end| async move {
            Ok(store
                .get_range_validated(
                    uri,
                    fetch_start,
                    fetch_end.saturating_sub(fetch_start),
                    validator_ref,
                )
                .await?
                .bytes)
        },
    )
    .await?;

    Ok(OpenedCog::from_index(id, uri, index).with_validator(validator))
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
            ifd_idx: ifd_idx as u16,
            tile_idx,
        };
        match cache.acquire(key) {
            LookupResult::Hit(hit) => {
                results[slot] = Some(hit);
            }
            LookupResult::Owner(flight) => {
                owned.push((slot, Some(cache.guard(key, flight)), offset, count));
            }
            LookupResult::Wait(flight) => {
                waiting.push((slot, key, flight));
            }
        }
    }

    if !owned.is_empty() {
        let sidecar = ifd.validity_sidecar(APPLY_MASK);
        let decoded_block_bytes = (ifd.tile_width as usize)
            .saturating_mul(ifd.tile_height as usize)
            .saturating_mul(ifd.samples_per_pixel.max(1) as usize)
            .saturating_mul(ifd.sample_type.bytes_per_sample().max(1));

        let mut primary_bytes: Vec<Option<bytes::Bytes>> = vec![None; owned.len()];
        let mut reqs: Vec<TileByteReq> = Vec::new();
        let mut req_targets: Vec<(usize, u8, usize)> = Vec::new();
        let mut sparse_transparent: Vec<bool> = vec![false; owned.len()];
        let mut stitched_plans: Vec<Option<(u32, u32, Vec<MaskOverlapPiece>)>> =
            vec![None; owned.len()];
        let mut unique_mask_meta: std::collections::HashMap<usize, (u64, u32, u32)> =
            std::collections::HashMap::new();
        let mut unique_mask_bytes: std::collections::HashMap<usize, bytes::Bytes> =
            std::collections::HashMap::new();

        for (oi, &(slot, _, offset, count)) in owned.iter().enumerate() {
            let tile_idx = tile_indices[slot];
            let bkey = BlockKey {
                dataset_id: cog.id,
                ifd_idx: ifd_idx as u16,
                tile_idx,
            };

            match sidecar {
                ValiditySidecar::Mask(_) => match sidecar.mask_block_plan(ifd, tile_idx) {
                    Some(MaskBlockPlan::SameGrid(SidecarTileRange::SparseTransparent))
                    | Some(MaskBlockPlan::SparseTransparent) => {
                        sparse_transparent[oi] = true;
                        continue;
                    }
                    Some(MaskBlockPlan::SameGrid(SidecarTileRange::Present {
                        offset: moff,
                        len: mlen,
                    })) => {
                        req_targets.push((oi, 1, 0));
                        reqs.push(TileByteReq {
                            slot: req_targets.len() - 1,
                            offset: moff,
                            len: mlen,
                        });
                    }
                    Some(MaskBlockPlan::Stitched {
                        dst_width,
                        dst_height,
                        pieces,
                    }) => {
                        for piece in &pieces {
                            if let std::collections::hash_map::Entry::Vacant(e) =
                                unique_mask_meta.entry(piece.mask_idx)
                            {
                                e.insert((piece.offset, piece.len, piece.mask_rows));
                                req_targets.push((oi, 3, piece.mask_idx));
                                reqs.push(TileByteReq {
                                    slot: req_targets.len() - 1,
                                    offset: piece.offset,
                                    len: piece.len,
                                });
                            }
                        }
                        stitched_plans[oi] = Some((dst_width, dst_height, pieces));
                    }
                    _ => {}
                },
                ValiditySidecar::PlanarAlpha(_) => match sidecar.tile_range(ifd, tile_idx) {
                    SidecarTileRange::SparseTransparent => {
                        sparse_transparent[oi] = true;
                        continue;
                    }
                    SidecarTileRange::Present {
                        offset: aoff,
                        len: alen,
                    } => {
                        req_targets.push((oi, 2, 0));
                        reqs.push(TileByteReq {
                            slot: req_targets.len() - 1,
                            offset: aoff,
                            len: alen,
                        });
                    }
                    SidecarTileRange::NotApplicable => {}
                },
                ValiditySidecar::None => {}
            }

            if let Some(rc) = raw_cache
                && let Some(hit) = rc.get(&bkey)
            {
                primary_bytes[oi] = Some(hit);
            } else {
                req_targets.push((oi, 0, 0));
                reqs.push(TileByteReq {
                    slot: req_targets.len() - 1,
                    offset,
                    len: count,
                });
            }
        }

        let mut mask_bytes: Vec<Option<bytes::Bytes>> = vec![None; owned.len()];
        let mut alpha_bytes: Vec<Option<bytes::Bytes>> = vec![None; owned.len()];

        if !reqs.is_empty() {
            match store
                .get_ranges_validated(&cog.uri, &reqs, max_concurrency, cog.remote_validator())
                .await
            {
                Ok(fetched) => {
                    for (ri, bytes) in fetched.into_iter().enumerate() {
                        let (oi, kind, sub) = req_targets[ri];
                        match kind {
                            0 => primary_bytes[oi] = Some(bytes),
                            1 => mask_bytes[oi] = Some(bytes),
                            2 => alpha_bytes[oi] = Some(bytes),
                            3 => {
                                unique_mask_bytes.insert(sub, bytes);
                            }
                            _ => {}
                        }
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

        let mut decoded_mask_cache: std::collections::HashMap<usize, Vec<u8>> =
            std::collections::HashMap::new();
        for (oi, (slot, guard, _, _)) in owned.into_iter().enumerate() {
            let tile_idx = tile_indices[slot];
            let actual_rows = ifd.block_height(tile_idx);

            if sparse_transparent[oi] {
                let bands = match ifd.planar_config {
                    PlanarConfig::Chunky => ifd.samples_per_pixel.max(1) as usize,
                    _ => 1,
                };
                let px = (ifd.tile_width as usize) * (actual_rows as usize);
                let mut tile = DecodedTile {
                    bands: (0..bands)
                        .map(|_| cogzilla_codec::DecodedBand {
                            data: match ifd.sample_type {
                                cogzilla_raster::SampleType::Int64 => BandData::I64 {
                                    data: vec![0i64; px].into_boxed_slice(),
                                    nodata: None,
                                    valid: Some(vec![0u8; px].into_boxed_slice()),
                                },
                                cogzilla_raster::SampleType::Uint64 => BandData::U64 {
                                    data: vec![0u64; px].into_boxed_slice(),
                                    nodata: None,
                                    valid: Some(vec![0u8; px].into_boxed_slice()),
                                },
                                st if st.needs_f64() => {
                                    BandData::F64(vec![f64::NAN; px].into_boxed_slice())
                                }
                                _ => {
                                    BandData::F32(cogzilla_codec::AlignedF32Slab::filled(px, f32::NAN))
                                }
                            },
                            width: ifd.tile_width,
                            height: actual_rows,
                            stats: cogzilla_codec::BlockStats::ALL_NODATA,
                        })
                        .collect(),
                };
                mark_tile_all_nodata(&mut tile);
                let arc = Arc::new(tile);
                if let Some(g) = guard {
                    g.complete(arc.clone());
                }
                results[slot] = Some(arc);
                continue;
            }

            let Some(raw) = primary_bytes[oi].take() else {
                continue;
            };
            if let Some(rc) = raw_cache {
                let bkey = BlockKey {
                    dataset_id: cog.id,
                    ifd_idx: ifd_idx as u16,
                    tile_idx,
                };
                rc.put(bkey, raw.clone(), decoded_block_bytes);
            }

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
                let predecoded_mask_buf = if let (
                    Some(mask_ifd),
                    Some((dst_width, dst_height, pieces)),
                ) = (ifd.mask_ifd.as_deref(), &stitched_plans[oi])
                {
                    for piece in pieces {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            decoded_mask_cache.entry(piece.mask_idx)
                        {
                            let Some(raw_m) = unique_mask_bytes.get(&piece.mask_idx) else {
                                let (off, len, _) = unique_mask_meta
                                    .get(&piece.mask_idx)
                                    .copied()
                                    .unwrap_or((piece.offset, piece.len, piece.mask_rows));
                                return Err(IoError::Tiff(TiffError::NeedMoreBytes {
                                    required: off.saturating_add(len as u64),
                                    available: 0,
                                }));
                            };
                            let decoded = decode_mask_tile_rows(
                                raw_m,
                                &mask_ifd.layout,
                                piece.mask_rows,
                            )?;
                            e.insert(decoded);
                        }
                    }
                    Some(MaskBlockPlan::stitch_from_decoded(
                        mask_ifd,
                        *dst_width,
                        *dst_height,
                        pieces,
                        |midx| decoded_mask_cache.get(&midx).map(Vec::as_slice),
                    )?)
                } else {
                    None
                };
                apply_sidecar_bytes_to_tile(
                    &mut tile,
                    ifd,
                    cog.index.byte_order,
                    Some(tile_idx),
                    actual_rows,
                    SidecarBytes {
                        sparse_transparent: false,
                        mask: mask_bytes[oi].as_deref(),
                        predecoded_mask: predecoded_mask_buf.as_deref(),
                        alpha: alpha_bytes[oi].as_deref(),
                    },
                )?;
                Ok(tile)
            });

            match decoded_res {
                Ok(tile) => {
                    let arc = Arc::new(tile);
                    if let Some(g) = guard {
                        g.complete(arc.clone());
                    }
                    results[slot] = Some(arc);
                }
                Err(err) => {
                    let shared = Arc::new(err);
                    if let Some(g) = guard {
                        g.fail(shared.clone());
                    }
                    return Err(IoError::Shared(shared));
                }
            }
        }
    }

    for (slot, key, mut flight) in waiting {
        loop {
            if let Some(outcome) = flight.take_outcome() {
                match outcome {
                    Ok(hit) => {
                        results[slot] = Some(hit);
                        break;
                    }
                    Err(err) => return Err(IoError::Shared(err)),
                }
            }
            let switch_to = {
                let fut = flight.notify.notified();
                let mut fut = std::pin::pin!(fut);
                fut.as_mut().enable();
                if let Some(outcome) = flight.take_outcome() {
                    match outcome {
                        Ok(hit) => {
                            results[slot] = Some(hit);
                            break;
                        }
                        Err(err) => return Err(IoError::Shared(err)),
                    }
                }
                match cache.peek_state(&key) {
                    Some(Ok(hit)) => {
                        if let Some(Err(err)) = flight.take_outcome() {
                            return Err(IoError::Shared(err));
                        }
                        results[slot] = Some(hit);
                        break;
                    }
                    Some(Err(live_flight)) => {
                        if !Arc::ptr_eq(&flight, &live_flight) {
                            if let Some(outcome) = flight.take_outcome() {
                                match outcome {
                                    Ok(hit) => {
                                        results[slot] = Some(hit);
                                        break;
                                    }
                                    Err(err) => return Err(IoError::Shared(err)),
                                }
                            }
                            Some(live_flight)
                        } else {
                            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
                            let _upstream_wait = crate::allowlist::is_remote_uri(&cog.uri)
                                .then(crate::upstream_wait::track_upstream_wait);
                            fut.await;
                            None
                        }
                    }
                    None => {
                        if let Some(outcome) = flight.take_outcome() {
                            match outcome {
                                Ok(hit) => {
                                    results[slot] = Some(hit);
                                    break;
                                }
                                Err(err) => return Err(IoError::Shared(err)),
                            }
                        }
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
                        results[slot] = retry.into_iter().next().flatten();
                        break;
                    }
                }
            };
            if let Some(next_flight) = switch_to {
                flight = next_flight;
            }
        }
    }

    Ok(results)
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct OpenFlight {
    notify: tokio::sync::Notify,
    outcome: std::sync::Mutex<Option<Result<Arc<OpenedCog>, Arc<IoError>>>>,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl OpenFlight {
    fn new() -> Self {
        Self {
            notify: tokio::sync::Notify::new(),
            outcome: std::sync::Mutex::new(None),
        }
    }

    fn take_outcome(&self) -> Option<Result<Arc<OpenedCog>, Arc<IoError>>> {
        self.outcome
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn set_outcome(&self, res: Result<Arc<OpenedCog>, Arc<IoError>>) {
        *self.outcome.lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
enum OpenSlot {
    Ready {
        cog: Arc<OpenedCog>,
        last_used: AtomicU64,
    },
    InFlight(Arc<OpenFlight>),
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[inline]
fn canon_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0f64.to_bits()
    } else {
        v.to_bits()
    }
}

/// Exact collision-free cache key for [`CogStore::with_rpc`] views.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct RpcViewKey {
    parent_id: u64,
    scalars: [u64; 12],
    line_num_coeff: [u64; 20],
    line_den_coeff: [u64; 20],
    samp_num_coeff: [u64; 20],
    samp_den_coeff: [u64; 20],
    pixel_is_area: bool,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl RpcViewKey {
    fn new(parent_id: u64, rpc: &cogzilla_tiff::RpcCoeffs) -> Self {
        Self {
            parent_id,
            scalars: [
                canon_f64_bits(rpc.err_bias),
                canon_f64_bits(rpc.err_rand),
                canon_f64_bits(rpc.line_off),
                canon_f64_bits(rpc.samp_off),
                canon_f64_bits(rpc.lat_off),
                canon_f64_bits(rpc.long_off),
                canon_f64_bits(rpc.height_off),
                canon_f64_bits(rpc.line_scale),
                canon_f64_bits(rpc.samp_scale),
                canon_f64_bits(rpc.lat_scale),
                canon_f64_bits(rpc.long_scale),
                canon_f64_bits(rpc.height_scale),
            ],
            line_num_coeff: rpc.line_num_coeff.map(canon_f64_bits),
            line_den_coeff: rpc.line_den_coeff.map(canon_f64_bits),
            samp_num_coeff: rpc.samp_num_coeff.map(canon_f64_bits),
            samp_den_coeff: rpc.samp_den_coeff.map(canon_f64_bits),
            pixel_is_area: rpc.pixel_is_area,
        }
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const MAX_NODATA_VIEWS: usize = 256;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const MAX_RPC_VIEWS: usize = 256;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct ViewCacheEntry {
    view: Arc<OpenedCog>,
    stamp: AtomicU64,
}

/// Bounded concurrent LRU cache of derived [`OpenedCog`] views (`?nodata=` overrides and external
/// RPC sensor models). Evicts only the least-recently-used view at capacity rather than clearing
/// every warm client's view and invalidating their decoded block cache IDs (#1022).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct BoundedViewCache<K: Eq + std::hash::Hash + Clone> {
    map: DashMap<K, ViewCacheEntry, ahash::RandomState>,
    clock: AtomicU64,
    cap: usize,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl<K: Eq + std::hash::Hash + Clone> BoundedViewCache<K> {
    fn new(cap: usize) -> Self {
        Self {
            map: DashMap::with_hasher(ahash::RandomState::new()),
            clock: AtomicU64::new(0),
            cap: cap.max(1),
        }
    }

    #[inline]
    fn get(&self, key: &K) -> Option<Arc<OpenedCog>> {
        self.map.get(key).map(|entry| {
            let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
            entry.value().stamp.store(ts, Ordering::Relaxed);
            Arc::clone(&entry.value().view)
        })
    }

    fn get_or_insert(&self, key: K, view: Arc<OpenedCog>) -> Arc<OpenedCog> {
        while self.map.len() >= self.cap && !self.map.contains_key(&key) {
            let mut oldest: Option<(K, u64)> = None;
            for entry in self.map.iter() {
                let s = entry.value().stamp.load(Ordering::Relaxed);
                if oldest.as_ref().is_none_or(|(_, best)| s < *best) {
                    oldest = Some((entry.key().clone(), s));
                }
            }
            match oldest {
                Some((evict_key, _)) => {
                    self.map.remove(&evict_key);
                }
                None => break,
            }
        }
        let ts = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
        let entry = self.map.entry(key).or_insert_with(|| ViewCacheEntry {
            view,
            stamp: AtomicU64::new(ts),
        });
        entry.stamp.store(ts, Ordering::Relaxed);
        Arc::clone(&entry.view)
    }

    fn retain(&self, mut f: impl FnMut(&K, &Arc<OpenedCog>) -> bool) {
        self.map.retain(|k, entry| f(k, &entry.view));
    }

    fn clear(&self) {
        self.map.clear();
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct CogStoreInner {
    store_id: u64,
    datasets_by_name: DashMap<String, Arc<OpenedCog>, ahash::RandomState>,
    datasets_by_uri: DashMap<String, OpenSlot, ahash::RandomState>,
    /// `?nodata=` views keyed by `(parent OpenedCog::id, override bits)`; see [`CogStore::with_nodata`].
    nodata_views: BoundedViewCache<(u64, u64, Option<i64>, Option<u64>)>,
    /// External RPC views keyed by `(parent OpenedCog::id, canonical RpcCoeffs bits)`; see [`CogStore::with_rpc`].
    rpc_views: BoundedViewCache<RpcViewKey>,
    uri_budget: crate::budget::ByteBudget,
    dynamic_creds: Arc<crate::s3::DynamicCredsCache>,
    gcs_token_cache: Arc<crate::cloud::GcsTokenCache>,
    azure_token_cache: Arc<crate::cloud::AzureTokenCache>,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl crate::budget::EvictTarget for CogStore {
    type Key = String;

    fn current_usage(&self) -> Option<u64> {
        Some(self.inner.datasets_by_uri.len() as u64)
    }

    fn candidates(&self) -> Vec<(u64, Self::Key)> {
        self.inner
            .datasets_by_uri
            .iter()
            .filter_map(|item| match item.value() {
                OpenSlot::Ready { last_used, .. } => {
                    Some((last_used.load(Ordering::Relaxed), item.key().clone()))
                }
                OpenSlot::InFlight(_) => None,
            })
            .collect()
    }

    fn remove_if_cold(&self, key: &Self::Key, expected_stamp: u64) -> Option<u64> {
        let removed = self.inner.datasets_by_uri.remove_if(key, |_, v| {
            matches!(v, OpenSlot::Ready { last_used, .. }
                if last_used.load(Ordering::Relaxed) == expected_stamp)
        });
        // Routine LRU capacity eviction is NOT a source mutation — do not bump
        // `invalidation_epoch` or flush tile/rescale/GPU caches for unchanged sources.
        removed.map(|_| 1)
    }

    fn remove_now(&self, key: &Self::Key) -> Option<u64> {
        let removed = self
            .inner
            .datasets_by_uri
            .remove_if(key, |_, v| matches!(v, OpenSlot::Ready { .. }));
        removed.map(|_| 1)
    }
}

/// Result of a conditional full-object fetch via [`CogStore::fetch_uri_bytes_conditional`].
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Debug, Clone)]
pub enum ConditionalBytes {
    /// Origin confirmed the cached validator is still current (`304 Not Modified`).
    NotModified,
    /// Object bytes fetched (initial fetch, modified content, or unconditional fetch).
    Modified {
        bytes: bytes::Bytes,
        validator: Option<crate::backend::RemoteValidator>,
    },
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
type InvalidationLogEntry = (u64, Option<InvalidatedSource>);
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
type InvalidationLog = std::sync::Mutex<std::collections::VecDeque<InvalidationLogEntry>>;

/// Manages opened COGs (local mmap + remote HTTP/S3) and the shared singleflight block cache.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Clone)]
pub struct CogStore {
    inner: Arc<CogStoreInner>,
    pub cache: Arc<SingleflightBlockCache>,
    pub raw_cache: Arc<crate::cache::RawBlockCache>,
    pub disk_cache: Option<Arc<DiskBlockCache>>,
    range_coalescer: Arc<crate::coalescer::RemoteRangeCoalescer>,
    pub upstream_limiter: Arc<OriginLimiterPool>,
    /// Bounds concurrent heavy CPU offloads (`spawn_blocking` for >2 MiB blocks, large stats/bbox)
    /// to `num_cpus` so pathological workloads never oversubscribe OS threads or starve Tokio I/O.
    pub heavy_cpu_sem: Arc<tokio::sync::Semaphore>,
    /// Process-wide transient working-memory budget shared with `TilerContext` and HTTP handlers (#1746).
    pub working_mem: Arc<cogzilla_raster::WorkingMemoryBudget>,
    pub client: reqwest::Client,
    /// Separate client with redirects disabled for S3/GCS/Azure so 307 region redirects are
    /// handled explicitly (with SigV4 re-signing) instead of failing the HTTP allowlist redirect hook.
    pub cloud_client: reqwest::Client,
    /// Store-scoped URL/path allowlist (defaults to [`crate::allowlist::UrlAllowlist::from_env`]).
    pub allowlist: Arc<crate::allowlist::UrlAllowlist>,
    custom_ca_certs: Vec<reqwest::Certificate>,
    http_connect_timeout: Duration,
    http_read_timeout: Duration,
    pub s3_cfg: Option<S3Config>,
    #[cfg(test)]
    gcs_cfg: Option<crate::cloud::GcsConfig>,
    pub metrics: Arc<IoMetrics>,
    /// Bounded TTL for remote source cache revalidation (`COGZILLA_CACHE_TTL_SECS`, default 5s).
    pub remote_cache_ttl: Duration,
    /// Monotonic counter incremented whenever any cached source is invalidated or deleted,
    /// allowing downstream caches (e.g. rendered tile cache) to flush stale entries in O(1).
    pub invalidation_epoch: Arc<AtomicU64>,
    /// Bounded log of recent `(epoch, Option<InvalidatedSource>)` events so downstream caches
    /// can evict only the invalidated URI instead of flushing every dataset's tiles (#1224).
    /// `None` marks a full store-wide flush (`clear_open_uris` / `reload_dataset`).
    invalidation_log: Arc<InvalidationLog>,
}

/// Identifies a single invalidated COG source for scoped downstream cache eviction (#1224).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidatedSource {
    pub uri: String,
    pub dataset_id: u64,
    pub source_id: u64,
}

/// Result of [`CogStore::drain_invalidations_since`] describing how downstream caches should sync.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Debug, Clone)]
pub enum InvalidationDelta {
    /// No invalidations occurred since `seen_epoch`.
    None,
    /// A store-wide flush occurred (or the caller fell behind the bounded log): flush everything.
    FullFlush { new_epoch: u64 },
    /// Only the listed sources were invalidated since `seen_epoch`.
    Scoped {
        new_epoch: u64,
        sources: Vec<InvalidatedSource>,
    },
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const INVALIDATION_LOG_CAP: usize = 1024;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl std::fmt::Debug for CogStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CogStore")
            .field("cache", &self.cache)
            .field("raw_cache", &self.raw_cache)
            .field("disk_cache", &self.disk_cache.is_some())
            .field("upstream_limiter", &self.upstream_limiter)
            .field("remote_cache_ttl", &self.remote_cache_ttl)
            .field("invalidation_epoch", &self.invalidation_epoch.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

/// Standard environment variables specifying additional PEM root CA bundle files
/// for outbound HTTPS requests, checked in priority order and deduplicated by path.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const CUSTOM_CA_BUNDLE_ENV_VARS: &[&str] = &[
    "SSL_CERT_FILE",
    "AWS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "REQUESTS_CA_BUNDLE",
];

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn custom_ca_bundle_paths_from<F>(lookup: F) -> Vec<(&'static str, String)>
where
    F: Fn(&str) -> Option<String>,
{
    let mut paths: Vec<(&'static str, String)> = Vec::new();
    for &var in CUSTOM_CA_BUNDLE_ENV_VARS {
        let Some(raw) = lookup(var) else {
            continue;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !paths.iter().any(|(_, existing)| existing == trimmed) {
            paths.push((var, trimmed.to_string()));
        }
    }
    paths
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn parse_pem_ca_certs(pem_bytes: &[u8]) -> Result<Vec<reqwest::Certificate>, String> {
    match reqwest::Certificate::from_pem_bundle(pem_bytes) {
        Ok(certs) if !certs.is_empty() => Ok(certs),
        Ok(_) => Err("no PEM CERTIFICATE blocks found".to_string()),
        Err(e) => Err(e.to_string()),
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn load_custom_ca_certs_from_paths(
    paths: &[(&str, String)],
) -> (Vec<reqwest::Certificate>, Vec<String>) {
    let mut certs = Vec::new();
    let mut warnings = Vec::new();
    for (var, path) in paths {
        let pem_bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(e) => {
                warnings.push(format!("{var}={path:?}: failed to read CA bundle: {e}"));
                continue;
            }
        };
        match parse_pem_ca_certs(&pem_bytes) {
            Ok(parsed) => certs.extend(parsed),
            Err(e) => {
                warnings.push(format!(
                    "{var}={path:?}: failed to parse PEM CA certificates: {e}"
                ));
            }
        }
    }
    (certs, warnings)
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn load_custom_ca_certs_from_env() -> Vec<reqwest::Certificate> {
    let paths = custom_ca_bundle_paths_from(|var| std::env::var(var).ok());
    let (certs, warnings) = load_custom_ca_certs_from_paths(&paths);
    for warning in warnings {
        eprintln!("cogzilla-io: warning: {warning}");
    }
    certs
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn apply_custom_ca_certs(
    mut builder: reqwest::ClientBuilder,
    certs: &[reqwest::Certificate],
) -> reqwest::ClientBuilder {
    for cert in certs {
        builder = builder.add_root_certificate(cert.clone());
    }
    builder
}

/// Build default outbound HTTP headers from standard GDAL environment variables:
/// `GDAL_HTTP_BEARER`, `GDAL_HTTP_USERPWD`, `GDAL_HTTP_HEADERS`, and `GDAL_HTTP_HEADER_FILE`.
/// Only attached when `COGZILLA_ALLOWED_URL_PREFIXES` is explicitly set so credentials can
/// never be exfiltrated to arbitrary attacker-controlled origins via SSRF.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn build_gdal_http_headers(allowlist: &crate::allowlist::UrlAllowlist) -> reqwest::header::HeaderMap {
    use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderName, HeaderValue};

    let mut headers = HeaderMap::new();
    if !allowlist.is_enabled() {
        return headers;
    }
    let mut push_line = |line: &str| {
        if let Some((k, v)) = line.split_once(':')
            && let (Ok(name), Ok(mut val)) = (
                HeaderName::from_bytes(k.trim().as_bytes()),
                HeaderValue::from_str(v.trim()),
            ) {
                val.set_sensitive(true);
                headers.insert(name, val);
            }
    };

    if let Ok(path) = std::env::var("GDAL_HTTP_HEADER_FILE")
        && !path.trim().is_empty()
            && let Ok(contents) = std::fs::read_to_string(path.trim())
        {
            for line in contents.lines() {
                push_line(line);
            }
        }
    if let Ok(raw) = std::env::var("GDAL_HTTP_HEADERS") {
        for part in raw.split(['\n', '\r']) {
            push_line(part);
        }
    }
    if let Some(bearer) = std::env::var("GDAL_HTTP_BEARER")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        if let Ok(mut val) = HeaderValue::from_str(&format!("Bearer {bearer}")) {
            val.set_sensitive(true);
            headers.insert(AUTHORIZATION, val);
        }
    } else if let Some(userpwd) = std::env::var("GDAL_HTTP_USERPWD")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        use base64::Engine as _;
        let b64 = base64::engine::general_purpose::STANDARD.encode(userpwd.as_bytes());
        if let Ok(mut val) = HeaderValue::from_str(&format!("Basic {b64}")) {
            val.set_sensitive(true);
            headers.insert(AUTHORIZATION, val);
        }
    }
    headers
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl ByteStore for CogStore {
    fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> impl std::future::Future<Output = Result<crate::backend::RangeResponse, IoError>>
    + crate::byte_store::MaybeSend {
        self.get_range_validated(uri, offset, len, None)
    }

    fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&crate::backend::RemoteValidator>,
    ) -> impl std::future::Future<Output = Result<crate::backend::RangeResponse, IoError>>
    + crate::byte_store::MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        let val = validator.cloned();
        async move {
            let src = store.cached_or_open_source(&uri_owned)?;
            src.fetch_range_with_meta(offset, offset.saturating_add(len), val.as_ref())
                .await
                .map_err(|e| match e {
                    IoError::SourceChanged { url } if url == "local-file" => {
                        IoError::SourceChanged {
                            url: crate::error::redact_http_url(&uri_owned),
                        }
                    }
                    other => other,
                })
        }
    }

    fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> impl std::future::Future<Output = Result<Option<crate::backend::RangeResponse>, IoError>>
    + crate::byte_store::MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            let src = store.cached_or_open_source(&uri_owned)?;
            src.fetch_suffix_with_meta(suffix_len)
                .await
                .map_err(|e| match e {
                    IoError::SourceChanged { url } if url == "local-file" => {
                        IoError::SourceChanged {
                            url: crate::error::redact_http_url(&uri_owned),
                        }
                    }
                    other => other,
                })
        }
    }

    fn get_size(
        &self,
        uri: &str,
    ) -> impl std::future::Future<Output = Result<Option<u64>, IoError>>
    + crate::byte_store::MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move {
            let src = match store.cached_or_open_source(&uri_owned) {
                Ok(src) => src,
                Err(ref e)
                    if matches!(
                        e.root(),
                        IoError::Fs(io_err) if io_err.kind() == std::io::ErrorKind::NotFound
                    ) =>
                {
                    return Ok(None);
                }
                Err(e) => return Err(e),
            };
            src.fetch_size().await
        }
    }

    fn get_bytes_capped(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> impl std::future::Future<Output = Result<bytes::Bytes, IoError>>
    + crate::byte_store::MaybeSend {
        let store = self.clone();
        let uri_owned = uri.to_string();
        async move { store.fetch_uri_bytes(&uri_owned, max_bytes).await }
    }

    fn list_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> impl std::future::Future<Output = Result<Vec<String>, IoError>>
    + crate::byte_store::MaybeSend {
        let store = self.clone();
        let prefix = uri_prefix.to_string();
        async move { store.list_uri_prefix(&prefix, max_keys).await }
    }

    fn store_id(&self) -> u64 {
        self.inner.store_id
    }
}

/// Default decoded block-cache capacity used by [`CogStoreBuilder::new`] (256 MiB).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
const DEFAULT_BUILDER_CACHE_MB: usize = 256;

/// Ergonomic builder for constructing a [`CogStore`] with named options.
///
/// Start via [`CogStore::builder()`] or [`CogStoreBuilder::new()`]. All options have sensible
/// defaults:
/// - `cache_mb`: `256` MiB decoded L1 block cache
/// - `raw_cache_mb`: half of `cache_mb` (compressed L1 raw-block cache)
/// - `disk_cache`: disabled (`None`)
/// - `allowlist`: inherited from `COGZILLA_ALLOWED_URL_PREFIXES`
/// - `range_coalescing`: enabled (`true`)
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[derive(Debug, Clone)]
pub struct CogStoreBuilder {
    cache_bytes: usize,
    raw_cache_bytes: Option<usize>,
    disk_cache: Option<Arc<DiskBlockCache>>,
    allowlist: Option<crate::allowlist::UrlAllowlist>,
    range_coalescing: bool,
    custom_ca_pems: Vec<Vec<u8>>,
    upstream_limiter: Option<Arc<OriginLimiterPool>>,
    working_mem: Option<Arc<cogzilla_raster::WorkingMemoryBudget>>,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl Default for CogStoreBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl CogStoreBuilder {
    /// Start a new builder with default settings (256 MiB decoded cache, range coalescing on).
    pub fn new() -> Self {
        Self {
            cache_bytes: DEFAULT_BUILDER_CACHE_MB * 1024 * 1024,
            raw_cache_bytes: None,
            disk_cache: None,
            allowlist: None,
            range_coalescing: true,
            custom_ca_pems: Vec::new(),
            upstream_limiter: None,
            working_mem: None,
        }
    }

    /// Set the decoded block cache budget in MiB.
    pub fn cache_mb(mut self, mb: usize) -> Self {
        self.cache_bytes = mb.saturating_mul(1024 * 1024);
        self
    }

    /// Set the compressed raw-block cache budget in MiB.
    ///
    /// When omitted, defaults to half of the decoded block cache budget.
    pub fn raw_cache_mb(mut self, mb: usize) -> Self {
        self.raw_cache_bytes = Some(mb.saturating_mul(1024 * 1024));
        self
    }

    /// Attach a persistent tier-2 compressed-block disk cache for remote sources.
    pub fn disk_cache(mut self, disk_cache: Arc<DiskBlockCache>) -> Self {
        self.disk_cache = Some(disk_cache);
        self
    }

    /// Configure an explicit URL/path allowlist (also enforced on HTTP redirects).
    pub fn allowlist(mut self, allowlist: crate::allowlist::UrlAllowlist) -> Self {
        self.allowlist = Some(allowlist);
        self
    }

    /// Enable or disable cross-request remote range coalescing (default: `true`).
    pub fn range_coalescing(mut self, enabled: bool) -> Self {
        self.range_coalescing = enabled;
        self
    }

    /// Add one or more PEM-encoded root CA certificates to trust in addition to
    /// the compiled-in web roots and any CA bundle configured via environment
    /// variables (`SSL_CERT_FILE`, `AWS_CA_BUNDLE`, `CURL_CA_BUNDLE`, `REQUESTS_CA_BUNDLE`).
    pub fn custom_ca_pem(mut self, pem: impl Into<Vec<u8>>) -> Self {
        self.custom_ca_pems.push(pem.into());
        self
    }

    /// Override the per-origin upstream concurrency limiter pool (and its permit/fetch deadlines).
    pub fn upstream_limiter(mut self, pool: Arc<OriginLimiterPool>) -> Self {
        self.upstream_limiter = Some(pool);
        self
    }

    /// Attach a shared transient [`cogzilla_raster::WorkingMemoryBudget`] (#1746).
    pub fn working_mem(mut self, budget: Arc<cogzilla_raster::WorkingMemoryBudget>) -> Self {
        self.working_mem = Some(budget);
        self
    }

    /// Construct the [`CogStore`] with the configured options.
    pub fn build(self) -> CogStore {
        let mut store = if let Some(pool) = self.upstream_limiter {
            CogStore::with_limits(self.cache_bytes, DEFAULT_MAX_OPEN_URIS, pool)
        } else {
            CogStore::new(self.cache_bytes)
        };
        if let Some(raw_bytes) = self.raw_cache_bytes {
            let raw_cache = Arc::new(crate::cache::RawBlockCache::new(raw_bytes));
            store.cache = Arc::new(SingleflightBlockCache::new_with_peer(
                self.cache_bytes,
                Some(raw_cache.clone()),
            ));
            store.raw_cache = raw_cache;
        }
        if let Some(disk_cache) = self.disk_cache {
            store = store.with_disk_cache(disk_cache);
        }
        if let Some(allowlist) = self.allowlist {
            store = store.with_allowlist(allowlist);
        }
        if let Some(budget) = self.working_mem {
            store = store.with_working_mem(budget);
        }
        if !self.range_coalescing {
            store = store.without_range_coalescing();
        }
        for pem in self.custom_ca_pems {
            match store.clone().with_extra_ca_pem(&pem) {
                Ok(updated) => store = updated,
                Err(e) => {
                    eprintln!("cogzilla-io: warning: custom_ca_pem ignored: {e}");
                }
            }
        }
        store
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl CogStore {
    /// Return a [`CogStoreBuilder`] for configuring a store with named options.
    pub fn builder() -> CogStoreBuilder {
        CogStoreBuilder::new()
    }
    fn cached_or_open_source(&self, uri: &str) -> Result<CogSource, IoError> {
        if let Some(slot) = self.inner.datasets_by_uri.get(uri)
            && let OpenSlot::Ready { cog, .. } = &*slot
            && let Some(src) = &cog.source
        {
            return Ok(src.clone());
        }
        self.open_source(uri)
    }

    fn resolve_cog_source(&self, cog: &OpenedCog) -> Result<CogSource, IoError> {
        if let Some(src) = &cog.source {
            return Ok(src.clone());
        }
        self.open_source(&cog.uri)
    }

    pub fn new(cache_max_bytes: usize) -> Self {
        let max_open_uris = match std::env::var("COGZILLA_MAX_OPEN_URIS") {
            Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<usize>() {
                Ok(n) if n > 0 => n,
                _ => {
                    eprintln!(
                        "cogzilla-io: warning: COGZILLA_MAX_OPEN_URIS={raw:?} ignored (expected positive integer; using default {DEFAULT_MAX_OPEN_URIS})"
                    );
                    DEFAULT_MAX_OPEN_URIS
                }
            },
            _ => DEFAULT_MAX_OPEN_URIS,
        };
        Self::with_limits(
            cache_max_bytes,
            max_open_uris,
            Arc::new(OriginLimiterPool::from_env()),
        )
    }

    fn resolve_gcs_config(&self) -> crate::cloud::GcsConfig {
        #[cfg(test)]
        if let Some(cfg) = &self.gcs_cfg {
            return cfg.clone();
        }
        crate::cloud::GcsConfig::from_env()
    }

    /// Return the per-origin [`AimdLimiter`] for `uri`, using each backend's canonical
    /// endpoint key so open, range, full read, and list always share one limiter (#1631).
    pub fn limiter_for_uri(&self, uri: &str) -> Arc<AimdLimiter> {
        let s3_ep = self.s3_cfg.as_ref().and_then(|c| c.endpoint_url.as_deref());
        let gcs_ep = if crate::cloud::parse_gcs_uri(uri).is_some() {
            Some(self.resolve_gcs_config().endpoint)
        } else {
            None
        };
        let az_ep = if crate::cloud::parse_azure_uri(uri, None).is_some() {
            crate::cloud::AzureConfig::from_env().endpoint_override
        } else {
            None
        };
        let origin = upstream_origin_key(uri, s3_ep, gcs_ep.as_deref(), az_ep.as_deref());
        self.upstream_limiter.for_origin(&origin)
    }

    /// Process-unique monotonic identifier for this store instance (preserved across `Clone`).
    ///
    /// Downstream caches can key entries by `store_id()` so distinct `CogStore` instances
    /// never share HTTP clients, credentials, limiters, or cached private payloads.
    pub fn store_id(&self) -> u64 {
        self.inner.store_id
    }

    /// Store-scoped AWS dynamic credential cache (ECS / web identity / IMDSv2).
    pub fn dynamic_creds_cache(&self) -> &Arc<crate::s3::DynamicCredsCache> {
        &self.inner.dynamic_creds
    }

    /// Store-scoped GCS OAuth2 bearer token cache.
    pub fn gcs_token_cache(&self) -> &Arc<crate::cloud::GcsTokenCache> {
        &self.inner.gcs_token_cache
    }

    /// Store-scoped Azure Managed Identity bearer token cache.
    pub fn azure_token_cache(&self) -> &Arc<crate::cloud::AzureTokenCache> {
        &self.inner.azure_token_cache
    }

    /// Configured maximum number of cached open URIs (`COGZILLA_MAX_OPEN_URIS`, default 4096).
    pub fn max_open_uris(&self) -> usize {
        self.inner.uri_budget.max_bytes() as usize
    }

    /// Configured remote cache revalidation TTL (`COGZILLA_CACHE_TTL_SECS`, default 5s).
    pub fn remote_cache_ttl(&self) -> Duration {
        self.remote_cache_ttl
    }

    pub fn with_limits(
        cache_max_bytes: usize,
        max_open_uris: usize,
        upstream_limiter: Arc<OriginLimiterPool>,
    ) -> Self {
        // Without these a stalled S3 response would hang the tile request forever. The read timeout
        // is per read, not per response, so large range bodies are fine as long as bytes keep flowing.
        let env_secs = |key: &str, default: u64| {
            std::env::var(key)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|&s| s > 0)
                .unwrap_or(default)
        };
        let connect_timeout = Duration::from_secs(env_secs("GDAL_HTTP_CONNECTTIMEOUT", 10));
        let read_timeout = Duration::from_secs(env_secs("GDAL_HTTP_TIMEOUT", 30));
        let allowlist = Arc::new(crate::allowlist::UrlAllowlist::from_env());
        let custom_ca_certs = load_custom_ca_certs_from_env();
        let client = Self::build_http_client(
            &allowlist,
            connect_timeout,
            read_timeout,
            &custom_ca_certs,
        );
        let cloud_client =
            Self::build_cloud_http_client(connect_timeout, read_timeout, &custom_ca_certs);
        // Cap heavy background CPU work (large block decodes, full-dataset statistics, bbox
        // crops, pgSTAC warps) at 75% of available cores (keeping 2 permits on 2-core hosts so
        // an interactive decode isn't serialized behind a single stats/bbox job) (#1625).
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let heavy_permits = heavy_lane_permits(cores);
        let remote_cache_ttl = match std::env::var("COGZILLA_CACHE_TTL_SECS") {
            Ok(raw) if !raw.trim().is_empty() => match raw.trim().parse::<u64>() {
                Ok(secs) => Duration::from_secs(secs),
                Err(_) => {
                    eprintln!(
                        "cogzilla-io: warning: COGZILLA_CACHE_TTL_SECS={raw:?} ignored (expected non-negative integer; using default {DEFAULT_REMOTE_CACHE_TTL_SECS})"
                    );
                    Duration::from_secs(DEFAULT_REMOTE_CACHE_TTL_SECS)
                }
            },
            _ => Duration::from_secs(DEFAULT_REMOTE_CACHE_TTL_SECS),
        };
        let raw_cache = Arc::new(crate::cache::RawBlockCache::new(cache_max_bytes / 2));
        Self {
            inner: Arc::new(CogStoreInner {
                store_id: NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed),
                datasets_by_name: DashMap::with_hasher(ahash::RandomState::new()),
                datasets_by_uri: DashMap::with_hasher(ahash::RandomState::new()),
                nodata_views: BoundedViewCache::new(MAX_NODATA_VIEWS),
                rpc_views: BoundedViewCache::new(MAX_RPC_VIEWS),
                uri_budget: crate::budget::ByteBudget::new(max_open_uris.max(1) as u64),
                dynamic_creds: Arc::new(crate::s3::DynamicCredsCache::default()),
                gcs_token_cache: Arc::new(crate::cloud::GcsTokenCache::default()),
                azure_token_cache: Arc::new(crate::cloud::AzureTokenCache::default()),
            }),
            cache: Arc::new(SingleflightBlockCache::new_with_peer(
                cache_max_bytes,
                Some(raw_cache.clone()),
            )),
            raw_cache,
            disk_cache: None,
            range_coalescer: Arc::new(crate::coalescer::RemoteRangeCoalescer::from_env(
                range_gap_threshold_bytes(),
                MAX_COALESCED_SPAN,
            )),
            upstream_limiter,
            heavy_cpu_sem: Arc::new(tokio::sync::Semaphore::new(heavy_permits)),
            working_mem: Arc::new(cogzilla_raster::WorkingMemoryBudget::unlimited()),
            client,
            cloud_client,
            allowlist,
            custom_ca_certs,
            http_connect_timeout: connect_timeout,
            http_read_timeout: read_timeout,
            s3_cfg: Some(S3Config::from_env_full()),
            #[cfg(test)]
            gcs_cfg: None,
            metrics: Arc::new(IoMetrics::default()),
            remote_cache_ttl,
            invalidation_epoch: Arc::new(AtomicU64::new(0)),
            invalidation_log: Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
        }
    }

    fn build_http_client(
        allowlist: &Arc<crate::allowlist::UrlAllowlist>,
        connect_timeout: Duration,
        read_timeout: Duration,
        custom_ca_certs: &[reqwest::Certificate],
    ) -> reqwest::Client {
        let gdal_headers = build_gdal_http_headers(allowlist);
        let redirect_allowlist = Arc::clone(allowlist);
        let mut client_builder = apply_custom_ca_certs(
            reqwest::Client::builder()
                .pool_max_idle_per_host(64)
                .tcp_nodelay(true)
                .connect_timeout(connect_timeout)
                .read_timeout(read_timeout)
                .redirect(reqwest::redirect::Policy::custom(move |attempt| {
                    if attempt.previous().len() >= 10 {
                        return attempt.error("too many HTTP redirects");
                    }
                    if let Err(e) = redirect_allowlist.check_url(attempt.url().as_str()) {
                        return attempt.error(e);
                    }
                    attempt.follow()
                })),
            custom_ca_certs,
        );
        if !gdal_headers.is_empty() {
            client_builder = client_builder.default_headers(gdal_headers);
        }
        #[allow(clippy::expect_used)]
        client_builder
            .build()
            .expect("invariant: reqwest HTTP client builder with static TLS config")
    }

    fn build_cloud_http_client(
        connect_timeout: Duration,
        read_timeout: Duration,
        custom_ca_certs: &[reqwest::Certificate],
    ) -> reqwest::Client {
        let client_builder = apply_custom_ca_certs(
            reqwest::Client::builder()
                .pool_max_idle_per_host(64)
                .tcp_nodelay(true)
                .connect_timeout(connect_timeout)
                .read_timeout(read_timeout)
                .redirect(reqwest::redirect::Policy::none()),
            custom_ca_certs,
        );
        #[allow(clippy::expect_used)]
        client_builder
            .build()
            .expect("invariant: reqwest cloud HTTP client builder with static TLS config")
    }

    /// Add one or more PEM-encoded root CA certificates to both the public HTTP
    /// client and the S3/cloud HTTP client, rebuilding both clients so outbound
    /// HTTPS requests trust the supplied CA(s) alongside the compiled-in web roots.
    pub fn with_extra_ca_pem(mut self, pem: &[u8]) -> Result<Self, IoError> {
        let parsed = parse_pem_ca_certs(pem).map_err(|e| {
            IoError::Transport(format!("failed to parse PEM CA certificates: {e}"))
        })?;
        self.custom_ca_certs.extend(parsed);
        self.client = Self::build_http_client(
            &self.allowlist,
            self.http_connect_timeout,
            self.http_read_timeout,
            &self.custom_ca_certs,
        );
        self.cloud_client = Self::build_cloud_http_client(
            self.http_connect_timeout,
            self.http_read_timeout,
            &self.custom_ca_certs,
        );
        Ok(self)
    }

    /// Replace this store's URL/path allowlist and rebuild the outbound HTTP client's
    /// redirect-policy hook so redirects enforce the new policy as well.
    pub fn with_allowlist(mut self, allowlist: crate::allowlist::UrlAllowlist) -> Self {
        let allowlist = Arc::new(allowlist);
        self.client = Self::build_http_client(
            &allowlist,
            self.http_connect_timeout,
            self.http_read_timeout,
            &self.custom_ca_certs,
        );
        self.allowlist = allowlist;
        self
    }

    /// This store's configured URL/path allowlist.
    pub fn allowlist(&self) -> &crate::allowlist::UrlAllowlist {
        &self.allowlist
    }

    /// Disable cross-request remote range coalescing (useful in tests that assert exact per-block
    /// upstream request counts against `AimdLimiter`).
    pub fn without_range_coalescing(mut self) -> Self {
        self.range_coalescer = Arc::new(crate::coalescer::RemoteRangeCoalescer::new(
            Duration::ZERO,
            range_gap_threshold_bytes(),
            MAX_COALESCED_SPAN,
        ));
        self
    }

    #[cfg(test)]
    pub(crate) fn with_range_coalesce_window(mut self, window: Duration) -> Self {
        self.range_coalescer = Arc::new(crate::coalescer::RemoteRangeCoalescer::new(
            window,
            range_gap_threshold_bytes(),
            MAX_COALESCED_SPAN,
        ));
        self
    }

    /// Attach a shared transient [`cogzilla_raster::WorkingMemoryBudget`] to this store (#1746).
    pub fn with_working_mem(
        mut self,
        budget: Arc<cogzilla_raster::WorkingMemoryBudget>,
    ) -> Self {
        self.working_mem = budget;
        self
    }

    /// Run a heavy synchronous CPU closure on Tokio's blocking pool gated by `heavy_cpu_sem`
    /// (`num_cpus` permits) so large blocks, full-dataset statistics, and large bbox crops never stall
    /// Tokio's async I/O reactor threads or oversubscribe the blocking pool.
    pub async fn run_heavy_cpu<F, R>(&self, f: F) -> Result<R, IoError>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let permit = self
            .heavy_cpu_sem
            .clone()
            .acquire_owned()
            .await
            .map_err(|e| IoError::Fs(std::io::Error::other(format!("heavy CPU semaphore closed: {e}"))))?;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            f()
        })
        .await
        .map_err(|e| IoError::Fs(std::io::Error::other(format!("heavy CPU task failed: {e}"))))
    }

    /// Attach a persistent tier-2 compressed-block disk cache for remote S3/HTTP sources.
    pub fn with_disk_cache(mut self, disk_cache: Arc<DiskBlockCache>) -> Self {
        self.disk_cache = Some(disk_cache);
        self
    }

    #[inline(always)]
    fn uri_tick(&self) -> u64 {
        self.inner.uri_budget.touch()
    }

    /// Number of currently cached opened-COG URI entries.
    pub fn open_uri_count(&self) -> usize {
        self.inner.datasets_by_uri.len()
    }

    fn open_local_cog_for_path(&self, path: &Path) -> Result<Arc<OpenedCog>, IoError> {
        let uri = path.to_string_lossy().to_string();
        let source = CogSource::open_local(path)?;
        let meta = source
            .local_metadata()?
            .ok_or_else(|| IoError::Fs(std::io::Error::other("missing local file descriptor")))?;
        let index = parse_local_cog(&source)?;
        let id = next_dataset_id();
        let sparse_fill = default_sparse_fill(&index);
        let n_ifds = index.ifds.len();
        Ok(Arc::new(OpenedCog {
            id,
            source_id: id,
            sparse_fill,
            uri,
            index: Arc::new(index),
            validator: None,
            wgs84_bounds: std::sync::OnceLock::new(),
            physical_indices: Arc::from_iter((0..n_ifds).map(|_| std::sync::OnceLock::new())),
            source: Some(source),
            freshness: Some(SourceFreshness::Local {
                path: path.to_path_buf(),
                len: meta.len(),
                mtime: meta.modified().ok(),
                inode: file_inode(&meta),
            }),
        }))
    }

    pub fn register_local(
        &self,
        name: impl Into<String>,
        path: impl AsRef<Path>,
    ) -> Result<Arc<OpenedCog>, IoError> {
        let cog = self.open_local_cog_for_path(path.as_ref())?;
        let uri = cog.uri.clone();
        self.inner.datasets_by_name.insert(name.into(), cog.clone());
        self.inner.datasets_by_uri.insert(
            uri,
            OpenSlot::Ready {
                cog: cog.clone(),
                last_used: AtomicU64::new(self.uri_tick()),
            },
        );
        Ok(cog)
    }

    /// The COG as read with `nodata` in place of its own `GDAL_NODATA` (GDAL's nodata override,
    /// which TiTiler's `?nodata=` is): pixels equal to `nodata` are masked and pixels equal to
    /// the file's own nodata become valid data. Returns `cog` itself when there is no override or
    /// it matches the file's nodata. The view has its own id, so its decoded blocks are cached
    /// apart from the file's; views are kept per `(cog, nodata)` in a bounded LRU cache.
    pub fn with_nodata(&self, cog: &Arc<OpenedCog>, nodata: Option<f64>) -> Arc<OpenedCog> {
        self.with_nodata_exact(cog, nodata, None, None)
    }

    /// Like [`Self::with_nodata`], preserving exact `i64`/`u64` integer tokens above `2^53`
    /// (parsed directly from the query string before `f64` conversion) so `Int64`/`UInt64`
    /// nodata overrides never round to an adjacent integer ID (#1681).
    pub fn with_nodata_exact(
        &self,
        cog: &Arc<OpenedCog>,
        nodata: Option<f64>,
        exact_i64: Option<i64>,
        exact_u64: Option<u64>,
    ) -> Arc<OpenedCog> {
        let Some(nd) = nodata else { return cog.clone() };
        // NaN is no data whatever the file says, so a NaN override over no nodata is no change.
        // The file's value is compared at full f64/64-bit integer precision so large integer
        // nodata overrides (> 2^24 and > 2^53) are never rounded.
        let nd_i64 = exact_i64.or_else(|| cogzilla_raster::exact_i64_from_f64(nd));
        let nd_u64 = exact_u64.or_else(|| cogzilla_raster::exact_u64_from_f64(nd));
        let same = match cog.index.nodata_f64.or(cog.index.nodata.map(f64::from)) {
            Some(own) => {
                (own == nd || (own.is_nan() && nd.is_nan()))
                    && cog.index.nodata_i64 == nd_i64
                    && cog.index.nodata_u64 == nd_u64
            }
            None => nd.is_nan(),
        };
        if same {
            return cog.clone();
        }
        let key = (
            cog.id,
            if nd.is_nan() { f64::NAN.to_bits() } else { nd.to_bits() },
            nd_i64,
            nd_u64,
        );
        if let Some(v) = self.inner.nodata_views.get(&key) {
            return v;
        }
        // GDAL fills an unwritten tile with the file's nodata (0 with none); under the override
        // that is data unless it is NaN or the override itself. A mask or alpha band still
        // leaves such tiles transparent, so they are left as no data there.
        let fill = cog.index.nodata_f64.or(cog.index.nodata.map(f64::from)).unwrap_or(0.0);
        let masked = cog.index.ifds.iter().any(|ifd| {
            ifd.mask_ifd.is_some()
                || cogzilla_codec::alpha_channel_index(ifd.samples_per_pixel as usize, &ifd.extra_samples).is_some()
        });
        let fill_i64 = cog
            .index
            .nodata_i64
            .or_else(|| (cog.index.nodata_f64.is_none() && cog.index.nodata.is_none()).then_some(0));
        let fill_u64 = cog
            .index
            .nodata_u64
            .or_else(|| (cog.index.nodata_f64.is_none() && cog.index.nodata.is_none()).then_some(0));
        let fill_matches_override = (fill == nd || (fill.is_nan() && nd.is_nan()))
            && fill_i64 == nd_i64
            && fill_u64 == nd_u64;
        let sparse_fill = (!fill.is_nan() && !fill_matches_override && !masked).then_some(fill);
        let mut index = (*cog.index).clone();
        index.nodata = Some(nd as f32);
        index.nodata_f64 = Some(nd);
        index.nodata_i64 = nd_i64;
        index.nodata_u64 = nd_u64;
        let view = Arc::new(OpenedCog {
            id: next_dataset_id(),
            source_id: cog.source_id,
            sparse_fill,
            uri: cog.uri.clone(),
            index: Arc::new(index),
            validator: cog.validator.clone(),
            wgs84_bounds: cog
                .wgs84_bounds
                .get()
                .copied()
                .map(std::sync::OnceLock::from)
                .unwrap_or_default(),
            physical_indices: cog.physical_indices.clone(),
            source: cog.source.clone(),
            freshness: cog.freshness.as_ref().map(SourceFreshness::snapshot),
        });
        self.inner.nodata_views.get_or_insert(key, view)
    }

    /// Return a memoized view of `cog` with an external RPC00B sensor model attached (e.g. from
    /// STAC `rpc:*` metadata or `.RPB` sidecar). Repeated calls with the same `(cog.id, rpc)`
    /// return the same `Arc<OpenedCog>` and `id`, so decoded block caches, raw caches, range
    /// coalescers, and downstream CRS/nodata caches all hit across requests (#1225).
    pub fn with_rpc(
        &self,
        cog: &Arc<OpenedCog>,
        rpc: cogzilla_tiff::RpcCoeffs,
    ) -> Arc<OpenedCog> {
        if !cogzilla_tiff::rpc::rpc_is_valid(&rpc) {
            return cog.clone();
        }
        if cog.index.rpc.as_deref() == Some(&rpc) {
            return cog.clone();
        }
        let key = RpcViewKey::new(cog.id, &rpc);
        if let Some(v) = self.inner.rpc_views.get(&key) {
            return v;
        }
        let mut index = (*cog.index).clone();
        index.attach_rpc(rpc);
        let view = Arc::new(OpenedCog {
            id: next_dataset_id(),
            source_id: cog.source_id,
            sparse_fill: cog.sparse_fill,
            uri: cog.uri.clone(),
            index: Arc::new(index),
            validator: cog.validator.clone(),
            wgs84_bounds: std::sync::OnceLock::new(),
            physical_indices: cog.physical_indices.clone(),
            source: cog.source.clone(),
            freshness: cog.freshness.as_ref().map(SourceFreshness::snapshot),
        });
        self.inner.rpc_views.get_or_insert(key, view)
    }

    fn sparse_tile(&self, cog: &OpenedCog, ifd_idx: usize) -> Option<Arc<DecodedTile>> {
        sparse_tile_for_cog(&self.cache, cog, ifd_idx)
    }

    pub fn get_registered(&self, name: &str) -> Option<Arc<OpenedCog>> {
        self.inner.datasets_by_name.get(name).map(|v| v.clone())
    }

    /// Look up a dataset registered via [`Self::register_local`] and validate its backing file's
    /// `stat(len, mtime, inode)` freshness — identical to dynamically opened local COGs.
    ///
    /// When the backing file has changed on disk, this evicts stale URI/view entries, advances
    /// `invalidation_epoch` (so downstream tile caches flush stale tiles), reopens the COG with a
    /// fresh `OpenedCog::id` (so old and new decoded blocks are never mixed), and updates the
    /// registration in place. If the file was truncated to an invalid TIFF or deleted, this still
    /// advances `invalidation_epoch` and returns `Err(...)` while keeping the registration name so
    /// subsequent requests notice if the file is later restored.
    pub fn get_registered_fresh(&self, name: &str) -> Result<Option<Arc<OpenedCog>>, IoError> {
        let Some(cog) = self.inner.datasets_by_name.get(name).map(|v| v.clone()) else {
            return Ok(None);
        };
        let Some(SourceFreshness::Local {
            path,
            len,
            mtime,
            inode,
        }) = cog.freshness.as_ref()
        else {
            return Ok(Some(cog));
        };
        let meta = match std::fs::metadata(path) {
            Ok(m) => m,
            Err(e) => {
                self.invalidate_registered_cog(&cog);
                return Err(IoError::Fs(e));
            }
        };
        let same = meta.len() == *len
            && meta.modified().ok() == *mtime
            && file_inode(&meta) == *inode;
        if same {
            return Ok(Some(cog));
        }

        // File changed on disk: invalidate old views/URI cache and unconditionally advance
        // `invalidation_epoch` before attempting reopen so TileCache never serves stale tiles
        // even if the new file fails TIFF header parsing (e.g. truncated in place).
        self.invalidate_registered_cog(&cog);
        let reopened = self.open_local_cog_for_path(path)?;
        let uri = reopened.uri.clone();
        self.inner
            .datasets_by_name
            .insert(name.to_string(), reopened.clone());
        self.inner.datasets_by_uri.insert(
            uri,
            OpenSlot::Ready {
                cog: reopened.clone(),
                last_used: AtomicU64::new(self.uri_tick()),
            },
        );
        Ok(Some(reopened))
    }

    fn invalidate_registered_cog(&self, cog: &OpenedCog) {
        let _ = self.inner.datasets_by_uri.remove_if(&cog.uri, |_, slot| {
            matches!(slot, OpenSlot::Ready { cog: c, .. } if c.id == cog.id)
        });
        self.inner
            .nodata_views
            .retain(|_, v| v.source_id != cog.source_id);
        self.inner
            .rpc_views
            .retain(|_, v| v.source_id != cog.source_id);
        self.record_invalidation(None);
    }

    fn record_invalidation(&self, source: Option<InvalidatedSource>) {
        // Hold the log lock across the epoch bump so entries are appended in strictly
        // monotonic epoch order and `drain_invalidations_since` never observes a gap.
        let mut log = self
            .invalidation_log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ep = self.invalidation_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        if log.len() >= INVALIDATION_LOG_CAP {
            log.pop_front();
        }
        log.push_back((ep, source));
    }

    /// Return all invalidations recorded after `seen_epoch` so downstream caches can evict only
    /// affected URIs/datasets instead of flushing every dataset's tiles (#1224).
    pub fn drain_invalidations_since(&self, seen_epoch: u64) -> InvalidationDelta {
        let log = self
            .invalidation_log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cur = self.invalidation_epoch.load(Ordering::Acquire);
        if cur == seen_epoch {
            return InvalidationDelta::None;
        }
        // If the log overflowed past `seen_epoch + 1`, fall back to a full flush.
        let Some(&(oldest_ep, _)) = log.front() else {
            return InvalidationDelta::FullFlush { new_epoch: cur };
        };
        if oldest_ep > seen_epoch.saturating_add(1) {
            return InvalidationDelta::FullFlush { new_epoch: cur };
        }
        let mut sources = Vec::new();
        for (ep, entry) in log.iter() {
            if *ep <= seen_epoch {
                continue;
            }
            match entry {
                None => return InvalidationDelta::FullFlush { new_epoch: cur },
                Some(src) => sources.push(src.clone()),
            }
        }
        InvalidationDelta::Scoped {
            new_epoch: cur,
            sources,
        }
    }

    /// Evict a cached URI (optionally only if its `OpenedCog::id` matches `expected_id`) and
    /// advance `invalidation_epoch` so downstream caches flush stale rendered tiles.
    ///
    /// When `expected_id` is `None`, also removes any active `OpenSlot::InFlight` slot so
    /// post-invalidation callers start a fresh open instead of joining the pre-invalidation
    /// flight (existing waiters still wake from the removed `Arc<OpenFlight>`).
    pub fn invalidate_uri(&self, uri: &str, expected_id: Option<u64>) {
        let removed = match expected_id {
            Some(id) => self
                .inner
                .datasets_by_uri
                .remove_if(uri, |_, slot| matches!(slot, OpenSlot::Ready { cog, .. } if cog.id == id))
                .map(|(_, slot)| slot),
            None => self.inner.datasets_by_uri.remove(uri).map(|(_, slot)| slot),
        };
        if let Some(OpenSlot::Ready { cog, .. }) = removed {
            self.inner
                .nodata_views
                .retain(|_, v| v.source_id != cog.source_id);
            self.inner
                .rpc_views
                .retain(|_, v| v.source_id != cog.source_id);
            // Drop orphaned decoded & raw blocks for this old dataset id (#1224).
            self.cache.evict_dataset(cog.id);
            self.raw_cache.evict_dataset(cog.id);
            self.record_invalidation(Some(InvalidatedSource {
                uri: uri.to_string(),
                dataset_id: cog.id,
                source_id: cog.source_id,
            }));
        } else if expected_id.is_none() {
            // Even if the URI was `InFlight` or absent, record a scoped invalidation so any
            // in-flight open or downstream encoded tile cache cannot publish stale data.
            self.record_invalidation(Some(InvalidatedSource {
                uri: uri.to_string(),
                dataset_id: 0,
                source_id: 0,
            }));
        }
    }

    /// Evict all cached `OpenedCog` and `InFlight` entries and advance `invalidation_epoch`.
    /// Existing in-flight waiters still wake when their `Arc<OpenFlight>` completes, while
    /// post-clear callers immediately start fresh opens.
    pub fn clear_open_uris(&self) {
        self.inner.datasets_by_uri.clear();
        self.inner.nodata_views.clear();
        self.inner.rpc_views.clear();
        self.record_invalidation(None);
        if let Some(ref dc) = self.disk_cache {
            dc.clear();
        }
    }

    /// Validate a cached `OpenedCog` against its backing source.
    /// - Local files: one `stat()` checking `(len, mtime, inode)` (~1–2 µs); returns `Err(NotFound)`
    ///   if deleted or `Ok(false)` if modified.
    /// - Remote HTTP and cloud (`s3://`, `gs://`, `az://`, `abfs(s)://`) objects: zero network
    ///   calls within `remote_cache_ttl`; once TTL elapses, sends conditional `If-None-Match` /
    ///   `If-Modified-Since` (or expires if the origin sent no validator).
    async fn is_cached_cog_fresh(&self, uri: &str, cog: &Arc<OpenedCog>) -> Result<bool, IoError> {
        let Some(freshness) = cog.freshness.as_ref() else {
            return Ok(true);
        };
        match freshness {
            SourceFreshness::Local {
                path,
                len,
                mtime,
                inode,
            } => match std::fs::metadata(path) {
                Ok(meta) => {
                    let same = meta.len() == *len
                        && meta.modified().ok() == *mtime
                        && file_inode(&meta) == *inode;
                    if !same {
                        self.invalidate_uri(uri, Some(cog.id));
                    }
                    Ok(same)
                }
                Err(e) => {
                    self.invalidate_uri(uri, Some(cog.id));
                    Err(IoError::Fs(e))
                }
            },
            SourceFreshness::Remote {
                store_id: _,
                validator,
                opened_at,
                last_checked_ms,
                revalidate_lock,
            } => {
                let ttl_ms = self.remote_cache_ttl.as_millis() as u64;
                let now_ms = opened_at.elapsed().as_millis() as u64;
                let prev_ms = last_checked_ms.load(Ordering::Acquire);
                if ttl_ms > 0 && now_ms.saturating_sub(prev_ms) < ttl_ms {
                    return Ok(true);
                }
                // Singleflight TTL revalidation: serialize concurrent waiters and re-check TTL
                // (and whether this cog was already invalidated) after acquiring the lock.
                let _guard = revalidate_lock.lock().await;
                let now_ms = opened_at.elapsed().as_millis() as u64;
                let prev_ms = last_checked_ms.load(Ordering::Acquire);
                if ttl_ms > 0 && now_ms.saturating_sub(prev_ms) < ttl_ms {
                    return Ok(true);
                }
                let still_cached = self
                    .inner
                    .datasets_by_uri
                    .get(uri)
                    .is_some_and(|slot| matches!(&*slot, OpenSlot::Ready { cog: c, .. } if c.id == cog.id));
                if !still_cached {
                    return Ok(false);
                }
                if validator.etag.is_some() || validator.last_modified.is_some() {
                    let src = self.resolve_cog_source(cog)?;
                    match src.revalidate_remote(validator).await {
                        Ok(true) => {
                            last_checked_ms.store(
                                opened_at.elapsed().as_millis() as u64,
                                Ordering::Release,
                            );
                            Ok(true)
                        }
                        Ok(false) => {
                            self.invalidate_uri(uri, Some(cog.id));
                            Ok(false)
                        }
                        Err(e) => {
                            self.invalidate_uri(uri, Some(cog.id));
                            Err(e)
                        }
                    }
                } else {
                    self.invalidate_uri(uri, Some(cog.id));
                    Ok(false)
                }
            }
        }
    }

    /// Validate freshness of any already-cached URIs in `uris` (without opening uncached ones).
    ///
    /// Returns [`crate::UriFreshness::Fresh`] only when every URI in `uris` was resident and
    /// confirmed fresh, [`crate::UriFreshness::Changed`] if any URI changed (and was invalidated),
    /// or [`crate::UriFreshness::Unknown`] if any URI was absent/evicted from `datasets_by_uri`.
    pub async fn ensure_uris_fresh(
        &self,
        uris: &[String],
    ) -> Result<crate::UriFreshness, IoError> {
        let mut any_changed = false;
        let mut any_unknown = false;
        for uri in uris {
            let cached_hit = self.inner.datasets_by_uri.get(uri).and_then(|existing| {
                if let OpenSlot::Ready { cog, .. } = existing.value() {
                    Some(cog.clone())
                } else {
                    None
                }
            });
            if let Some(cog) = cached_hit {
                if !self.is_cached_cog_fresh(uri, &cog).await? {
                    any_changed = true;
                }
            } else {
                any_unknown = true;
            }
        }
        if any_changed {
            Ok(crate::UriFreshness::Changed)
        } else if any_unknown {
            Ok(crate::UriFreshness::Unknown)
        } else {
            Ok(crate::UriFreshness::Fresh)
        }
    }

    fn open_source_unchecked(&self, uri: &str) -> Result<CogSource, IoError> {
        CogSource::open_remote_with_caches(
            uri,
            if is_cloud_scheme(uri) {
                self.cloud_client.clone()
            } else {
                self.client.clone()
            },
            self.s3_cfg.clone(),
            self.metrics.clone(),
            self.limiter_for_uri(uri),
            crate::backend::CloudAuthCaches {
                dynamic_creds: self.inner.dynamic_creds.clone(),
                gcs_token_cache: self.inner.gcs_token_cache.clone(),
                azure_token_cache: self.inner.azure_token_cache.clone(),
            },
        )
    }

    /// Open a ranged [`CogSource`] for any allowed local, HTTP(S), S3, GCS, or Azure URI using
    /// this store's configured HTTP clients, credentials cache, metrics, and AIMD limiter.
    pub fn open_source(&self, uri: &str) -> Result<CogSource, IoError> {
        self.allowlist.check_url(uri)?;
        self.open_source_unchecked(uri)
    }

    /// Open (or fetch from metadata cache) any local path, `file://`, `http(s)://`, or `s3://` COG.
    /// Singleflight-deduplicated so a 32-tile cold burst against a new S3 COG issues only 1 header GET.
    pub async fn open_uri(&self, uri: &str) -> Result<Arc<OpenedCog>, IoError> {
        self.allowlist.check_url(uri)?;
        loop {
            let cached_hit = self.inner.datasets_by_uri.get(uri).and_then(|existing| {
                if let OpenSlot::Ready { cog, last_used } = existing.value() {
                    last_used.store(self.uri_tick(), Ordering::Relaxed);
                    Some(cog.clone())
                } else {
                    None
                }
            });
            if let Some(cog) = cached_hit {
                if self.is_cached_cog_fresh(uri, &cog).await? {
                    return Ok(cog);
                }
                continue;
            }

            let (wait_flight, ready_hit, own_flight) = {
                use dashmap::mapref::entry::Entry;
                match self.inner.datasets_by_uri.entry(uri.to_string()) {
                    Entry::Occupied(occ) => match occ.get() {
                        OpenSlot::Ready { cog, last_used } => {
                            last_used.store(self.uri_tick(), Ordering::Relaxed);
                            (None, Some(cog.clone()), None)
                        }
                        OpenSlot::InFlight(f) => (Some(f.clone()), None, None),
                    },
                    Entry::Vacant(vac) => {
                        let f = Arc::new(OpenFlight::new());
                        vac.insert(OpenSlot::InFlight(f.clone()));
                        (None, None, Some(f))
                    }
                }
            };
            if let Some(cog) = ready_hit {
                if self.is_cached_cog_fresh(uri, &cog).await? {
                    return Ok(cog);
                }
                continue;
            }

            if let Some(flight) = wait_flight {
                let fut = flight.notify.notified();
                tokio::pin!(fut);
                fut.as_mut().enable();
                if let Some(outcome) = flight.take_outcome() {
                    return outcome.map_err(IoError::Shared);
                }
                match self.inner.datasets_by_uri.get(uri) {
                    Some(existing) => match existing.value() {
                        OpenSlot::Ready { cog, last_used } => {
                            last_used.store(self.uri_tick(), Ordering::Relaxed);
                            return Ok(cog.clone());
                        }
                        OpenSlot::InFlight(cur_f) if !Arc::ptr_eq(cur_f, &flight) => continue,
                        OpenSlot::InFlight(_) => {}
                    },
                    None => {
                        if let Some(outcome) = flight.take_outcome() {
                            return outcome.map_err(IoError::Shared);
                        }
                        continue;
                    }
                }
                {
                    let _upstream_wait = crate::allowlist::is_remote_uri(uri)
                        .then(crate::upstream_wait::track_upstream_wait);
                    fut.await;
                }
                if let Some(outcome) = flight.take_outcome() {
                    return outcome.map_err(IoError::Shared);
                }
                continue;
            }

            // We own the cold open; ensure abort on cancellation (leaving outcome == None so a
            // waiter takes over), while explicit open errors broadcast Err(Arc<IoError>) in 1 RTT.
            struct OpenAbortGuard<'a> {
                map: &'a DashMap<String, OpenSlot, ahash::RandomState>,
                uri: String,
                flight: Arc<OpenFlight>,
                done: bool,
            }
            impl Drop for OpenAbortGuard<'_> {
                fn drop(&mut self) {
                    if !self.done {
                        let _ = self.map.remove_if(
                            &self.uri,
                            |_, v| matches!(v, OpenSlot::InFlight(cur) if Arc::ptr_eq(cur, &self.flight)),
                        );
                        // Always wake enrolled waiters even if `invalidate_uri`/`clear_open_uris`
                        // already detached the map slot before this owner was cancelled (#1626).
                        self.flight.notify.notify_waiters();
                    }
                }
            }
            let Some(my_flight) = own_flight else {
                continue;
            };
            let mut open_guard = OpenAbortGuard {
                map: &self.inner.datasets_by_uri,
                uri: uri.to_string(),
                flight: my_flight.clone(),
                done: false,
            };
            let start_epoch = self.invalidation_epoch.load(Ordering::Acquire);

            let open_res: Result<Arc<OpenedCog>, IoError> = async {
                let source = self.open_source_unchecked(uri)?;

                let (index, freshness) = match &source {
                    CogSource::LocalFile { .. } => {
                        let local_path = crate::backend::resolve_local_or_reject_scheme(uri)?;
                        let meta = source.local_metadata()?.ok_or_else(|| {
                            IoError::Fs(std::io::Error::other("missing local file descriptor"))
                        })?;
                        let idx = parse_local_cog(&source)?;
                        let fresh = SourceFreshness::Local {
                            path: std::path::PathBuf::from(local_path),
                            len: meta.len(),
                            mtime: meta.modified().ok(),
                            inode: file_inode(&meta),
                        };
                        (idx, fresh)
                    }
                    CogSource::RemoteS3 { .. }
                    | CogSource::RemoteHttp { .. }
                    | CogSource::RemoteGcs { .. }
                    | CogSource::RemoteAzure { .. } => {
                        // Speculative 128 KiB single-RTT header read for COGs; if any IFD or tag
                        // array lies further in the file (e.g. non-COG GeoTIFFs with trailing IFDs),
                        // jump directly to its offset with a bounded range request instead of
                        // downloading the intervening pixel data.
                        let first_resp = source
                            .fetch_range_with_meta(0, INITIAL_HEADER_FETCH_BYTES, None)
                            .await?;
                        let validator = crate::backend::RemoteValidator {
                            etag: first_resp.etag,
                            last_modified: first_resp.last_modified,
                        };
                        let source_ref = &source;
                        let validator_ref = &validator;
                        let idx = parse_cog_with_growing_header(
                            first_resp.bytes.to_vec(),
                            |fetch_start, fetch_end| async move {
                                Ok(source_ref
                                    .fetch_range_with_meta(
                                        fetch_start,
                                        fetch_end,
                                        Some(validator_ref),
                                    )
                                    .await?
                                    .bytes)
                            },
                        )
                        .await?;
                        let fresh = SourceFreshness::Remote {
                            store_id: self.store_id(),
                            validator,
                            opened_at: std::time::Instant::now(),
                            last_checked_ms: AtomicU64::new(0),
                            revalidate_lock: tokio::sync::Mutex::new(()),
                        };
                        (idx, fresh)
                    }
                };

                let id = next_dataset_id();
                let sparse_fill = default_sparse_fill(&index);
                let validator = match &freshness {
                    SourceFreshness::Remote { validator, .. } => Some(validator.clone()),
                    SourceFreshness::Local { .. } => None,
                };
                let n_ifds = index.ifds.len();
                Ok(Arc::new(OpenedCog {
                    id,
                    source_id: id,
                    sparse_fill,
                    uri: uri.to_string(),
                    index: Arc::new(index),
                    validator,
                    wgs84_bounds: std::sync::OnceLock::new(),
                    physical_indices: Arc::from_iter(
                        (0..n_ifds).map(|_| std::sync::OnceLock::new()),
                    ),
                    source: Some(source),
                    freshness: Some(freshness),
                }))
            }
            .await;

            open_guard.done = true;
            match open_res {
                Ok(cog) => {
                    my_flight.set_outcome(Ok(cog.clone()));
                    // Atomically transition `InFlight(my_flight) -> Ready(cog)` only while this
                    // exact flight still owns the URI slot and no invalidation/clear occurred.
                    let mut published = false;
                    if let dashmap::mapref::entry::Entry::Occupied(mut occ) =
                        self.inner.datasets_by_uri.entry(uri.to_string())
                        && matches!(occ.get(), OpenSlot::InFlight(cur) if Arc::ptr_eq(cur, &my_flight))
                    {
                        if self.invalidation_epoch.load(Ordering::Acquire) == start_epoch {
                            occ.insert(OpenSlot::Ready {
                                cog: cog.clone(),
                                last_used: AtomicU64::new(self.uri_tick()),
                            });
                            published = true;
                        } else {
                            occ.remove();
                        }
                    }
                    my_flight.notify.notify_waiters();
                    if published && self.inner.datasets_by_uri.len() > self.max_open_uris() {
                        self.inner.uri_budget.evict_to_budget(self);
                    }
                    return Ok(cog);
                }
                Err(err) => {
                    let shared = Arc::new(err);
                    // Set outcome before removing the InFlight entry so no waiter can observe
                    // `None` in both the map and `take_outcome()`.
                    my_flight.set_outcome(Err(shared.clone()));
                    let removed = self.inner.datasets_by_uri.remove_if(uri, |_, v| {
                        matches!(v, OpenSlot::InFlight(cur) if Arc::ptr_eq(cur, &my_flight))
                    });
                    my_flight.notify.notify_waiters();
                    if let Some((_, OpenSlot::InFlight(f))) = removed
                        && !Arc::ptr_eq(&f, &my_flight)
                    {
                        f.set_outcome(Err(shared.clone()));
                        f.notify.notify_waiters();
                    }
                    return Err(IoError::Shared(shared));
                }
            }
        }
    }

    /// Synchronous fast path for fully cached blocks or a single local `pread` miss.
    /// Returns `Ok(Some(blocks))` if satisfied immediately without awaiting; `Ok(None)` if async I/O
    /// or multi-block parallel decoding is needed.
    pub fn try_get_blocks_sync(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Option<Vec<Option<Arc<DecodedTile>>>>, IoError> {
        let ifd = &cog.index.ifds[ifd_idx];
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
                ifd_idx: ifd_idx as u16,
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
            match self.cache.acquire(key) {
                LookupResult::Hit(hit) => out[slot] = Some(hit),
                LookupResult::Owner(flight) => {
                    let guard = self.cache.guard(key, flight);
                    let rows = ifd.block_height(tile_idx);
                    let decode_res: Result<DecodedTile, IoError> = (|| {
                        let Some(bytes) = cog_src.read_local_exact(offset, count)? else {
                            return Err(IoError::Tiff(TiffError::NeedMoreBytes {
                                required: offset.saturating_add(count as u64),
                                available: 0,
                            }));
                        };
                        let mut decoded = decode_tile_rows_for_mode::<true>(
                            &bytes,
                            ifd,
                            cog.index.byte_order,
                            cog_tile_nodata(&cog.index),
                            Some(tile_idx),
                            rows,
                        )?;
                        let mut decoded_mask_cache = HashMap::new();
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
                    let decoded = match decode_res {
                        Ok(d) => d,
                        Err(e) => {
                            let shared = Arc::new(e);
                            guard.fail(shared.clone());
                            return Err(IoError::Shared(shared));
                        }
                    };
                    let arc = Arc::new(decoded);
                    guard.complete(arc.clone());
                    out[slot] = Some(arc);
                }
                LookupResult::Wait(_) => {
                    return Ok(None);
                }
            }
        }

        Ok(Some(out))
    }

    /// Async path: satisfies any mix of cache hits, singleflight waiters, local mmap,
    /// and coalesced concurrent remote HTTP/S3 Range requests!
    pub async fn get_blocks(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
        self.get_blocks_inner::<true>(cog, ifd_idx, tile_indices).await
    }

    /// Like [`Self::get_blocks`], but skips internal 1-bit mask and `ExtraSamples` alpha zeroing
    /// so `return_mask=false` preserves raw underlying RGB/band samples (#620). Cached under a
    /// distinct `BlockKey` namespace (`ifd_idx | 0x8000`) so it never pollutes masked tiles.
    pub async fn get_blocks_unmasked(
        &self,
        cog: &OpenedCog,
        ifd_idx: usize,
        tile_indices: &[Option<u32>],
    ) -> Result<Vec<Option<Arc<DecodedTile>>>, IoError> {
        self.get_blocks_inner::<false>(cog, ifd_idx, tile_indices).await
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
        let tile_coords = pick_strided_coords(ifd.tiles_across, ifd.tiles_down, max_tiles.clamp(1, 64));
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
                .filter_map(|&b| {
                    (b >= 1 && b <= ifd.samples_per_pixel).then_some(b - 1)
                })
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
        let ifd = &cog.index.ifds[ifd_idx];
        validate_block_request_caps(ifd, tile_indices.iter().flatten().copied())?;

        // Fast path: if local or already warm in cache, zero async overhead!
        if APPLY_MASK
            && let Some(fast) = self.try_get_blocks_sync(cog, ifd_idx, tile_indices)?
        {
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
        let ifd = &cog.index.ifds[ifd_idx];
        let mut results: Vec<Option<Arc<DecodedTile>>> = vec![None; tile_indices.len()];
        let mut owned: Vec<OwnedBlockSlot> = Vec::new();
        let mut waiters: Vec<BlockWaiter> = Vec::new();
        let mut seen_owned: HashMap<u32, usize> = HashMap::new();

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
                ifd_idx: if APPLY_MASK {
                    ifd_idx as u16
                } else {
                    (ifd_idx as u16) | 0x8000
                },
                tile_idx,
            };
            match self.cache.acquire(key) {
                LookupResult::Hit(tile) => {
                    results[slot] = Some(tile);
                }
                LookupResult::Owner(flight) => {
                    // Arm the RAII guard immediately before any fallible lookup so warm hits
                    // stay untouched while an out-of-bounds offset still aborts the slot (#1662).
                    let guard = self.cache.guard(key, flight);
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
            self.decode_local_heavy_blocks::<APPLY_MASK>(ctx, owned, results)
                .await
        } else if ctx.num_workers >= 2
            && owned.len() >= 2
            && !ctx.trivial_block
            && ctx.no_sidecar_mask
        {
            self.decode_local_parallel_blocks::<APPLY_MASK>(ctx, owned, results)
                .await
        } else {
            self.decode_local_inline_blocks::<APPLY_MASK>(ctx, owned, results)
        }
    }

    async fn decode_local_heavy_blocks<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        owned: &mut Vec<OwnedBlockSlot>,
        results: &mut [Option<Arc<DecodedTile>>],
    ) -> Result<(), IoError> {
        let decode_meta = Arc::new(clone_for_decode(ctx.ifd));
        let byte_order = ctx.cog.index.byte_order;
        let nodata = cog_tile_nodata(&ctx.cog.index);
        let mut decode_set = tokio::task::JoinSet::new();
        let mut decode_err: Option<IoError> = None;

        for item in owned.drain(..) {
            let rows = ctx.block_rows(item.slot);
            let tidx = ctx.tile_indices.get(item.slot).and_then(|o| *o);
            let sem = self.heavy_cpu_sem.clone();
            let src = ctx.cog_source.clone();
            let meta = decode_meta.clone();
            decode_set.spawn(async move {
                let res: Result<DecodedTile, IoError> = async {
                    let permit = sem.acquire_owned().await.map_err(|e| {
                        IoError::Fs(std::io::Error::other(format!(
                            "heavy CPU semaphore closed: {e}"
                        )))
                    })?;
                    tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        let Some(bytes) = src.read_local_exact(item.offset, item.count)? else {
                            return Err(IoError::Tiff(TiffError::NeedMoreBytes {
                                required: item.offset.saturating_add(item.count as u64),
                                available: 0,
                            }));
                        };
                        Ok::<_, IoError>(decode_tile_rows_for_mode::<APPLY_MASK>(
                            &bytes, &meta, byte_order, nodata, tidx, rows,
                        )?)
                    })
                    .await
                    .map_err(|e| {
                        IoError::Fs(std::io::Error::other(format!(
                            "heavy local decode task failed: {e}"
                        )))
                    })?
                }
                .await;
                match res {
                    Ok(decoded) => {
                        let arc = Arc::new(decoded);
                        if let Some(guard) = item.guard {
                            guard.complete(arc.clone());
                        }
                        Ok::<_, IoError>((item.slot, arc))
                    }
                    Err(e) => {
                        let shared = Arc::new(e);
                        if let Some(guard) = item.guard {
                            guard.fail(shared.clone());
                        }
                        Err(IoError::Shared(shared))
                    }
                }
            });
        }

        while let Some(res) = decode_set.join_next().await {
            match res {
                Ok(Ok((orig_slot, arc))) => results[orig_slot] = Some(arc),
                Ok(Err(e)) => decode_err = Some(e),
                Err(e) => {
                    decode_err = Some(IoError::Fs(std::io::Error::other(format!(
                        "heavy local decode task failed: {e}"
                    ))));
                }
            }
        }
        if let Some(e) = decode_err {
            return Err(e);
        }
        Ok(())
    }

    async fn decode_local_parallel_blocks<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        owned: &mut Vec<OwnedBlockSlot>,
        results: &mut [Option<Arc<DecodedTile>>],
    ) -> Result<(), IoError> {
        let decode_meta = Arc::new(clone_for_decode(ctx.ifd));
        let byte_order = ctx.cog.index.byte_order;
        let nodata = cog_tile_nodata(&ctx.cog.index);
        let mut decode_set = tokio::task::JoinSet::new();
        let mut decode_err: Option<IoError> = None;

        for item in owned.drain(..) {
            if decode_set.len() >= ctx.num_workers
                && let Some(res) = decode_set.join_next().await
            {
                match res {
                    Ok(Ok((s, arc))) => results[s] = Some(arc),
                    Ok(Err(e)) => decode_err = Some(e),
                    Err(e) => {
                        decode_err = Some(IoError::Fs(std::io::Error::other(format!(
                            "local decode task failed: {e}"
                        ))));
                    }
                }
            }
            let rows = ctx.block_rows(item.slot);
            let tidx = ctx.tile_indices.get(item.slot).and_then(|o| *o);
            let src = ctx.cog_source.clone();
            let meta = decode_meta.clone();
            decode_set.spawn(async move {
                let res: Result<DecodedTile, IoError> = (|| {
                    let Some(bytes) = src.read_local_exact(item.offset, item.count)? else {
                        return Err(IoError::Tiff(TiffError::NeedMoreBytes {
                            required: item.offset.saturating_add(item.count as u64),
                            available: 0,
                        }));
                    };
                    Ok(decode_tile_rows_for_mode::<APPLY_MASK>(
                        &bytes, &meta, byte_order, nodata, tidx, rows,
                    )?)
                })();
                match res {
                    Ok(decoded) => {
                        let arc = Arc::new(decoded);
                        if let Some(guard) = item.guard {
                            guard.complete(arc.clone());
                        }
                        Ok::<_, IoError>((item.slot, arc))
                    }
                    Err(e) => {
                        let shared = Arc::new(e);
                        if let Some(guard) = item.guard {
                            guard.fail(shared.clone());
                        }
                        Err(IoError::Shared(shared))
                    }
                }
            });
        }

        while let Some(res) = decode_set.join_next().await {
            match res {
                Ok(Ok((orig_slot, arc))) => {
                    results[orig_slot] = Some(arc);
                }
                Ok(Err(e)) => decode_err = Some(e),
                Err(e) => {
                    decode_err = Some(IoError::Fs(std::io::Error::other(format!(
                        "local decode task failed: {e}"
                    ))));
                }
            }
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
        let mut decoded_mask_cache: HashMap<usize, Vec<u8>> = HashMap::new();
        for item in owned.drain(..) {
            let decode_res: Result<DecodedTile, IoError> = (|| {
                let Some(bytes) = ctx.cog_source.read_local_exact(item.offset, item.count)? else {
                    return Err(IoError::Tiff(TiffError::NeedMoreBytes {
                        required: item.offset.saturating_add(item.count as u64),
                        available: 0,
                    }));
                };
                let rows = ctx.block_rows(item.slot);
                let tidx = ctx.tile_indices.get(item.slot).and_then(|o| *o);
                let mut decoded = decode_tile_rows_for_mode::<APPLY_MASK>(
                    &bytes, ctx.ifd, byte_order, nodata, tidx, rows,
                )?;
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
            let decoded = match decode_res {
                Ok(d) => d,
                Err(e) => {
                    let shared = Arc::new(e);
                    if let Some(guard) = item.guard {
                        guard.fail(shared.clone());
                    }
                    return Err(IoError::Shared(shared));
                }
            };
            let arc = Arc::new(decoded);
            if let Some(guard) = item.guard {
                guard.complete(arc.clone());
            }
            results[item.slot] = Some(arc);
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
        if ctx.no_sidecar_mask && self.range_coalescer.is_enabled() {
            self.fetch_remote_via_coalescer::<APPLY_MASK>(ctx, owned, results)
                .await
        } else {
            self.fetch_remote_coalesced_spans::<APPLY_MASK>(ctx, owned, results)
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
                    dataset_id: ctx.cog.id,
                    ifd_idx: ctx.ifd_idx as u16,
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
                && let Some((key, path)) = dc.lookup_path(&dc_uri, ctx.ifd_idx as u16, tidx)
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
        let spawn_one = |disk_set: &mut tokio::task::JoinSet<_>,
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
                    let compressed = dc_c.read_verified_sync(key, &path)?;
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
                    dc_c.invalidate(key);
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
    ) {
        let decoded_bytes: usize = decoded.bands.iter().map(|b| b.data.byte_len()).sum();
        self.raw_cache.put(
            BlockKey {
                dataset_id: cog.id,
                ifd_idx: ifd_idx as u16,
                tile_idx,
            },
            compressed.clone(),
            decoded_bytes,
        );
        if let Some(dc) = &self.disk_cache
            && let Some(dc_uri) = cog.disk_cache_uri()
        {
            dc.put_async(&dc_uri, ifd_idx as u16, tile_idx, compressed);
        }
    }

    /// Fetch remaining remote misses through the cross-request `range_coalescer`.
    async fn fetch_remote_via_coalescer<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        owned: &mut Vec<OwnedBlockSlot>,
        results: &mut [Option<Arc<DecodedTile>>],
    ) -> Result<(), IoError> {
        let remote_val = ctx.cog.remote_validator().cloned();
        let ranges: Vec<(u64, u32)> = owned
            .iter()
            .map(|item| (item.offset, item.count))
            .collect();
        let gap_stash = if self.raw_cache.is_enabled() {
            ctx.cog.physical_index_for_ifd(ctx.ifd_idx).map(|phys_idx| {
                crate::coalescer::GapStashTarget {
                    raw_cache: self.raw_cache.clone(),
                    dataset_id: ctx.cog.id,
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
        let fetched = {
            let _upstream_wait = crate::upstream_wait::track_upstream_wait();
            self.range_coalescer
                .fetch_ranges(
                    ctx.cog.id,
                    ctx.cog_source.clone(),
                    remote_val,
                    &ranges,
                    gap_stash,
                )
                .await
        };

        let byte_order = ctx.cog.index.byte_order;
        let nodata = cog_tile_nodata(&ctx.cog.index);
        let mut fetch_err: Option<IoError> = None;
        for (item, slice_res) in owned.drain(..).zip(fetched) {
            match slice_res {
                Ok(slice) => {
                    let rows = ctx.block_rows(item.slot);
                    let tidx = ctx.tile_indices.get(item.slot).and_then(|o| *o);
                    let decode_res: Result<DecodedTile, IoError> = if ctx.heavy_block {
                        let permit = Arc::clone(&self.heavy_cpu_sem)
                            .acquire_owned()
                            .await
                            .map_err(|e| {
                                IoError::Fs(std::io::Error::other(format!(
                                    "heavy CPU semaphore closed: {e}"
                                )))
                            })?;
                        let m = clone_for_decode(ctx.ifd);
                        let s_clone = slice.clone();
                        tokio::task::spawn_blocking(move || {
                            let _permit = permit;
                            decode_tile_rows_for_mode::<APPLY_MASK>(
                                &s_clone, &m, byte_order, nodata, tidx, rows,
                            )
                        })
                        .await
                        .map_err(|e| {
                            IoError::Fs(std::io::Error::other(format!(
                                "heavy remote decode task failed: {e}"
                            )))
                        })?
                        .map_err(IoError::from)
                    } else {
                        decode_tile_rows_for_mode::<APPLY_MASK>(
                            &slice, ctx.ifd, byte_order, nodata, tidx, rows,
                        )
                        .map_err(IoError::from)
                    };
                    match decode_res {
                        Ok(decoded) => {
                            if let Some(Some(tidx)) = ctx.tile_indices.get(item.slot) {
                                self.cache_remote_compressed_block(
                                    ctx.cog,
                                    ctx.ifd_idx,
                                    *tidx,
                                    slice,
                                    &decoded,
                                );
                            }
                            let arc = Arc::new(decoded);
                            if let Some(g) = item.guard {
                                g.complete(arc.clone());
                            }
                            results[item.slot] = Some(arc);
                        }
                        Err(e) => {
                            let shared = Arc::new(e);
                            if let Some(g) = item.guard {
                                g.fail(shared.clone());
                            }
                            if fetch_err.is_none() {
                                fetch_err = Some(IoError::Shared(shared));
                            }
                        }
                    }
                }
                Err(shared) => {
                    if matches!(shared.root(), IoError::SourceChanged { .. }) {
                        self.invalidate_uri(&ctx.cog.uri, Some(ctx.cog.source_id));
                    }
                    if let Some(g) = item.guard {
                        g.fail(shared.clone());
                    }
                    if fetch_err.is_none() {
                        fetch_err = Some(IoError::Shared(shared));
                    }
                }
            }
        }
        if let Some(e) = fetch_err {
            return Err(e);
        }
        Ok(())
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
        enum JointTarget {
            Primary(usize),
            Mask(usize),
            Alpha(usize),
            StitchedMask(usize),
        }

        let n = owned.len();
        let mut reqs: Vec<TileByteReq> = Vec::with_capacity(n * 2);
        let mut targets: Vec<JointTarget> = Vec::with_capacity(n * 2);
        let mut sparse_transparent = vec![false; n];
        let mut stitched_plans: Vec<Option<(u32, u32, Vec<MaskOverlapPiece>)>> = vec![None; n];
        let mut unique_mask_seen: std::collections::HashSet<usize> =
            std::collections::HashSet::new();
        let mut unique_mask_bytes: HashMap<usize, bytes::Bytes> = HashMap::new();

        let sidecar = ctx.ifd.validity_sidecar(APPLY_MASK);

        for (i, item) in owned.iter().enumerate() {
            targets.push(JointTarget::Primary(i));
            reqs.push(TileByteReq {
                slot: targets.len() - 1,
                offset: item.offset,
                len: item.count,
            });
            if let Some(Some(tidx)) = ctx.tile_indices.get(item.slot) {
                match sidecar {
                    ValiditySidecar::Mask(_) => match sidecar.mask_block_plan(ctx.ifd, *tidx) {
                        Some(MaskBlockPlan::SameGrid(SidecarTileRange::Present {
                            offset: moff,
                            len: mlen,
                        })) => {
                            targets.push(JointTarget::Mask(i));
                            reqs.push(TileByteReq {
                                slot: targets.len() - 1,
                                offset: moff,
                                len: mlen,
                            });
                        }
                        Some(MaskBlockPlan::SameGrid(SidecarTileRange::SparseTransparent))
                        | Some(MaskBlockPlan::SparseTransparent) => {
                            sparse_transparent[i] = true;
                        }
                        Some(MaskBlockPlan::Stitched {
                            dst_width,
                            dst_height,
                            pieces,
                        }) => {
                            for piece in &pieces {
                                if unique_mask_seen.insert(piece.mask_idx) {
                                    targets.push(JointTarget::StitchedMask(piece.mask_idx));
                                    reqs.push(TileByteReq {
                                        slot: targets.len() - 1,
                                        offset: piece.offset,
                                        len: piece.len,
                                    });
                                }
                            }
                            stitched_plans[i] = Some((dst_width, dst_height, pieces));
                        }
                        _ => {}
                    },
                    ValiditySidecar::PlanarAlpha(_) => match sidecar.tile_range(ctx.ifd, *tidx) {
                        SidecarTileRange::Present {
                            offset: aoff,
                            len: alen,
                        } => {
                            targets.push(JointTarget::Alpha(i));
                            reqs.push(TileByteReq {
                                slot: targets.len() - 1,
                                offset: aoff,
                                len: alen,
                            });
                        }
                        SidecarTileRange::SparseTransparent => {
                            sparse_transparent[i] = true;
                        }
                        SidecarTileRange::NotApplicable => {}
                    },
                    ValiditySidecar::None => {}
                }
            }
        }

        let mut spans = coalesce_ranges(reqs, range_gap_threshold_bytes(), MAX_COALESCED_SPAN);
        let remote_val = ctx.cog.remote_validator().cloned();
        let mut primary_bytes: Vec<Option<bytes::Bytes>> = vec![None; n];
        let mut mask_bytes: Vec<Option<bytes::Bytes>> = vec![None; n];
        let mut alpha_bytes: Vec<Option<bytes::Bytes>> = vec![None; n];
        let mut fetch_err: Option<IoError> = None;

        let mut record_span = |span: crate::backend::CoalescedSpan,
                               data: bytes::Bytes,
                               fetch_err: &mut Option<IoError>| {
            for item in span.items {
                let rel_start = (item.offset - span.start) as usize;
                let rel_end = rel_start.saturating_add(item.len as usize);
                if rel_end > data.len() {
                    if fetch_err.is_none() {
                        *fetch_err = Some(IoError::Tiff(TiffError::NeedMoreBytes {
                            required: item.offset.saturating_add(item.len as u64),
                            available: span.start.saturating_add(data.len() as u64),
                        }));
                    }
                    continue;
                }
                let slice = data.slice(rel_start..rel_end);
                match targets[item.slot] {
                    JointTarget::Primary(idx) => primary_bytes[idx] = Some(slice),
                    JointTarget::Mask(idx) => mask_bytes[idx] = Some(slice),
                    JointTarget::Alpha(idx) => alpha_bytes[idx] = Some(slice),
                    JointTarget::StitchedMask(mask_idx) => {
                        unique_mask_bytes.insert(mask_idx, slice);
                    }
                }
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
                        if fetch_err.is_none() {
                            fetch_err = Some(e);
                        }
                    }
                    Err(e) => {
                        if fetch_err.is_none() {
                            fetch_err = Some(IoError::Fs(std::io::Error::other(format!(
                                "remote joint fetch task failed: {e}"
                            ))));
                        }
                    }
                }
            }
        }

        if fetch_err.is_none() {
            let byte_order = ctx.cog.index.byte_order;
            let nodata = cog_tile_nodata(&ctx.cog.index);
            let mut decoded_mask_cache: HashMap<usize, Vec<u8>> = HashMap::new();
            for (i, owned_slot) in owned.iter_mut().enumerate() {
                let orig_slot = owned_slot.slot;
                let Some(ref raw_primary) = primary_bytes[i] else {
                    fetch_err = Some(IoError::Tiff(TiffError::NeedMoreBytes {
                        required: owned_slot.offset.saturating_add(owned_slot.count as u64),
                        available: 0,
                    }));
                    break;
                };
                let rows = ctx.block_rows(orig_slot);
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
                        let predecoded_mask_buf = if let (
                            Some(mask_ifd),
                            Some((dst_width, dst_height, pieces)),
                        ) = (ctx.ifd.mask_ifd.as_deref(), &stitched_plans[i])
                        {
                            let mut decode_err = None;
                            for piece in pieces {
                                if let std::collections::hash_map::Entry::Vacant(e) =
                                    decoded_mask_cache.entry(piece.mask_idx)
                                {
                                    let Some(raw_m) = unique_mask_bytes.get(&piece.mask_idx) else {
                                        decode_err = Some(IoError::Tiff(TiffError::NeedMoreBytes {
                                            required: piece.offset.saturating_add(piece.len as u64),
                                            available: 0,
                                        }));
                                        break;
                                    };
                                    match decode_mask_tile_rows(
                                        raw_m,
                                        &mask_ifd.layout,
                                        piece.mask_rows,
                                    ) {
                                        Ok(dec) => {
                                            e.insert(dec);
                                        }
                                        Err(err) => {
                                            decode_err = Some(IoError::Codec(err));
                                            break;
                                        }
                                    }
                                }
                            }
                            if let Some(e) = decode_err {
                                fetch_err = Some(e);
                                break;
                            }
                            match MaskBlockPlan::stitch_from_decoded(
                                mask_ifd,
                                *dst_width,
                                *dst_height,
                                pieces,
                                |midx| decoded_mask_cache.get(&midx).map(Vec::as_slice),
                            ) {
                                Ok(buf) => Some(buf),
                                Err(err) => {
                                    fetch_err = Some(IoError::Codec(err));
                                    break;
                                }
                            }
                        } else {
                            None
                        };
                        if let Err(e) = apply_sidecar_bytes_to_tile(
                            &mut decoded,
                            ctx.ifd,
                            byte_order,
                            ctx.tile_indices.get(orig_slot).and_then(|o| *o),
                            rows,
                            SidecarBytes {
                                sparse_transparent: sparse_transparent[i],
                                mask: mask_bytes[i].as_deref(),
                                predecoded_mask: predecoded_mask_buf.as_deref(),
                                alpha: alpha_bytes[i].as_deref(),
                            },
                        ) {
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

    /// Fetch remaining remote misses by coalescing spans directly (used when sidecar masks
    /// are present or the cross-request coalescer is disabled).
    async fn fetch_remote_coalesced_spans<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        owned: &mut Vec<OwnedBlockSlot>,
        results: &mut [Option<Arc<DecodedTile>>],
    ) -> Result<(), IoError> {
        // When an internal `mask_ifd` or `planar_alpha` sidecar is active, batch primary +
        // sidecar byte ranges into ONE `coalesce_ranges` wave so adjacent image/mask pairs
        // collapse to 1 GET / 1 RTT and distant sidecars fetch in parallel in 1 RTT.
        if !ctx.no_sidecar_mask {
            return self
                .fetch_remote_joint_sidecars::<APPLY_MASK>(ctx, owned, results)
                .await;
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
                Ok(resp) => Some((span, resp.bytes)),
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
                        fetch_err = Some(IoError::Fs(std::io::Error::other(format!(
                            "remote fetch task failed: {e}"
                        ))));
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
                    if ctx.no_sidecar_mask
                        && span.items.len() >= 2
                        && self.raw_cache.is_enabled()
                        && let Some(phys_idx) = ctx.cog.physical_index_for_ifd(ctx.ifd_idx)
                    {
                        let decoded_block_bytes = (ctx.ifd.tile_width as usize)
                            .saturating_mul(ctx.ifd.tile_height as usize)
                            .saturating_mul(ctx.ifd.samples_per_pixel.max(1) as usize)
                            .saturating_mul(ctx.ifd.sample_type.bytes_per_sample().max(1));
                        let stash_ctx = GapStashContext {
                            raw_cache: &self.raw_cache,
                            dataset_id: ctx.cog.id,
                            ifd_idx: ctx.ifd_idx as u16,
                            decoded_block_bytes,
                            tile_offsets: &ctx.ifd.tile_offsets,
                            tile_byte_counts: &ctx.ifd.tile_byte_counts,
                            phys_index: phys_idx,
                        };
                        stash_gap_blocks_indexed(&stash_ctx, &span, &data);
                    }
                    let has_more_fetches = !join_set.is_empty();
                    let can_parallel = ctx.no_sidecar_mask
                        && (ctx.heavy_block
                            || (!ctx.trivial_block
                                && ((ctx.num_workers >= 2 && span.items.len() >= 2)
                                    || has_more_fetches)));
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
                            remote_val.as_ref(),
                            RemoteSpanDecodeState {
                                owned,
                                results,
                                fetch_err: &mut fetch_err,
                            },
                        )
                        .await;
                    }
                }
                Err(e) => fetch_err = Some(e),
            }
        }

        while let Some(res) = decode_set.join_next().await {
            match res {
                Ok(Ok((orig_slot, arc))) => {
                    results[orig_slot] = Some(arc);
                }
                Ok(Err(e)) => fetch_err = Some(e),
                Err(e) => {
                    fetch_err = Some(IoError::Fs(std::io::Error::other(format!(
                        "remote decode task failed: {e}"
                    ))));
                }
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
        let byte_order = ctx.cog.index.byte_order;
        let nodata = cog_tile_nodata(&ctx.cog.index);
        for item in span.items {
            if decode_set.len() >= ctx.num_workers
                && let Some(res) = decode_set.join_next().await
            {
                match res {
                    Ok(Ok((s, arc))) => results[s] = Some(arc),
                    Ok(Err(e)) => *fetch_err = Some(e),
                    Err(e) => {
                        *fetch_err = Some(IoError::Fs(std::io::Error::other(format!(
                            "remote decode task failed: {e}"
                        ))));
                    }
                }
            }
            let owned_slot = &mut owned[item.slot];
            let orig_slot = owned_slot.slot;
            let rel_start = (item.offset - span.start) as usize;
            let rel_end = rel_start + item.len as usize;
            if rel_end > data.len() {
                *fetch_err = Some(IoError::Tiff(TiffError::NeedMoreBytes {
                    required: item.offset.saturating_add(item.len as u64),
                    available: span.start.saturating_add(data.len() as u64),
                }));
                continue;
            }
            let slice = data.slice(rel_start..rel_end);
            let raw_put = if ctx.no_sidecar_mask {
                ctx.tile_indices
                    .get(orig_slot)
                    .and_then(|o| *o)
                    .map(|tidx| {
                        (
                            self.raw_cache.clone(),
                            BlockKey {
                                dataset_id: ctx.cog.id,
                                ifd_idx: ctx.ifd_idx as u16,
                                tile_idx: tidx,
                            },
                        )
                    })
            } else {
                None
            };
            let disk_put = self.disk_cache.as_ref().and_then(|dc| {
                let dc_uri = ctx.cog.disk_cache_uri()?.into_owned();
                ctx.tile_indices
                    .get(orig_slot)
                    .and_then(|o| *o)
                    .map(|tidx| (dc.clone(), dc_uri, ctx.ifd_idx as u16, tidx))
            });
            let rows = ctx.block_rows(orig_slot);
            let tidx = ctx.tile_indices.get(orig_slot).and_then(|o| *o);
            let guard = owned_slot.guard.take();
            let m = meta.clone();
            let sem = if ctx.heavy_block {
                Some(self.heavy_cpu_sem.clone())
            } else {
                None
            };
            decode_set.spawn(async move {
                let slice_for_cache = if disk_put.is_some() || raw_put.is_some() {
                    Some(slice.clone())
                } else {
                    None
                };
                let decode_res: Result<DecodedTile, IoError> = async {
                    if let Some(sem) = sem {
                        let permit = sem.acquire_owned().await.map_err(|e| {
                            IoError::Fs(std::io::Error::other(format!(
                                "heavy CPU semaphore closed: {e}"
                            )))
                        })?;
                        let tile = tokio::task::spawn_blocking(move || {
                            let _permit = permit;
                            decode_tile_rows_for_mode::<APPLY_MASK>(
                                &slice, &m, byte_order, nodata, tidx, rows,
                            )
                        })
                        .await
                        .map_err(|e| {
                            IoError::Fs(std::io::Error::other(format!(
                                "heavy remote decode task failed: {e}"
                            )))
                        })??;
                        Ok(tile)
                    } else {
                        Ok(decode_tile_rows_for_mode::<APPLY_MASK>(
                            &slice, &m, byte_order, nodata, tidx, rows,
                        )?)
                    }
                }
                .await;
                let decoded = match decode_res {
                    Ok(d) => d,
                    Err(e) => {
                        let shared = Arc::new(e);
                        if let Some(g) = guard {
                            g.fail(shared.clone());
                        }
                        return Err(IoError::Shared(shared));
                    }
                };
                // Persist to L2 compressed RAM & tier-2 disk cache only AFTER decode succeeds
                // so corrupt upstream payloads never poison caches.
                if let Some(bytes) = slice_for_cache {
                    if let Some((rc, bkey)) = raw_put {
                        let decoded_bytes: usize =
                            decoded.bands.iter().map(|b| b.data.byte_len()).sum();
                        rc.put(bkey, bytes.clone(), decoded_bytes);
                    }
                    if let Some((dc, uri, ifd_u16, tidx)) = disk_put {
                        dc.put_async(&uri, ifd_u16, tidx, bytes);
                    }
                }
                let arc = Arc::new(decoded);
                if let Some(g) = guard {
                    g.complete(arc.clone());
                }
                Ok((orig_slot, arc))
            });
        }
    }

    async fn decode_remote_span_inline<const APPLY_MASK: bool>(
        &self,
        ctx: &BlockFetchContext<'_>,
        payload: RemoteSpanPayload,
        remote_val: Option<&crate::backend::RemoteValidator>,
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
        let mut mask_bytes_by_slot: Vec<Option<bytes::Bytes>> = vec![None; span.items.len()];
        let mut stitched_plans_by_slot: Vec<Option<(u32, u32, Vec<MaskOverlapPiece>)>> =
            vec![None; span.items.len()];
        let mut unique_mask_seen: std::collections::HashSet<usize> =
            std::collections::HashSet::new();
        let mut unique_mask_bytes: HashMap<usize, bytes::Bytes> = HashMap::new();
        let mut sparse_transparent_by_slot: Vec<bool> = vec![false; span.items.len()];

        // Resolve the governing validity sidecar (`mask_ifd` exclusively overrides `planar_alpha`).
        let mut alpha_bytes_by_slot: Vec<Option<bytes::Bytes>> = vec![None; span.items.len()];
        let sidecar = ctx.ifd.validity_sidecar(APPLY_MASK);
        match sidecar {
            ValiditySidecar::Mask(_) => {
                let mut mreqs = Vec::new();
                let mut mtargets: Vec<(usize, Option<usize>)> = Vec::new();
                for (idx_in_span, item) in span.items.iter().enumerate() {
                    let orig_slot = owned[item.slot].slot;
                    if let Some(Some(tidx)) = ctx.tile_indices.get(orig_slot) {
                        match sidecar.mask_block_plan(ctx.ifd, *tidx) {
                            Some(MaskBlockPlan::SameGrid(SidecarTileRange::Present {
                                offset: moff,
                                len: mlen,
                            })) => {
                                mtargets.push((idx_in_span, None));
                                mreqs.push(TileByteReq {
                                    slot: mtargets.len() - 1,
                                    offset: moff,
                                    len: mlen,
                                });
                            }
                            Some(MaskBlockPlan::SameGrid(SidecarTileRange::SparseTransparent))
                            | Some(MaskBlockPlan::SparseTransparent) => {
                                sparse_transparent_by_slot[idx_in_span] = true;
                            }
                            Some(MaskBlockPlan::Stitched {
                                dst_width,
                                dst_height,
                                pieces,
                            }) => {
                                for piece in &pieces {
                                    if unique_mask_seen.insert(piece.mask_idx) {
                                        mtargets.push((idx_in_span, Some(piece.mask_idx)));
                                        mreqs.push(TileByteReq {
                                            slot: mtargets.len() - 1,
                                            offset: piece.offset,
                                            len: piece.len,
                                        });
                                    }
                                }
                                stitched_plans_by_slot[idx_in_span] =
                                    Some((dst_width, dst_height, pieces));
                            }
                            _ => {}
                        }
                    }
                }
                if !mreqs.is_empty() {
                    let n_mreqs = mtargets.len();
                    match fetch_sidecar_span_bytes(
                        ctx.cog_source,
                        remote_val,
                        mreqs,
                        n_mreqs,
                        "mask fetch task failed",
                    )
                    .await
                    {
                        Ok(bytes) => {
                            for (ri, b_opt) in bytes.into_iter().enumerate() {
                                let (idx_in_span, midx_opt) = mtargets[ri];
                                match midx_opt {
                                    None => mask_bytes_by_slot[idx_in_span] = b_opt,
                                    Some(mask_idx) => {
                                        if let Some(b) = b_opt {
                                            unique_mask_bytes.insert(mask_idx, b);
                                        }
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            *fetch_err = Some(e);
                            return;
                        }
                    }
                }
            }
            ValiditySidecar::PlanarAlpha(_) => {
                let mut areqs = Vec::new();
                for (idx_in_span, item) in span.items.iter().enumerate() {
                    let orig_slot = owned[item.slot].slot;
                    if let Some(Some(tidx)) = ctx.tile_indices.get(orig_slot) {
                        match sidecar.tile_range(ctx.ifd, *tidx) {
                            SidecarTileRange::Present { offset: aoff, len: alen } => {
                                areqs.push(TileByteReq {
                                    slot: idx_in_span,
                                    offset: aoff,
                                    len: alen,
                                });
                            }
                            SidecarTileRange::SparseTransparent => {
                                sparse_transparent_by_slot[idx_in_span] = true;
                            }
                            SidecarTileRange::NotApplicable => {}
                        }
                    }
                }
                if !areqs.is_empty() {
                    match fetch_sidecar_span_bytes(
                        ctx.cog_source,
                        remote_val,
                        areqs,
                        span.items.len(),
                        "planar alpha fetch task failed",
                    )
                    .await
                    {
                        Ok(bytes) => alpha_bytes_by_slot = bytes,
                        Err(e) => {
                            *fetch_err = Some(e);
                            return;
                        }
                    }
                }
            }
            ValiditySidecar::None => {}
        }

        if fetch_err.is_some() {
            return;
        }

        let mut decoded_mask_cache: HashMap<usize, Vec<u8>> = HashMap::new();
        for (idx_in_span, item) in span.items.into_iter().enumerate() {
            let owned_slot = &mut owned[item.slot];
            let orig_slot = owned_slot.slot;
            let rel_start = (item.offset - span.start) as usize;
            let rel_end = rel_start + item.len as usize;
            if rel_end > data.len() {
                *fetch_err = Some(IoError::Tiff(TiffError::NeedMoreBytes {
                    required: item.offset.saturating_add(item.len as u64),
                    available: span.start.saturating_add(data.len() as u64),
                }));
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
                Ok(mut decoded) => {
                    if ctx.no_sidecar_mask
                        && let Some(Some(tidx)) = ctx.tile_indices.get(orig_slot)
                    {
                        self.cache_remote_compressed_block(
                            ctx.cog,
                            ctx.ifd_idx,
                            *tidx,
                            data.slice(rel_start..rel_end),
                            &decoded,
                        );
                    }
                    let predecoded_mask_buf = if let (
                        Some(mask_ifd),
                        Some((dst_width, dst_height, pieces)),
                    ) = (ctx.ifd.mask_ifd.as_deref(), &stitched_plans_by_slot[idx_in_span])
                    {
                        let mut decode_err = None;
                        for piece in pieces {
                            if let std::collections::hash_map::Entry::Vacant(e) =
                                decoded_mask_cache.entry(piece.mask_idx)
                            {
                                let Some(raw_m) = unique_mask_bytes.get(&piece.mask_idx) else {
                                    decode_err = Some(IoError::Tiff(TiffError::NeedMoreBytes {
                                        required: piece.offset.saturating_add(piece.len as u64),
                                        available: 0,
                                    }));
                                    break;
                                };
                                match decode_mask_tile_rows(
                                    raw_m,
                                    &mask_ifd.layout,
                                    piece.mask_rows,
                                ) {
                                    Ok(dec) => {
                                        e.insert(dec);
                                    }
                                    Err(err) => {
                                        decode_err = Some(IoError::Codec(err));
                                        break;
                                    }
                                }
                            }
                        }
                        if let Some(e) = decode_err {
                            *fetch_err = Some(e);
                            continue;
                        }
                        match MaskBlockPlan::stitch_from_decoded(
                            mask_ifd,
                            *dst_width,
                            *dst_height,
                            pieces,
                            |midx| decoded_mask_cache.get(&midx).map(Vec::as_slice),
                        ) {
                            Ok(buf) => Some(buf),
                            Err(err) => {
                                *fetch_err = Some(IoError::Codec(err));
                                continue;
                            }
                        }
                    } else {
                        None
                    };
                    if let Err(e) = apply_sidecar_bytes_to_tile(
                        &mut decoded,
                        ctx.ifd,
                        byte_order,
                        ctx.tile_indices.get(orig_slot).and_then(|o| *o),
                        rows,
                        SidecarBytes {
                            sparse_transparent: sparse_transparent_by_slot[idx_in_span],
                            mask: mask_bytes_by_slot[idx_in_span].as_deref(),
                            predecoded_mask: predecoded_mask_buf.as_deref(),
                            alpha: alpha_bytes_by_slot[idx_in_span].as_deref(),
                        },
                    ) {
                        *fetch_err = Some(e);
                        continue;
                    }
                    let arc = Arc::new(decoded);
                    if let Some(guard) = owned_slot.guard.take() {
                        guard.complete(arc.clone());
                    }
                    results[orig_slot] = Some(arc);
                }
                Err(e) => {
                    *fetch_err = Some(IoError::Codec(e));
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
        for BlockWaiter {
            slot,
            key,
            mut flight,
        } in waiters
        {
            loop {
                if let Some(outcome) = flight.take_outcome() {
                    match outcome {
                        Ok(hit) => {
                            results[slot] = Some(hit);
                            break;
                        }
                        Err(err) => return Err(IoError::Shared(err)),
                    }
                }
                let switch_to = {
                    let fut = flight.notify.notified();
                    tokio::pin!(fut);
                    fut.as_mut().enable();
                    if let Some(outcome) = flight.take_outcome() {
                        match outcome {
                            Ok(hit) => {
                                results[slot] = Some(hit);
                                break;
                            }
                            Err(err) => return Err(IoError::Shared(err)),
                        }
                    }
                    match self.cache.peek_state(&key) {
                        Some(Ok(hit)) => {
                            if let Some(Err(err)) = flight.take_outcome() {
                                return Err(IoError::Shared(err));
                            }
                            results[slot] = Some(hit);
                            break;
                        }
                        Some(Err(live_flight)) => {
                            if !Arc::ptr_eq(&flight, &live_flight) {
                                if let Some(outcome) = flight.take_outcome() {
                                    match outcome {
                                        Ok(hit) => {
                                            results[slot] = Some(hit);
                                            break;
                                        }
                                        Err(err) => return Err(IoError::Shared(err)),
                                    }
                                }
                                Some(live_flight)
                            } else {
                                let _upstream_wait = crate::allowlist::is_remote_uri(&cog.uri)
                                    .then(crate::upstream_wait::track_upstream_wait);
                                fut.await;
                                None
                            }
                        }
                        None => {
                            if let Some(outcome) = flight.take_outcome() {
                                match outcome {
                                    Ok(hit) => {
                                        results[slot] = Some(hit);
                                        break;
                                    }
                                    Err(err) => return Err(IoError::Shared(err)),
                                }
                            }
                            retry_slots.push((slot, key.tile_idx));
                            break;
                        }
                    }
                };
                if let Some(new_flight) = switch_to {
                    flight = new_flight;
                }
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
            && let Some(cached) = dc.get(dcu, ifd_idx as u16, tile_idx).await {
                if cached.len() == want {
                    return Ok(cached);
                }
                let key = DiskBlockCache::key_bytes(dcu, ifd_idx as u16, tile_idx);
                dc.invalidate(key);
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
                dc.put_async(dcu, ifd_idx as u16, tile_idx, raw.clone());
            }
        }
        Ok(raw)
    }

    /// Fetch a full metadata object (STAC Item JSON, MosaicJSON, etc.) from any supported URI
    /// (`s3://`, `/vsis3/`, `gs://`, `/vsigs/`, `az://`, `abfs(s)://`, `/vsiaz/`, `http(s)://`,
    /// `file://`, or local path) with allowlist checks, dynamic cloud auth (IAM/IRSA/ECS/IMDSv2,
    /// GCS ADC/GCE metadata, Azure SharedKey/SAS/Bearer), AIMD concurrency limiting, transient
    /// retries, and a hard streaming byte cap (`max_bytes`) to prevent OOM.
    pub async fn fetch_uri_bytes(
        &self,
        uri: &str,
        max_bytes: usize,
    ) -> Result<bytes::Bytes, IoError> {
        self.allowlist.check_url(uri)?;

        if let Some((bucket, key)) = crate::s3::parse_s3_uri(uri) {
            let cfg = self
                .s3_cfg
                .clone()
                .unwrap_or_else(crate::s3::S3Config::from_env_full);
            let origin_key = upstream_origin_key(uri, cfg.endpoint_url.as_deref(), None, None);
            let limiter = self.upstream_limiter.for_origin(&origin_key);
            return crate::s3::fetch_s3_object_capped(
                &crate::s3::S3RequestContext {
                    client: &self.cloud_client,
                    cfg: &cfg,
                    dynamic_creds: Some(&self.inner.dynamic_creds),
                    limiter: Some(&limiter),
                    metrics: Some(&self.metrics),
                },
                bucket,
                key,
                None,
                max_bytes,
            )
            .await;
        }
        if uri.starts_with("s3://") || uri.starts_with("/vsis3/") {
            return Err(IoError::InvalidUri(uri.to_string()));
        }

        if let Some((bucket, key)) = crate::cloud::parse_gcs_uri(uri) {
            let cfg = self.resolve_gcs_config();
            let origin_key = upstream_origin_key(uri, None, Some(&cfg.endpoint), None);
            let limiter = self.upstream_limiter.for_origin(&origin_key);
            return crate::cloud::fetch_gcs_object_capped(
                &crate::cloud::GcsRequestContext {
                    client: &self.cloud_client,
                    cfg: &cfg,
                    token_cache: &self.inner.gcs_token_cache,
                    metrics: &self.metrics,
                    limiter: &limiter,
                },
                bucket,
                key,
                max_bytes,
            )
            .await;
        }
        if uri.starts_with("gs://") || uri.starts_with("/vsigs/") {
            return Err(IoError::InvalidUri(uri.to_string()));
        }

        if let Some(target) = crate::cloud::parse_azure_uri(uri, None) {
            let az_cfg = crate::cloud::AzureConfig::from_env();
            let origin_key =
                upstream_origin_key(uri, None, None, az_cfg.endpoint_override.as_deref());
            let limiter = self.upstream_limiter.for_origin(&origin_key);
            return crate::cloud::fetch_azure_object_capped_with_cache(
                &self.cloud_client,
                &target,
                &az_cfg,
                &self.inner.azure_token_cache,
                max_bytes,
                &self.metrics,
                &limiter,
            )
            .await;
        }
        if uri.starts_with("az://")
            || uri.starts_with("abfs://")
            || uri.starts_with("abfss://")
            || uri.starts_with("/vsiaz/")
        {
            return Err(IoError::InvalidUri(uri.to_string()));
        }

        let http_uri = if let Some(rest) = uri.strip_prefix("/vsicurl/") {
            if rest.starts_with("http://") || rest.starts_with("https://") {
                Some(rest)
            } else {
                return Err(IoError::InvalidUri(uri.to_string()));
            }
        } else if uri.starts_with("http://") || uri.starts_with("https://") {
            Some(uri)
        } else {
            None
        };
        if let Some(uri) = http_uri {
            let max_retries = crate::retry::RetryPolicy::global().max_retries;
            let redacted = crate::backend::redact_http_url(uri);
            let limiter = self.limiter_for_uri(uri);
            return crate::retry::execute_get_bytes_with_retry(
                || Ok((self.client.get(uri), redacted.clone())),
                crate::retry::FetchSpec {
                    range: None,
                    max_bytes: Some(max_bytes),
                    validator: None,
                    max_retries,
                },
                &limiter,
                &self.metrics,
            )
            .await;
        }

        let local = crate::backend::resolve_local_or_reject_scheme(uri)?;
        let meta = std::fs::metadata(local)?;
        if !meta.is_file() {
            return Err(IoError::Fs(std::io::Error::other(format!(
                "local path '{local}' is not a regular file"
            ))));
        }
        if meta.len() > max_bytes as u64 {
            return Err(IoError::ResponseTooLarge {
                limit: max_bytes,
                actual: Some(meta.len()),
            });
        }
        use std::io::Read;
        let file = std::fs::File::open(local)?;
        let mut bytes = Vec::with_capacity((meta.len() as usize).min(max_bytes));
        file.take((max_bytes as u64).saturating_add(1))
            .read_to_end(&mut bytes)?;
        if bytes.len() > max_bytes {
            return Err(IoError::ResponseTooLarge {
                limit: max_bytes,
                actual: None,
            });
        }
        Ok(bytes::Bytes::from(bytes))
    }

    /// Fetch a full metadata object like [`Self::fetch_uri_bytes`], optionally revalidating
    /// against `validator` (`If-None-Match` / `If-Modified-Since` for HTTP(S), or conditional
    /// revalidation for cloud object stores).
    ///
    /// Returns [`ConditionalBytes::NotModified`] when the origin confirms the cached copy is
    /// still current (`304 Not Modified`), or [`ConditionalBytes::Modified`] with the fetched
    /// bytes and any `ETag` / `Last-Modified` validator returned by the origin.
    pub async fn fetch_uri_bytes_conditional(
        &self,
        uri: &str,
        max_bytes: usize,
        validator: Option<&crate::backend::RemoteValidator>,
    ) -> Result<ConditionalBytes, IoError> {
        self.allowlist.check_url(uri)?;

        let http_uri = if let Some(rest) = uri.strip_prefix("/vsicurl/") {
            if rest.starts_with("http://") || rest.starts_with("https://") {
                Some(rest)
            } else {
                return Err(IoError::InvalidUri(uri.to_string()));
            }
        } else if uri.starts_with("http://") || uri.starts_with("https://") {
            Some(uri)
        } else {
            None
        };
        if let Some(http_uri) = http_uri {
            let max_retries = crate::retry::RetryPolicy::global().max_retries;
            let redacted = crate::backend::redact_http_url(http_uri);
            let limiter = self.limiter_for_uri(http_uri);
            let res = crate::retry::execute_conditional_get_with_retry(
                || {
                    let mut req = self.client.get(http_uri);
                    if let Some(v) = validator {
                        if let Some(ref etag) = v.etag {
                            req = req.header("If-None-Match", etag);
                        } else if let Some(ref lm) = v.last_modified {
                            req = req.header("If-Modified-Since", lm);
                        }
                    }
                    Ok((req, redacted.clone()))
                },
                max_bytes,
                max_retries,
                &limiter,
                &self.metrics,
            )
            .await?;
            return Ok(match res {
                None => ConditionalBytes::NotModified,
                Some(resp) => {
                    let next_validator =
                        if resp.etag.is_some() || resp.last_modified.is_some() {
                            Some(crate::backend::RemoteValidator {
                                etag: resp.etag,
                                last_modified: resp.last_modified,
                            })
                        } else {
                            None
                        };
                    ConditionalBytes::Modified {
                        bytes: resp.bytes,
                        validator: next_validator,
                    }
                }
            });
        }

        if is_cloud_scheme(uri) {
            let source = self.open_source_unchecked(uri)?;
            if let Some(v) = validator
                && v.is_present()
            {
                match source.revalidate_remote(v).await {
                    Ok(true) => return Ok(ConditionalBytes::NotModified),
                    Ok(false) => {}
                    Err(IoError::HttpStatus { status: 416, .. }) => {
                        // Object may have been overwritten with an empty 0-byte object
                        // (S3/GCS/Azure returns 416 for `Range: bytes=0-0` on 0-byte objects).
                        let bytes = self.fetch_uri_bytes(uri, max_bytes).await?;
                        return Ok(ConditionalBytes::Modified {
                            bytes,
                            validator: None,
                        });
                    }
                    Err(e) => return Err(e),
                }
            }
            let fetch_end = (max_bytes as u64).saturating_add(1);
            match source.fetch_range_with_meta(0, fetch_end, None).await {
                Ok(resp) => {
                    if resp.bytes.len() > max_bytes
                        || resp.total_size.is_some_and(|t| t > max_bytes as u64)
                    {
                        return Err(IoError::ResponseTooLarge {
                            limit: max_bytes,
                            actual: resp.total_size,
                        });
                    }
                    if resp.total_size.is_some_and(|t| (resp.bytes.len() as u64) < t) {
                        return Err(IoError::Transport(format!(
                            "truncated cloud metadata object for {}: got {} of {} bytes",
                            crate::backend::redact_http_url(uri),
                            resp.bytes.len(),
                            resp.total_size.unwrap_or(0)
                        )));
                    }
                    let next_validator =
                        if resp.etag.is_some() || resp.last_modified.is_some() {
                            Some(crate::backend::RemoteValidator {
                                etag: resp.etag,
                                last_modified: resp.last_modified,
                            })
                        } else {
                            None
                        };
                    return Ok(ConditionalBytes::Modified {
                        bytes: resp.bytes,
                        validator: next_validator,
                    });
                }
                Err(IoError::HttpStatus { status: 416, .. }) => {
                    // Empty 0-byte object on S3/GCS/Azure returns 416 for `bytes=0-N`.
                    let bytes = self.fetch_uri_bytes(uri, max_bytes).await?;
                    return Ok(ConditionalBytes::Modified {
                        bytes,
                        validator: None,
                    });
                }
                Err(e) => return Err(e),
            }
        }

        let bytes = self.fetch_uri_bytes(uri, max_bytes).await?;
        Ok(ConditionalBytes::Modified {
            bytes,
            validator: None,
        })
    }

    /// Fetch an exclusive half-open byte range `[start, end)` from any URI supported by
    /// `cogzilla-io` (`s3://`, `gs://`, `az://`, `abfs://`, `abfss://`, `http://`, `https://`,
    /// `/vsi*`, `file://`, or local path), reusing the shared client pool, cloud credential chain,
    /// allowlist, AIMD concurrency limiter, and `IoMetrics`.
    ///
    /// Note: takes half-open `[start, end)` bounds (matching `CogSource::fetch_range`), unlike
    /// [`Self::fetch_uri_ranges`] and [`ByteStore::get_range`], which take `(offset, len)`.
    /// Prefer [`Self::fetch_uri_byte_range`] with [`crate::ByteRange`] to avoid mixing up the
    /// two conventions.
    pub async fn fetch_uri_range(
        &self,
        uri: &str,
        start: u64,
        end: u64,
    ) -> Result<bytes::Bytes, IoError> {
        self.allowlist.check_url(uri)?;
        let source = self.open_source_unchecked(uri)?;
        let len = end.saturating_sub(start);
        if !source.is_local()
            && self.range_coalescer.is_enabled()
            && len > 0
            && len <= u32::MAX as u64
        {
            // High bit separates URI-hashed keys (e.g. Zarr v3 shard objects) from sequential
            // `OpenedCog::id` values (`1, 2, 3...`).
            let key = ahash::RandomState::with_seeds(
                0x9e37_79b9_7f4a_7c15,
                0xbf58_476d_1ce4_e5b9,
                0x94d0_49bb_1331_11eb,
                0x517c_c1b7_2722_0a95,
            )
            .hash_one(uri)
                | (1u64 << 63);
            let mut results = self
                .range_coalescer
                .fetch_ranges(key, source, None, &[(start, len as u32)], None)
                .await;
            return results
                .pop()
                .unwrap_or_else(|| Ok(bytes::Bytes::new()))
                .map_err(IoError::Shared);
        }
        source.fetch_range(start, end).await
    }

    /// Fetch a typed [`crate::ByteRange`] (`[range.start, range.end)`) from `uri`.
    ///
    /// Zero-overhead wrapper around [`Self::fetch_uri_range`] that eliminates ambiguity between
    /// half-open `[start, end)` bounds and `(offset, len)` pairs.
    #[inline]
    pub async fn fetch_uri_byte_range(
        &self,
        uri: &str,
        range: crate::ByteRange,
    ) -> Result<bytes::Bytes, IoError> {
        self.fetch_uri_range(uri, range.start, range.end).await
    }

    /// Fetch multiple `(offset, len)` byte ranges from `uri` in caller order, coalescing
    /// nearby ranges into fewer upstream `Range` GETs via [`crate::backend::coalesce_ranges`]
    /// even when cross-request `COGZILLA_RANGE_COALESCE_MS` is disabled (`0`).
    ///
    /// Note: each element of `ranges` is `(offset, len)` (byte offset + byte length, matching
    /// [`ByteStore::get_range`]), NOT half-open `[start, end)` like [`Self::fetch_uri_range`].
    /// Prefer [`Self::fetch_uri_byte_ranges`] with [`crate::ByteRange`] to avoid mixing up the
    /// two conventions. Ranges with `len > u32::MAX` are fetched directly via
    /// `CogSource::fetch_range` without truncating to `u32`.
    pub async fn fetch_uri_ranges(
        &self,
        uri: &str,
        ranges: &[(u64, u64)],
    ) -> Result<Vec<bytes::Bytes>, IoError> {
        self.fetch_uri_ranges_with(uri, ranges, None, None, |&r| r)
            .await
    }

    /// Validator-aware variant of [`Self::fetch_uri_ranges`].
    ///
    /// When `validator` is present, each coalesced span is fetched with `If-Match` / response
    /// validator verification via `CogSource::fetch_range_with_meta`, returning
    /// [`IoError::SourceChanged`] if the upstream object revision changed.
    pub async fn fetch_uri_ranges_validated(
        &self,
        uri: &str,
        ranges: &[(u64, u64)],
        validator: Option<&crate::backend::RemoteValidator>,
    ) -> Result<Vec<bytes::Bytes>, IoError> {
        let pinned = validator.filter(|v| v.is_present());
        self.fetch_uri_ranges_with(uri, ranges, None, pinned, |&r| r)
            .await
    }

    /// Fetch multiple typed [`crate::ByteRange`]s from `uri` in caller order, coalescing
    /// nearby ranges into fewer upstream `Range` GETs.
    ///
    /// Zero-overhead wrapper around the same coalesced batch path as [`Self::fetch_uri_ranges`]
    /// that eliminates ambiguity between half-open `[start, end)` bounds and `(offset, len)` pairs.
    pub async fn fetch_uri_byte_ranges(
        &self,
        uri: &str,
        ranges: &[crate::ByteRange],
    ) -> Result<Vec<bytes::Bytes>, IoError> {
        self.fetch_uri_ranges_with(uri, ranges, None, None, |r| r.to_offset_len())
            .await
    }

    async fn fetch_uri_ranges_with<T>(
        &self,
        uri: &str,
        ranges: &[T],
        gap_threshold_override: Option<u64>,
        validator: Option<&crate::backend::RemoteValidator>,
        to_offset_len: fn(&T) -> (u64, u64),
    ) -> Result<Vec<bytes::Bytes>, IoError> {
        use crate::backend::{TileByteReq, coalesce_ranges};

        self.allowlist.check_url(uri)?;
        if ranges.is_empty() {
            return Ok(Vec::new());
        }

        let source = self.open_source_unchecked(uri)?;

        if !source.is_local() && ranges.len() == 1 && self.range_coalescer.is_enabled() {
            let (offset, len) = to_offset_len(&ranges[0]);
            if len == 0 {
                return Ok(vec![bytes::Bytes::new()]);
            }
            if len <= u32::MAX as u64 && offset.checked_add(len).is_some() {
                let key = ahash::RandomState::with_seeds(
                    0x9e37_79b9_7f4a_7c15,
                    0xbf58_476d_1ce4_e5b9,
                    0x94d0_49bb_1331_11eb,
                    0x517c_c1b7_2722_0a95,
                )
                .hash_one((uri, validator))
                    | (1u64 << 63);
                let mut results = self
                    .range_coalescer
                    .fetch_ranges(key, source, validator.cloned(), &[(offset, len as u32)], None)
                    .await;
                let res = results
                    .pop()
                    .unwrap_or_else(|| Ok(bytes::Bytes::new()))
                    .map_err(IoError::Shared)?;
                return Ok(vec![res]);
            }
        }

        let mut reqs = Vec::with_capacity(ranges.len());
        let mut oversized = Vec::new();
        for (slot, item) in ranges.iter().enumerate() {
            let (offset, len) = to_offset_len(item);
            if len == 0 {
                continue;
            }
            if offset.checked_add(len).is_none() {
                return Err(IoError::InvalidUri(format!(
                    "byte range {offset}+{len} overflows u64 for {uri}"
                )));
            }
            if let Ok(len32) = u32::try_from(len) {
                reqs.push(TileByteReq {
                    slot,
                    offset,
                    len: len32,
                });
            } else {
                oversized.push((slot, offset, len));
            }
        }

        let gap = gap_threshold_override.unwrap_or_else(|| self.range_coalescer.gap_threshold());
        let spans = coalesce_ranges(
            reqs,
            gap,
            self.range_coalescer.max_span_bytes(),
        );
        let mut out = vec![bytes::Bytes::new(); ranges.len()];

        let mut fetched_spans = Vec::with_capacity(spans.len());
        if spans.len() <= 1 {
            for span in spans {
                let bytes = if let Some(val) = validator {
                    source
                        .fetch_range_with_meta(span.start, span.end, Some(val))
                        .await?
                        .bytes
                } else {
                    source.fetch_range(span.start, span.end).await?
                };
                fetched_spans.push((span, bytes));
            }
        } else {
            let sem = std::sync::Arc::new(tokio::sync::Semaphore::new(8));
            let mut join_set = tokio::task::JoinSet::new();
            for span in spans {
                let src = source.clone();
                let sem_cloned = std::sync::Arc::clone(&sem);
                let val_cloned = validator.cloned();
                join_set.spawn(async move {
                    let _permit = sem_cloned.acquire_owned().await.map_err(|_| {
                        IoError::Fs(std::io::Error::other("range batch semaphore closed"))
                    })?;
                    let bytes = if let Some(ref val) = val_cloned {
                        src.fetch_range_with_meta(span.start, span.end, Some(val))
                            .await?
                            .bytes
                    } else {
                        src.fetch_range(span.start, span.end).await?
                    };
                    Ok::<_, IoError>((span, bytes))
                });
            }
            loop {
                let next = {
                    let _upstream_wait =
                        (!source.is_local()).then(crate::upstream_wait::track_upstream_wait);
                    join_set.join_next().await
                };
                let Some(res) = next else {
                    break;
                };
                let item = res.map_err(|e| {
                    IoError::Fs(std::io::Error::other(format!("range task failed: {e}")))
                })??;
                fetched_spans.push(item);
            }
        }

        for (span, data) in fetched_spans {
            for req in span.items {
                let rel_start = (req.offset - span.start) as usize;
                let rel_end = rel_start.saturating_add(req.len as usize);
                if rel_end > data.len() {
                    return Err(IoError::Fs(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        format!(
                            "truncated range response for {uri}: needed {}..{}, got {} bytes",
                            req.offset,
                            req.offset + req.len as u64,
                            data.len()
                        ),
                    )));
                }
                out[req.slot] = data.slice(rel_start..rel_end);
            }
        }

        for (slot, offset, len) in oversized {
            out[slot] = if let Some(val) = validator {
                source
                    .fetch_range_with_meta(offset, offset + len, Some(val))
                    .await?
                    .bytes
            } else {
                source.fetch_range(offset, offset + len).await?
            };
        }

        Ok(out)
    }

    /// Fetch the last `suffix_bytes` of a URI AND its total byte size in a single round-trip
    /// using HTTP `Range: bytes=-{suffix_bytes}` + `Content-Range` (eliminating a separate `HEAD`
    /// RTT for Zarr v3 `sharding_indexed` footers on HTTP(S) and S3).
    ///
    /// Returns `Ok(None)` when the backend/origin does not support suffix ranges or omits the
    /// total size in `Content-Range`, allowing callers to fall back to `fetch_uri_size` +
    /// `fetch_uri_range`.
    pub async fn fetch_uri_suffix_with_size(
        &self,
        uri: &str,
        suffix_bytes: u64,
    ) -> Result<Option<(bytes::Bytes, u64)>, IoError> {
        self.allowlist.check_url(uri)?;
        let source = self.open_source_unchecked(uri)?;
        source.fetch_suffix_with_size(suffix_bytes).await
    }

    /// Fetch the last `suffix_bytes` of a URI along with total size and response validators
    /// (`ETag` / `Last-Modified`).
    pub async fn fetch_uri_suffix_with_meta(
        &self,
        uri: &str,
        suffix_bytes: u64,
    ) -> Result<Option<crate::backend::RangeResponse>, IoError> {
        self.allowlist.check_url(uri)?;
        let source = self.open_source_unchecked(uri)?;
        source.fetch_suffix_with_meta(suffix_bytes).await
    }

    /// Cheaply probe an HTTP(S) or cloud (`s3://`, `gs://`, `az://`/`abfs://`) URI to extract a
    /// freshness validator (`ETag` / `Last-Modified` / `Content-Length`). Returns `None` for
    /// local paths, if the origin does not support the probe, or if no validator headers are
    /// returned.
    pub async fn head_uri_validator(&self, uri: &str) -> Option<String> {
        if self.allowlist.check_url(uri).is_err() {
            return None;
        }
        let http_uri = uri.strip_prefix("/vsicurl/").unwrap_or(uri);
        if http_uri.starts_with("http://") || http_uri.starts_with("https://") {
            let resp = {
                let _upstream_wait = crate::upstream_wait::track_upstream_wait();
                self.client.head(http_uri).send().await.ok()?
            };
            if !resp.status().is_success() {
                return None;
            }
            let et = resp
                .headers()
                .get(reqwest::header::ETAG)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            let lm = resp
                .headers()
                .get(reqwest::header::LAST_MODIFIED)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            let cl = resp
                .headers()
                .get(reqwest::header::CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            if et.is_empty() && lm.is_empty() && cl.is_empty() {
                return None;
            }
            return Some(format!("http:{et}:{lm}:{cl}"));
        }
        if is_cloud_scheme(uri) {
            let source = self.open_source_unchecked(uri).ok()?;
            let rr = source.fetch_range_with_meta(0, 1, None).await.ok()?;
            let et = rr.etag.as_deref().unwrap_or("");
            let lm = rr.last_modified.as_deref().unwrap_or("");
            let cl = rr.total_size.map(|n| n.to_string()).unwrap_or_default();
            if et.is_empty() && lm.is_empty() && cl.is_empty() {
                return None;
            }
            return Some(format!("cloud:{et}:{lm}:{cl}"));
        }
        None
    }

    /// Return the total byte size of a URI using the shared pooled client (`HEAD` for HTTP(S),
    /// `metadata` for local files), or `Ok(None)` on `404`.
    pub async fn fetch_uri_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
        self.allowlist.check_url(uri)?;
        let http_uri = uri.strip_prefix("/vsicurl/").unwrap_or(uri);
        if http_uri.starts_with("http://") || http_uri.starts_with("https://") {
            let limiter = self.limiter_for_uri(http_uri);
            let fetch_deadline = limiter.fetch_deadline();
            let overall_deadline = tokio::time::Instant::now() + fetch_deadline;
            let permit = limiter.acquire_until(overall_deadline).await?;
            let resp = match tokio::time::timeout_at(
                overall_deadline,
                self.client.head(http_uri).send(),
            )
            .await
            {
                Ok(Ok(r)) => r,
                Ok(Err(e)) => {
                    if e.is_timeout() {
                        permit.on_throttle();
                    }
                    return Err(crate::backend::io_error_from_reqwest(e));
                }
                Err(_) => {
                    permit.on_throttle();
                    return Err(crate::retry::deadline_exceeded_error(
                        fetch_deadline,
                        &crate::backend::redact_http_url(http_uri),
                    ));
                }
            };
            let status = resp.status().as_u16();
            if status == 404 {
                permit.on_success();
                return Ok(None);
            }
            if !resp.status().is_success() {
                let has_retry_after = resp.headers().contains_key(reqwest::header::RETRY_AFTER);
                if crate::retry::is_throttle_response(status, has_retry_after) {
                    permit.on_throttle();
                }
                return Err(IoError::HttpStatus {
                    status,
                    url: crate::backend::redact_http_url(http_uri),
                });
            }
            permit.on_success();
            let len = resp
                .headers()
                .get(reqwest::header::CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .ok_or_else(|| IoError::HttpStatus {
                    status: 502,
                    url: crate::backend::redact_http_url(http_uri),
                })?;
            return Ok(Some(len));
        }
        if is_cloud_scheme(uri) {
            let source = self.open_source_unchecked(uri)?;
            return source.fetch_size().await;
        }
        let local = crate::backend::resolve_local_or_reject_scheme(uri)?;
        match std::fs::metadata(local) {
            Ok(meta) => Ok(Some(meta.len())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(IoError::Fs(e)),
        }
    }

    /// List object keys (relative to `uri_prefix`, sorted lexicographically, capped at
    /// `max_keys`) across local directories, `s3://`, `gs://`, and `az://`/`abfs://`.
    ///
    /// The result is the first `max_keys` keys (at most 100,000): cloud listings are read page
    /// by page until that many are collected. A caller that needs every key asks for one more
    /// than it accepts and treats a full result as too many.
    ///
    /// Plain `http://`/`https://` origins return [`IoError::Unsupported`] (`501`) because
    /// static HTTP has no standard object-listing API.
    pub async fn list_uri_prefix(
        &self,
        uri_prefix: &str,
        max_keys: usize,
    ) -> Result<Vec<String>, IoError> {
        self.allowlist.check_url(uri_prefix)?;
        let capped = max_keys.clamp(1, crate::xml::MAX_LIST_KEYS);
        let http_uri = uri_prefix.strip_prefix("/vsicurl/").unwrap_or(uri_prefix);
        if http_uri.starts_with("http://") || http_uri.starts_with("https://") {
            return Err(IoError::Unsupported(
                "prefix listing is unavailable on plain HTTP(S) origins (use s3://, gs://, az://, local filesystem, or specify an explicit snapshot or tag)".into(),
            ));
        }

        let ends_slash = uri_prefix.ends_with('/');
        // A directory-marker object named exactly like the prefix is dropped below; ask for
        // one more key so it does not take the place of a real one.
        let backend_keys = capped + usize::from(ends_slash);
        let probe = if ends_slash {
            format!("{uri_prefix}__probe__")
        } else {
            uri_prefix.to_string()
        };
        let strip_probe = |k: &str| -> String {
            if ends_slash {
                k.strip_suffix("__probe__").unwrap_or(k).to_string()
            } else {
                k.to_string()
            }
        };
        let normalize_relative = |keys: Vec<String>, prefix: &str| -> Vec<String> {
            let mut rel: Vec<String> = keys
                .into_iter()
                .filter_map(|k| {
                    let s = k.strip_prefix(prefix).unwrap_or(&k).trim_start_matches('/');
                    (!s.is_empty()).then(|| s.to_string())
                })
                .collect();
            rel.sort();
            rel.dedup();
            rel.truncate(capped);
            rel
        };

        if let Some((bucket, raw_key)) = crate::s3::parse_s3_uri(&probe) {
            let prefix = strip_probe(raw_key);
            let cfg = self
                .s3_cfg
                .clone()
                .unwrap_or_else(crate::s3::S3Config::from_env_full);
            let origin_key =
                upstream_origin_key(&probe, cfg.endpoint_url.as_deref(), None, None);
            let limiter = self.upstream_limiter.for_origin(&origin_key);
            let keys = crate::s3::list_s3_prefix(
                &crate::s3::S3RequestContext {
                    client: &self.cloud_client,
                    cfg: &cfg,
                    dynamic_creds: Some(&self.inner.dynamic_creds),
                    limiter: Some(&limiter),
                    metrics: Some(&self.metrics),
                },
                bucket,
                &prefix,
                backend_keys,
            )
            .await?;
            return Ok(normalize_relative(keys, &prefix));
        }
        if uri_prefix.starts_with("s3://") || uri_prefix.starts_with("/vsis3/") {
            return Err(IoError::InvalidUri(uri_prefix.to_string()));
        }

        if let Some((bucket, raw_key)) = crate::cloud::parse_gcs_uri(&probe) {
            let prefix = strip_probe(raw_key);
            let cfg = crate::cloud::GcsConfig::from_env();
            let origin_key = upstream_origin_key(&probe, None, Some(&cfg.endpoint), None);
            let limiter = self.upstream_limiter.for_origin(&origin_key);
            let keys = crate::cloud::list_gcs_prefix(
                &crate::cloud::GcsRequestContext {
                    client: &self.cloud_client,
                    cfg: &cfg,
                    token_cache: &self.inner.gcs_token_cache,
                    metrics: &self.metrics,
                    limiter: &limiter,
                },
                bucket,
                &prefix,
                backend_keys,
            )
            .await?;
            return Ok(normalize_relative(keys, &prefix));
        }
        if uri_prefix.starts_with("gs://") || uri_prefix.starts_with("/vsigs/") {
            return Err(IoError::InvalidUri(uri_prefix.to_string()));
        }

        if let Some(mut target) = crate::cloud::parse_azure_uri(&probe, None) {
            let prefix = strip_probe(&target.blob);
            target.blob = prefix.clone();
            let az_cfg = crate::cloud::AzureConfig::from_env();
            let origin_key =
                upstream_origin_key(&probe, None, None, az_cfg.endpoint_override.as_deref());
            let limiter = self.upstream_limiter.for_origin(&origin_key);
            let keys = crate::cloud::list_azure_prefix_with_cache(
                &self.cloud_client,
                &target,
                &az_cfg,
                &self.inner.azure_token_cache,
                backend_keys,
                &self.metrics,
                &limiter,
            )
            .await?;
            return Ok(normalize_relative(keys, &prefix));
        }
        if uri_prefix.starts_with("az://")
            || uri_prefix.starts_with("abfs://")
            || uri_prefix.starts_with("abfss://")
            || uri_prefix.starts_with("/vsiaz/")
        {
            return Err(IoError::InvalidUri(uri_prefix.to_string()));
        }

        let local_raw = crate::backend::resolve_local_or_reject_scheme(uri_prefix)?;
        let path = std::path::Path::new(local_raw);
        let (dir, name_prefix) = if ends_slash || path.is_dir() {
            (path, "")
        } else {
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| std::path::Path::new("."));
            let stem = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            (parent, stem)
        };
        let rd = match std::fs::read_dir(dir) {
            Ok(r) => r,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(IoError::Fs(e)),
        };
        let mut names = Vec::new();
        for entry in rd {
            let entry = entry?;
            let fname = entry.file_name();
            let s = fname.to_string_lossy();
            if name_prefix.is_empty() || s.starts_with(name_prefix) {
                let rel = s.strip_prefix(name_prefix).unwrap_or(&s).to_string();
                if !rel.is_empty() {
                    names.push(rel);
                }
            }
        }
        names.sort();
        names.dedup();
        names.truncate(capped);
        Ok(names)
    }
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct OwnedBlockSlot {
    slot: usize,
    /// Holds `Option<InFlightGuard>` so cancellation or panic auto-aborts the singleflight slot.
    guard: Option<InFlightGuard>,
    offset: u64,
    count: u32,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct BlockWaiter {
    slot: usize,
    key: BlockKey,
    flight: Arc<crate::cache::InFlightBlock>,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct BlockProbeOutcome {
    results: Vec<Option<Arc<DecodedTile>>>,
    owned: Vec<OwnedBlockSlot>,
    waiters: Vec<BlockWaiter>,
    /// Deduplicates identical `tile_indices` within a single `get_blocks_inner` call.
    seen_owned: HashMap<u32, usize>,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct RemoteSpanPayload {
    span: crate::backend::CoalescedSpan,
    data: bytes::Bytes,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
struct RemoteSpanDecodeState<'a> {
    owned: &'a mut [OwnedBlockSlot],
    results: &'a mut [Option<Arc<DecodedTile>>],
    fetch_err: &'a mut Option<IoError>,
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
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
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
impl<'a> BlockFetchContext<'a> {
    fn new<const APPLY_MASK: bool>(
        cog: &'a OpenedCog,
        cog_source: &'a CogSource,
        ifd: &'a IfdMeta,
        ifd_idx: usize,
        tile_indices: &'a [Option<u32>],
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

/// Coalesce and concurrently fetch remote sidecar (1-bit mask IFD or planar alpha) tile ranges
/// for a span, returning the sliced bytes indexed by position within the span.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
async fn fetch_sidecar_span_bytes(
    cog_source: &CogSource,
    remote_val: Option<&crate::backend::RemoteValidator>,
    reqs: Vec<TileByteReq>,
    slot_count: usize,
    task_error_prefix: &'static str,
) -> Result<Vec<Option<bytes::Bytes>>, IoError> {
    let mut bytes_by_slot: Vec<Option<bytes::Bytes>> = vec![None; slot_count];
    let spans = coalesce_ranges(reqs, range_gap_threshold_bytes(), MAX_COALESCED_SPAN);
    let mut set = tokio::task::JoinSet::new();
    for span in spans {
        let src = cog_source.clone();
        let rv = remote_val.cloned();
        set.spawn(async move {
            let b = src
                .fetch_range_with_meta(span.start, span.end, rv.as_ref())
                .await?
                .bytes;
            Ok::<_, IoError>((span, b))
        });
    }
    let mut fetch_err: Option<IoError> = None;
    while let Some(res) = set.join_next().await {
        match res {
            Ok(Ok((span, buf))) => {
                for item in span.items {
                    let rs = (item.offset - span.start) as usize;
                    let re = rs + item.len as usize;
                    if re <= buf.len() {
                        bytes_by_slot[item.slot] = Some(buf.slice(rs..re));
                    } else {
                        fetch_err = Some(IoError::Tiff(TiffError::NeedMoreBytes {
                            required: item.offset.saturating_add(item.len as u64),
                            available: span.start.saturating_add(buf.len() as u64),
                        }));
                    }
                }
            }
            Ok(Err(e)) => fetch_err = Some(e),
            Err(e) => {
                fetch_err = Some(IoError::Fs(std::io::Error::other(format!(
                    "{task_error_prefix}: {e}"
                ))));
            }
        }
    }
    if let Some(e) = fetch_err {
        return Err(e);
    }
    Ok(bytes_by_slot)
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
fn is_cloud_scheme(uri: &str) -> bool {
    uri.starts_with("s3://")
        || uri.starts_with("/vsis3/")
        || uri.starts_with("gs://")
        || uri.starts_with("/vsigs/")
        || uri.starts_with("az://")
        || uri.starts_with("abfs://")
        || uri.starts_with("abfss://")
        || uri.starts_with("/vsiaz/")
}

#[cfg(all(test, feature = "native-io", not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    /// Build a minimal sparse 1-tile tiled TIFF in memory with the given tile size, bit depth,
    /// and TIFF SampleFormat (1=uint, 2=int, 3=float). `TileByteCounts` is 0 so the buffer is
    /// ~200 bytes regardless of tile dimensions.
    fn build_sparse_tiled_tiff(tile_dim: u32, bits_per_sample: u16, sample_format: u16) -> Vec<u8> {
        let entries: [(u16, u16, u32, u32); 12] = [
            (256, 4, 1, tile_dim),              // ImageWidth
            (257, 4, 1, tile_dim),              // ImageLength
            (258, 3, 1, bits_per_sample as u32), // BitsPerSample
            (259, 3, 1, 1),                     // Compression: none
            (262, 3, 1, 1),                     // MinIsBlack
            (277, 3, 1, 1),                     // SamplesPerPixel
            (284, 3, 1, 1),                     // PlanarConfiguration: chunky
            (322, 4, 1, tile_dim),              // TileWidth
            (323, 4, 1, tile_dim),              // TileLength
            (324, 4, 1, 0),                     // TileOffsets: [0] (inline)
            (325, 4, 1, 0),                     // TileByteCounts: [0] (inline sparse)
            (339, 3, 1, sample_format as u32),  // SampleFormat
        ];
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ty, count, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf
    }

    fn write_sparse_tiled_tiff(
        path: &std::path::Path,
        tile_dim: u32,
        bits_per_sample: u16,
        sample_format: u16,
    ) {
        std::fs::write(path, build_sparse_tiled_tiff(tile_dim, bits_per_sample, sample_format))
            .unwrap();
    }

    #[tokio::test]
    async fn decoded_bytes_cap_uses_exact_bytes_per_sample_for_f64_and_i8() {
        let dir = std::env::temp_dir().join(format!(
            "cogzilla-io-cap-475-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        // Float64 (8 bytes/sample), 512x512 tiles => 2 MiB per block.
        // 129 blocks = 258 MiB > 256 MiB cap => must be refused (previously under-counted as 129 MiB).
        let f64_path = dir.join("sparse_f64.tif");
        write_sparse_tiled_tiff(&f64_path, 512, 64, 3);
        let store = CogStore::new(4 * 1024 * 1024);
        let f64_cog = store
            .open_uri(&f64_path.to_string_lossy())
            .await
            .unwrap();
        assert_eq!(
            f64_cog.index.ifds[0].sample_type,
            cogzilla_raster::SampleType::Float64
        );
        let over_cap = vec![Some(0u32); 129];
        let err = store
            .get_blocks(&f64_cog, 0, &over_cap)
            .await
            .expect_err("expected 256 MiB decoded-bytes cap error for 129 Float64 blocks");
        assert!(
            err.to_string().contains("256 MiB"),
            "expected 256 MiB decoded-bytes cap error for 129 Float64 blocks, got: {err}"
        );
        // 128 blocks = exactly 256 MiB => must succeed.
        let at_cap = vec![Some(0u32); 128];
        assert!(store.get_blocks(&f64_cog, 0, &at_cap).await.is_ok());

        // Int8 decodes into BandData::F32 (4 bytes/sample), 512x512 tiles => 1 MiB per block.
        // 257 blocks = 257 MiB > 256 MiB cap => must be refused; 256 blocks = 256 MiB => ok.
        let i8_path = dir.join("sparse_i8.tif");
        write_sparse_tiled_tiff(&i8_path, 512, 8, 2);
        let i8_cog = store
            .open_uri(&i8_path.to_string_lossy())
            .await
            .unwrap();
        assert_eq!(
            i8_cog.index.ifds[0].sample_type,
            cogzilla_raster::SampleType::Int8
        );
        let i8_over = vec![Some(0u32); 257];
        assert!(
            store.get_blocks(&i8_cog, 0, &i8_over).await.is_err(),
            "257 Int8 blocks decode to 257 MiB of BandData::F32 and must exceed the 256 MiB cap"
        );
        let i8_at = vec![Some(0u32); 256];
        assert!(store.get_blocks(&i8_cog, 0, &i8_at).await.is_ok());

        // Uint8 decodes into compact BandData::U8 (1 byte/sample), 512x512 tiles => 256 KiB/block.
        // 300 blocks = 75 MiB <= 256 MiB cap => must succeed.
        let u8_path = dir.join("sparse_u8.tif");
        write_sparse_tiled_tiff(&u8_path, 512, 8, 1);
        let u8_cog = store
            .open_uri(&u8_path.to_string_lossy())
            .await
            .unwrap();
        assert_eq!(
            u8_cog.index.ifds[0].sample_type,
            cogzilla_raster::SampleType::Uint8
        );
        let u8_blocks = vec![Some(0u32); 300];
        assert!(store.get_blocks(&u8_cog, 0, &u8_blocks).await.is_ok());

        // Int32 decodes into BandData::F64 (8 bytes/sample), 512x512 tiles => 2 MiB/block.
        // 129 blocks = 258 MiB > 256 MiB cap => must be refused.
        let i32_path = dir.join("sparse_i32.tif");
        write_sparse_tiled_tiff(&i32_path, 512, 32, 2);
        let i32_cog = store
            .open_uri(&i32_path.to_string_lossy())
            .await
            .unwrap();
        assert_eq!(
            i32_cog.index.ifds[0].sample_type,
            cogzilla_raster::SampleType::Int32
        );
        assert!(
            store.get_blocks(&i32_cog, 0, &over_cap).await.is_err(),
            "129 Int32 blocks decode to 258 MiB of BandData::F64 and must exceed the 256 MiB cap"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn generic_pipeline_enforces_block_count_and_decoded_bytes_caps() {
        let store = crate::byte_store::MemoryByteStore::new();
        store.insert("mem://u8.tif", build_sparse_tiled_tiff(256, 8, 1));
        store.insert("mem://f64.tif", build_sparse_tiled_tiff(512, 64, 3));

        let cache = Arc::new(SingleflightBlockCache::new(4 * 1024 * 1024));
        let u8_cog = open_cog_with_store(&store, "mem://u8.tif", 1).await.unwrap();
        let f64_cog = open_cog_with_store(&store, "mem://f64.tif", 2).await.unwrap();

        // Exceeding MAX_BLOCKS_PER_REQUEST (512) must be rejected before any I/O.
        let over_blocks = vec![0u32; MAX_BLOCKS_PER_REQUEST + 1];
        let err = fetch_cog_blocks_with_store::<_, true>(
            &store,
            &cache,
            None,
            &u8_cog,
            0,
            &over_blocks,
            4,
        )
        .await
        .expect_err("expected 512 source block cap error");
        assert!(
            matches!(
                err.root(),
                IoError::LimitExceeded {
                    limit: 512,
                    actual: 513,
                    ..
                }
            ),
            "expected IoError::LimitExceeded for >512 blocks, got {err:?}"
        );
        assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);
        assert!(
            err.to_string().contains("512 source blocks"),
            "unexpected error for >512 blocks: {err}"
        );

        // Exactly MAX_BLOCKS_PER_REQUEST (512) Uint8 256x256 blocks (32 MiB) must succeed.
        let at_blocks = vec![0u32; MAX_BLOCKS_PER_REQUEST];
        assert!(
            fetch_cog_blocks_with_store::<_, true>(&store, &cache, None, &u8_cog, 0, &at_blocks, 4)
                .await
                .is_ok()
        );

        // 129 Float64 512x512 blocks = 258 MiB > 256 MiB decoded-bytes cap must be rejected.
        let over_decoded = vec![0u32; 129];
        let err = fetch_cog_blocks_with_store::<_, true>(
            &store,
            &cache,
            None,
            &f64_cog,
            0,
            &over_decoded,
            4,
        )
        .await
        .expect_err("expected 256 MiB decoded-bytes cap error");
        assert!(
            matches!(err.root(), IoError::LimitExceeded { .. }),
            "expected IoError::LimitExceeded for >256 MiB decoded bytes, got {err:?}"
        );
        assert_eq!(err.kind(), crate::ErrorKind::LimitExceeded);
        assert!(
            err.to_string().contains("256 MiB"),
            "unexpected error for >256 MiB decoded bytes: {err}"
        );

        // 128 Float64 512x512 blocks = exactly 256 MiB must succeed.
        let at_decoded = vec![0u32; 128];
        assert!(
            fetch_cog_blocks_with_store::<_, true>(
                &store,
                &cache,
                None,
                &f64_cog,
                0,
                &at_decoded,
                4,
            )
            .await
            .is_ok()
        );
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[test]
    fn cog_store_instances_have_distinct_ids_and_isolated_credential_caches() {
        let store_a = CogStore::new(1024 * 1024);
        let store_b = CogStore::new(1024 * 1024);
        let store_a_clone = store_a.clone();

        assert_ne!(store_a.store_id(), store_b.store_id());
        assert_eq!(store_a.store_id(), store_a_clone.store_id());

        assert!(!Arc::ptr_eq(
            store_a.dynamic_creds_cache(),
            store_b.dynamic_creds_cache()
        ));
        assert!(!Arc::ptr_eq(
            store_a.gcs_token_cache(),
            store_b.gcs_token_cache()
        ));
        assert!(!Arc::ptr_eq(
            store_a.azure_token_cache(),
            store_b.azure_token_cache()
        ));
        assert!(Arc::ptr_eq(
            store_a.dynamic_creds_cache(),
            store_a_clone.dynamic_creds_cache()
        ));
        assert!(Arc::ptr_eq(
            store_a.gcs_token_cache(),
            store_a_clone.gcs_token_cache()
        ));
        assert!(Arc::ptr_eq(
            store_a.azure_token_cache(),
            store_a_clone.azure_token_cache()
        ));

        let s3_a = store_a.open_source("s3://bucket-a/key.tif").expect("s3 a");
        let s3_b = store_b.open_source("s3://bucket-a/key.tif").expect("s3 b");
        match (&s3_a, &s3_b) {
            (
                CogSource::RemoteS3 {
                    dynamic_creds: dc_a,
                    ..
                },
                CogSource::RemoteS3 {
                    dynamic_creds: dc_b,
                    ..
                },
            ) => {
                assert!(Arc::ptr_eq(dc_a, store_a.dynamic_creds_cache()));
                assert!(Arc::ptr_eq(dc_b, store_b.dynamic_creds_cache()));
                assert!(!Arc::ptr_eq(dc_a, dc_b));
            }
            _ => panic!("expected RemoteS3 sources"),
        }

        let gs_a = store_a.open_source("gs://bucket-a/key.tif").expect("gs a");
        let gs_b = store_b.open_source("gs://bucket-a/key.tif").expect("gs b");
        match (&gs_a, &gs_b) {
            (
                CogSource::RemoteGcs {
                    token_cache: tc_a, ..
                },
                CogSource::RemoteGcs {
                    token_cache: tc_b, ..
                },
            ) => {
                assert!(Arc::ptr_eq(tc_a, store_a.gcs_token_cache()));
                assert!(Arc::ptr_eq(tc_b, store_b.gcs_token_cache()));
                assert!(!Arc::ptr_eq(tc_a, tc_b));
            }
            _ => panic!("expected RemoteGcs sources"),
        }

        let az_a = store_a
            .open_source("az://acct/container/key.tif")
            .expect("az a");
        let az_b = store_b
            .open_source("az://acct/container/key.tif")
            .expect("az b");
        match (&az_a, &az_b) {
            (
                CogSource::RemoteAzure {
                    token_cache: tc_a, ..
                },
                CogSource::RemoteAzure {
                    token_cache: tc_b, ..
                },
            ) => {
                assert!(Arc::ptr_eq(tc_a, store_a.azure_token_cache()));
                assert!(Arc::ptr_eq(tc_b, store_b.azure_token_cache()));
                assert!(!Arc::ptr_eq(tc_a, tc_b));
            }
            _ => panic!("expected RemoteAzure sources"),
        }
    }

    #[test]
    fn cog_store_and_cloud_configs_debug_and_default() {
        let store = CogStore::new(1024 * 1024);
        let dbg = format!("{store:?}");
        assert!(dbg.contains("CogStore"));
        assert!(dbg.contains("invalidation_epoch"));

        let gcs = crate::cloud::GcsConfig {
            bearer_token: Some("super-secret-gcs-token".into()),
            ..Default::default()
        };
        let gcs_dbg = format!("{gcs:?}");
        assert!(gcs_dbg.contains("GcsConfig"));
        assert!(gcs_dbg.contains("has_bearer_token: true"));
        assert!(!gcs_dbg.contains("super-secret-gcs-token"));

        let az = crate::cloud::AzureConfig {
            access_key: Some("super-secret-az-key".into()),
            ..Default::default()
        };
        let az_dbg = format!("{az:?}");
        assert!(az_dbg.contains("AzureConfig"));
        assert!(az_dbg.contains("has_access_key: true"));
        assert!(!az_dbg.contains("super-secret-az-key"));
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn clear_open_uris_during_inflight_open_does_not_poison_cache() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let tiff_bytes = Arc::new(build_sparse_tiled_tiff(256, 8, 1));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let first_started = Arc::new(tokio::sync::Notify::new());
        let first_proceed = Arc::new(tokio::sync::Notify::new());
        let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let srv_started = Arc::clone(&first_started);
        let srv_proceed = Arc::clone(&first_proceed);
        let srv_hits = Arc::clone(&hits);
        let srv_bytes = Arc::clone(&tiff_bytes);

        let server = tokio::spawn(async move {
            for req_idx in 0..2usize {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut req_buf = [0u8; 2048];
                let _ = sock.read(&mut req_buf).await.unwrap();
                let hit = srv_hits.fetch_add(1, Ordering::SeqCst);
                if req_idx == 0 {
                    srv_started.notify_one();
                    srv_proceed.notified().await;
                }
                let etag = if hit == 0 { "\"v1\"" } else { "\"v2\"" };
                let total = srv_bytes.len();
                let header = format!(
                    "HTTP/1.1 206 Partial Content\r\n\
                     Content-Type: image/tiff\r\n\
                     ETag: {etag}\r\n\
                     Content-Range: bytes 0-{}/{total}\r\n\
                     Content-Length: {total}\r\n\
                     Connection: close\r\n\r\n",
                    total - 1
                );
                sock.write_all(header.as_bytes()).await.unwrap();
                sock.write_all(&srv_bytes).await.unwrap();
                let _ = sock.shutdown().await;
            }
        });

        let store = Arc::new(CogStore::new(1024 * 1024));
        let uri = format!("http://{addr}/scene.tif");

        let s1 = Arc::clone(&store);
        let u1 = uri.clone();
        let h1 = tokio::spawn(async move { s1.open_uri(&u1).await.unwrap() });

        first_started.notified().await;
        // Clear open URIs while the first open is still in flight.
        store.clear_open_uris();
        first_proceed.notify_one();

        let cog_v1 = h1.await.unwrap();
        assert_eq!(
            cog_v1.validator.as_ref().and_then(|v| v.etag.as_deref()),
            Some("\"v1\"")
        );

        // Next open MUST miss the cache and re-fetch v2 rather than returning stale v1.
        let cog_v2 = store.open_uri(&uri).await.unwrap();
        assert_eq!(
            cog_v2.validator.as_ref().and_then(|v| v.etag.as_deref()),
            Some("\"v2\"")
        );
        assert_ne!(cog_v1.id, cog_v2.id);
        assert_eq!(hits.load(Ordering::SeqCst), 2);

        server.await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn run_heavy_cpu_holds_permit_until_blocking_closure_finishes_after_cancel() {
        let store = Arc::new(CogStore::new(1024 * 1024));
        let initial_permits = store.heavy_cpu_sem.available_permits();
        assert!(initial_permits >= 1);

        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();

        let store_c = Arc::clone(&store);
        let handle = tokio::spawn(async move {
            store_c
                .run_heavy_cpu(move || {
                    let _ = started_tx.send(());
                    let _ = release_rx.recv();
                })
                .await
        });

        // Wait until the blocking closure is actively running on Tokio's blocking pool.
        started_rx.await.unwrap();
        assert_eq!(
            store.heavy_cpu_sem.available_permits(),
            initial_permits - 1,
            "permit must be acquired while blocking closure runs"
        );

        // Cancel and drop the outer async task while the blocking closure is still blocked.
        handle.abort();
        let _ = handle.await;

        // Permit MUST remain held until the blocking closure actually exits!
        assert_eq!(
            store.heavy_cpu_sem.available_permits(),
            initial_permits - 1,
            "permit must stay held after outer future cancellation while blocking work continues"
        );

        // Unblock the closure and verify the permit is released once the blocking work finishes.
        release_tx.send(()).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while store.heavy_cpu_sem.available_permits() != initial_permits {
            assert!(
                std::time::Instant::now() < deadline,
                "permit was not released after blocking closure completed"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(store.heavy_cpu_sem.available_permits(), initial_permits);
    }

    #[test]
    fn range_gap_threshold_from_lookup_parses_clamps_and_falls_back() {
        assert_eq!(
            range_gap_threshold_bytes_from_lookup(&|_| None),
            DEFAULT_RANGE_GAP_KB * 1024
        );
        assert_eq!(
            range_gap_threshold_bytes_from_lookup(&|k| {
                (k == RANGE_GAP_KB_ENV).then(|| " 64 ".into())
            }),
            64 * 1024
        );
        assert_eq!(
            range_gap_threshold_bytes_from_lookup(&|k| {
                (k == RANGE_GAP_KB_ENV).then(|| "0".into())
            }),
            0
        );
        assert_eq!(
            range_gap_threshold_bytes_from_lookup(&|k| {
                (k == RANGE_GAP_KB_ENV).then(|| "4096".into())
            }),
            MAX_RANGE_GAP_KB * 1024
        );
        assert_eq!(
            range_gap_threshold_bytes_from_lookup(&|k| {
                (k == RANGE_GAP_KB_ENV).then(|| "bogus".into())
            }),
            DEFAULT_RANGE_GAP_KB * 1024
        );
    }

    #[test]
    fn block_indices_for_window_covers_tiled_planar_and_stripped_layouts() {
        let base_bytes = build_sparse_tiled_tiff(256, 8, 1);

        // 1. Tiled chunky: 1000x800 with 256x256 tiles -> 4 across x 4 down.
        let mut chunky_idx = parse_cog(&base_bytes).unwrap();
        let mut ifd = chunky_idx.ifds[0].clone();
        ifd.width = 1000;
        ifd.height = 800;
        ifd.tile_width = 256;
        ifd.tile_height = 256;
        ifd.tiles_across = 4;
        ifd.tiles_down = 4;
        ifd.planar_config = cogzilla_tiff::PlanarConfig::Chunky;
        ifd.samples_per_pixel = 3;
        ifd.is_stripped = false;
        chunky_idx.ifds = Arc::from([ifd]);
        let chunky = OpenedCog::from_index(1, "mem://chunky.tif", chunky_idx);

        // Single interior tile (tx=1, ty=1 -> idx 5).
        assert_eq!(chunky.block_indices_for_window(0, 256, 256, 512, 512), vec![5]);
        // Straddling 2x2 tiles (tx=0..=1, ty=1..=2 -> row 1: 4, 5; row 2: 8, 9).
        assert_eq!(
            chunky.block_indices_for_window(0, 200, 300, 400, 600),
            vec![4, 5, 8, 9]
        );
        // Window exceeding image bounds clamps cleanly to right/bottom edge.
        assert_eq!(
            chunky.block_indices_for_window(0, 900, 700, 5000, 5000),
            vec![11, 15]
        );
        // Empty, inverted, out-of-bounds, and invalid IFD windows return empty.
        assert!(chunky.block_indices_for_window(0, 100, 100, 100, 200).is_empty());
        assert!(chunky.block_indices_for_window(0, 300, 100, 200, 200).is_empty());
        assert!(chunky.block_indices_for_window(0, 1000, 0, 1200, 100).is_empty());
        assert!(chunky.block_indices_for_window(99, 0, 0, 100, 100).is_empty());

        // 2. Tiled planar: 512x512 with 256x256 tiles (2x2 = 4 per plane), 3 bands.
        let mut planar_idx = parse_cog(&base_bytes).unwrap();
        let mut ifd = planar_idx.ifds[0].clone();
        ifd.width = 512;
        ifd.height = 512;
        ifd.tile_width = 256;
        ifd.tile_height = 256;
        ifd.tiles_across = 2;
        ifd.tiles_down = 2;
        ifd.planar_config = cogzilla_tiff::PlanarConfig::Planar;
        ifd.layout.planar_config = cogzilla_tiff::PlanarConfig::Planar;
        ifd.samples_per_pixel = 3;
        ifd.layout.samples_per_pixel = 3;
        ifd.is_stripped = false;
        ifd.layout.is_stripped = false;
        planar_idx.ifds = Arc::from([ifd]);
        let planar = OpenedCog::from_index(2, "mem://planar.tif", planar_idx);
        // Bottom-right tile (tx=1, ty=1 -> xy=3) across 3 planes: 3, 7, 11.
        assert_eq!(
            planar.block_indices_for_window(0, 256, 256, 512, 512),
            vec![3, 7, 11]
        );

        // 3. Stripped chunky: 500x100 with 32 rows per strip -> 1 across x 4 strips.
        let mut stripped_idx = parse_cog(&base_bytes).unwrap();
        let mut ifd = stripped_idx.ifds[0].clone();
        ifd.width = 500;
        ifd.height = 100;
        ifd.tile_width = 500;
        ifd.tile_height = 32;
        ifd.tiles_across = 1;
        ifd.tiles_down = 4;
        ifd.planar_config = cogzilla_tiff::PlanarConfig::Chunky;
        ifd.samples_per_pixel = 1;
        ifd.is_stripped = true;
        stripped_idx.ifds = Arc::from([ifd]);
        let stripped = OpenedCog::from_index(3, "mem://stripped.tif", stripped_idx);
        // Rows 30..70 touch strips 0 (0..32), 1 (32..64), and 2 (64..96).
        assert_eq!(
            stripped.block_indices_for_window(0, 10, 30, 200, 70),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn cog_store_builder_configures_caches_allowlist_and_coalescing() {
        let allowlist = crate::allowlist::UrlAllowlist::new(
            vec!["https://example.com/public/".to_string()],
            false,
        );
        let store = CogStore::builder()
            .cache_mb(32)
            .raw_cache_mb(8)
            .allowlist(allowlist)
            .range_coalescing(false)
            .build();

        assert_eq!(store.cache.current_bytes(), 0);
        assert_eq!(store.raw_cache.current_bytes(), 0);
        assert!(store.disk_cache.is_none());
        assert!(store.allowlist().check_url("https://example.com/public/a.tif").is_ok());
        assert!(store.allowlist().check_url("https://evil.example/a.tif").is_err());
    }

    #[tokio::test]
    async fn byte_range_conversions_with_memory_byte_store_and_cog_store() {
        use crate::ByteRange;
        use crate::byte_store::{ByteStore, MemoryByteStore};

        let payload = b"0123456789abcdefghijklmnopqrstuvwxyz";
        let r1 = ByteRange::from_start_end(4, 10).unwrap();
        let r2 = ByteRange::from_offset_len(10, 6).unwrap();
        let r_empty = ByteRange::from_start_end(12, 12).unwrap();
        let r3 = ByteRange::from_start_end(30, 36).unwrap();

        // 1. MemoryByteStore (offset, len) via ByteRange::to_offset_len
        let mem = MemoryByteStore::new();
        mem.insert("mem://blob.bin", payload.as_slice());
        for range in [r1, r2, r_empty, r3] {
            let (offset, len) = range.to_offset_len();
            let resp = mem.get_range("mem://blob.bin", offset, len).await.unwrap();
            assert_eq!(
                &resp.bytes[..],
                &payload[range.start as usize..range.end as usize]
            );
        }

        // 2. CogStore fetch_uri_byte_range & fetch_uri_byte_ranges on a local file
        let tmp_path = std::env::temp_dir().join(format!(
            "cogzilla-io-byte-range-{}.bin",
            std::process::id()
        ));
        std::fs::write(&tmp_path, payload).unwrap();
        let uri = tmp_path.to_str().unwrap();

        let store = CogStore::builder().range_coalescing(false).build();

        // Single range matches fetch_uri_range
        let single = store.fetch_uri_byte_range(uri, r1).await.unwrap();
        let single_raw = store.fetch_uri_range(uri, r1.start, r1.end).await.unwrap();
        assert_eq!(single, single_raw);
        assert_eq!(&single[..], b"456789");

        // Empty slice returns empty vec
        assert!(store.fetch_uri_byte_ranges(uri, &[]).await.unwrap().is_empty());

        // Multi-range matches fetch_uri_ranges and preserves caller order + empty ranges
        let ranges = [r3, r_empty, r1, r2];
        let offset_lens: Vec<(u64, u64)> = ranges.iter().map(|r| r.to_offset_len()).collect();
        let batch = store.fetch_uri_byte_ranges(uri, &ranges).await.unwrap();
        let batch_raw = store.fetch_uri_ranges(uri, &offset_lens).await.unwrap();
        assert_eq!(batch, batch_raw);
        assert_eq!(&batch[0][..], b"uvwxyz");
        assert!(batch[1].is_empty());
        assert_eq!(&batch[2][..], b"456789");
        assert_eq!(&batch[3][..], b"abcdef");

        let _ = std::fs::remove_file(&tmp_path);
    }

    fn build_non_sparse_tiled_u8_tiff(tile_dim: u32) -> Vec<u8> {
        let tile_bytes = (tile_dim * tile_dim) as usize;
        let tile_offset: u32 = 8 + 2 + 12 * 12 + 4;
        let entries: [(u16, u16, u32, u32); 12] = [
            (256, 4, 1, tile_dim),          // ImageWidth
            (257, 4, 1, tile_dim),          // ImageLength
            (258, 3, 1, 8),                 // BitsPerSample
            (259, 3, 1, 1),                 // Compression: none
            (262, 3, 1, 1),                 // MinIsBlack
            (277, 3, 1, 1),                 // SamplesPerPixel
            (284, 3, 1, 1),                 // PlanarConfiguration: chunky
            (322, 4, 1, tile_dim),          // TileWidth
            (323, 4, 1, tile_dim),          // TileLength
            (324, 4, 1, tile_offset),       // TileOffsets
            (325, 4, 1, tile_bytes as u32), // TileByteCounts
            (339, 3, 1, 1),                 // SampleFormat: uint
        ];
        let mut buf = Vec::with_capacity(tile_offset as usize + tile_bytes);
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ty, count, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(buf.len(), tile_offset as usize);
        buf.extend((0..tile_bytes).map(|i| (i % 251) as u8));
        buf
    }

    fn sample_valid_rpc(lat_off: f64) -> cogzilla_tiff::RpcCoeffs {
        let mut line_num = [0.0f64; 20];
        line_num[2] = -1.0;
        let mut line_den = [0.0f64; 20];
        line_den[0] = 1.0;
        let mut samp_num = [0.0f64; 20];
        samp_num[1] = 1.0;
        let mut samp_den = [0.0f64; 20];
        samp_den[0] = 1.0;
        cogzilla_tiff::RpcCoeffs {
            err_bias: 1.0,
            err_rand: 0.5,
            line_off: 8.0,
            samp_off: 8.0,
            lat_off,
            long_off: -122.25,
            height_off: 100.0,
            line_scale: 8.0,
            samp_scale: 8.0,
            lat_scale: 0.05,
            long_scale: 0.05,
            height_scale: 500.0,
            line_num_coeff: line_num,
            line_den_coeff: line_den,
            samp_num_coeff: samp_num,
            samp_den_coeff: samp_den,
            pixel_is_area: false,
        }
    }

    #[tokio::test]
    async fn with_rpc_memoizes_view_id_hits_block_cache_and_clears_on_invalidation() {
        let dir = std::env::temp_dir().join(format!(
            "cogzilla-io-rpc-views-1225-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path_a = dir.join("a.tif");
        let path_b = dir.join("b.tif");
        std::fs::write(&path_a, build_non_sparse_tiled_u8_tiff(16)).unwrap();
        std::fs::write(&path_b, build_non_sparse_tiled_u8_tiff(16)).unwrap();

        let store = CogStore::new(4 * 1024 * 1024);
        let uri_a = path_a.to_string_lossy().to_string();
        let uri_b = path_b.to_string_lossy().to_string();
        let cog_a = store.open_uri(&uri_a).await.unwrap();
        let cog_b = store.open_uri(&uri_b).await.unwrap();

        let rpc1 = sample_valid_rpc(37.75);
        let view1 = store.with_rpc(&cog_a, rpc1.clone());
        let view2 = store.with_rpc(&cog_a, rpc1.clone());
        assert_ne!(view1.id, cog_a.id);
        assert_eq!(view1.id, view2.id, "repeat with_rpc must reuse the same view id");
        assert!(Arc::ptr_eq(&view1, &view2), "repeat with_rpc must return the same Arc");

        // Canonicalization: -0.0 and +0.0 must map to the same memoized view.
        let mut rpc1_neg_zero = rpc1.clone();
        rpc1_neg_zero.line_num_coeff[0] = -0.0;
        let view_neg_zero = store.with_rpc(&cog_a, rpc1_neg_zero);
        assert!(Arc::ptr_eq(&view1, &view_neg_zero));

        // Distinct RpcCoeffs gets a distinct view id.
        let rpc2 = sample_valid_rpc(38.25);
        let view_other_rpc = store.with_rpc(&cog_a, rpc2);
        assert_ne!(view_other_rpc.id, view1.id);

        // Chained with_nodata also hits its cache because view1.id is stable.
        let nd1 = store.with_nodata(&view1, Some(0.0));
        let nd2 = store.with_nodata(&view2, Some(0.0));
        assert!(Arc::ptr_eq(&nd1, &nd2));

        // First block fetch populates the decoded block cache; repeat calls with freshly
        // obtained with_rpc views must hit the cache and NOT grow cache bytes.
        let blocks1 = store.get_blocks(&view1, 0, &[Some(0)]).await.unwrap();
        let first_tile = blocks1[0].as_ref().expect("decoded tile 0");
        let bytes_after_first = store.cache.current_bytes();
        assert!(bytes_after_first > 0);

        for _ in 0..4 {
            let v = store.with_rpc(&cog_a, rpc1.clone());
            assert_eq!(v.id, view1.id);
            let cached = store
                .cache
                .try_get_fast(&BlockKey {
                    dataset_id: v.id,
                    ifd_idx: 0,
                    tile_idx: 0,
                })
                .expect("repeat with_rpc view must hit decoded block cache");
            assert!(Arc::ptr_eq(&cached, first_tile));
            let blocks = store.get_blocks(&v, 0, &[Some(0)]).await.unwrap();
            assert!(Arc::ptr_eq(blocks[0].as_ref().unwrap(), first_tile));
        }
        assert_eq!(
            store.cache.current_bytes(),
            bytes_after_first,
            "block cache bytes must not grow across repeat with_rpc requests"
        );

        // Also attach an RPC view on cog_b so we can verify selective invalidation.
        let view_b = store.with_rpc(&cog_b, rpc1.clone());
        assert!(store.inner.rpc_views.len() >= 3);

        // invalidate_uri(uri_a) prunes cog_a's rpc_views and chained nodata_views,
        // while keeping cog_b's rpc_view intact.
        store.invalidate_uri(&uri_a, Some(cog_a.id));
        assert_eq!(store.inner.rpc_views.len(), 1);
        assert_eq!(store.inner.nodata_views.len(), 0);
        assert!(Arc::ptr_eq(&store.with_rpc(&cog_b, rpc1.clone()), &view_b));

        // clear_open_uris clears remaining rpc_views cleanly.
        store.clear_open_uris();
        assert!(store.inner.rpc_views.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn with_nodata_evicts_lru_without_clearing_warm_views() {
        let dir = std::env::temp_dir().join(format!(
            "cogzilla-io-nodata-lru-1022-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.tif");
        std::fs::write(&path, build_non_sparse_tiled_u8_tiff(16)).unwrap();

        let store = CogStore::new(4 * 1024 * 1024);
        let cog = store.open_uri(&path.to_string_lossy()).await.unwrap();

        let mut views = Vec::with_capacity(MAX_NODATA_VIEWS);
        for i in 0..MAX_NODATA_VIEWS {
            views.push(store.with_nodata(&cog, Some((i + 1) as f64)));
        }
        assert_eq!(store.inner.nodata_views.len(), MAX_NODATA_VIEWS);

        // Touch view 0 so view 1 becomes the coldest entry.
        let hot0 = store.with_nodata(&cog, Some(1.0));
        assert!(Arc::ptr_eq(&hot0, &views[0]));

        // Inserting the (N+1)th distinct nodata override must evict only view 1 (coldest),
        // keeping view 0 and all other warm entries intact with their original view IDs.
        let extra = store.with_nodata(&cog, Some((MAX_NODATA_VIEWS + 1) as f64));
        assert_eq!(
            store.inner.nodata_views.len(),
            MAX_NODATA_VIEWS,
            "nodata_views must stay at cap rather than clearing all entries"
        );
        assert!(
            Arc::ptr_eq(&store.with_nodata(&cog, Some(1.0)), &views[0]),
            "hot entry 0 must remain cached after (N+1)th insert"
        );
        assert!(
            Arc::ptr_eq(&store.with_nodata(&cog, Some(3.0)), &views[2]),
            "warm entry 2 must remain cached after (N+1)th insert"
        );
        assert!(
            Arc::ptr_eq(
                &store.with_nodata(&cog, Some((MAX_NODATA_VIEWS + 1) as f64)),
                &extra
            ),
            "newly inserted entry must be cached"
        );
        let reopened_1 = store.with_nodata(&cog, Some(2.0));
        assert_ne!(
            reopened_1.id, views[1].id,
            "coldest entry 1 must have been evicted and re-created with a fresh id"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn with_rpc_evicts_lru_without_clearing_warm_views() {
        let dir = std::env::temp_dir().join(format!(
            "cogzilla-io-rpc-lru-1022-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.tif");
        std::fs::write(&path, build_non_sparse_tiled_u8_tiff(16)).unwrap();

        let store = CogStore::new(4 * 1024 * 1024);
        let cog = store.open_uri(&path.to_string_lossy()).await.unwrap();

        let mut views = Vec::with_capacity(MAX_RPC_VIEWS);
        for i in 0..MAX_RPC_VIEWS {
            let rpc = sample_valid_rpc(30.0 + (i as f64) * 0.01);
            views.push(store.with_rpc(&cog, rpc));
        }
        assert_eq!(store.inner.rpc_views.len(), MAX_RPC_VIEWS);

        // Touch view 0 so view 1 becomes the coldest entry.
        let hot0 = store.with_rpc(&cog, sample_valid_rpc(30.0));
        assert!(Arc::ptr_eq(&hot0, &views[0]));

        // Inserting the (N+1)th distinct RPC must evict only view 1 (coldest), keeping
        // view 0 and all other warm entries cached with identical IDs.
        let extra_rpc = sample_valid_rpc(30.0 + (MAX_RPC_VIEWS as f64) * 0.01);
        let extra = store.with_rpc(&cog, extra_rpc.clone());
        assert_eq!(
            store.inner.rpc_views.len(),
            MAX_RPC_VIEWS,
            "rpc_views must stay at cap rather than clearing all entries"
        );
        assert!(
            Arc::ptr_eq(&store.with_rpc(&cog, sample_valid_rpc(30.0)), &views[0]),
            "hot entry 0 must remain cached after (N+1)th insert"
        );
        assert!(
            Arc::ptr_eq(&store.with_rpc(&cog, sample_valid_rpc(30.02)), &views[2]),
            "warm entry 2 must remain cached after (N+1)th insert"
        );
        assert!(
            Arc::ptr_eq(&store.with_rpc(&cog, extra_rpc), &extra),
            "newly inserted RPC view must be cached"
        );
        let reopened_1 = store.with_rpc(&cog, sample_valid_rpc(30.01));
        assert_ne!(
            reopened_1.id, views[1].id,
            "coldest entry 1 must have been evicted and re-created with a fresh id"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    const TEST_CA_PEM_1: &str = "\
-----BEGIN CERTIFICATE-----
MIICHjCCAcQCCQDL3eB7rhbr0DAKBggqhkjOPQQDAjAdMRswGQYDVQQDDBJDb2d6
aWxsYSBUZXN0IENBIDEwHhcNMjYxMjAxMjE1NjAyWhcNMzYxMTI4MjE1NjAyWjAd
MRswGQYDVQQDDBJDb2d6aWxsYSBUZXN0IENBIDEwggFLMIIBAwYHKoZIzj0CATCB
9wIBATAsBgcqhkjOPQEBAiEA/////wAAAAEAAAAAAAAAAAAAAAD/////////////
//8wWwQg/////wAAAAEAAAAAAAAAAAAAAAD///////////////wEIFrGNdiqOpPn
s+u9VXaYhrxlHQawzFOw9jvOPD4n0mBLAxUAxJ02CIbnBJNqZnjhE50mt4GffpAE
QQRrF9Hy4SxCR/i85uVjpEDydwN9gS3rM6D0oTlF2JjClk/jQuL+Gn+bjufrSnwP
nhYrzjNXazFezsu2QGg3v1H1AiEA/////wAAAAD//////////7zm+q2nF56E87nK
wvxjJVECAQEDQgAEj42JHMwkvPXKkMLathHd4oIOEBhsZ7kISfGDUKmA/xZT6UhV
AbWuxM0sI01u+VyQu95JNFkbkSwHXeVjbOQPJDAKBggqhkjOPQQDAgNIADBFAiBz
nMhQU90tkyUsYI7cz3AZUB446XqERrxqPBJBJ/U09QIhALhUu3eVf9ycC6sRXRbx
fcI25uHCmd8RUy+eiWLTN0ju
-----END CERTIFICATE-----
";

    const TEST_CA_PEM_2: &str = "\
-----BEGIN CERTIFICATE-----
MIICHzCCAcQCCQCXAD1YteuC6zAKBggqhkjOPQQDAjAdMRswGQYDVQQDDBJDb2d6
aWxsYSBUZXN0IENBIDIwHhcNMjYxMjAxMjE1NjAyWhcNMzYxMTI4MjE1NjAyWjAd
MRswGQYDVQQDDBJDb2d6aWxsYSBUZXN0IENBIDIwggFLMIIBAwYHKoZIzj0CATCB
9wIBATAsBgcqhkjOPQEBAiEA/////wAAAAEAAAAAAAAAAAAAAAD/////////////
//8wWwQg/////wAAAAEAAAAAAAAAAAAAAAD///////////////wEIFrGNdiqOpPn
s+u9VXaYhrxlHQawzFOw9jvOPD4n0mBLAxUAxJ02CIbnBJNqZnjhE50mt4GffpAE
QQRrF9Hy4SxCR/i85uVjpEDydwN9gS3rM6D0oTlF2JjClk/jQuL+Gn+bjufrSnwP
nhYrzjNXazFezsu2QGg3v1H1AiEA/////wAAAAD//////////7zm+q2nF56E87nK
wvxjJVECAQEDQgAEFxRSH0KCK++sVIBPyBMclm3POYfgVQnpH7VKNrC+14KMdc8h
k8NUMGwGLN4mHSwNsJLtuBEXaYHwt8wCr5131zAKBggqhkjOPQQDAgNJADBGAiEA
4CALWi0AoBHKks6Ds16sNStjKpKX5B7uSBAp9iGJvFoCIQDA1/eouoWnkagqXb//
XMoRBOr1UxTegx7x9Finp1A31Q==
-----END CERTIFICATE-----
";

    #[test]
    fn custom_ca_bundle_parses_single_and_multi_cert_pem_and_attaches_to_reqwest_builder() {
        let single = parse_pem_ca_certs(TEST_CA_PEM_1.as_bytes()).expect("valid single PEM cert");
        assert_eq!(single.len(), 1);

        let bundle_pem = format!("{TEST_CA_PEM_1}\n{TEST_CA_PEM_2}");
        let bundle = parse_pem_ca_certs(bundle_pem.as_bytes()).expect("valid multi-cert PEM bundle");
        assert_eq!(bundle.len(), 2);

        // Attaching parsed CA certs to reqwest::Client::builder() succeeds cleanly.
        let _client = apply_custom_ca_certs(reqwest::Client::builder(), &bundle)
            .build()
            .expect("reqwest client with custom CA bundle");

        // Programmatic CogStoreBuilder::custom_ca_pem and CogStore::with_extra_ca_pem
        // attach certs cleanly and survive with_allowlist client rebuilds.
        let store = CogStore::builder()
            .cache_mb(4)
            .custom_ca_pem(bundle_pem.as_bytes().to_vec())
            .build();
        assert!(store.custom_ca_certs.len() >= 2);
        let before = store.custom_ca_certs.len();
        let store = store.with_allowlist(crate::allowlist::UrlAllowlist::new(
            vec!["https://private-s3.internal/".into()],
            false,
        ));
        assert_eq!(
            store.custom_ca_certs.len(),
            before,
            "with_allowlist must preserve custom CA certs"
        );
    }

    #[test]
    fn custom_ca_bundle_env_var_priority_and_deduplication() {
        let paths = custom_ca_bundle_paths_from(|var| match var {
            "SSL_CERT_FILE" => Some("  /etc/ssl/corp-ca.pem  ".to_string()),
            "AWS_CA_BUNDLE" => Some("/etc/ssl/corp-ca.pem".to_string()),
            "CURL_CA_BUNDLE" => Some("   ".to_string()),
            "REQUESTS_CA_BUNDLE" => Some("/etc/ssl/extra-ca.pem".to_string()),
            _ => None,
        });
        assert_eq!(
            paths,
            vec![
                ("SSL_CERT_FILE", "/etc/ssl/corp-ca.pem".to_string()),
                ("REQUESTS_CA_BUNDLE", "/etc/ssl/extra-ca.pem".to_string()),
            ]
        );
    }

    #[test]
    fn custom_ca_bundle_missing_and_invalid_files_emit_warnings_without_panicking() {
        let dir = std::env::temp_dir().join(format!(
            "cogzilla_ca_bundle_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let valid_path = dir.join("valid-ca.pem");
        let invalid_path = dir.join("invalid-ca.pem");
        let missing_path = dir.join("does-not-exist.pem");
        std::fs::write(&valid_path, TEST_CA_PEM_1).unwrap();
        std::fs::write(&invalid_path, b"not a valid PEM certificate").unwrap();

        let paths = vec![
            ("SSL_CERT_FILE", missing_path.to_string_lossy().to_string()),
            ("AWS_CA_BUNDLE", invalid_path.to_string_lossy().to_string()),
            ("CURL_CA_BUNDLE", valid_path.to_string_lossy().to_string()),
        ];
        let (certs, warnings) = load_custom_ca_certs_from_paths(&paths);
        assert_eq!(certs.len(), 1, "valid bundle must still be loaded");
        assert_eq!(warnings.len(), 2, "missing and invalid bundles must warn");
        assert!(
            warnings[0].contains("SSL_CERT_FILE") && warnings[0].contains("failed to read"),
            "unexpected missing-file warning: {}",
            warnings[0]
        );
        assert!(
            warnings[1].contains("AWS_CA_BUNDLE") && warnings[1].contains("failed to parse"),
            "unexpected invalid-PEM warning: {}",
            warnings[1]
        );

        let err = CogStore::new(4 * 1024 * 1024)
            .with_extra_ca_pem(b"not a pem")
            .unwrap_err();
        assert!(
            err.to_string().contains("failed to parse PEM CA certificates"),
            "unexpected error: {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn format_error_chain_surfaces_nested_tls_cause_and_deduplicates() {
        #[derive(Debug)]
        struct ChainErr {
            msg: &'static str,
            src: Option<Box<ChainErr>>,
        }
        impl std::fmt::Display for ChainErr {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.msg)
            }
        }
        impl std::error::Error for ChainErr {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                self.src.as_deref().map(|s| s as &(dyn std::error::Error + 'static))
            }
        }

        let err = ChainErr {
            msg: "error sending request",
            src: Some(Box::new(ChainErr {
                msg: "client error (Connect)",
                src: Some(Box::new(ChainErr {
                    msg: "invalid peer certificate: UnknownIssuer",
                    src: Some(Box::new(ChainErr {
                        msg: "invalid peer certificate: UnknownIssuer",
                        src: None,
                    })),
                })),
            })),
        };
        let formatted = crate::error::format_error_chain(&err);
        assert_eq!(
            formatted,
            "error sending request: client error (Connect): invalid peer certificate: UnknownIssuer"
        );
    }

    #[tokio::test]
    async fn format_reqwest_error_surfaces_real_tls_handshake_source() {
        use tokio::io::AsyncWriteExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            if let Ok((mut stream, _)) = listener.accept().await {
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n").await;
                let _ = stream.shutdown().await;
            }
        });

        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .read_timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        let req_err = client
            .get(format!("https://{addr}/test.tif"))
            .send()
            .await
            .expect_err("TLS handshake against plaintext HTTP listener must fail");

        let io_err = crate::error::io_error_from_reqwest(req_err);
        if let IoError::Http(inner) = &io_err {
            assert_eq!(inner.to_string(), "error sending request");
            let formatted = crate::error::format_reqwest_error(inner);
            assert!(
                formatted.starts_with("error sending request: ")
                    && formatted.len() > "error sending request: ".len(),
                "format_reqwest_error must include underlying TLS/connect cause, got: {formatted:?}"
            );
        } else {
            panic!("expected IoError::Http, got: {io_err:?}");
        }
        let displayed = io_err.to_string();
        assert!(
            displayed.starts_with("HTTP error: error sending request: ")
                && displayed.len() > "HTTP error: error sending request: ".len(),
            "IoError::Http Display must include underlying TLS/connect cause, got: {displayed:?}"
        );

        let _ = server.await;
    }

    fn build_two_tile_u8_tiff(tile_dim: u32, fill: u8) -> Vec<u8> {
        let tile_bytes = tile_dim * tile_dim;
        let ifd_end: u32 = 8 + 2 + 12 * 12 + 4;
        let offsets_pos = ifd_end;
        let counts_pos = offsets_pos + 8;
        let tile0_off = counts_pos + 8;
        let tile1_off = tile0_off + tile_bytes;
        let entries: [(u16, u16, u32, u32); 12] = [
            (256, 4, 1, tile_dim * 2), // ImageWidth
            (257, 4, 1, tile_dim),     // ImageLength
            (258, 3, 1, 8),            // BitsPerSample
            (259, 3, 1, 1),            // Compression: none
            (262, 3, 1, 1),            // MinIsBlack
            (277, 3, 1, 1),            // SamplesPerPixel
            (284, 3, 1, 1),            // PlanarConfiguration: chunky
            (322, 4, 1, tile_dim),     // TileWidth
            (323, 4, 1, tile_dim),     // TileLength
            (324, 4, 2, offsets_pos),  // TileOffsets (2 tiles -> external)
            (325, 4, 2, counts_pos),   // TileByteCounts (2 tiles -> external)
            (339, 3, 1, 1),            // SampleFormat: uint
        ];
        let mut buf = Vec::with_capacity((tile1_off + tile_bytes) as usize);
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ty, count, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(buf.len(), offsets_pos as usize);
        buf.extend_from_slice(&tile0_off.to_le_bytes());
        buf.extend_from_slice(&tile1_off.to_le_bytes());
        buf.extend_from_slice(&tile_bytes.to_le_bytes());
        buf.extend_from_slice(&tile_bytes.to_le_bytes());
        assert_eq!(buf.len(), tile0_off as usize);
        buf.resize((tile1_off + tile_bytes) as usize, fill);
        buf
    }

    #[tokio::test]
    async fn s3_cog_revalidates_on_ttl_if_match_412_and_validator_scopes_disk_cache() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let state = Arc::new(std::sync::Mutex::new((
            "\"s3-v1\"".to_string(),
            build_two_tile_u8_tiff(16, 10),
        )));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state_srv = Arc::clone(&state);
        let server = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let st = Arc::clone(&state_srv);
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let (mut if_match, mut if_none_match, mut range_spec) = (None, None, None);
                    for line in req.lines().skip(1) {
                        if let Some((k, v)) = line.split_once(':') {
                            match k.trim().to_ascii_lowercase().as_str() {
                                "if-match" => if_match = Some(v.trim().to_string()),
                                "if-none-match" => if_none_match = Some(v.trim().to_string()),
                                "range" => range_spec = Some(v.trim().to_string()),
                                _ => {}
                            }
                        }
                    }
                    let (etag, data) = st.lock().unwrap().clone();
                    if if_match.as_deref().is_some_and(|im| im != etag) {
                        let resp = format!(
                            "HTTP/1.1 412 Precondition Failed\r\nETag: {etag}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                        let _ = sock.shutdown().await;
                        return;
                    }
                    if if_none_match.as_deref() == Some(etag.as_str()) {
                        let resp = format!(
                            "HTTP/1.1 304 Not Modified\r\nETag: {etag}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                        let _ = sock.shutdown().await;
                        return;
                    }
                    let total = data.len();
                    let (s, e) = range_spec
                        .as_deref()
                        .and_then(|r| r.strip_prefix("bytes="))
                        .and_then(|spec| spec.split_once('-'))
                        .map(|(a, b)| {
                            let s = a.parse::<usize>().unwrap_or(0);
                            let e = b
                                .parse::<usize>()
                                .unwrap_or(total - 1)
                                .min(total - 1);
                            (s, e)
                        })
                        .unwrap_or((0, total - 1));
                    let slice = &data[s..=e];
                    let hdr = format!(
                        "HTTP/1.1 206 Partial Content\r\nETag: {etag}\r\nContent-Range: bytes {s}-{e}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        slice.len()
                    );
                    let _ = sock.write_all(hdr.as_bytes()).await;
                    let _ = sock.write_all(slice).await;
                    let _ = sock.shutdown().await;
                });
            }
        });

        let disk_dir = std::env::temp_dir().join(format!(
            "cogzilla_s3_reval_dc_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let make_store = |ttl: Duration, dc_dir: &std::path::Path| {
            let mut s = CogStore::builder()
                .cache_mb(4)
                .disk_cache(
                    crate::disk_cache::DiskBlockCache::open(dc_dir, 4 * 1024 * 1024).unwrap(),
                )
                .build();
            s.remote_cache_ttl = ttl;
            s.s3_cfg = Some(crate::s3::S3Config {
                access_key: String::new(),
                secret_key: String::new(),
                session_token: None,
                region: "us-east-1".into(),
                endpoint_url: Some(format!("http://{addr}")),
                no_sign_request: true,
                requester_pays: false,
                force_path_style: true,
                max_retries: 0,
            });
            s
        };

        let uri = "s3://test-bucket/live.tif";
        let store = make_store(Duration::from_secs(300), &disk_dir);
        let cog1 = store.open_uri(uri).await.unwrap();
        assert_eq!(
            cog1.remote_validator().and_then(|v| v.etag.as_deref()),
            Some("\"s3-v1\"")
        );
        assert_eq!(
            cog1.disk_cache_uri().as_deref(),
            Some("s3://test-bucket/live.tif#v=\"s3-v1\"")
        );

        let b0 = store.get_blocks(&cog1, 0, &[Some(0)]).await.unwrap();
        let cogzilla_codec::BandData::U8 { data: ref px0, .. } =
            b0[0].as_ref().unwrap().bands[0].data
        else {
            panic!("expected u8 band");
        };
        assert!(px0.iter().all(|&p| p == 10));
        if let Some(dc) = &store.disk_cache {
            dc.flush();
        }

        // Mid-TTL overwrite: unseen tile 1 must send If-Match -> 412 -> SourceChanged + epoch bump.
        let ep_before = store.invalidation_epoch.load(Ordering::Acquire);
        *state.lock().unwrap() = ("\"s3-v2\"".to_string(), build_two_tile_u8_tiff(16, 200));
        let err = store.get_blocks(&cog1, 0, &[Some(1)]).await.unwrap_err();
        assert!(
            matches!(err.root(), IoError::SourceChanged { .. }),
            "expected SourceChanged on mid-TTL 412, got {err:?}"
        );
        assert!(
            store.invalidation_epoch.load(Ordering::Acquire) > ep_before,
            "SourceChanged must bump invalidation_epoch"
        );

        // Reopen gets v2 with updated validator and disk_cache_uri.
        let cog2 = store.open_uri(uri).await.unwrap();
        assert_ne!(cog2.id, cog1.id);
        assert_eq!(
            cog2.disk_cache_uri().as_deref(),
            Some("s3://test-bucket/live.tif#v=\"s3-v2\"")
        );
        let b_both = store.get_blocks(&cog2, 0, &[Some(0), Some(1)]).await.unwrap();
        for tile in &b_both {
            let cogzilla_codec::BandData::U8 { data: ref px, .. } =
                tile.as_ref().unwrap().bands[0].data
            else {
                panic!("expected u8 band");
            };
            assert!(px.iter().all(|&p| p == 200));
        }

        // TTL=0 revalidates on every open_uri: 304 keeps same id, ETag change reopens.
        let store_zero = make_store(Duration::ZERO, &disk_dir);
        let z1 = store_zero.open_uri(uri).await.unwrap();
        let z1_again = store_zero.open_uri(uri).await.unwrap();
        assert_eq!(z1.id, z1_again.id, "304 Not Modified must keep cached OpenedCog");

        let ep_z = store_zero.invalidation_epoch.load(Ordering::Acquire);
        *state.lock().unwrap() = ("\"s3-v3\"".to_string(), build_two_tile_u8_tiff(16, 77));
        let z2 = store_zero.open_uri(uri).await.unwrap();
        assert_ne!(z2.id, z1.id, "TTL=0 must reopen after S3 overwrite");
        assert!(store_zero.invalidation_epoch.load(Ordering::Acquire) > ep_z);

        // Fresh CogStore sharing the same DiskBlockCache dir must never serve stale v1/v2 blocks.
        let b_z2 = store_zero.get_blocks(&z2, 0, &[Some(0)]).await.unwrap();
        let cogzilla_codec::BandData::U8 { data: ref px_z2, .. } =
            b_z2[0].as_ref().unwrap().bands[0].data
        else {
            panic!("expected u8 band");
        };
        assert!(px_z2.iter().all(|&p| p == 77));

        server.abort();
        let _ = std::fs::remove_dir_all(&disk_dir);
    }

    #[tokio::test]
    async fn local_cog_truncated_after_open_returns_error_without_sigbus() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "cogzilla-truncate-1226-{}-{nanos}.tif",
            std::process::id()
        ));
        // Two 64x64 u8 tiles (4096 bytes each) so tile 1 starts well past byte 4096.
        let tiff_bytes = build_two_tile_u8_tiff(64, 42);
        assert!(tiff_bytes.len() > 8192);
        std::fs::write(&path, &tiff_bytes).unwrap();

        let src = CogSource::open_local(&path).unwrap();
        let store = CogStore::new(1024 * 1024);
        let cog = store.register_local("trunc", &path).unwrap();

        // Warm tile 0 before truncating.
        let b0 = store.get_blocks(&cog, 0, &[Some(0)]).await.unwrap();
        let cogzilla_codec::BandData::U8 { data: ref px0, .. } =
            b0[0].as_ref().unwrap().bands[0].data
        else {
            panic!("expected u8 band");
        };
        assert!(px0.iter().all(|&p| p == 42));

        // Truncate the file in place to 4096 bytes while handles are still open.
        let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(4096).unwrap();
        drop(f);

        // 1. Direct CogSource::fetch_range past the new EOF returns Err cleanly (no SIGBUS).
        let range_err = src.fetch_range(4096, 8192).await.unwrap_err();
        assert!(
            matches!(range_err, IoError::Fs(ref io) if io.kind() == std::io::ErrorKind::UnexpectedEof),
            "expected UnexpectedEof from truncated local fetch_range, got {range_err:?}"
        );

        // 2. Reading an uncached tile from the already-opened OpenedCog (mid-request truncate)
        //    returns Err cleanly instead of killing the process with SIGBUS.
        let block_err = store.get_blocks(&cog, 0, &[Some(1)]).await.unwrap_err();
        assert!(
            matches!(block_err.root(), IoError::Tiff(TiffError::NeedMoreBytes { .. })),
            "expected NeedMoreBytes from truncated local block read, got {block_err:?}"
        );

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn registered_local_stat_freshness_reopens_on_inplace_rewrite() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "cogzilla-reg-rewrite-1226-{}-{nanos}.tif",
            std::process::id()
        ));
        let v1 = build_two_tile_u8_tiff(16, 10);
        let v2 = build_two_tile_u8_tiff(16, 200);
        assert_eq!(v1.len(), v2.len(), "test requires same-size in-place rewrite");
        std::fs::write(&path, &v1).unwrap();

        let store = CogStore::new(1024 * 1024);
        let cog1 = store.register_local("reg", &path).unwrap();

        // Warm tile 0 of v1.
        let b0 = store.get_blocks(&cog1, 0, &[Some(0)]).await.unwrap();
        let cogzilla_codec::BandData::U8 { data: ref px0, .. } =
            b0[0].as_ref().unwrap().bands[0].data
        else {
            panic!("expected u8 band");
        };
        assert!(px0.iter().all(|&p| p == 10));

        // Unchanged file keeps the same OpenedCog id and epoch.
        let ep_before = store.invalidation_epoch.load(Ordering::Acquire);
        let same = store.get_registered_fresh("reg").unwrap().unwrap();
        assert_eq!(same.id, cog1.id);
        assert_eq!(store.invalidation_epoch.load(Ordering::Acquire), ep_before);

        // Overwrite in place (no rename, same size) and advance mtime deterministically.
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            f.write_all(&v2).unwrap();
            f.sync_data().unwrap();
            let future = std::time::SystemTime::now() + std::time::Duration::from_secs(2);
            f.set_modified(future).unwrap();
        }

        // Freshness check must notice the rewrite, reopen with a new id, and bump invalidation_epoch.
        let cog2 = store.get_registered_fresh("reg").unwrap().unwrap();
        assert_ne!(cog2.id, cog1.id, "in-place rewrite must reopen registered dataset");
        assert!(
            store.invalidation_epoch.load(Ordering::Acquire) > ep_before,
            "in-place rewrite must advance invalidation_epoch"
        );

        // Reading both previously-warmed tile 0 and unseen tile 1 must return v2 only (never mixed).
        let both = store.get_blocks(&cog2, 0, &[Some(0), Some(1)]).await.unwrap();
        for tile in &both {
            let cogzilla_codec::BandData::U8 { data: ref px, .. } =
                tile.as_ref().unwrap().bands[0].data
            else {
                panic!("expected u8 band");
            };
            assert!(px.iter().all(|&p| p == 200));
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn stash_gap_blocks_indexed_handles_64k_monotone_and_shuffled_with_admission_check() {
        let n = 65_536usize;
        let stride = 8_192u64;
        let len = 4_096u32;
        let decoded_bytes = 65_536usize;

        // 1. Monotone layout (65,536 blocks — previously skipped by 16,384 cutoff).
        let offsets_mono: Vec<u64> = (0..n).map(|i| 1024 + (i as u64) * stride).collect();
        let counts_mono = vec![len; n];
        let idx_mono = PhysicalBlockIndex::build(&offsets_mono, &counts_mono);
        assert!(matches!(idx_mono, PhysicalBlockIndex::Monotone));

        let span_start = offsets_mono[1000];
        let span_end = offsets_mono[1004] + len as u64;
        let span = crate::backend::CoalescedSpan {
            start: span_start,
            end: span_end,
            items: vec![
                TileByteReq {
                    slot: 0,
                    offset: offsets_mono[1000],
                    len,
                },
                TileByteReq {
                    slot: 1,
                    offset: offsets_mono[1004],
                    len,
                },
            ],
        };
        let payload = bytes::Bytes::from(vec![0xABu8; (span_end - span_start) as usize]);

        // Disabled cache -> 0 stashed, zero copies.
        let disabled = crate::cache::RawBlockCache::new(0);
        let ctx_disabled = GapStashContext {
            raw_cache: &disabled,
            dataset_id: 1,
            ifd_idx: 0,
            decoded_block_bytes: decoded_bytes,
            tile_offsets: &offsets_mono,
            tile_byte_counts: &counts_mono,
            phys_index: &idx_mono,
        };
        assert_eq!(stash_gap_blocks_indexed(&ctx_disabled, &span, &payload), 0);

        // Enabled cache -> stashes exactly 1001, 1002, 1003 (not requested 1000 or 1004).
        let raw = crate::cache::RawBlockCache::new(4 * 1024 * 1024);
        let ctx_mono = GapStashContext {
            raw_cache: &raw,
            dataset_id: 1,
            ifd_idx: 0,
            decoded_block_bytes: decoded_bytes,
            tile_offsets: &offsets_mono,
            tile_byte_counts: &counts_mono,
            phys_index: &idx_mono,
        };
        assert_eq!(stash_gap_blocks_indexed(&ctx_mono, &span, &payload), 3);
        assert!(
            raw.get(&BlockKey {
                dataset_id: 1,
                ifd_idx: 0,
                tile_idx: 1000
            })
            .is_none()
        );
        assert!(
            raw.get(&BlockKey {
                dataset_id: 1,
                ifd_idx: 0,
                tile_idx: 1001
            })
            .is_some()
        );
        assert!(
            raw.get(&BlockKey {
                dataset_id: 1,
                ifd_idx: 0,
                tile_idx: 1002
            })
            .is_some()
        );
        assert!(
            raw.get(&BlockKey {
                dataset_id: 1,
                ifd_idx: 0,
                tile_idx: 1003
            })
            .is_some()
        );
        assert!(
            raw.get(&BlockKey {
                dataset_id: 1,
                ifd_idx: 0,
                tile_idx: 1004
            })
            .is_none()
        );
        // Second pass skips already-cached blocks via non-touching `would_admit`.
        assert_eq!(stash_gap_blocks_indexed(&ctx_mono, &span, &payload), 0);

        // 2. Shuffled layout (reversed physical offsets -> `PhysicalBlockIndex::Sorted`).
        let mut offsets_shuf = offsets_mono.clone();
        offsets_shuf.reverse();
        let idx_shuf = PhysicalBlockIndex::build(&offsets_shuf, &counts_mono);
        assert!(matches!(idx_shuf, PhysicalBlockIndex::Sorted(_)));
        let raw2 = crate::cache::RawBlockCache::new(4 * 1024 * 1024);
        let ctx_shuf = GapStashContext {
            raw_cache: &raw2,
            dataset_id: 2,
            ifd_idx: 0,
            decoded_block_bytes: decoded_bytes,
            tile_offsets: &offsets_shuf,
            tile_byte_counts: &counts_mono,
            phys_index: &idx_shuf,
        };
        assert_eq!(stash_gap_blocks_indexed(&ctx_shuf, &span, &payload), 3);
        for orig in 1001..=1003 {
            let rev = (n - 1 - orig) as u32;
            assert!(
                raw2.get(&BlockKey {
                    dataset_id: 2,
                    ifd_idx: 0,
                    tile_idx: rev
                })
                .is_some()
            );
        }
    }

    #[tokio::test]
    async fn byte_store_get_ranges_validated_rejects_switched_validator_1626() {
        use crate::byte_store::ByteStore;
        use std::sync::atomic::{AtomicUsize, Ordering as AOrd};

        #[derive(Clone)]
        struct SwitchingStore {
            etag: Arc<std::sync::Mutex<String>>,
            calls: Arc<AtomicUsize>,
        }

        impl ByteStore for SwitchingStore {
            fn get_range(
                &self,
                _uri: &str,
                offset: u64,
                len: u64,
            ) -> impl std::future::Future<Output = Result<crate::RangeResponse, IoError>> + crate::MaybeSend
            {
                let etag = self.etag.lock().unwrap().clone();
                self.calls.fetch_add(1, AOrd::Relaxed);
                async move {
                    Ok(crate::RangeResponse {
                        bytes: bytes::Bytes::from(vec![offset as u8; len as usize]),
                        etag: Some(etag),
                        last_modified: None,
                        total_size: Some(1024),
                    })
                }
            }
            async fn get_suffix(
                &self,
                _uri: &str,
                _suffix_len: u64,
            ) -> Result<Option<crate::RangeResponse>, IoError> {
                Ok(None)
            }
            async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
                Ok(Some(1024))
            }
            async fn get_bytes_capped(
                &self,
                _uri: &str,
                _max_bytes: usize,
            ) -> Result<bytes::Bytes, IoError> {
                Ok(bytes::Bytes::new())
            }
        }

        let store = SwitchingStore {
            etag: Arc::new(std::sync::Mutex::new("\"v1\"".to_string())),
            calls: Arc::new(AtomicUsize::new(0)),
        };
        let pinned = crate::RemoteValidator {
            etag: Some("\"v1\"".to_string()),
            last_modified: None,
        };
        let reqs = [
            crate::TileByteReq {
                slot: 0,
                offset: 10,
                len: 4,
            },
            crate::TileByteReq {
                slot: 1,
                offset: 20,
                len: 4,
            },
        ];

        // Matching validator succeeds.
        let ok = store
            .get_ranges_validated("https://ex/a.tif", &reqs, 2, Some(&pinned))
            .await
            .unwrap();
        assert_eq!(ok.len(), 2);

        // Origin switches to v2: default `get_ranges_validated` rejects with SourceChanged!
        *store.etag.lock().unwrap() = "\"v2\"".to_string();
        let err = store
            .get_ranges_validated("https://ex/a.tif", &reqs, 2, Some(&pinned))
            .await
            .unwrap_err();
        assert!(matches!(err, IoError::SourceChanged { .. }), "got {err:?}");
    }

    #[tokio::test]
    async fn ensure_uris_fresh_distinguishes_unknown_fresh_and_changed_1626() {
        let store = CogStore::new(1024 * 1024);
        // Uncached URI must report Unknown, not Fresh.
        let status = store
            .ensure_uris_fresh(&["/nonexistent/cold.tif".to_string()])
            .await
            .unwrap();
        assert_eq!(status, crate::UriFreshness::Unknown);
    }

    #[test]
    fn validator_free_disk_cache_uri_isolates_distinct_stores_1626() {
        let s1 = CogStore::new(1024 * 1024);
        let s2 = CogStore::new(1024 * 1024);
        assert_ne!(s1.store_id(), s2.store_id());

        let dummy_idx = Arc::new(parse_cog(&build_sparse_tiled_tiff(16, 8, 1)).unwrap());
        let mk_cog = |store_id: u64| OpenedCog {
            id: 1,
            source_id: 1,
            sparse_fill: None,
            uri: "https://example.com/no-validator.tif".to_string(),
            index: Arc::clone(&dummy_idx),
            validator: None,
            wgs84_bounds: std::sync::OnceLock::new(),
            physical_indices: Arc::from([]),
            source: None,
            freshness: Some(SourceFreshness::Remote {
                store_id,
                validator: crate::backend::RemoteValidator::default(),
                opened_at: std::time::Instant::now(),
                last_checked_ms: AtomicU64::new(0),
                revalidate_lock: tokio::sync::Mutex::new(()),
            }),
        };

        let c1 = mk_cog(s1.store_id());
        let c2 = mk_cog(s2.store_id());
        assert_ne!(
            c1.disk_cache_uri().unwrap(),
            c2.disk_cache_uri().unwrap(),
            "two stores sharing a disk cache must not collide on validator-free first-open IDs"
        );
    }

    #[test]
    fn local_source_metadata_reads_open_fd_across_atomic_rename_1626() {
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("cogzilla_fd_fp_1626_{pid}_{nanos}.bin"));
        let tmp = std::env::temp_dir().join(format!("cogzilla_fd_fp_1626_{pid}_{nanos}.tmp"));

        // Write file A (128 bytes) and open its file descriptor.
        std::fs::write(&path, vec![0xAAu8; 128]).unwrap();
        let meta_a = std::fs::metadata(&path).unwrap();
        let source = CogSource::open_local(&path).unwrap();

        // Atomically replace path with file B (256 bytes, new inode).
        std::fs::write(&tmp, vec![0xBBu8; 256]).unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        let meta_b = std::fs::metadata(&path).unwrap();

        // local_metadata() must fstat the open FD (file A), not stat(path) (file B).
        let fd_meta = source.local_metadata().unwrap().expect("local source has fd metadata");
        let _ = std::fs::remove_file(&path);
        assert_eq!(fd_meta.len(), meta_a.len());
        assert_ne!(fd_meta.len(), meta_b.len());
        #[cfg(unix)]
        {
            assert_eq!(file_inode(&fd_meta), file_inode(&meta_a));
            assert_ne!(file_inode(&fd_meta), file_inode(&meta_b));
        }
    }

    #[test]
    fn select_validity_sidecar_prefers_internal_mask_exclusively_over_planar_alpha_1628() {
        let mut idx = parse_cog(&build_sparse_tiled_tiff(16, 8, 1)).unwrap();
        let mut ifd = idx.ifds[0].clone();
        ifd.planar_config = PlanarConfig::Planar;
        ifd.samples_per_pixel = 4;
        ifd.extra_samples = vec![2];
        ifd.layout.planar_config = PlanarConfig::Planar;
        ifd.layout.samples_per_pixel = 4;
        ifd.layout.extra_samples = vec![2];
        // No mask IFD -> selects PlanarAlpha when apply_mask=true, None when apply_mask=false.
        assert!(matches!(
            ifd.validity_sidecar(true),
            ValiditySidecar::PlanarAlpha(3)
        ));
        assert!(matches!(
            ifd.validity_sidecar(false),
            ValiditySidecar::None
        ));

        // Attach matching internal mask IFD -> exclusively selects Mask even when planar alpha is present.
        ifd.mask_ifd = Some(Box::new(cogzilla_tiff::MaskIfdMeta {
            width: ifd.width,
            height: ifd.height,
            tile_width: ifd.tile_width,
            tile_height: ifd.tile_height,
            tiles_across: ifd.tiles_across,
            tiles_down: ifd.tiles_down,
            bits_per_sample: 8,
            compression: cogzilla_tiff::Compression::None,
            predictor: cogzilla_tiff::Predictor::None,
            is_stripped: false,
            tile_offsets: vec![0].into_boxed_slice(),
            tile_byte_counts: vec![0].into_boxed_slice(),
            layout: cogzilla_codec::MaskBlockLayout {
                tile_width: ifd.tile_width,
                tile_height: ifd.tile_height,
                bits_per_sample: 8,
                compression: cogzilla_tiff::Compression::None,
                predictor: cogzilla_tiff::Predictor::None,
            },
        }));
        assert!(matches!(
            ifd.validity_sidecar(true),
            ValiditySidecar::Mask(_)
        ));
        // APPLY_MASK=false disables both mask and planar alpha.
        assert!(matches!(
            ifd.validity_sidecar(false),
            ValiditySidecar::None
        ));
        // Clear to avoid unused mut warning on `idx`.
        let _ = &mut idx;
    }

    #[test]
    fn shared_single_strip_mask_counted_once_against_compressed_cap() {
        // 8192x8192 image with 256x256 tiles (32x32 = 1024 tiles) and a single 1.9 MB 1-bit mask
        // strip shared across all tiles. Requesting 144 tiles must count the 1.9 MB mask strip
        // once, not 144 * 1.9 MB = 273 MB (> 256 MiB cap).
        let idx = parse_cog(&build_sparse_tiled_tiff(16, 8, 1)).unwrap();
        let mut ifd = idx.ifds[0].clone();
        ifd.width = 8192;
        ifd.height = 8192;
        ifd.tile_width = 256;
        ifd.tile_height = 256;
        ifd.tiles_across = 32;
        ifd.tiles_down = 32;
        ifd.tile_offsets = vec![1024u64; 1024].into_boxed_slice();
        ifd.tile_byte_counts = vec![1024u32; 1024].into_boxed_slice();
        ifd.mask_ifd = Some(Box::new(cogzilla_tiff::MaskIfdMeta {
            width: 8192,
            height: 8192,
            tile_width: 8192,
            tile_height: 8192,
            tiles_across: 1,
            tiles_down: 1,
            bits_per_sample: 1,
            compression: cogzilla_tiff::Compression::None,
            predictor: cogzilla_tiff::Predictor::None,
            is_stripped: true,
            tile_offsets: vec![4096].into_boxed_slice(),
            tile_byte_counts: vec![1_900_000].into_boxed_slice(),
            layout: cogzilla_codec::MaskBlockLayout {
                tile_width: 8192,
                tile_height: 8192,
                bits_per_sample: 1,
                compression: cogzilla_tiff::Compression::None,
                predictor: cogzilla_tiff::Predictor::None,
            },
        }));
        validate_block_request_caps(&ifd, 0u32..144)
            .expect("shared 1.9 MB single-strip mask must be counted once across 144 tiles");
    }

    #[tokio::test]
    async fn planar_gray_alpha_tiff_block_and_cog_store_agree_with_and_without_mask_ifd_1698() {
        use cogzilla_raster::{BandIndex, Sample, SampleValue};
        use cogzilla_tiff::tags::*;

        fn build_planar_ga(gray: [u8; 2], alpha: [u8; 2], mask: Option<[u8; 2]>) -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"II");
            buf.extend_from_slice(&42u16.to_le_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes());

            let n_entries: u16 = 13;
            let ifd0_end = 8 + 2 + (n_entries as usize) * 12 + 4;
            let mut extra = Vec::new();
            let bps_inline = u32::from_le_bytes([8, 0, 8, 0]);
            let sf_inline = u32::from_le_bytes([1, 0, 1, 0]);
            let gray_off = (ifd0_end + extra.len()) as u32;
            extra.extend_from_slice(&gray);
            let alpha_off = (ifd0_end + extra.len()) as u32;
            extra.extend_from_slice(&alpha);
            let offsets_off = (ifd0_end + extra.len()) as u32;
            extra.extend_from_slice(&gray_off.to_le_bytes());
            extra.extend_from_slice(&alpha_off.to_le_bytes());
            let counts_off = (ifd0_end + extra.len()) as u32;
            extra.extend_from_slice(&2u32.to_le_bytes());
            extra.extend_from_slice(&2u32.to_le_bytes());
            let next_ifd_off = if mask.is_some() {
                (ifd0_end + extra.len()) as u32
            } else {
                0u32
            };

            let mut entries: Vec<(u16, u16, u32, u32)> = vec![
                (TAG_NEW_SUBFILE_TYPE, TYPE_LONG, 1, 0),
                (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 2),
                (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 1),
                (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 2, bps_inline),
                (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
                (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
                (TAG_STRIP_OFFSETS, TYPE_LONG, 2, offsets_off),
                (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 2),
                (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 1),
                (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 2, counts_off),
                (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 2),
                (TAG_EXTRA_SAMPLES, TYPE_SHORT, 1, 2),
                (TAG_SAMPLE_FORMAT, TYPE_SHORT, 2, sf_inline),
            ];
            entries.sort_by_key(|e| e.0);
            buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for (tag, typ, cnt, val) in entries {
                buf.extend_from_slice(&tag.to_le_bytes());
                buf.extend_from_slice(&typ.to_le_bytes());
                buf.extend_from_slice(&cnt.to_le_bytes());
                buf.extend_from_slice(&val.to_le_bytes());
            }
            buf.extend_from_slice(&next_ifd_off.to_le_bytes());
            buf.extend_from_slice(&extra);

            if let Some(mask_bytes) = mask {
                let mask_ifd_start = buf.len();
                let mask_n_entries: u16 = 11;
                let mask_data_off = (mask_ifd_start + 2 + (mask_n_entries as usize) * 12 + 4) as u32;
                let mut m_entries: Vec<(u16, u16, u32, u32)> = vec![
                    (TAG_NEW_SUBFILE_TYPE, TYPE_LONG, 1, 4),
                    (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 2),
                    (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 1),
                    (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 8),
                    (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
                    (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 4),
                    (TAG_STRIP_OFFSETS, TYPE_LONG, 1, mask_data_off),
                    (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
                    (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 1),
                    (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, 2),
                    (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
                ];
                m_entries.sort_by_key(|e| e.0);
                buf.extend_from_slice(&(m_entries.len() as u16).to_le_bytes());
                for (tag, typ, cnt, val) in m_entries {
                    buf.extend_from_slice(&tag.to_le_bytes());
                    buf.extend_from_slice(&typ.to_le_bytes());
                    buf.extend_from_slice(&cnt.to_le_bytes());
                    buf.extend_from_slice(&val.to_le_bytes());
                }
                buf.extend_from_slice(&0u32.to_le_bytes());
                buf.extend_from_slice(&mask_bytes);
            }
            buf
        }

        let dir = std::env::temp_dir().join(format!(
            "cogzilla_1698_planar_ga_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let store = CogStore::new(1024 * 1024);

        // Case 1: Planar Gray+Alpha, no mask IFD -> [valid(7), invalid(7)].
        let bytes_no_mask = build_planar_ga([7, 7], [255, 0], None);
        let idx1 = parse_cog(&bytes_no_mask).unwrap();
        let tb1 = idx1
            .block(0, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .unwrap()
            .decode_from_slice(&bytes_no_mask)
            .unwrap();
        assert_eq!(tb1.sample(0), Some(Sample { value: SampleValue::U8(7), valid: true }));
        assert_eq!(tb1.sample(1), Some(Sample { value: SampleValue::U8(7), valid: false }));

        let p1 = dir.join("planar_ga_no_mask.tif");
        std::fs::write(&p1, &bytes_no_mask).unwrap();
        let cog1 = store.open_uri(p1.to_str().unwrap()).await.unwrap();
        let tiles1 = store.get_blocks(&cog1, 0, &[Some(0)]).await.unwrap();
        let b1 = &tiles1[0].as_ref().unwrap().bands[0];
        assert_eq!(b1.data.get_f32(0), 7.0);
        assert!(b1.data.get_f32(1).is_nan());

        // Case 2: Planar Gray+Alpha WITH conflicting mask IFD ([0, 255] vs alpha=[255, 0]) -> [invalid, valid(7)].
        let bytes_mask = build_planar_ga([7, 7], [255, 0], Some([0, 255]));
        let idx2 = parse_cog(&bytes_mask).unwrap();
        let tb2 = idx2
            .block(0, (0, 0), BandIndex::new(1).unwrap())
            .unwrap()
            .unwrap()
            .decode_from_slice(&bytes_mask)
            .unwrap();
        assert_eq!(tb2.sample(0), Some(Sample { value: SampleValue::U8(7), valid: false }));
        assert_eq!(tb2.sample(1), Some(Sample { value: SampleValue::U8(7), valid: true }));

        let p2 = dir.join("planar_ga_with_mask.tif");
        std::fs::write(&p2, &bytes_mask).unwrap();
        let cog2 = store.open_uri(p2.to_str().unwrap()).await.unwrap();
        let tiles2 = store.get_blocks(&cog2, 0, &[Some(0)]).await.unwrap();
        let b2 = &tiles2[0].as_ref().unwrap().bands[0];
        assert!(b2.data.get_f32(0).is_nan(), "mask=0 must invalidate pixel 0 in CogStore");
        assert_eq!(b2.data.get_f32(1), 7.0, "mask=255 must keep pixel 1 valid in CogStore");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn local_single_block_sync_preserves_internal_mask_over_chunky_alpha_and_caches_valid_1698() {
        use cogzilla_tiff::tags::*;

        // Chunky Gray+Alpha (1x1): color=7, alpha=0, internal mask=255.
        // Internal mask must take exclusive precedence over alpha=0 on BOTH the cold
        // single-block `try_get_blocks_sync` miss AND the subsequent cache hit.
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());

        let n_entries: u16 = 13;
        let ifd0_end = 8 + 2 + (n_entries as usize) * 12 + 4;
        let mut extra = Vec::new();
        let bps_inline = u32::from_le_bytes([8, 0, 8, 0]);
        let sf_inline = u32::from_le_bytes([1, 0, 1, 0]);
        let data_off = (ifd0_end + extra.len()) as u32;
        extra.extend_from_slice(&[7u8, 0u8]); // gray=7, alpha=0
        let next_ifd_off = (ifd0_end + extra.len()) as u32;

        let mut entries: Vec<(u16, u16, u32, u32)> = vec![
            (TAG_NEW_SUBFILE_TYPE, TYPE_LONG, 1, 0),
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 1),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 1),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 2, bps_inline),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
            (TAG_STRIP_OFFSETS, TYPE_LONG, 1, data_off),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 2),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 1),
            (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, 2),
            (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1), // Chunky
            (TAG_EXTRA_SAMPLES, TYPE_SHORT, 1, 2), // Unassociated alpha
            (TAG_SAMPLE_FORMAT, TYPE_SHORT, 2, sf_inline),
        ];
        entries.sort_by_key(|e| e.0);
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, typ, cnt, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&next_ifd_off.to_le_bytes());
        buf.extend_from_slice(&extra);

        // Internal mask IFD: 1x1 byte = 255 (valid)
        let mask_ifd_start = buf.len();
        let mask_n_entries: u16 = 11;
        let mask_data_off = (mask_ifd_start + 2 + (mask_n_entries as usize) * 12 + 4) as u32;
        let mut m_entries: Vec<(u16, u16, u32, u32)> = vec![
            (TAG_NEW_SUBFILE_TYPE, TYPE_LONG, 1, 4),
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 1),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 1),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 8),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 4),
            (TAG_STRIP_OFFSETS, TYPE_LONG, 1, mask_data_off),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 1),
            (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, 1),
            (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 1),
        ];
        m_entries.sort_by_key(|e| e.0);
        buf.extend_from_slice(&(m_entries.len() as u16).to_le_bytes());
        for (tag, typ, cnt, val) in m_entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.push(255u8);

        let dir = std::env::temp_dir().join(format!(
            "cogzilla_1698_sync_mask_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("chunky_ga_mask255.tif");
        std::fs::write(&path, &buf).unwrap();

        let store = CogStore::new(1024 * 1024);
        let cog = store.open_uri(path.to_str().unwrap()).await.unwrap();

        // Cold single-block sync path must preserve color=7 as valid.
        let cold = store
            .try_get_blocks_sync(&cog, 0, &[Some(0)])
            .unwrap()
            .expect("single local block must resolve synchronously");
        assert_eq!(
            cold[0].as_ref().unwrap().bands[0].data.get_f32(0),
            7.0,
            "cold try_get_blocks_sync must preserve color=7 when internal mask=255 overrides alpha=0"
        );

        // Subsequent cache hit must also return valid 7.
        let warm = store
            .try_get_blocks_sync(&cog, 0, &[Some(0)])
            .unwrap()
            .expect("cached block must resolve synchronously");
        assert_eq!(
            warm[0].as_ref().unwrap().bands[0].data.get_f32(0),
            7.0,
            "cached hit after try_get_blocks_sync must still preserve color=7 as valid"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn planar_alpha_direct_band_read_ignores_gdal_nodata_255_in_tiff_block_and_cog_store_1698() {
        use cogzilla_raster::{BandIndex, Sample, SampleValue};
        use cogzilla_tiff::tags::*;

        // Planar Gray+Alpha (2x1) with GDAL_NODATA="255":
        //   gray  = [7, 255]
        //   alpha = [255, 0]
        // Reading the planar alpha band (plane 1 / BandIndex 2) directly must keep 255 valid
        // through BOTH TiffBlock and CogStore.
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());

        let nodata_str = b"255\0";
        let n_entries: u16 = 14;
        let ifd0_end = 8 + 2 + (n_entries as usize) * 12 + 4;
        let mut extra = Vec::new();
        let bps_inline = u32::from_le_bytes([8, 0, 8, 0]);
        let sf_inline = u32::from_le_bytes([1, 0, 1, 0]);
        let gray_off = (ifd0_end + extra.len()) as u32;
        extra.extend_from_slice(&[7u8, 255u8]);
        let alpha_off = (ifd0_end + extra.len()) as u32;
        extra.extend_from_slice(&[255u8, 0u8]);
        let offsets_off = (ifd0_end + extra.len()) as u32;
        extra.extend_from_slice(&gray_off.to_le_bytes());
        extra.extend_from_slice(&alpha_off.to_le_bytes());
        let counts_off = (ifd0_end + extra.len()) as u32;
        extra.extend_from_slice(&2u32.to_le_bytes());
        extra.extend_from_slice(&2u32.to_le_bytes());
        let nodata_inline = u32::from_le_bytes(*nodata_str);

        let mut entries: Vec<(u16, u16, u32, u32)> = vec![
            (TAG_NEW_SUBFILE_TYPE, TYPE_LONG, 1, 0),
            (TAG_IMAGE_WIDTH, TYPE_LONG, 1, 2),
            (TAG_IMAGE_LENGTH, TYPE_LONG, 1, 1),
            (TAG_BITS_PER_SAMPLE, TYPE_SHORT, 2, bps_inline),
            (TAG_COMPRESSION, TYPE_SHORT, 1, 1),
            (TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1),
            (TAG_STRIP_OFFSETS, TYPE_LONG, 2, offsets_off),
            (TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 2),
            (TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 1),
            (TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 2, counts_off),
            (TAG_PLANAR_CONFIG, TYPE_SHORT, 1, 2), // Planar
            (TAG_EXTRA_SAMPLES, TYPE_SHORT, 1, 2), // Unassociated alpha
            (TAG_SAMPLE_FORMAT, TYPE_SHORT, 2, sf_inline),
            (TAG_GDAL_NODATA, TYPE_ASCII, nodata_str.len() as u32, nodata_inline),
        ];
        entries.sort_by_key(|e| e.0);
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, typ, cnt, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&extra);

        // 1. TiffBlock direct read of planar alpha band (BandIndex 2).
        let idx = parse_cog(&buf).unwrap();
        let alpha_tb = idx
            .block(0, (0, 0), BandIndex::new(2).unwrap())
            .unwrap()
            .unwrap()
            .decode_from_slice(&buf)
            .unwrap();
        assert_eq!(
            alpha_tb.sample(0),
            Some(Sample { value: SampleValue::U8(255), valid: true })
        );
        assert_eq!(
            alpha_tb.sample(1),
            Some(Sample { value: SampleValue::U8(0), valid: true })
        );

        // 2. CogStore direct read of planar alpha tile (tile_idx = 1) via both local & ByteStore paths.
        let dir = std::env::temp_dir().join(format!(
            "cogzilla_1698_planar_alpha_nd_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("planar_ga_nd255.tif");
        std::fs::write(&path, &buf).unwrap();

        let store = CogStore::new(1024 * 1024);
        let cog = store.open_uri(path.to_str().unwrap()).await.unwrap();
        let tiles = store.get_blocks(&cog, 0, &[Some(1)]).await.unwrap();
        let alpha_band = &tiles[0].as_ref().unwrap().bands[0];
        assert_eq!(
            alpha_band.data.get_f32(0),
            255.0,
            "CogStore direct planar alpha read must keep alpha=255 valid even with GDAL_NODATA=255"
        );
        assert_eq!(alpha_band.data.get_f32(1), 0.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn probe_block_cache_missing_tile_offset_leaves_zero_inflight_1662() {
        let store = CogStore::new(1024 * 1024);
        let mut idx = parse_cog(&build_sparse_tiled_tiff(16, 8, 1)).unwrap();
        // Mismatched tables: nonzero byte count at index 0, but empty tile_offsets.
        let mut ifd = idx.ifds[0].clone();
        ifd.tile_byte_counts = vec![16].into_boxed_slice();
        ifd.tile_offsets = vec![].into_boxed_slice();
        idx.ifds = Arc::from([ifd]);
        let cog = OpenedCog::from_index(42, "mem://corrupt-1662.tif", idx);

        // Both calls must fail immediately with bounds error and leave in_flight_count() == 0.
        for attempt in 0..2 {
            let res = tokio::time::timeout(
                std::time::Duration::from_millis(200),
                store.get_blocks_unmasked(&cog, 0, &[Some(0)]),
            )
            .await
            .unwrap_or_else(|_| panic!("attempt {attempt} must not hang on abandoned InFlight slot"));
            assert!(res.is_err(), "attempt {attempt} must return bounds error");
            assert_eq!(store.cache.in_flight_count(), 0);
        }
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn fetch_cog_blocks_with_store_rechecks_take_outcome_on_cache_none_1662() {
        use crate::byte_store::ByteStore;
        use std::sync::atomic::{AtomicUsize, Ordering as AOrd};

        #[derive(Clone)]
        struct CountingTiffStore {
            tiff: Arc<Vec<u8>>,
            calls: Arc<AtomicUsize>,
        }

        impl ByteStore for CountingTiffStore {
            fn get_range(
                &self,
                _uri: &str,
                offset: u64,
                len: u64,
            ) -> impl std::future::Future<Output = Result<crate::RangeResponse, IoError>> + crate::MaybeSend
            {
                let tiff = self.tiff.clone();
                self.calls.fetch_add(1, AOrd::SeqCst);
                async move {
                    let start = offset as usize;
                    let end = (start + len as usize).min(tiff.len());
                    Ok(crate::RangeResponse {
                        bytes: bytes::Bytes::copy_from_slice(&tiff[start..end]),
                        etag: None,
                        last_modified: None,
                        total_size: Some(tiff.len() as u64),
                    })
                }
            }
            async fn get_suffix(
                &self,
                _uri: &str,
                _suffix_len: u64,
            ) -> Result<Option<crate::RangeResponse>, IoError> {
                Ok(None)
            }
            async fn get_size(&self, _uri: &str) -> Result<Option<u64>, IoError> {
                Ok(Some(self.tiff.len() as u64))
            }
            async fn get_bytes_capped(
                &self,
                _uri: &str,
                _max_bytes: usize,
            ) -> Result<bytes::Bytes, IoError> {
                Ok(bytes::Bytes::new())
            }
        }

        let tiff = Arc::new(build_non_sparse_tiled_u8_tiff(16));
        let idx = parse_cog(&tiff).unwrap();
        let cog = Arc::new(OpenedCog::from_index(1662, "mem://take-outcome-1662.tif", idx));
        let cache = Arc::new(SingleflightBlockCache::new(1024 * 1024));
        let calls = Arc::new(AtomicUsize::new(0));
        let store = CountingTiffStore {
            tiff,
            calls: calls.clone(),
        };
        let key = BlockKey {
            dataset_id: cog.id,
            ifd_idx: 0,
            tile_idx: 0,
        };

        // 1. Leader fails while waiter is parked: peek_state == None, take_outcome == Some(Err).
        //    Waiter must propagate the shared 503 error without issuing a store retry.
        let LookupResult::Owner(f_err) = cache.acquire(key) else {
            panic!("expected Owner");
        };
        let guard_err = cache.guard(key, f_err);
        let waiter_err = {
            let store = store.clone();
            let cache = cache.clone();
            let cog = cog.clone();
            tokio::spawn(async move {
                fetch_cog_blocks_with_store::<_, true>(&store, &cache, None, &cog, 0, &[0], 1).await
            })
        };
        tokio::task::yield_now().await;
        guard_err.fail(Arc::new(IoError::HttpStatus {
            status: 503,
            url: "mem://take-outcome-1662.tif".into(),
        }));
        assert!(cache.peek_state(&key).is_none());
        let err = waiter_err
            .await
            .unwrap()
            .expect_err("waiter must observe leader's shared 503 error");
        assert!(matches!(err.root(), IoError::HttpStatus { status: 503, .. }));
        assert_eq!(calls.load(AOrd::SeqCst), 0, "failed leader must not trigger retry");

        // 2. Leader completes and entry is immediately cleared so peek_state == None while
        //    take_outcome == Some(Ok(tile)): waiter must return that exact tile with 0 retries.
        let expected_tile = Arc::new(DecodedTile {
            bands: vec![cogzilla_codec::DecodedBand {
                data: cogzilla_codec::AlignedF32Slab::filled(16 * 16, 42.0).into(),
                width: 16,
                height: 16,
                stats: cogzilla_codec::BlockStats {
                    all_nodata: false,
                    no_nodata: true,
                    min: 42.0,
                    max: 42.0,
                },
            }],
        });
        let LookupResult::Owner(f_ok) = cache.acquire(key) else {
            panic!("expected Owner");
        };
        let guard_ok = cache.guard(key, f_ok);
        let waiter_ok = {
            let store = store.clone();
            let cache = cache.clone();
            let cog = cog.clone();
            tokio::spawn(async move {
                fetch_cog_blocks_with_store::<_, true>(&store, &cache, None, &cog, 0, &[0], 1).await
            })
        };
        tokio::task::yield_now().await;
        guard_ok.complete(expected_tile.clone());
        cache.clear();
        assert!(cache.peek_state(&key).is_none());
        let tiles = waiter_ok
            .await
            .unwrap()
            .expect("waiter must recover completed tile via take_outcome even after clear");
        let got = tiles[0].as_ref().expect("expected decoded tile");
        assert!(Arc::ptr_eq(got, &expected_tile));
        assert_eq!(calls.load(AOrd::SeqCst), 0, "completed+cleared leader must not trigger retry");

        // 3. Leader is cancelled (guard dropped without outcome): peek_state == None and
        //    take_outcome == None, so waiter must take over and fetch from store once.
        let LookupResult::Owner(f_cancel) = cache.acquire(key) else {
            panic!("expected Owner");
        };
        let guard_cancel = cache.guard(key, f_cancel);
        let waiter_cancel = {
            let store = store.clone();
            let cache = cache.clone();
            let cog = cog.clone();
            tokio::spawn(async move {
                fetch_cog_blocks_with_store::<_, true>(&store, &cache, None, &cog, 0, &[0], 1).await
            })
        };
        tokio::task::yield_now().await;
        drop(guard_cancel);
        let tiles = waiter_cancel
            .await
            .unwrap()
            .expect("waiter must take over after leader cancellation");
        assert!(tiles[0].is_some());
        assert_eq!(calls.load(AOrd::SeqCst), 1, "cancelled leader must trigger exactly 1 retry");
    }

    #[test]
    fn heavy_lane_permits_matches_expected_core_counts() {
        assert_eq!(heavy_lane_permits(0), 1);
        assert_eq!(heavy_lane_permits(1), 1);
        assert_eq!(heavy_lane_permits(2), 2);
        assert_eq!(heavy_lane_permits(3), 2);
        assert_eq!(heavy_lane_permits(4), 3);
        assert_eq!(heavy_lane_permits(8), 6);
        assert_eq!(heavy_lane_permits(48), 36);
    }

    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    #[tokio::test]
    async fn gcs_limiter_for_uri_matches_fetch_uri_bytes_origin_key_1631() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::sync::oneshot;

        // 1. Default/ambient endpoint: `limiter_for_uri` populates the exact canonical OriginKey
        //    for both `gs://` and `/vsigs/` URIs, sharing one limiter.
        let store = CogStore::new(1024 * 1024);
        let gs_uri = "gs://bucket-1631/dir/file.tif";
        let vsigs_uri = "/vsigs/bucket-1631/other/file.tif";
        let lim_gs = store.limiter_for_uri(gs_uri);
        let lim_vsigs = store.limiter_for_uri(vsigs_uri);
        assert!(
            Arc::ptr_eq(&lim_gs, &lim_vsigs),
            "gs:// and /vsigs/ for the same bucket must share one limiter"
        );
        let ambient_ep = crate::cloud::GcsConfig::from_env().endpoint;
        let expected_key = upstream_origin_key(gs_uri, None, Some(&ambient_ep), None);
        let lim_expected = store
            .upstream_limiter
            .get_origin(&expected_key)
            .expect("limiter_for_uri must populate the canonical GCS OriginKey");
        assert!(Arc::ptr_eq(&lim_gs, &lim_expected));
        assert_eq!(store.upstream_limiter.origin_count(), 1);

        // 2. Real `fetch_uri_bytes` end-to-end against a gated local loopback listener:
        //    proves `fetch_uri_bytes` acquires its permit from the exact `Arc<AimdLimiter>`
        //    returned by `limiter_for_uri` and never creates a second limiter in the pool.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (in_flight_tx, in_flight_rx) = oneshot::channel::<()>();
        let (release_tx, release_rx) = oneshot::channel::<()>();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            let _ = in_flight_tx.send(());
            let _ = release_rx.await;
            let _ = sock
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello")
                .await;
        });

        let mut custom_store = CogStore::new(1024 * 1024);
        custom_store.gcs_cfg = Some(crate::cloud::GcsConfig {
            endpoint: format!("http://{addr}"),
            no_sign: true,
            bearer_token: None,
            hmac_access_key: None,
            hmac_secret_key: None,
            user_project: None,
            max_retries: 0,
        });

        let custom_uri = "gs://custom-bkt-1631/doc.json";
        let lim = custom_store.limiter_for_uri(custom_uri);
        assert_eq!(custom_store.upstream_limiter.origin_count(), 1);
        assert_eq!(lim.in_flight(), 0);

        let lim_check = Arc::clone(&lim);
        let pool_check = Arc::clone(&custom_store.upstream_limiter);
        let observer = tokio::spawn(async move {
            in_flight_rx.await.unwrap();
            assert_eq!(
                lim_check.in_flight(),
                1,
                "fetch_uri_bytes must hold an in-flight permit on the limiter returned by limiter_for_uri"
            );
            assert_eq!(
                pool_check.origin_count(),
                1,
                "fetch_uri_bytes must not create a second limiter in OriginLimiterPool"
            );
            let _ = release_tx.send(());
        });

        let body = tokio::time::timeout(Duration::from_secs(10), async {
            let res = custom_store.fetch_uri_bytes(custom_uri, 1024).await.unwrap();
            observer.await.unwrap();
            srv.await.unwrap();
            res
        })
        .await
        .expect("GCS fetch_uri_bytes origin-key test timed out");

        assert_eq!(&body[..], b"hello");
        assert_eq!(lim.in_flight(), 0);
        assert_eq!(custom_store.upstream_limiter.origin_count(), 1);
    }

    #[tokio::test]
    async fn fetch_uri_ranges_rejects_u64_overflow_without_upstream_request_1665() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::net::TcpListener;

        // 1. Local file path: overflowing ranges return explicit InvalidUri error instead of wrapping.
        let tmp = std::env::temp_dir().join(format!(
            "cgz_overflow_1665_{}.bin",
            std::process::id()
        ));
        std::fs::write(&tmp, b"0123456789abcdef").unwrap();
        let store = CogStore::new(1024 * 1024);
        let path_str = tmp.to_str().unwrap();

        for bad in [&[(u64::MAX, 1u64)][..], &[(u64::MAX - 10, 11u64)][..]] {
            let err = store.fetch_uri_ranges(path_str, bad).await.unwrap_err();
            assert!(
                matches!(err, IoError::InvalidUri(ref msg) if msg.contains("overflows u64")),
                "expected InvalidUri overflow error for {bad:?}, got {err:?}"
            );
        }
        let _ = std::fs::remove_file(&tmp);

        // 2. Remote HTTP URI with range coalescing enabled: single-range overflow must bypass
        //    the coalescer fast path and fail before opening any upstream connection.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let srv = tokio::spawn(async move {
            loop {
                let Ok((_sock, _)) = listener.accept().await else {
                    break;
                };
                hits_srv.fetch_add(1, Ordering::SeqCst);
            }
        });

        let mut coalesced_store = CogStore::new(1024 * 1024);
        coalesced_store.range_coalescer =
            Arc::new(crate::coalescer::RemoteRangeCoalescer::new(
                Duration::from_millis(5),
                32 * 1024,
                1024 * 1024,
            ));
        let url = format!("http://{addr}/overflow.tif");
        let err = coalesced_store
            .fetch_uri_ranges(&url, &[(u64::MAX, 1)])
            .await
            .unwrap_err();
        assert!(
            matches!(err, IoError::InvalidUri(ref msg) if msg.contains("overflows u64")),
            "expected InvalidUri overflow error for remote single range, got {err:?}"
        );
        assert_eq!(
            hits.load(Ordering::SeqCst),
            0,
            "overflowing range must be rejected before issuing any upstream request"
        );

        srv.abort();
    }

    #[tokio::test]
    async fn cloud_conditional_probe_403_propagates_without_second_get_1901() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let srv = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                hits_srv.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 2048];
                let _ = sock.read(&mut buf).await;
                let resp = "HTTP/1.1 403 Forbidden\r\n\
                    Content-Length: 0\r\n\
                    Connection: close\r\n\r\n";
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.flush().await;
            }
        });

        let cfg = crate::s3::S3Config {
            endpoint_url: Some(format!("http://{addr}")),
            region: "us-east-1".into(),
            force_path_style: true,
            no_sign_request: true,
            max_retries: 0,
            ..Default::default()
        };
        let mut store = CogStore::builder()
            .allowlist(crate::UrlAllowlist::allow_all())
            .build();
        store.s3_cfg = Some(cfg);
        let pinned = crate::RemoteValidator {
            etag: Some("\"v1\"".into()),
            last_modified: None,
        };

        let err = store
            .fetch_uri_bytes_conditional("s3://test-bucket/meta.json", 1024, Some(&pinned))
            .await
            .unwrap_err();
        assert!(
            matches!(err, IoError::HttpStatus { status: 403, .. }),
            "expected HttpStatus 403 from cloud conditional probe, got {err:?}"
        );
        assert_eq!(
            hits.load(Ordering::SeqCst),
            1,
            "403 from revalidate_remote must propagate without issuing a second GET"
        );

        srv.abort();
    }
}
