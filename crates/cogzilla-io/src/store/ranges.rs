use crate::cache::BlockKey;

pub const RANGE_GAP_KB_ENV: &str = "COGZILLA_RANGE_GAP_KB";
pub use crate::DEFAULT_RANGE_GAP_KB;
pub const MAX_RANGE_GAP_KB: u64 = 1024;
pub(super) const MAX_COALESCED_SPAN: u64 = 4 * 1024 * 1024;

/// Parse [`RANGE_GAP_KB_ENV`] from an arbitrary lookup function into bytes (clamped to
/// `0..=MAX_RANGE_GAP_KB` KiB), warning and falling back to [`DEFAULT_RANGE_GAP_KB`] on
/// unparseable non-empty values.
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

/// Process-wide range coalescing gap threshold in bytes, parsed once from [`RANGE_GAP_KB_ENV`].
pub fn range_gap_threshold_bytes() -> u64 {
    static THRESHOLD: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *THRESHOLD.get_or_init(|| range_gap_threshold_bytes_from_lookup(&|k| std::env::var(k).ok()))
}

/// Lazily-initialized physical byte-offset index for a single IFD's tile/strip table.
///
/// Built on the first coalesced span that actually bridges a gap, so single-block opens and
/// non-gapped reads pay zero construction cost.
pub(crate) enum PhysicalBlockIndex {
    /// Non-empty blocks are already monotone non-decreasing by physical offset in tile-index
    /// order (standard GDAL COG layout): binary-search `tile_offsets` directly with zero extra RAM.
    Monotone,
    /// Non-monotone (shuffled or sparse-with-zero-offsets) layout: sorted permutation of
    /// non-empty tile indices ordered by `(tile_offsets[id], id)`. At 65,536 blocks this is
    /// only 256 KiB (`Box<[u32]>`).
    Sorted(Box<[u32]>),
}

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
pub(crate) struct GapStashContext<'a> {
    pub raw_cache: &'a crate::cache::RawBlockCache,
    pub raw_fetch: &'a crate::budget::SourceFetchHandle<u64>,
    pub dataset_id: u64,
    pub ifd_idx: usize,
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
        ctx.raw_cache.put_if_current(
            ctx.raw_fetch,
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
