//! Deterministic `SplitMix64` PRNG, 64-bit Morton (`Z`-order) spatial keys, and DDP shard slicing.

/// Fast, deterministic, zero-dependency `SplitMix64` PRNG for reproducible `--seed` sampling
/// and epoch shuffling.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `usize` in `0..bound` (unbiased via Lemire's rejection-free multiply-high).
    #[inline]
    pub fn gen_range(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % b) as usize;
            }
        }
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Deterministic Fisher-Yates shuffle in place.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

pub use cogzilla_tiler::point_batch::morton2d;

/// Map signed grid index (`i64`) into unsigned `u32` preserving order around zero.
#[inline]
pub const fn grid_coord_to_u32(v: i64) -> u32 {
    let shifted = v.saturating_add(1i64 << 31);
    if shifted < 0 {
        0
    } else if shifted > (u32::MAX as i64) {
        u32::MAX
    } else {
        shifted as u32
    }
}

/// Composite spatial sort key `(epsg, scene_cluster, morton2d(grid_col, grid_row))` for maximizing
/// L1/L2 COG/Zarr block-cache locality during downstream `chip`/`pipe` runs.
#[inline]
pub const fn patch_morton_key(
    epsg: u16,
    scene_cluster: u64,
    grid_col: i64,
    grid_row: i64,
) -> (u16, u64, u64) {
    (
        epsg,
        scene_cluster,
        morton2d(grid_coord_to_u32(grid_col), grid_coord_to_u32(grid_row)),
    )
}

/// Parse a DDP shard specification `"RANK/WORLD_SIZE"` (0-indexed `rank < world_size`).
pub fn parse_shard_spec(spec: &str) -> Result<(usize, usize), String> {
    let Some((r_str, w_str)) = spec.split_once('/') else {
        return Err(format!(
            "invalid --shard {spec:?}: expected RANK/WORLD_SIZE (e.g. 0/4)"
        ));
    };
    let rank: usize = r_str
        .trim()
        .parse()
        .map_err(|_| format!("invalid shard rank in {spec:?}"))?;
    let world: usize = w_str
        .trim()
        .parse()
        .map_err(|_| format!("invalid shard world size in {spec:?}"))?;
    if world == 0 || rank >= world {
        return Err(format!(
            "invalid --shard {spec:?}: require 0 <= rank < world_size"
        ));
    }
    Ok((rank, world))
}

/// Return `true` when item `index` belongs to DDP shard `(rank, world_size)`.
#[inline]
pub const fn belongs_to_shard(index: usize, rank: usize, world_size: usize) -> bool {
    world_size <= 1 || (index % world_size) == rank
}

#[cfg(test)]
mod tests;
