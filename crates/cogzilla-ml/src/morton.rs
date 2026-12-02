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

/// Spread lower 32 bits of `v` into even bit positions of a `u64`.
#[inline]
const fn part1by1(mut x: u64) -> u64 {
    x &= 0x0000_0000_ffff_ffff;
    x = (x | (x << 16)) & 0x0000_ffff_0000_ffff;
    x = (x | (x << 8)) & 0x00ff_00ff_00ff_00ff;
    x = (x | (x << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    (x | (x << 1)) & 0x5555_5555_5555_5555
}

/// Interleave `(x, y)` into a 64-bit 2D Morton (`Z`-order) code (`x` in even bits, `y` in odd bits).
#[inline]
pub const fn morton2d(x: u32, y: u32) -> u64 {
    part1by1(x as u64) | (part1by1(y as u64) << 1)
}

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
mod tests {
    use super::*;

    #[test]
    fn splitmix64_deterministic_and_shuffle_permutes() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        for _ in 0..16 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut xs: Vec<usize> = (0..32).collect();
        let mut ys = xs.clone();
        SplitMix64::new(42).shuffle(&mut xs);
        SplitMix64::new(42).shuffle(&mut ys);
        assert_eq!(xs, ys);
        assert_ne!(xs, (0..32).collect::<Vec<_>>());
    }

    #[test]
    fn morton2d_interleaves_bits_and_preserves_quadrant_locality() {
        assert_eq!(morton2d(0, 0), 0);
        assert_eq!(morton2d(1, 0), 0b01);
        assert_eq!(morton2d(0, 1), 0b10);
        assert_eq!(morton2d(1, 1), 0b11);
        assert_eq!(morton2d(2, 0), 0b0100);
        assert!(morton2d(1, 1) < morton2d(2, 0));
    }

    #[test]
    fn shard_partition_is_disjoint_and_complete() {
        let (r0, w) = parse_shard_spec("0/2").unwrap();
        let (r1, _) = parse_shard_spec("1/2").unwrap();
        let mut s0 = Vec::new();
        let mut s1 = Vec::new();
        for i in 0..25 {
            if belongs_to_shard(i, r0, w) {
                s0.push(i);
            }
            if belongs_to_shard(i, r1, w) {
                s1.push(i);
            }
        }
        assert_eq!(s0.len() + s1.len(), 25);
        for x in &s0 {
            assert!(!s1.contains(x));
        }
    }

    #[test]
    fn splitmix64_gen_range_and_next_f64_bounds() {
        let mut rng = SplitMix64::new(12345);
        assert_eq!(rng.gen_range(0), 0);
        assert_eq!(rng.gen_range(1), 0);
        for _ in 0..256 {
            let v = rng.gen_range(7);
            assert!(v < 7, "gen_range(7) out of bounds: {v}");
            let f = rng.next_f64();
            assert!((0.0..1.0).contains(&f), "next_f64 out of [0, 1): {f}");
        }
        // Different seeds produce distinct sequences.
        assert_ne!(SplitMix64::new(1).next_u64(), SplitMix64::new(2).next_u64());
    }

    #[test]
    fn grid_coord_to_u32_preserves_order_and_clamps_extremes() {
        assert_eq!(grid_coord_to_u32(i64::MIN), 0);
        assert_eq!(grid_coord_to_u32(-(1i64 << 31)), 0);
        assert_eq!(grid_coord_to_u32(0), 1u32 << 31);
        assert_eq!(grid_coord_to_u32((1i64 << 31) - 1), u32::MAX);
        assert_eq!(grid_coord_to_u32(i64::MAX), u32::MAX);

        let coords = [-10_000i64, -1, 0, 1, 10_000];
        for pair in coords.windows(2) {
            assert!(grid_coord_to_u32(pair[0]) < grid_coord_to_u32(pair[1]));
        }
    }

    #[test]
    fn patch_morton_key_orders_by_epsg_then_scene_then_spatial() {
        let k_epsg_lo = patch_morton_key(32610, 999, 10, 10);
        let k_epsg_hi = patch_morton_key(32611, 0, 0, 0);
        assert!(k_epsg_lo < k_epsg_hi);

        let k_scene_lo = patch_morton_key(32610, 1, 100, 100);
        let k_scene_hi = patch_morton_key(32610, 2, -100, -100);
        assert!(k_scene_lo < k_scene_hi);

        // Negative grid coordinates preserve Z-order locality around origin.
        let k_neg = patch_morton_key(32610, 1, -2, -2);
        let k_zero = patch_morton_key(32610, 1, 0, 0);
        let k_pos = patch_morton_key(32610, 1, 1, 0);
        assert!(k_neg < k_zero);
        assert!(k_zero < k_pos);
    }

    #[test]
    fn parse_shard_spec_accepts_whitespace_and_rejects_invalid() {
        assert_eq!(parse_shard_spec(" 1 / 4 ").unwrap(), (1, 4));
        assert_eq!(parse_shard_spec("0/1").unwrap(), (0, 1));
        for bad in ["", "0", "0/0", "4/4", "5/4", "-1/4", "a/4", "0/b", "0/1/2"] {
            assert!(
                parse_shard_spec(bad).is_err(),
                "expected error for shard spec {bad:?}"
            );
        }
    }

    #[test]
    fn belongs_to_shard_world_zero_or_one_includes_all() {
        for idx in 0..10 {
            assert!(belongs_to_shard(idx, 0, 0));
            assert!(belongs_to_shard(idx, 0, 1));
        }
    }
}
