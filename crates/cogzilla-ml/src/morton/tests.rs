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
