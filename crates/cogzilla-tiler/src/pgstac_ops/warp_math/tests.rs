use super::*;

#[test]
fn part_zero_max_size_uses_native_resolution() {
    let query = PartSize::Query {
        width: None,
        height: None,
        max_size: Some(0),
    };
    assert_eq!(part_dims(query, [0., 0., 8., 4.], 0.5), (16, 8));
}

#[test]
fn diagonal_resolution_keeps_dateline_and_full_world_spans() {
    use cogzilla_tiff::fixture::{CogIndexBuilder, IfdMetaBuilder};
    for (width, west) in [(2, 179.), (360, -180.)] {
        let bbox = [west, -1., west + f64::from(width), 1.];
        let ifd = IfdMetaBuilder::new(width, 2).bbox(bbox).build();
        let cog = OpenedCog::from_index(
            1,
            "mem://dateline",
            CogIndexBuilder::from_ifd(ifd).epsg(4326).build(),
        );
        let res = warped_resolution(&CrsModel::WGS84, &cog, false).unwrap();
        assert!((res - 1.).abs() < 1e-12);
        let size = PartSize::Query {
            width: None,
            height: None,
            max_size: None,
        };
        assert_eq!(part_dims(size, bbox, res), (u64::from(width), 2));
    }
}

#[test]
fn f64_warp_math_preserves_uint32_int32_float64_precision_1281() {
    let u32_plane = vec![
        0.0,
        4_294_967_295.0,
        16_777_217.0,
        4_294_967_294.0,
        2_147_483_647.0,
    ];
    let clamped = in_raster_type_f64(vec![u32_plane.clone()], SampleType::Uint32, false);
    assert_eq!(clamped[0], u32_plane);

    let i32_plane = vec![
        16_777_217.0,
        2_147_483_646.0,
        -16_777_217.0,
        -2_147_483_647.0,
    ];
    let clamped_i32 = in_raster_type_f64(vec![i32_plane.clone()], SampleType::Int32, false);
    assert_eq!(clamped_i32[0], i32_plane);

    let f64_plane = vec![-1e300, 1e300, 0.6, 1.000_000_000_000_000_2];
    let clamped_f64 = in_raster_type_f64(vec![f64_plane.clone()], SampleType::Float64, false);
    assert_eq!(
        clamped_f64[0]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        f64_plane.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    let resized = resize_nearest(f64_plane.clone(), (2, 2), (2, 2));
    assert_eq!(
        resized.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        f64_plane.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    let picked = AssetBands::Pick(vec![0]).planes_f64(std::slice::from_ref(&u32_plane));
    assert_eq!(picked[0], u32_plane);
}

#[test]
fn wgs84_grid_align_snaps_glibc_hypot_rounding_2034() {
    let grid = Wgs84Grid {
        west: 0.0,
        north: 6.4,
        res: 0.099_999_999_999_999_99,
    };
    let aligned = grid.align([0.0, 0.0, 9.6, 6.4]);
    let own = PartSize::Query {
        max_size: None,
        width: None,
        height: None,
    };
    assert_eq!(part_dims(own, aligned, grid.res), (96, 64));
    assert!(aligned[0].abs() < 1e-12, "west drifted: {}", aligned[0]);
    assert!(
        aligned[1].abs() < 1e-12,
        "south drifted to extra row: {}",
        aligned[1]
    );
    assert!(
        (aligned[2] - 9.6).abs() < 1e-12,
        "east drifted: {}",
        aligned[2]
    );
    assert!(
        (aligned[3] - 6.4).abs() < 1e-12,
        "north drifted: {}",
        aligned[3]
    );
}

#[test]
fn wgs84_grid_align_snaps_near_integer_floor_and_ceil_drift() {
    let grid = Wgs84Grid {
        west: -120.0,
        north: 40.0,
        res: 0.1,
    };
    let eps = 1e-14;
    // West and north nudged outward by a few ULPs (floor boundary); east and south nudged
    // outward by a few ULPs (ceil boundary). None should add a spurious pixel.
    let aligned = grid.align([-119.5 - eps, 39.0 - eps, -118.0 + eps, 39.8 + eps]);
    assert!((aligned[0] - -119.5).abs() < 1e-12, "west: {}", aligned[0]);
    assert!((aligned[1] - 39.0).abs() < 1e-12, "south: {}", aligned[1]);
    assert!((aligned[2] - -118.0).abs() < 1e-12, "east: {}", aligned[2]);
    assert!((aligned[3] - 39.8).abs() < 1e-12, "north: {}", aligned[3]);

    // Large pixel indices (~1e6) with 1-ULP drift still snap cleanly.
    let big = Wgs84Grid {
        west: 0.0,
        north: 1_000_000.0,
        res: 1.0 - f64::EPSILON,
    };
    let big_aligned = big.align([0.0, 0.0, 1_000_000.0, 1_000_000.0]);
    let own = PartSize::Query {
        max_size: None,
        width: None,
        height: None,
    };
    assert_eq!(part_dims(own, big_aligned, big.res), (1_000_000, 1_000_000));
}

#[test]
fn wgs84_grid_align_grows_genuinely_fractional_bounds_outward() {
    let grid = Wgs84Grid {
        west: 0.0,
        north: 10.0,
        res: 0.5,
    };
    // 0.01 px (= 0.005 deg) past every edge must still expand outward by one whole pixel.
    let delta = 0.01 * grid.res;
    let aligned = grid.align([1.0 - delta, 8.0 - delta, 2.0 + delta, 9.0 + delta]);
    assert_eq!(aligned, [0.5, 7.5, 2.5, 9.5]);

    // Non-finite inputs do not panic or turn into spurious finite values.
    let nan_aligned = grid.align([f64::NAN, 8.0, f64::INFINITY, f64::NEG_INFINITY]);
    assert!(nan_aligned[0].is_nan());
    assert_eq!(nan_aligned[1], 8.0);
    assert!(nan_aligned[2].is_infinite());
    assert!(nan_aligned[3].is_infinite());
}

#[test]
fn pgstac_fold_admission_accounts_for_retained_scenes() {
    use cogzilla_rt::{WorkError, WorkingMemoryBudget};
    let budget = std::sync::Arc::new(WorkingMemoryBudget::new(128));
    let mut lease = budget.try_acquire(0).unwrap();
    let hold = budget.try_acquire(1).unwrap();
    let make = |lease| {
        create_fold::<f64>(
            Selection::Median,
            None,
            2,
            2,
            2,
            4,
            false,
            &mut FoldMemory::Reserve(lease),
        )
    };
    assert!(matches!(
        make(&mut lease),
        Err(TilerError::Work(WorkError::Busy { .. }))
    ));
    drop(hold);
    let _fold = create_fold::<f64>(
        Selection::Median,
        None,
        2,
        2,
        2,
        4,
        false,
        &mut FoldMemory::Reserve(&mut lease),
    )
    .unwrap();
    assert_eq!(budget.live_bytes(), 128);
    drop(_fold);
    drop(lease);
    assert_eq!(budget.live_bytes(), 0);
}
