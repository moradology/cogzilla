use super::*;

#[test]
fn zoom_base_tile_id_values_and_zoom_bounds() {
    assert_eq!(zoom_base_tile_id(0).unwrap(), 0);
    assert_eq!(zoom_base_tile_id(1).unwrap(), 1);
    assert_eq!(zoom_base_tile_id(2).unwrap(), 5);
    assert_eq!(zoom_base_tile_id(3).unwrap(), 21);
    assert_eq!(zoom_base_tile_id(31).unwrap(), ((1u64 << 62) - 1) / 3);

    for bad_z in [32u8, 33, 64, u8::MAX] {
        assert!(matches!(
            zoom_base_tile_id(bad_z),
            Err(PmTilesError::InvalidTileCoord(_))
        ));
    }
}

#[test]
fn zxy_to_tile_id_rejects_out_of_bounds_zoom_and_coords() {
    assert!(matches!(
        zxy_to_tile_id(32, 0, 0),
        Err(PmTilesError::InvalidTileCoord(_))
    ));
    assert!(matches!(
        zxy_to_tile_id(0, 1, 0),
        Err(PmTilesError::InvalidTileCoord(_))
    ));
    assert!(matches!(
        zxy_to_tile_id(0, 0, 1),
        Err(PmTilesError::InvalidTileCoord(_))
    ));
    assert!(matches!(
        zxy_to_tile_id(1, 2, 0),
        Err(PmTilesError::InvalidTileCoord(_))
    ));
    assert!(matches!(
        zxy_to_tile_id(1, 0, 2),
        Err(PmTilesError::InvalidTileCoord(_))
    ));
    assert!(matches!(
        zxy_to_tile_id(10, 1024, 0),
        Err(PmTilesError::InvalidTileCoord(_))
    ));
    assert!(matches!(
        zxy_to_tile_id(10, 0, 1024),
        Err(PmTilesError::InvalidTileCoord(_))
    ));
    assert!(matches!(
        zxy_to_tile_id(31, 1 << 31, 0),
        Err(PmTilesError::InvalidTileCoord(_))
    ));

    let max_coord = (1u32 << 31) - 1;
    let id = zxy_to_tile_id(31, max_coord, max_coord).unwrap();
    assert_eq!(tile_id_to_zxy(id).unwrap(), (31, max_coord, max_coord));
}

#[test]
fn tile_id_to_zxy_zoom_boundaries_and_max_range() {
    for z in [0u8, 1, 2, 3, 10, 20, 31] {
        let base = zoom_base_tile_id(z).unwrap();
        let count = 1u64 << (2 * z as u32);
        let n = 1u32 << z;

        // First tile of every zoom level is (z, 0, 0).
        assert_eq!(tile_id_to_zxy(base).unwrap(), (z, 0, 0));
        assert_eq!(zxy_to_tile_id(z, 0, 0).unwrap(), base);

        // Last tile of zoom level z >= 1 on the Hilbert curve is (z, n - 1, 0).
        let last_id = base + count - 1;
        let expected_last = if z == 0 { (0, 0, 0) } else { (z, n - 1, 0) };
        assert_eq!(tile_id_to_zxy(last_id).unwrap(), expected_last);
        assert_eq!(
            zxy_to_tile_id(expected_last.0, expected_last.1, expected_last.2).unwrap(),
            last_id
        );
    }

    let max_valid = zoom_base_tile_id(31).unwrap() + (1u64 << 62) - 1;
    assert!(tile_id_to_zxy(max_valid).is_ok());
    assert!(matches!(
        tile_id_to_zxy(max_valid + 1),
        Err(PmTilesError::InvalidTileCoord(_))
    ));
    assert!(matches!(
        tile_id_to_zxy(u64::MAX),
        Err(PmTilesError::InvalidTileCoord(_))
    ));
}

#[test]
fn hilbert_curve_is_bijective_and_step_adjacent_within_zoom() {
    for z in 1u8..=4 {
        let base = zoom_base_tile_id(z).unwrap();
        let count = 1u64 << (2 * z as u32);
        let mut prev: Option<(u32, u32)> = None;
        let mut seen = std::collections::HashSet::with_capacity(count as usize);

        for id in base..base + count {
            let (rz, x, y) = tile_id_to_zxy(id).unwrap();
            assert_eq!(rz, z);
            assert_eq!(zxy_to_tile_id(rz, x, y).unwrap(), id);
            assert!(
                seen.insert((x, y)),
                "duplicate coordinate ({x}, {y}) at z={z}"
            );

            if let Some((px, py)) = prev {
                let dist = px.abs_diff(x) + py.abs_diff(y);
                assert_eq!(dist, 1, "non-adjacent Hilbert step at z={z}, id={id}");
            }
            prev = Some((x, y));
        }
        assert_eq!(seen.len() as u64, count);
    }
}
