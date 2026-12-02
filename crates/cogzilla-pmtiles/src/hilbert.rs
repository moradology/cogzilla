//! PMTiles v3 Hilbert-curve `(z, x, y) <-> tile_id` mapping.

use crate::PmTilesError;

#[inline]
fn rotate(n: u64, x: &mut u64, y: &mut u64, rx: u64, ry: u64) {
    if ry == 0 {
        if rx == 1 {
            *x = n - 1 - *x;
            *y = n - 1 - *y;
        }
        std::mem::swap(x, y);
    }
}

/// Starting Hilbert `tile_id` for zoom level `z` (`(4^z - 1) / 3`).
#[inline]
pub fn zoom_base_tile_id(z: u8) -> Result<u64, PmTilesError> {
    if z > 31 {
        return Err(PmTilesError::InvalidTileCoord(format!(
            "zoom {z} exceeds PMTiles v3 64-bit tile_id range (0..=31)"
        )));
    }
    Ok(((1u64 << (2 * z as u32)) - 1) / 3)
}

/// Convert WebMercator XYZ tile coordinates `(z, x, y)` into PMTiles v3 Hilbert `tile_id`.
pub fn zxy_to_tile_id(z: u8, x: u32, y: u32) -> Result<u64, PmTilesError> {
    if z > 31 {
        return Err(PmTilesError::InvalidTileCoord(format!(
            "zoom {z} exceeds PMTiles v3 range (0..=31)"
        )));
    }
    let n = 1u64 << (z as u32);
    let mut tx = x as u64;
    let mut ty = y as u64;
    if tx >= n || ty >= n {
        return Err(PmTilesError::InvalidTileCoord(format!(
            "tile ({z}, {x}, {y}) out of matrix range 0..{n}"
        )));
    }
    let base = zoom_base_tile_id(z)?;
    let mut d = 0u64;
    let mut s = n / 2;
    while s > 0 {
        let rx = u64::from((tx & s) > 0);
        let ry = u64::from((ty & s) > 0);
        d += s * s * ((3 * rx) ^ ry);
        rotate(n, &mut tx, &mut ty, rx, ry);
        s /= 2;
    }
    base.checked_add(d).ok_or_else(|| {
        PmTilesError::InvalidTileCoord(format!("tile_id overflow for ({z}, {x}, {y})"))
    })
}

/// Convert a PMTiles v3 Hilbert `tile_id` back into WebMercator `(z, x, y)`.
pub fn tile_id_to_zxy(tile_id: u64) -> Result<(u8, u32, u32), PmTilesError> {
    let mut acc = 0u64;
    for z in 0u8..=31 {
        let count = 1u64 << (2 * z as u32);
        if tile_id < acc.saturating_add(count) {
            let mut t = tile_id - acc;
            let n = 1u64 << (z as u32);
            let mut x = 0u64;
            let mut y = 0u64;
            let mut s = 1u64;
            while s < n {
                let rx = 1 & (t / 2);
                let ry = 1 & (t ^ rx);
                rotate(s, &mut x, &mut y, rx, ry);
                if rx == 1 {
                    x += s;
                }
                if ry == 1 {
                    y += s;
                }
                t /= 4;
                s *= 2;
            }
            return Ok((z, x as u32, y as u32));
        }
        acc = acc.saturating_add(count);
    }
    Err(PmTilesError::InvalidTileCoord(format!(
        "tile_id {tile_id} out of range"
    )))
}

#[cfg(test)]
mod tests {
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
                assert!(seen.insert((x, y)), "duplicate coordinate ({x}, {y}) at z={z}");

                if let Some((px, py)) = prev {
                    let dist = px.abs_diff(x) + py.abs_diff(y);
                    assert_eq!(dist, 1, "non-adjacent Hilbert step at z={z}, id={id}");
                }
                prev = Some((x, y));
            }
            assert_eq!(seen.len() as u64, count);
        }
    }
}
