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
