//! Explicit source-band & decoded-plane binding (SM-2: `Band0`, `PlaneSource`, `BoundPlanes`).
//!
//! Separates the three distinct coordinate spaces that previously got conflated:
//! 1. **Logical operand slot** (`0..slots.len()`): position in the caller's band/asset list,
//!    preserving repeated or reordered bands (e.g. `[3, 1, 3]`).
//! 2. **Source band** ([`Band0`]): validated 0-based band index inside the source IFD.
//! 3. **Decoded plane index** (`tile_plane_offset`, `decoded_band_idx`): exact location inside
//!    the fetched `DecodedTile` grid — e.g. a planar decode of source band 7 places it at
//!    `decoded_band_idx = 0` inside its planar tile group, never guessed from `tile.bands.len()`.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_tiff::PlanarConfig;

use crate::error::TilerError;

/// Validated 0-based source band index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Band0(u16);

impl Band0 {
    /// Validate a 1-based band index against `max_bands` and convert to 0-based [`Band0`].
    #[inline]
    pub(crate) fn from_1based(b1: u16, max_bands: u16) -> Result<Self, TilerError> {
        let b0 = b1.saturating_sub(1);
        if b1 == 0 || b0 >= max_bands {
            return Err(TilerError::BadRequest(format!(
                "band {b1} out of range (dataset has {max_bands} bands)"
            )));
        }
        Ok(Self(b0))
    }

    /// Validate a 1-based asset slot index against `max_assets` and convert to 0-based [`Band0`].
    #[inline]
    pub(crate) fn from_1based_slot(slot1: u16, max_assets: u16) -> Result<Self, TilerError> {
        let s0 = slot1.saturating_sub(1);
        if slot1 == 0 || s0 >= max_assets {
            return Err(TilerError::BadRequest(format!(
                "asset slot {slot1} out of range (request has {max_assets} assets)"
            )));
        }
        Ok(Self(s0))
    }

    #[inline]
    pub(crate) const fn as_u16(self) -> u16 {
        self.0
    }

    #[inline]
    pub(crate) const fn as_usize(self) -> usize {
        self.0 as usize
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn to_1based(self) -> u16 {
        self.0 + 1
    }
}

/// Explicit binding of one logical operand slot to its source asset, source band, and decoded
/// tile plane coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlaneSource {
    /// Index into the asset slice (`0` for single-COG, `slot` for multi-COG).
    pub asset_slot: usize,
    /// Validated 0-based band index in that asset's IFD.
    pub source_band: Band0,
    /// Planar tile-group offset (in multiples of `grid_len`) inside `cog_tiles[asset_slot]`.
    /// Always `0` for chunky single-COG and per-asset multi-COG fetches.
    pub tile_plane_offset: usize,
    /// Index into `DecodedTile::bands` after decoding (`0` for planar single-band tiles,
    /// `source_band.as_usize()` for chunky interleaved tiles).
    pub decoded_band_idx: usize,
}

/// Pre-validated, pre-bound operand stack for 1 COG (multi-band) or N aligned COGs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BoundPlanes {
    pub slots: Vec<PlaneSource>,
    /// Deduplicated 0-based bands fetched as separate planar tile planes (non-empty only when
    /// `is_single_planar` is `true`).
    pub planar_bands: Vec<Band0>,
    pub is_single_planar: bool,
    pub single_cog: bool,
}

impl BoundPlanes {
    /// Bind `src_bands_1based` against `cogs` at `ifd_idx`, validating every band index and
    /// resolving exact planar vs chunky decoded-plane indices upfront.
    pub(crate) fn bind(
        cogs: &[Arc<OpenedCog>],
        ifd_idx: usize,
        src_bands_1based: &[u16],
    ) -> Result<Self, TilerError> {
        if cogs.is_empty() {
            return Err(TilerError::BadRequest(
                "cannot bind planes for empty asset list".into(),
            ));
        }
        let single_cog = cogs.len() == 1;
        if !single_cog && src_bands_1based.len() != cogs.len() {
            return Err(TilerError::BadRequest(format!(
                "multi-COG band count ({}) does not match asset count ({})",
                src_bands_1based.len(),
                cogs.len()
            )));
        }

        if single_cog {
            let ifd = cogs[0].index.ifds.get(ifd_idx).ok_or_else(|| {
                TilerError::BadRequest(format!("IFD {ifd_idx} out of range"))
            })?;
            let is_single_planar = ifd.planar_config == PlanarConfig::Planar;
            let mut planar_bands: Vec<Band0> = Vec::new();
            let mut slots = Vec::with_capacity(src_bands_1based.len());
            for &b1 in src_bands_1based {
                let source_band = Band0::from_1based(b1, ifd.samples_per_pixel)?;
                let (tile_plane_offset, decoded_band_idx) = if is_single_planar {
                    let pos = if let Some(existing) =
                        planar_bands.iter().position(|&b| b == source_band)
                    {
                        existing
                    } else {
                        let idx = planar_bands.len();
                        planar_bands.push(source_band);
                        idx
                    };
                    (pos, 0)
                } else {
                    (0, source_band.as_usize())
                };
                slots.push(PlaneSource {
                    asset_slot: 0,
                    source_band,
                    tile_plane_offset,
                    decoded_band_idx,
                });
            }
            Ok(Self {
                slots,
                planar_bands,
                is_single_planar,
                single_cog: true,
            })
        } else {
            let mut slots = Vec::with_capacity(cogs.len());
            for (slot, (c, &b1)) in cogs.iter().zip(src_bands_1based.iter()).enumerate() {
                let c_ifd = c.index.ifds.get(ifd_idx).ok_or_else(|| {
                    TilerError::BadRequest(format!("asset #{slot} missing IFD {ifd_idx}"))
                })?;
                let source_band = Band0::from_1based(b1, c_ifd.samples_per_pixel)?;
                let decoded_band_idx = if c_ifd.planar_config == PlanarConfig::Planar {
                    0
                } else {
                    source_band.as_usize()
                };
                slots.push(PlaneSource {
                    asset_slot: slot,
                    source_band,
                    tile_plane_offset: 0,
                    decoded_band_idx,
                });
            }
            Ok(Self {
                slots,
                planar_bands: Vec::new(),
                is_single_planar: false,
                single_cog: false,
            })
        }
    }

    #[inline]
    pub(crate) fn slot(&self, idx: usize) -> Option<PlaneSource> {
        self.slots.get(idx).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::Band0;

    #[test]
    fn band0_rejects_zero_and_oob() {
        assert!(Band0::from_1based(0, 4).is_err());
        assert!(Band0::from_1based(5, 4).is_err());
        let b1 = Band0::from_1based(1, 4).unwrap();
        assert_eq!(b1.as_u16(), 0);
        assert_eq!(b1.to_1based(), 1);
        let b4 = Band0::from_1based(4, 4).unwrap();
        assert_eq!(b4.as_usize(), 3);
        assert_eq!(b4.to_1based(), 4);
    }
}
