//! Resolved COG grid fetching for multi-asset/mosaic bbox workflows.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_tiff::PlanarConfig;
use cogzilla_zonal::PolygonMask;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;

use super::coord_map::BboxCoordMap;
use crate::exact_f64::fetch_blocks_for_mask_mode;
use super::geom::{BboxGridGeomParams, build_bbox_grid_geom, select_ifd_for_bbox};
use super::grid::validate_multi_cog_grid;

#[derive(Debug)]
pub struct ResolvedCogGrid {
    pub primary_id: u64,
    pub gpu_ifd_idx: usize,
    pub ifd_width: u32,
    pub ifd_height: u32,
    pub ifd_tile_width: u32,
    pub ifd_tile_height: u32,
    pub tx0: u32,
    pub ty0: u32,
    pub grid_w: u32,
    pub grid_h: u32,
    pub coord_map: BboxCoordMap,
    pub widen_kernel: bool,
    pub cog_tiles: Vec<Vec<Option<Arc<cogzilla_codec::DecodedTile>>>>,
    pub band_scale_offsets: Vec<(f32, f32)>,
    pub is_single_planar: bool,
    pub planar_bands: Vec<u16>,
    pub single_cog: bool,
    pub src_bands_1based: Vec<u16>,
}

impl ResolvedCogGrid {
    pub fn band_source_refs(
        &self,
        slot: usize,
        nodata_override: Option<f64>,
        apply_unscale: bool,
    ) -> (Vec<Option<&cogzilla_codec::DecodedBand>>, f32, f32) {
        let b1 = self.src_bands_1based[slot];
        let b0 = b1.saturating_sub(1) as usize;
        let so = if !apply_unscale {
            (1.0, 0.0)
        } else {
            let so_idx = if self.single_cog { b0 } else { slot };
            self.band_scale_offsets
                .get(so_idx)
                .copied()
                .unwrap_or((1.0, 0.0))
        };
        let grid_len = (self.grid_w * self.grid_h) as usize;
        let refs = if !self.single_cog {
            let extract_idx = if self.cog_tiles[slot]
                .iter()
                .flatten()
                .any(|t| t.bands.len() <= b0)
            {
                0
            } else {
                b0
            };
            self.cog_tiles[slot]
                .iter()
                .map(|o| o.as_ref().and_then(|t| t.bands.get(extract_idx)))
                .collect()
        } else if self.is_single_planar {
            let b0_u16 = b1.saturating_sub(1);
            if let Some(pos) = self.planar_bands.iter().position(|&b| b == b0_u16) {
                let start = pos * grid_len;
                let end = (start + grid_len).min(self.cog_tiles[0].len());
                self.cog_tiles[0][start..end]
                    .iter()
                    .map(|o| o.as_ref().and_then(|t| t.bands.first()))
                    .collect()
            } else {
                vec![None; grid_len]
            }
        } else {
            self.cog_tiles[0]
                .iter()
                .map(|o| o.as_ref().and_then(|t| t.bands.get(b0)))
                .collect()
        };
        let _ = nodata_override;
        (refs, so.0, so.1)
    }
}

/// Parameters for [`resolve_cog_grid_for_bbox`].
#[derive(Debug, Clone, Copy)]
pub struct ResolveCogGridRequest<'a> {
    /// Target bounding box in `dst_crs`.
    pub bbox: [f64; 4],
    /// Destination coordinate reference system.
    pub dst_crs: &'a cogzilla_proj::CrsModel,
    /// Output width in pixels.
    pub w: usize,
    /// Output height in pixels.
    pub h: usize,
    /// Optional polygon mask in `dst_crs`.
    pub poly_mask: Option<&'a PolygonMask>,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Whether to preserve an alpha mask.
    pub return_mask: bool,
}

/// Resolve coordinate grid + overview IFD + tile blocks for 1 COG (multi-band) or N aligned COGs.
pub async fn resolve_cog_grid_for_bbox<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    src_bands_1based: &[u16],
    req: &ResolveCogGridRequest<'_>,
) -> Result<Option<ResolvedCogGrid>, TilerError> {
    let ResolveCogGridRequest { bbox, dst_crs, w, h, poly_mask, resample, return_mask } = *req;
    if cogs.is_empty() {
        return Ok(None);
    }
    let primary = &cogs[0];
    let (crs, ifd_idx, dlx, dly, target_rx, target_ry) =
        select_ifd_for_bbox(engine, primary, bbox, dst_crs, false, w, h)?;
    if cogs.len() > 1 && validate_multi_cog_grid(cogs, ifd_idx).is_err() {
        return Ok(None);
    }
    let ortho = crate::ortho::OrthoOptions::default();
    let geom = build_bbox_grid_geom(
        engine,
        primary,
        BboxGridGeomParams {
            crs: &crs,
            ifd_idx,
            bbox,
            dst_crs,
            native_preview: false,
            w,
            h,
            dlx,
            dly,
            target_rx,
            target_ry,
            poly_mask,
            resample,
            halo_out_px: 0,
            ortho: &ortho,
            rpc_ctx: None,
        },
    )
    .await?;
    let ifd = &primary.index.ifds[ifd_idx];
    let grid_len = (geom.grid_w * geom.grid_h) as usize;
    let is_single_planar =
        cogs.len() == 1 && ifd.planar_config == cogzilla_tiff::PlanarConfig::Planar;
    let mut planar_bands: Vec<u16> = Vec::new();
    let cog_tiles = if cogs.len() == 1 {
        let max_bands = ifd.samples_per_pixel;
        for &b1 in src_bands_1based {
            let b0 = b1.saturating_sub(1);
            if b1 == 0 || b0 >= max_bands {
                return Err(TilerError::BadRequest(format!(
                    "band {b1} out of range (dataset has {max_bands} bands)"
                )));
            }
            if is_single_planar && !planar_bands.contains(&b0) {
                planar_bands.push(b0);
            }
        }
        let planned_blocks = if is_single_planar {
            grid_len.saturating_mul(planar_bands.len().max(1))
        } else {
            grid_len
        };
        if planned_blocks > cogzilla_io::MAX_BLOCKS_PER_REQUEST {
            return Err(TilerError::BadRequest(format!(
                "bbox request spans {planned_blocks} source blocks, exceeding limit ({})",
                cogzilla_io::MAX_BLOCKS_PER_REQUEST
            )));
        }
        let mut indices = Vec::with_capacity(planned_blocks);
        if is_single_planar {
            for &band in &planar_bands {
                for ty in geom.ty0..=geom.ty1 {
                    for tx in geom.tx0..=geom.tx1 {
                        indices.push(Some(ifd.tile_index(tx, ty, band) as u32));
                    }
                }
            }
        } else {
            for ty in geom.ty0..=geom.ty1 {
                for tx in geom.tx0..=geom.tx1 {
                    indices.push(Some(ifd.tile_index(tx, ty, 0) as u32));
                }
            }
        }
        vec![fetch_blocks_for_mask_mode(engine, &cogs[0], ifd_idx, &indices, return_mask).await?]
    } else {
        if grid_len > cogzilla_io::MAX_BLOCKS_PER_REQUEST {
            return Err(TilerError::BadRequest(format!(
                "bbox request spans {grid_len} source blocks per asset, exceeding limit ({})",
                cogzilla_io::MAX_BLOCKS_PER_REQUEST
            )));
        }
        let mut per_cog_indices: Vec<Vec<Option<u32>>> = Vec::with_capacity(cogs.len());
        for (slot, c) in cogs.iter().enumerate() {
            let b1 = src_bands_1based[slot];
            let c_ifd = &c.index.ifds[ifd_idx];
            let b0 = b1.saturating_sub(1);
            if b1 == 0 || b0 >= c_ifd.samples_per_pixel {
                return Err(TilerError::BadRequest(format!(
                    "band {b1} out of range (dataset has {} bands)",
                    c_ifd.samples_per_pixel
                )));
            }
            let plane = if c_ifd.planar_config == PlanarConfig::Planar {
                b0
            } else {
                0
            };
            let mut indices = Vec::with_capacity(grid_len);
            for ty in geom.ty0..=geom.ty1 {
                for tx in geom.tx0..=geom.tx1 {
                    indices.push(Some(c_ifd.tile_index(tx, ty, plane) as u32));
                }
            }
            per_cog_indices.push(indices);
        }
        futures_util::future::try_join_all(cogs.iter().zip(per_cog_indices.iter()).map(
            |(c, indices)| fetch_blocks_for_mask_mode(engine, c, ifd_idx, indices, return_mask),
        ))
        .await?
    };
    let gpu_ifd_idx = if !return_mask && cogzilla_io::ifd_has_alpha_or_mask(ifd) {
        ifd_idx | 0x8000
    } else {
        ifd_idx
    };
    let band_scale_offsets: Vec<(f32, f32)> = if cogs.len() > 1 {
        cogs.iter()
            .enumerate()
            .map(|(slot, c)| {
                let idx = src_bands_1based[slot].saturating_sub(1) as usize;
                (
                    c.index.scales.get(idx).copied().unwrap_or(1.0),
                    c.index.offsets.get(idx).copied().unwrap_or(0.0),
                )
            })
            .collect()
    } else {
        let n = primary.index.scales.len().max(primary.index.offsets.len());
        (0..n)
            .map(|i| {
                (
                    primary.index.scales.get(i).copied().unwrap_or(1.0),
                    primary.index.offsets.get(i).copied().unwrap_or(0.0),
                )
            })
            .collect()
    };
    Ok(Some(ResolvedCogGrid {
        primary_id: primary.id,
        gpu_ifd_idx,
        ifd_width: ifd.width,
        ifd_height: ifd.height,
        ifd_tile_width: ifd.tile_width,
        ifd_tile_height: ifd.tile_height,
        tx0: geom.tx0,
        ty0: geom.ty0,
        grid_w: geom.grid_w,
        grid_h: geom.grid_h,
        coord_map: geom.coord_map,
        widen_kernel: geom.widen_kernel,
        cog_tiles,
        band_scale_offsets,
        is_single_planar,
        planar_bands,
        single_cog: cogs.len() == 1,
        src_bands_1based: src_bands_1based.to_vec(),
    }))
}
