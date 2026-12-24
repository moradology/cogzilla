//! Resolved COG grid fetching for multi-asset/mosaic bbox workflows.

use std::sync::Arc;

use crate::PolygonMask;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_raster::DecodeMask;
use cogzilla_tiff::PlanarConfig;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::plan::stack::BoundPlanes;

use super::coord_map::BboxCoordMap;
use super::geom::{BboxGridGeomParams, build_bbox_grid_geom, select_ifd_for_bbox_with_affine};
use super::grid::validate_multi_cog_grid;

/// Canonical tile-window bounds and block-index planning shared between `bbox/resolved_grid.rs`
/// and `exact_f64.rs` (#3318).
#[derive(Debug, Clone, Copy)]
pub(crate) struct TileWindow {
    pub(crate) tx0: u32,
    pub(crate) ty0: u32,
    pub(crate) tx1: u32,
    pub(crate) ty1: u32,
}

impl TileWindow {
    #[inline]
    pub(crate) fn new(tx0: u32, ty0: u32, tx1: u32, ty1: u32) -> Self {
        debug_assert!(
            tx0 <= tx1 && ty0 <= ty1,
            "TileWindow requires tx0 <= tx1 ({tx0}..={tx1}) and ty0 <= ty1 ({ty0}..={ty1})"
        );
        Self { tx0, ty0, tx1, ty1 }
    }

    #[inline]
    pub(crate) fn from_pixel_bounds(
        ifd: &cogzilla_tiff::IfdMeta,
        (c0, c1, r0, r1): (u32, u32, u32, u32),
    ) -> Self {
        Self::new(
            c0 / ifd.tile_width,
            r0 / ifd.tile_height,
            c1 / ifd.tile_width,
            r1 / ifd.tile_height,
        )
    }

    #[inline]
    pub(crate) fn grid_w(&self) -> u32 {
        self.tx1 - self.tx0 + 1
    }

    #[inline]
    pub(crate) fn grid_h(&self) -> u32 {
        self.ty1 - self.ty0 + 1
    }

    #[inline]
    pub(crate) fn grid_len(&self) -> usize {
        (self.grid_w() as usize).saturating_mul(self.grid_h() as usize)
    }

    /// Number of active blocks fetched per plane after excluding any `hole_cols` (clamped to
    /// `self.tx0..=self.tx1`), computed in checked `usize` arithmetic.
    #[inline]
    pub(crate) fn fetched_len(&self, hole_cols: Option<(u32, u32)>) -> usize {
        let hole_w = hole_cols.map_or(0u32, |(a, b)| {
            let lo = a.max(self.tx0);
            let hi = b.min(self.tx1);
            if lo <= hi { hi - lo + 1 } else { 0 }
        });
        let active_w = self.grid_w().saturating_sub(hole_w) as usize;
        active_w.saturating_mul(self.grid_h() as usize)
    }

    /// Upper bound on physical tile-index / result vector slots (`grid_len * live_planes`) to
    /// prevent sparse antimeridian-hole rectangles (e.g., `100_000 x 256` with 2 active columns)
    /// from passing the active-block cap while allocating hundreds of megabytes of `None` slots.
    pub(crate) const MAX_PHYSICAL_SLOTS: usize = 65_536;

    /// Enforce both `cogzilla_io::MAX_BLOCKS_PER_REQUEST` (active blocks) and
    /// [`Self::MAX_PHYSICAL_SLOTS`] (physical index/result vector slots across `live_planes`)
    /// before allocating tile-index vectors.
    pub(crate) fn check_budget(
        &self,
        planes: usize,
        hole_cols: Option<(u32, u32)>,
        suffix: &str,
    ) -> Result<usize, TilerError> {
        let planned_blocks = self.fetched_len(hole_cols).saturating_mul(planes.max(1));
        if planned_blocks > cogzilla_io::MAX_BLOCKS_PER_REQUEST {
            return Err(TilerError::BadRequest(format!(
                "bbox request spans {planned_blocks} source blocks{suffix}, exceeding limit ({})",
                cogzilla_io::MAX_BLOCKS_PER_REQUEST
            )));
        }
        let physical_slots = self.grid_len().saturating_mul(planes.max(1));
        if physical_slots > Self::MAX_PHYSICAL_SLOTS {
            return Err(TilerError::BadRequest(format!(
                "bbox request requires {physical_slots} tile grid slots{suffix}, exceeding limit ({})",
                Self::MAX_PHYSICAL_SLOTS
            )));
        }
        Ok(planned_blocks)
    }

    /// Build the `(grid_h * grid_w)` tile-index list for `plane` (0 for chunky, band index for
    /// planar), leaving any `hole_cols` as `None`.
    pub(crate) fn plane_indices(
        &self,
        ifd: &cogzilla_tiff::IfdMeta,
        plane: u16,
        hole_cols: Option<(u32, u32)>,
    ) -> Vec<Option<u32>> {
        let mut indices = Vec::with_capacity(self.grid_len());
        self.push_plane_indices(ifd, plane, hole_cols, &mut indices);
        indices
    }

    /// Append the `(grid_h * grid_w)` tile indices for `plane` into `out`.
    pub(crate) fn push_plane_indices(
        &self,
        ifd: &cogzilla_tiff::IfdMeta,
        plane: u16,
        hole_cols: Option<(u32, u32)>,
        out: &mut Vec<Option<u32>>,
    ) {
        for ty in self.ty0..=self.ty1 {
            for tx in self.tx0..=self.tx1 {
                let in_hole = hole_cols.is_some_and(|(a, b)| (a..=b).contains(&tx));
                out.push(
                    (!in_hole)
                        .then(|| u32::try_from(ifd.tile_index(tx, ty, plane)).ok())
                        .flatten(),
                );
            }
        }
    }
}

#[inline]
pub(crate) fn decode_mask_for_ifd(ifd: &cogzilla_tiff::IfdMeta, need_validity: bool) -> DecodeMask {
    DecodeMask::from_validity_need(cogzilla_io::ifd_has_alpha_or_mask(ifd), need_validity)
}

pub(crate) async fn fetch_blocks_for_mask_mode<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cog: &OpenedCog,
    ifd_idx: usize,
    indices: &[Option<u32>],
    need_validity: bool,
) -> Result<Vec<Option<Arc<cogzilla_codec::DecodedTile>>>, cogzilla_io::IoError> {
    if decode_mask_for_ifd(&cog.index.ifds[ifd_idx], need_validity) == DecodeMask::Bypass {
        ctx.get_blocks_unmasked(cog, ifd_idx, indices).await
    } else {
        ctx.get_blocks(cog, ifd_idx, indices).await
    }
}

#[derive(Debug)]
pub struct ResolvedCogGrid {
    pub primary_id: u64,
    pub ifd_idx: usize,
    pub decode_mask: DecodeMask,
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
    pub band_scale_offsets: Vec<(f64, f64)>,
    pub src_bands_1based: Vec<u16>,
    pub(crate) bound_planes: BoundPlanes,
}

impl ResolvedCogGrid {
    pub fn band_source_refs(
        &self,
        slot: usize,
        nodata_override: Option<f64>,
        apply_unscale: bool,
    ) -> (Vec<Option<&cogzilla_codec::DecodedBand>>, f64, f64) {
        let grid_len = (self.grid_w * self.grid_h) as usize;
        let Some(plane) = self.bound_planes.slot(slot) else {
            return (vec![None; grid_len], 1.0, 0.0);
        };
        let b0 = plane.source_band.as_usize();
        let so = if !apply_unscale {
            (1.0, 0.0)
        } else {
            let so_idx = if self.bound_planes.single_cog {
                b0
            } else {
                slot
            };
            self.band_scale_offsets
                .get(so_idx)
                .copied()
                .unwrap_or((1.0, 0.0))
        };
        let start = plane.tile_plane_offset.saturating_mul(grid_len);
        let tiles = &self.cog_tiles[plane.asset_slot];
        let refs = if start < tiles.len() {
            let end = start.saturating_add(grid_len).min(tiles.len());
            tiles[start..end]
                .iter()
                .map(|o| o.as_ref().and_then(|t| t.bands.get(plane.decoded_band_idx)))
                .collect()
        } else {
            vec![None; grid_len]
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
    resolve_grid_with_ortho(engine, cogs, src_bands_1based, req, &Default::default()).await
}

pub(super) async fn resolve_grid_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    src_bands_1based: &[u16],
    req: &ResolveCogGridRequest<'_>,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Option<ResolvedCogGrid>, TilerError> {
    let ResolveCogGridRequest {
        bbox,
        dst_crs,
        w,
        h,
        poly_mask,
        resample,
        return_mask,
    } = *req;
    if cogs.is_empty() {
        return Ok(None);
    }
    let primary = &cogs[0];
    let rpc_ctx = crate::ortho::resolve_cog_rpc(primary, ortho)?;
    let (crs, ifd_idx, dlx, dly, target_rx, target_ry) = select_ifd_for_bbox_with_affine(
        engine,
        primary,
        bbox,
        None,
        dst_crs,
        resample,
        false,
        w,
        h,
        rpc_ctx.as_ref(),
    )?;
    if cogs.len() > 1 && validate_multi_cog_grid(cogs, ifd_idx).is_err() {
        return Ok(None);
    }
    let geom = build_bbox_grid_geom(
        engine,
        &Default::default(),
        primary,
        BboxGridGeomParams {
            crs: &crs,
            ifd_idx,
            bbox,
            dst_affine: None,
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
            ortho,
            rpc_ctx,
        },
    )
    .await?;
    let ifd = &primary.index.ifds[ifd_idx];
    let bound_planes = BoundPlanes::bind(cogs, ifd_idx, src_bands_1based)?;
    let is_single_planar = bound_planes.is_single_planar;
    let planar_bands: Vec<u16> = bound_planes
        .planar_bands
        .iter()
        .map(|b| b.as_u16())
        .collect();
    let multi_slot_bands: Vec<u16> = bound_planes
        .slots
        .iter()
        .map(|s| s.source_band.as_u16())
        .collect();
    let cog_tiles = fetch_bbox_cog_tiles(
        engine,
        cogs,
        ifd_idx,
        (geom.tx0, geom.ty0, geom.tx1, geom.ty1),
        is_single_planar,
        &planar_bands,
        Some(&multi_slot_bands),
        return_mask,
        geom.hole_cols,
    )
    .await?;
    let decode_mask = decode_mask_for_ifd(ifd, return_mask);
    let band_scale_offsets = collect_band_scale_offsets(cogs, Some(src_bands_1based));
    Ok(Some(ResolvedCogGrid {
        primary_id: primary.id,
        ifd_idx,
        decode_mask,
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
        src_bands_1based: src_bands_1based.to_vec(),
        bound_planes,
    }))
}

/// Fetch decoded source blocks for a bbox tile window across single-COG (chunky or planar)
/// or co-registered multi-COG inputs.
#[allow(clippy::too_many_arguments)]
pub(super) async fn fetch_bbox_cog_tiles<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    ifd_idx: usize,
    (tx0, ty0, tx1, ty1): (u32, u32, u32, u32),
    is_single_planar: bool,
    planar_bands: &[u16],
    multi_slot_bands: Option<&[u16]>,
    return_mask: bool,
    hole_cols: Option<(u32, u32)>,
) -> Result<Vec<Vec<Option<Arc<cogzilla_codec::DecodedTile>>>>, TilerError> {
    let window = TileWindow::new(tx0, ty0, tx1, ty1);
    // Only blocks actually fetched count against MAX_BLOCKS_PER_REQUEST; the indices vectors
    // stay full-grid-shaped (hole columns are `None`) so tile lookup is unchanged.
    let grid_len = window.grid_len();
    let ifd = &cogs[0].index.ifds[ifd_idx];
    if cogs.len() == 1 {
        let planes = if is_single_planar {
            planar_bands.len().max(1)
        } else {
            1
        };
        window.check_budget(planes, hole_cols, "")?;
        let bands: &[u16] = if is_single_planar { planar_bands } else { &[0] };
        let mut indices = Vec::with_capacity(grid_len.saturating_mul(bands.len()));
        for &band in bands {
            window.push_plane_indices(ifd, band, hole_cols, &mut indices);
        }
        return Ok(vec![
            fetch_blocks_for_mask_mode(engine, &cogs[0], ifd_idx, &indices, return_mask).await?,
        ]);
    }
    window.check_budget(1, hole_cols, " per asset")?;
    let mut per_cog_indices: Vec<Vec<Option<u32>>> = Vec::with_capacity(cogs.len());
    for (slot, c) in cogs.iter().enumerate() {
        let c_ifd = &c.index.ifds[ifd_idx];
        let plane = multi_slot_bands
            .filter(|_| c_ifd.planar_config == PlanarConfig::Planar)
            .map_or(0, |slots| slots[slot]);
        per_cog_indices.push(window.plane_indices(c_ifd, plane, hole_cols));
    }
    Ok(futures_util::future::try_join_all(
        cogs.iter().zip(per_cog_indices.iter()).map(|(c, indices)| {
            fetch_blocks_for_mask_mode(engine, c, ifd_idx, indices, return_mask)
        }),
    )
    .await?)
}

/// Collect per-band `(scale, offset)` metadata for single-COG or multi-COG bbox reads.
pub(super) fn collect_band_scale_offsets(
    cogs: &[Arc<OpenedCog>],
    src_bands_1based: Option<&[u16]>,
) -> Vec<(f64, f64)> {
    if cogs.len() > 1 {
        cogs.iter()
            .enumerate()
            .map(|(slot, c)| {
                let idx = src_bands_1based.map_or(0, |b| b[slot].saturating_sub(1) as usize);
                (c.index.band_scale_f64(idx), c.index.band_offset_f64(idx))
            })
            .collect()
    } else {
        let primary = &cogs[0];
        let n = primary
            .index
            .scales
            .len()
            .max(primary.index.offsets.len())
            .max(primary.index.scales_f64.len())
            .max(primary.index.offsets_f64.len());
        (0..n)
            .map(|i| {
                (
                    primary.index.band_scale_f64(i),
                    primary.index.band_offset_f64(i),
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
