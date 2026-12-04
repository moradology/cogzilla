//! Resolved COG grid fetching for multi-asset/mosaic bbox workflows.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::ResampleMode;
use cogzilla_raster::DecodeMask;
use cogzilla_tiff::PlanarConfig;
use cogzilla_zonal::PolygonMask;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;
use crate::plan::stack::BoundPlanes;

use super::coord_map::BboxCoordMap;
use crate::exact_f64::{decode_mask_for_ifd, fetch_blocks_for_mask_mode};
use super::geom::{BboxGridGeomParams, build_bbox_grid_geom, select_ifd_for_bbox};
use super::grid::validate_multi_cog_grid;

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
    pub band_scale_offsets: Vec<(f32, f32)>,
    pub is_single_planar: bool,
    pub planar_bands: Vec<u16>,
    pub single_cog: bool,
    pub src_bands_1based: Vec<u16>,
    pub(crate) bound_planes: BoundPlanes,
}

impl ResolvedCogGrid {
    pub fn band_source_refs(
        &self,
        slot: usize,
        nodata_override: Option<f64>,
        apply_unscale: bool,
    ) -> (Vec<Option<&cogzilla_codec::DecodedBand>>, f32, f32) {
        let grid_len = (self.grid_w * self.grid_h) as usize;
        let Some(plane) = self.bound_planes.slot(slot) else {
            return (vec![None; grid_len], 1.0, 0.0);
        };
        let b0 = plane.source_band.as_usize();
        let so = if !apply_unscale {
            (1.0, 0.0)
        } else {
            let so_idx = if self.bound_planes.single_cog { b0 } else { slot };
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
            ortho: &ortho,
            rpc_ctx: None,
        },
    )
    .await?;
    let ifd = &primary.index.ifds[ifd_idx];
    let grid_len = (geom.grid_w * geom.grid_h) as usize;
    let bound_planes = BoundPlanes::bind(cogs, ifd_idx, src_bands_1based)?;
    let is_single_planar = bound_planes.is_single_planar;
    let planar_bands: Vec<u16> = bound_planes.planar_bands.iter().map(|b| b.as_u16()).collect();
    let cog_tiles = if bound_planes.single_cog {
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
            let c_ifd = &c.index.ifds[ifd_idx];
            let b0 = bound_planes.slots[slot].source_band.as_u16();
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
    let decode_mask = decode_mask_for_ifd(ifd, return_mask);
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
        is_single_planar,
        planar_bands,
        single_cog: bound_planes.single_cog,
        src_bands_1based: src_bands_1based.to_vec(),
        bound_planes,
    }))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cogzilla_codec::{AlignedF32Slab, BandData, BlockStats, DecodedBand, DecodedTile};
    use cogzilla_io::{MAX_BLOCKS_PER_REQUEST, MemoryByteStore, OpenedCog};
    use cogzilla_kernel::ResampleMode;
    use cogzilla_proj::CrsModel;
    use cogzilla_raster::{DecodeMask, SampleType};
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec,
        GeoTiffWriteOptions, write_geotiff, write_geotiff_typed_f32_chw_with_options,
    };
    use cogzilla_zonal::PolygonMask;

    use crate::bbox::coord_map::BboxCoordMap;
    use crate::cog::TilerContext;
    use crate::error::TilerError;

    use super::{ResolveCogGridRequest, ResolvedCogGrid, resolve_cog_grid_for_bbox};
    use crate::plan::stack::BoundPlanes;

    fn make_f32_band(w: u32, h: u32, vals: &[f32]) -> DecodedBand {
        assert_eq!(vals.len(), (w * h) as usize);
        let mut slab = AlignedF32Slab::new_uninit(vals.len());
        slab.as_mut_slice().copy_from_slice(vals);
        DecodedBand {
            data: BandData::F32(slab),
            width: w,
            height: h,
            stats: BlockStats {
                all_nodata: false,
                no_nodata: vals.iter().all(|v| v.is_finite()),
                min: vals.iter().copied().fold(f32::INFINITY, f32::min),
                max: vals.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            },
        }
    }

    fn band_first_f32(band: &DecodedBand) -> f32 {
        match &band.data {
            BandData::F32(slab) => slab.as_slice()[0],
            other => panic!("expected BandData::F32, got {other:?}"),
        }
    }

    fn dummy_coord_map() -> BboxCoordMap {
        BboxCoordMap::Separable {
            u_cols: vec![0.0],
            v_rows: vec![0.0],
        }
    }

    fn make_tiled_single_band_cog(
        w: u32,
        h: u32,
        bbox: [f64; 4],
        epsg: u16,
        tile_size: Option<u32>,
        overviews: bool,
        base_val: f32,
    ) -> Vec<u8> {
        let mut raw = Vec::with_capacity((w as usize) * (h as usize) * 4);
        for y in 0..h {
            for x in 0..w {
                let v = base_val + (y * w + x) as f32;
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
        write_geotiff_typed_f32_chw_with_options(
            &raw,
            SampleType::Float32,
            None,
            None,
            |v| v,
            GeoTiffGridSpec {
                width: w,
                height: h,
                bbox,
                epsg,
                return_mask: false,
                options: GeoTiffWriteOptions {
                    tile_size,
                    overviews,
                    ..GeoTiffWriteOptions::default()
                },
            },
        )
        .to_vec()
    }

    fn make_multiband_f32_cog(
        w: u32,
        h: u32,
        bbox: [f64; 4],
        epsg: u16,
        layout: GeoTiffLayout,
        band_constants: &[f32],
        extra_samples: &[u16],
    ) -> Vec<u8> {
        let bands = band_constants.len() as u16;
        let photometric = if bands >= 3 {
            GeoTiffPhotometric::Rgb
        } else {
            GeoTiffPhotometric::MinIsBlack
        };
        let spec = GeoTiffSpec {
            width: w,
            height: h,
            bands,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout,
            photometric,
            extra_samples,
            nodata: None,
            bbox,
            epsg,
        };
        write_geotiff(&spec, |buf| match layout {
            GeoTiffLayout::Chunky => {
                for _y in 0..h {
                    for _x in 0..w {
                        for &v in band_constants {
                            buf.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            }
            GeoTiffLayout::Planar => {
                for &v in band_constants {
                    for _ in 0..(w * h) {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        })
        .to_vec()
    }

    fn with_scales_offsets(cog: &OpenedCog, scales: Vec<f32>, offsets: Vec<f32>) -> Arc<OpenedCog> {
        let mut idx = (*cog.index).clone();
        idx.scales_f64 = scales.iter().map(|&v| v as f64).collect();
        idx.offsets_f64 = offsets.iter().map(|&v| v as f64).collect();
        idx.scales = scales;
        idx.offsets = offsets;
        Arc::new(OpenedCog::from_index(cog.id, cog.uri.clone(), idx))
    }

    fn base_req<'a>(bbox: [f64; 4], dst_crs: &'a CrsModel, w: usize, h: usize) -> ResolveCogGridRequest<'a> {
        ResolveCogGridRequest {
            bbox,
            dst_crs,
            w,
            h,
            poly_mask: None,
            resample: ResampleMode::Nearest,
            return_mask: false,
        }
    }

    #[test]
    fn band_source_refs_single_chunky_selects_band_and_unscale() {
        let t0 = Arc::new(DecodedTile {
            bands: vec![
                make_f32_band(2, 2, &[1.0; 4]),
                make_f32_band(2, 2, &[2.0; 4]),
            ],
        });
        let grid = ResolvedCogGrid {
            primary_id: 1,
            ifd_idx: 0,
            decode_mask: DecodeMask::Apply,
            ifd_width: 4,
            ifd_height: 2,
            ifd_tile_width: 2,
            ifd_tile_height: 2,
            tx0: 0,
            ty0: 0,
            grid_w: 2,
            grid_h: 1,
            coord_map: dummy_coord_map(),
            widen_kernel: false,
            cog_tiles: vec![vec![Some(t0), None]],
            band_scale_offsets: vec![(2.0, 10.0)], // only band 0 has explicit scale/offset
            is_single_planar: false,
            planar_bands: vec![],
            single_cog: true,
            src_bands_1based: vec![1, 2, 3],
            bound_planes: BoundPlanes {
                slots: [1u16, 2, 3]
                    .into_iter()
                    .map(|b1| crate::plan::stack::PlaneSource {
                        asset_slot: 0,
                        source_band: crate::plan::stack::Band0::from_1based(b1, 3).unwrap(),
                        tile_plane_offset: 0,
                        decoded_band_idx: (b1 - 1) as usize,
                    })
                    .collect(),
                planar_bands: vec![],
                is_single_planar: false,
                single_cog: true,
            },
        };

        // Slot 0 -> band 1 (b0=0), apply_unscale=false ignores band_scale_offsets
        let (refs0_raw, s, o) = grid.band_source_refs(0, Some(-9999.0), false);
        assert_eq!((s, o), (1.0, 0.0));
        assert_eq!(refs0_raw.len(), 2);
        assert_eq!(band_first_f32(refs0_raw[0].unwrap()), 1.0);
        assert!(refs0_raw[1].is_none());

        // Slot 0 -> band 1 (b0=0), apply_unscale=true uses band_scale_offsets[0]
        let (refs0_scaled, s, o) = grid.band_source_refs(0, None, true);
        assert_eq!((s, o), (2.0, 10.0));
        assert_eq!(band_first_f32(refs0_scaled[0].unwrap()), 1.0);

        // Slot 1 -> band 2 (b0=1), beyond band_scale_offsets -> falls back to (1.0, 0.0)
        let (refs1, s, o) = grid.band_source_refs(1, None, true);
        assert_eq!((s, o), (1.0, 0.0));
        assert_eq!(band_first_f32(refs1[0].unwrap()), 2.0);
        assert!(refs1[1].is_none());

        // Slot 2 -> band 3 (b0=2), out of tile.bands range -> all None
        let (refs2, s, o) = grid.band_source_refs(2, None, true);
        assert_eq!((s, o), (1.0, 0.0));
        assert_eq!(refs2.len(), 2);
        assert!(refs2.iter().all(|b| b.is_none()));
    }

    #[test]
    fn band_source_refs_single_planar_slices_planes_handles_missing_and_truncation() {
        let p2_t0 = Arc::new(DecodedTile {
            bands: vec![make_f32_band(2, 2, &[30.0; 4])],
        });
        let p2_t1 = Arc::new(DecodedTile {
            bands: vec![make_f32_band(2, 2, &[31.0; 4])],
        });
        let p0_t0 = Arc::new(DecodedTile {
            bands: vec![make_f32_band(2, 2, &[10.0; 4])],
        });
        // Intentionally truncate second plane to 1 tile (instead of grid_len=2) to exercise `.min(len)`
        let grid = ResolvedCogGrid {
            primary_id: 2,
            ifd_idx: 0,
            decode_mask: DecodeMask::Apply,
            ifd_width: 4,
            ifd_height: 2,
            ifd_tile_width: 2,
            ifd_tile_height: 2,
            tx0: 0,
            ty0: 0,
            grid_w: 2,
            grid_h: 1,
            coord_map: dummy_coord_map(),
            widen_kernel: false,
            cog_tiles: vec![vec![Some(p2_t0), Some(p2_t1), Some(p0_t0)]],
            band_scale_offsets: vec![(1.5, 1.0), (2.5, 2.0), (3.5, 3.0)],
            is_single_planar: true,
            planar_bands: vec![2, 0], // band 3 at pos 0, band 1 at pos 1; band 2 absent
            single_cog: true,
            src_bands_1based: vec![3, 1, 2, 3],
            bound_planes: BoundPlanes {
                slots: vec![
                    crate::plan::stack::PlaneSource {
                        asset_slot: 0,
                        source_band: crate::plan::stack::Band0::from_1based(3, 3).unwrap(),
                        tile_plane_offset: 0,
                        decoded_band_idx: 0,
                    },
                    crate::plan::stack::PlaneSource {
                        asset_slot: 0,
                        source_band: crate::plan::stack::Band0::from_1based(1, 3).unwrap(),
                        tile_plane_offset: 1,
                        decoded_band_idx: 0,
                    },
                    crate::plan::stack::PlaneSource {
                        asset_slot: 0,
                        source_band: crate::plan::stack::Band0::from_1based(2, 3).unwrap(),
                        tile_plane_offset: usize::MAX,
                        decoded_band_idx: 0,
                    },
                    crate::plan::stack::PlaneSource {
                        asset_slot: 0,
                        source_band: crate::plan::stack::Band0::from_1based(3, 3).unwrap(),
                        tile_plane_offset: 0,
                        decoded_band_idx: 0,
                    },
                ],
                planar_bands: vec![
                    crate::plan::stack::Band0::from_1based(3, 3).unwrap(),
                    crate::plan::stack::Band0::from_1based(1, 3).unwrap(),
                ],
                is_single_planar: true,
                single_cog: true,
            },
        };

        // Slot 0 -> band 3 (b0=2, pos=0) -> tiles 0..2, scale_offsets[2]
        let (refs0, s0, o0) = grid.band_source_refs(0, None, true);
        assert_eq!((s0, o0), (3.5, 3.0));
        assert_eq!(refs0.len(), 2);
        assert_eq!(band_first_f32(refs0[0].unwrap()), 30.0);
        assert_eq!(band_first_f32(refs0[1].unwrap()), 31.0);

        // Slot 1 -> band 1 (b0=0, pos=1) -> truncated slice of len 1, scale_offsets[0]
        let (refs1, s1, o1) = grid.band_source_refs(1, None, true);
        assert_eq!((s1, o1), (1.5, 1.0));
        assert_eq!(refs1.len(), 1);
        assert_eq!(band_first_f32(refs1[0].unwrap()), 10.0);

        // Slot 2 -> band 2 (b0=1, not in planar_bands) -> vec![None; grid_len]
        let (refs2, s2, o2) = grid.band_source_refs(2, None, true);
        assert_eq!((s2, o2), (2.5, 2.0));
        assert_eq!(refs2.len(), 2);
        assert!(refs2.iter().all(|b| b.is_none()));

        // Slot 3 -> duplicate band 3 shares pos=0
        let (refs3, s3, o3) = grid.band_source_refs(3, None, false);
        assert_eq!((s3, o3), (1.0, 0.0));
        assert_eq!(refs3.len(), 2);
        assert_eq!(band_first_f32(refs3[0].unwrap()), 30.0);
    }

    #[test]
    fn band_source_refs_multi_cog_extracts_chunky_and_single_plane_and_slot_scale() {
        // Slot 0: chunky 2-band COG requesting band 2 -> extract_idx = 1
        let chunky_t0 = Arc::new(DecodedTile {
            bands: vec![
                make_f32_band(2, 2, &[11.0; 4]),
                make_f32_band(2, 2, &[22.0; 4]),
            ],
        });
        // Slot 1: planar single-band decoded tile while src_bands_1based[1] = 2 -> extract_idx falls back to 0
        let planar_t0 = Arc::new(DecodedTile {
            bands: vec![make_f32_band(2, 2, &[44.0; 4])],
        });
        let grid = ResolvedCogGrid {
            primary_id: 10,
            ifd_idx: 0,
            decode_mask: DecodeMask::Apply,
            ifd_width: 4,
            ifd_height: 2,
            ifd_tile_width: 2,
            ifd_tile_height: 2,
            tx0: 0,
            ty0: 0,
            grid_w: 2,
            grid_h: 1,
            coord_map: dummy_coord_map(),
            widen_kernel: false,
            cog_tiles: vec![vec![Some(chunky_t0), None], vec![None, Some(planar_t0)]],
            band_scale_offsets: vec![(0.5, -5.0)], // only slot 0 present; slot 1 falls back
            is_single_planar: false,
            planar_bands: vec![],
            single_cog: false,
            src_bands_1based: vec![2, 2],
            bound_planes: BoundPlanes {
                slots: vec![
                    crate::plan::stack::PlaneSource {
                        asset_slot: 0,
                        source_band: crate::plan::stack::Band0::from_1based(2, 2).unwrap(),
                        tile_plane_offset: 0,
                        decoded_band_idx: 1,
                    },
                    crate::plan::stack::PlaneSource {
                        asset_slot: 1,
                        source_band: crate::plan::stack::Band0::from_1based(2, 2).unwrap(),
                        tile_plane_offset: 0,
                        decoded_band_idx: 0,
                    },
                ],
                planar_bands: vec![],
                is_single_planar: false,
                single_cog: false,
            },
        };

        // Slot 0 uses scale_offsets[slot=0] (not b0=1) and extracts band index 1
        let (refs0, s0, o0) = grid.band_source_refs(0, None, true);
        assert_eq!((s0, o0), (0.5, -5.0));
        assert_eq!(refs0.len(), 2);
        assert_eq!(band_first_f32(refs0[0].unwrap()), 22.0);
        assert!(refs0[1].is_none());

        // Slot 1 falls back to (1.0, 0.0) and extract_idx = 0 because tile has only 1 band
        let (refs1, s1, o1) = grid.band_source_refs(1, None, true);
        assert_eq!((s1, o1), (1.0, 0.0));
        assert_eq!(refs1.len(), 2);
        assert!(refs1[0].is_none());
        assert_eq!(band_first_f32(refs1[1].unwrap()), 44.0);
    }

    #[tokio::test]
    async fn resolve_empty_cogs_returns_none() {
        let ctx = TilerContext::new(MemoryByteStore::new(), 1024 * 1024);
        let req = base_req([0.0, 0.0, 10.0, 10.0], &CrsModel::Geographic, 16, 16);
        let res = resolve_cog_grid_for_bbox(&ctx, &[], &[1], &req)
            .await
            .expect("empty cogs should return Ok(None)");
        assert!(res.is_none());
    }

    #[tokio::test]
    async fn resolve_single_tiled_cog_overview_subbbox_aspect_and_resample() {
        let bytes = make_tiled_single_band_cog(
            64,
            64,
            [0.0, 0.0, 64.0, 64.0],
            4326,
            Some(16),
            true,
            100.0,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://ov64.tif", bytes);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog("mem://ov64.tif").await.expect("open COG");
        assert!(cog.index.ifds.len() >= 2, "expected overview IFDs");

        // 1. Full resolution request -> IFD 0, 4x4 grid of 16x16 tiles
        let full_req = base_req([0.0, 0.0, 64.0, 64.0], &CrsModel::Geographic, 64, 64);
        let grid = resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&cog), &[1], &full_req)
            .await
            .expect("full res resolve")
            .expect("Some(grid)");
        assert_eq!(grid.primary_id, cog.id);
        assert_eq!(grid.ifd_idx, 0);
        assert_eq!(grid.decode_mask, DecodeMask::Apply);
        assert_eq!((grid.ifd_width, grid.ifd_height), (64, 64));
        assert_eq!((grid.ifd_tile_width, grid.ifd_tile_height), (16, 16));
        assert_eq!((grid.tx0, grid.ty0, grid.grid_w, grid.grid_h), (0, 0, 4, 4));
        assert!(grid.single_cog);
        assert!(!grid.is_single_planar);
        assert!(grid.planar_bands.is_empty());
        assert_eq!(grid.src_bands_1based, vec![1]);
        assert_eq!(grid.cog_tiles.len(), 1);
        assert_eq!(grid.cog_tiles[0].len(), 16);
        let (refs, s, o) = grid.band_source_refs(0, None, true);
        assert_eq!((s, o), (1.0, 0.0));
        assert_eq!(refs.len(), 16);
        assert!(refs.iter().all(|b| b.is_some()));
        assert_eq!(band_first_f32(refs[0].unwrap()), 100.0);

        // 2. Sub-bbox inside a single corner tile -> shrinks (tx0, ty0, grid_w, grid_h)
        let sub_req = base_req([2.0, 50.0, 12.0, 62.0], &CrsModel::Geographic, 10, 12);
        let sub_grid =
            resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&cog), &[1], &sub_req)
                .await
                .expect("sub bbox resolve")
                .expect("Some(sub_grid)");
        assert_eq!(sub_grid.ifd_idx, 0);
        assert_eq!((sub_grid.tx0, sub_grid.ty0), (0, 0));
        assert_eq!((sub_grid.grid_w, sub_grid.grid_h), (1, 1));
        assert_eq!(sub_grid.cog_tiles[0].len(), 1);

        // 3. Coarse request -> selects an overview IFD (> 0)
        let coarse_req = ResolveCogGridRequest {
            bbox: [0.0, 0.0, 64.0, 64.0],
            dst_crs: &CrsModel::Geographic,
            w: 16,
            h: 16,
            poly_mask: None,
            resample: ResampleMode::Bilinear,
            return_mask: false,
        };
        let ov_grid =
            resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&cog), &[1], &coarse_req)
                .await
                .expect("coarse resolve")
                .expect("Some(ov_grid)");
        assert!(ov_grid.ifd_idx > 0, "expected overview IFD");
        assert!(ov_grid.ifd_width < 64 && ov_grid.ifd_height < 64);

        // 4. Non-square aspect ratio (wide and tall)
        let wide_req = base_req([0.0, 0.0, 64.0, 64.0], &CrsModel::Geographic, 64, 16);
        let wide_grid =
            resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&cog), &[1], &wide_req)
                .await
                .expect("wide resolve")
                .expect("Some(wide_grid)");
        match &wide_grid.coord_map {
            BboxCoordMap::Separable { u_cols, v_rows } => {
                assert_eq!((u_cols.len(), v_rows.len()), (64, 16));
            }
            other => panic!("expected Separable coord_map, got {other:?}"),
        }

        let tall_req = base_req([0.0, 0.0, 64.0, 64.0], &CrsModel::Geographic, 16, 64);
        let tall_grid =
            resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&cog), &[1], &tall_req)
                .await
                .expect("tall resolve")
                .expect("Some(tall_grid)");
        match &tall_grid.coord_map {
            BboxCoordMap::Separable { u_cols, v_rows } => {
                assert_eq!((u_cols.len(), v_rows.len()), (16, 64));
            }
            other => panic!("expected Separable coord_map, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn resolve_reprojected_crs_and_polygon_mask() {
        let bytes = make_tiled_single_band_cog(
            64,
            64,
            [0.0, 0.0, 64.0, 64.0],
            4326,
            Some(16),
            false,
            5.0,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://reproj.tif", bytes);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog("mem://reproj.tif").await.expect("open COG");

        // 1. EPSG:3857 destination CRS
        let (mx0, my0) = CrsModel::Epsg3857.from_lonlat_deg(10.0, 10.0);
        let (mx1, my1) = CrsModel::Epsg3857.from_lonlat_deg(25.0, 25.0);
        let req_3857 = ResolveCogGridRequest {
            bbox: [mx0, my0, mx1, my1],
            dst_crs: &CrsModel::Epsg3857,
            w: 16,
            h: 16,
            poly_mask: None,
            resample: ResampleMode::Cubic,
            return_mask: false,
        };
        let g3857 = resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&cog), &[1], &req_3857)
            .await
            .expect("3857 resolve")
            .expect("Some(g3857)");
        assert!(g3857.grid_w >= 1 && g3857.grid_h >= 1);
        assert_eq!(g3857.cog_tiles[0].len(), (g3857.grid_w * g3857.grid_h) as usize);

        // 2. Non-separable projected CRS (UTM 31N)
        let utm31n = CrsModel::from_epsg(32631).expect("UTM 31N");
        let (ux0, uy0) = utm31n.from_lonlat_deg(1.0, 10.0);
        let (ux1, uy1) = utm31n.from_lonlat_deg(5.0, 14.0);
        let req_utm = base_req([ux0, uy0, ux1, uy1], &utm31n, 16, 16);
        let gutm = resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&cog), &[1], &req_utm)
            .await
            .expect("UTM resolve")
            .expect("Some(gutm)");
        assert!(matches!(
            gutm.coord_map,
            BboxCoordMap::Grid2D { .. } | BboxCoordMap::Exact2D { .. }
        ));
        assert!(gutm.grid_w >= 1 && gutm.grid_h >= 1);

        // 3. PolygonMask restricts tile grid inside full bbox
        let (poly, _) = PolygonMask::from_geojson(&serde_json::json!({
            "type": "Polygon",
            "coordinates": [[[2.0, 50.0], [12.0, 50.0], [12.0, 62.0], [2.0, 62.0], [2.0, 50.0]]]
        }))
        .expect("valid polygon");
        let req_poly = ResolveCogGridRequest {
            bbox: [0.0, 0.0, 64.0, 64.0],
            dst_crs: &CrsModel::Geographic,
            w: 64,
            h: 64,
            poly_mask: Some(&poly),
            resample: ResampleMode::Nearest,
            return_mask: false,
        };
        let gpoly = resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&cog), &[1], &req_poly)
            .await
            .expect("poly resolve")
            .expect("Some(gpoly)");
        assert!(matches!(
            gpoly.coord_map,
            BboxCoordMap::SeparableMasked { .. }
        ));
        // Pixel (7, 7) -> lon=7.5, lat=56.5 (inside [2..12, 50..62]); pixel (50, 50) -> outside
        let (u_in, v_in) = gpoly.coord_map.uv(7, 7, 64, 64);
        let (u_out, v_out) = gpoly.coord_map.uv(50, 50, 64, 64);
        assert!(u_in.is_finite() && v_in.is_finite(), "inside polygon should be finite");
        assert!(u_out.is_nan() && v_out.is_nan(), "outside polygon should be NaN");
    }

    #[tokio::test]
    async fn resolve_single_planar_cog_deduplicates_bands_and_fetches_planes() {
        let bytes = make_multiband_f32_cog(
            16,
            16,
            [0.0, 0.0, 16.0, 16.0],
            4326,
            GeoTiffLayout::Planar,
            &[10.0, 20.0, 30.0],
            &[],
        );
        let store = MemoryByteStore::new();
        store.insert("mem://planar3.tif", bytes);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog("mem://planar3.tif").await.expect("open planar");
        let cog = with_scales_offsets(&cog, vec![2.0, 4.0], vec![100.0]);

        let req = base_req([0.0, 0.0, 16.0, 16.0], &CrsModel::Geographic, 16, 16);
        let grid =
            resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&cog), &[3, 1, 3], &req)
                .await
                .expect("planar resolve")
                .expect("Some(grid)");

        assert!(grid.single_cog);
        assert!(grid.is_single_planar);
        // Deduplicated in first-seen order: band 3 -> b0=2, band 1 -> b0=0
        assert_eq!(grid.planar_bands, vec![2, 0]);
        assert_eq!(grid.src_bands_1based, vec![3, 1, 3]);
        assert_eq!(grid.band_scale_offsets, vec![(2.0, 100.0), (4.0, 0.0)]);
        let grid_len = (grid.grid_w * grid.grid_h) as usize;
        assert_eq!(grid.cog_tiles.len(), 1);
        assert_eq!(grid.cog_tiles[0].len(), 2 * grid_len);

        // Slot 0 -> band 3 (30.0), beyond band_scale_offsets len 2 -> fallback (1.0, 0.0)
        let (r0, s0, o0) = grid.band_source_refs(0, None, true);
        assert_eq!((s0, o0), (1.0, 0.0));
        assert_eq!(band_first_f32(r0[0].unwrap()), 30.0);

        // Slot 1 -> band 1 (10.0), scale/offset = (2.0, 100.0)
        let (r1, s1, o1) = grid.band_source_refs(1, None, true);
        assert_eq!((s1, o1), (2.0, 100.0));
        assert_eq!(band_first_f32(r1[0].unwrap()), 10.0);

        // Slot 2 -> duplicate band 3 (30.0)
        let (r2, s2, o2) = grid.band_source_refs(2, None, false);
        assert_eq!((s2, o2), (1.0, 0.0));
        assert_eq!(band_first_f32(r2[0].unwrap()), 30.0);
    }

    #[tokio::test]
    async fn resolve_multi_cog_aligned_chunky_and_planar_with_scales() {
        let bytes_a = make_multiband_f32_cog(
            16,
            16,
            [0.0, 0.0, 16.0, 16.0],
            4326,
            GeoTiffLayout::Chunky,
            &[11.0, 22.0],
            &[],
        );
        let bytes_b = make_multiband_f32_cog(
            16,
            16,
            [0.0, 0.0, 16.0, 16.0],
            4326,
            GeoTiffLayout::Planar,
            &[33.0, 44.0],
            &[],
        );
        let store = MemoryByteStore::new();
        store.insert("mem://mc_a.tif", bytes_a);
        store.insert("mem://mc_b.tif", bytes_b);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog_a = with_scales_offsets(
            &ctx.open_cog("mem://mc_a.tif").await.expect("open A"),
            vec![1.0, 2.5],
            vec![0.0, -10.0],
        );
        let cog_b = with_scales_offsets(
            &ctx.open_cog("mem://mc_b.tif").await.expect("open B"),
            vec![5.0], // no scale for band 2 -> falls back to 1.0
            vec![0.0, 7.0],
        );

        let req = base_req([0.0, 0.0, 16.0, 16.0], &CrsModel::Geographic, 16, 16);
        let grid = resolve_cog_grid_for_bbox(&ctx, &[cog_a.clone(), cog_b], &[2, 2], &req)
            .await
            .expect("multi-cog resolve")
            .expect("Some(grid)");

        assert_eq!(grid.primary_id, cog_a.id);
        assert!(!grid.single_cog);
        assert!(!grid.is_single_planar);
        assert!(grid.planar_bands.is_empty());
        assert_eq!(grid.cog_tiles.len(), 2);
        assert_eq!(grid.band_scale_offsets, vec![(2.5, -10.0), (1.0, 7.0)]);

        let (ra, sa, oa) = grid.band_source_refs(0, None, true);
        assert_eq!((sa, oa), (2.5, -10.0));
        assert_eq!(band_first_f32(ra[0].unwrap()), 22.0);

        let (rb, sb, ob) = grid.band_source_refs(1, None, true);
        assert_eq!((sb, ob), (1.0, 7.0));
        assert_eq!(band_first_f32(rb[0].unwrap()), 44.0);
    }

    #[tokio::test]
    async fn resolve_multi_cog_misaligned_returns_none() {
        let base = make_tiled_single_band_cog(16, 16, [0.0, 0.0, 16.0, 16.0], 4326, None, false, 1.0);
        let diff_size =
            make_tiled_single_band_cog(8, 8, [0.0, 0.0, 16.0, 16.0], 4326, None, false, 1.0);
        let diff_bbox =
            make_tiled_single_band_cog(16, 16, [1.0, 0.0, 17.0, 16.0], 4326, None, false, 1.0);
        let diff_crs = make_tiled_single_band_cog(
            16,
            16,
            [0.0, 0.0, 1000.0, 1000.0],
            3857,
            None,
            false,
            1.0,
        );

        let store = MemoryByteStore::new();
        store.insert("mem://base.tif", base);
        store.insert("mem://diff_size.tif", diff_size);
        store.insert("mem://diff_bbox.tif", diff_bbox);
        store.insert("mem://diff_crs.tif", diff_crs);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);

        let c_base = ctx.open_cog("mem://base.tif").await.unwrap();
        let c_size = ctx.open_cog("mem://diff_size.tif").await.unwrap();
        let c_bbox = ctx.open_cog("mem://diff_bbox.tif").await.unwrap();
        let c_crs = ctx.open_cog("mem://diff_crs.tif").await.unwrap();
        let req = base_req([0.0, 0.0, 16.0, 16.0], &CrsModel::Geographic, 16, 16);

        for other in [c_size, c_bbox, c_crs] {
            let res = resolve_cog_grid_for_bbox(&ctx, &[c_base.clone(), other], &[1, 1], &req)
                .await
                .expect("misaligned multi-cog returns Ok(None)");
            assert!(res.is_none());
        }
    }

    #[tokio::test]
    async fn resolve_gpu_ifd_idx_sets_alpha_flag_only_when_not_returning_mask() {
        let alpha_bytes = make_multiband_f32_cog(
            16,
            16,
            [0.0, 0.0, 16.0, 16.0],
            4326,
            GeoTiffLayout::Chunky,
            &[42.0, 1.0],
            &[2], // unassociated alpha
        );
        let plain_bytes = make_multiband_f32_cog(
            16,
            16,
            [0.0, 0.0, 16.0, 16.0],
            4326,
            GeoTiffLayout::Chunky,
            &[42.0],
            &[],
        );
        let store = MemoryByteStore::new();
        store.insert("mem://alpha.tif", alpha_bytes);
        store.insert("mem://plain.tif", plain_bytes);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let c_alpha = ctx.open_cog("mem://alpha.tif").await.unwrap();
        let c_plain = ctx.open_cog("mem://plain.tif").await.unwrap();

        let req_no_mask = base_req([0.0, 0.0, 16.0, 16.0], &CrsModel::Geographic, 16, 16);
        let req_with_mask = ResolveCogGridRequest {
            return_mask: true,
            ..req_no_mask
        };

        let g_alpha_nomask =
            resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&c_alpha), &[1], &req_no_mask)
                .await
                .unwrap()
                .unwrap();
        assert_eq!(g_alpha_nomask.ifd_idx, 0);
        assert_eq!(g_alpha_nomask.decode_mask, DecodeMask::Bypass);

        let g_alpha_mask =
            resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&c_alpha), &[1], &req_with_mask)
                .await
                .unwrap()
                .unwrap();
        assert_eq!(g_alpha_mask.ifd_idx, 0);
        assert_eq!(g_alpha_mask.decode_mask, DecodeMask::Apply);

        let g_plain_nomask =
            resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&c_plain), &[1], &req_no_mask)
                .await
                .unwrap()
                .unwrap();
        assert_eq!(g_plain_nomask.ifd_idx, 0);
        assert_eq!(g_plain_nomask.decode_mask, DecodeMask::Apply);
    }

    #[tokio::test]
    async fn resolve_band_out_of_range_errors_for_single_and_multi_cog() {
        let bytes = make_multiband_f32_cog(
            16,
            16,
            [0.0, 0.0, 16.0, 16.0],
            4326,
            GeoTiffLayout::Chunky,
            &[1.0, 2.0],
            &[],
        );
        let store = MemoryByteStore::new();
        store.insert("mem://b2_a.tif", bytes.clone());
        store.insert("mem://b2_b.tif", bytes);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog_a = ctx.open_cog("mem://b2_a.tif").await.unwrap();
        let cog_b = ctx.open_cog("mem://b2_b.tif").await.unwrap();
        let req = base_req([0.0, 0.0, 16.0, 16.0], &CrsModel::Geographic, 16, 16);

        // Single COG: band 0 and band 3 (dataset has 2 bands)
        for bad_band in [0u16, 3u16] {
            let err = resolve_cog_grid_for_bbox(
                &ctx,
                std::slice::from_ref(&cog_a),
                &[bad_band],
                &req,
            )
            .await
            .unwrap_err();
            match err {
                TilerError::BadRequest(msg) => assert!(msg.contains("out of range"), "{msg}"),
                other => panic!("expected BadRequest, got {other:?}"),
            }
        }

        // Multi-COG: second COG has invalid band 0 or 3
        for bad_band in [0u16, 3u16] {
            let err = resolve_cog_grid_for_bbox(
                &ctx,
                &[cog_a.clone(), cog_b.clone()],
                &[1, bad_band],
                &req,
            )
            .await
            .unwrap_err();
            match err {
                TilerError::BadRequest(msg) => assert!(msg.contains("out of range"), "{msg}"),
                other => panic!("expected BadRequest, got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn resolve_exceeding_max_blocks_per_request_errors_single_planar_and_multi() {
        // 384x384 with 16x16 tiles -> 24x24 = 576 tiles > MAX_BLOCKS_PER_REQUEST (512)
        const { assert!(24 * 24 > MAX_BLOCKS_PER_REQUEST) };
        let big_bytes = make_tiled_single_band_cog(
            384,
            384,
            [0.0, 0.0, 384.0, 384.0],
            4326,
            Some(16),
            false,
            0.0,
        );
        let store = MemoryByteStore::new();
        store.insert("mem://big_a.tif", big_bytes.clone());
        store.insert("mem://big_b.tif", big_bytes);
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let big_a = ctx.open_cog("mem://big_a.tif").await.unwrap();
        let big_b = ctx.open_cog("mem://big_b.tif").await.unwrap();
        let req = base_req([0.0, 0.0, 384.0, 384.0], &CrsModel::Geographic, 384, 384);

        // Single chunky COG exceeding limit
        let err_single =
            resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&big_a), &[1], &req)
                .await
                .unwrap_err();
        match err_single {
            TilerError::BadRequest(msg) => assert!(msg.contains("exceeding limit"), "{msg}"),
            other => panic!("expected BadRequest, got {other:?}"),
        }

        // Multi-COG exceeding limit per asset
        let err_multi =
            resolve_cog_grid_for_bbox(&ctx, &[big_a.clone(), big_b], &[1, 1], &req)
                .await
                .unwrap_err();
        match err_multi {
            TilerError::BadRequest(msg) => {
                assert!(msg.contains("exceeding limit"), "{msg}");
                assert!(msg.contains("per asset"), "{msg}");
            }
            other => panic!("expected BadRequest, got {other:?}"),
        }

        // Single planar COG where grid_len (16x16 = 256) <= 512, but 3 planar bands = 768 > 512
        let mut idx = (*big_a.index).clone();
        let mut ifds = (*idx.ifds).to_vec();
        ifds[0].width = 256;
        ifds[0].height = 256;
        ifds[0].tiles_across = 16;
        ifds[0].tiles_down = 16;
        ifds[0].samples_per_pixel = 3;
        ifds[0].planar_config = cogzilla_tiff::PlanarConfig::Planar;
        idx.ifds = ifds.into();
        let planar_over = Arc::new(OpenedCog::from_index(999_001, "mem://planar_over.tif", idx));
        let req_256 = base_req([0.0, 128.0, 256.0, 384.0], &CrsModel::Geographic, 256, 256);
        let err_planar = resolve_cog_grid_for_bbox(
            &ctx,
            std::slice::from_ref(&planar_over),
            &[1, 2, 3],
            &req_256,
        )
        .await
        .unwrap_err();
        match err_planar {
            TilerError::BadRequest(msg) => assert!(msg.contains("exceeding limit"), "{msg}"),
            other => panic!("expected BadRequest, got {other:?}"),
        }
    }
}
