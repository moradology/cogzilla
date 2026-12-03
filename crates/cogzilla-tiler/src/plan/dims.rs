//! Unscale folding, native-resolution bbox dimension calculation, and CRS-aware resampling resolution.

use cogzilla_kernel::ResampleMode;

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::geo::{native_bbox_dims_in_crs, native_bbox_dims_in_crs_f64};
use crate::ortho::OrthoOptions;
use crate::output::select::StacAssetLike;
use crate::plan::RenderStyle;

/// Compute aspect-preserving `(width, height)` pixel dimensions for `bbox`, with the longest
/// side set to `max_size` clamped to `1..=4096` (and degenerate bboxes returning a square).
pub fn aspect_preserving_dims(bbox: [f64; 4], max_size: u32) -> (u32, u32) {
    let dx = (bbox[2] - bbox[0]).abs();
    let dy = (bbox[3] - bbox[1]).abs();
    let max_s = max_size.clamp(1, 4096) as f64;
    if dx <= 0.0 || dy <= 0.0 {
        return (max_size.clamp(1, 4096), max_size.clamp(1, 4096));
    }
    if dx >= dy {
        (max_s as u32, ((max_s * dy / dx).round() as u32).max(1))
    } else {
        (((max_s * dx / dy).round() as u32).max(1), max_s as u32)
    }
}

/// Fold GDAL `scale`/`offset` into rescale bounds when unscaling is enabled (zero per-pixel cost!).
#[cfg(feature = "server-compat")]
#[doc(hidden)]
pub fn apply_unscale_cogs<A: StacAssetLike>(
    bands: &mut RenderStyle,
    cogs: &[A],
    slot_bands: Option<&[u16]>,
) {
    apply_unscale_cogs_inner(bands, cogs, slot_bands);
}

#[cfg(not(feature = "server-compat"))]
#[allow(dead_code)]
pub(crate) fn apply_unscale_cogs<A: StacAssetLike>(
    bands: &mut RenderStyle,
    cogs: &[A],
    slot_bands: Option<&[u16]>,
) {
    apply_unscale_cogs_inner(bands, cogs, slot_bands);
}

fn apply_unscale_cogs_inner<A: StacAssetLike>(
    bands: &mut RenderStyle,
    cogs: &[A],
    slot_bands: Option<&[u16]>,
) {
    if cogs.is_empty() {
        return;
    }
    bands.fold_unscale(|b1| {
        let i = b1.saturating_sub(1) as usize;
        if let Some(sb) = slot_bands {
            let slot = i.min(cogs.len() - 1);
            let band = sb
                .get(slot)
                .map_or(0, |b| usize::from(b.saturating_sub(1)));
            cogs[slot].asset_scale_offset(band)
        } else if cogs.len() > 1 {
            cogs[i.min(cogs.len() - 1)].asset_scale_offset(0)
        } else {
            cogs[0].asset_scale_offset(i)
        }
    });
}

/// Compute native-resolution `(width, height)` for `dst_bbox` capped at `max_dim`,
/// matching TiTiler / GDAL `WarpedVRT` without upsampling past native pixel resolution.
fn capped_native_bbox_dims<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cog: &cogzilla_io::OpenedCog,
    dst_crs: &cogzilla_proj::CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
    max_dim: u32,
) -> (u32, u32) {
    let cap = max_dim.clamp(1, 4096);
    let Ok(crs) = tiler.get_or_build_crs(cog) else {
        return aspect_preserving_dims(dst_bbox, cap);
    };
    let (nat_w, nat_h) =
        native_bbox_dims_in_crs(cog.index.full_res(), &crs, dst_crs, wgs_bbox, dst_bbox);
    if nat_w.max(nat_h) <= cap {
        (nat_w.max(1), nat_h.max(1))
    } else if nat_w >= nat_h {
        let h = ((nat_h as f64 / nat_w as f64) * cap as f64)
            .ceil()
            .clamp(1.0, cap as f64) as u32;
        (cap, h)
    } else {
        let w = ((nat_w as f64 / nat_h as f64) * cap as f64)
            .ceil()
            .clamp(1.0, cap as f64) as u32;
        (w, cap)
    }
}

/// Resolve output `(width, height)` for a target `dst_bbox` in `dst_crs` capped at `max_dim`,
/// applying optional `q_w` / `q_h` overrides and RPC orthorectification options (`ortho`).
#[allow(clippy::too_many_arguments)]
pub fn resolve_bbox_query_dims_with_ortho<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cog: &cogzilla_io::OpenedCog,
    dst_crs: &cogzilla_proj::CrsModel,
    wgs_bbox: [f64; 4],
    dst_bbox: [f64; 4],
    max_dim: u32,
    q_w: Option<u32>,
    q_h: Option<u32>,
    ortho: &OrthoOptions,
) -> (u32, u32) {
    if let Ok(Some(resolved)) = crate::ortho::resolve_cog_rpc(cog, ortho) {
        let cap = max_dim.clamp(1, 4096);
        let (rx0, ry0) = resolved.model.nominal_deg_per_px();
        let [w, s, mut e, n] = wgs_bbox;
        if e < w {
            e += 360.0;
        }
        let nat_w_f = ((e - w).abs() / rx0.max(1e-12)).max(1.0);
        let nat_h_f = ((n - s).abs() / ry0.max(1e-12)).max(1.0);
        return match (q_w, q_h) {
            (Some(w), Some(h)) => (w.clamp(1, 4096), h.clamp(1, 4096)),
            (None, None) => {
                let max_d = nat_w_f.max(nat_h_f);
                if max_d <= cap as f64 {
                    (
                        nat_w_f.round().clamp(1.0, cap as f64) as u32,
                        nat_h_f.round().clamp(1.0, cap as f64) as u32,
                    )
                } else if nat_w_f >= nat_h_f {
                    (
                        cap,
                        ((nat_h_f / nat_w_f) * cap as f64)
                            .ceil()
                            .clamp(1.0, cap as f64) as u32,
                    )
                } else {
                    (
                        ((nat_w_f / nat_h_f) * cap as f64)
                            .ceil()
                            .clamp(1.0, cap as f64) as u32,
                        cap,
                    )
                }
            }
            _ => resolve_query_dims_f64(nat_w_f, nat_h_f, q_w, q_h),
        };
    }
    match (q_w, q_h) {
        (Some(w), Some(h)) => (w.clamp(1, 4096), h.clamp(1, 4096)),
        (None, None) => capped_native_bbox_dims(tiler, cog, dst_crs, wgs_bbox, dst_bbox, max_dim),
        (q_w, q_h) => {
            if let Ok(crs) = tiler.get_or_build_crs(cog) {
                let (nat_w, nat_h) = native_bbox_dims_in_crs_f64(
                    cog.index.full_res(),
                    &crs,
                    dst_crs,
                    wgs_bbox,
                    dst_bbox,
                );
                if nat_w.is_finite() && nat_h.is_finite() && nat_w > 0.0 && nat_h > 0.0 {
                    return resolve_query_dims_f64(nat_w, nat_h, q_w, q_h);
                }
            }
            let (def_w, def_h) =
                capped_native_bbox_dims(tiler, cog, dst_crs, wgs_bbox, dst_bbox, max_dim);
            resolve_query_dims(def_w, def_h, q_w, q_h)
        }
    }
}

/// Match TiTiler / rio-tiler resampling semantics: when the source CRS matches the target CRS,
/// `resampling` applies; when reprojecting across CRSes, `reproject` applies.
pub fn resolve_resample<S: CogBlockStore>(
    tiler: Option<&TilerContext<S>>,
    resample: ResampleMode,
    reproject: ResampleMode,
    source_cog: Option<&cogzilla_io::OpenedCog>,
    target_epsg: u16,
) -> ResampleMode {
    let Some(cog) = source_cog else {
        return resample;
    };
    let gk = &cog.index.geo_keys;
    let is_projected = gk.model_type == Some(1)
        || gk.projected_cs_type.is_some()
        || gk.proj_coord_trans.is_some();
    if (target_epsg != 32767 && gk.projected_cs_type == Some(target_epsg))
        || (!is_projected && gk.geographic_type == Some(target_epsg))
    {
        return resample;
    }
    let crs_res = if let Some(t) = tiler {
        t.get_or_build_crs(cog).ok()
    } else {
        cogzilla_proj::CrsModel::from_geo_keys(gk).ok()
    };
    let same_crs = match crs_res {
        Some(cogzilla_proj::CrsModel::Epsg3857) => target_epsg == 3857,
        Some(ref c) if c.is_wgs84_degrees() => cogzilla_proj::CrsModel::from_epsg(target_epsg)
            .is_ok_and(|t| t.is_wgs84_degrees()),
        _ => false,
    };
    if same_crs { resample } else { reproject }
}

/// Validate and normalize a parsed bbox `[minx, miny, maxx, maxy]` against its coordinate CRS.
pub fn resolve_input_bbox(
    mut bbox: [f64; 4],
    coord_crs: Option<&cogzilla_proj::CrsModel>,
) -> Result<[f64; 4], TilerError> {
    if !bbox.iter().all(|v| v.is_finite()) {
        return Err(TilerError::BadRequest(
            "invalid bbox: coordinates must be finite".into(),
        ));
    }
    if bbox[1] >= bbox[3] {
        return Err(TilerError::BadRequest(format!(
            "invalid bbox: miny ({}) must be less than maxy ({})",
            bbox[1], bbox[3]
        )));
    }
    let is_geo = coord_crs.is_none_or(cogzilla_proj::CrsModel::is_geographic);
    if is_geo
        && (bbox[0] < -180.0 || bbox[0] > 180.0)
        && (bbox[2] < -180.0 || bbox[2] > 180.0)
        && let (Some(n0), Some(n2)) = (
            cogzilla_proj::normalize_geographic_lon(bbox[0]),
            cogzilla_proj::normalize_geographic_lon(bbox[2]),
        )
    {
        let shift = n0 - bbox[0];
        if (bbox[2] + shift - n2).abs() < 1e-9 || (bbox[2] - bbox[0]) <= 360.0 {
            bbox[0] += shift;
            bbox[2] += shift;
        }
    }
    if bbox[0] > bbox[2] {
        if is_geo && bbox[0] >= -180.0 && bbox[0] <= 180.0 && bbox[2] >= -180.0 && bbox[2] <= 180.0
        {
            bbox[2] += 360.0;
        } else {
            return Err(TilerError::BadRequest(format!(
                "invalid bbox: minx ({}) must be less than maxx ({})",
                bbox[0], bbox[2]
            )));
        }
    } else if bbox[0] == bbox[2] {
        return Err(TilerError::BadRequest(format!(
            "invalid bbox: minx ({}) must be less than maxx ({})",
            bbox[0], bbox[2]
        )));
    }
    Ok(bbox)
}

/// Whether a request's values are the raster's own whole numbers, which `mean` and `median`
/// are cast back to; only then does the cast lose anything.
pub fn reads_whole_numbers(
    unscale: bool,
    bands: &RenderStyle,
    sample_type: cogzilla_raster::SampleType,
) -> bool {
    !unscale
        && matches!(
            bands,
            RenderStyle::SingleBand { .. } | RenderStyle::Rgb { .. } | RenderStyle::MultiBand { .. }
        )
        && !matches!(
            sample_type,
            cogzilla_raster::SampleType::Float16
                | cogzilla_raster::SampleType::Float32
                | cogzilla_raster::SampleType::Float64
                | cogzilla_raster::SampleType::CInt16
                | cogzilla_raster::SampleType::CInt32
                | cogzilla_raster::SampleType::CFloat32
                | cogzilla_raster::SampleType::CFloat64
        )
}

/// Apply optional `q_w` / `q_h` dimension overrides onto aspect-preserving float dimensions,
/// preserving exact unrounded aspect ratio when only one axis is specified (matching `rio-tiler`).
pub fn resolve_query_dims_f64(
    default_w: f64,
    default_h: f64,
    q_w: Option<u32>,
    q_h: Option<u32>,
) -> (u32, u32) {
    match (q_w, q_h) {
        (Some(w), Some(h)) => (w.clamp(1, 4096), h.clamp(1, 4096)),
        (Some(w), None) => {
            let w = w.clamp(1, 4096);
            let h = ((w as f64 * (default_h / default_w.max(1e-9))).round() as u32)
                .clamp(1, 4096);
            (w, h)
        }
        (None, Some(h)) => {
            let h = h.clamp(1, 4096);
            let w = ((h as f64 * (default_w / default_h.max(1e-9))).round() as u32)
                .clamp(1, 4096);
            (w, h)
        }
        (None, None) => (
            default_w.round().clamp(1.0, 4096.0) as u32,
            default_h.round().clamp(1.0, 4096.0) as u32,
        ),
    }
}

/// Apply optional `q_w` / `q_h` dimension overrides onto aspect-preserving default dimensions.
pub fn resolve_query_dims(
    default_w: u32,
    default_h: u32,
    q_w: Option<u32>,
    q_h: Option<u32>,
) -> (u32, u32) {
    resolve_query_dims_f64(default_w as f64, default_h as f64, q_w, q_h)
}

/// Resolve an inclusive `(min_zoom, max_zoom)` range from defaults and optional overrides.
///
/// Reversed bounds are clamped so `max_zoom >= min_zoom`: when `req_min` exceeds the upper bound,
/// `max_zoom` is raised to `req_min`; when only `req_max` is below `def_min`, `min_zoom` is
/// lowered to `req_max`.
pub fn resolve_zoom_range(
    def_min: u8,
    def_max: u8,
    req_min: Option<u8>,
    req_max: Option<u8>,
) -> (u8, u8) {
    match (req_min, req_max) {
        (Some(mn), Some(mx)) => (mn, mx.max(mn)),
        (Some(mn), None) => (mn, def_max.max(mn)),
        (None, Some(mx)) => (def_min.min(mx), mx),
        (None, None) => (def_min, def_max),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use cogzilla_io::{MemoryByteStore, OpenedCog};
    use cogzilla_kernel::{ColormapName, ExprProgram, SpectralExpr};
    use cogzilla_proj::CrsModel;
    use cogzilla_raster::{Affine2D, SampleType};
    use cogzilla_tiff::{
        BlockLayout, ByteOrder, CogIndex, Compression, GeoKeys, IfdMeta, PlanarConfig, Predictor,
    };

    #[derive(Clone)]
    struct MockAsset {
        scales_offsets: Vec<(f32, f32)>,
    }

    impl StacAssetLike for MockAsset {
        fn asset_band_count(&self) -> u16 {
            self.scales_offsets.len().max(1) as u16
        }

        fn asset_sample_type(&self) -> SampleType {
            SampleType::Uint16
        }

        fn asset_scale_offset(&self, band_0based: usize) -> (f32, f32) {
            self.scales_offsets
                .get(band_0based)
                .copied()
                .unwrap_or((1.0, 0.0))
        }

        fn asset_nodata_f64(&self) -> Option<f64> {
            None
        }

        fn asset_as_cog(&self) -> Option<&OpenedCog> {
            None
        }
    }

    fn make_synthetic_cog(
        width: u32,
        height: u32,
        pixel_to_crs: Affine2D,
        geo_keys: GeoKeys,
    ) -> OpenedCog {
        let crs_to_pixel = pixel_to_crs.invert().expect("invertible affine");
        let ifd = IfdMeta {
            width,
            height,
            tile_width: 256,
            tile_height: 256,
            tiles_across: width.div_ceil(256),
            tiles_down: height.div_ceil(256),
            sample_type: SampleType::Uint8,
            samples_per_pixel: 3,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            photometric: 2,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            layout: BlockLayout {
                tile_width: 256,
                tile_height: 256,
                sample_type: SampleType::Uint8,
                samples_per_pixel: 3,
                planar_config: PlanarConfig::Chunky,
                compression: Compression::None,
                predictor: Predictor::None,
                byte_order: ByteOrder::Little,
                photometric: 2,
                extra_samples: Vec::new(),
                jpeg_tables: None,
                is_stripped: false,
            },
            pixel_to_crs,
            crs_to_pixel,
            gcp_poly: None,
            tile_offsets: vec![0u64; (width.div_ceil(256) * height.div_ceil(256)) as usize]
                .into_boxed_slice(),
            tile_byte_counts: vec![0u32; (width.div_ceil(256) * height.div_ceil(256)) as usize]
                .into_boxed_slice(),
        };
        let index = CogIndex {
            byte_order: ByteOrder::Little,
            is_bigtiff: false,
            is_georeferenced: true,
            has_geo_transform: true,
            has_rpc: false,
            rpc: None,
            main_ifd_offset: 8,
            ifd_offsets: vec![8],
            gcp_residual_px: None,
            geo_keys,
            nodata: None,
            nodata_f64: None,
            nodata_i64: None,
            nodata_u64: None,
            nodata_raw: None,
            scales: vec![1.0; 3],
            offsets: vec![0.0; 3],
            scales_f64: vec![1.0; 3],
            offsets_f64: vec![0.0; 3],
            band_metadata: vec![Vec::new(); 3],
            band_descriptions: vec![String::new(); 3],
            color_map: None,
            ifds: vec![ifd].into(),
        };
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        OpenedCog::from_index(
            NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            "mem://dims_test.tif",
            index,
        )
    }

    #[test]
    fn aspect_preserving_dims_covers_landscape_portrait_square_degenerate_and_clamping() {
        // Landscape, portrait, square
        assert_eq!(aspect_preserving_dims([0.0, 0.0, 20.0, 10.0], 512), (512, 256));
        assert_eq!(aspect_preserving_dims([0.0, 0.0, 10.0, 20.0], 512), (256, 512));
        assert_eq!(aspect_preserving_dims([0.0, 0.0, 10.0, 10.0], 512), (512, 512));

        // Reversed coordinates use .abs()
        assert_eq!(aspect_preserving_dims([20.0, 10.0, 0.0, 0.0], 200), (200, 100));

        // Degenerate zero-width or zero-height bbox returns square (clamped, clamped)
        assert_eq!(aspect_preserving_dims([5.0, 0.0, 5.0, 10.0], 256), (256, 256));
        assert_eq!(aspect_preserving_dims([0.0, 5.0, 10.0, 5.0], 256), (256, 256));
        assert_eq!(aspect_preserving_dims([5.0, 5.0, 5.0, 5.0], 0), (1, 1));
        assert_eq!(aspect_preserving_dims([5.0, 5.0, 5.0, 5.0], 99_999), (4096, 4096));

        // Extreme aspect ratios clamp the short side to at least 1
        assert_eq!(aspect_preserving_dims([0.0, 0.0, 100_000.0, 1.0], 256), (256, 1));
        assert_eq!(aspect_preserving_dims([0.0, 0.0, 1.0, 100_000.0], 256), (1, 256));

        // max_size clamping at 0 and > 4096
        assert_eq!(aspect_preserving_dims([0.0, 0.0, 4.0, 2.0], 0), (1, 1));
        assert_eq!(aspect_preserving_dims([0.0, 0.0, 4.0, 2.0], u32::MAX), (4096, 2048));
    }

    #[test]
    fn apply_unscale_cogs_handles_empty_single_and_multi_cog_slots() {
        // Empty cogs slice is a no-op
        let mut style = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (10.0, 20.0),
            colormap: ColormapName::Grayscale,
        };
        let empty: Vec<MockAsset> = Vec::new();
        apply_unscale_cogs(&mut style, &empty, None);
        assert!(matches!(
            style,
            RenderStyle::SingleBand { rescale: (r0, r1), .. }
            if (r0 - 10.0).abs() < 1e-6 && (r1 - 20.0).abs() < 1e-6
        ));

        // Single COG: band 2 uses scales_offsets[1] = (2.0, 10.0) -> ((20-10)/2, (50-10)/2) = (5, 20)
        let single = vec![MockAsset {
            scales_offsets: vec![(0.5, 0.0), (2.0, 10.0), (4.0, -4.0)],
        }];
        let mut single_band = RenderStyle::SingleBand {
            band_1based: 2,
            rescale: (20.0, 50.0),
            colormap: ColormapName::Viridis,
        };
        apply_unscale_cogs(&mut single_band, &single, None);
        assert!(matches!(
            single_band,
            RenderStyle::SingleBand { rescale: (r0, r1), .. }
            if (r0 - 5.0).abs() < 1e-6 && (r1 - 20.0).abs() < 1e-6
        ));

        // Multi-COG without slot_bands: each band slot reads band 0 of its COG, clamping excess slots
        let multi = vec![
            MockAsset {
                scales_offsets: vec![(2.0, 0.0), (10.0, 0.0)],
            },
            MockAsset {
                scales_offsets: vec![(4.0, 4.0), (5.0, 5.0)],
            },
        ];
        let mut rgb = RenderStyle::Rgb {
            bands_1based: [1, 2, 3], // slot 0 -> cog 0; slot 1 -> cog 1; slot 2 -> clamped to cog 1
            rescale_min: [2.0, 8.0, 12.0],
            rescale_max: [10.0, 24.0, 28.0],
        };
        apply_unscale_cogs(&mut rgb, &multi, None);
        match rgb {
            RenderStyle::Rgb {
                rescale_min,
                rescale_max,
                ..
            } => {
                assert!((rescale_min[0] - 1.0).abs() < 1e-6);
                assert!((rescale_max[0] - 5.0).abs() < 1e-6);
                assert!((rescale_min[1] - 1.0).abs() < 1e-6);
                assert!((rescale_max[1] - 5.0).abs() < 1e-6);
                assert!((rescale_min[2] - 2.0).abs() < 1e-6);
                assert!((rescale_max[2] - 6.0).abs() < 1e-6);
            }
            _ => panic!("expected Rgb"),
        }

        // Multi-COG with explicit slot_bands: slot 0 -> band 2 of cog 0 (10.0, 0.0), slot 1 -> band 2 of cog 1 (5.0, 5.0)
        let mut rgb_slots = RenderStyle::Rgb {
            bands_1based: [1, 2, 1],
            rescale_min: [10.0, 10.0, 20.0],
            rescale_max: [100.0, 55.0, 40.0],
        };
        apply_unscale_cogs(&mut rgb_slots, &multi, Some(&[2, 2]));
        match rgb_slots {
            RenderStyle::Rgb {
                rescale_min,
                rescale_max,
                ..
            } => {
                assert!((rescale_min[0] - 1.0).abs() < 1e-6);
                assert!((rescale_max[0] - 10.0).abs() < 1e-6);
                assert!((rescale_min[1] - 1.0).abs() < 1e-6);
                assert!((rescale_max[1] - 10.0).abs() < 1e-6);
                assert!((rescale_min[2] - 2.0).abs() < 1e-6);
                assert!((rescale_max[2] - 4.0).abs() < 1e-6);
            }
            _ => panic!("expected Rgb"),
        }

        // Single-COG with explicit slot_bands (STAC `assets=data|bidx=2`, #1673)
        let mut single_slot2 = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (10.0, 100.0),
            colormap: ColormapName::Grayscale,
        };
        apply_unscale_cogs(&mut single_slot2, &single, Some(&[2]));
        match single_slot2 {
            RenderStyle::SingleBand { rescale, .. } => {
                // Band 2 of single has scale=2.0, offset=10.0 -> ((10-10)/2, (100-10)/2) = (0.0, 45.0)
                assert!((rescale.0 - 0.0).abs() < 1e-6, "got {:?}", rescale);
                assert!((rescale.1 - 45.0).abs() < 1e-6, "got {:?}", rescale);
            }
            _ => panic!("expected SingleBand"),
        }

        // Small nonzero scale (1e-13) with offset=100 must not be skipped (#1673)
        let mut small_sc = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        };
        small_sc.fold_unscale(|_| (1e-13_f32, 100.0_f32));
        match small_sc {
            RenderStyle::SingleBand { rescale, .. } => {
                assert!(rescale.0 < -1e14 && rescale.1 > 1e14, "got {:?}", rescale);
            }
            _ => panic!("expected SingleBand"),
        }
    }

    #[test]
    fn resolve_bbox_query_dims_with_ortho_handles_native_cap_overrides_and_crs_fallback() {
        let store = MemoryByteStore::new();
        let tiler = TilerContext::new(store, 1024 * 1024);
        let ortho = OrthoOptions::default();

        // Geographic 1000x500 COG at 0.01 deg/px covering [0, 0, 10, 5]
        let geo_keys = GeoKeys {
            model_type: Some(2),
            geographic_type: Some(4326),
            ..GeoKeys::default()
        };
        let cog = make_synthetic_cog(
            1000,
            500,
            Affine2D {
                a: 0.01,
                b: 0.0,
                c: 0.0,
                d: 0.0,
                e: -0.01,
                f: 5.0,
            },
            geo_keys,
        );
        let bbox = [0.0, 0.0, 10.0, 5.0];

        // Explicit (Some(w), Some(h)) clamps to [1, 4096]
        assert_eq!(
            resolve_bbox_query_dims_with_ortho(
                &tiler,
                &cog,
                &CrsModel::Geographic,
                bbox,
                bbox,
                512,
                Some(0),
                Some(9999),
                &ortho,
            ),
            (1, 4096)
        );

        // (None, None) within cap returns native resolution (1000, 500) without upsampling
        assert_eq!(
            resolve_bbox_query_dims_with_ortho(
                &tiler,
                &cog,
                &CrsModel::Geographic,
                bbox,
                bbox,
                2048,
                None,
                None,
                &ortho,
            ),
            (1000, 500)
        );

        // (None, None) exceeding cap (landscape) scales down with ceil
        assert_eq!(
            resolve_bbox_query_dims_with_ortho(
                &tiler,
                &cog,
                &CrsModel::Geographic,
                bbox,
                bbox,
                256,
                None,
                None,
                &ortho,
            ),
            (256, 128)
        );

        // (None, None) exceeding cap (portrait) scales down with ceil
        let tall_bbox = [0.0, 0.0, 2.0, 5.0]; // native 200x500
        assert_eq!(
            resolve_bbox_query_dims_with_ortho(
                &tiler,
                &cog,
                &CrsModel::Geographic,
                tall_bbox,
                tall_bbox,
                250,
                None,
                None,
                &ortho,
            ),
            (100, 250)
        );

        // Single-axis overrides preserve aspect ratio
        assert_eq!(
            resolve_bbox_query_dims_with_ortho(
                &tiler,
                &cog,
                &CrsModel::Geographic,
                bbox,
                bbox,
                512,
                Some(400),
                None,
                &ortho,
            ),
            (400, 200)
        );
        assert_eq!(
            resolve_bbox_query_dims_with_ortho(
                &tiler,
                &cog,
                &CrsModel::Geographic,
                bbox,
                bbox,
                512,
                None,
                Some(150),
                &ortho,
            ),
            (300, 150)
        );

        // Invalid CRS falls back to aspect_preserving_dims(dst_bbox, cap)
        let mut bad_crs_cog = make_synthetic_cog(
            1000,
            500,
            Affine2D {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 0.0,
                e: -1.0,
                f: 500.0,
            },
            GeoKeys {
                model_type: Some(1),
                projected_cs_type: Some(65534), // unknown EPSG
                ..GeoKeys::default()
            },
        );
        bad_crs_cog.id = 2;
        assert_eq!(
            resolve_bbox_query_dims_with_ortho(
                &tiler,
                &bad_crs_cog,
                &CrsModel::Geographic,
                bbox,
                bbox,
                200,
                None,
                None,
                &ortho,
            ),
            (200, 100)
        );
        assert_eq!(
            resolve_bbox_query_dims_with_ortho(
                &tiler,
                &bad_crs_cog,
                &CrsModel::Geographic,
                bbox,
                bbox,
                200,
                Some(300),
                None,
                &ortho,
            ),
            (300, 150)
        );
    }

    #[test]
    fn resolve_resample_distinguishes_same_crs_cross_crs_and_user_defined_epsg() {
        let store = MemoryByteStore::new();
        let tiler = TilerContext::new(store, 1024 * 1024);
        let aff = Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 100.0,
        };

        // None source_cog -> resample
        assert_eq!(
            resolve_resample::<MemoryByteStore>(
                None,
                ResampleMode::Nearest,
                ResampleMode::Bilinear,
                None,
                3857,
            ),
            ResampleMode::Nearest
        );

        // Projected 3857 matching 3857 -> resample; targeting 4326 -> reproject
        let cog_3857 = make_synthetic_cog(
            256,
            256,
            aff,
            GeoKeys {
                model_type: Some(1),
                projected_cs_type: Some(3857),
                ..GeoKeys::default()
            },
        );
        assert_eq!(
            resolve_resample(
                Some(&tiler),
                ResampleMode::Nearest,
                ResampleMode::Cubic,
                Some(&cog_3857),
                3857,
            ),
            ResampleMode::Nearest
        );
        assert_eq!(
            resolve_resample(
                Some(&tiler),
                ResampleMode::Nearest,
                ResampleMode::Cubic,
                Some(&cog_3857),
                4326,
            ),
            ResampleMode::Cubic
        );

        // Geographic 4326 matching 4326 -> resample; targeting 3857 -> reproject
        let cog_4326 = make_synthetic_cog(
            256,
            256,
            aff,
            GeoKeys {
                model_type: Some(2),
                geographic_type: Some(4326),
                ..GeoKeys::default()
            },
        );
        assert_eq!(
            resolve_resample::<MemoryByteStore>(
                None,
                ResampleMode::Nearest,
                ResampleMode::Bilinear,
                Some(&cog_4326),
                4326,
            ),
            ResampleMode::Nearest
        );
        assert_eq!(
            resolve_resample::<MemoryByteStore>(
                None,
                ResampleMode::Nearest,
                ResampleMode::Bilinear,
                Some(&cog_4326),
                3857,
            ),
            ResampleMode::Bilinear
        );

        // Projected UTM with geographic_type=4326 targeting 4326 must NOT match geographic_type
        let cog_utm = make_synthetic_cog(
            256,
            256,
            aff,
            GeoKeys {
                model_type: Some(1),
                geographic_type: Some(4326),
                projected_cs_type: Some(32610),
                ..GeoKeys::default()
            },
        );
        assert_eq!(
            resolve_resample(
                Some(&tiler),
                ResampleMode::Nearest,
                ResampleMode::Bilinear,
                Some(&cog_utm),
                4326,
            ),
            ResampleMode::Bilinear
        );
        assert_eq!(
            resolve_resample(
                Some(&tiler),
                ResampleMode::Nearest,
                ResampleMode::Bilinear,
                Some(&cog_utm),
                32610,
            ),
            ResampleMode::Nearest
        );

        // User-defined EPSG 32767 must not falsely match target_epsg == 32767
        let cog_user_def = make_synthetic_cog(
            256,
            256,
            aff,
            GeoKeys {
                model_type: Some(1),
                projected_cs_type: Some(32767),
                ..GeoKeys::default()
            },
        );
        assert_eq!(
            resolve_resample::<MemoryByteStore>(
                None,
                ResampleMode::Nearest,
                ResampleMode::Bilinear,
                Some(&cog_user_def),
                32767,
            ),
            ResampleMode::Bilinear
        );
    }

    #[test]
    fn resolve_input_bbox_validates_normalizes_and_handles_antimeridian_and_projected() {
        // Rejects non-finite coordinates
        assert!(resolve_input_bbox([f64::NAN, 0.0, 10.0, 10.0], None).is_err());
        assert!(resolve_input_bbox([0.0, f64::NEG_INFINITY, 10.0, 10.0], None).is_err());
        assert!(resolve_input_bbox([0.0, 0.0, f64::INFINITY, 10.0], None).is_err());

        // Rejects miny >= maxy and minx == maxx
        assert!(resolve_input_bbox([0.0, 10.0, 10.0, 10.0], None).is_err());
        assert!(resolve_input_bbox([0.0, 20.0, 10.0, 10.0], None).is_err());
        assert!(resolve_input_bbox([5.0, 0.0, 5.0, 10.0], None).is_err());

        // Normal geographic bbox passes through unchanged
        assert_eq!(
            resolve_input_bbox([-10.0, 20.0, 10.0, 40.0], None).unwrap(),
            [-10.0, 20.0, 10.0, 40.0]
        );

        // Geographic antimeridian crossing adds 360 to maxx
        assert_eq!(
            resolve_input_bbox([170.0, -10.0, -170.0, 10.0], Some(&CrsModel::Geographic)).unwrap(),
            [170.0, -10.0, 190.0, 10.0]
        );

        // Shifted 0..360 geographic bbox normalizes into [-180, 180]
        let shifted = resolve_input_bbox([190.0, -10.0, 210.0, 10.0], None).unwrap();
        assert!((shifted[0] - (-170.0)).abs() < 1e-9);
        assert!((shifted[2] - (-150.0)).abs() < 1e-9);

        // Shifted negative geographic bbox normalizes into [-180, 180]
        let shifted_neg = resolve_input_bbox([-350.0, 0.0, -340.0, 10.0], None).unwrap();
        assert!((shifted_neg[0] - 10.0).abs() < 1e-9);
        assert!((shifted_neg[2] - 20.0).abs() < 1e-9);

        // Geographic out-of-range inverted bbox (minx > 180, maxx in [-180, 180]) is rejected
        assert!(resolve_input_bbox([200.0, 0.0, 10.0, 10.0], None).is_err());

        // Projected CRS: large coordinates are NOT longitude-wrapped; inverted minx > maxx is rejected
        assert_eq!(
            resolve_input_bbox(
                [500_000.0, 4_000_000.0, 501_000.0, 4_001_000.0],
                Some(&CrsModel::Epsg3857),
            )
            .unwrap(),
            [500_000.0, 4_000_000.0, 501_000.0, 4_001_000.0]
        );
        assert!(resolve_input_bbox([170.0, -10.0, -170.0, 10.0], Some(&CrsModel::Epsg3857)).is_err());
    }

    #[test]
    fn reads_whole_numbers_checks_unscale_style_and_sample_type() {
        let single = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        };
        let rgb = RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0; 3],
            rescale_max: [255.0; 3],
        };
        let multi = RenderStyle::MultiBand {
            bands_1based: vec![1, 2],
        };
        let spectral = RenderStyle::Spectral {
            expr: SpectralExpr::SarRgb,
            bands_1based: [1, 2, 3, 4],
            rescale: (-1.0, 1.0),
            colormap: ColormapName::Viridis,
        };
        let expr_vm = RenderStyle::ExprVm {
            prog: ExprProgram::compile("b1 + 1").expect("valid expr"),
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        };

        for st in [
            SampleType::Uint8,
            SampleType::Int8,
            SampleType::Uint16,
            SampleType::Int16,
            SampleType::Uint32,
            SampleType::Int32,
            SampleType::Uint64,
            SampleType::Int64,
        ] {
            assert!(reads_whole_numbers(false, &single, st));
            assert!(reads_whole_numbers(false, &rgb, st));
            assert!(reads_whole_numbers(false, &multi, st));
            assert!(!reads_whole_numbers(true, &single, st));
            assert!(!reads_whole_numbers(false, &spectral, st));
            assert!(!reads_whole_numbers(false, &expr_vm, st));
        }

        for st in [
            SampleType::Float16,
            SampleType::Float32,
            SampleType::Float64,
            SampleType::CInt16,
            SampleType::CInt32,
            SampleType::CFloat32,
            SampleType::CFloat64,
        ] {
            assert!(!reads_whole_numbers(false, &single, st));
            assert!(!reads_whole_numbers(false, &rgb, st));
            assert!(!reads_whole_numbers(false, &multi, st));
        }
    }

    #[test]
    fn resolve_query_dims_and_zoom_range_handle_overrides_and_edge_cases() {
        // Both axes specified: clamped to [1, 4096]
        assert_eq!(resolve_query_dims_f64(100.0, 50.0, Some(0), Some(5000)), (1, 4096));
        assert_eq!(resolve_query_dims(100, 50, Some(300), Some(150)), (300, 150));

        // Single axis preserves exact unrounded float aspect ratio
        assert_eq!(resolve_query_dims_f64(100.4, 50.2, Some(200), None), (200, 100));
        assert_eq!(resolve_query_dims_f64(100.4, 50.2, None, Some(100)), (200, 100));

        // Zero default axis does not divide by zero or panic; result clamps into [1, 4096]
        assert_eq!(resolve_query_dims_f64(0.0, 50.0, Some(100), None), (100, 4096));
        assert_eq!(resolve_query_dims_f64(50.0, 0.0, None, Some(100)), (4096, 100));
        assert_eq!(resolve_query_dims_f64(0.0, 0.0, None, None), (1, 1));
        assert_eq!(resolve_query_dims_f64(9000.6, 0.2, None, None), (4096, 1));

        // Zoom range combinations including inverted bounds
        assert_eq!(resolve_zoom_range(2, 12, None, None), (2, 12));
        assert_eq!(resolve_zoom_range(2, 12, Some(5), None), (5, 12));
        assert_eq!(resolve_zoom_range(2, 12, Some(15), None), (15, 15));
        assert_eq!(resolve_zoom_range(2, 12, None, Some(8)), (2, 8));
        assert_eq!(resolve_zoom_range(2, 12, None, Some(1)), (1, 1));
        assert_eq!(resolve_zoom_range(2, 12, Some(4), Some(10)), (4, 10));
        assert_eq!(resolve_zoom_range(2, 12, Some(10), Some(4)), (10, 10));
    }
}
