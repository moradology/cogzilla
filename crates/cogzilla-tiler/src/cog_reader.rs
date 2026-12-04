//! `CogReader<S>` implementing [`DatasetReader`] with zero-copy contiguous `(C, H, W)`
//! `read(&GeoBox, &ReadOpts)` and zero-decode passthrough / fused SIMD+GPU `render(&GeoBox, &RenderPlan)`.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;

#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
use bytes::Bytes;
use cogzilla_codec::AlignedF32Slab;
use cogzilla_io::{MaybeSend, OpenedCog};
#[cfg(not(target_arch = "wasm32"))]
use cogzilla_tiff::geotiff::try_write_geotiff_typed_f32_chw_affine_with_options;
use cogzilla_kernel::{ColormapName, ComplexMode, OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord, normalize_geographic_lon};
#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
use cogzilla_kernel::vector::ContourGrid;
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;

use crate::block_store::CogBlockStore;
use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::cog::{BandRequest, TileDispatch, TilerContext};
use crate::encode::raster_content_type;
use crate::error::TilerError;
use crate::ortho::{OrthoOptions, cog_web_mercator_zoom_range_with_ortho};
#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
use crate::plan::VectorExtractMode;
use crate::plan::{
    BandSelection, DatasetInfo, DatasetStatistics, DatasetStatsOpts, EncodedOutput, PointOpts,
    PointResult, ReadOpts, RenderPath, RenderPlan, RenderStyle, TilerOutputFormat,
};
use crate::point_batch::{CogPointSampleOptions, sample_cog_points_at_ifd_with_ortho};
use crate::reader::{DatasetReader, json_to_band_stats};
use crate::statistics::compute_statistics_with_options_and_ortho;
#[cfg(not(target_arch = "wasm32"))]
use crate::vector::sample_cog_scalar_grid_with_ortho;
#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
use crate::vector::{
    ContourExtractSpec as VectorContourSpec, VectorExtractMode as VecMode, expanded_corner_bbox,
    extract_vector_geojson, extract_vector_mvt,
};

/// Cheaply cloneable COG dataset reader backed by any [`CogBlockStore`] (`CogStore`,
/// `MemoryByteStore`, `FetchByteStore`, `CogSource`).
#[derive(Clone)]
pub struct CogReader<S: CogBlockStore> {
    pub ctx: Arc<TilerContext<S>>,
    pub cog: Arc<OpenedCog>,
}

impl<S: CogBlockStore> std::fmt::Debug for CogReader<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CogReader")
            .field("uri", &self.cog.uri)
            .field("id", &self.cog.id)
            .finish_non_exhaustive()
    }
}

impl<S: CogBlockStore> CogReader<S> {
    /// Open a COG from `uri` through `ctx`.
    pub async fn open(ctx: Arc<TilerContext<S>>, uri: &str) -> Result<Self, TilerError> {
        let cog = ctx.open_cog(uri).await?;
        Ok(Self { ctx, cog })
    }

    /// Wrap an already-opened [`OpenedCog`] in a [`CogReader`].
    pub fn from_opened(ctx: Arc<TilerContext<S>>, cog: Arc<OpenedCog>) -> Self {
        Self { ctx, cog }
    }

    /// Render `plan` over `geobox` and return both the [`EncodedOutput`] and the full
    /// [`crate::dispatch::ExecutionReceipt`] (distinguishing true zero-decode passthrough,
    /// synthesized empty tiles, GPU success, and GPU-declined CPU fallback).
    pub async fn render_with_receipt(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<(EncodedOutput, crate::dispatch::ExecutionReceipt), TilerError> {
        use crate::output::product::ValidatedProduct;

        let product = ValidatedProduct::classify(&plan.style, &plan.format)?;
        let geobox = if plan.buffer_px > 0 {
            geobox.pad_pixels(plan.buffer_px).unwrap_or_else(|_| geobox.clone())
        } else {
            geobox.clone()
        };
        let grid = crate::plan::grid::ValidatedGrid::try_new(&geobox)?;
        let cog = self.ctx.store.with_nodata(&self.cog, plan.nodata_override);
        let effective_nodata = normalize_nodata_override(&cog, plan.nodata_override);

        let raster_fmt = match product {
            // 1. Vector extraction path (MVT 2.1 / GeoJSON contours, isobands, polygonize; #813)
            ValidatedProduct::VectorMvt | ValidatedProduct::VectorGeoJson => {
                #[cfg(target_arch = "wasm32")]
                {
                    return Err(TilerError::NotImplemented(
                        "vector tile extraction is not enabled on wasm32".into(),
                    ));
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let tile_bbox = grid.require_axis_aligned("CogReader::render(Vector)")?;
                    let out = render_cog_vector(
                        &self.ctx,
                        std::slice::from_ref(&cog),
                        &geobox,
                        tile_bbox,
                        plan,
                        effective_nodata,
                    )
                    .await?;
                    let receipt = crate::dispatch::ExecutionReceipt::from_render_path(out.path);
                    return Ok((out, receipt));
                }
            }
            // 2. GeoTIFF / COG output via cogzilla-kernel::geotiff (#850)
            ValidatedProduct::GeoTiff(gt_opts) => {
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = gt_opts;
                    return Err(TilerError::NotImplemented(
                        "GeoTIFF output encoding is not enabled on wasm32".into(),
                    ));
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    crate::reader::check_geotiff_render_dims(&geobox)?;
                    let epsg = crate::reader::geobox_geotiff_epsg(&geobox)?;
                    let envelope = grid.envelope();
                    let (raw, receipt) = crate::bbox::core::render_same_grid_bbox_with_ortho_and_affine(
                        &self.ctx,
                        std::slice::from_ref(&cog),
                        &crate::bbox::BboxRenderRequest {
                            bbox: envelope,
                            dst_crs: &geobox.crs,
                            native_preview: false,
                            width: geobox.width,
                            height: geobox.height,
                            poly_mask: None,
                            style: &plan.style,
                            resample: plan.resample,
                            format: OutputFormat::RawF32,
                            nodata_override: effective_nodata,
                            custom_lut: None,
                            color_formula: None,
                            return_mask: plan.return_mask,
                            unscale: plan.unscale,
                            ortho: &plan.ortho,
                        },
                        grid.general_affine(),
                    )
                    .await?;
                    let plane_bytes = (geobox.width as usize)
                        .saturating_mul(geobox.height as usize)
                        .saturating_mul(4);
                    if plane_bytes == 0 || raw.is_empty() || !raw.len().is_multiple_of(plane_bytes) {
                        return Err(TilerError::BadRequest(format!(
                            "GeoTIFF raster buffer size {} does not match {}x{} f32 planes",
                            raw.len(),
                            geobox.width,
                            geobox.height
                        )));
                    }
                    let aff = geobox.affine;
                    let tif_bytes = try_write_geotiff_typed_f32_chw_affine_with_options(
                        &raw,
                        SampleType::Float32,
                        None,
                        if plan.unscale {
                            None
                        } else {
                            plan.nodata_override
                                .or(cog.index.nodata_f64)
                                .or_else(|| cog.index.nodata.map(f64::from))
                        },
                        |v| v,
                        cogzilla_tiff::geotiff::GeoTiffGridSpec {
                            width: geobox.width,
                            height: geobox.height,
                            bbox: envelope,
                            epsg,
                            return_mask: plan.return_mask,
                            options: gt_opts,
                        },
                        [aff.a, aff.b, aff.c, aff.d, aff.e, aff.f],
                    )
                    .map_err(|e| TilerError::BadRequest(format!("invalid GeoTIFF write options: {e}")))?;
                    return Ok((
                        EncodedOutput {
                            bytes: tif_bytes,
                            content_type: "image/tiff; application=geotiff",
                            path: receipt.to_render_path(),
                        },
                        receipt,
                    ));
                }
            }
            // 3. Auto visual: zero-decode JPEG passthrough when opaque & aligned, else PNG
            ValidatedProduct::AutoVisual => {
                if let Some(out) =
                    try_auto_jpeg_passthrough_inner(&self.ctx, &cog, &geobox, plan, effective_nodata)
                        .await?
                {
                    return Ok((out, crate::dispatch::ExecutionReceipt::passthrough()));
                }
                OutputFormat::Png
            }
            // 4. Explicit visual or numeric raster output
            ValidatedProduct::Visual(fmt) | ValidatedProduct::Numeric(fmt) => fmt,
        };
        let fast_check = crate::plan::XyzFastPathCheck {
            style: &plan.style,
            format: raster_fmt,
            resample: plan.resample,
            unscale: plan.unscale,
            tile_size: geobox.width,
            has_buffer: plan.buffer_px != 0,
            has_nodata_override: effective_nodata.is_some(),
            has_custom_colormap: plan.custom_colormap.is_some(),
            has_color_formula: plan.color_formula.is_some(),
            return_mask: plan.return_mask,
            mosaic_mode: false,
        };
        let folded_style = fold_plan_unscale_for_cogs(
            &plan.style,
            plan.unscale,
            raster_fmt,
            std::slice::from_ref(&cog),
        );
        let eff_style: &RenderStyle = folded_style.as_deref().unwrap_or(&plan.style);
        if fast_check.can_use_fast_path()
            && let Some(tile) = grid.webmercator_xyz()
        {
            let dispatch = TileDispatch {
                tile,
                tile_size: geobox.width,
                style: eff_style,
                resample: plan.resample,
                format: raster_fmt,
                unscale: plan.unscale,
            };
            let (bytes, receipt) = self
                .ctx
                .render_tile_style_with_ortho_and_receipt(&cog, dispatch, &plan.ortho)
                .await?;
            return Ok((
                EncodedOutput {
                    bytes,
                    content_type: raster_content_type(raster_fmt),
                    path: receipt.to_render_path(),
                },
                receipt,
            ));
        }

        // 4. General fused CRS bbox fast path (arbitrary CRS, non-square, buffered, rotated)
        let (bytes, receipt) = crate::bbox::core::render_same_grid_bbox_with_ortho_and_affine(
            &self.ctx,
            std::slice::from_ref(&cog),
            &crate::bbox::BboxRenderRequest {
                bbox: grid.envelope(),
                dst_crs: &geobox.crs,
                native_preview: false,
                width: geobox.width,
                height: geobox.height,
                poly_mask: None,
                style: eff_style,
                resample: plan.resample,
                format: raster_fmt,
                nodata_override: effective_nodata,
                custom_lut: plan.custom_colormap.as_ref(),
                color_formula: plan.color_formula.as_ref(),
                return_mask: plan.return_mask,
                unscale: plan.unscale,
                ortho: &plan.ortho,
            },
            grid.general_affine(),
        )
        .await?;
        Ok((
            EncodedOutput {
                bytes,
                content_type: raster_content_type(raster_fmt),
                path: receipt.to_render_path(),
            },
            receipt,
        ))
    }

    /// Try zero-decode JPEG passthrough for an `Auto`-format tile request (#954).
    ///
    /// Returns `Ok(Some(EncodedOutput))` with `content_type = "image/jpeg"` and
    /// `path = RenderPath::Passthrough` when `geobox` is a WebMercator XYZ tile aligned 1:1
    /// with a guaranteed-opaque, non-sparse, JPEG-compressed 3-band RGB internal COG tile and
    /// `plan` applies no transforms (no buffer, nodata override, colormap, color formula,
    /// unscale, or RPC). Returns `Ok(None)` otherwise so callers can fall back to standard
    /// RGBA rendering + auto-format encoding.
    pub async fn try_auto_jpeg_passthrough(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<Option<EncodedOutput>, TilerError> {
        let effective_nodata = normalize_nodata_override(&self.cog, plan.nodata_override);
        try_auto_jpeg_passthrough_inner(&self.ctx, &self.cog, geobox, plan, effective_nodata).await
    }

    /// Compute [`DatasetInfo`] honouring explicit RPC00B / DEM orthorectification options (#823).
    pub fn info_with_ortho(&self, ortho: &OrthoOptions) -> Result<DatasetInfo, TilerError> {
        let full = self.cog.index.full_res();
        let (bounds_wgs84, crs) =
            if let Some(resolved) = crate::ortho::resolve_cog_rpc(&self.cog, ortho)? {
                (
                    resolved
                        .model
                        .wgs84_bounds(full.width, full.height, resolved.base_height),
                    CrsModel::Geographic,
                )
            } else {
                let crs = self.ctx.get_or_build_crs(&self.cog)?;
                let bounds = self.ctx.cached_wgs84_bounds(&self.cog)?;
                (bounds, crs)
            };
        if !bounds_wgs84.iter().all(|v| v.is_finite()) || bounds_wgs84[1] >= bounds_wgs84[3] {
            return Err(TilerError::BadRequest(
                "dataset has non-finite or empty WGS84 bounds".into(),
            ));
        }
        let (minzoom, maxzoom) =
            cog_web_mercator_zoom_range_with_ortho(&self.ctx, &self.cog, ortho)?;
        Ok(DatasetInfo {
            bounds_wgs84,
            minzoom,
            maxzoom,
            width: full.width,
            height: full.height,
            band_count: full.samples_per_pixel,
            sample_type: full.sample_type,
            nodata: self.cog.index.nodata.map(f64::from),
            band_descriptions: self.cog.index.band_descriptions.clone(),
            crs: Some(crs),
        })
    }

    fn build_band_meta(&self, indices_1based: &[u16]) -> Vec<BandMeta> {
        let full = self.cog.index.full_res();
        indices_1based
            .iter()
            .map(|&b1| {
                let idx = usize::from(b1.saturating_sub(1));
                let desc = self
                    .cog
                    .index
                    .band_descriptions
                    .get(idx)
                    .filter(|s| !s.is_empty())
                    .cloned();
                BandMeta {
                    name: desc.clone().unwrap_or_else(|| format!("b{b1}")),
                    source_sample_type: full.sample_type,
                    nodata: self.cog.index.nodata.map(f64::from),
                    scale: self.cog.index.scales_f64.get(idx).copied().unwrap_or(1.0),
                    offset: self.cog.index.offsets_f64.get(idx).copied().unwrap_or(0.0),
                    description: desc,
                    wavelength: None,
                    colorinterp: None,
                }
            })
            .collect()
    }
}

/// Shared helper for zero-decode JPEG passthrough under `TilerOutputFormat::Auto` (#954).
async fn try_auto_jpeg_passthrough_inner<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cog: &OpenedCog,
    geobox: &GeoBox,
    plan: &RenderPlan,
    effective_nodata: Option<f64>,
) -> Result<Option<EncodedOutput>, TilerError> {
    if plan.buffer_px != 0
        || effective_nodata.is_some()
        || plan.custom_colormap.is_some()
        || plan.color_formula.is_some()
    {
        return Ok(None);
    }
    let Some(tile) = match_webmercator_xyz_tile(geobox) else {
        return Ok(None);
    };
    let dispatch = TileDispatch {
        tile,
        tile_size: geobox.width,
        style: &plan.style,
        resample: plan.resample,
        format: OutputFormat::Jpeg { quality: 85 },
        unscale: plan.unscale,
    };
    let Some(bytes) = ctx
        .try_auto_jpeg_passthrough(cog, dispatch, &plan.ortho)
        .await?
    else {
        return Ok(None);
    };
    Ok(Some(EncodedOutput {
        bytes,
        content_type: "image/jpeg",
        path: RenderPath::Passthrough,
    }))
}

/// Normalize a caller-supplied `nodata_override` against the COG's own nodata metadata.
///
/// When `override_nd` matches `cog.index.nodata` (full-precision `f64` equality or both `NaN`,
/// or `NaN` on a COG with no declared nodata since `NaN` is already treated as invalid), the
/// override is redundant and normalized to `None` so fused/passthrough/single-block fast paths
/// remain enabled.
#[inline]
pub(crate) fn normalize_nodata_override(
    cog: &OpenedCog,
    override_nd: Option<f64>,
) -> Option<f64> {
    let nd = override_nd?;
    let same = match cog.index.nodata_f64.or(cog.index.nodata.map(f64::from)) {
        Some(own) => own == nd || (own.is_nan() && nd.is_nan()),
        None => nd.is_nan(),
    };
    if same { None } else { Some(nd) }
}

/// Detect whether `geobox` exactly matches a WebMercator (`EPSG:3857`) XYZ tile of size `256` or `512`
/// so [`CogReader::render`] can take the zero-decode JPEG/WebP passthrough + fused XYZ tile fast path.
/// Fold GDAL scale/offset into `SingleBand`/`Rgb` rescale bounds off-stack so async `render`
/// futures stay compact.
#[inline(never)]
pub(crate) fn fold_plan_unscale_for_cogs(
    style: &RenderStyle,
    unscale: bool,
    fmt: OutputFormat,
    cogs: &[Arc<OpenedCog>],
) -> Option<Box<RenderStyle>> {
    if !unscale || style.needs_source_unscale(fmt) {
        return None;
    }
    let mut s = Box::new(style.clone());
    crate::plan::dims::apply_unscale_cogs(&mut s, cogs, None);
    Some(s)
}

pub(crate) fn match_webmercator_xyz_tile(geobox: &GeoBox) -> Option<TileCoord> {
    crate::plan::grid::ValidatedGrid::try_new(geobox)
        .ok()
        .and_then(|g| g.webmercator_xyz())
}

pub(crate) fn render_style_to_band_request(style: &RenderStyle) -> Result<BandRequest, TilerError> {
    Ok(match style {
        RenderStyle::SingleBand {
            band_1based,
            rescale,
            colormap,
        } => BandRequest::Single {
            band_1based: *band_1based,
            rescale: *rescale,
            colormap: *colormap,
        },
        RenderStyle::Rgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => BandRequest::Rgb {
            bands_1based: *bands_1based,
            rescale_min: *rescale_min,
            rescale_max: *rescale_max,
        },
        RenderStyle::Spectral {
            expr,
            bands_1based,
            rescale,
            colormap,
        } => BandRequest::Spectral {
            expr: *expr,
            bands_1based: *bands_1based,
            rescale: *rescale,
            colormap: *colormap,
        },
        RenderStyle::SarRgb {
            bands_1based,
            rescale_min,
            rescale_max,
        } => BandRequest::SarRgb {
            bands_1based: *bands_1based,
            rescale_min: *rescale_min,
            rescale_max: *rescale_max,
        },
        RenderStyle::LuptonRgb {
            bands_1based,
            params,
        } => BandRequest::LuptonRgb {
            bands_1based: *bands_1based,
            params: *params,
        },
        RenderStyle::ExprVm {
            prog,
            rescale,
            colormap,
        } => BandRequest::CustomExpr {
            prog: prog.clone(),
            rescale: *rescale,
            colormap: *colormap,
        },
        RenderStyle::ExprRgb {
            progs,
            rescale_min,
            rescale_max,
        } => BandRequest::CustomExprRgb {
            progs: progs.clone(),
            rescale_min: *rescale_min,
            rescale_max: *rescale_max,
        },
        RenderStyle::ExprMulti { progs } => BandRequest::CustomExprMulti {
            progs: progs.clone(),
        },
        RenderStyle::MultiBand { bands_1based } => BandRequest::MultiBand {
            bands_1based: bands_1based.clone(),
        },
        RenderStyle::Dem {
            band_1based,
            algorithm,
            rescale,
            colormap,
            math,
        } => BandRequest::Dem {
            band_1based: *band_1based,
            algorithm: *algorithm,
            rescale: *rescale,
            colormap: *colormap,
            math: math.clone(),
        },
        RenderStyle::Terrain {
            band_1based,
            algorithm,
            math,
        } => BandRequest::Terrain {
            band_1based: *band_1based,
            algorithm: *algorithm,
            math: math.clone(),
        },
        RenderStyle::Speckle {
            bands_1based,
            algorithm,
            post,
            rescale_min,
            rescale_max,
            colormap,
        } => BandRequest::Speckle {
            bands_1based: bands_1based.clone(),
            algorithm: *algorithm,
            post: *post,
            rescale_min: *rescale_min,
            rescale_max: *rescale_max,
            colormap: *colormap,
        },
        RenderStyle::Complex {
            band_1based,
            mode,
            rescale,
            colormap,
        } => BandRequest::Complex {
            band_1based: *band_1based,
            mode: *mode,
            rescale: *rescale,
            colormap: *colormap,
        },
        RenderStyle::ComplexCoherence {
            bands_1based,
            window,
            rescale,
            colormap,
        } => BandRequest::ComplexCoherence {
            bands_1based: *bands_1based,
            window: *window,
            rescale: *rescale,
            colormap: *colormap,
        },
        RenderStyle::Pansharpen {
            bands_1based,
            band_count,
            params,
            ms_resample,
            rescale_min,
            rescale_max,
        } => BandRequest::Pansharpen {
            bands_1based: *bands_1based,
            band_count: *band_count,
            params: *params,
            ms_resample: *ms_resample,
            rescale_min: *rescale_min,
            rescale_max: *rescale_max,
        },
        RenderStyle::Vector { .. } => {
            return Err(TilerError::BadRequest(
                "vector style must be handled by the vector extraction path".into(),
            ));
        }
    })
}

impl From<&BandRequest> for RenderStyle {
    fn from(req: &BandRequest) -> Self {
        match req {
            BandRequest::Single {
                band_1based,
                rescale,
                colormap,
            } => Self::SingleBand {
                band_1based: *band_1based,
                rescale: *rescale,
                colormap: *colormap,
            },
            BandRequest::Rgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => Self::Rgb {
                bands_1based: *bands_1based,
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
            },
            BandRequest::Spectral {
                expr,
                bands_1based,
                rescale,
                colormap,
            } => Self::Spectral {
                expr: *expr,
                bands_1based: *bands_1based,
                rescale: *rescale,
                colormap: *colormap,
            },
            BandRequest::SarRgb {
                bands_1based,
                rescale_min,
                rescale_max,
            } => Self::SarRgb {
                bands_1based: *bands_1based,
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
            },
            BandRequest::LuptonRgb {
                bands_1based,
                params,
            } => Self::LuptonRgb {
                bands_1based: *bands_1based,
                params: *params,
            },
            BandRequest::CustomExpr {
                prog,
                rescale,
                colormap,
            } => Self::ExprVm {
                prog: prog.clone(),
                rescale: *rescale,
                colormap: *colormap,
            },
            BandRequest::CustomExprRgb {
                progs,
                rescale_min,
                rescale_max,
            } => Self::ExprRgb {
                progs: progs.clone(),
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
            },
            BandRequest::CustomExprMulti { progs } => Self::ExprMulti {
                progs: progs.clone(),
            },
            BandRequest::MultiBand { bands_1based } => Self::MultiBand {
                bands_1based: bands_1based.clone(),
            },
            BandRequest::Dem {
                band_1based,
                algorithm,
                rescale,
                colormap,
                math,
            } => Self::Dem {
                band_1based: *band_1based,
                algorithm: *algorithm,
                rescale: *rescale,
                colormap: *colormap,
                math: math.clone(),
            },
            BandRequest::Terrain {
                band_1based,
                algorithm,
                math,
            } => Self::Terrain {
                band_1based: *band_1based,
                algorithm: *algorithm,
                math: math.clone(),
            },
            BandRequest::Speckle {
                bands_1based,
                algorithm,
                post,
                rescale_min,
                rescale_max,
                colormap,
            } => Self::Speckle {
                bands_1based: bands_1based.clone(),
                algorithm: *algorithm,
                post: *post,
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
                colormap: *colormap,
            },
            BandRequest::Complex {
                band_1based,
                mode,
                rescale,
                colormap,
            } => Self::Complex {
                band_1based: *band_1based,
                mode: *mode,
                rescale: *rescale,
                colormap: *colormap,
            },
            BandRequest::ComplexCoherence {
                bands_1based,
                window,
                rescale,
                colormap,
            } => Self::ComplexCoherence {
                bands_1based: *bands_1based,
                window: *window,
                rescale: *rescale,
                colormap: *colormap,
            },
            BandRequest::Pansharpen {
                bands_1based,
                band_count,
                params,
                ms_resample,
                rescale_min,
                rescale_max,
            } => Self::Pansharpen {
                bands_1based: *bands_1based,
                band_count: *band_count,
                params: *params,
                ms_resample: *ms_resample,
                rescale_min: *rescale_min,
                rescale_max: *rescale_max,
            },
        }
    }
}

impl From<BandRequest> for RenderStyle {
    fn from(req: BandRequest) -> Self {
        Self::from(&req)
    }
}

/// Convert raw little-endian `f32` bytes (`C * H * W * 4`) into a single contiguous `AlignedF32Slab`
/// and derive the validity mask (`AlphaU8` when any pixel is NaN across bands, else `AllValid`).
pub(crate) fn raw_f32_bytes_to_contiguous_slab(
    raw: &[u8],
    bands: usize,
    pixels: usize,
    return_mask: bool,
) -> Result<(AlignedF32Slab, RasterMask), TilerError> {
    let expected_vals = bands.saturating_mul(pixels);
    let expected_bytes = expected_vals.saturating_mul(4);
    if raw.len() != expected_bytes {
        return Err(TilerError::BadRequest(format!(
            "raw f32 buffer length mismatch: expected {expected_bytes} bytes ({bands}x{pixels}), got {}",
            raw.len()
        )));
    }
    let mut slab = AlignedF32Slab::new_uninit(expected_vals);
    let dst = slab.as_mut_slice();
    for (out, chunk) in dst.iter_mut().zip(raw.chunks_exact(4)) {
        *out = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    let mask = if !return_mask {
        RasterMask::AllValid
    } else {
        let mut alpha = vec![255u8; pixels];
        let mut any_invalid = false;
        for px in 0..pixels {
            let mut valid = false;
            for b in 0..bands {
                if dst[b * pixels + px].is_finite() {
                    valid = true;
                    break;
                }
            }
            if !valid {
                alpha[px] = 0;
                any_invalid = true;
            }
        }
        if any_invalid {
            RasterMask::AlphaU8(alpha)
        } else {
            RasterMask::AllValid
        }
    };
    Ok((slab, mask))
}

/// Compute per-band [`DatasetStatistics`] from a [`RasterBuffer`], passing all `H * W` pixels
/// (with masked/invalid pixels encoded as `f32::NAN`) to `compute_f32_band_stats` so
/// `valid_percent`, `masked_pixels`, `valid_pixels`, and `percentiles` are all accurate.
#[cfg(feature = "stac")]
pub(crate) fn raster_buffer_to_statistics(
    buf: &RasterBuffer,
    opts: &cogzilla_zonal::StatsOptions,
) -> DatasetStatistics {
    let n = buf.pixels();
    let alpha = buf.mask.to_alpha_vec(n);
    let mut stats = DatasetStatistics::new();
    for b in 0..buf.bands() {
        let pixels: Vec<f32> = buf
            .band_to_f32(b)
            .unwrap_or_else(|| vec![f32::NAN; n])
            .into_iter()
            .zip(alpha.iter())
            .map(|(v, &a)| if a != 0 && v.is_finite() { v } else { f32::NAN })
            .collect();
        let name = buf
            .band_meta
            .get(b)
            .map(|m| m.name.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("b{}", b + 1));
        let jv = cogzilla_zonal::compute_f32_band_stats(&pixels, &name, opts);
        stats
            .bands
            .insert(format!("b{}", b + 1), json_to_band_stats(&jv));
    }
    stats
}

/// Convert a public [`VectorExtractMode`] into the internal vector extraction engine enum.
#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
#[inline]
pub(crate) fn to_vector_extract_mode(mode: VectorExtractMode) -> VecMode {
    match mode {
        VectorExtractMode::Contours => VecMode::Contours,
        VectorExtractMode::Isobands => VecMode::Isobands,
        VectorExtractMode::Polygonize => VecMode::Polygonize,
    }
}

/// Compute the sampling [`GeoBox`] for vector extraction, expanding to `(N + 1) x (N + 1)`
/// exact tile-corner vertices when `corner_lattice` is enabled.
#[cfg(feature = "stac")]
pub(crate) fn vector_sample_geobox(
    target_geobox: &GeoBox,
    corner_lattice: bool,
) -> Result<GeoBox, TilerError> {
    let bbox = crate::plan::grid::ValidatedGrid::try_new(target_geobox)?
        .require_axis_aligned("vector extraction")?;
    if corner_lattice {
        let n = target_geobox.width.max(target_geobox.height);
        let (exp_bbox, n_verts) = expanded_corner_bbox(bbox, n);
        GeoBox::from_bbox(exp_bbox, target_geobox.crs.clone(), n_verts, n_verts)
            .map_err(TilerError::from)
    } else {
        GeoBox::from_bbox(
            bbox,
            target_geobox.crs.clone(),
            target_geobox.width,
            target_geobox.height,
        )
        .map_err(TilerError::from)
    }
}

/// Parameters for [`encode_vector_grid`].
#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct EncodeVectorGridParams<'a> {
    pub(crate) target_geobox: &'a GeoBox,
    pub(crate) clip_bbox: [f64; 4],
    pub(crate) grid_w: u32,
    pub(crate) grid_h: u32,
    pub(crate) mode: VectorExtractMode,
    pub(crate) spec: &'a crate::plan::ContourExtractSpec,
    pub(crate) mvt_buffer: i32,
    pub(crate) corner_lattice: bool,
    pub(crate) format: &'a TilerOutputFormat,
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn render_cog_vector<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    geobox: &GeoBox,
    tile_bbox: [f64; 4],
    plan: &RenderPlan,
    nodata_override: Option<f64>,
) -> Result<EncodedOutput, TilerError> {
    let RenderStyle::Vector {
        band_1based,
        math,
        mode,
        spec,
        mvt_buffer,
        corner_lattice,
        ..
    } = &plan.style
    else {
        unreachable!("ValidatedProduct::Vector* guarantees RenderStyle::Vector");
    };
    let band_req = match math {
        Some(prog) => BandRequest::CustomExpr {
            prog: prog.clone(),
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        },
        None => BandRequest::Single {
            band_1based: *band_1based,
            rescale: (0.0, 1.0),
            colormap: ColormapName::Grayscale,
        },
    };
    let (render_bbox, grid_w, grid_h) = if *corner_lattice {
        let n = geobox.width.max(geobox.height);
        let (exp_bbox, n_verts) = expanded_corner_bbox(tile_bbox, n);
        (exp_bbox, n_verts, n_verts)
    } else {
        (tile_bbox, geobox.width, geobox.height)
    };
    let grid_vals = sample_cog_scalar_grid_with_ortho(
        ctx,
        cogs,
        &crate::vector::CogScalarGridRequest {
            render_bbox,
            grid_crs: &geobox.crs,
            width: grid_w,
            height: grid_h,
            bands: &band_req,
            resample: plan.resample,
            nodata_override,
            unscale: plan.unscale,
            ortho: &plan.ortho,
        },
    )
    .await?;
    encode_vector_grid(
        grid_vals,
        &EncodeVectorGridParams {
            target_geobox: geobox,
            clip_bbox: tile_bbox,
            grid_w,
            grid_h,
            mode: *mode,
            spec,
            mvt_buffer: *mvt_buffer,
            corner_lattice: *corner_lattice,
            format: &plan.format,
        },
    )
}

/// Build a [`ContourGrid`] from sampled scalar values and encode it as MVT or GeoJSON.
#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
pub(crate) fn encode_vector_grid(
    grid_vals: Vec<f64>,
    params: &EncodeVectorGridParams<'_>,
) -> Result<EncodedOutput, TilerError> {
    let EncodeVectorGridParams {
        target_geobox,
        clip_bbox,
        grid_w,
        grid_h,
        mode,
        spec,
        mvt_buffer,
        corner_lattice,
        format,
    } = *params;
    let grid_bbox = target_geobox.bounds();
    let grid = if corner_lattice {
        ContourGrid::from_vertex_corners(grid_bbox, grid_w as usize, grid_h as usize, grid_vals)
    } else {
        ContourGrid::from_pixel_centers(grid_bbox, grid_w as usize, grid_h as usize, grid_vals)
    }
    .map_err(TilerError::BadRequest)?;
    let vec_mode = to_vector_extract_mode(mode);
    let vec_spec = VectorContourSpec::from_opts(
        Some(f64::from(spec.increment)),
        spec.minz.map(f64::from),
        spec.maxz.map(f64::from),
    )?;
    let bytes = match format {
        TilerOutputFormat::Mvt => {
            extract_vector_mvt(&grid, clip_bbox, vec_mode, &vec_spec, mvt_buffer)?
        }
        TilerOutputFormat::GeoJson => extract_vector_geojson(
            &grid,
            &target_geobox.crs,
            &CrsModel::Geographic,
            vec_mode,
            &vec_spec,
        )?,
        _ => {
            return Err(TilerError::BadRequest(
                "vector style requires MVT or GeoJSON output format".into(),
            ));
        }
    };
    Ok(EncodedOutput {
        bytes: Bytes::from(bytes),
        content_type: format.content_type(),
        path: RenderPath::FusedCpu,
    })
}

impl<S: CogBlockStore> DatasetReader for CogReader<S> {
    fn working_mem(&self) -> Option<&Arc<cogzilla_raster::WorkingMemoryBudget>> {
        Some(&self.ctx.working_mem)
    }

    fn info(&self) -> DatasetInfo {
        self.info_with_ortho(&OrthoOptions::default())
            .unwrap_or_else(|_| {
                let full = self.cog.index.full_res();
                DatasetInfo {
                    bounds_wgs84: [-180.0, -90.0, 180.0, 90.0],
                    minzoom: 0,
                    maxzoom: 0,
                    width: full.width,
                    height: full.height,
                    band_count: full.samples_per_pixel,
                    sample_type: full.sample_type,
                    nodata: self.cog.index.nodata.map(f64::from),
                    band_descriptions: self.cog.index.band_descriptions.clone(),
                    crs: self.ctx.get_or_build_crs(&self.cog).ok(),
                }
            })
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        self.info_with_ortho(&OrthoOptions::default())
    }

    fn read(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> impl Future<Output = Result<RasterBuffer, TilerError>> + MaybeSend {
        let ctx = Arc::clone(&self.ctx);
        let cog = Arc::clone(&self.cog);
        let geobox = geobox.clone();
        let opts = opts.clone();
        let band_meta_builder = self.clone();
        async move {
            let grid = crate::plan::grid::ValidatedGrid::try_new(&geobox)?;
            let full = cog.index.full_res();
            let bbox = grid.envelope();
            let dst_affine = grid.general_affine();
            let w = grid.width();
            let h = grid.height();
            let pixels = grid.pixel_count();
            let cog = ctx.store.with_nodata(&cog, opts.nodata_override);
            let nodata_f32 = normalize_nodata_override(&cog, opts.nodata_override);

            // Handle raw Complex SAR (re, im) read -> contiguous interleaved `RasterPlanes::ComplexF32`.
            if let BandSelection::Complex {
                band_1based,
                mode: None,
            } = opts.bands
                && matches!(
                    full.sample_type,
                    SampleType::CInt16
                        | SampleType::CInt32
                        | SampleType::CFloat32
                        | SampleType::CFloat64
                )
            {
                if w > 4096 || h > 4096 {
                    return Err(TilerError::BadRequest(format!(
                        "CogReader::read complex output dimensions {w}x{h} exceed 4096x4096 limit"
                    )));
                }
                let req_re = RenderStyle::Complex {
                    band_1based,
                    mode: ComplexMode::Real,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                };
                let req_im = RenderStyle::Complex {
                    band_1based,
                    mode: ComplexMode::Imag,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                };
                let ((raw_re, _), (raw_im, _)) = futures_util::future::try_join(
                    crate::bbox::core::render_same_grid_bbox_with_ortho_and_affine(
                        &ctx,
                        std::slice::from_ref(&cog),
                        &crate::bbox::BboxRenderRequest {
                            bbox,
                            dst_crs: &geobox.crs,
                            native_preview: false,
                            width: w,
                            height: h,
                            poly_mask: None,
                            style: &req_re,
                            resample: opts.resample,
                            format: OutputFormat::RawF32,
                            nodata_override: nodata_f32,
                            custom_lut: None,
                            color_formula: None,
                            return_mask: opts.return_mask,
                            unscale: opts.unscale,
                            ortho: &opts.ortho,
                        },
                        dst_affine,
                    ),
                    crate::bbox::core::render_same_grid_bbox_with_ortho_and_affine(
                        &ctx,
                        std::slice::from_ref(&cog),
                        &crate::bbox::BboxRenderRequest {
                            bbox,
                            dst_crs: &geobox.crs,
                            native_preview: false,
                            width: w,
                            height: h,
                            poly_mask: None,
                            style: &req_im,
                            resample: opts.resample,
                            format: OutputFormat::RawF32,
                            nodata_override: nodata_f32,
                            custom_lut: None,
                            color_formula: None,
                            return_mask: opts.return_mask,
                            unscale: opts.unscale,
                            ortho: &opts.ortho,
                        },
                        dst_affine,
                    ),
                )
                .await?;
                let expected_bytes = pixels.saturating_mul(4);
                if raw_re.len() != expected_bytes || raw_im.len() != expected_bytes {
                    return Err(TilerError::BadRequest(format!(
                        "complex component byte length mismatch: expected {expected_bytes}, got re={} im={}",
                        raw_re.len(),
                        raw_im.len()
                    )));
                }
                let mut pairs = Vec::with_capacity(pixels);
                let mut alpha = vec![255u8; pixels];
                let mut any_invalid = false;
                for (i, (rc, ic)) in raw_re
                    .chunks_exact(4)
                    .zip(raw_im.chunks_exact(4))
                    .enumerate()
                {
                    let re = f32::from_le_bytes([rc[0], rc[1], rc[2], rc[3]]);
                    let im = f32::from_le_bytes([ic[0], ic[1], ic[2], ic[3]]);
                    if opts.return_mask && (!re.is_finite() || !im.is_finite()) {
                        alpha[i] = 0;
                        any_invalid = true;
                    }
                    pairs.push([re, im]);
                }
                let mask = if any_invalid {
                    RasterMask::AlphaU8(alpha)
                } else {
                    RasterMask::AllValid
                };
                return RasterBuffer::try_new(
                    geobox,
                    RasterStorage::ContiguousChw {
                        bands: 1,
                        data: RasterPlanes::ComplexF32(pairs),
                    },
                    mask,
                    band_meta_builder.build_band_meta(&[band_1based]),
                );
            }

            let (style, out_bands, band_meta) = match &opts.bands {
                BandSelection::All => {
                    let indices: Vec<u16> = (1..=full.samples_per_pixel.max(1)).collect();
                    let meta = band_meta_builder.build_band_meta(&indices);
                    let req = if indices.len() == 1 {
                        RenderStyle::SingleBand {
                            band_1based: indices[0],
                            rescale: (0.0, 1.0),
                            colormap: ColormapName::Grayscale,
                        }
                    } else {
                        RenderStyle::MultiBand {
                            bands_1based: indices.clone(),
                        }
                    };
                    (req, indices.len(), meta)
                }
                BandSelection::Indices(indices) => {
                    if indices.is_empty() {
                        return Err(TilerError::BadRequest(
                            "band selection indices must be non-empty".into(),
                        ));
                    }
                    let meta = band_meta_builder.build_band_meta(indices);
                    let req = if indices.len() == 1 {
                        RenderStyle::SingleBand {
                            band_1based: indices[0],
                            rescale: (0.0, 1.0),
                            colormap: ColormapName::Grayscale,
                        }
                    } else {
                        RenderStyle::MultiBand {
                            bands_1based: indices.clone(),
                        }
                    };
                    (req, indices.len(), meta)
                }
                BandSelection::Expr(prog) => (
                    RenderStyle::ExprVm {
                        prog: prog.clone(),
                        rescale: (0.0, 1.0),
                        colormap: ColormapName::Grayscale,
                    },
                    1,
                    vec![BandMeta {
                        name: "expr".into(),
                        source_sample_type: SampleType::Float32,
                        ..BandMeta::default()
                    }],
                ),
                BandSelection::ExprMulti(progs) => {
                    let n = progs.len();
                    let meta = (0..n)
                        .map(|i| BandMeta {
                            name: format!("expr_{}", i + 1),
                            source_sample_type: SampleType::Float32,
                            ..BandMeta::default()
                        })
                        .collect();
                    (
                        RenderStyle::ExprMulti {
                            progs: progs.clone(),
                        },
                        n,
                        meta,
                    )
                }
                BandSelection::Complex { band_1based, mode } => (
                    RenderStyle::Complex {
                        band_1based: *band_1based,
                        mode: mode.unwrap_or(ComplexMode::Amplitude),
                        rescale: (0.0, 1.0),
                        colormap: ColormapName::Grayscale,
                    },
                    1,
                    band_meta_builder.build_band_meta(&[*band_1based]),
                ),
                BandSelection::ComplexCoherence {
                    bands_1based,
                    window,
                } => (
                    RenderStyle::ComplexCoherence {
                        bands_1based: *bands_1based,
                        window: *window,
                        rescale: (0.0, 1.0),
                        colormap: ColormapName::Grayscale,
                    },
                    1,
                    vec![BandMeta {
                        name: "coherence".into(),
                        source_sample_type: SampleType::Float32,
                        ..BandMeta::default()
                    }],
                ),
                BandSelection::Speckle {
                    bands_1based,
                    algorithm,
                    post,
                } => {
                    let req = RenderStyle::Speckle {
                        bands_1based: bands_1based.clone(),
                        algorithm: *algorithm,
                        post: *post,
                        rescale_min: [0.0; 3],
                        rescale_max: [1.0; 3],
                        colormap: ColormapName::Grayscale,
                    };
                    let n = req.output_bands();
                    let meta = (0..n)
                        .map(|i| BandMeta {
                            name: format!("speckle_{}", i + 1),
                            source_sample_type: SampleType::Float32,
                            ..BandMeta::default()
                        })
                        .collect();
                    (req, n, meta)
                }
                BandSelection::Pansharpen {
                    bands_1based,
                    band_count,
                    params,
                    ms_resample,
                } => (
                    RenderStyle::Pansharpen {
                        bands_1based: *bands_1based,
                        band_count: *band_count,
                        params: *params,
                        ms_resample: *ms_resample,
                        rescale_min: [0.0; 3],
                        rescale_max: [1.0; 3],
                    },
                    3,
                    band_meta_builder.build_band_meta(&bands_1based[..3]),
                ),
            };

            let raw = if matches!(style, RenderStyle::SingleBand { .. })
                && nodata_f32.is_none()
                && opts.ortho == OrthoOptions::default()
                && let Some(tile) = grid.webmercator_xyz()
            {
                let dispatch = TileDispatch {
                    tile,
                    tile_size: w,
                    style: &style,
                    resample: opts.resample,
                    format: OutputFormat::RawF32,
                    unscale: opts.unscale,
                };
                ctx.render_tile_style_with_ortho_and_path(&cog, dispatch, &opts.ortho)
                    .await?
                    .0
            } else {
                crate::bbox::core::render_same_grid_bbox_with_ortho_and_affine(
                    &ctx,
                    std::slice::from_ref(&cog),
                    &crate::bbox::BboxRenderRequest {
                        bbox,
                        dst_crs: &geobox.crs,
                        native_preview: false,
                        width: w,
                        height: h,
                        poly_mask: None,
                        style: &style,
                        resample: opts.resample,
                        format: OutputFormat::RawF32,
                        nodata_override: nodata_f32,
                        custom_lut: None,
                        color_formula: None,
                        return_mask: opts.return_mask,
                        unscale: opts.unscale,
                        ortho: &opts.ortho,
                    },
                    dst_affine,
                )
                .await?
                .0
            };

            let (slab, mask) =
                raw_f32_bytes_to_contiguous_slab(&raw, out_bands, pixels, opts.return_mask)?;
            Ok(RasterBuffer {
                geobox,
                storage: RasterStorage::ContiguousChw {
                    bands: out_bands,
                    data: RasterPlanes::F32(slab),
                },
                mask,
                band_meta,
            })
        }
    }

    fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> impl Future<Output = Result<EncodedOutput, TilerError>> + MaybeSend {
        let reader = self.clone();
        let geobox = geobox.clone();
        let plan = plan.clone();
        async move {
            let (out, _receipt) = reader.render_with_receipt(&geobox, &plan).await?;
            Ok(out)
        }
    }

    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> impl Future<Output = Result<PointResult, TilerError>> + MaybeSend {
        let ctx = Arc::clone(&self.ctx);
        let cog = Arc::clone(&self.cog);
        let opts = opts.clone();
        async move {
            let Some(norm_lon) = normalize_geographic_lon(lon) else {
                return Err(TilerError::NotFound(format!(
                    "point ({lon}, {lat}) is outside dataset bounds"
                )));
            };
            let cog = ctx.store.with_nodata(&cog, opts.nodata_override);
            let sampled = sample_cog_points_at_ifd_with_ortho(
                &ctx,
                &cog,
                &[(norm_lon, lat)],
                &CogPointSampleOptions {
                    ifd_idx: 0,
                    selected_bands_1based: None,
                    resample: ResampleMode::Nearest,
                    unscale: opts.unscale,
                    nodata_override: normalize_nodata_override(&cog, opts.nodata_override),
                    max_blocks: 0,
                    ortho: &opts.ortho,
                },
            )
            .await?;
            if sampled.in_bounds_points == 0 {
                return Err(TilerError::NotFound(format!(
                    "point ({lon}, {lat}) is outside dataset bounds"
                )));
            }
            let values = sampled
                .values_as_json_rows()
                .into_iter()
                .next()
                .unwrap_or_default()
                .into_iter()
                .map(|v| v.as_f64())
                .collect();
            Ok(PointResult {
                coordinates: [lon, lat],
                values,
                band_names: sampled.band_names,
            })
        }
    }

    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl Future<Output = Result<DatasetStatistics, TilerError>> + MaybeSend {
        let ctx = Arc::clone(&self.ctx);
        let cog = Arc::clone(&self.cog);
        let opts = opts.clone();
        async move {
            let cog = ctx
                .store
                .with_nodata(&cog, opts.nodata_override);
            let json = compute_statistics_with_options_and_ortho(
                &ctx,
                &cog,
                opts.max_size,
                None,
                opts.unscale,
                normalize_nodata_override(&cog, opts.nodata_override),
                &opts.stats,
                &opts.ortho,
            )
            .await?;
            let mut bands = BTreeMap::new();
            if let Some(obj) = json.as_object() {
                for (k, v) in obj {
                    bands.insert(k.clone(), json_to_band_stats(v));
                }
            }
            Ok(DatasetStatistics { bands })
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    use cogzilla_io::MemoryByteStore;
    use cogzilla_proj::tile_bounds_3857;
    use cogzilla_tiff::geotiff::{
        GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, write_geotiff,
    };
    use crate::bbox::render_crs_bbox_style_with_ortho;

    fn make_3857_tile_cog_bytes(tc: TileCoord, nodata: Option<f64>) -> Vec<u8> {
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tc);
        let w = 64u32;
        let h = 64u32;
        let nodata_str = nodata.map(|nd| format!("{nd}"));
        let spec = GeoTiffSpec {
            width: w,
            height: h,
            bands: 1,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: nodata_str.as_deref(),
            bbox: [min_x, min_y, max_x, max_y],
            epsg: 3857,
        };
        write_geotiff(&spec, |buf| {
            for y in 0..h {
                for x in 0..w {
                    let v = if x < 16 && y < 16 {
                        nodata.map(|nd| nd as f32).unwrap_or(0.0)
                    } else {
                        (x as f32) * 3.25 + (y as f32) * 1.75 + 12.5
                    };
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
        })
        .to_vec()
    }

    #[tokio::test]
    async fn nodata_matching_file_stays_on_xyz_fast_path_and_matches_none() {
        let tc = TileCoord { z: 6, x: 33, y: 24 };
        let store = MemoryByteStore::new();
        store.insert("mem://nd.tif", make_3857_tile_cog_bytes(tc, Some(-9999.0)));
        store.insert("mem://plain.tif", make_3857_tile_cog_bytes(tc, None));
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let reader_nd = CogReader::open(Arc::clone(&ctx), "mem://nd.tif")
            .await
            .unwrap();
        let reader_plain = CogReader::open(Arc::clone(&ctx), "mem://plain.tif")
            .await
            .unwrap();

        assert_eq!(normalize_nodata_override(&reader_nd.cog, Some(-9999.0)), None);
        assert_eq!(
            normalize_nodata_override(&reader_nd.cog, Some(0.0)),
            Some(0.0)
        );
        assert_eq!(
            normalize_nodata_override(&reader_plain.cog, Some(f64::NAN)),
            None
        );
        assert_eq!(
            normalize_nodata_override(&reader_plain.cog, Some(0.0)),
            Some(0.0)
        );

        let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
        let geobox = GeoBox::from_tms_tile(tms, tc.z, tc.x, tc.y, Some(256)).unwrap();
        assert_eq!(match_webmercator_xyz_tile(&geobox), Some(tc));

        let base_plan = RenderPlan {
            style: RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 400.0),
                colormap: ColormapName::Viridis,
            },
            format: TilerOutputFormat::Raster(OutputFormat::Png),
            resample: ResampleMode::Bilinear,
            unscale: false,
            nodata_override: None,
            return_mask: true,
            buffer_px: 0,
            custom_colormap: None,
            color_formula: None,
            ortho: OrthoOptions::default(),
        };

        let served_0 = ctx.stats.tiles_served.load(Ordering::Relaxed);
        let out_none = reader_nd.render(&geobox, &base_plan).await.unwrap();
        let served_1 = ctx.stats.tiles_served.load(Ordering::Relaxed);
        assert_eq!(served_1, served_0 + 1, "nodata=None must hit XYZ fast path");

        let mut same_plan = base_plan.clone();
        same_plan.nodata_override = Some(-9999.0);
        let out_same = reader_nd.render(&geobox, &same_plan).await.unwrap();
        let served_2 = ctx.stats.tiles_served.load(Ordering::Relaxed);
        assert_eq!(
            served_2,
            served_1 + 1,
            "nodata=<file's nodata> must stay on XYZ fast path"
        );
        assert_eq!(out_same.path, out_none.path);
        assert!(matches!(
            out_same.path,
            RenderPath::FusedCpu | RenderPath::Gpu | RenderPath::Passthrough
        ));
        assert_eq!(out_same.bytes, out_none.bytes);
    }

    #[tokio::test]
    async fn read_xyz_fused_fast_path_bit_identical_to_crs_bbox() {
        let tc = TileCoord { z: 6, x: 33, y: 24 };
        let store = MemoryByteStore::new();
        store.insert("mem://xyz_read.tif", make_3857_tile_cog_bytes(tc, Some(-9999.0)));
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let reader = CogReader::open(Arc::clone(&ctx), "mem://xyz_read.tif")
            .await
            .unwrap();

        let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
        let geobox = GeoBox::from_tms_tile(tms, tc.z, tc.x, tc.y, Some(256)).unwrap();
        let bbox = geobox.bounds();
        let pixels = (geobox.width as usize) * (geobox.height as usize);

        for resample in [ResampleMode::Nearest, ResampleMode::Bilinear] {
            for (bands, nodata_override) in [
                (BandSelection::All, None),
                (BandSelection::Indices(vec![1]), None),
                (BandSelection::Indices(vec![1]), Some(-9999.0)),
            ] {
                let opts = ReadOpts {
                    bands,
                    resample,
                    unscale: false,
                    nodata_override,
                    return_mask: true,
                    ortho: OrthoOptions::default(),
                };
                let served_before = ctx.stats.tiles_served.load(Ordering::Relaxed);
                let fast_buf = reader.read(&geobox, &opts).await.unwrap();
                let served_after = ctx.stats.tiles_served.load(Ordering::Relaxed);
                assert_eq!(
                    served_after,
                    served_before + 1,
                    "CogReader::read on XYZ tile must take fused tile fast path ({resample:?})"
                );

                let style = RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                };
                let bbox_raw = render_crs_bbox_style_with_ortho(
                    &ctx,
                    std::slice::from_ref(&reader.cog),
                    bbox,
                    &geobox.crs,
                    geobox.width,
                    geobox.height,
                    None,
                    &style,
                    resample,
                    OutputFormat::RawF32,
                    None,
                    None,
                    None,
                    true,
                    false,
                    &OrthoOptions::default(),
                )
                .await
                .unwrap();
                let (expected_slab, expected_mask) =
                    raw_f32_bytes_to_contiguous_slab(&bbox_raw, 1, pixels, true).unwrap();

                let RasterStorage::ContiguousChw {
                    bands: got_bands,
                    data: RasterPlanes::F32(ref got_slab),
                } = fast_buf.storage
                else {
                    panic!("expected ContiguousChw F32 storage");
                };
                assert_eq!(got_bands, 1);
                assert_eq!(fast_buf.mask, expected_mask);
                let got_vals = got_slab.as_slice();
                let exp_vals = expected_slab.as_slice();
                assert_eq!(got_vals.len(), exp_vals.len());
                for (i, (&g, &e)) in got_vals.iter().zip(exp_vals.iter()).enumerate() {
                    if g.is_nan() && e.is_nan() {
                        continue;
                    }
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "pixel {i} mismatch for {resample:?}: got {g} vs expected {e}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn auto_format_zero_decode_jpeg_passthrough_matches_explicit_jpeg_and_guards_edge_cases() {
        use cogzilla_raster::Affine2D;
        use cogzilla_tiff::{ByteOrder, CogIndex, Compression, GeoKeys, IfdMeta, PlanarConfig, Predictor};

        let tile = TileCoord { z: 12, x: 655, y: 1583 };
        let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tile);
        let tile_size = 256u32;
        let res_x = (max_x - min_x) / tile_size as f64;
        let res_y = (max_y - min_y) / tile_size as f64;
        // Anchor COG 1 tile west and 1 tile north so `tile` maps 1:1 to internal tile (1, 1) (index 3).
        let origin_x = min_x - (max_x - min_x);
        let origin_y = max_y + (max_y - min_y);
        let pixel_to_crs = Affine2D {
            a: res_x,
            b: 0.0,
            c: origin_x,
            d: 0.0,
            e: -res_y,
            f: origin_y,
        };
        let crs_to_pixel = pixel_to_crs.invert().unwrap();
        let payload = b"\xFF\xD8\xFF\xE0\x00\x10JFIF_AUTO_PASSTHROUGH_PAYLOAD\xFF\xD9";

        let base_ifd = IfdMeta {
            width: tile_size * 2,
            height: tile_size * 2,
            tile_width: tile_size,
            tile_height: tile_size,
            tiles_across: 2,
            tiles_down: 2,
            sample_type: SampleType::Uint8,
            samples_per_pixel: 3,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::Jpeg,
            predictor: Predictor::None,
            photometric: 6,
            extra_samples: Vec::new(),
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            layout: cogzilla_tiff::BlockLayout {
                tile_width: tile_size,
                tile_height: tile_size,
                sample_type: SampleType::Uint8,
                samples_per_pixel: 3,
                planar_config: PlanarConfig::Chunky,
                compression: Compression::Jpeg,
                predictor: Predictor::None,
                byte_order: ByteOrder::Little,
                photometric: 6,
                extra_samples: Vec::new(),
                jpeg_tables: None,
                is_stripped: false,
                ycbcr: None,
            },
            pixel_to_crs,
            crs_to_pixel,
            gcp_poly: None,
            tile_offsets: vec![0, 0, 0, 0].into_boxed_slice(),
            tile_byte_counts: vec![0, 0, 0, payload.len() as u32].into_boxed_slice(),
        };

        let make_index = |ifd: IfdMeta, nodata: Option<f32>| CogIndex {
            byte_order: ByteOrder::Little,
            is_bigtiff: false,
            is_georeferenced: true,
            has_geo_transform: true,
            has_rpc: false,
            rpc: None,
            main_ifd_offset: 8,
            ifd_offsets: vec![8],
            gcp_residual_px: None,
            geo_keys: GeoKeys {
                model_type: Some(1),
                projected_cs_type: Some(3857),
                ..GeoKeys::default()
            },
            nodata,
            nodata_f64: nodata.map(f64::from),
            nodata_i64: nodata.and_then(|v| cogzilla_raster::exact_i64_from_f64(f64::from(v))),
            nodata_u64: nodata.and_then(|v| cogzilla_raster::exact_u64_from_f64(f64::from(v))),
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

        let store = MemoryByteStore::new();
        store.insert("mem://auto_passthrough.tif", payload.to_vec());
        let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
        let cog = Arc::new(OpenedCog::from_index(
            1001,
            "mem://auto_passthrough.tif",
            make_index(base_ifd.clone(), None),
        ));
        let reader = CogReader::from_opened(Arc::clone(&ctx), cog);

        let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
        let geobox = GeoBox::from_tms_tile(tms, tile.z, tile.x, tile.y, Some(tile_size)).unwrap();
        let identity_rgb = RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [0.0, 0.0, 0.0],
            rescale_max: [255.0, 255.0, 255.0],
        };
        let auto_plan = RenderPlan {
            style: identity_rgb.clone(),
            format: TilerOutputFormat::Auto,
            resample: ResampleMode::Bilinear,
            unscale: false,
            nodata_override: None,
            return_mask: true,
            buffer_px: 0,
            custom_colormap: None,
            color_formula: None,
            ortho: OrthoOptions::default(),
        };
        let jpeg_plan = RenderPlan {
            format: TilerOutputFormat::Raster(OutputFormat::Jpeg { quality: 85 }),
            ..auto_plan.clone()
        };

        let out_auto = reader.render(&geobox, &auto_plan).await.unwrap();
        let out_jpeg = reader.render(&geobox, &jpeg_plan).await.unwrap();

        assert_eq!(out_auto.path, RenderPath::Passthrough);
        assert_eq!(out_auto.content_type, "image/jpeg");
        assert_eq!(out_auto.bytes.as_ref(), payload);
        assert_eq!(out_auto.bytes, out_jpeg.bytes);
        assert_eq!(ctx.stats.passthrough_hits.load(Ordering::Relaxed), 2);
        assert_eq!(ctx.block_cache.hits.load(Ordering::Relaxed), 0);
        assert_eq!(ctx.block_cache.misses.load(Ordering::Relaxed), 0);

        // Guard 1: sparse empty internal tile (tile (0, 0) has byte_count=0) must NOT passthrough under Auto.
        let sparse_geobox =
            GeoBox::from_tms_tile(tms, tile.z, tile.x - 1, tile.y - 1, Some(tile_size)).unwrap();
        assert!(
            reader
                .try_auto_jpeg_passthrough(&sparse_geobox, &auto_plan)
                .await
                .unwrap()
                .is_none(),
            "sparse empty tile must not passthrough as opaque JPEG under Auto"
        );

        // Guard 2: partial-edge tile (raster height clipped short of full tile) must NOT passthrough.
        let mut partial_ifd = base_ifd.clone();
        partial_ifd.height = tile_size * 2 - 10;
        let partial_reader = CogReader::from_opened(
            Arc::clone(&ctx),
            Arc::new(OpenedCog::from_index(
                1002,
                "mem://auto_passthrough.tif",
                make_index(partial_ifd, None),
            )),
        );
        assert!(
            partial_reader
                .try_auto_jpeg_passthrough(&geobox, &auto_plan)
                .await
                .unwrap()
                .is_none(),
            "partial-edge tile must not passthrough under Auto"
        );

        // Guard 3: COG with nodata set must NOT passthrough.
        let nodata_reader = CogReader::from_opened(
            Arc::clone(&ctx),
            Arc::new(OpenedCog::from_index(
                1003,
                "mem://auto_passthrough.tif",
                make_index(base_ifd.clone(), Some(0.0)),
            )),
        );
        assert!(
            nodata_reader
                .try_auto_jpeg_passthrough(&geobox, &auto_plan)
                .await
                .unwrap()
                .is_none(),
            "COG with nodata must not passthrough under Auto"
        );

        // Guard 4: color_formula or non-identity rescale must NOT passthrough.
        let mut formula_plan = auto_plan.clone();
        formula_plan.color_formula = Some(cogzilla_kernel::ColorFormula::parse("gamma RGB 1.5").unwrap());
        assert!(
            reader
                .try_auto_jpeg_passthrough(&geobox, &formula_plan)
                .await
                .unwrap()
                .is_none(),
            "color_formula must disable Auto JPEG passthrough"
        );
        let mut rescaled_plan = auto_plan;
        rescaled_plan.style = RenderStyle::Rgb {
            bands_1based: [1, 2, 3],
            rescale_min: [10.0, 10.0, 10.0],
            rescale_max: [240.0, 240.0, 240.0],
        };
        assert!(
            reader
                .try_auto_jpeg_passthrough(&geobox, &rescaled_plan)
                .await
                .unwrap()
                .is_none(),
            "rescaled RGB must disable Auto JPEG passthrough"
        );
    }

    #[test]
    fn cog_reader_info_populates_crs_for_projected_geographic_utm_and_ungeoreferenced() {
        use cogzilla_io::MemoryByteStore;
        use cogzilla_proj::CrsModel;
        use cogzilla_raster::{Affine2D, SampleType};
        use cogzilla_tiff::{
            ByteOrder, CogIndex, Compression, GeoKeys, IfdMeta, PlanarConfig, Predictor,
        };

        let make_reader = |id: u64, is_georeferenced: bool, geo_keys: GeoKeys| {
            let pixel_to_crs = Affine2D {
                a: 10.0,
                b: 0.0,
                c: 500_000.0,
                d: 0.0,
                e: -10.0,
                f: 4_500_000.0,
            };
            let ifd = IfdMeta {
                width: 64,
                height: 64,
                tile_width: 64,
                tile_height: 64,
                tiles_across: 1,
                tiles_down: 1,
                samples_per_pixel: 1,
                sample_type: SampleType::Float32,
                compression: Compression::None,
                predictor: Predictor::None,
                planar_config: PlanarConfig::Chunky,
                photometric: 1,
                extra_samples: Vec::new(),
                jpeg_tables: None,
                mask_ifd: None,
                is_stripped: false,
                layout: cogzilla_tiff::BlockLayout {
                    tile_width: 64,
                    tile_height: 64,
                    sample_type: SampleType::Float32,
                    samples_per_pixel: 1,
                    planar_config: PlanarConfig::Chunky,
                    compression: Compression::None,
                    predictor: Predictor::None,
                    byte_order: ByteOrder::Little,
                    photometric: 1,
                    extra_samples: Vec::new(),
                    jpeg_tables: None,
                    is_stripped: false,
                    ycbcr: None,
                },
                pixel_to_crs,
                crs_to_pixel: pixel_to_crs.invert().unwrap(),
                gcp_poly: None,
                tile_offsets: vec![0].into_boxed_slice(),
                tile_byte_counts: vec![0].into_boxed_slice(),
            };
            let index = CogIndex {
                byte_order: ByteOrder::Little,
                is_bigtiff: false,
                is_georeferenced,
                has_geo_transform: is_georeferenced,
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
                scales: vec![1.0],
                offsets: vec![0.0],
                scales_f64: vec![1.0],
                offsets_f64: vec![0.0],
                band_metadata: vec![Vec::new()],
                band_descriptions: vec![String::new()],
                color_map: None,
                ifds: vec![ifd].into(),
            };
            let ctx = Arc::new(TilerContext::new(MemoryByteStore::new(), 1024 * 1024));
            let cog = Arc::new(OpenedCog::from_index(id, "mem://crs_test.tif", index));
            CogReader::from_opened(ctx, cog)
        };

        // EPSG:3857 (Web Mercator)
        let r_3857 = make_reader(
            2001,
            true,
            GeoKeys {
                model_type: Some(1),
                projected_cs_type: Some(3857),
                ..GeoKeys::default()
            },
        );
        assert_eq!(r_3857.info().crs, Some(CrsModel::Epsg3857));

        // EPSG:4326 (WGS84 Geographic)
        let r_4326 = make_reader(
            2002,
            true,
            GeoKeys {
                model_type: Some(2),
                geographic_type: Some(4326),
                ..GeoKeys::default()
            },
        );
        assert_eq!(r_4326.info().crs, Some(CrsModel::Geographic));

        // EPSG:32632 (WGS84 / UTM zone 32N)
        let r_utm = make_reader(
            2003,
            true,
            GeoKeys {
                model_type: Some(1),
                projected_cs_type: Some(32632),
                ..GeoKeys::default()
            },
        );
        assert!(
            matches!(r_utm.info().crs, Some(CrsModel::TransverseMercator(_))),
            "expected TransverseMercator for EPSG:32632, got {:?}",
            r_utm.info().crs
        );

        // Ungeoreferenced COG -> crs is None
        let r_none = make_reader(2004, false, GeoKeys::default());
        assert_eq!(r_none.info().crs, None);
    }

    #[tokio::test]
    async fn statistics_categorical_preserves_categories_and_histogram() {
        let w = 4u32;
        let h = 4u32;
        // 4x4 uint8 raster with categories: 1 (x6), 2 (x6), 3 (x4)
        let data: Vec<u8> = vec![
            1, 1, 1, 1, //
            1, 1, 2, 2, //
            2, 2, 2, 2, //
            3, 3, 3, 3, //
        ];
        let spec = GeoTiffSpec {
            width: w,
            height: h,
            bands: 1,
            sample: GeoTiffSample::U8,
            sample_format_tag: false,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: None,
            bbox: [0.0, 0.0, 4.0, 4.0],
            epsg: 4326,
        };
        let bytes = write_geotiff(&spec, |buf| buf.extend_from_slice(&data)).to_vec();
        let store = MemoryByteStore::new();
        store.insert("mem://cat.tif", bytes);
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://cat.tif").await.unwrap();

        let mut opts = DatasetStatsOpts::default();
        opts.stats.categorical = true;

        let stats = reader.statistics(&opts).await.unwrap();
        let b1 = stats.bands.get("b1").expect("b1 stats present");

        let cats = b1
            .categories
            .as_ref()
            .expect("categories must be preserved when categorical=true");
        assert_eq!(cats.get("1").and_then(|v| v.as_u64()), Some(6));
        assert_eq!(cats.get("2").and_then(|v| v.as_u64()), Some(6));
        assert_eq!(cats.get("3").and_then(|v| v.as_u64()), Some(4));
        assert!(
            matches!(b1.histogram, cogzilla_zonal::BandHistogram::Categorical(_)),
            "expected categorical histogram, got {:?}",
            b1.histogram
        );

        // Verify parity with direct JSON statistics output (GET /cog/statistics?categorical=true).
        let direct_json = compute_statistics_with_options_and_ortho(
            &reader.ctx,
            &reader.cog,
            opts.max_size,
            None,
            opts.unscale,
            None,
            &opts.stats,
            &opts.ortho,
        )
        .await
        .unwrap();
        assert_eq!(
            b1.to_json().get("categories"),
            direct_json["b1"].get("categories")
        );
        assert_eq!(
            b1.to_json().get("histogram"),
            direct_json["b1"].get("histogram")
        );
    }

    #[tokio::test]
    async fn statistics_nodata_override_replaces_declared_file_nodata() {
        let w = 4u32;
        let h = 4u32;
        // File declares nodata = -9999.0.
        // Pixels: 4x (-9999.0), 4x (0.0), 4x (10.0), 4x (20.0).
        let vals: [f32; 16] = [
            -9999.0, -9999.0, -9999.0, -9999.0, //
            0.0, 0.0, 0.0, 0.0, //
            10.0, 10.0, 10.0, 10.0, //
            20.0, 20.0, 20.0, 20.0, //
        ];
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let spec = GeoTiffSpec {
            width: w,
            height: h,
            bands: 1,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata: Some("-9999"),
            bbox: [0.0, 0.0, 4.0, 4.0],
            epsg: 4326,
        };
        let bytes = write_geotiff(&spec, |buf| buf.extend_from_slice(&raw)).to_vec();
        let store = MemoryByteStore::new();
        store.insert("mem://nd_override.tif", bytes);
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://nd_override.tif").await.unwrap();

        // Without override: -9999.0 is masked (4 masked, 12 valid: 0, 10, 20).
        let base = reader
            .statistics(&DatasetStatsOpts::default())
            .await
            .unwrap();
        let base_json = base.bands["b1"].to_json();
        assert_eq!(base_json["valid_pixels"].as_u64(), Some(12));
        assert_eq!(base_json["masked_pixels"].as_u64(), Some(4));
        assert_eq!(base_json["min"].as_f64(), Some(0.0));

        // With nodata_override = Some(0.0): 0.0 replaces -9999.0 as nodata
        // (matching GET /cog/statistics?nodata=0 via with_nodata).
        // So 0.0 is masked (4 masked) and -9999.0 is valid (12 valid, min == -9999.0).
        let opts = DatasetStatsOpts {
            nodata_override: Some(0.0),
            ..Default::default()
        };
        let overridden = reader.statistics(&opts).await.unwrap();
        let ov_json = overridden.bands["b1"].to_json();
        assert_eq!(ov_json["valid_pixels"].as_u64(), Some(12));
        assert_eq!(ov_json["masked_pixels"].as_u64(), Some(4));
        assert_eq!(ov_json["min"].as_f64(), Some(-9999.0));
        assert_eq!(ov_json["max"].as_f64(), Some(20.0));

        // Exact parity with server path (`with_nodata` + `compute_statistics_with_options_and_ortho`).
        let server_cog = reader.ctx.store.with_nodata(&reader.cog, Some(0.0));
        let server_json = compute_statistics_with_options_and_ortho(
            &reader.ctx,
            &server_cog,
            opts.max_size,
            None,
            opts.unscale,
            None,
            &opts.stats,
            &opts.ortho,
        )
        .await
        .unwrap();
        assert_eq!(ov_json["valid_pixels"], server_json["b1"]["valid_pixels"]);
        assert_eq!(ov_json["masked_pixels"], server_json["b1"]["masked_pixels"]);
        assert_eq!(ov_json["min"], server_json["b1"]["min"]);
        assert_eq!(ov_json["max"], server_json["b1"]["max"]);
        assert_eq!(ov_json["sum"], server_json["b1"]["sum"]);
    }

    #[test]
    fn try_info_reports_explicit_errors_for_unsupported_crs_and_missing_bounds() {
        let make_cog = |id: u64, is_georeferenced: bool, geo_keys: cogzilla_tiff::GeoKeys| {
            let pixel_to_crs = cogzilla_tiff::Affine2D::from_gdal([10.0, 0.5, 0.0, 20.0, 0.0, -0.5]);
            let ifd = cogzilla_tiff::IfdMeta {
                width: 16,
                height: 16,
                tile_width: 16,
                tile_height: 16,
                tiles_across: 1,
                tiles_down: 1,
                samples_per_pixel: 1,
                sample_type: SampleType::Uint8,
                planar_config: cogzilla_tiff::PlanarConfig::Chunky,
                compression: cogzilla_tiff::Compression::None,
                predictor: cogzilla_tiff::Predictor::None,
                photometric: 1,
                extra_samples: vec![],
                is_stripped: false,
                layout: cogzilla_tiff::BlockLayout {
                    tile_width: 16,
                    tile_height: 16,
                    sample_type: SampleType::Uint8,
                    samples_per_pixel: 1,
                    planar_config: cogzilla_tiff::PlanarConfig::Chunky,
                    compression: cogzilla_tiff::Compression::None,
                    predictor: cogzilla_tiff::Predictor::None,
                    byte_order: cogzilla_tiff::ByteOrder::Little,
                    photometric: 1,
                    extra_samples: vec![],
                    jpeg_tables: None,
                    is_stripped: false,
                    ycbcr: None,
                },
                tile_offsets: vec![0].into_boxed_slice(),
                tile_byte_counts: vec![256].into_boxed_slice(),
                jpeg_tables: None,
                pixel_to_crs,
                crs_to_pixel: pixel_to_crs.invert().unwrap(),
                gcp_poly: None,
                mask_ifd: None,
            };
            let index = cogzilla_tiff::CogIndex {
                byte_order: cogzilla_tiff::ByteOrder::Little,
                is_bigtiff: false,
                main_ifd_offset: 8,
                ifd_offsets: vec![8],
                geo_keys,
                nodata: None,
                nodata_f64: None,
                nodata_i64: None,
                nodata_u64: None,
                nodata_raw: None,
                color_map: None,
                scales: vec![1.0],
                offsets: vec![0.0],
                scales_f64: vec![1.0],
                offsets_f64: vec![0.0],
                band_descriptions: vec![],
                band_metadata: vec![],
                is_georeferenced,
                has_geo_transform: is_georeferenced,
                has_rpc: false,
                rpc: None,
                gcp_residual_px: None,
                ifds: vec![ifd].into(),
            };
            Arc::new(OpenedCog::from_index(id, "mem://try_info.tif", index))
        };

        let ctx = Arc::new(TilerContext::new(MemoryByteStore::new(), 1024 * 1024));

        // 1. Valid EPSG:4326 COG -> Ok with exact bounds and Geographic CRS.
        let ok_cog = make_cog(
            3001,
            true,
            cogzilla_tiff::GeoKeys {
                model_type: Some(2),
                geographic_type: Some(4326),
                ..cogzilla_tiff::GeoKeys::default()
            },
        );
        let ok_reader = CogReader::from_opened(Arc::clone(&ctx), ok_cog);
        let ok_info = ok_reader.try_info().expect("valid COG try_info");
        assert_eq!(ok_info.crs, Some(CrsModel::Geographic));
        assert_eq!(ok_info.bounds_wgs84, [10.0, 12.0, 18.0, 20.0]);

        // 2. Ungeoreferenced COG -> explicit BadRequest error (never silent [-180, -90, 180, 90]).
        let ungeo_cog = make_cog(3002, false, cogzilla_tiff::GeoKeys::default());
        let ungeo_reader = CogReader::from_opened(Arc::clone(&ctx), Arc::clone(&ungeo_cog));
        let ungeo_err = ungeo_reader
            .try_info()
            .expect_err("ungeoreferenced COG try_info must fail");
        assert!(
            matches!(ungeo_err, TilerError::BadRequest(_)),
            "expected BadRequest for ungeoreferenced COG, got {ungeo_err:?}"
        );

        // 3. Unsupported CRS code -> explicit Proj error (never silent EPSG:4326).
        let bad_crs_cog = make_cog(
            3003,
            true,
            cogzilla_tiff::GeoKeys {
                model_type: Some(1),
                projected_cs_type: Some(65000),
                ..cogzilla_tiff::GeoKeys::default()
            },
        );
        let bad_crs_reader = CogReader::from_opened(Arc::clone(&ctx), Arc::clone(&bad_crs_cog));
        let crs_err = bad_crs_reader
            .try_info()
            .expect_err("unsupported CRS try_info must fail");
        assert!(
            matches!(crs_err, TilerError::Proj(_)),
            "expected Proj error for unsupported EPSG, got {crs_err:?}"
        );

        // 4. MultiCogReader::try_info propagates the same explicit errors.
        let multi_empty = crate::MultiCogReader::new(Arc::clone(&ctx), vec![]);
        assert!(matches!(multi_empty.try_info(), Err(TilerError::BadRequest(_))));

        let multi_ungeo = crate::MultiCogReader::new(Arc::clone(&ctx), vec![ungeo_cog]);
        assert!(matches!(multi_ungeo.try_info(), Err(TilerError::BadRequest(_))));

        let multi_bad_crs = crate::MultiCogReader::new(ctx, vec![bad_crs_cog]);
        assert!(matches!(multi_bad_crs.try_info(), Err(TilerError::Proj(_))));
    }

    fn make_2band_wgs84_cog_bytes(w: u32, h: u32, nodata: Option<&str>) -> Vec<u8> {
        let mut raw = Vec::with_capacity((w * h * 2 * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                // Pixel (0, 0) carries -9999.0 when nodata is configured; otherwise deterministic ramp.
                let (v1, v2) = if nodata.is_some() && x == 0 && y == 0 {
                    (-9999.0f32, -9999.0f32)
                } else {
                    ((y * 10 + x) as f32, 100.0 + (y * 10 + x) as f32)
                };
                raw.extend_from_slice(&v1.to_le_bytes());
                raw.extend_from_slice(&v2.to_le_bytes());
            }
        }
        let spec = GeoTiffSpec {
            width: w,
            height: h,
            bands: 2,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Chunky,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[],
            nodata,
            bbox: [0.0, 0.0, w as f64, h as f64],
            epsg: 4326,
        };
        write_geotiff(&spec, |buf| buf.extend_from_slice(&raw)).to_vec()
    }

    #[tokio::test]
    async fn cog_reader_open_valid_invalid_truncated_and_missing() {
        let valid_bytes = make_2band_wgs84_cog_bytes(8, 8, None);
        let truncated = valid_bytes[..valid_bytes.len().min(32)].to_vec();

        let store = MemoryByteStore::new();
        store.insert("mem://valid.tif", valid_bytes);
        store.insert("mem://garbage.tif", b"not a valid geotiff header".to_vec());
        store.insert("mem://truncated.tif", truncated);
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));

        // Valid GeoTIFF opens cleanly
        let reader = CogReader::open(ctx.clone(), "mem://valid.tif").await.unwrap();
        assert_eq!(reader.info().width, 8);

        // Missing object fails
        assert!(CogReader::open(ctx.clone(), "mem://does_not_exist.tif").await.is_err());

        // Invalid/garbage bytes fail
        assert!(CogReader::open(ctx.clone(), "mem://garbage.tif").await.is_err());

        // Truncated bytes fail
        assert!(CogReader::open(ctx, "mem://truncated.tif").await.is_err());
    }

    #[tokio::test]
    async fn cog_reader_info_reports_dimensions_bounds_nodata_and_zoom_range() {
        let store = MemoryByteStore::new();
        store.insert(
            "mem://info.tif",
            make_2band_wgs84_cog_bytes(8, 8, Some("-9999")),
        );
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://info.tif").await.unwrap();

        let info = reader.info();
        assert_eq!(info.width, 8);
        assert_eq!(info.height, 8);
        assert_eq!(info.band_count, 2);
        assert_eq!(info.sample_type, SampleType::Float32);
        assert_eq!(info.nodata, Some(-9999.0));
        assert_eq!(info.crs, Some(CrsModel::Geographic));
        assert!(info.minzoom <= info.maxzoom);
        assert!((info.bounds_wgs84[0] - 0.0).abs() < 1e-6);
        assert!((info.bounds_wgs84[1] - 0.0).abs() < 1e-6);
        assert!((info.bounds_wgs84[2] - 8.0).abs() < 1e-6);
        assert!((info.bounds_wgs84[3] - 8.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn cog_reader_read_windowing_and_band_subsetting() {
        let store = MemoryByteStore::new();
        store.insert("mem://win.tif", make_2band_wgs84_cog_bytes(8, 8, None));
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://win.tif").await.unwrap();

        // Full-extent 8x8 read
        let full_box = GeoBox::from_bbox([0.0, 0.0, 8.0, 8.0], CrsModel::Geographic, 8, 8).unwrap();
        let full = reader.read(&full_box, &ReadOpts::default()).await.unwrap();
        assert_eq!((full.bands(), full.height(), full.width()), (2, 8, 8));
        let b0 = full.band_f32_slice(0).expect("f32 band 0");
        let b1 = full.band_f32_slice(1).expect("f32 band 1");
        assert!((b0[0] - 0.0).abs() < 1e-5);
        assert!((b1[0] - 100.0).abs() < 1e-5);
        assert!((b0[7 * 8 + 7] - 77.0).abs() < 1e-5);
        assert!((b1[7 * 8 + 7] - 177.0).abs() < 1e-5);

        // Sub-window [2, 2, 6, 6] at 4x4 with band 2 only
        let sub_box = GeoBox::from_bbox([2.0, 2.0, 6.0, 6.0], CrsModel::Geographic, 4, 4).unwrap();
        let opts = ReadOpts {
            bands: BandSelection::Indices(vec![2]),
            ..ReadOpts::default()
        };
        let sub = reader.read(&sub_box, &opts).await.unwrap();
        assert_eq!((sub.bands(), sub.height(), sub.width()), (1, 4, 4));
        let sub_b0 = sub.band_f32_slice(0).expect("f32 sub band 0");
        // Top-left of [2, 2, 6, 6] is lon=2.5, lat=5.5 => col=2, row=2 => band 2 = 122.0
        assert!((sub_b0[0] - 122.0).abs() < 1e-5, "got {}", sub_b0[0]);
        // Bottom-right of [2, 2, 6, 6] is lon=5.5, lat=2.5 => col=5, row=5 => band 2 = 155.0
        assert!((sub_b0[15] - 155.0).abs() < 1e-5, "got {}", sub_b0[15]);
    }

    #[tokio::test]
    async fn cog_reader_point_in_bounds_out_of_bounds_and_nodata() {
        let store = MemoryByteStore::new();
        store.insert(
            "mem://pt.tif",
            make_2band_wgs84_cog_bytes(8, 8, Some("-9999")),
        );
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://pt.tif").await.unwrap();

        // In-bounds pixel (col=3, row=2) -> lon=3.5, lat=5.5 -> band1=23.0, band2=123.0
        let pt = reader.point(3.5, 5.5, &PointOpts::default()).await.unwrap();
        assert_eq!(pt.values.len(), 2);
        assert!((pt.values[0].unwrap() - 23.0).abs() < 1e-5);
        assert!((pt.values[1].unwrap() - 123.0).abs() < 1e-5);

        // Nodata pixel (col=0, row=0) -> lon=0.5, lat=7.5 -> masked as None
        let nd_pt = reader.point(0.5, 7.5, &PointOpts::default()).await.unwrap();
        assert_eq!(nd_pt.values, vec![None, None]);

        // Out-of-bounds point returns NotFound
        let oob = reader.point(50.0, 50.0, &PointOpts::default()).await;
        assert!(matches!(oob, Err(TilerError::NotFound(_))), "got {oob:?}");

        // Non-finite longitude returns NotFound
        let bad_lon = reader.point(f64::NAN, 4.0, &PointOpts::default()).await;
        assert!(matches!(bad_lon, Err(TilerError::NotFound(_))), "got {bad_lon:?}");
    }

    #[tokio::test]
    async fn cog_reader_scale_offset_unscale_and_nodata_override() {
        let store = MemoryByteStore::new();
        store.insert(
            "mem://scale.tif",
            make_2band_wgs84_cog_bytes(8, 8, Some("-9999")),
        );
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let opened = ctx.open_cog("mem://scale.tif").await.unwrap();

        // Attach scale=0.5, offset=10.0 to band 1 and scale=2.0, offset=-5.0 to band 2
        let mut idx = (*opened.index).clone();
        idx.scales = vec![0.5, 2.0];
        idx.offsets = vec![10.0, -5.0];
        idx.scales_f64 = vec![0.5, 2.0];
        idx.offsets_f64 = vec![10.0, -5.0];
        let scaled_cog = Arc::new(OpenedCog::from_index(opened.id, opened.uri.clone(), idx));
        let reader = CogReader::from_opened(ctx, scaled_cog);

        // normalize_nodata_override collapses matching file nodata (-9999.0) to None,
        // while keeping distinct overrides
        assert_eq!(normalize_nodata_override(&reader.cog, Some(-9999.0)), None);
        assert_eq!(normalize_nodata_override(&reader.cog, Some(23.0)), Some(23.0));

        // Raw point at (col=3, row=2) -> (23.0, 123.0)
        let raw_pt = reader.point(3.5, 5.5, &PointOpts::default()).await.unwrap();
        assert!((raw_pt.values[0].unwrap() - 23.0).abs() < 1e-5);
        assert!((raw_pt.values[1].unwrap() - 123.0).abs() < 1e-5);

        // Unscaled point -> (23.0 * 0.5 + 10.0 = 21.5, 123.0 * 2.0 - 5.0 = 241.0)
        let unscaled_pt = reader
            .point(
                3.5,
                5.5,
                &PointOpts {
                    unscale: true,
                    ..PointOpts::default()
                },
            )
            .await
            .unwrap();
        assert!((unscaled_pt.values[0].unwrap() - 21.5).abs() < 1e-5);
        assert!((unscaled_pt.values[1].unwrap() - 241.0).abs() < 1e-5);

        // Unscaled read() applies the same scale/offset
        let sub_box = GeoBox::from_bbox([3.0, 5.0, 4.0, 6.0], CrsModel::Geographic, 1, 1).unwrap();
        let unscaled_buf = reader
            .read(
                &sub_box,
                &ReadOpts {
                    unscale: true,
                    ..ReadOpts::default()
                },
            )
            .await
            .unwrap();
        let u_b0 = unscaled_buf.band_f32_slice(0).expect("f32 unscaled band 0");
        let u_b1 = unscaled_buf.band_f32_slice(1).expect("f32 unscaled band 1");
        assert!((u_b0[0] - 21.5).abs() < 1e-4, "got {}", u_b0[0]);
        assert!((u_b1[0] - 241.0).abs() < 1e-4, "got {}", u_b1[0]);

        // nodata_override = Some(23.0) masks band 1 at (3.5, 5.5) while leaving band 2 valid
        let nd_ov = reader
            .point(
                3.5,
                5.5,
                &PointOpts {
                    nodata_override: Some(23.0),
                    ..PointOpts::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(nd_ov.values[0], None);
        assert!((nd_ov.values[1].unwrap() - 123.0).abs() < 1e-5);
    }

    #[tokio::test]
    async fn cog_reader_read_respects_south_up_and_rotated_geobox_affines() {
        use cogzilla_raster::Affine2D;
        use cogzilla_tiff::geotiff::{
            GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f64_with_nodata_and_options,
        };

        // 4x4 geographic COG covering lon [0, 4], lat [0, 4] (1 deg/px, north-up):
        // source pixel (col=c, row=r) has center (c + 0.5, 4 - (r + 0.5)) and value r * 10 + c.
        let mut vals = Vec::with_capacity(16);
        for r in 0..4u32 {
            for c in 0..4u32 {
                vals.push((r * 10 + c) as f64);
            }
        }
        let tiff = write_geotiff_typed_f64_with_nodata_and_options(
            &vals,
            1,
            SampleType::Float32,
            None,
            GeoTiffGridSpec {
                width: 4,
                height: 4,
                bbox: [0.0, 0.0, 4.0, 4.0],
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        );
        let store = cogzilla_io::MemoryByteStore::new();
        store.insert("mem://ramp.tif", tiff.to_vec());
        let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let reader = CogReader::open(ctx, "mem://ramp.tif").await.unwrap();

        let opts = ReadOpts {
            resample: ResampleMode::Nearest,
            ..ReadOpts::default()
        };

        // 1. South-up GeoBox: x = col, y = row (row 0 is southern edge y=0.5 -> source row 3).
        let south_up = GeoBox::new(
            CrsModel::Geographic,
            Affine2D { a: 1.0, b: 0.0, c: 0.0, d: 0.0, e: 1.0, f: 0.0 },
            4,
            4,
        )
        .unwrap();
        let buf_su = reader.read(&south_up, &opts).await.unwrap();
        assert_eq!(buf_su.geobox.affine, south_up.affine);
        let su_data = buf_su.band_f32_slice(0).unwrap();
        for r in 0..4usize {
            for c in 0..4usize {
                let expected = ((3 - r) * 10 + c) as f32;
                let got = su_data[r * 4 + c];
                assert!(
                    (got - expected).abs() < 1e-4,
                    "south-up ({c}, {r}): expected {expected}, got {got}"
                );
            }
        }

        // 2. 90-degree rotated (transposed) GeoBox:
        //    x = row, y = 4 - col (so output (col, row) samples source (row, col)).
        let rotated = GeoBox::new(
            CrsModel::Geographic,
            Affine2D { a: 0.0, b: 1.0, c: 0.0, d: -1.0, e: 0.0, f: 4.0 },
            4,
            4,
        )
        .unwrap();
        let buf_rot = reader.read(&rotated, &opts).await.unwrap();
        assert_eq!(buf_rot.geobox.affine, rotated.affine);
        let rot_data = buf_rot.band_f32_slice(0).unwrap();
        for r in 0..4usize {
            for c in 0..4usize {
                // pixel center (c + 0.5, r + 0.5) -> lon = r + 0.5 (src col = r), lat = 4 - (c + 0.5) (src row = c)
                let expected = (c * 10 + r) as f32;
                let got = rot_data[r * 4 + c];
                assert!(
                    (got - expected).abs() < 1e-4,
                    "rotated ({c}, {r}): expected {expected}, got {got}"
                );
            }
        }

        // 3. Degenerate GeoBox is rejected before any I/O.
        let bad = GeoBox {
            crs: CrsModel::Geographic,
            affine: Affine2D { a: 0.0, b: 0.0, c: 0.0, d: 0.0, e: -1.0, f: 4.0 },
            width: 4,
            height: 4,
            epsg: Some(4326),
        };
        assert!(matches!(
            reader.read(&bad, &opts).await,
            Err(TilerError::BadRequest(_))
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn cog_reader_render_geotiff_roundtrips_south_up_and_rotated_ramps_with_mask_and_overviews() {
        use cogzilla_raster::Affine2D;
        use cogzilla_tiff::geotiff::{
            GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f64_with_nodata_and_options,
        };

        // 4x4 geographic ramp COG over [0, 0, 4, 4] (1 deg/px, north-up), with pixel (0, 0) = NaN
        // to exercise internal 1-bit transparency mask preservation alongside affine placement.
        let mut vals = Vec::with_capacity(16);
        for r in 0..4u32 {
            for c in 0..4u32 {
                if r == 0 && c == 0 {
                    vals.push(f64::NAN);
                } else {
                    vals.push((r * 10 + c) as f64);
                }
            }
        }
        let src_tiff = write_geotiff_typed_f64_with_nodata_and_options(
            &vals,
            1,
            SampleType::Float32,
            None,
            GeoTiffGridSpec {
                width: 4,
                height: 4,
                bbox: [0.0, 0.0, 4.0, 4.0],
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        );
        let store = cogzilla_io::MemoryByteStore::new();
        store.insert("mem://ramp_src.tif", src_tiff.to_vec());
        let ctx = Arc::new(TilerContext::new(store.clone(), 4 * 1024 * 1024));
        let reader = CogReader::open(Arc::clone(&ctx), "mem://ramp_src.tif")
            .await
            .unwrap();

        let north_up = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::Geographic, 4, 4).unwrap();
        let south_up = GeoBox::new(
            CrsModel::Geographic,
            Affine2D { a: 1.0, b: 0.0, c: 0.0, d: 0.0, e: 1.0, f: 0.0 },
            4,
            4,
        )
        .unwrap();
        let rotated = GeoBox::new(
            CrsModel::Geographic,
            Affine2D { a: 0.0, b: 1.0, c: 0.0, d: -1.0, e: 0.0, f: 4.0 },
            4,
            4,
        )
        .unwrap();

        let style = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 40.0),
            colormap: ColormapName::Grayscale,
        };
        let gt_opts = GeoTiffWriteOptions::default();
        let mut plan = RenderPlan::new(style.clone(), TilerOutputFormat::GeoTiff(gt_opts));
        plan.resample = ResampleMode::Nearest;
        plan.return_mask = true;

        for (label, uri, target_gb) in [
            ("south_up", "mem://out_south_up.tif", &south_up),
            ("rotated", "mem://out_rotated.tif", &rotated),
        ] {
            let out = reader.render(target_gb, &plan).await.unwrap();
            store.insert(uri, out.bytes.to_vec());
            let reopened = CogReader::open(Arc::clone(&ctx), uri).await.unwrap();

            // 1. Written GeoTIFF preserves exact affine via ModelTransformationTag and internal mask IFD.
            let got_aff = reopened.cog.index.full_res().pixel_to_crs;
            let exp_aff = target_gb.affine;
            assert!(
                (got_aff.a - exp_aff.a).abs() < 1e-9
                    && (got_aff.b - exp_aff.b).abs() < 1e-9
                    && (got_aff.c - exp_aff.c).abs() < 1e-9
                    && (got_aff.d - exp_aff.d).abs() < 1e-9
                    && (got_aff.e - exp_aff.e).abs() < 1e-9
                    && (got_aff.f - exp_aff.f).abs() < 1e-9,
                "{label}: expected affine {exp_aff:?}, got {got_aff:?}"
            );
            assert!(
                reopened.cog.index.full_res().mask_ifd.is_some(),
                "{label}: expected internal 1-bit transparency mask IFD to be preserved"
            );

            // 2. Reading the re-opened affine GeoTIFF back onto the original north-up grid
            //    recovers the exact source ramp and masked NaN pixel.
            let roundtrip = reopened
                .read(
                    &north_up,
                    &ReadOpts { resample: ResampleMode::Nearest, ..ReadOpts::default() },
                )
                .await
                .unwrap();
            let rt_data = roundtrip.band_f32_slice(0).unwrap();
            assert!(rt_data[0].is_nan(), "{label}: pixel (0,0) should remain masked/NaN");
            match &roundtrip.mask {
                RasterMask::AlphaU8(alpha) => {
                    assert_eq!(alpha[0], 0, "{label}: decoded mask bit at masked pixel (0,0) must be 0");
                    assert_ne!(alpha[1], 0, "{label}: decoded mask bit at valid pixel (1,0) must be non-zero");
                }
                other => panic!("{label}: expected RasterMask::AlphaU8, got {other:?}"),
            }
            for r in 0..4usize {
                for c in 0..4usize {
                    if r == 0 && c == 0 {
                        continue;
                    }
                    let expected = (r * 10 + c) as f32;
                    let got = rt_data[r * 4 + c];
                    assert!(
                        (got - expected).abs() < 1e-4,
                        "{label} round-trip ({c}, {r}): expected {expected}, got {got}"
                    );
                }
            }
        }

        // 3. Tiled + overviews + internal mask on a 32x32 rotated grid preserves overviews & mask
        //    and produces accurate downsampled overview pixels.
        let rotated_32 = GeoBox::new(
            CrsModel::Geographic,
            Affine2D { a: 0.0, b: 0.125, c: 0.0, d: -0.125, e: 0.0, f: 4.0 },
            32,
            32,
        )
        .unwrap();
        let mut plan_ov = RenderPlan::new(
            style.clone(),
            TilerOutputFormat::GeoTiff(GeoTiffWriteOptions {
                tile_size: Some(16),
                overviews: true,
                ..GeoTiffWriteOptions::default()
            }),
        );
        plan_ov.resample = ResampleMode::Nearest;
        plan_ov.return_mask = true;
        let out_ov = reader.render(&rotated_32, &plan_ov).await.unwrap();
        store.insert("mem://out_rot_ov.tif", out_ov.bytes.to_vec());
        let reopened_ov = CogReader::open(Arc::clone(&ctx), "mem://out_rot_ov.tif")
            .await
            .unwrap();
        assert!(
            reopened_ov.cog.index.full_res().mask_ifd.is_some(),
            "tiled+overviews rotated GeoTIFF must preserve internal mask IFD"
        );
        assert!(
            reopened_ov.cog.index.ifds.len() >= 2,
            "tiled+overviews rotated GeoTIFF must preserve overview IFDs, got {} IFDs",
            reopened_ov.cog.index.ifds.len()
        );
        // Sample at 16x16 (selecting the 2x overview IFD) back onto the north-up extent and verify
        // a known interior pixel value (at north-up col=10, row=10 -> source pixel (2, 2) = 22.0).
        let north_up_16 =
            GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::Geographic, 16, 16).unwrap();
        let ov_read = reopened_ov
            .read(
                &north_up_16,
                &ReadOpts { resample: ResampleMode::Nearest, ..ReadOpts::default() },
            )
            .await
            .unwrap();
        let ov_vals = ov_read.band_f32_slice(0).unwrap();
        let ov_px = ov_vals[10 * 16 + 10];
        assert!(
            (ov_px - 22.0).abs() < 1e-4,
            "rotated GeoTIFF 2x overview pixel (10, 10): expected 22.0, got {ov_px}"
        );

        // 4. Oversized (>4096) GeoTIFF dimensions fail fast with BadRequest instead of misaligning rows.
        let oversized =
            GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::Geographic, 4097, 2).unwrap();
        let err = reader.render(&oversized, &plan).await.unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(_)),
            "expected BadRequest for 4097x2 GeoTIFF, got {err:?}"
        );

        // 5. Invalid GeoTIFF write options (non-multiple-of-16 tile_size) return BadRequest without panicking.
        let bad_tile_plan = RenderPlan::new(
            RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 100.0),
                colormap: ColormapName::Grayscale,
            },
            TilerOutputFormat::GeoTiff(GeoTiffWriteOptions {
                tile_size: Some(15),
                ..GeoTiffWriteOptions::default()
            }),
        );
        let err = reader.render(&rotated_32, &bad_tile_plan).await.unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(_)),
            "expected BadRequest for tile_size=15 GeoTIFF, got {err:?}"
        );
    }

    #[tokio::test]
    async fn render_with_receipt_reports_non_xyz_bbox_gpu_decisions() {
        use crate::dispatch::{ExecutionReceipt, GpuDecision};
        use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

        let store = MemoryByteStore::new();
        let cog_bytes = cogzilla_tiff::geotiff::write_geotiff_typed_f32_chw_with_options(
            &(0..16 * 16)
                .flat_map(|i| (i as f32).to_le_bytes())
                .collect::<Vec<u8>>(),
            SampleType::Float32,
            None,
            None,
            |v| v,
            cogzilla_tiff::geotiff::GeoTiffGridSpec {
                width: 16,
                height: 16,
                bbox: [0.0, 0.0, 4.0, 4.0],
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        );
        store.insert("mem://receipt_bbox.tif", cog_bytes.to_vec());

        let geobox = GeoBox::from_bbox([0.0, 0.0, 4.0, 4.0], CrsModel::Geographic, 16, 16).unwrap();
        let style = RenderStyle::SingleBand {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        };
        let plans = [
            RenderPlan::new(style.clone(), TilerOutputFormat::Raster(OutputFormat::RawRgba)),
            RenderPlan::new(
                style,
                TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
            ),
        ];

        // 1. Absent GPU backend -> FusedCpu / NotAttempted.
        let mut ctx_no_gpu = TilerContext::new(store.clone(), 1024 * 1024);
        ctx_no_gpu.gpu = None;
        let reader_no_gpu = CogReader::open(Arc::new(ctx_no_gpu), "mem://receipt_bbox.tif")
            .await
            .unwrap();
        for plan in &plans {
            let (out, receipt) = reader_no_gpu.render_with_receipt(&geobox, plan).await.unwrap();
            assert_eq!(receipt, ExecutionReceipt::fused_cpu(GpuDecision::NotAttempted));
            assert_eq!(out.path, RenderPath::FusedCpu);
        }

        // 2. Initialized GPU backend: PolicyOverride::Never -> Declined; PolicyOverride::Always -> Gpu.
        #[cfg(feature = "gpu")]
        {
            let gpu_arc = match crate::gpu::GpuBackend::try_init(8 * 1024 * 1024) {
                Some(g) => g,
                None => {
                    assert!(
                        std::env::var_os("COGZILLA_REQUIRE_GPU").is_none(),
                        "COGZILLA_REQUIRE_GPU is set but GPU backend failed to initialize"
                    );
                    return;
                }
            };
            let mut gpu = Arc::try_unwrap(gpu_arc).expect("fresh unique GpuBackend");
            gpu.policy.override_mode = cogzilla_gpu::PolicyOverride::Never;
            let mut ctx_never = TilerContext::new(store.clone(), 1024 * 1024);
            ctx_never.gpu = Some(Arc::new(gpu));
            let reader_never = CogReader::open(Arc::new(ctx_never), "mem://receipt_bbox.tif")
                .await
                .unwrap();
            for plan in &plans {
                let (out, receipt) = reader_never.render_with_receipt(&geobox, plan).await.unwrap();
                assert_eq!(receipt, ExecutionReceipt::fused_cpu(GpuDecision::Declined));
                assert_eq!(out.path, RenderPath::FusedCpu);
            }

            let mut gpu = Arc::try_unwrap(
                crate::gpu::GpuBackend::try_init(8 * 1024 * 1024).expect("gpu init"),
            )
            .expect("fresh unique GpuBackend");
            gpu.policy.override_mode = cogzilla_gpu::PolicyOverride::Always;
            let mut ctx_always = TilerContext::new(store, 1024 * 1024);
            ctx_always.gpu = Some(Arc::new(gpu));
            let reader_always = CogReader::open(Arc::new(ctx_always), "mem://receipt_bbox.tif")
                .await
                .unwrap();
            for plan in &plans {
                let (out, receipt) = reader_always.render_with_receipt(&geobox, plan).await.unwrap();
                assert_eq!(receipt, ExecutionReceipt::gpu());
                assert_eq!(out.path, RenderPath::Gpu);
            }
        }
    }
}
