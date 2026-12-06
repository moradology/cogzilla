//! `CogReader<S>` implementing [`DatasetReader`] with zero-copy contiguous `(C, H, W)`
//! `read(&GeoBox, &ReadOpts)` and zero-decode passthrough / fused SIMD+GPU `render(&GeoBox, &RenderPlan)`.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;

#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
use bytes::Bytes;
use cogzilla_codec::AlignedF32Slab;
use cogzilla_io::{MaybeSend, OpenedCog};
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
    ContourExtractSpec as VectorContourSpec, extract_vector_geojson, extract_vector_mvt,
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
        render_cog_slice_with_receipt(
            &self.ctx,
            std::slice::from_ref(&self.cog),
            geobox,
            plan,
            CogRenderMode::Single,
        )
        .await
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

/// Compute the sampling [`GeoBox`] for vector extraction, expanding to `(W + 1) x (H + 1)`
/// exact tile-corner vertices when `corner_lattice` is enabled for contours/isobands.
#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
pub(crate) fn vector_sample_geobox(
    target_geobox: &GeoBox,
    mode: VectorExtractMode,
    corner_lattice: bool,
) -> Result<GeoBox, TilerError> {
    let bbox = crate::plan::grid::ValidatedGrid::try_new(target_geobox)?
        .require_axis_aligned("vector extraction")?;
    let (w, h) = (target_geobox.width, target_geobox.height);
    let (out_bbox, out_w, out_h) = if corner_lattice && mode != VectorExtractMode::Polygonize {
        let w_verts = w
            .checked_add(1)
            .ok_or_else(|| TilerError::BadRequest("corner_lattice width overflow".into()))?;
        let h_verts = h
            .checked_add(1)
            .ok_or_else(|| TilerError::BadRequest("corner_lattice height overflow".into()))?;
        let (dx, dy) = (
            (bbox[2] - bbox[0]) / f64::from(w),
            (bbox[3] - bbox[1]) / f64::from(h),
        );
        (
            [
                bbox[0] - 0.5 * dx,
                bbox[1] - 0.5 * dy,
                bbox[2] + 0.5 * dx,
                bbox[3] + 0.5 * dy,
            ],
            w_verts,
            h_verts,
        )
    } else {
        (bbox, w, h)
    };
    GeoBox::from_bbox(out_bbox, target_geobox.crs.clone(), out_w, out_h).map_err(TilerError::from)
}

/// Caller-selected execution mode for [`render_cog_slice_with_receipt`].
///
/// Explicit mode selection (rather than `cogs.len() == 1`) ensures a 1-element `MultiCogReader`
/// preserves multi-reader north-up, nodata-override, and dispatch-path semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CogRenderMode {
    Single,
    Multi,
}

/// Shared `DatasetReader::render` pipeline for [`CogReader`] (`Single`) and [`MultiCogReader`] (`Multi`).
pub(crate) async fn render_cog_slice_with_receipt<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    raw_cogs: &[Arc<OpenedCog>],
    geobox: &GeoBox,
    plan: &RenderPlan,
    mode: CogRenderMode,
) -> Result<(EncodedOutput, crate::dispatch::ExecutionReceipt), TilerError> {
    use crate::output::product::ValidatedProduct;

    let (product, geobox) = crate::reader::prepare_render_target(geobox, plan)?;
    let grid = crate::plan::grid::ValidatedGrid::try_new(&geobox)?;
    if raw_cogs.is_empty() {
        return Err(TilerError::BadRequest(
            "MultiCogReader requires at least one COG".into(),
        ));
    }
    let cogs: Vec<Arc<OpenedCog>> = raw_cogs
        .iter()
        .map(|c| ctx.store.with_nodata(c, plan.nodata_override))
        .collect();
    let effective_nodata = match mode {
        CogRenderMode::Single => normalize_nodata_override(&cogs[0], plan.nodata_override),
        CogRenderMode::Multi => plan.nodata_override,
    };

    if matches!(
        product,
        ValidatedProduct::VectorMvt | ValidatedProduct::VectorGeoJson
    ) {
        #[cfg(target_arch = "wasm32")]
        return Err(TilerError::NotImplemented(
            "vector tile extraction is not enabled on wasm32".into(),
        ));
        #[cfg(not(target_arch = "wasm32"))]
        {
            let ctx_label = match mode {
                CogRenderMode::Single => "CogReader::render(Vector)",
                CogRenderMode::Multi => "MultiCogReader::render(Vector)",
            };
            let tile_bbox = grid.require_axis_aligned(ctx_label)?;
            let out =
                render_cog_vector(ctx, &cogs, &geobox, tile_bbox, plan, effective_nodata).await?;
            let receipt = crate::dispatch::ExecutionReceipt::from_render_path(out.path);
            return Ok((out, receipt));
        }
    }

    crate::reader::check_geotiff_render_dims(&geobox)?;
    let bbox = grid.envelope();
    let dst_affine = grid.general_affine();

    let raster_fmt = match product {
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
                let epsg = crate::reader::geobox_geotiff_epsg(&geobox)?;
                let req = crate::bbox::BboxRenderRequest {
                    bbox,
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
                };
                let (raw, receipt) = crate::bbox::render_bbox_style_with_ortho_and_affine(
                    ctx, &cogs, &req, dst_affine,
                )
                .await?;
                let nodata = if plan.unscale {
                    None
                } else {
                    plan.nodata_override
                        .or(cogs[0].index.nodata_f64)
                        .or_else(|| cogs[0].index.nodata.map(f64::from))
                };
                let out = crate::reader::encode_geotiff_f32_chw_output(
                    &geobox,
                    bbox,
                    epsg,
                    &raw,
                    SampleType::Float32,
                    nodata,
                    plan.return_mask,
                    gt_opts,
                    receipt.to_render_path(),
                )?;
                return Ok((out, receipt));
            }
        }
        ValidatedProduct::AutoVisual => {
            if mode == CogRenderMode::Single
                && let Some(out) = try_auto_jpeg_passthrough_inner(
                    ctx,
                    &cogs[0],
                    &geobox,
                    plan,
                    effective_nodata,
                )
                .await?
            {
                return Ok((out, crate::dispatch::ExecutionReceipt::passthrough()));
            }
            OutputFormat::Png
        }
        ValidatedProduct::Visual(fmt) | ValidatedProduct::Numeric(fmt) => fmt,
        ValidatedProduct::VectorMvt | ValidatedProduct::VectorGeoJson => {
            unreachable!("handled above")
        }
    };

    let fast_check = crate::plan::XyzFastPathCheck::from_plan(
        plan,
        raster_fmt,
        geobox.width,
        effective_nodata.is_some(),
        false,
    );
    let folded_style = fold_plan_unscale_for_cogs(&plan.style, plan.unscale, raster_fmt, &cogs);
    let eff_style: &RenderStyle = folded_style.as_deref().unwrap_or(&plan.style);

    if fast_check.can_use_fast_path() {
        let tile = match mode {
            CogRenderMode::Single => grid.webmercator_xyz(),
            CogRenderMode::Multi => {
                if crate::multi_cog::cogs_share_base_grid(&cogs) {
                    match_webmercator_xyz_tile(&geobox)
                } else {
                    None
                }
            }
        };
        if let Some(tile) = tile {
            let dispatch = TileDispatch {
                tile,
                tile_size: geobox.width,
                style: eff_style,
                resample: plan.resample,
                format: raster_fmt,
                unscale: plan.unscale,
            };
            let (bytes, receipt) = match mode {
                CogRenderMode::Single => {
                    ctx.render_tile_style_with_ortho_and_receipt(&cogs[0], dispatch, &plan.ortho)
                        .await?
                }
                CogRenderMode::Multi => {
                    let (bytes, path) = ctx
                        .render_multi_cog_tile_style_with_ortho_and_path(
                            &cogs,
                            dispatch,
                            &plan.ortho,
                        )
                        .await?;
                    (bytes, crate::dispatch::ExecutionReceipt::from_render_path(path))
                }
            };
            return Ok((
                EncodedOutput {
                    bytes,
                    content_type: raster_content_type(raster_fmt),
                    path: receipt.to_render_path(),
                },
                receipt,
            ));
        }
    }

    let req = crate::bbox::BboxRenderRequest {
        bbox,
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
    };
    let (bytes, receipt) =
        crate::bbox::render_bbox_style_with_ortho_and_affine(ctx, &cogs, &req, dst_affine).await?;
    Ok((
        EncodedOutput {
            bytes,
            content_type: raster_content_type(raster_fmt),
            path: receipt.to_render_path(),
        },
        receipt,
    ))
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
    pub(crate) geojson_crs: Option<&'a CrsModel>,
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
    let sample_geobox = vector_sample_geobox(geobox, *mode, *corner_lattice)?;
    let grid_vals = sample_cog_scalar_grid_with_ortho(
        ctx,
        cogs,
        &crate::vector::CogScalarGridRequest {
            render_bbox: sample_geobox.bounds(),
            grid_crs: &sample_geobox.crs,
            width: sample_geobox.width,
            height: sample_geobox.height,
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
            grid_w: sample_geobox.width,
            grid_h: sample_geobox.height,
            mode: *mode,
            spec,
            mvt_buffer: *mvt_buffer,
            corner_lattice: *corner_lattice,
            format: &plan.format,
            geojson_crs: None,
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
        geojson_crs,
    } = *params;
    let grid_bbox = target_geobox.bounds();
    let (w, h) = (grid_w as usize, grid_h as usize);
    let grid = if mode == VectorExtractMode::Polygonize {
        ContourGrid::from_pixel_classes(grid_bbox, w, h, grid_vals)
    } else if corner_lattice {
        ContourGrid::from_vertex_corners(grid_bbox, w, h, grid_vals)
    } else {
        ContourGrid::from_pixel_centers(grid_bbox, w, h, grid_vals)
    }
    .map_err(TilerError::BadRequest)?;
    let vec_spec = VectorContourSpec::from_opts(
        Some(f64::from(spec.increment)),
        spec.minz.map(f64::from),
        spec.maxz.map(f64::from),
    )?;
    let bytes = match format {
        TilerOutputFormat::Mvt => {
            extract_vector_mvt(&grid, clip_bbox, mode, &vec_spec, mvt_buffer)?
        }
        TilerOutputFormat::GeoJson => extract_vector_geojson(
            &grid,
            &target_geobox.crs,
            geojson_crs.unwrap_or(&CrsModel::Geographic),
            mode,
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

            let (style, out_bands, band_meta) = crate::reader::resolve_band_selection(
                &opts.bands,
                full.samples_per_pixel.max(1),
                |indices| band_meta_builder.build_band_meta(indices),
            )?;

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
mod tests;
