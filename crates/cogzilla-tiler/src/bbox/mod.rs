//! Bbox and native-preview renderers (extracted from `stats.rs` for #419).

mod coord_map;
pub(crate) mod core;
mod cpu_render;
mod geom;
mod gpu_dispatch;
pub(crate) mod grid;
pub(crate) mod mixed_grid;
mod render;
pub(crate) mod resolved_grid;
mod sampler;

pub use self::coord_map::BboxCoordMap;
pub use self::core::BboxRenderRequest;
pub use self::geom::select_ifd_for_bbox;
pub use crate::exact_f64::{ExactF64RenderRequest, render_exact_f64_array_with_ortho};
pub use self::grid::{
    affines_match, cogs_share_base_grid, geo_keys_match, validate_multi_cog_grid,
};
pub use self::resolved_grid::{ResolveCogGridRequest, ResolvedCogGrid, resolve_cog_grid_for_bbox};

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColorFormula, CustomColormap, OutputFormat, ResampleMode};
use cogzilla_zonal::{PolygonMask, StatsOptions};

use crate::band_stats::compute_f32_band_stats_with_context;
use crate::block_store::CogBlockStore;
use crate::cog::{BandRequest, TilerContext};
use crate::error::TilerError;
use crate::plan::RenderStyle;

use self::core::render_bbox_core_with_ortho;
use self::render::BboxRenderOutput;

/// Zero-overhead borrowed parameter bundle for bbox renders using [`BandRequest`].
#[derive(Debug, Clone, Copy)]
pub struct BboxBandRenderRequest<'a> {
    /// Target bounding box in `dst_crs` (or WGS84 when `native_preview` is `true`).
    pub bbox: [f64; 4],
    /// Destination coordinate reference system.
    pub dst_crs: &'a cogzilla_proj::CrsModel,
    /// When `true`, render directly in native pixel space without CRS reprojection.
    pub native_preview: bool,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Optional polygon/line/point mask in `dst_crs`.
    pub poly_mask: Option<&'a PolygonMask>,
    /// Band/expression/algorithm request.
    pub bands: &'a BandRequest,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Encoded output format.
    pub format: OutputFormat,
    /// Optional nodata override.
    pub nodata_override: Option<f64>,
    /// Optional custom colormap lookup table.
    pub custom_lut: Option<&'a CustomColormap>,
    /// Optional color formula applied to RGBA output.
    pub color_formula: Option<&'a ColorFormula>,
    /// Whether to preserve an alpha channel in encoded raster output.
    pub return_mask: bool,
    /// Whether to apply band scale/offset unscaling.
    pub unscale: bool,
    /// Orthorectification options (RPC00B height / DEM).
    pub ortho: &'a crate::ortho::OrthoOptions,
}

/// Zero-overhead borrowed parameter bundle for 1-pass fused bbox/preview statistics.
#[derive(Debug, Clone, Copy)]
pub struct BboxStatsRequest<'a> {
    /// Target bounding box (WGS84).
    pub bbox: [f64; 4],
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Optional polygon mask (ignored for native-preview stats).
    pub poly_mask: Option<&'a PolygonMask>,
    /// Band/expression/algorithm rendering style.
    pub style: &'a RenderStyle,
    /// Resampling kernel.
    pub resample: ResampleMode,
    /// Optional nodata override.
    pub nodata_override: Option<f64>,
    /// Whether to apply band scale/offset unscaling.
    pub unscale: bool,
    /// Output band/algorithm description label.
    pub description: &'a str,
    /// Statistics computation options.
    pub stats_opts: &'a StatsOptions,
    /// Orthorectification options (ignored for native-preview stats).
    pub ortho: &'a crate::ortho::OrthoOptions,
}

/// Native pixel-space preview renderer taking [`RenderStyle`] directly.
#[allow(clippy::too_many_arguments)]
pub async fn render_native_preview_style<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox_wgs84: [f64; 4],
    width: u32,
    height: u32,
    style: &RenderStyle,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f64>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
) -> Result<Bytes, TilerError> {
    let ortho = crate::ortho::OrthoOptions::default();
    render_bbox_style_impl_with_ortho(
        engine,
        cogs,
        &BboxRenderRequest {
            bbox: bbox_wgs84,
            dst_crs: &cogzilla_proj::CrsModel::Geographic,
            native_preview: true,
            width,
            height,
            poly_mask: None,
            style,
            resample,
            format,
            nodata_override,
            custom_lut,
            color_formula,
            return_mask,
            unscale,
            ortho: &ortho,
        },
    )
    .await
}

/// Native pixel-space preview renderer backing `/cog/preview*` and `/stac/preview*`,
/// matching TiTiler / `rio-tiler`'s `Reader.preview()` (reads directly in source pixel space
/// without reprojecting through an axis-aligned WGS84 bounding box).
#[allow(clippy::too_many_arguments)]
pub async fn render_native_preview<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox_wgs84: [f64; 4],
    width: u32,
    height: u32,
    bands: &BandRequest,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f64>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
) -> Result<Bytes, TilerError> {
    let style = RenderStyle::from(bands);
    render_native_preview_style(
        engine,
        cogs,
        bbox_wgs84,
        width,
        height,
        &style,
        resample,
        format,
        nodata_override,
        custom_lut,
        color_formula,
        return_mask,
        unscale,
    )
    .await
}

/// Arbitrary-dimensions WGS84 bounding-box renderer backing `/cog/bbox`,
/// `POST /cog/feature`, and `WorldCRS84Quad` tiles, with explicit RPC00B height / DEM
/// orthorectification options.
#[allow(clippy::too_many_arguments)]
pub async fn render_wgs84_bbox_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4], // [min_lon, min_lat, max_lon, max_lat]
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f64>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Bytes, TilerError> {
    render_bbox_impl_with_ortho(
        engine,
        cogs,
        &BboxBandRenderRequest {
            bbox,
            dst_crs: &cogzilla_proj::CrsModel::Geographic,
            native_preview: false,
            width,
            height,
            poly_mask,
            bands,
            resample,
            format,
            nodata_override,
            custom_lut,
            color_formula,
            return_mask,
            unscale,
            ortho,
        },
    )
    .await
}

/// Arbitrary-CRS bounding-box renderer taking [`RenderStyle`] directly.
#[allow(clippy::too_many_arguments)]
pub async fn render_crs_bbox_style_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    dst_crs: &cogzilla_proj::CrsModel,
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    style: &RenderStyle,
    resample: ResampleMode,
    format: OutputFormat,
    nodata_override: Option<f64>,
    custom_lut: Option<&CustomColormap>,
    color_formula: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Bytes, TilerError> {
    Ok(render_crs_bbox_style_with_ortho_and_path(
        engine,
        cogs,
        &BboxRenderRequest {
            bbox,
            dst_crs,
            native_preview: false,
            width,
            height,
            poly_mask,
            style,
            resample,
            format,
            nodata_override,
            custom_lut,
            color_formula,
            return_mask,
            unscale,
            ortho,
        },
    )
    .await?
    .0)
}

/// Arbitrary-CRS bounding-box renderer backing `?dst_crs=` and all 13 OGC TileMatrixSets,
/// with explicit RPC00B height / DEM orthorectification options.
pub async fn render_crs_bbox_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxBandRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    let style = RenderStyle::from(req.bands);
    Ok(render_crs_bbox_style_with_ortho_and_path(
        engine,
        cogs,
        &BboxRenderRequest {
            bbox: req.bbox,
            dst_crs: req.dst_crs,
            native_preview: false,
            width: req.width,
            height: req.height,
            poly_mask: req.poly_mask,
            style: &style,
            resample: req.resample,
            format: req.format,
            nodata_override: req.nodata_override,
            custom_lut: req.custom_lut,
            color_formula: req.color_formula,
            return_mask: req.return_mask,
            unscale: req.unscale,
            ortho: req.ortho,
        },
    )
    .await?
    .0)
}

/// [`render_crs_bbox_style_with_ortho`] returning the exact [`crate::plan::RenderPath`] taken.
pub(crate) async fn render_crs_bbox_style_with_ortho_and_path<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
) -> Result<(Bytes, crate::plan::RenderPath), TilerError> {
    render_bbox_style_impl_with_ortho_and_path(
        engine,
        cogs,
        &BboxRenderRequest { native_preview: false, ..*req },
    )
    .await
}

/// Arbitrary-dimensions EPSG:3857 Web Mercator bounding-box renderer backing `WebMercatorQuad`
/// tiles with `?nodata=`, `?buffer=`, or custom JSON `?colormap=` in true Web Mercator meters,
/// with explicit RPC00B height / DEM orthorectification options.
pub async fn render_mercator_bbox_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxBandRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    render_bbox_impl_with_ortho(
        engine,
        cogs,
        &BboxBandRenderRequest {
            dst_crs: &cogzilla_proj::CrsModel::Epsg3857,
            native_preview: false,
            poly_mask: None,
            ..*req
        },
    )
    .await
}

async fn render_bbox_stats_core<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
    description: &str,
    stats_opts: &StatsOptions,
) -> Result<serde_json::Value, TilerError> {
    let n_px = (req.width.clamp(1, 4096) as usize) * (req.height.clamp(1, 4096) as usize);
    match Box::pin(render_bbox_core_with_ortho(
        engine,
        cogs,
        *req,
        Some((stats_opts, description)),
    ))
    .await?
    {
        BboxRenderOutput::Stats(val) => Ok(val),
        BboxRenderOutput::Bytes(raw, _) => {
            let pixels: Vec<f32> = raw
                .chunks_exact(4)
                .take(n_px)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(compute_f32_band_stats_with_context(
                engine,
                &pixels,
                description,
                stats_opts,
            ))
        }
    }
}

/// 1-pass fused GPU native-preview statistics taking [`RenderStyle`] directly.
pub async fn render_native_preview_stats_style<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxStatsRequest<'_>,
) -> Result<serde_json::Value, TilerError> {
    let ortho = crate::ortho::OrthoOptions::default();
    render_bbox_stats_core(
        engine,
        cogs,
        &BboxRenderRequest {
            bbox: req.bbox,
            dst_crs: &cogzilla_proj::CrsModel::Geographic,
            native_preview: true,
            width: req.width,
            height: req.height,
            poly_mask: None,
            style: req.style,
            resample: req.resample,
            format: OutputFormat::RawF32,
            nodata_override: req.nodata_override,
            custom_lut: None,
            color_formula: None,
            return_mask: true,
            unscale: req.unscale,
            ortho: &ortho,
        },
        req.description,
        req.stats_opts,
    )
    .await
}

/// 1-pass fused GPU (with seamless CPU/2-pass fallback) native-preview band/expression statistics.
#[allow(clippy::too_many_arguments)]
pub async fn render_native_preview_stats<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    width: u32,
    height: u32,
    bands: &BandRequest,
    resample: ResampleMode,
    nodata_override: Option<f64>,
    unscale: bool,
    description: &str,
    stats_opts: &StatsOptions,
) -> Result<serde_json::Value, TilerError> {
    let style = RenderStyle::from(bands);
    let ortho = crate::ortho::OrthoOptions::default();
    render_native_preview_stats_style(
        engine,
        cogs,
        &BboxStatsRequest {
            bbox,
            width,
            height,
            poly_mask: None,
            style: &style,
            resample,
            nodata_override,
            unscale,
            description,
            stats_opts,
            ortho: &ortho,
        },
    )
    .await
}

/// 1-pass fused GPU WGS84 bbox / polygon-masked statistics taking [`RenderStyle`] directly.
pub async fn render_wgs84_bbox_stats_style_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxStatsRequest<'_>,
) -> Result<serde_json::Value, TilerError> {
    render_bbox_stats_core(
        engine,
        cogs,
        &BboxRenderRequest {
            bbox: req.bbox,
            dst_crs: &cogzilla_proj::CrsModel::Geographic,
            native_preview: false,
            width: req.width,
            height: req.height,
            poly_mask: req.poly_mask,
            style: req.style,
            resample: req.resample,
            format: OutputFormat::RawF32,
            nodata_override: req.nodata_override,
            custom_lut: None,
            color_formula: None,
            return_mask: true,
            unscale: req.unscale,
            ortho: req.ortho,
        },
        req.description,
        req.stats_opts,
    )
    .await
}

/// 1-pass fused GPU (with seamless CPU/2-pass fallback) WGS84 bbox / polygon-masked statistics,
/// with explicit RPC00B height / DEM orthorectification options.
#[allow(clippy::too_many_arguments)]
pub async fn render_wgs84_bbox_stats_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    width: u32,
    height: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    nodata_override: Option<f64>,
    unscale: bool,
    description: &str,
    stats_opts: &StatsOptions,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    let style = RenderStyle::from(bands);
    render_wgs84_bbox_stats_style_with_ortho(
        engine,
        cogs,
        &BboxStatsRequest {
            bbox,
            width,
            height,
            poly_mask,
            style: &style,
            resample,
            nodata_override,
            unscale,
            description,
            stats_opts,
            ortho,
        },
    )
    .await
}

pub async fn render_bbox_style_impl_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    Ok(render_bbox_style_impl_with_ortho_and_path(engine, cogs, req).await?.0)
}

pub async fn render_bbox_impl_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxBandRenderRequest<'_>,
) -> Result<Bytes, TilerError> {
    let style = RenderStyle::from(req.bands);
    render_bbox_style_impl_with_ortho(
        engine,
        cogs,
        &BboxRenderRequest {
            bbox: req.bbox,
            dst_crs: req.dst_crs,
            native_preview: req.native_preview,
            width: req.width,
            height: req.height,
            poly_mask: req.poly_mask,
            style: &style,
            resample: req.resample,
            format: req.format,
            nodata_override: req.nodata_override,
            custom_lut: req.custom_lut,
            color_formula: req.color_formula,
            return_mask: req.return_mask,
            unscale: req.unscale,
            ortho: req.ortho,
        },
    )
    .await
}

async fn render_bbox_style_impl_with_ortho_and_path<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    req: &BboxRenderRequest<'_>,
) -> Result<(Bytes, crate::plan::RenderPath), TilerError> {
    if cogs.len() > 1 && !self::grid::cogs_share_base_grid(cogs) {
        let bytes = Box::pin(self::mixed_grid::render_mixed_grid_bbox_with_ortho(
            engine, cogs, req, None,
        ))
        .await?;
        return Ok((bytes, crate::plan::RenderPath::FusedCpu));
    }
    match Box::pin(render_bbox_core_with_ortho(engine, cogs, *req, None)).await? {
        BboxRenderOutput::Bytes(b, path) => Ok((b, path)),
        BboxRenderOutput::Stats(_) => unreachable!("fused_stats is None"),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
    use cogzilla_proj::CrsModel;
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options,
    };

    use crate::cog::{BandRequest, TilerContext};
    use crate::error::TilerError;
    use crate::ortho::OrthoOptions;

    use super::{
        ResolveCogGridRequest, render_native_preview, render_wgs84_bbox_with_ortho,
        resolve_cog_grid_for_bbox, select_ifd_for_bbox,
    };

    fn make_f32_ramp_cog(w: u32, h: u32, bbox: [f64; 4]) -> Vec<u8> {
        let mut raw = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let v = (y * 100 + x) as f32;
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
                epsg: 4326,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
    }

    async fn setup_ramp_cog(
        w: u32,
        h: u32,
        bbox: [f64; 4],
    ) -> (TilerContext<MemoryByteStore>, Arc<cogzilla_io::OpenedCog>) {
        let store = MemoryByteStore::new();
        store.insert("mem://bbox_ramp.tif", make_f32_ramp_cog(w, h, bbox));
        let ctx = TilerContext::new(store, 4 * 1024 * 1024);
        let cog = ctx.open_cog("mem://bbox_ramp.tif").await.unwrap();
        (ctx, cog)
    }

    fn single_band_req() -> BandRequest {
        BandRequest::Single {
            band_1based: 1,
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
        }
    }

    #[tokio::test]
    async fn bbox_rejects_empty_and_over_limit_assets_and_invalid_bboxes() {
        let (ctx, cog) = setup_ramp_cog(8, 8, [0.0, 0.0, 8.0, 8.0]).await;
        let bands = single_band_req();
        let ortho = OrthoOptions::default();

        // 0 assets -> BadRequest
        let err = render_wgs84_bbox_with_ortho(
            &ctx,
            &[],
            [0.0, 0.0, 8.0, 8.0],
            4,
            4,
            None,
            &bands,
            ResampleMode::Nearest,
            OutputFormat::RawF32,
            None,
            None,
            None,
            false,
            false,
            &ortho,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");

        // > 16 assets -> BadRequest
        let too_many: Vec<_> = (0..17).map(|_| cog.clone()).collect();
        let err = render_wgs84_bbox_with_ortho(
            &ctx,
            &too_many,
            [0.0, 0.0, 8.0, 8.0],
            4,
            4,
            None,
            &bands,
            ResampleMode::Nearest,
            OutputFormat::RawF32,
            None,
            None,
            None,
            false,
            false,
            &ortho,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");

        // Invalid bboxes: min_y >= max_y, min_x == max_x, NaN, Inf
        for bad_bbox in [
            [0.0, 8.0, 8.0, 0.0],
            [0.0, 4.0, 8.0, 4.0],
            [4.0, 0.0, 4.0, 8.0],
            [f64::NAN, 0.0, 8.0, 8.0],
            [0.0, 0.0, f64::INFINITY, 8.0],
        ] {
            let err = render_wgs84_bbox_with_ortho(
                &ctx,
                std::slice::from_ref(&cog),
                bad_bbox,
                4,
                4,
                None,
                &bands,
                ResampleMode::Nearest,
                OutputFormat::RawF32,
                None,
                None,
                None,
                false,
                false,
                &ortho,
            )
            .await
            .unwrap_err();
            assert!(
                matches!(err, TilerError::BadRequest(_)),
                "expected BadRequest for {bad_bbox:?}, got {err:?}"
            );
        }

        // Unsupported MultiBand count (2 bands) for visual PNG output
        let two_bands = BandRequest::MultiBand {
            bands_1based: vec![1, 1],
        };
        let err = render_wgs84_bbox_with_ortho(
            &ctx,
            std::slice::from_ref(&cog),
            [0.0, 0.0, 8.0, 8.0],
            4,
            4,
            None,
            &two_bands,
            ResampleMode::Nearest,
            OutputFormat::Png,
            None,
            None,
            None,
            false,
            false,
            &ortho,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");
    }

    #[tokio::test]
    async fn select_ifd_for_bbox_computes_aspect_and_resolution() {
        let (ctx, cog) = setup_ramp_cog(16, 8, [10.0, 20.0, 26.0, 28.0]).await;

        // Geographic bbox with 2:1 aspect rendered at 8x4 -> dlx = 2.0, dly = 2.0
        let (crs, ifd_idx, dlx, dly, target_rx, target_ry) = select_ifd_for_bbox(
            &ctx,
            &cog,
            [10.0, 20.0, 26.0, 28.0],
            &CrsModel::Geographic,
            false,
            8,
            4,
        )
        .unwrap();
        assert_eq!(crs, CrsModel::Geographic);
        assert_eq!(ifd_idx, 0);
        assert!((dlx - 2.0).abs() < 1e-9);
        assert!((dly - 2.0).abs() < 1e-9);
        assert!((target_rx - 2.0).abs() < 1e-6);
        assert!((target_ry - 2.0).abs() < 1e-6);

        // Native preview computes resolution from full IFD dimensions / requested (w, h)
        let (_, np_ifd, _, _, np_rx, np_ry) = select_ifd_for_bbox(
            &ctx,
            &cog,
            [10.0, 20.0, 26.0, 28.0],
            &CrsModel::Geographic,
            true,
            4,
            2,
        )
        .unwrap();
        assert_eq!(np_ifd, 0);
        // Native pixel size is 1.0 deg; 16/4 = 4.0 and 8/2 = 4.0
        assert!((np_rx - 4.0).abs() < 1e-6);
        assert!((np_ry - 4.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn bbox_render_round_trip_clamping_and_out_of_bounds() {
        let (ctx, cog) = setup_ramp_cog(8, 8, [0.0, 0.0, 8.0, 8.0]).await;
        let bands = single_band_req();
        let ortho = OrthoOptions::default();

        // Exact 1:1 bbox read returns the exact synthetic ramp values
        let raw = render_wgs84_bbox_with_ortho(
            &ctx,
            std::slice::from_ref(&cog),
            [0.0, 0.0, 8.0, 8.0],
            8,
            8,
            None,
            &bands,
            ResampleMode::Nearest,
            OutputFormat::RawF32,
            None,
            None,
            None,
            false,
            false,
            &ortho,
        )
        .await
        .unwrap();
        assert_eq!(raw.len(), 8 * 8 * 4);
        let vals: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for y in 0..8usize {
            for x in 0..8usize {
                let expected = (y * 100 + x) as f32;
                assert!(
                    (vals[y * 8 + x] - expected).abs() < 1e-5,
                    "mismatch at ({x}, {y}): got {}, expected {expected}",
                    vals[y * 8 + x]
                );
            }
        }

        // Sub-window bbox [2, 2, 6, 6] at 4x4 reads rows 2..6 (top-down: y=2..6), cols 2..6
        let sub = render_wgs84_bbox_with_ortho(
            &ctx,
            std::slice::from_ref(&cog),
            [2.0, 2.0, 6.0, 6.0],
            4,
            4,
            None,
            &bands,
            ResampleMode::Nearest,
            OutputFormat::RawF32,
            None,
            None,
            None,
            false,
            false,
            &ortho,
        )
        .await
        .unwrap();
        assert_eq!(sub.len(), 4 * 4 * 4);
        let sub_vals: Vec<f32> = sub
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        // Top-left of [2, 2, 6, 6] is lon=2..3, lat=5..6 => source col=2, row=2 => 202.0
        assert!((sub_vals[0] - 202.0).abs() < 1e-5, "got {}", sub_vals[0]);
        // Bottom-right of [2, 2, 6, 6] is lon=5..6, lat=2..3 => source col=5, row=5 => 505.0
        assert!((sub_vals[15] - 505.0).abs() < 1e-5, "got {}", sub_vals[15]);

        // Zero dimensions are clamped to 1x1
        let clamped = render_native_preview(
            &ctx,
            std::slice::from_ref(&cog),
            [0.0, 0.0, 8.0, 8.0],
            0,
            0,
            &bands,
            ResampleMode::Nearest,
            OutputFormat::RawF32,
            None,
            None,
            None,
            false,
            false,
        )
        .await
        .unwrap();
        assert_eq!(clamped.len(), 4);

        // Completely out-of-bounds bbox returns NotFound
        let oob = render_wgs84_bbox_with_ortho(
            &ctx,
            std::slice::from_ref(&cog),
            [50.0, 50.0, 60.0, 60.0],
            4,
            4,
            None,
            &bands,
            ResampleMode::Nearest,
            OutputFormat::RawF32,
            None,
            None,
            None,
            false,
            false,
            &ortho,
        )
        .await;
        assert!(matches!(oob, Err(TilerError::NotFound(_))), "got {oob:?}");
    }

    #[tokio::test]
    async fn resolve_cog_grid_for_bbox_fetches_tiles_and_rejects_bad_bands() {
        let (ctx, cog) = setup_ramp_cog(8, 8, [0.0, 0.0, 8.0, 8.0]).await;
        let req = ResolveCogGridRequest {
            bbox: [0.0, 0.0, 8.0, 8.0],
            dst_crs: &CrsModel::Geographic,
            w: 4,
            h: 4,
            poly_mask: None,
            resample: ResampleMode::Nearest,
            return_mask: false,
        };

        // Empty cogs -> Ok(None)
        assert!(resolve_cog_grid_for_bbox(&ctx, &[], &[1], &req).await.unwrap().is_none());

        // Valid single COG resolution
        let resolved = resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&cog), &[1], &req)
            .await
            .unwrap()
            .expect("grid resolved");
        assert_eq!(resolved.ifd_width, 8);
        assert_eq!(resolved.ifd_height, 8);
        assert!(resolved.single_cog);
        let (refs, scale, offset) = resolved.band_source_refs(0, None, false);
        assert!(!refs.is_empty());
        assert!(refs.iter().any(Option::is_some));
        assert_eq!((scale, offset), (1.0, 0.0));

        // Band 0 and band 2 out of range for 1-band COG
        for bad_band in [0u16, 2u16] {
            let err = resolve_cog_grid_for_bbox(&ctx, std::slice::from_ref(&cog), &[bad_band], &req)
                .await
                .unwrap_err();
            assert!(matches!(err, TilerError::BadRequest(_)), "got {err:?}");
        }
    }
}
