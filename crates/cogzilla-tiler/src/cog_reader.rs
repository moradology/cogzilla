//! `CogReader<S>` implementing [`DatasetReader`] with zero-copy contiguous `(C, H, W)`
//! `read(&GeoBox, &ReadOpts)` and zero-decode passthrough / fused SIMD+GPU `render(&GeoBox, &RenderPlan)`.

use std::sync::Arc;

use cogzilla_codec::AlignedF32Slab;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::{ColormapName, ComplexMode, OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;

use crate::block_store::CogBlockStore;
use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::cog::{TileDispatch, TilerContext};
use crate::encode::raster_content_type;
use crate::error::TilerError;
use crate::ortho::{OrthoOptions, cog_tms_zoom_range_resolved};
#[cfg(test)]
use crate::plan::TilerOutputFormat;
use crate::plan::{
    BandSelection, DatasetInfo, EncodedOutput, PointOpts, PointResult, ReadOpts, RenderPath,
    RenderPlan, RenderStyle,
};
use crate::point_batch::{PointBands, sample_single_cog_point};
use crate::reader::DatasetReader;
#[cfg(feature = "zonal")]
use crate::statistics::compute_statistics_with_options_and_ortho;
#[cfg(all(feature = "vector", not(target_arch = "wasm32")))]
use crate::vector::sample_cog_scalar_values_with_ortho;
#[cfg(feature = "zonal")]
use crate::{
    plan::{DatasetStatistics, DatasetStatsOpts},
    reader::json_to_dataset_stats,
};

#[cfg(feature = "writer")]
mod native_crop;
#[cfg(feature = "writer")]
pub use native_crop::{NativeCrop, geotiff_mask_placement};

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

    /// Overview used by a raw RGBA render, including the WebMercator XYZ fast path.
    pub fn rgba_overview(&self, geobox: &GeoBox, plan: &RenderPlan) -> Result<usize, TilerError> {
        if self.cog.index.ifds.len() == 1 {
            return Ok(0);
        }
        let (_, geobox) = crate::reader::prepare_render_target(geobox, plan)?;
        let grid = crate::plan::grid::ValidatedGrid::try_new(&geobox)?;
        let cog = self.ctx.with_nodata(&self.cog, plan.nodata_override);
        let nodata = normalize_nodata_override(&cog, plan.nodata_override);
        let rpc = crate::ortho::resolve_cog_rpc(&cog, &plan.ortho)?;
        if crate::plan::XyzFastPathCheck::from_plan(
            plan,
            OutputFormat::RawRgba,
            geobox.width,
            nodata.is_some(),
            false,
        )
        .can_use_fast_path()
            && let Some(tile) = grid.webmercator_xyz()
        {
            if let Some(rpc) = rpc {
                let (rx, ry) =
                    cogzilla_proj::target_resolution_for_tile(&CrsModel::WGS84, tile, geobox.width);
                return Ok(crate::ortho::select_rpc_ifd(
                    &cog.index,
                    &rpc.model,
                    rx,
                    ry,
                    plan.resample == ResampleMode::Nearest,
                ));
            }
            let crs = self.ctx.get_or_build_crs_arc(&cog)?;
            let (rx, ry) = cogzilla_proj::target_resolution_for_tile(&crs, tile, geobox.width);
            return Ok(cog
                .index
                .select_ifd(rx, ry, plan.resample == ResampleMode::Nearest));
        }
        let bbox = crate::geo::normalize_render_bbox(grid.envelope(), &geobox.crs)?;
        let (_, ifd, ..) = crate::bbox::select_ifd_for_bbox_with_affine(
            &self.ctx,
            &cog,
            bbox,
            grid.general_affine(),
            &geobox.crs,
            plan.resample,
            false,
            geobox.width as usize,
            geobox.height as usize,
            rpc.as_ref(),
        )?;
        Ok(ifd)
    }

    /// Render `plan` over `geobox` and return both the [`EncodedOutput`] and the full
    /// [`crate::dispatch::ExecutionReceipt`] (distinguishing true zero-decode passthrough,
    /// synthesized empty tiles, GPU success, and GPU-declined CPU fallback).
    pub async fn render_with_receipt(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<(EncodedOutput, crate::dispatch::ExecutionReceipt), TilerError> {
        if plan.custom_algorithm.is_some() {
            let out = crate::reader::render_via_read(self, geobox, plan).await?;
            return Ok((
                out,
                crate::dispatch::ExecutionReceipt::generic(
                    crate::dispatch::GpuDecision::NotAttempted,
                ),
            ));
        }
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
    ///
    /// Synchronous, so `ortho.dem_url` is not read and RPC extents are at the fixed height.
    /// Use [`Self::info_with_terrain`] to follow the DEM.
    pub fn info_with_ortho(&self, ortho: &OrthoOptions) -> Result<DatasetInfo, TilerError> {
        self.info_resolved(crate::ortho::resolve_cog_rpc(&self.cog, ortho)?)
    }

    /// [`Self::info_with_ortho`] with RPC bounds and zooms draped over `ortho.dem_url`.
    pub async fn info_with_terrain(&self, ortho: &OrthoOptions) -> Result<DatasetInfo, TilerError> {
        self.info_resolved(
            crate::ortho::resolve_cog_rpc_with_terrain(&self.ctx, &self.cog, ortho).await?,
        )
    }

    /// [`Self::info_with_ortho`] for an already resolved sensor model, so that one terrain
    /// resolution can serve several metadata answers.
    pub fn info_resolved(
        &self,
        resolved_rpc: Option<crate::ortho::ResolvedCogRpc>,
    ) -> Result<DatasetInfo, TilerError> {
        let full = self.cog.index.full_res();
        let rpc = resolved_rpc.is_some();
        let (bounds_wgs84, crs) = if let Some(resolved) = &resolved_rpc {
            (resolved.wgs84_bounds(full), CrsModel::WGS84)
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
        let (minzoom, maxzoom) = cog_tms_zoom_range_resolved(
            &self.ctx,
            &self.cog,
            "WebMercatorQuad",
            resolved_rpc.as_ref(),
        )?;
        Ok(DatasetInfo {
            bounds_wgs84,
            minzoom,
            maxzoom,
            width: full.width,
            height: full.height,
            band_count: full.samples_per_pixel,
            sample_type: full.sample_type,
            nodata: cog_nodata(&self.cog),
            band_descriptions: self.cog.index.band_descriptions.clone(),
            crs: Some(crs),
            native_affine: (full.gcp_poly.is_none() && !rpc).then_some(full.pixel_to_crs),
        })
    }
}

pub(crate) fn cog_nodata(cog: &OpenedCog) -> Option<f64> {
    cog.index
        .nodata_f64
        .or_else(|| cog.index.nodata.map(f64::from))
}

pub(crate) fn cog_band_meta(cog: &OpenedCog, b1: u16) -> BandMeta {
    let full = cog.index.full_res();
    let idx = usize::from(b1.saturating_sub(1));
    let desc = cog
        .index
        .band_descriptions
        .get(idx)
        .filter(|s| !s.is_empty())
        .cloned();
    BandMeta {
        name: desc.clone().unwrap_or_else(|| format!("b{b1}")),
        source_sample_type: full.sample_type,
        nodata: cog_nodata(cog),
        scale: cog.index.scales_f64.get(idx).copied().unwrap_or(1.0),
        offset: cog.index.offsets_f64.get(idx).copied().unwrap_or(0.0),
        description: desc,
        wavelength: None,
        colorinterp: None,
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
        || plan.custom_algorithm.is_some()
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
/// When `override_nd` matches the file nodata (full-precision `f64` equality or both `NaN`,
/// or `NaN` on a COG with no declared nodata since `NaN` is already treated as invalid), the
/// override is redundant and normalized to `None` so fused/passthrough/single-block fast paths
/// remain enabled.
#[inline]
pub(crate) fn normalize_nodata_override(cog: &OpenedCog, override_nd: Option<f64>) -> Option<f64> {
    let nd = override_nd?;
    let same = match cog_nodata(cog) {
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
    if !unscale || crate::plan::dims::needs_source_unscale_cogs(style, fmt, cogs, None) {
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

/// Derive a [`RasterMask`] from contiguous CHW `f32` or `f64` samples (`AlphaU8` allocated lazily only when
/// at least one pixel is non-finite across all bands; `AllValid` allocates zero bytes).
pub(crate) fn derive_slab_finite_mask<T: Copy + Into<f64>>(
    slab: &[T],
    bands: usize,
    pixels: usize,
    return_mask: bool,
) -> RasterMask {
    if !return_mask || bands == 0 {
        return RasterMask::AllValid;
    }
    let pixel_valid =
        |px: usize| -> bool { (0..bands).any(|b| slab[b * pixels + px].into().is_finite()) };
    for px in 0..pixels {
        if !pixel_valid(px) {
            let mut alpha = vec![255u8; pixels];
            alpha[px] = 0;
            for (rem, a) in alpha[(px + 1)..].iter_mut().enumerate() {
                if !pixel_valid(px + 1 + rem) {
                    *a = 0;
                }
            }
            return RasterMask::AlphaU8(alpha);
        }
    }
    RasterMask::AllValid
}

/// Convert raw little-endian `f32` bytes (`C * H * W * 4`) into a single contiguous
/// [`AlignedF32Slab`].
pub(crate) fn raw_f32_bytes_to_slab(
    raw: &[u8],
    bands: usize,
    pixels: usize,
) -> Result<AlignedF32Slab, TilerError> {
    let expected_vals = bands.saturating_mul(pixels);
    let expected_bytes = expected_vals.saturating_mul(4);
    if raw.len() != expected_bytes {
        return Err(TilerError::BadRequest(format!(
            "raw f32 buffer length mismatch: expected {expected_bytes} bytes ({bands}x{pixels}), got {}",
            raw.len()
        )));
    }
    let mut slab = AlignedF32Slab::new_uninit(expected_vals);
    #[cfg(target_endian = "little")]
    {
        cogzilla_raster::slab::pod_slice_as_bytes_mut(slab.as_mut_slice()).copy_from_slice(raw);
    }
    #[cfg(target_endian = "big")]
    {
        for (out, chunk) in slab.as_mut_slice().iter_mut().zip(raw.chunks_exact(4)) {
            *out = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
    }
    Ok(slab)
}

/// Convert raw little-endian `f32` bytes (`C * H * W * 4`) into a single contiguous `AlignedF32Slab`
/// and derive the validity mask (`AlphaU8` when any pixel is NaN across bands, else `AllValid`).
#[cfg(test)]
pub(crate) fn raw_f32_bytes_to_contiguous_slab(
    raw: &[u8],
    bands: usize,
    pixels: usize,
    return_mask: bool,
) -> Result<(AlignedF32Slab, RasterMask), TilerError> {
    let slab = raw_f32_bytes_to_slab(raw, bands, pixels)?;
    let mask = derive_slab_finite_mask(slab.as_slice(), bands, pixels, return_mask);
    Ok((slab, mask))
}

/// Stream a single borrowed [`crate::buffer::BandSlice`] with an optional alpha mask directly into
/// a [`cogzilla_zonal::BandStatsAcc`] without allocating intermediate `to_alpha_vec`, `band_to_f32`,
/// or masked `Vec<f32>` buffers.
#[cfg(all(feature = "stac", feature = "zonal"))]
fn band_slice_to_stats_acc(
    slice: crate::buffer::BandSlice<'_>,
    alpha: Option<&[u8]>,
) -> cogzilla_zonal::BandStatsAcc {
    use crate::buffer::BandSlice;
    use cogzilla_zonal::BandStatsAcc;

    macro_rules! collect {
        ($from_values:ident, $len:expr, $iter:expr) => {{
            let iter = $iter;
            let mut valid = Vec::with_capacity($len);
            match alpha {
                None => {
                    for v in iter {
                        if v.is_finite() {
                            valid.push(v);
                        }
                    }
                }
                Some(a) => {
                    for (v, &m) in iter.zip(a.iter()) {
                        if m != 0 && v.is_finite() {
                            valid.push(v);
                        }
                    }
                }
            }
            BandStatsAcc::$from_values(valid)
        }};
    }

    match slice {
        BandSlice::F32(s) => collect!(from_f32_values, s.len(), s.iter().copied()),
        BandSlice::F64(s) => collect!(from_f64_values, s.len(), s.iter().copied()),
        BandSlice::Bool(s) => BandStatsAcc::from_bool_slice(s, alpha),
        BandSlice::U8(s) => BandStatsAcc::from_u8_slice(s, alpha),
        BandSlice::U16(s) if s.len() >= 4096 => BandStatsAcc::from_u16_slice(s, alpha),
        BandSlice::U16(s) => collect!(from_f32_values, s.len(), s.iter().map(|&v| f32::from(v))),
        BandSlice::I8(s) => collect!(from_f32_values, s.len(), s.iter().map(|&v| f32::from(v))),
        BandSlice::I16(s) => collect!(from_f32_values, s.len(), s.iter().map(|&v| f32::from(v))),
        BandSlice::F16(s) => collect!(from_f32_values, s.len(), s.iter().map(|&v| v.to_f32())),
        BandSlice::U32(s) => collect!(from_f64_values, s.len(), s.iter().map(|&v| f64::from(v))),
        BandSlice::I32(s) => collect!(from_f64_values, s.len(), s.iter().map(|&v| f64::from(v))),
        BandSlice::U64(s) => collect!(from_f64_values, s.len(), s.iter().map(|&v| v as f64)),
        BandSlice::I64(s) => collect!(from_f64_values, s.len(), s.iter().map(|&v| v as f64)),
        BandSlice::ComplexF32(s) => {
            collect!(from_f32_values, s.len(), s.iter().map(|&[r, i]| r.hypot(i)))
        }
        BandSlice::ComplexF64(s) => {
            collect!(from_f64_values, s.len(), s.iter().map(|&[r, i]| r.hypot(i)))
        }
        BandSlice::ComplexF32Planar { re, im } => {
            collect!(
                from_f32_values,
                re.len(),
                re.iter().zip(im.iter()).map(|(&r, &i)| r.hypot(i))
            )
        }
        BandSlice::ComplexF64Planar { re, im } => {
            collect!(
                from_f64_values,
                re.len(),
                re.iter().zip(im.iter()).map(|(&r, &i)| r.hypot(i))
            )
        }
    }
}

/// Compute per-band [`DatasetStatistics`] from a [`RasterBuffer`] by streaming each borrowed band
/// slice directly into [`cogzilla_zonal::BandStatsAcc`] (zero `to_alpha_vec`, zero `band_to_f32`,
/// zero masked pixel copy, and zero JSON round-trip).
#[cfg(all(feature = "stac", feature = "zonal"))]
pub(crate) fn raster_buffer_to_statistics(
    buf: &RasterBuffer,
    opts: &cogzilla_zonal::StatsOptions,
) -> DatasetStatistics {
    let n = buf.pixels();
    let alpha = buf.mask.as_alpha_slice();
    let mut stats = DatasetStatistics::new();
    for b in 0..buf.bands() {
        let acc = match buf.band_slice(b) {
            Some(slice) => band_slice_to_stats_acc(slice, alpha),
            None => cogzilla_zonal::BandStatsAcc::from_f32_values(Vec::new()),
        };
        let fallback_key = format!("b{}", b + 1);
        let name = buf
            .band_meta
            .get(b)
            .map(|m| m.name.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&fallback_key);
        let band_stats = acc.finalize_typed(&cogzilla_zonal::BandStatsFinalize {
            denom_pixels: n,
            unscale: false,
            scale: 1.0,
            offset: 0.0,
            nodata_override: None,
            description: name,
            opts,
            dtype: opts.hist_dtype,
        });
        stats.bands.insert(fallback_key, band_stats);
    }
    stats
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

    if raw_cogs.is_empty() {
        return Err(TilerError::BadRequest(
            "MultiCogReader requires at least one COG".into(),
        ));
    }
    let (product, geobox) = crate::reader::prepare_render_target(geobox, plan)?;
    let grid = crate::plan::grid::ValidatedGrid::try_new(&geobox)?;
    let cogs: Vec<Arc<OpenedCog>> = raw_cogs
        .iter()
        .map(|c| ctx.with_nodata(c, plan.nodata_override))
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
            return Ok((
                out,
                crate::dispatch::ExecutionReceipt::fused_cpu(
                    crate::dispatch::GpuDecision::NotAttempted,
                ),
            ));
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
                    dst_crs: &geobox.crs,
                    resample: plan.resample,
                    nodata_override: effective_nodata,
                    return_mask: plan.return_mask,
                    unscale: plan.unscale,
                    ortho: &plan.ortho,
                    ..crate::bbox::BboxRenderRequest::new(
                        bbox,
                        geobox.width,
                        geobox.height,
                        &plan.style,
                        OutputFormat::RawF32,
                    )
                };
                let (raw, receipt) = crate::bbox::render_bbox_style_with_ortho_and_affine(
                    ctx, &cogs, &req, dst_affine,
                )
                .await?;
                let nodata = if plan.unscale {
                    None
                } else {
                    plan.nodata_override.or_else(|| cog_nodata(&cogs[0]))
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
                && let Some(out) =
                    try_auto_jpeg_passthrough_inner(ctx, &cogs[0], &geobox, plan, effective_nodata)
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
                    ctx.render_multi_cog_tile_style_with_ortho_and_receipt(
                        &cogs,
                        dispatch,
                        &plan.ortho,
                    )
                    .await?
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
        dst_crs: &geobox.crs,
        resample: plan.resample,
        nodata_override: effective_nodata,
        custom_lut: plan.custom_colormap.as_ref(),
        color_formula: plan.color_formula.as_ref(),
        return_mask: plan.return_mask,
        unscale: plan.unscale,
        ortho: &plan.ortho,
        ..crate::bbox::BboxRenderRequest::new(
            bbox,
            geobox.width,
            geobox.height,
            eff_style,
            raster_fmt,
        )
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

#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn render_cog_vector<S: CogBlockStore>(
    ctx: &TilerContext<S>,
    cogs: &[Arc<OpenedCog>],
    geobox: &GeoBox,
    tile_bbox: [f64; 4],
    plan: &RenderPlan,
    nodata_override: Option<f64>,
) -> Result<EncodedOutput, TilerError> {
    #[cfg(not(feature = "vector"))]
    {
        let _ = (ctx, cogs, geobox, tile_bbox, plan, nodata_override);
        Err(TilerError::BadRequest(
            "vector/contour extraction requires the `vector` feature".into(),
        ))
    }
    #[cfg(feature = "vector")]
    {
        let Some(vector) = crate::vector::extract_vector_spec(plan) else {
            unreachable!("ValidatedProduct::Vector* guarantees RenderStyle::Vector");
        };
        let band_req = match vector.math {
            Some(prog) => RenderStyle::ExprVm {
                prog: prog.clone(),
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            None => RenderStyle::SingleBand {
                band_1based: vector.band_1based,
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
        };
        let sample_geobox = vector.sample_geobox(geobox)?;
        let grid_vals = sample_cog_scalar_values_with_ortho(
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
        vector.encode(grid_vals, geobox, tile_bbox, &sample_geobox, None)
    }
}

impl<S: CogBlockStore> CogReader<S> {
    /// Sample `bands` at `(lon, lat)`. [`DatasetReader::point`] reads only the data bands.
    pub async fn point_bands(
        &self,
        lon: f64,
        lat: f64,
        bands: PointBands,
        opts: &PointOpts,
    ) -> Result<PointResult, TilerError> {
        let cog = self.ctx.with_nodata(&self.cog, opts.nodata_override);
        sample_single_cog_point(
            &self.ctx,
            &cog,
            (lon, lat),
            bands,
            opts.unscale,
            opts.nodata_override,
            &opts.ortho,
        )
        .await
    }
}

impl<S: CogBlockStore> DatasetReader for CogReader<S> {
    fn working_mem(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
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
                    nodata: cog_nodata(&self.cog),
                    band_descriptions: self.cog.index.band_descriptions.clone(),
                    crs: self.ctx.get_or_build_crs(&self.cog).ok(),
                    native_affine: None,
                }
            })
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        self.info_with_ortho(&OrthoOptions::default())
    }

    fn default_bands(&self) -> crate::output::DefaultBands {
        crate::output::DefaultBands::of(self.cog.index.full_res())
    }

    #[cfg(feature = "polygon-stats")]
    async fn stats_band_names(
        &self,
        _bounds: [f64; 4],
        opts: &ReadOpts,
    ) -> Result<Vec<String>, TilerError> {
        let mut info = self.info_with_ortho(&opts.ortho)?;
        if matches!(opts.bands, BandSelection::All) {
            info.band_count = crate::output::data_band_count(self.cog.index.full_res());
        }
        crate::polygon_stats::selected_names(&opts.bands, info)
    }

    #[cfg(feature = "polygon-stats")]
    async fn stats_reference_grid(
        &self,
        _bounds: [f64; 4],
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<Option<GeoBox>, TilerError> {
        crate::polygon_stats::reference_grid(self.info_with_terrain(ortho).await?)
    }

    async fn read(&self, geobox: &GeoBox, opts: &ReadOpts) -> Result<RasterBuffer, TilerError> {
        let ctx = &self.ctx;
        let grid = crate::plan::grid::ValidatedGrid::try_new(geobox)?;
        let full = self.cog.index.full_res();
        let bbox = grid.envelope();
        let dst_affine = grid.general_affine();
        let w = grid.width();
        let h = grid.height();
        let pixels = grid.pixel_count();
        let cog = ctx.with_nodata(&self.cog, opts.nodata_override);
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
            let re_req = crate::bbox::BboxRenderRequest {
                dst_crs: &geobox.crs,
                resample: opts.resample,
                nodata_override: nodata_f32,
                return_mask: opts.return_mask,
                unscale: opts.unscale,
                ortho: &opts.ortho,
                ..crate::bbox::BboxRenderRequest::new(bbox, w, h, &req_re, OutputFormat::RawF32)
            };
            let im_req = crate::bbox::BboxRenderRequest {
                style: &req_im,
                ..re_req
            };
            let cogs = std::slice::from_ref(&cog);
            let ((slab_re, _), (slab_im, _)) = futures_util::future::try_join(
                crate::bbox::core::render_same_grid_slab(ctx, cogs, &re_req, dst_affine, true),
                crate::bbox::core::render_same_grid_slab(ctx, cogs, &im_req, dst_affine, true),
            )
            .await?;
            let re_slice = slab_re.as_slice();
            let im_slice = slab_im.as_slice();
            if re_slice.len() != pixels || im_slice.len() != pixels {
                return Err(TilerError::BadRequest(format!(
                    "complex component sample length mismatch: expected {pixels}, got re={} im={}",
                    re_slice.len(),
                    im_slice.len()
                )));
            }
            let mut pairs = Vec::with_capacity(pixels);
            let mut alpha: Option<Vec<u8>> = None;
            for (i, (&re, &im)) in re_slice.iter().zip(im_slice.iter()).enumerate() {
                if opts.return_mask && (!re.is_finite() || !im.is_finite()) {
                    let a = alpha.get_or_insert_with(|| vec![255u8; pixels]);
                    a[i] = 0;
                }
                pairs.push([re, im]);
            }
            let mask = match alpha {
                Some(a) => RasterMask::AlphaU8(a),
                None => RasterMask::AllValid,
            };
            return RasterBuffer::try_new(
                geobox.clone(),
                RasterStorage::ContiguousChw {
                    bands: 1,
                    data: RasterPlanes::ComplexF32(pairs),
                },
                mask,
                vec![cog_band_meta(&cog, band_1based)],
            );
        }

        let has_extra_alpha = cogzilla_codec::alpha_channel_index(
            full.samples_per_pixel as usize,
            &full.extra_samples,
        )
        .is_some();
        // An alpha band is the mask, not data: `All` reads the data bands, as `point()`,
        // `statistics()` and rio-tiler do. Naming its index still reads it as a band.
        let data_bands;
        let selection = match &opts.bands {
            BandSelection::All if has_extra_alpha => {
                data_bands = BandSelection::Indices(select_default_bands(full, None));
                &data_bands
            }
            other => other,
        };
        let (style, out_bands, band_meta) = crate::reader::resolve_band_selection(
            selection,
            full.samples_per_pixel.max(1),
            opts.nodata_override,
            |indices| indices.iter().map(|&b| cog_band_meta(&cog, b)).collect(),
        )?;
        // `f32` rounds 32-bit integers and overflows large `Float64` samples to `inf`, which would
        // also mark them invalid (#3088). The exact sampler takes only north-up grids.
        let wide = full.sample_type.needs_f64()
            && style.direct_band_indices().is_some()
            && dst_affine.is_none();
        if let Some(bands_1based) = style.direct_band_indices()
            && !wide
            && opts.return_mask
            && !has_extra_alpha
            && nodata_f32.is_none()
            && opts.ortho == OrthoOptions::default()
            && let Some(tile) = grid.webmercator_xyz()
            && let Some((slab, _lease)) = ctx
                .read_xyz_bands_to_slab(&cog, tile, w, bands_1based, opts.resample, opts.unscale)
                .await?
        {
            let mask =
                derive_slab_finite_mask(slab.as_slice(), out_bands, pixels, opts.return_mask);
            return Ok(RasterBuffer {
                geobox: geobox.clone(),
                storage: RasterStorage::ContiguousChw {
                    bands: out_bands,
                    data: RasterPlanes::F32(slab),
                },
                mask,
                band_meta,
            });
        }

        let format = if wide {
            OutputFormat::RawF64
        } else {
            OutputFormat::RawF32
        };
        let request = crate::bbox::BboxRenderRequest {
            dst_crs: &geobox.crs,
            resample: opts.resample,
            nodata_override: nodata_f32,
            return_mask: opts.return_mask,
            unscale: opts.unscale,
            ortho: &opts.ortho,
            ..crate::bbox::BboxRenderRequest::new(bbox, w, h, &style, format)
        };
        let cogs = std::slice::from_ref(&cog);
        if wide {
            let (raw, _) =
                crate::bbox::render_bbox_style_with_ortho_and_affine(ctx, cogs, &request, None)
                    .await?;
            let (chunks, _) = raw.as_chunks::<8>();
            let values: Vec<f64> = chunks.iter().map(|&c| f64::from_le_bytes(c)).collect();
            drop(raw);
            let storage = RasterStorage::ContiguousChw {
                bands: out_bands,
                data: RasterPlanes::F64(values),
            };
            let mut buf =
                RasterBuffer::try_new(geobox.clone(), storage, RasterMask::AllValid, band_meta)?;
            if let Some(values) = buf.contiguous_f64() {
                buf.mask = derive_slab_finite_mask(values, out_bands, pixels, opts.return_mask);
            }
            return Ok(buf);
        }
        let (slab, _) =
            crate::bbox::core::render_same_grid_slab(ctx, cogs, &request, dst_affine, true).await?;

        let expected_vals = out_bands.saturating_mul(pixels);
        if slab.len() != expected_vals {
            return Err(TilerError::BadRequest(format!(
                "f32 slab length mismatch: expected {expected_vals} samples ({out_bands}x{pixels}), got {}",
                slab.len()
            )));
        }
        let mask = derive_slab_finite_mask(slab.as_slice(), out_bands, pixels, opts.return_mask);
        Ok(RasterBuffer {
            geobox: geobox.clone(),
            storage: RasterStorage::ContiguousChw {
                bands: out_bands,
                data: RasterPlanes::F32(slab),
            },
            mask,
            band_meta,
        })
    }

    async fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<EncodedOutput, TilerError> {
        let (out, _receipt) = self.render_with_receipt(geobox, plan).await?;
        Ok(out)
    }

    async fn render_target(
        &self,
        target: &crate::plan::Target,
        plan: &RenderPlan,
    ) -> Result<EncodedOutput, TilerError> {
        // Resolve preview extent with the plan's RPC/DEM options so it matches the render.
        // Only previews need dataset metadata, so tiles and grids never pay for terrain.
        let geobox = match target {
            crate::plan::Target::Preview { .. } if plan.ortho.dem_url.is_some() => {
                let info = self.info_with_terrain(&plan.ortho).await;
                target.geobox(|| info)?
            }
            _ => target.geobox(|| self.info_with_ortho(&plan.ortho))?,
        };
        self.render(&geobox, plan).await
    }

    async fn point(&self, lon: f64, lat: f64, opts: &PointOpts) -> Result<PointResult, TilerError> {
        self.point_bands(lon, lat, PointBands::Data, opts).await
    }

    #[cfg(feature = "zonal")]
    async fn statistics(&self, opts: &DatasetStatsOpts) -> Result<DatasetStatistics, TilerError> {
        let cog = self.ctx.with_nodata(&self.cog, opts.nodata_override);
        let json = compute_statistics_with_options_and_ortho(
            &self.ctx,
            &cog,
            opts.max_size,
            None,
            opts.unscale,
            normalize_nodata_override(&cog, opts.nodata_override),
            &opts.stats,
            &opts.ortho,
        )
        .await?;
        Ok(json_to_dataset_stats(&json))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

pub(crate) fn select_default_bands(ifd: &cogzilla_tiff::IfdMeta, bidx: Option<&[u16]>) -> Vec<u16> {
    match bidx {
        Some(b) if !b.is_empty() => b.to_vec(),
        _ => crate::output::DefaultBands::of(ifd).iter().collect(),
    }
}
