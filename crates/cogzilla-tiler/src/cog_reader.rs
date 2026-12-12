//! `CogReader<S>` implementing [`DatasetReader`] with zero-copy contiguous `(C, H, W)`
//! `read(&GeoBox, &ReadOpts)` and zero-decode passthrough / fused SIMD+GPU `render(&GeoBox, &RenderPlan)`.

#[cfg(feature = "zonal")]
use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;

use cogzilla_codec::AlignedF32Slab;
use cogzilla_io::{MaybeSend, OpenedCog};
use cogzilla_kernel::{ColormapName, ComplexMode, OutputFormat};
use cogzilla_proj::{CrsModel, TileCoord};
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;

use crate::block_store::CogBlockStore;
use crate::buffer::{BandMeta, RasterBuffer, RasterMask, RasterPlanes, RasterStorage};
use crate::cog::{TileDispatch, TilerContext};
use crate::encode::raster_content_type;
use crate::error::TilerError;
use crate::ortho::{OrthoOptions, cog_web_mercator_zoom_range_with_ortho};
use crate::plan::{
    BandSelection, DatasetInfo, EncodedOutput, PointOpts,
    PointResult, ReadOpts, RenderPath, RenderPlan, RenderStyle,
};
#[cfg(test)]
use crate::plan::TilerOutputFormat;
use crate::point_batch::sample_single_cog_point;
use crate::reader::DatasetReader;
#[cfg(feature = "zonal")]
use crate::{plan::{DatasetStatistics, DatasetStatsOpts}, reader::json_to_band_stats};
#[cfg(feature = "zonal")]
use crate::statistics::compute_statistics_with_options_and_ortho;
#[cfg(all(feature = "vector", not(target_arch = "wasm32")))]
use crate::vector::sample_cog_scalar_grid_with_ortho;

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
        let cog = self.ctx.store.with_nodata(&self.cog, plan.nodata_override);
        let nodata = normalize_nodata_override(&cog, plan.nodata_override);
        let rpc = crate::ortho::resolve_cog_rpc(&cog, &plan.ortho)?;
        if crate::plan::XyzFastPathCheck::from_plan(
            plan, OutputFormat::RawRgba, geobox.width, nodata.is_some(), false,
        ).can_use_fast_path() && let Some(tile) = grid.webmercator_xyz() {
            if let Some(rpc) = rpc {
                let (rx, ry) = CrsModel::Geographic.target_resolution_for_tile(tile, geobox.width);
                return Ok(crate::ortho::select_rpc_ifd(&cog.index, &rpc.model, rx, ry));
            }
            let crs = self.ctx.get_or_build_crs_arc(&cog)?;
            let (rx, ry) = crs.target_resolution_for_tile(tile, geobox.width);
            return Ok(cog.index.select_ifd(rx, ry));
        }
        let bbox = crate::geo::normalize_render_bbox(grid.envelope(), &geobox.crs)?;
        let (_, ifd, ..) = crate::bbox::select_ifd_for_bbox_with_affine(
            &self.ctx, &cog, bbox, grid.general_affine(), &geobox.crs, false,
            geobox.width as usize, geobox.height as usize, rpc.as_ref(),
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
        let mut rpc = false;
        let (bounds_wgs84, crs) =
            if let Some(resolved) = crate::ortho::resolve_cog_rpc(&self.cog, ortho)? {
                rpc = true;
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
            native_affine: (full.gcp_poly.is_none() && !rpc).then_some(full.pixel_to_crs),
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


/// Derive a [`RasterMask`] from a contiguous CHW `f32` slab (`AlphaU8` allocated lazily only when
/// at least one pixel is non-finite across all bands; `AllValid` allocates zero bytes).
pub(crate) fn derive_slab_finite_mask(
    slab: &[f32],
    bands: usize,
    pixels: usize,
    return_mask: bool,
) -> RasterMask {
    if !return_mask || bands == 0 {
        return RasterMask::AllValid;
    }
    let pixel_valid = |px: usize| -> bool {
        (0..bands).any(|b| slab[b * pixels + px].is_finite())
    };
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

    macro_rules! collect_f32 {
        ($len:expr, $iter:expr) => {{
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
            BandStatsAcc::Floats(valid)
        }};
    }

    macro_rules! collect_f64 {
        ($len:expr, $iter:expr) => {{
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
            BandStatsAcc::Floats64(valid)
        }};
    }

    match slice {
        BandSlice::F32(s) => collect_f32!(s.len(), s.iter().copied()),
        BandSlice::F64(s) => collect_f64!(s.len(), s.iter().copied()),
        BandSlice::Bool(s) => {
            let mut hist = [0u64; 256];
            match alpha {
                None => {
                    for &v in s {
                        hist[usize::from(v != 0)] += 1;
                    }
                }
                Some(a) => {
                    for (&v, &m) in s.iter().zip(a.iter()) {
                        if m != 0 {
                            hist[usize::from(v != 0)] += 1;
                        }
                    }
                }
            }
            BandStatsAcc::HistU8(hist)
        }
        BandSlice::U8(s) => {
            let mut hist = [0u64; 256];
            match alpha {
                None => {
                    for &v in s {
                        hist[usize::from(v)] += 1;
                    }
                }
                Some(a) => {
                    for (&v, &m) in s.iter().zip(a.iter()) {
                        if m != 0 {
                            hist[usize::from(v)] += 1;
                        }
                    }
                }
            }
            BandStatsAcc::HistU8(hist)
        }
        BandSlice::U16(s) if s.len() >= 4096 => {
            let mut hist = vec![0u64; 65_536];
            match alpha {
                None => {
                    for &v in s {
                        hist[usize::from(v)] += 1;
                    }
                }
                Some(a) => {
                    for (&v, &m) in s.iter().zip(a.iter()) {
                        if m != 0 {
                            hist[usize::from(v)] += 1;
                        }
                    }
                }
            }
            BandStatsAcc::HistU16(hist)
        }
        BandSlice::U16(s) => collect_f32!(s.len(), s.iter().map(|&v| f32::from(v))),
        BandSlice::I8(s) => collect_f32!(s.len(), s.iter().map(|&v| f32::from(v))),
        BandSlice::I16(s) => collect_f32!(s.len(), s.iter().map(|&v| f32::from(v))),
        BandSlice::F16(s) => collect_f32!(s.len(), s.iter().map(|&v| v.to_f32())),
        BandSlice::U32(s) => collect_f64!(s.len(), s.iter().map(|&v| f64::from(v))),
        BandSlice::I32(s) => collect_f64!(s.len(), s.iter().map(|&v| f64::from(v))),
        BandSlice::U64(s) => collect_f64!(s.len(), s.iter().map(|&v| v as f64)),
        BandSlice::I64(s) => collect_f64!(s.len(), s.iter().map(|&v| v as f64)),
        BandSlice::ComplexF32(s) => collect_f32!(s.len(), s.iter().map(|&[r, i]| r.hypot(i))),
        BandSlice::ComplexF64(s) => collect_f64!(s.len(), s.iter().map(|&[r, i]| r.hypot(i))),
        BandSlice::ComplexF32Planar { re, im } => {
            collect_f32!(re.len(), re.iter().zip(im.iter()).map(|(&r, &i)| r.hypot(i)))
        }
        BandSlice::ComplexF64Planar { re, im } => {
            collect_f64!(re.len(), re.iter().zip(im.iter()).map(|(&r, &i)| r.hypot(i)))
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
            None => cogzilla_zonal::BandStatsAcc::Floats(Vec::new()),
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
    vector.encode(grid_vals, geobox, tile_bbox, &sample_geobox, None)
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
                    nodata: self.cog.index.nodata.map(f64::from),
                    band_descriptions: self.cog.index.band_descriptions.clone(),
                    crs: self.ctx.get_or_build_crs(&self.cog).ok(),
                    native_affine: None,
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
                let ((slab_re, _), (slab_im, _)) = futures_util::future::try_join(
                    crate::bbox::core::render_same_grid_bbox_to_slab_with_ortho_and_affine(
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
                    crate::bbox::core::render_same_grid_bbox_to_slab_with_ortho_and_affine(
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

            let has_extra_alpha = cogzilla_codec::alpha_channel_index(
                full.samples_per_pixel as usize,
                &full.extra_samples,
            )
            .is_some();
            if let Some(bands_1based) = style.direct_band_indices()
                && opts.return_mask
                && !has_extra_alpha
                && nodata_f32.is_none()
                && opts.ortho == OrthoOptions::default()
                && let Some(tile) = grid.webmercator_xyz()
                && let Some((slab, _lease)) = ctx
                    .read_xyz_bands_to_slab(
                        &cog,
                        tile,
                        w,
                        bands_1based,
                        opts.resample,
                        opts.unscale,
                    )
                    .await?
            {
                let mask =
                    derive_slab_finite_mask(slab.as_slice(), out_bands, pixels, opts.return_mask);
                return Ok(RasterBuffer {
                    geobox,
                    storage: RasterStorage::ContiguousChw {
                        bands: out_bands,
                        data: RasterPlanes::F32(slab),
                    },
                    mask,
                    band_meta,
                });
            }

            let (slab, _) =
                crate::bbox::core::render_same_grid_bbox_to_slab_with_ortho_and_affine(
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
                .await?;

            let expected_vals = out_bands.saturating_mul(pixels);
            if slab.len() != expected_vals {
                return Err(TilerError::BadRequest(format!(
                    "f32 slab length mismatch: expected {expected_vals} samples ({out_bands}x{pixels}), got {}",
                    slab.len()
                )));
            }
            let mask =
                derive_slab_finite_mask(slab.as_slice(), out_bands, pixels, opts.return_mask);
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
            if plan.custom_algorithm.is_some() {
                return crate::reader::render_via_read(&reader, &geobox, &plan).await;
            }
            let (out, _receipt) = reader.render_with_receipt(&geobox, &plan).await?;
            Ok(out)
        }
    }

    async fn render_target(&self, target: &crate::plan::Target, plan: &RenderPlan) -> Result<EncodedOutput, TilerError> {
        // Resolve preview extent with the plan's RPC/DEM options so it matches the render.
        let geobox = target.geobox(|| self.info_with_ortho(&plan.ortho))?;
        self.render(&geobox, plan).await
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
            let cog = ctx.store.with_nodata(&cog, opts.nodata_override);
            let sampled = sample_single_cog_point(
                &ctx,
                &cog,
                (lon, lat),
                opts.unscale,
                opts.nodata_override,
                &opts.ortho,
            )
            .await?;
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

    #[cfg(feature = "zonal")]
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

pub(crate) fn select_default_bands(ifd: &cogzilla_tiff::IfdMeta, bidx: Option<&[u16]>) -> Vec<u16> {
    match bidx {
        Some(b) if !b.is_empty() => b.to_vec(),
        _ => {
            let alpha_idx = cogzilla_codec::alpha_channel_index(
                ifd.samples_per_pixel as usize,
                &ifd.extra_samples,
            );
            (1..=ifd.samples_per_pixel)
                .filter(|&b| Some((b - 1) as usize) != alpha_idx)
                .collect()
        }
    }
}
