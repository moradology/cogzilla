//! Core `DatasetReader` RPITIT trait (zero `Box<dyn Future>` on hot tile loops) with
//! dual `read(&GeoBox, &ReadOpts)` and `render(&GeoBox, &RenderPlan)` execution paths.

use std::future::Future;
use std::sync::Arc;

use crate::shims::GeoTiffWriteOptions;
use cogzilla_io::{MaybeSend, MaybeSync};
use cogzilla_kernel::{ColormapName, ComplexMode, OutputFormat};
use cogzilla_raster::SampleType;
#[cfg(feature = "writer")]
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec,
    try_write_geotiff_affine_with_metadata,
};
use cogzilla_tms::GeoBox;
#[cfg(feature = "zonal")]
use cogzilla_zonal::{BandHistogram, BandStats, StatCount, StatScalar};

#[cfg(feature = "writer")]
use crate::buffer::{BandBuffer, RasterPlanes, RasterStorage};
use crate::buffer::{BandMeta, RasterBuffer};
use crate::encode::{encode_npy_f32_planes, encode_rgba_output, raster_content_type};
use crate::error::TilerError;
use crate::output::product::ValidatedProduct;
use crate::plan::grid::ValidatedGrid;
use crate::plan::{
    BandSelection, DatasetInfo, EncodedOutput, PointOpts, PointResult, ReadOpts, RenderPath,
    RenderPlan, RenderStyle, Target,
};
#[cfg(feature = "zonal")]
use crate::plan::{DatasetStatistics, DatasetStatsOpts};

/// Zero-vtable async dataset reader trait implemented by all 7 live readers:
/// [`CogReader`](crate::CogReader), [`MultiCogReader`](crate::MultiCogReader),
/// `ZarrReader` (`zarr`), `StacReader` & `StacMultiEpochReader` (`stac`),
/// and `MosaicReader` & `MosaicDiffReader` (`mosaic`).
///
/// Uses RPITIT + [`MaybeSend`] matching [`cogzilla_io::ByteStore`] so native callers monomorphize
/// statically without heap-allocated futures while single-threaded `wasm32` builds compile cleanly.
pub trait DatasetReader: MaybeSend + MaybeSync {
    /// Return summary spatial & band metadata for this dataset.
    ///
    /// Note: this infallible convenience method may fall back to world bounds and `crs: None` when
    /// georeferencing, CRS, or bounds cannot be resolved. Prefer [`Self::try_info`] when you need
    /// explicit [`TilerError`] outcomes for unsupported CRS or unavailable bounds.
    fn info(&self) -> DatasetInfo;

    /// Fallible version of [`Self::info`] that returns an explicit [`TilerError`] instead of
    /// fabricating fallback bounds or `crs: None` when CRS resolution fails or dataset bounds are
    /// unavailable.
    ///
    /// Required (no default) so a wrapper cannot silently drop a delegate's error reporting.
    fn try_info(&self) -> Result<DatasetInfo, TilerError>;

    /// Output band names for a disjoint zone, without reading pixel data.
    #[cfg(feature = "polygon-stats")]
    fn stats_band_names(
        &self,
        _bounds: [f64; 4],
        opts: &ReadOpts,
    ) -> impl Future<Output = Result<Vec<String>, TilerError>> + MaybeSend {
        async move { crate::polygon_stats::selected_names(&opts.bands, self.try_info()?) }
    }

    /// Reference raster for aligning polygon reads, if the dataset has a regular grid.
    #[cfg(feature = "polygon-stats")]
    fn stats_reference_grid(
        &self,
        _bounds: [f64; 4],
        _ortho: &crate::ortho::OrthoOptions,
    ) -> impl Future<Output = Result<Option<GeoBox>, TilerError>> + MaybeSend {
        async move { crate::polygon_stats::reference_grid(self.try_info()?) }
    }

    /// Resolve a native WGS84 statistics window, allowing catalogs to select a reference scene.
    #[cfg(feature = "polygon-stats")]
    fn native_stats_dims(
        &self,
        bounds: [f64; 4],
        width: Option<u32>,
        height: Option<u32>,
        _ortho: &crate::ortho::OrthoOptions,
    ) -> impl std::future::Future<Output = Result<(u32, u32), TilerError>> + cogzilla_io::MaybeSend
    {
        async move {
            let info = self.try_info()?;
            let (w, h) = if info.width == 0 || info.height == 0 {
                crate::plan::dims::aspect_preserving_dims(bounds, 4096)
            } else {
                crate::plan::dims::native_window_dims(
                    bounds,
                    info.bounds_wgs84,
                    info.width,
                    info.height,
                )
            };
            Ok(crate::plan::dims::resolve_query_dims(w, h, width, height))
        }
    }

    /// Read a typed `(C, H, W)` [`RasterBuffer`] aligned to `geobox`.
    fn read(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> impl Future<Output = Result<RasterBuffer, TilerError>> + MaybeSend;

    /// Render an encoded raster or vector tile directly from `geobox` and `plan`.
    ///
    /// Every [`DatasetReader`] MUST implement this explicitly to select its fastest applicable
    /// execution path ([`RenderPath::Passthrough`], [`RenderPath::Gpu`], [`RenderPath::FusedCpu`],
    /// or [`render_via_read`] -> [`RenderPath::Generic`] only when no faster path exists).
    fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> impl Future<Output = Result<EncodedOutput, TilerError>> + MaybeSend;

    /// Render `plan` onto `target`. Tiles and previews resolve to a [`GeoBox`] and go through
    /// [`Self::render`], so readers keep their passthrough / fused fast paths.
    fn render_target(
        &self,
        target: &Target,
        plan: &RenderPlan,
    ) -> impl Future<Output = Result<EncodedOutput, TilerError>> + MaybeSend {
        async move {
            let geobox = target.geobox(|| self.try_info())?;
            self.render(&geobox, plan).await
        }
    }

    /// Default data bands read when a request names none (skipping any alpha channel).
    fn default_bands(&self) -> crate::output::DefaultBands {
        self.info().band_count.into()
    }

    /// Render a 256×256 `WebMercatorQuad` PNG tile at `(x, y, z)` with `rio-tiler`-style defaults:
    /// the first three data bands (skipping any alpha channel) when the dataset has at least 3
    /// data bands, otherwise single-band grayscale on the first data band.
    ///
    /// `z` is a `u8` so an `(x, y, z)` vs `(z, x, y)` mix-up fails to compile for large values.
    /// Use [`Self::tile_with`] to control rescaling, colormaps, or output format.
    fn tile(
        &self,
        x: u32,
        y: u32,
        z: u8,
    ) -> impl Future<Output = Result<EncodedOutput, TilerError>> + MaybeSend {
        async move {
            let _ = self.try_info()?;
            let bands = self.default_bands();
            let plan = match bands.first::<3>() {
                Some(rgb) => RenderPlan::rgb(rgb),
                None => RenderPlan::single_band(bands.nth(0).unwrap_or(1)),
            };
            self.tile_with(x, y, z, &plan).await
        }
    }

    /// Render a 256×256 `WebMercatorQuad` tile at `(x, y, z)` with an explicit [`RenderPlan`].
    fn tile_with(
        &self,
        x: u32,
        y: u32,
        z: u8,
        plan: &RenderPlan,
    ) -> impl Future<Output = Result<EncodedOutput, TilerError>> + MaybeSend {
        async move {
            let tms = cogzilla_tms::TmsDef::by_id("WebMercatorQuad")?;
            let target = Target::tile(tms, cogzilla_proj::TileCoord { z, x, y }, 256);
            self.render_target(&target, plan).await
        }
    }

    /// Sample exact dataset values at WGS84 `(lon, lat)`.
    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> impl Future<Output = Result<PointResult, TilerError>> + MaybeSend;

    /// Compute typed per-band dataset summary statistics (`BTreeMap<String, BandStats>`).
    #[cfg(feature = "zonal")]
    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl Future<Output = Result<DatasetStatistics, TilerError>> + MaybeSend;

    /// Shared transient working-memory budget backing this reader, if any.
    ///
    /// Required (no default) so a wrapper cannot silently drop its delegate's budget.
    fn working_mem(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>>;
}

/// Store bound shared by every [`Dataset`] variant.
pub trait DatasetStore: crate::block_store::CogBlockStore {}
impl<T: crate::block_store::CogBlockStore> DatasetStore for T {}

/// Concrete sum of every live reader, itself a [`DatasetReader`]. Cloning is an `Arc` bump.
pub enum Dataset<S: DatasetStore> {
    Cog(Arc<crate::CogReader<S>>),
    MultiCog(Arc<crate::MultiCogReader<S>>),
    #[cfg(feature = "zarr")]
    Zarr(Arc<crate::ZarrReader<S>>),
    #[cfg(feature = "stac")]
    Stac(Arc<crate::StacReader<S>>),
    #[cfg(feature = "mosaic")]
    Mosaic(Arc<crate::MosaicReader<S, dyn crate::SceneCatalog>>),
    /// User-defined [`DatasetReader`] erased behind [`crate::ErasedDatasetReader`].
    ///
    /// Built-in variants above retain static enum dispatch; dynamic dispatch applies only here.
    Custom(crate::custom::DynDatasetReader),
}

impl<S: DatasetStore> Clone for Dataset<S> {
    fn clone(&self) -> Self {
        match self {
            Self::Cog(r) => Self::Cog(Arc::clone(r)),
            Self::MultiCog(r) => Self::MultiCog(Arc::clone(r)),
            #[cfg(feature = "zarr")]
            Self::Zarr(r) => Self::Zarr(Arc::clone(r)),
            #[cfg(feature = "stac")]
            Self::Stac(r) => Self::Stac(Arc::clone(r)),
            #[cfg(feature = "mosaic")]
            Self::Mosaic(r) => Self::Mosaic(Arc::clone(r)),
            Self::Custom(r) => Self::Custom(Arc::clone(r)),
        }
    }
}

impl<S: DatasetStore> std::fmt::Debug for Dataset<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self {
            Self::Cog(_) => "Cog",
            Self::MultiCog(_) => "MultiCog",
            #[cfg(feature = "zarr")]
            Self::Zarr(_) => "Zarr",
            #[cfg(feature = "stac")]
            Self::Stac(_) => "Stac",
            #[cfg(feature = "mosaic")]
            Self::Mosaic(_) => "Mosaic",
            Self::Custom(_) => "Custom",
        };
        f.debug_tuple("Dataset")
            .field(&format_args!("{kind}"))
            .finish()
    }
}

macro_rules! dispatch_dataset {
    ($this:expr, $r:ident => $body:expr) => {
        match $this {
            Dataset::Cog($r) => $body,
            Dataset::MultiCog($r) => $body,
            #[cfg(feature = "zarr")]
            Dataset::Zarr($r) => $body,
            #[cfg(feature = "stac")]
            Dataset::Stac($r) => $body,
            #[cfg(feature = "mosaic")]
            Dataset::Mosaic($r) => $body,
            Dataset::Custom($r) => $body,
        }
    };
}

impl<S: DatasetStore> Dataset<S> {
    /// Wrap any user-defined [`DatasetReader`] in [`Dataset::Custom`].
    pub fn custom<R: DatasetReader + 'static>(reader: R) -> Self {
        Self::Custom(Arc::new(reader))
    }

    /// Wrap an already-erased [`crate::DynDatasetReader`] in [`Dataset::Custom`].
    pub fn from_erased(reader: crate::custom::DynDatasetReader) -> Self {
        Self::Custom(reader)
    }

    /// Band count without computing full [`DatasetInfo`] (bounds, zoom range, descriptions) on
    /// hot render paths.
    pub fn band_count(&self) -> u16 {
        match self {
            Self::Cog(r) => r.cog.index.full_res().samples_per_pixel,
            Self::Custom(r) => r.band_count(),
            other => other.info().band_count,
        }
    }

    /// The bands a render reads when it names none, which leave out the alpha band of a COG.
    pub fn default_bands(&self) -> crate::output::DefaultBands {
        match self {
            Self::Cog(r) => crate::output::DefaultBands::of(r.cog.index.full_res()),
            #[cfg(feature = "stac")]
            Self::Stac(r) => r.default_bands(),
            Self::Custom(r) => r.default_bands(),
            other => other.band_count().into(),
        }
    }
}

impl<S: DatasetStore> DatasetReader for Dataset<S> {
    fn info(&self) -> DatasetInfo {
        dispatch_dataset!(self, r => r.info())
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        dispatch_dataset!(self, r => r.try_info())
    }

    fn default_bands(&self) -> crate::output::DefaultBands {
        Dataset::default_bands(self)
    }

    #[cfg(feature = "polygon-stats")]
    async fn stats_band_names(
        &self,
        bounds: [f64; 4],
        opts: &ReadOpts,
    ) -> Result<Vec<String>, TilerError> {
        dispatch_dataset!(self, r => r.stats_band_names(bounds, opts).await)
    }

    #[cfg(feature = "polygon-stats")]
    async fn stats_reference_grid(
        &self,
        bounds: [f64; 4],
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<Option<GeoBox>, TilerError> {
        dispatch_dataset!(self, r => r.stats_reference_grid(bounds, ortho).await)
    }

    #[cfg(feature = "polygon-stats")]
    async fn native_stats_dims(
        &self,
        bounds: [f64; 4],
        width: Option<u32>,
        height: Option<u32>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<(u32, u32), TilerError> {
        dispatch_dataset!(self, r => r.native_stats_dims(bounds, width, height, ortho).await)
    }

    fn working_mem(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        dispatch_dataset!(self, r => r.working_mem())
    }

    async fn read(&self, geobox: &GeoBox, opts: &ReadOpts) -> Result<RasterBuffer, TilerError> {
        dispatch_dataset!(self, r => r.read(geobox, opts).await)
    }

    async fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> Result<EncodedOutput, TilerError> {
        dispatch_dataset!(self, r => r.render(geobox, plan).await)
    }

    async fn render_target(
        &self,
        target: &Target,
        plan: &RenderPlan,
    ) -> Result<EncodedOutput, TilerError> {
        dispatch_dataset!(self, r => r.render_target(target, plan).await)
    }

    async fn point(&self, lon: f64, lat: f64, opts: &PointOpts) -> Result<PointResult, TilerError> {
        dispatch_dataset!(self, r => r.point(lon, lat, opts).await)
    }

    #[cfg(feature = "zonal")]
    async fn statistics(&self, opts: &DatasetStatsOpts) -> Result<DatasetStatistics, TilerError> {
        dispatch_dataset!(self, r => r.statistics(opts).await)
    }
}

impl<R: DatasetReader> DatasetReader for Arc<R> {
    fn info(&self) -> DatasetInfo {
        (**self).info()
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        (**self).try_info()
    }

    fn default_bands(&self) -> crate::output::DefaultBands {
        (**self).default_bands()
    }

    #[cfg(feature = "polygon-stats")]
    async fn stats_band_names(
        &self,
        bounds: [f64; 4],
        opts: &ReadOpts,
    ) -> Result<Vec<String>, TilerError> {
        (**self).stats_band_names(bounds, opts).await
    }

    #[cfg(feature = "polygon-stats")]
    async fn stats_reference_grid(
        &self,
        bounds: [f64; 4],
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<Option<GeoBox>, TilerError> {
        (**self).stats_reference_grid(bounds, ortho).await
    }

    #[cfg(feature = "polygon-stats")]
    async fn native_stats_dims(
        &self,
        bounds: [f64; 4],
        width: Option<u32>,
        height: Option<u32>,
        ortho: &crate::ortho::OrthoOptions,
    ) -> Result<(u32, u32), TilerError> {
        (**self)
            .native_stats_dims(bounds, width, height, ortho)
            .await
    }

    fn read(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> impl Future<Output = Result<RasterBuffer, TilerError>> + MaybeSend {
        (**self).read(geobox, opts)
    }

    fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> impl Future<Output = Result<EncodedOutput, TilerError>> + MaybeSend {
        (**self).render(geobox, plan)
    }

    fn render_target(
        &self,
        target: &Target,
        plan: &RenderPlan,
    ) -> impl Future<Output = Result<EncodedOutput, TilerError>> + MaybeSend {
        (**self).render_target(target, plan)
    }

    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> impl Future<Output = Result<PointResult, TilerError>> + MaybeSend {
        (**self).point(lon, lat, opts)
    }

    #[cfg(feature = "zonal")]
    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl Future<Output = Result<DatasetStatistics, TilerError>> + MaybeSend {
        (**self).statistics(opts)
    }

    fn working_mem(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        (**self).working_mem()
    }
}

/// Translate a [`BandSelection`] into `(RenderStyle, output_band_count, Vec<BandMeta>)`
/// for COG and Multi-COG `DatasetReader::read` implementations.
///
/// Computed bands have no nodata of their own and report `nodata_override`.
pub(crate) fn resolve_band_selection(
    selection: &BandSelection,
    available_bands: u16,
    nodata_override: Option<f64>,
    build_band_meta: impl Fn(&[u16]) -> Vec<BandMeta>,
) -> Result<(RenderStyle, usize, Vec<BandMeta>), TilerError> {
    let f32_meta = |name: String| BandMeta {
        name,
        source_sample_type: SampleType::Float32,
        nodata: nodata_override,
        ..BandMeta::default()
    };
    match selection {
        BandSelection::All | BandSelection::Indices(_) => {
            let indices: Vec<u16> = match selection {
                BandSelection::All => (1..=available_bands).collect(),
                BandSelection::Indices(v) if v.is_empty() => {
                    return Err(TilerError::BadRequest(
                        "band selection indices must be non-empty".into(),
                    ));
                }
                BandSelection::Indices(v) => v.clone(),
                _ => unreachable!(),
            };
            let meta = build_band_meta(&indices);
            let n = indices.len();
            let style = if n == 1 {
                RenderStyle::SingleBand {
                    band_1based: indices[0],
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                }
            } else {
                RenderStyle::MultiBand {
                    bands_1based: indices,
                }
            };
            Ok((style, n, meta))
        }
        BandSelection::Expr(prog) => Ok((
            RenderStyle::ExprVm {
                prog: prog.clone(),
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            1,
            vec![f32_meta("expr".into())],
        )),
        BandSelection::ExprMulti(progs) => {
            let n = progs.len();
            let meta = (1..=n).map(|i| f32_meta(format!("expr_{i}"))).collect();
            Ok((
                RenderStyle::ExprMulti {
                    progs: progs.clone(),
                },
                n,
                meta,
            ))
        }
        BandSelection::Complex { band_1based, mode } => Ok((
            RenderStyle::Complex {
                band_1based: *band_1based,
                mode: mode.unwrap_or(ComplexMode::Amplitude),
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            1,
            build_band_meta(&[*band_1based]),
        )),
        BandSelection::ComplexCoherence {
            bands_1based,
            window,
        } => Ok((
            RenderStyle::ComplexCoherence {
                bands_1based: *bands_1based,
                window: *window,
                rescale: (0.0, 1.0),
                colormap: ColormapName::Grayscale,
            },
            1,
            vec![f32_meta("coherence".into())],
        )),
        BandSelection::Speckle {
            bands_1based,
            algorithm,
            post,
        } => {
            let style = RenderStyle::Speckle {
                bands_1based: bands_1based.clone(),
                algorithm: *algorithm,
                post: *post,
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
                colormap: ColormapName::Grayscale,
            };
            let n = style.output_bands();
            let meta = (1..=n).map(|i| f32_meta(format!("speckle_{i}"))).collect();
            Ok((style, n, meta))
        }
        BandSelection::Pansharpen {
            bands_1based,
            band_count,
            params,
            ms_resample,
        } => Ok((
            RenderStyle::Pansharpen {
                bands_1based: *bands_1based,
                band_count: *band_count,
                params: *params,
                ms_resample: *ms_resample,
                rescale_min: [0.0; 3],
                rescale_max: [1.0; 3],
            },
            3,
            build_band_meta(&bands_1based[..3]),
        )),
    }
}

/// Generic fallback helper executing [`DatasetReader::read`] followed by [`encode_raster_buffer`],
/// returning [`EncodedOutput`] with [`RenderPath::Generic`].
///
/// Readers should only delegate here when no passthrough, GPU, or fused CPU render path applies.
pub async fn render_via_read<R: DatasetReader + ?Sized>(
    reader: &R,
    geobox: &GeoBox,
    plan: &RenderPlan,
) -> Result<EncodedOutput, TilerError> {
    let (product, _target_dims, read_geobox, read_opts) = prepare_render_via_read(geobox, plan)?;
    let buf = reader.read(&read_geobox, &read_opts).await?;
    let out_buf = apply_custom_algorithm_if_any(buf, plan)?;
    encode_raster_buffer_validated(&out_buf, plan, product)
}

/// Like [`render_via_read`], optionally clipping pixels outside `poly_mask` to nodata/transparent
/// after custom-algorithm execution (so `POST /cog/feature` with `shape_mask=true` and a registered
/// custom algorithm preserves both the algorithm and the polygon cutline; #3352).
#[cfg(feature = "zonal")]
pub async fn render_via_read_with_poly_mask<R: DatasetReader + ?Sized>(
    reader: &R,
    geobox: &GeoBox,
    plan: &RenderPlan,
    poly_mask: Option<&crate::PolygonMask>,
) -> Result<EncodedOutput, TilerError> {
    let Some(pm) = poly_mask else {
        return render_via_read(reader, geobox, plan).await;
    };
    let (product, (target_w, target_h), read_geobox, read_opts) =
        prepare_render_via_read(geobox, plan)?;
    let buf = reader.read(&read_geobox, &read_opts).await?;
    let mut out_buf = apply_custom_algorithm_if_any(buf, plan)?;
    if out_buf.width() != target_w || out_buf.height() != target_h {
        return Err(TilerError::BadRequest(format!(
            "custom algorithm returned {}x{} buffer for {}x{} masked target grid",
            out_buf.width(),
            out_buf.height(),
            target_w,
            target_h,
        )));
    }
    apply_polygon_mask_to_buffer(&mut out_buf, pm, plan.nodata_override)?;
    encode_raster_buffer_validated(&out_buf, plan, product)
}

fn prepare_render_via_read(
    geobox: &GeoBox,
    plan: &RenderPlan,
) -> Result<(ValidatedProduct, (usize, usize), GeoBox, ReadOpts), TilerError> {
    let product = ValidatedProduct::classify(&plan.style, &plan.format)?;
    let target_geobox = ValidatedGrid::try_new(geobox)?.padded_geobox(plan.buffer_px)?;
    ValidatedGrid::try_new(&target_geobox)?;
    let target_dims = (target_geobox.width as usize, target_geobox.height as usize);
    let bands = match &plan.style {
        RenderStyle::SingleBand { band_1based, .. } => BandSelection::Indices(vec![*band_1based]),
        RenderStyle::Rgb { bands_1based, .. } => BandSelection::Indices(bands_1based.to_vec()),
        RenderStyle::MultiBand { bands_1based } => BandSelection::Indices(bands_1based.clone()),
        RenderStyle::ExprVm { prog, .. } => BandSelection::Expr(prog.clone()),
        RenderStyle::ExprRgb { progs, .. } => BandSelection::ExprMulti(progs.to_vec()),
        RenderStyle::ExprMulti { progs } => BandSelection::ExprMulti(progs.clone()),
        other => {
            return Err(TilerError::NotImplemented(format!(
                "render_via_read does not support style {}",
                other.variant_name()
            )));
        }
    };
    let halo = plan
        .custom_algorithm
        .as_ref()
        .map_or(0, |inv| inv.algorithm.halo_pixels());
    let read_geobox = if halo > 0 {
        let halo_u32 = u32::try_from(halo).map_err(|_| {
            TilerError::BadRequest(format!(
                "custom algorithm halo_pixels {halo} exceeds u32::MAX"
            ))
        })?;
        let padded = ValidatedGrid::try_new(&target_geobox)?.padded_geobox(halo_u32)?;
        ValidatedGrid::try_new(&padded)?;
        padded
    } else {
        target_geobox
    };
    let read_opts = ReadOpts {
        bands,
        resample: plan.resample,
        unscale: plan.unscale,
        nodata_override: plan.nodata_override,
        return_mask: plan.return_mask,
        ortho: plan.ortho.clone(),
    };
    Ok((product, target_dims, read_geobox, read_opts))
}

fn apply_custom_algorithm_if_any(
    buf: RasterBuffer,
    plan: &RenderPlan,
) -> Result<RasterBuffer, TilerError> {
    if let Some(inv) = &plan.custom_algorithm {
        inv.algorithm.execute(&buf, inv.params.as_deref())
    } else {
        Ok(buf)
    }
}

#[cfg(feature = "zonal")]
fn apply_polygon_mask_to_buffer(
    buf: &mut RasterBuffer,
    pm: &crate::PolygonMask,
    nodata_override: Option<f64>,
) -> Result<(), TilerError> {
    let w = buf.width();
    let h = buf.height();
    let n_px = w.saturating_mul(h);
    if n_px == 0 {
        return Ok(());
    }
    let bbox = ValidatedGrid::try_new(&buf.geobox)?
        .require_axis_aligned("render_via_read_with_poly_mask")?;
    pm.check_work_budget(n_px)?;
    let inside = pm.rasterize_all_touched_in_crs(w, h, bbox, &buf.geobox.crs);
    if inside.len() != n_px {
        return Ok(());
    }
    fn mask_slice<T: Copy>(data: &mut [T], inside: &[bool], fill_for_band: impl Fn(usize) -> T) {
        let n_px = inside.len();
        for (b, plane) in data.chunks_exact_mut(n_px).enumerate() {
            let fill = fill_for_band(b);
            for (px, &keep) in plane.iter_mut().zip(inside.iter()) {
                if !keep {
                    *px = fill;
                }
            }
        }
    }
    let band_nd = |b: usize| {
        nodata_override
            .or_else(|| buf.band_meta.get(b).and_then(|m| m.nodata))
            .filter(|v| v.is_finite())
    };
    let mask_planes = |planes: &mut crate::buffer::RasterPlanes, band_offset: usize| match planes {
        crate::buffer::RasterPlanes::F32(slab) => {
            mask_slice(slab.as_mut_slice(), &inside, |_| f32::NAN)
        }
        crate::buffer::RasterPlanes::F64(s) => mask_slice(s, &inside, |_| f64::NAN),
        crate::buffer::RasterPlanes::F16(s) => mask_slice(s, &inside, |_| half::f16::NAN),
        crate::buffer::RasterPlanes::Bool(s) | crate::buffer::RasterPlanes::U8(s) => {
            mask_slice(s, &inside, |b| {
                band_nd(band_offset + b).map_or(0, |v| v as u8)
            })
        }
        crate::buffer::RasterPlanes::I8(s) => mask_slice(s, &inside, |b| {
            band_nd(band_offset + b).map_or(0, |v| v as i8)
        }),
        crate::buffer::RasterPlanes::U16(s) => mask_slice(s, &inside, |b| {
            band_nd(band_offset + b).map_or(0, |v| v as u16)
        }),
        crate::buffer::RasterPlanes::I16(s) => mask_slice(s, &inside, |b| {
            band_nd(band_offset + b).map_or(0, |v| v as i16)
        }),
        crate::buffer::RasterPlanes::U32(s) => mask_slice(s, &inside, |b| {
            band_nd(band_offset + b).map_or(0, |v| v as u32)
        }),
        crate::buffer::RasterPlanes::I32(s) => mask_slice(s, &inside, |b| {
            band_nd(band_offset + b).map_or(0, |v| v as i32)
        }),
        crate::buffer::RasterPlanes::U64(s) => mask_slice(s, &inside, |b| {
            band_nd(band_offset + b).map_or(0, |v| v as u64)
        }),
        crate::buffer::RasterPlanes::I64(s) => mask_slice(s, &inside, |b| {
            band_nd(band_offset + b).map_or(0, |v| v as i64)
        }),
        crate::buffer::RasterPlanes::ComplexF32(s) => {
            mask_slice(s, &inside, |_| [f32::NAN, f32::NAN])
        }
        crate::buffer::RasterPlanes::ComplexF64(s) => {
            mask_slice(s, &inside, |_| [f64::NAN, f64::NAN])
        }
    };
    match &mut buf.storage {
        crate::buffer::RasterStorage::ContiguousChw { data, .. } => mask_planes(data, 0),
        crate::buffer::RasterStorage::Heterogeneous(bands) => {
            for (b, band) in bands.iter_mut().enumerate() {
                match band {
                    crate::buffer::BandBuffer::Scalar(planes) => mask_planes(planes, b),
                    crate::buffer::BandBuffer::ComplexF32 { re, im } => {
                        mask_slice(re.as_mut_slice(), &inside, |_| f32::NAN);
                        mask_slice(im.as_mut_slice(), &inside, |_| f32::NAN);
                    }
                    crate::buffer::BandBuffer::ComplexF64 { re, im } => {
                        mask_slice(re, &inside, |_| f64::NAN);
                        mask_slice(im, &inside, |_| f64::NAN);
                    }
                }
            }
        }
    }
    match &mut buf.mask {
        crate::buffer::RasterMask::AllValid => {
            let alpha: Vec<u8> = inside.iter().map(|&k| if k { 255 } else { 0 }).collect();
            buf.mask = crate::buffer::RasterMask::AlphaU8(alpha);
        }
        crate::buffer::RasterMask::AlphaU8(alpha) => {
            for (a, &keep) in alpha.iter_mut().zip(inside.iter()) {
                if !keep {
                    *a = 0;
                }
            }
        }
    }
    Ok(())
}

/// Maximum single-axis dimension supported by the bbox GeoTIFF renderers.
///
/// The underlying bbox renderer clamps output dimensions to `4096`; rejecting larger
/// GeoTIFF requests upfront prevents writing a header with the requested dimensions
/// over a clamped pixel buffer.
pub(crate) const MAX_GEOTIFF_RENDER_DIM: u32 = 4096;

/// Classify `plan` into a [`ValidatedProduct`] and validate + pad `geobox` by `plan.buffer_px`.
pub(crate) fn prepare_render_target(
    geobox: &GeoBox,
    plan: &RenderPlan,
) -> Result<(crate::output::product::ValidatedProduct, GeoBox), TilerError> {
    let product = crate::output::product::ValidatedProduct::classify(&plan.style, &plan.format)?;
    let padded =
        crate::plan::grid::ValidatedGrid::try_new(geobox)?.padded_geobox(plan.buffer_px)?;
    crate::plan::grid::ValidatedGrid::try_new(&padded)?;
    Ok((product, padded))
}

/// Encode raw little-endian CHW `f32` bytes into a GeoTIFF [`EncodedOutput`], preserving
/// affine georeferencing from `geobox.affine`.
#[cfg(any(not(target_arch = "wasm32"), feature = "stac"))]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "writer"), allow(unused_variables))]
pub(crate) fn encode_geotiff_f32_chw_output(
    geobox: &GeoBox,
    bbox: [f64; 4],
    epsg: u16,
    raw: &[u8],
    sample_type: cogzilla_raster::SampleType,
    nodata: Option<f64>,
    return_mask: bool,
    options: GeoTiffWriteOptions,
    path: RenderPath,
) -> Result<EncodedOutput, TilerError> {
    #[cfg(not(feature = "writer"))]
    {
        Err(TilerError::BadRequest(
            "GeoTIFF encoding requires the `writer` feature".into(),
        ))
    }
    #[cfg(feature = "writer")]
    {
        let grid_spec = cogzilla_tiff::geotiff::GeoTiffGridSpec {
            width: geobox.width,
            height: geobox.height,
            bbox,
            epsg,
            return_mask,
            options,
        };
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
        let bytes = cogzilla_tiff::geotiff::try_write_geotiff_typed_f32_chw_affine_with_options(
            raw,
            sample_type,
            None,
            nodata,
            |v| v,
            grid_spec,
            [aff.a, aff.b, aff.c, aff.d, aff.e, aff.f],
        )
        .map_err(|e| TilerError::BadRequest(format!("invalid GeoTIFF write options: {e}")))?;
        Ok(EncodedOutput {
            bytes,
            content_type: crate::encode::GEOTIFF_CONTENT_TYPE,
            path,
        })
    }
}

/// Encode raw little-endian CHW `f64` bytes into a typed GeoTIFF [`EncodedOutput`].
#[cfg(feature = "stac")]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "writer"), allow(unused_variables))]
pub(crate) fn encode_geotiff_f64_chw_output(
    geobox: &GeoBox,
    bbox: [f64; 4],
    epsg: u16,
    raw: &[u8],
    sample_type: cogzilla_raster::SampleType,
    nodata: Option<f64>,
    return_mask: bool,
    options: GeoTiffWriteOptions,
    path: RenderPath,
) -> Result<EncodedOutput, TilerError> {
    #[cfg(not(feature = "writer"))]
    {
        Err(TilerError::NotImplemented(
            "GeoTIFF writer feature is not enabled in this build".into(),
        ))
    }
    #[cfg(feature = "writer")]
    {
        let n_px = (geobox.width as usize).saturating_mul(geobox.height as usize);
        let vals: Vec<f64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        let bands = if n_px > 0 && vals.len() >= n_px {
            vals.len() / n_px
        } else {
            1
        };
        let grid_spec = cogzilla_tiff::geotiff::GeoTiffGridSpec {
            width: geobox.width,
            height: geobox.height,
            bbox,
            epsg,
            return_mask,
            options,
        };
        let aff = geobox.affine;
        let bytes = cogzilla_tiff::geotiff::write_geotiff_typed_f64_affine_with_options(
            &vals,
            bands,
            sample_type,
            nodata,
            grid_spec,
            Some([aff.a, aff.b, aff.c, aff.d, aff.e, aff.f]),
        );
        Ok(EncodedOutput {
            bytes,
            content_type: crate::encode::GEOTIFF_CONTENT_TYPE,
            path,
        })
    }
}

/// Prepare the sampling [`GeoBox`] and [`ReadOpts`] for a `RenderStyle::Vector` request.
#[cfg(any(all(not(target_arch = "wasm32"), feature = "mosaic"), feature = "stac"))]
pub(crate) fn prepare_vector_read(
    target_geobox: &GeoBox,
    plan: &RenderPlan,
) -> Result<(GeoBox, ReadOpts), TilerError> {
    #[cfg(not(feature = "vector"))]
    {
        let _ = (target_geobox, plan);
        Err(TilerError::BadRequest(
            "vector/contour extraction requires the `vector` feature".into(),
        ))
    }
    #[cfg(feature = "vector")]
    {
        let Some(vector) = crate::vector::extract_vector_spec(plan) else {
            unreachable!("prepare_vector_read called with non-Vector RenderStyle");
        };
        let bands = match vector.math {
            Some(prog) => BandSelection::Expr(prog.clone()),
            None => BandSelection::Indices(vec![vector.band_1based]),
        };
        let sample_geobox = vector.sample_geobox(target_geobox)?;
        let read_opts = ReadOpts {
            bands,
            resample: plan.resample,
            unscale: plan.unscale,
            nodata_override: plan.nodata_override,
            return_mask: true,
            ortho: plan.ortho.clone(),
        };
        Ok((sample_geobox, read_opts))
    }
}

/// Encode a single-band [`RasterBuffer`] into MVT / GeoJSON vector output for `plan`.
#[cfg(any(all(not(target_arch = "wasm32"), feature = "mosaic"), feature = "stac"))]
pub(crate) fn encode_vector_from_buffer(
    buf: &RasterBuffer,
    target_geobox: &GeoBox,
    clip_bbox: [f64; 4],
    sample_geobox: &GeoBox,
    plan: &RenderPlan,
) -> Result<EncodedOutput, TilerError> {
    #[cfg(not(feature = "vector"))]
    {
        let _ = (buf, target_geobox, clip_bbox, sample_geobox, plan);
        Err(TilerError::BadRequest(
            "vector/contour extraction requires the `vector` feature".into(),
        ))
    }
    #[cfg(feature = "vector")]
    {
        let Some(vector) = crate::vector::extract_vector_spec(plan) else {
            unreachable!("encode_vector_from_buffer called with non-Vector RenderStyle");
        };
        let plane = buf
            .band_to_f32(0)
            .ok_or_else(|| TilerError::BadRequest("missing vector source band".into()))?;
        vector.encode(plane, target_geobox, clip_bbox, sample_geobox, None)
    }
}

/// Reject render requests whose dimensions exceed [`MAX_GEOTIFF_RENDER_DIM`].
pub(crate) fn check_geotiff_render_dims(geobox: &GeoBox) -> Result<(), TilerError> {
    if geobox.width > MAX_GEOTIFF_RENDER_DIM || geobox.height > MAX_GEOTIFF_RENDER_DIM {
        return Err(TilerError::BadRequest(format!(
            "GeoTIFF output dimensions {}x{} exceed maximum {}x{}",
            geobox.width, geobox.height, MAX_GEOTIFF_RENDER_DIM, MAX_GEOTIFF_RENDER_DIM
        )));
    }
    Ok(())
}

/// Resolve the EPSG code to write into GeoTIFF GeoKeys for `geobox`.
///
/// Validates that any explicit [`GeoBox::epsg`] tag is consistent with [`GeoBox::crs`],
/// returning [`TilerError::BadRequest`] on mismatch or when the CRS has no known EPSG code
/// rather than silently tagging a projected CRS as `EPSG:4326`.
#[cfg(any(not(target_arch = "wasm32"), feature = "writer", feature = "stac"))]
pub(crate) fn geobox_geotiff_epsg(geobox: &GeoBox) -> Result<u16, TilerError> {
    let epsg = geobox
        .validated_epsg()
        .map_err(|e| TilerError::BadRequest(format!("cannot encode GeoTIFF: {e}")))?;
    let epsg = epsg.ok_or_else(|| {
        TilerError::BadRequest(format!(
            "cannot encode GeoTIFF: GeoBox CRS {:?} has no known EPSG code for GeoKeys; \
             construct the GeoBox with an EPSG code (e.g. GeoBox::try_with_epsg or GeoBox::from_bbox_epsg)",
            geobox.crs
        ))
    })?;
    // GeoKey values are 16-bit.
    u16::try_from(epsg).map_err(|_| {
        TilerError::BadRequest(format!(
            "cannot encode GeoTIFF: EPSG:{epsg} does not fit a 16-bit GeoKey"
        ))
    })
}

#[cfg(feature = "writer")]
fn raster_planes_geotiff_sample(planes: &RasterPlanes) -> Result<GeoTiffSample, TilerError> {
    match planes {
        RasterPlanes::Bool(_) | RasterPlanes::U8(_) => Ok(GeoTiffSample::U8),
        RasterPlanes::I8(_) => Ok(GeoTiffSample::I8),
        RasterPlanes::U16(_) => Ok(GeoTiffSample::U16),
        RasterPlanes::I16(_) => Ok(GeoTiffSample::I16),
        RasterPlanes::U32(_) => Ok(GeoTiffSample::U32),
        RasterPlanes::I32(_) => Ok(GeoTiffSample::I32),
        RasterPlanes::U64(_) => Ok(GeoTiffSample::U64),
        RasterPlanes::I64(_) => Ok(GeoTiffSample::I64),
        RasterPlanes::F32(_) => Ok(GeoTiffSample::F32),
        RasterPlanes::F64(_) => Ok(GeoTiffSample::F64),
        RasterPlanes::F16(_) | RasterPlanes::ComplexF32(_) | RasterPlanes::ComplexF64(_) => {
            Err(TilerError::BadRequest(format!(
                "cannot encode GeoTIFF: unsupported sample type {:?}",
                planes.sample_type()
            )))
        }
    }
}

#[cfg(feature = "writer")]
fn write_raster_planes_le(out: &mut bytes::BytesMut, planes: &RasterPlanes, count: usize) {
    if !matches!(
        planes,
        RasterPlanes::F16(_) | RasterPlanes::ComplexF32(_) | RasterPlanes::ComplexF64(_)
    ) {
        planes.write_le_bytes(out, count);
    }
}

#[cfg(feature = "writer")]
fn write_mask_plane_le(out: &mut bytes::BytesMut, alpha: &[u8], sample: GeoTiffSample) {
    // Byte and UInt16 alpha is opacity. Full opacity is the largest value of the type.
    macro_rules! put {
        ($on:literal, $off:literal) => {
            for &a in alpha {
                out.extend_from_slice(&(if a != 0 { $on } else { $off }).to_le_bytes());
            }
        };
    }
    match sample {
        GeoTiffSample::U8 => out.extend_from_slice(alpha),
        GeoTiffSample::I8 => put!(127i8, 0i8),
        GeoTiffSample::U16 => {
            for &a in alpha {
                out.extend_from_slice(&(u16::from(a) * 257).to_le_bytes());
            }
        }
        GeoTiffSample::I16 => put!(255i16, 0i16),
        GeoTiffSample::U32 => put!(255u32, 0u32),
        GeoTiffSample::I32 => put!(255i32, 0i32),
        GeoTiffSample::U64 => put!(255u64, 0u64),
        GeoTiffSample::I64 => put!(255i64, 0i64),
        GeoTiffSample::F32 => put!(255.0f32, 0.0f32),
        GeoTiffSample::F64 => put!(255.0f64, 0.0f64),
    }
}

/// How to store pixel validity when exporting a raster buffer to GeoTIFF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeoTiffBufferMask {
    /// Keep the source nodata tag without writing a mask.
    None,
    /// Append the mask as an alpha band in the data sample type. GDAL reads it as validity only
    /// in `UInt8` and `UInt16` files with one or three data bands.
    Alpha,
    /// Write a 1-bit dataset mask instead of a nodata tag, preserving the data band count.
    Internal,
    /// Write a 1-bit dataset mask and keep the nodata tag. No valid sample may equal the nodata.
    InternalWithNodata,
}

impl GeoTiffBufferMask {
    /// Whether GDAL reads alpha beside this many data bands as validity. A nodata tag or a
    /// dataset mask still takes precedence.
    #[cfg(feature = "writer")]
    pub(crate) fn gdal_reads_alpha(sample: SampleType, data_bands: usize) -> bool {
        let opacity = matches!(
            sample,
            SampleType::Bool | SampleType::Uint8 | SampleType::Uint16
        );
        opacity && matches!(data_bands, 1 | 3)
    }

    /// Placement of a requested mask that GDAL reads as dataset validity.
    #[cfg(feature = "writer")]
    fn readable_by_gdal(buf: &RasterBuffer) -> Self {
        let sample = match &buf.storage {
            RasterStorage::ContiguousChw { data, .. } => Some(data.sample_type()),
            RasterStorage::Heterogeneous(_) => None,
        };
        if sample.is_some_and(|sample| Self::gdal_reads_alpha(sample, buf.bands())) {
            Self::Alpha
        } else {
            Self::Internal
        }
    }
}

/// What [`encode_geotiff_bands`] writes besides the samples of a [`RasterBuffer`].
#[cfg(feature = "writer")]
#[derive(Debug, Default)]
pub(crate) struct GeoTiffBandLayout<'a> {
    /// Append `buf.mask` as an alpha band.
    pub(crate) append_alpha: bool,
    /// The last band already holds alpha of this kind.
    pub(crate) last_band_alpha: Option<cogzilla_codec::AlphaKind>,
    /// 1-bit dataset mask, zero = invalid.
    pub(crate) mask: Option<Vec<u8>>,
    pub(crate) nodata: Option<f64>,
    pub(crate) gdal_metadata: Option<&'a str>,
}

/// Encode all bands of a [`RasterBuffer`] with explicit GeoTIFF mask placement.
pub fn encode_geotiff_from_buffer(
    buf: &RasterBuffer,
    opts: GeoTiffWriteOptions,
    placement: GeoTiffBufferMask,
) -> Result<EncodedOutput, TilerError> {
    #[cfg(not(feature = "writer"))]
    {
        let _ = (buf, opts, placement);
        Err(TilerError::BadRequest(
            "GeoTIFF encoding requires the `writer` feature".into(),
        ))
    }
    #[cfg(feature = "writer")]
    {
        let internal = matches!(
            placement,
            GeoTiffBufferMask::Internal | GeoTiffBufferMask::InternalWithNodata
        );
        let layout = GeoTiffBandLayout {
            append_alpha: placement == GeoTiffBufferMask::Alpha,
            mask: internal.then(|| buf.mask.to_alpha_vec(buf.pixels())),
            nodata: buf
                .band_meta
                .first()
                .and_then(|m| m.nodata)
                .filter(|_| match placement {
                    GeoTiffBufferMask::None | GeoTiffBufferMask::InternalWithNodata => true,
                    GeoTiffBufferMask::Internal => false,
                    // GDAL would read validity from nodata and ignore the alpha band.
                    GeoTiffBufferMask::Alpha => {
                        GeoTiffBufferMask::readable_by_gdal(buf) != GeoTiffBufferMask::Alpha
                    }
                }),
            ..GeoTiffBandLayout::default()
        };
        encode_geotiff_bands(buf, opts, layout)
    }
}

/// Encode all bands of a [`RasterBuffer`] with an explicit band and tag layout.
#[cfg(feature = "writer")]
pub(crate) fn encode_geotiff_bands(
    buf: &RasterBuffer,
    opts: GeoTiffWriteOptions,
    layout: GeoTiffBandLayout<'_>,
) -> Result<EncodedOutput, TilerError> {
    let w = buf.width();
    let h = buf.height();
    let n = buf.pixels();
    let bands = buf.bands();
    if w == 0 || h == 0 || bands == 0 {
        return Err(TilerError::BadRequest(format!(
            "cannot encode empty GeoTIFF ({bands}x{h}x{w})"
        )));
    }
    let epsg = geobox_geotiff_epsg(&buf.geobox)?;
    let t = buf.geobox.affine;
    let affine = [t.a, t.b, t.c, t.d, t.e, t.f];
    let nodata_str = layout.nodata.map(|nd| {
        if nd.is_nan() {
            "nan".to_string()
        } else {
            nd.to_string()
        }
    });

    let append_alpha = layout.append_alpha;
    let alpha_code = match layout.last_band_alpha {
        Some(cogzilla_codec::AlphaKind::Associated) => Some(1),
        Some(cogzilla_codec::AlphaKind::Unassociated) => Some(2),
        None => append_alpha.then_some(2),
    };
    let total_bands = u16::try_from(bands + usize::from(append_alpha))
        .map_err(|_| TilerError::BadRequest(format!("too many bands for GeoTIFF: {bands}")))?;
    let data_bands = total_bands - u16::from(alpha_code.is_some());
    let (mask, gdal_metadata) = (layout.mask, layout.gdal_metadata);
    let write_with_spec = |sample: GeoTiffSample,
                           write_data: &mut dyn FnMut(&mut bytes::BytesMut)|
     -> Result<bytes::Bytes, TilerError> {
        let is_rgb =
            data_bands == 3 && (sample == GeoTiffSample::U8 || layout.last_band_alpha.is_some());
        let photometric = if is_rgb {
            GeoTiffPhotometric::Rgb
        } else {
            GeoTiffPhotometric::MinIsBlack
        };
        let mut extra = vec![0; usize::from(data_bands - if is_rgb { 3 } else { 1 })];
        extra.extend(alpha_code);
        let spec = GeoTiffSpec {
            width: w as u32,
            height: h as u32,
            bands: total_bands,
            sample,
            sample_format_tag: true,
            layout: GeoTiffLayout::Planar,
            photometric,
            extra_samples: &extra,
            nodata: nodata_str.as_deref(),
            bbox: buf.geobox.bounds(),
            epsg,
        };
        let write_pixels = |out: &mut bytes::BytesMut| {
            write_data(out);
            if append_alpha {
                write_mask_plane_le(out, &buf.mask.to_alpha_vec(n), sample);
            }
        };
        try_write_geotiff_affine_with_metadata(
            &spec,
            affine,
            opts,
            mask,
            gdal_metadata,
            write_pixels,
        )
        .map_err(|e| TilerError::BadRequest(e.to_string()))
    };

    let bytes = match &buf.storage {
        RasterStorage::ContiguousChw { bands: c, data } => {
            let expected = c
                .checked_mul(n)
                .ok_or_else(|| TilerError::BadRequest("raster sample count overflow".into()))?;
            if data.len() < expected {
                return Err(TilerError::BadRequest(format!(
                    "contiguous raster buffer truncated: expected {expected} samples, got {}",
                    data.len()
                )));
            }
            let sample = raster_planes_geotiff_sample(data)?;
            write_with_spec(sample, &mut |out| {
                write_raster_planes_le(out, data, expected)
            })?
        }
        RasterStorage::Heterogeneous(band_bufs) => {
            let uniform_sample: Option<GeoTiffSample> = band_bufs
                .iter()
                .map(|b| match b {
                    BandBuffer::Scalar(p) => raster_planes_geotiff_sample(p).ok(),
                    BandBuffer::ComplexF32 { .. } | BandBuffer::ComplexF64 { .. } => None,
                })
                .try_fold(None, |acc, cur| {
                    let s = cur?;
                    match acc {
                        None => Some(Some(s)),
                        Some(prev) if prev == s => Some(Some(prev)),
                        Some(_) => None,
                    }
                })
                .flatten();

            if let Some(sample) = uniform_sample {
                write_with_spec(sample, &mut |out| {
                    for b in band_bufs {
                        if let BandBuffer::Scalar(p) = b {
                            write_raster_planes_le(out, p, n);
                        }
                    }
                })?
            } else {
                let mut planes: Vec<Vec<f32>> = Vec::with_capacity(bands);
                for b in 0..bands {
                    let p = buf
                        .band_to_f32(b)
                        .ok_or_else(|| TilerError::BadRequest(format!("missing band plane {b}")))?;
                    planes.push(p);
                }
                write_with_spec(GeoTiffSample::F32, &mut |out| {
                    for p in &planes {
                        for &v in p.iter().take(n) {
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                })?
            }
        }
    };

    Ok(EncodedOutput {
        bytes,
        content_type: "image/tiff; application=geotiff",
        path: RenderPath::Generic,
    })
}

/// Generic fallback encoder turning a [`RasterBuffer`] into [`EncodedOutput`] according to `plan`.
/// Always reports [`RenderPath::Generic`].
pub fn encode_raster_buffer(
    buf: &RasterBuffer,
    plan: &RenderPlan,
) -> Result<EncodedOutput, TilerError> {
    let product = ValidatedProduct::classify(&plan.style, &plan.format)?;
    encode_raster_buffer_validated(buf, plan, product)
}

/// Linear `[lo, hi] -> [0, 1]` normalization in `f64`. Only a truly zero-width or non-finite
/// span collapses to `0.0`; narrow-but-valid intervals (e.g. `0..1e-13`) still scale.
#[inline]
fn normalize_rescale(v: f32, lo: f32, hi: f32) -> f64 {
    let diff = f64::from(hi) - f64::from(lo);
    if !diff.is_finite() || diff == 0.0 {
        return 0.0;
    }
    let t = (f64::from(v) - f64::from(lo)) / diff;
    if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) }
}

fn encode_raster_buffer_validated(
    buf: &RasterBuffer,
    plan: &RenderPlan,
    product: ValidatedProduct,
) -> Result<EncodedOutput, TilerError> {
    let (w, h, n, c) = (buf.width(), buf.height(), buf.pixels(), buf.bands().max(1));
    match product {
        ValidatedProduct::VectorGeoJson | ValidatedProduct::VectorMvt => {
            return Err(TilerError::NotImplemented(
                "vector tile rendering requires a specialized DatasetReader::render implementation"
                    .into(),
            ));
        }
        ValidatedProduct::GeoTiff(opts) => {
            #[cfg(feature = "writer")]
            let masked = GeoTiffBufferMask::readable_by_gdal(buf);
            #[cfg(not(feature = "writer"))]
            let masked = GeoTiffBufferMask::Internal;
            let placement = if plan.return_mask {
                masked
            } else {
                GeoTiffBufferMask::None
            };
            return encode_geotiff_from_buffer(buf, opts, placement);
        }
        ValidatedProduct::Numeric(fmt @ (OutputFormat::RawF64 | OutputFormat::NpyF64)) => {
            let shape = crate::buffer::ChwShape::new(c, h, w);
            let total_samples = shape
                .samples()
                .ok_or_else(|| TilerError::BadRequest("CHW raster sample count overflow".into()))?;
            let mut vals = Vec::with_capacity(total_samples);
            for b in 0..c {
                let p = buf
                    .band_as_f64(b)
                    .ok_or_else(|| TilerError::BadRequest(format!("missing band plane {b}")))?;
                if p.len() != n {
                    return Err(TilerError::BadRequest(format!(
                        "band plane {b} length mismatch: expected {n} samples, got {}",
                        p.len()
                    )));
                }
                vals.extend_from_slice(&p);
            }
            let bytes = match fmt {
                OutputFormat::NpyF64 => {
                    if plan.return_mask
                        && let Some(alpha) = buf.mask.as_alpha_slice()
                    {
                        let alpha_f32: Vec<f32> = alpha.iter().map(|&a| f32::from(a)).collect();
                        cogzilla_kernel::encode_npy_typed_f64_with_alpha(
                            &vals,
                            c,
                            h,
                            w,
                            cogzilla_raster::SampleType::Float64,
                            None,
                            Some(alpha_f32.as_slice()),
                            true,
                            |v| v,
                        )
                    } else {
                        cogzilla_kernel::encode_npy_typed_f64(
                            &vals,
                            c,
                            h,
                            w,
                            cogzilla_raster::SampleType::Float64,
                            None,
                            plan.return_mask,
                        )
                    }
                }
                OutputFormat::RawF64 => {
                    let out_bytes = shape.byte_len(8).ok_or_else(|| {
                        TilerError::BadRequest("CHW f64 raster byte length overflow".into())
                    })?;
                    let mut out = Vec::with_capacity(out_bytes);
                    for &v in &vals {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                    bytes::Bytes::from(out)
                }
                _ => unreachable!(),
            };
            return Ok(EncodedOutput {
                bytes,
                content_type: raster_content_type(fmt),
                path: RenderPath::Generic,
            });
        }
        ValidatedProduct::Numeric(_)
        | ValidatedProduct::AutoVisual
        | ValidatedProduct::Visual(_) => {}
    }

    let planes: Vec<std::borrow::Cow<'_, [f32]>> = (0..c)
        .map(|b| {
            buf.band_as_f32(b)
                .ok_or_else(|| TilerError::BadRequest(format!("missing band plane {b}")))
        })
        .collect::<Result<_, _>>()?;
    let plane_refs: Vec<&[f32]> = planes.iter().map(std::borrow::Cow::as_ref).collect();

    if let ValidatedProduct::Numeric(fmt) = product {
        let bytes = match fmt {
            OutputFormat::Npy => {
                if plan.return_mask {
                    let mask_plane: Vec<f32> = if let Some(alpha) = buf.mask.as_alpha_slice() {
                        alpha.iter().map(|&a| f32::from(a)).collect()
                    } else {
                        (0..n)
                            .map(|i| {
                                if plane_refs.iter().any(|p| p[i].is_finite()) {
                                    255.0
                                } else {
                                    0.0
                                }
                            })
                            .collect()
                    };
                    let mut all_planes = Vec::with_capacity(plane_refs.len() + 1);
                    all_planes.extend_from_slice(&plane_refs);
                    all_planes.push(&mask_plane);
                    encode_npy_f32_planes(&all_planes, w, h)
                } else {
                    encode_npy_f32_planes(&plane_refs, w, h)
                }
            }
            OutputFormat::RawF32 => {
                let mut out = Vec::with_capacity(c * n * 4);
                for p in &plane_refs {
                    for &v in *p {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                bytes::Bytes::from(out)
            }
            _ => unreachable!("ValidatedProduct::Numeric only wraps RawF32/RawF64/Npy/NpyF64"),
        };
        return Ok(EncodedOutput {
            bytes,
            content_type: raster_content_type(fmt),
            path: RenderPath::Generic,
        });
    }

    let alpha = buf.mask.to_alpha_vec(n);
    let mut rgba = vec![0u8; n * 4];
    let has_custom_alg = plan.custom_algorithm.is_some();
    let render_single_band =
        |plane: &[f32], rescale: (f32, f32), colormap: ColormapName, rgba: &mut [u8]| {
            let (lo, hi) = rescale;
            if let Some(ref cmap) = plan.custom_colormap {
                cogzilla_kernel::ScalarColorizer::new(rescale, colormap, Some(cmap), None)
                    .with_palette_alpha(plan.return_mask)
                    .colorize_masked_into(&mut rgba[..n * 4], &plane[..n], &alpha[..n]);
                for (px, &a) in rgba[..n * 4]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(&alpha[..n])
                {
                    px[3] = ((u16::from(px[3]) * u16::from(a) + 127) / 255) as u8;
                }
            } else {
                let lut = colormap.lut().rgb_table();
                for i in 0..n {
                    let idx = (normalize_rescale(plane[i], lo, hi) * 255.0).round() as usize;
                    let rgb = lut[idx.min(255)];
                    rgba[i * 4] = rgb[0];
                    rgba[i * 4 + 1] = rgb[1];
                    rgba[i * 4 + 2] = rgb[2];
                    rgba[i * 4 + 3] = alpha[i];
                }
            }
        };
    let render_rgb = |rescale_min: [f32; 3], rescale_max: [f32; 3], rgba: &mut [u8]| {
        for i in 0..n {
            for k in 0..3 {
                let v = plane_refs[k][i];
                let lo = rescale_min[k];
                let hi = rescale_max[k];
                let t = normalize_rescale(v, lo, hi);
                rgba[i * 4 + k] = (t * 255.0).round() as u8;
            }
            rgba[i * 4 + 3] = alpha[i];
        }
    };
    match &plan.style {
        RenderStyle::Rgb {
            rescale_min,
            rescale_max,
            ..
        }
        | RenderStyle::ExprRgb {
            rescale_min,
            rescale_max,
            ..
        } if plane_refs.len() >= 3 => {
            render_rgb(*rescale_min, *rescale_max, &mut rgba);
        }
        RenderStyle::Rgb {
            rescale_min,
            rescale_max,
            ..
        }
        | RenderStyle::ExprRgb {
            rescale_min,
            rescale_max,
            ..
        } if has_custom_alg && plane_refs.len() == 1 => {
            render_single_band(
                plane_refs[0],
                (rescale_min[0], rescale_max[0]),
                ColormapName::Grayscale,
                &mut rgba,
            );
        }
        RenderStyle::SingleBand {
            rescale, colormap, ..
        }
        | RenderStyle::ExprVm {
            rescale, colormap, ..
        } => {
            if has_custom_alg && plane_refs.len() >= 3 && plan.custom_colormap.is_none() {
                render_rgb([rescale.0; 3], [rescale.1; 3], &mut rgba);
            } else {
                render_single_band(plane_refs[0], *rescale, *colormap, &mut rgba);
            }
        }
        other => {
            return Err(TilerError::NotImplemented(format!(
                "encode_raster_buffer does not support style {}",
                other.variant_name()
            )));
        }
    }
    if let Some(ref formula) = plan.color_formula {
        formula.apply_rgba(
            rgba.as_chunks_mut::<4>().0,
            cogzilla_kernel::color_formula::Transparent::Skip,
        );
    }
    let fmt = match product {
        ValidatedProduct::AutoVisual
            if plan.return_mask && rgba.chunks_exact(4).any(|px| px[3] < 255) =>
        {
            OutputFormat::Png
        }
        ValidatedProduct::AutoVisual => OutputFormat::Jpeg { quality: 85 },
        ValidatedProduct::Visual(f) => f,
        _ => unreachable!("visual arm only handles AutoVisual and Visual"),
    };
    Ok(EncodedOutput {
        bytes: encode_rgba_output(w, h, &rgba, fmt, plan.return_mask),
        content_type: raster_content_type(fmt),
        path: RenderPath::Generic,
    })
}

/// Validate a numeric `[counts, edges]` JSON histogram: every count must be a non-negative
/// finite number, every edge a finite number, and non-empty counts need `counts.len() + 1` edges.
#[cfg(feature = "zonal")]
fn numeric_histogram_from_json(
    raw_counts: &[serde_json::Value],
    raw_edges: &[serde_json::Value],
) -> Option<BandHistogram> {
    let invalid = |why: &str| Some(BandHistogram::Error(format!("invalid histogram: {why}")));
    let mut edges = Vec::with_capacity(raw_edges.len());
    for x in raw_edges {
        match x.as_f64() {
            Some(e) if e.is_finite() => edges.push(e),
            _ => return invalid("edges must be finite numbers"),
        }
    }
    if raw_counts
        .iter()
        .any(|x| !x.as_f64().is_some_and(|c| c.is_finite() && c >= 0.0))
    {
        return invalid("counts must be non-negative finite numbers");
    }
    if !raw_counts.is_empty() && edges.len() != raw_counts.len() + 1 {
        return invalid("edges must be one longer than counts");
    }
    if raw_counts.iter().all(|x| x.is_u64()) {
        let counts: Vec<u64> = raw_counts.iter().filter_map(|x| x.as_u64()).collect();
        Some(BandHistogram::NumericInt(counts, edges))
    } else {
        let counts: Vec<f64> = raw_counts.iter().filter_map(|x| x.as_f64()).collect();
        Some(BandHistogram::NumericFloat(counts, edges))
    }
}

/// Typed [`DatasetStatistics`] from a JSON object of per-band statistics.
#[cfg(feature = "zonal")]
pub(crate) fn json_to_dataset_stats(v: &serde_json::Value) -> DatasetStatistics {
    let bands = v
        .as_object()
        .into_iter()
        .flatten()
        .map(|(k, v)| (k.clone(), json_to_band_stats(v)))
        .collect();
    DatasetStatistics { bands }
}

/// Convert a TiTiler-compatible per-band JSON statistics object into a typed [`BandStats`],
/// preserving categorical `categories`, categorical `histogram` payloads, and sorted percentiles.
#[cfg(feature = "zonal")]
pub(crate) fn json_to_band_stats(v: &serde_json::Value) -> BandStats {
    let f = |k: &str| v.get(k).and_then(|x| x.as_f64());
    let scalar = |x: &serde_json::Value| {
        x.as_u64()
            .map(StatScalar::U64)
            .or_else(|| x.as_i64().map(StatScalar::I64))
            .or_else(|| x.as_f64().map(StatScalar::F64))
    };
    let count_field = |k: &str| {
        v.get(k)
            .and_then(|x| {
                x.as_u64()
                    .map(|n| StatCount::Int(n as usize))
                    .or_else(|| x.as_f64().map(StatCount::Float))
            })
            .unwrap_or(StatCount::Int(0))
    };

    let categories = v.get("categories").and_then(|c| c.as_object()).cloned();
    let category_areas = v.get("category_areas").and_then(|c| c.as_object()).cloned();

    let hist = if let Some(message) = v["histogram"]["error"].as_str() {
        BandHistogram::Error(message.to_owned())
    } else if categories.is_some() {
        BandHistogram::Categorical(
            v.get("histogram")
                .cloned()
                .unwrap_or_else(|| serde_json::json!([[], []])),
        )
    } else {
        match v.get("histogram") {
            None => BandHistogram::NumericInt(Vec::new(), Vec::new()),
            Some(h) => match h.as_array().map(Vec::as_slice) {
                Some([counts_val, edges_val]) => {
                    match (counts_val.as_array(), edges_val.as_array()) {
                        (Some(counts), Some(edges)) => numeric_histogram_from_json(counts, edges)
                            .unwrap_or_else(|| {
                                BandHistogram::Error("invalid numeric histogram".to_owned())
                            }),
                        _ => BandHistogram::Error("invalid numeric histogram shape".to_owned()),
                    }
                }
                _ => BandHistogram::Error("invalid numeric histogram shape".to_owned()),
            },
        }
    };

    let mut percentiles = Vec::new();
    if let Some(obj) = v.as_object() {
        for (k, val) in obj {
            if let Some(rest) = k.strip_prefix("percentile_")
                && let Ok(p) = rest.parse::<f64>()
            {
                percentiles.push((p, scalar(val)));
            }
        }
    }
    percentiles.sort_by(|a, b| a.0.total_cmp(&b.0));

    BandStats {
        min: v.get("min").and_then(scalar),
        max: v.get("max").and_then(scalar),
        mean: f("mean"),
        count: count_field("count"),
        sum: f("sum").unwrap_or(0.0),
        std: f("std"),
        median: v.get("median").and_then(scalar),
        majority: v.get("majority").and_then(scalar),
        minority: v.get("minority").and_then(scalar),
        unique: count_field("unique"),
        valid_percent: f("valid_percent").unwrap_or(0.0),
        masked_pixels: count_field("masked_pixels"),
        valid_pixels: count_field("valid_pixels"),
        percentiles,
        histogram: hist,
        categories,
        category_areas,
        area: v.get("area").map(|a| a.as_f64()),
        length: f("length"),
        description: v
            .get("description")
            .and_then(|d| d.as_str())
            .map(String::from),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
