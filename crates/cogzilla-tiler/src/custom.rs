//! Opt-in extension traits for custom [`DatasetReader`]s (`ErasedDatasetReader`) and
//! pluggable CPU pixel algorithms (`CustomAlgorithm`).
//!
//! Built-in readers (`CogReader`, `MultiCogReader`, `ZarrReader`, `StacReader`, `MosaicReader`)
//! and built-in algorithms/colormaps remain 100% statically dispatched with zero vtable overhead.
//! Dynamic dispatch is paid ONLY when opting into [`crate::Dataset::Custom`] or
//! [`crate::RenderPlan::custom_algorithm`].

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use cogzilla_io::{MaybeSend, MaybeSync};
use cogzilla_tms::GeoBox;

use crate::buffer::RasterBuffer;
use crate::error::TilerError;
use crate::plan::{
    DatasetInfo, EncodedOutput, PointOpts, PointResult, ReadOpts, RenderPlan, Target,
};
#[cfg(feature = "zonal")]
use crate::plan::{DatasetStatistics, DatasetStatsOpts};
use crate::reader::DatasetReader;

/// Target-portable boxed future (`+ Send` on native, single-threaded on `wasm32`).
#[cfg(not(target_arch = "wasm32"))]
pub type TilerBoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Target-portable boxed future (`+ Send` on native, single-threaded on `wasm32`).
#[cfg(target_arch = "wasm32")]
pub type TilerBoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

/// Object-safe counterpart to [`DatasetReader`] backing [`crate::Dataset::Custom`].
///
/// Every [`DatasetReader`] automatically implements [`ErasedDatasetReader`] via a blanket impl.
/// Built-in [`crate::Dataset`] variants do NOT use this trait and retain static enum dispatch.
pub trait ErasedDatasetReader: MaybeSend + MaybeSync + 'static {
    /// Return summary spatial & band metadata for this dataset.
    fn info(&self) -> DatasetInfo;

    /// Fallible version of [`Self::info`].
    fn try_info(&self) -> Result<DatasetInfo, TilerError>;

    /// Output band names for a disjoint zone, without reading pixel data.
    #[cfg(feature = "polygon-stats")]
    fn stats_band_names<'a>(
        &'a self,
        _bounds: [f64; 4],
        opts: &'a ReadOpts,
    ) -> TilerBoxFuture<'a, Result<Vec<String>, TilerError>> {
        Box::pin(async move { crate::polygon_stats::selected_names(&opts.bands, self.try_info()?) })
    }

    /// Reference grid for polygon statistics.
    #[cfg(feature = "polygon-stats")]
    fn stats_reference_grid<'a>(
        &'a self,
        _bounds: [f64; 4],
        _ortho: &'a crate::ortho::OrthoOptions,
    ) -> TilerBoxFuture<'a, Result<Option<GeoBox>, TilerError>> {
        Box::pin(async move { crate::polygon_stats::reference_grid(self.try_info()?) })
    }

    /// Resolve the underlying reader’s native statistics grid.
    #[cfg(feature = "polygon-stats")]
    fn native_stats_dims<'a>(
        &'a self,
        bounds: [f64; 4],
        width: Option<u32>,
        height: Option<u32>,
        ortho: &'a crate::ortho::OrthoOptions,
    ) -> TilerBoxFuture<'a, Result<(u32, u32), TilerError>>;

    /// Band count without necessarily computing full [`DatasetInfo`].
    fn band_count(&self) -> u16 {
        self.info().band_count
    }

    /// Default data bands read when a request names none (skipping any alpha channel).
    fn default_bands(&self) -> crate::output::DefaultBands {
        self.band_count().into()
    }

    /// Read a typed `(C, H, W)` [`RasterBuffer`] aligned to `geobox`.
    fn read<'a>(
        &'a self,
        geobox: &'a GeoBox,
        opts: &'a ReadOpts,
    ) -> TilerBoxFuture<'a, Result<RasterBuffer, TilerError>>;

    /// Render an encoded raster or vector tile directly from `geobox` and `plan`.
    fn render<'a>(
        &'a self,
        geobox: &'a GeoBox,
        plan: &'a RenderPlan,
    ) -> TilerBoxFuture<'a, Result<EncodedOutput, TilerError>>;

    /// Render `plan` onto `target`.
    fn render_target<'a>(
        &'a self,
        target: &'a Target,
        plan: &'a RenderPlan,
    ) -> TilerBoxFuture<'a, Result<EncodedOutput, TilerError>>;

    /// Sample exact dataset values at WGS84 `(lon, lat)`.
    fn point<'a>(
        &'a self,
        lon: f64,
        lat: f64,
        opts: &'a PointOpts,
    ) -> TilerBoxFuture<'a, Result<PointResult, TilerError>>;

    /// Compute typed per-band dataset summary statistics.
    #[cfg(feature = "zonal")]
    fn statistics<'a>(
        &'a self,
        opts: &'a DatasetStatsOpts,
    ) -> TilerBoxFuture<'a, Result<DatasetStatistics, TilerError>>;

    /// Shared transient working-memory budget backing this reader, if any.
    fn working_mem(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>>;
}

impl<R: DatasetReader + 'static> ErasedDatasetReader for R {
    fn info(&self) -> DatasetInfo {
        DatasetReader::info(self)
    }

    fn default_bands(&self) -> crate::output::DefaultBands {
        DatasetReader::default_bands(self)
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        DatasetReader::try_info(self)
    }

    #[cfg(feature = "polygon-stats")]
    fn stats_band_names<'a>(
        &'a self,
        bounds: [f64; 4],
        opts: &'a ReadOpts,
    ) -> TilerBoxFuture<'a, Result<Vec<String>, TilerError>> {
        Box::pin(DatasetReader::stats_band_names(self, bounds, opts))
    }

    #[cfg(feature = "polygon-stats")]
    fn stats_reference_grid<'a>(
        &'a self,
        bounds: [f64; 4],
        ortho: &'a crate::ortho::OrthoOptions,
    ) -> TilerBoxFuture<'a, Result<Option<GeoBox>, TilerError>> {
        Box::pin(DatasetReader::stats_reference_grid(self, bounds, ortho))
    }

    #[cfg(feature = "polygon-stats")]
    fn native_stats_dims<'a>(
        &'a self,
        bounds: [f64; 4],
        width: Option<u32>,
        height: Option<u32>,
        ortho: &'a crate::ortho::OrthoOptions,
    ) -> TilerBoxFuture<'a, Result<(u32, u32), TilerError>> {
        Box::pin(DatasetReader::native_stats_dims(
            self, bounds, width, height, ortho,
        ))
    }

    fn read<'a>(
        &'a self,
        geobox: &'a GeoBox,
        opts: &'a ReadOpts,
    ) -> TilerBoxFuture<'a, Result<RasterBuffer, TilerError>> {
        Box::pin(DatasetReader::read(self, geobox, opts))
    }

    fn render<'a>(
        &'a self,
        geobox: &'a GeoBox,
        plan: &'a RenderPlan,
    ) -> TilerBoxFuture<'a, Result<EncodedOutput, TilerError>> {
        Box::pin(DatasetReader::render(self, geobox, plan))
    }

    fn render_target<'a>(
        &'a self,
        target: &'a Target,
        plan: &'a RenderPlan,
    ) -> TilerBoxFuture<'a, Result<EncodedOutput, TilerError>> {
        Box::pin(DatasetReader::render_target(self, target, plan))
    }

    fn point<'a>(
        &'a self,
        lon: f64,
        lat: f64,
        opts: &'a PointOpts,
    ) -> TilerBoxFuture<'a, Result<PointResult, TilerError>> {
        Box::pin(DatasetReader::point(self, lon, lat, opts))
    }

    #[cfg(feature = "zonal")]
    fn statistics<'a>(
        &'a self,
        opts: &'a DatasetStatsOpts,
    ) -> TilerBoxFuture<'a, Result<DatasetStatistics, TilerError>> {
        Box::pin(DatasetReader::statistics(self, opts))
    }

    fn working_mem(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        DatasetReader::working_mem(self)
    }
}

/// Shared handle to a type-erased [`DatasetReader`].
pub type DynDatasetReader = Arc<dyn ErasedDatasetReader>;

impl DatasetReader for DynDatasetReader {
    fn info(&self) -> DatasetInfo {
        (**self).info()
    }

    fn default_bands(&self) -> crate::output::DefaultBands {
        (**self).default_bands()
    }

    fn try_info(&self) -> Result<DatasetInfo, TilerError> {
        (**self).try_info()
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
        let reader = Arc::clone(self);
        let geobox = geobox.clone();
        let opts = opts.clone();
        async move { (*reader).read(&geobox, &opts).await }
    }

    fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> impl Future<Output = Result<EncodedOutput, TilerError>> + MaybeSend {
        let reader = Arc::clone(self);
        let geobox = geobox.clone();
        let plan = plan.clone();
        async move { (*reader).render(&geobox, &plan).await }
    }

    fn render_target(
        &self,
        target: &Target,
        plan: &RenderPlan,
    ) -> impl Future<Output = Result<EncodedOutput, TilerError>> + MaybeSend {
        let reader = Arc::clone(self);
        let target = target.clone();
        let plan = plan.clone();
        async move { (*reader).render_target(&target, &plan).await }
    }

    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> impl Future<Output = Result<PointResult, TilerError>> + MaybeSend {
        let reader = Arc::clone(self);
        let opts = opts.clone();
        async move { (*reader).point(lon, lat, &opts).await }
    }

    #[cfg(feature = "zonal")]
    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl Future<Output = Result<DatasetStatistics, TilerError>> + MaybeSend {
        let reader = Arc::clone(self);
        let opts = opts.clone();
        async move { (*reader).statistics(&opts).await }
    }

    fn working_mem(&self) -> Option<&Arc<cogzilla_rt::WorkingMemoryBudget>> {
        (**self).working_mem()
    }
}

/// Pluggable CPU pixel algorithm executed once per tile/window on a borrowed [`RasterBuffer`].
///
/// Because [`Self::execute`] operates on a full `(C, H, W)` [`RasterBuffer`] rather than per-pixel
/// callbacks, user code runs with zero dynamic dispatch inside inner pixel loops.
pub trait CustomAlgorithm: MaybeSend + MaybeSync + 'static {
    /// Canonical lowercase identifier (e.g. `"ndvi_threshold"`).
    fn name(&self) -> &str;

    /// Optional human-readable description surfaced by `/algorithms` and `/algorithms/{id}`.
    fn description(&self) -> Option<&str> {
        None
    }

    /// Optional expected input band count metadata.
    fn input_nbands(&self) -> Option<u16> {
        None
    }

    /// Optional output band count metadata.
    fn output_nbands(&self) -> Option<u16> {
        None
    }

    /// Optional default linear rescale range `(min, max)` used when the caller does not
    /// specify explicit rescale bounds.
    fn default_rescale(&self) -> Option<(f32, f32)> {
        None
    }

    /// Optional pixel halo required around the target `GeoBox` before calling [`Self::execute`]
    /// (default: `0`).
    fn halo_pixels(&self) -> usize {
        0
    }

    /// Transform `input` into a new [`RasterBuffer`].
    ///
    /// `params` carries any JSON object supplied via `?algorithm_params={...}` (or `None`).
    fn execute(
        &self,
        input: &RasterBuffer,
        params: Option<&serde_json::Map<String, serde_json::Value>>,
    ) -> Result<RasterBuffer, TilerError>;
}

/// Bound custom algorithm + optional JSON parameters attached to a [`RenderPlan`].
#[derive(Clone)]
pub struct CustomAlgorithmInvocation {
    /// Pluggable algorithm implementation.
    pub algorithm: Arc<dyn CustomAlgorithm>,
    /// Optional JSON parameters passed to [`CustomAlgorithm::execute`].
    pub params: Option<Arc<serde_json::Map<String, serde_json::Value>>>,
}

impl CustomAlgorithmInvocation {
    /// Create a new invocation with no parameters.
    pub fn new(algorithm: Arc<dyn CustomAlgorithm>) -> Self {
        Self {
            algorithm,
            params: None,
        }
    }

    /// Create a new invocation with optional JSON parameters.
    pub fn with_params(
        algorithm: Arc<dyn CustomAlgorithm>,
        params: Option<Arc<serde_json::Map<String, serde_json::Value>>>,
    ) -> Self {
        Self { algorithm, params }
    }
}

impl std::fmt::Debug for CustomAlgorithmInvocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CustomAlgorithmInvocation")
            .field("name", &self.algorithm.name())
            .field("has_params", &self.params.is_some())
            .finish()
    }
}
