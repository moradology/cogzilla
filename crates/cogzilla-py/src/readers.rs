//! Unified GIL-free dataset readers (`DatasetReader`, `CogReader`, `ZarrReader`, `StacReader`,
//! `Catalog`, `MosaicReader`) and top-level `open_*` / `read_batch` functions (zero `unsafe`).

use std::future::Future;
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::{
    ByteStore, CatalogError, CatalogQuery, CogReader, ColormapName, DEFAULT_WEBP_QUALITY,
    DatasetInfo, DatasetReader, DatasetStatistics, DatasetStatsOpts, EncodedOutput, GeoBox,
    GeoparquetCatalog, GeoparquetOptions, MaybeSend, MosaicJsonCatalog, MosaicQuery, MosaicReader,
    OrthoOptions, OutputFormat, PointOpts, PointResult, RasterBuffer, ReadOpts, RenderOptions,
    RenderPlan, ResampleMode, SceneCatalog, Selection, StacItem, StacReader, StatsOptions,
    TilerContext, TilerError, TilerOutputFormat, ZarrOpenOpts, ZarrReader,
    is_geoparquet_catalog_uri, load_catalog_json_str, lookup_tms, stac_item_from_json,
    wgs84_bbox_to_3857,
};
use futures_util::stream::{self, StreamExt};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::context::{ContextInner, ForkSafe, PyContext, resolve_context};
use crate::error::{BadRequestError, CogzillaError, catalog_err, io_err, tiler_err, tms_err};
use crate::ffi_buffer::py_buffer_to_bytes;
use crate::geobox::PyGeoBox;
use crate::raster::PyRasterArray;
use crate::store::PyByteStore;
use crate::table::{PyTable, json_to_py, py_to_json};

/// Parse a resampling algorithm name via the canonical `ResampleMode::from_str` parser.
///
/// Accepts all 15 canonical names (`nearest`, `bilinear`, `cubic`, `cubic_spline`, `lanczos`,
/// `average`, `mode`, `gauss`, `rms`, `min`, `max`, `med`, `q1`, `q3`, `sum`) and canonical
/// aliases (`near`, `linear`, `cubicspline`, `avg`, `median`), ASCII case-insensitively with
/// surrounding whitespace trimmed. Rejects unknown or empty inputs with `ValueError`.
pub fn parse_resample(name: &str) -> PyResult<ResampleMode> {
    name.parse::<ResampleMode>()
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Parse an output format name via the canonical `TilerOutputFormat::from_str` parser.
///
/// Accepts Python-supported formats (`auto`, `png`, `webp`, `jpg`/`jpeg`, `npy`,
/// `tif`/`tiff`/`geotiff`, `geojson`, `mvt`), ASCII case-insensitively with surrounding
/// whitespace trimmed, preserving Python's default WebP quality (`DEFAULT_WEBP_QUALITY = 85.0`).
/// Rejects raw/f64 formats (`raw_f32`, `raw_f64`, `npy_f64`, `raw_rgba`), `pbf`, and unknown
/// or empty inputs with `BadRequestError`.
pub fn parse_output_format(name: &str) -> PyResult<TilerOutputFormat> {
    let trimmed = name.trim();
    if trimmed.eq_ignore_ascii_case("pbf") {
        return Err(BadRequestError::new_err(
            "unsupported output format 'pbf' (use 'mvt' for Mapbox Vector Tiles)",
        ));
    }
    let parsed = trimmed
        .parse::<TilerOutputFormat>()
        .map_err(|e| BadRequestError::new_err(e.to_string()))?;
    match parsed {
        TilerOutputFormat::Raster(OutputFormat::Webp { .. }) => {
            Ok(TilerOutputFormat::Raster(OutputFormat::Webp {
                quality: Some(DEFAULT_WEBP_QUALITY),
            }))
        }
        TilerOutputFormat::Raster(
            OutputFormat::RawF32
            | OutputFormat::RawF64
            | OutputFormat::NpyF64
            | OutputFormat::RawRgba,
        ) => Err(BadRequestError::new_err(format!(
            "unsupported Python output format '{trimmed}'"
        ))),
        other => Ok(other),
    }
}

/// Parse a colormap name via the canonical `ColormapName::from_str` parser.
pub fn parse_colormap_name(name: &str) -> PyResult<ColormapName> {
    name.parse::<ColormapName>()
        .map_err(|e| BadRequestError::new_err(e.to_string()))
}

/// Parse a mosaic pixel-selection method via the canonical `Selection::from_str` parser.
pub fn parse_pixel_selection(name: &str) -> PyResult<Selection> {
    name.parse::<Selection>()
        .map_err(|e| BadRequestError::new_err(e.to_string()))
}

fn build_ortho_opts(ortho_dem: Option<String>) -> OrthoOptions {
    let mut ortho = OrthoOptions::default();
    if let Some(dem_url) = ortho_dem {
        ortho.dem_url = Some(dem_url);
    }
    ortho
}

/// Build [`ReadOpts`] from Python keyword arguments via [`cogzilla_tiler::RenderOptions`].
pub fn build_read_opts(
    bands: Option<Vec<u16>>,
    expression: Option<&str>,
    resample: &str,
    unscale: bool,
    nodata: Option<f64>,
    ortho_dem: Option<String>,
) -> PyResult<ReadOpts> {
    let parsed_resample = parse_resample(resample)?;
    RenderOptions {
        bands,
        expression: expression.map(str::to_string),
        resample: Some(parsed_resample.as_str().to_string()),
        unscale,
        nodata,
        ortho: build_ortho_opts(ortho_dem),
        ..Default::default()
    }
    .into_read_opts()
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

struct RenderGeoboxParams<'a> {
    format: &'a str,
    bands: Option<Vec<u16>>,
    expression: Option<&'a str>,
    resample: &'a str,
    rescale: Option<(f32, f32)>,
    colormap: Option<&'a str>,
    unscale: bool,
    nodata: Option<f64>,
    ortho_dem: Option<String>,
}

fn build_render_plan(
    band_count: impl FnOnce() -> u16,
    params: RenderGeoboxParams<'_>,
) -> PyResult<RenderPlan> {
    let resample = params
        .resample
        .parse::<ResampleMode>()
        .map_err(|e| BadRequestError::new_err(e.to_string()))?;
    let format = parse_output_format(params.format)?;
    let colormap = params
        .colormap
        .map(parse_colormap_name)
        .transpose()?
        .map(|cm| cm.as_str().to_string());
    let mut plan = RenderOptions {
        bands: params.bands,
        expression: params.expression.map(str::to_string),
        format: None,
        resample: Some(resample.as_str().to_string()),
        rescale: params.rescale,
        colormap,
        unscale: params.unscale,
        nodata: params.nodata,
        ortho: build_ortho_opts(params.ortho_dem),
        ..Default::default()
    }
    .into_render_plan(band_count)
    .map_err(|e| BadRequestError::new_err(e.to_string()))?;
    plan.format = format;
    Ok(plan)
}

fn tile_geobox_for(tms: &str, z: u8, x: u32, y: u32, tile_size: Option<u32>) -> PyResult<GeoBox> {
    let def = lookup_tms(tms)
        .ok_or_else(|| BadRequestError::new_err(format!("unknown TileMatrixSet '{tms}'")))?;
    GeoBox::from_tms_tile(def, z, x, y, tile_size).map_err(tms_err)
}

fn info_to_pydict<'py>(py: Python<'py>, info: &DatasetInfo) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("bounds_wgs84", info.bounds_wgs84.to_vec())?;
    d.set_item("minzoom", info.minzoom)?;
    d.set_item("maxzoom", info.maxzoom)?;
    d.set_item("width", info.width)?;
    d.set_item("height", info.height)?;
    d.set_item("band_count", info.band_count)?;
    d.set_item("sample_type", format!("{:?}", info.sample_type))?;
    d.set_item("nodata", info.nodata)?;
    d.set_item("band_descriptions", info.band_descriptions.clone())?;
    Ok(d)
}

async fn read_batch_async<R: DatasetReader + 'static>(
    reader: Arc<R>,
    geoboxes: Vec<GeoBox>,
    opts: ReadOpts,
    max_concurrency: usize,
) -> Result<Vec<PyRasterArray>, TilerError> {
    let conc = max_concurrency.max(1);
    let opts = Arc::new(opts);
    let mut results: Vec<Option<PyRasterArray>> = vec![None; geoboxes.len()];
    let mut futs = stream::iter(geoboxes.into_iter().enumerate().map(|(idx, gbox)| {
        let r = Arc::clone(&reader);
        let o = Arc::clone(&opts);
        async move {
            let buf = r.read(&gbox, &o).await?;
            Ok::<_, TilerError>((idx, PyRasterArray::from_buffer(buf)))
        }
    }))
    .buffer_unordered(conc);

    while let Some(res) = futs.next().await {
        let (idx, arr) = res?;
        results[idx] = Some(arr);
    }
    Ok(results.into_iter().flatten().collect())
}

async fn read_pairs_async(
    pairs: Vec<(AnyReader, GeoBox)>,
    opts: ReadOpts,
    max_concurrency: usize,
) -> Result<Vec<PyRasterArray>, TilerError> {
    let conc = max_concurrency.max(1);
    let opts = Arc::new(opts);
    let mut results: Vec<Option<PyRasterArray>> = vec![None; pairs.len()];
    let mut futs = stream::iter(pairs.into_iter().enumerate().map(|(idx, (r, gbox))| {
        let o = Arc::clone(&opts);
        async move {
            let buf = r.read(&gbox, &o).await?;
            Ok::<_, TilerError>((idx, PyRasterArray::from_buffer(buf)))
        }
    }))
    .buffer_unordered(conc);

    while let Some(res) = futs.next().await {
        let (idx, arr) = res?;
        results[idx] = Some(arr);
    }
    Ok(results.into_iter().flatten().collect())
}

// ---------------------------------------------------------------------------
// AnyReader + shared DatasetReader base class
// ---------------------------------------------------------------------------

/// Concrete sum type unifying all four Python dataset readers under [`DatasetReader`].
#[derive(Clone)]
pub enum AnyReader {
    Cog(Arc<CogReader<PyByteStore>>),
    Zarr(Arc<ZarrReader<PyByteStore>>),
    Stac {
        reader: Arc<StacReader<PyByteStore>>,
        default_nodata: Option<f64>,
    },
    Mosaic(Arc<MosaicReader<PyByteStore, dyn SceneCatalog>>),
}

impl AnyReader {
    /// Fast band count lookup without computing full `DatasetInfo` (bounds, zoom range,
    /// band descriptions) on every `render_tile` / `render_geobox` call (#955).
    fn band_count(&self) -> u16 {
        match self {
            Self::Cog(r) => r.cog.index.full_res().samples_per_pixel,
            Self::Zarr(r) => r.info().band_count,
            Self::Stac { reader, .. } => reader.info().band_count,
            Self::Mosaic(r) => r.info().band_count,
        }
    }
}

impl DatasetReader for AnyReader {
    fn info(&self) -> DatasetInfo {
        match self {
            Self::Cog(r) => r.info(),
            Self::Zarr(r) => r.info(),
            Self::Stac { reader, .. } => reader.info(),
            Self::Mosaic(r) => r.info(),
        }
    }

    fn read(
        &self,
        geobox: &GeoBox,
        opts: &ReadOpts,
    ) -> impl Future<Output = Result<RasterBuffer, TilerError>> + MaybeSend {
        let this = self.clone();
        let gbox = geobox.clone();
        let mut opts = opts.clone();
        async move {
            match this {
                Self::Cog(r) => r.read(&gbox, &opts).await,
                Self::Zarr(r) => r.read(&gbox, &opts).await,
                Self::Stac {
                    reader,
                    default_nodata,
                } => {
                    if opts.nodata_override.is_none() {
                        opts.nodata_override = default_nodata;
                    }
                    reader.read(&gbox, &opts).await
                }
                Self::Mosaic(r) => r.read(&gbox, &opts).await,
            }
        }
    }

    fn render(
        &self,
        geobox: &GeoBox,
        plan: &RenderPlan,
    ) -> impl Future<Output = Result<EncodedOutput, TilerError>> + MaybeSend {
        let this = self.clone();
        let gbox = geobox.clone();
        let mut plan = plan.clone();
        async move {
            match this {
                Self::Cog(r) => r.render(&gbox, &plan).await,
                Self::Zarr(r) => r.render(&gbox, &plan).await,
                Self::Stac {
                    reader,
                    default_nodata,
                } => {
                    if plan.nodata_override.is_none() {
                        plan.nodata_override = default_nodata;
                    }
                    reader.render(&gbox, &plan).await
                }
                Self::Mosaic(r) => r.render(&gbox, &plan).await,
            }
        }
    }

    fn point(
        &self,
        lon: f64,
        lat: f64,
        opts: &PointOpts,
    ) -> impl Future<Output = Result<PointResult, TilerError>> + MaybeSend {
        let this = self.clone();
        let mut opts = opts.clone();
        async move {
            match this {
                Self::Cog(r) => r.point(lon, lat, &opts).await,
                Self::Zarr(r) => r.point(lon, lat, &opts).await,
                Self::Stac {
                    reader,
                    default_nodata,
                } => {
                    if opts.nodata_override.is_none() {
                        opts.nodata_override = default_nodata;
                    }
                    reader.point(lon, lat, &opts).await
                }
                Self::Mosaic(r) => r.point(lon, lat, &opts).await,
            }
        }
    }

    fn statistics(
        &self,
        opts: &DatasetStatsOpts,
    ) -> impl Future<Output = Result<DatasetStatistics, TilerError>> + MaybeSend {
        let this = self.clone();
        let mut opts = opts.clone();
        async move {
            match this {
                Self::Cog(r) => r.statistics(&opts).await,
                Self::Zarr(r) => r.statistics(&opts).await,
                Self::Stac {
                    reader,
                    default_nodata,
                } => {
                    if opts.nodata_override.is_none() {
                        opts.nodata_override = default_nodata;
                    }
                    reader.statistics(&opts).await
                }
                Self::Mosaic(r) => r.statistics(&opts).await,
            }
        }
    }
}

enum ReopenError {
    Tiler(TilerError),
    Catalog(CatalogError),
    Context(String),
}

fn reopen_err(e: ReopenError) -> PyErr {
    match e {
        ReopenError::Tiler(te) => tiler_err(te),
        ReopenError::Catalog(ce) => catalog_err(ce),
        ReopenError::Context(msg) => CogzillaError::new_err(msg),
    }
}

/// Re-open recipe retained on [`PyDatasetReader`] so a forked child process can lazily rebuild
/// the reader against its fresh child-local `TilerContext` / `CogStore` instead of reusing
/// pre-fork parent HTTP connection pools or caches.
#[derive(Clone)]
enum ReaderSource {
    CogUri {
        uri: String,
    },
    CogMemory {
        bytes: Bytes,
    },
    Zarr {
        url: String,
        variable: Option<String>,
        group: Option<String>,
        sel: Vec<String>,
    },
    StacUri {
        uri: String,
        assets: Vec<String>,
        expression: Option<String>,
        nodata: Option<f64>,
    },
    StacItem {
        item: Arc<StacItem>,
        assets: Vec<String>,
        expression: Option<String>,
        nodata: Option<f64>,
    },
    Mosaic {
        catalog: PyCatalog,
        query: MosaicQuery,
    },
}

async fn open_reader_from_source(
    ctx: &ContextInner,
    source: &ReaderSource,
) -> Result<AnyReader, ReopenError> {
    match source {
        ReaderSource::CogUri { uri } => {
            let tiler = ctx.tiler().map_err(ReopenError::Context)?;
            let reader = CogReader::open(tiler, uri).await.map_err(ReopenError::Tiler)?;
            Ok(AnyReader::Cog(Arc::new(reader)))
        }
        ReaderSource::CogMemory { bytes } => {
            let mem_uri = "memory://cogzilla_py_buffer.tif";
            let py_store = PyByteStore::from_memory_bytes(mem_uri, bytes.clone());
            let gpu = if ctx.gpu {
                ctx.tiler().map_err(ReopenError::Context)?.gpu.clone()
            } else {
                cogzilla_tiler::GpuSlot::none()
            };
            let mem_tiler = Arc::new(TilerContext::new_with_gpu(py_store, ctx.cache_bytes, gpu));
            let reader = CogReader::open(mem_tiler, mem_uri)
                .await
                .map_err(ReopenError::Tiler)?;
            Ok(AnyReader::Cog(Arc::new(reader)))
        }
        ReaderSource::Zarr {
            url,
            variable,
            group,
            sel,
        } => {
            let tiler = ctx.tiler().map_err(ReopenError::Context)?;
            let opts = if sel.is_empty() {
                ZarrOpenOpts::default()
            } else {
                ZarrOpenOpts {
                    sel: sel.clone(),
                    ..ZarrOpenOpts::default_pinned()
                }
            };
            let reader = ZarrReader::open(
                &tiler.store,
                &tiler.zarr_caches,
                tiler.gpu.clone(),
                Some(Arc::clone(&tiler.stats)),
                url,
                variable.as_deref(),
                group.as_deref(),
                &opts,
            )
            .await
            .map_err(ReopenError::Tiler)?;
            Ok(AnyReader::Zarr(reader))
        }
        ReaderSource::StacUri {
            uri,
            assets,
            expression,
            nodata,
        } => {
            let tiler = ctx.tiler().map_err(ReopenError::Context)?;
            let reader = StacReader::open(
                tiler,
                uri,
                assets,
                expression.as_deref(),
                *nodata,
            )
            .await
            .map_err(ReopenError::Tiler)?;
            Ok(AnyReader::Stac {
                reader: Arc::new(reader),
                default_nodata: *nodata,
            })
        }
        ReaderSource::StacItem {
            item,
            assets,
            expression,
            nodata,
        } => {
            let tiler = ctx.tiler().map_err(ReopenError::Context)?;
            let reader = StacReader::from_item(
                tiler,
                Arc::clone(item),
                assets,
                expression.as_deref(),
                *nodata,
            )
            .await
            .map_err(ReopenError::Tiler)?;
            Ok(AnyReader::Stac {
                reader: Arc::new(reader),
                default_nodata: *nodata,
            })
        }
        ReaderSource::Mosaic { catalog, query } => {
            let tiler = ctx.tiler().map_err(ReopenError::Context)?;
            let cat_inner = catalog.current_catalog_async().await?;
            let reader = Arc::new(MosaicReader::<PyByteStore, dyn SceneCatalog>::new(
                tiler,
                cat_inner,
                query.clone(),
            ));
            Ok(AnyReader::Mosaic(reader))
        }
    }
}

/// Shared base class for [`PyCogReader`], [`PyZarrReader`], [`PyStacReader`], and
/// [`PyMosaicReader`], providing a uniform GIL-free, `os.fork()`-safe API across all four
/// dataset readers.
///
/// Each reader tracks the PID of the process that opened it via `ForkSafe`. If a forked child
/// process invokes any reader operation (`read`, `read_tile`, `render`, `render_tile`,
/// `read_batch`, `point`, `statistics`, `info`, or `zonal_stats`), the reader checks the PID
/// atomically before touching any lock, abandons pre-fork handles without locking or dropping
/// them, and lazily re-opens against the child's fresh `TilerContext` / `CogStore`.
/// For PyTorch `DataLoader(num_workers > 0)`, `multiprocessing_context="spawn"` is recommended.
#[pyclass(name = "DatasetReader", subclass)]
#[derive(Clone)]
pub struct PyDatasetReader {
    pub ctx: ContextInner,
    state: Arc<ForkSafe<AnyReader>>,
    source: Arc<ReaderSource>,
}

impl PyDatasetReader {
    fn new_with_source(ctx: ContextInner, reader: AnyReader, source: ReaderSource) -> Self {
        Self {
            ctx,
            state: Arc::new(ForkSafe::new(reader)),
            source: Arc::new(source),
        }
    }

    /// Return the active [`AnyReader`] for the current process, lazily re-opening against the
    /// child's fresh `TilerContext` if `os.fork()` occurred since the reader was opened.
    pub(crate) fn current_reader(&self, py: Python<'_>) -> PyResult<AnyReader> {
        if let Some(reader) = self.state.try_get_current() {
            return Ok(reader);
        }
        let ctx = self.ctx.clone();
        let source = Arc::clone(&self.source);
        let fresh = self.ctx.run_gil_free(
            py,
            async move { open_reader_from_source(&ctx, &source).await },
            reopen_err,
        )?;
        Ok(self.state.install_current(fresh))
    }

    /// Snapshot the currently stored [`AnyReader`] without I/O (used for `__repr__`).
    /// Returns `None` in a forked child before the reader has been reopened, avoiding any lock on
    /// inherited parent mutexes.
    pub(crate) fn snapshot_reader(&self) -> Option<AnyReader> {
        self.state.try_get_current()
    }

    #[cfg(test)]
    pub(crate) fn owner_pid(&self) -> u32 {
        self.state.owner_pid()
    }

    #[cfg(test)]
    pub(crate) fn simulate_fork_pid(&self) {
        self.state.simulate_fork_pid();
    }

    fn render_geobox<'py>(
        &self,
        py: Python<'py>,
        gbox: GeoBox,
        params: RenderGeoboxParams<'_>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let reader = self.current_reader(py)?;
        let plan = build_render_plan(|| reader.band_count(), params)?;
        let out = self
            .ctx
            .run_gil_free(py, async move { reader.render(&gbox, &plan).await }, tiler_err)?;
        Ok(PyBytes::new(py, &out.bytes))
    }
}

#[pymethods]
impl PyDatasetReader {
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let reader = self.current_reader(py)?;
        info_to_pydict(py, &reader.info())
    }

    #[pyo3(signature = (
        geobox,
        bands=None,
        expression=None,
        resample="bilinear",
        unscale=false,
        nodata=None,
        ortho_dem=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn read(
        &self,
        py: Python<'_>,
        geobox: &PyGeoBox,
        bands: Option<Vec<u16>>,
        expression: Option<&str>,
        resample: &str,
        unscale: bool,
        nodata: Option<f64>,
        ortho_dem: Option<String>,
    ) -> PyResult<PyRasterArray> {
        let opts = build_read_opts(bands, expression, resample, unscale, nodata, ortho_dem)?;
        let reader = self.current_reader(py)?;
        let gbox = geobox.inner.clone();
        let buf = self
            .ctx
            .run_gil_free(py, async move { reader.read(&gbox, &opts).await }, tiler_err)?;
        Ok(PyRasterArray::from_buffer(buf))
    }

    #[pyo3(signature = (
        z,
        x,
        y,
        tms="WebMercatorQuad",
        tile_size=256,
        bands=None,
        expression=None,
        resample="bilinear",
        unscale=false,
        nodata=None,
        ortho_dem=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn read_tile(
        &self,
        py: Python<'_>,
        z: u8,
        x: u32,
        y: u32,
        tms: &str,
        tile_size: u32,
        bands: Option<Vec<u16>>,
        expression: Option<&str>,
        resample: &str,
        unscale: bool,
        nodata: Option<f64>,
        ortho_dem: Option<String>,
    ) -> PyResult<PyRasterArray> {
        let gbox = tile_geobox_for(tms, z, x, y, Some(tile_size))?;
        let opts = build_read_opts(bands, expression, resample, unscale, nodata, ortho_dem)?;
        let reader = self.current_reader(py)?;
        let buf = self
            .ctx
            .run_gil_free(py, async move { reader.read(&gbox, &opts).await }, tiler_err)?;
        Ok(PyRasterArray::from_buffer(buf))
    }

    #[pyo3(signature = (
        geobox,
        format="png",
        bands=None,
        expression=None,
        resample="bilinear",
        rescale=None,
        colormap=None,
        unscale=false,
        nodata=None,
        ortho_dem=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn render<'py>(
        &self,
        py: Python<'py>,
        geobox: &PyGeoBox,
        format: &str,
        bands: Option<Vec<u16>>,
        expression: Option<&str>,
        resample: &str,
        rescale: Option<(f32, f32)>,
        colormap: Option<&str>,
        unscale: bool,
        nodata: Option<f64>,
        ortho_dem: Option<String>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        self.render_geobox(
            py,
            geobox.inner.clone(),
            RenderGeoboxParams {
                format,
                bands,
                expression,
                resample,
                rescale,
                colormap,
                unscale,
                nodata,
                ortho_dem,
            },
        )
    }

    #[pyo3(signature = (
        z,
        x,
        y,
        tms="WebMercatorQuad",
        tile_size=256,
        format="png",
        bands=None,
        expression=None,
        resample="bilinear",
        rescale=None,
        colormap=None,
        unscale=false,
        nodata=None,
        ortho_dem=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn render_tile<'py>(
        &self,
        py: Python<'py>,
        z: u8,
        x: u32,
        y: u32,
        tms: &str,
        tile_size: u32,
        format: &str,
        bands: Option<Vec<u16>>,
        expression: Option<&str>,
        resample: &str,
        rescale: Option<(f32, f32)>,
        colormap: Option<&str>,
        unscale: bool,
        nodata: Option<f64>,
        ortho_dem: Option<String>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let gbox = tile_geobox_for(tms, z, x, y, Some(tile_size))?;
        self.render_geobox(
            py,
            gbox,
            RenderGeoboxParams {
                format,
                bands,
                expression,
                resample,
                rescale,
                colormap,
                unscale,
                nodata,
                ortho_dem,
            },
        )
    }

    #[pyo3(signature = (
        geoboxes,
        max_concurrency=32,
        bands=None,
        expression=None,
        resample="bilinear",
        unscale=false,
        nodata=None,
        ortho_dem=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn read_batch(
        &self,
        py: Python<'_>,
        geoboxes: Vec<PyGeoBox>,
        max_concurrency: usize,
        bands: Option<Vec<u16>>,
        expression: Option<&str>,
        resample: &str,
        unscale: bool,
        nodata: Option<f64>,
        ortho_dem: Option<String>,
    ) -> PyResult<Vec<PyRasterArray>> {
        let opts = build_read_opts(bands, expression, resample, unscale, nodata, ortho_dem)?;
        let gboxes: Vec<GeoBox> = geoboxes.into_iter().map(|g| g.inner).collect();
        let reader = Arc::new(self.current_reader(py)?);
        self.ctx.run_gil_free(
            py,
            read_batch_async(reader, gboxes, opts, max_concurrency),
            tiler_err,
        )
    }

    #[pyo3(signature = (lon, lat, unscale=false, nodata=None, ortho_dem=None))]
    fn point<'py>(
        &self,
        py: Python<'py>,
        lon: f64,
        lat: f64,
        unscale: bool,
        nodata: Option<f64>,
        ortho_dem: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let opts = PointOpts {
            unscale,
            nodata_override: nodata,
            ortho: build_ortho_opts(ortho_dem),
        };
        let reader = self.current_reader(py)?;
        let res = self
            .ctx
            .run_gil_free(py, async move { reader.point(lon, lat, &opts).await }, tiler_err)?;
        let d = PyDict::new(py);
        d.set_item("coordinates", res.coordinates.to_vec())?;
        d.set_item("values", res.values)?;
        d.set_item("band_names", res.band_names)?;
        Ok(d)
    }

    #[pyo3(signature = (
        bands=None,
        max_size=1024,
        percentiles=None,
        histogram_bins=None,
        categorical=false,
        resample="nearest",
        unscale=false,
        nodata=None,
        ortho_dem=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn statistics(
        &self,
        py: Python<'_>,
        bands: Option<Vec<u16>>,
        max_size: u32,
        percentiles: Option<Vec<f64>>,
        histogram_bins: Option<usize>,
        categorical: bool,
        resample: &str,
        unscale: bool,
        nodata: Option<f64>,
        ortho_dem: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let mut stats_opts = StatsOptions::default();
        if let Some(b) = bands {
            stats_opts.bidx = Some(b);
        }
        if let Some(p) = percentiles {
            stats_opts.percentiles = p;
        }
        if let Some(bins) = histogram_bins {
            stats_opts.histogram_bins = bins;
        }
        stats_opts.categorical = categorical;
        stats_opts.resample = parse_resample(resample)?;
        let opts = DatasetStatsOpts {
            max_size,
            unscale,
            nodata_override: nodata,
            stats: stats_opts,
            ortho: build_ortho_opts(ortho_dem),
        };
        let reader = self.current_reader(py)?;
        let res = self
            .ctx
            .run_gil_free(py, async move { reader.statistics(&opts).await }, tiler_err)?;
        json_to_py(py, &res.to_json())
    }

    /// Explicit idempotent close hook for context-manager lifecycle parity.
    fn close(&self) {}

    fn __enter__<'py>(slf: Bound<'py, Self>) -> Bound<'py, Self> {
        slf
    }

    #[pyo3(signature = (_exc_type=None, _exc_value=None, _traceback=None))]
    fn __exit__(
        &self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_value: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        self.close();
        false
    }
}

// ---------------------------------------------------------------------------
// Thin DatasetReader subclasses
// ---------------------------------------------------------------------------

#[pyclass(name = "CogReader", extends = PyDatasetReader)]
pub struct PyCogReader;

#[pymethods]
impl PyCogReader {
    fn __repr__(slf: PyRef<'_, Self>) -> String {
        match slf.as_super().snapshot_reader() {
            Some(AnyReader::Cog(r)) => {
                let full = r.cog.index.full_res();
                format!(
                    "CogReader(width={}, height={}, bands={})",
                    full.width, full.height, full.samples_per_pixel
                )
            }
            Some(reader) => {
                let info = reader.info();
                format!(
                    "CogReader(width={}, height={}, bands={})",
                    info.width, info.height, info.band_count
                )
            }
            None => "CogReader()".to_string(),
        }
    }
}

#[pyclass(name = "ZarrReader", extends = PyDatasetReader)]
pub struct PyZarrReader;

#[pymethods]
impl PyZarrReader {
    fn __repr__(slf: PyRef<'_, Self>) -> String {
        match slf.as_super().snapshot_reader() {
            Some(reader) => {
                let info = reader.info();
                format!(
                    "ZarrReader(width={}, height={}, bands={})",
                    info.width, info.height, info.band_count
                )
            }
            None => "ZarrReader()".to_string(),
        }
    }
}

#[pyclass(name = "StacReader", extends = PyDatasetReader)]
pub struct PyStacReader;

#[pymethods]
impl PyStacReader {
    fn __repr__(slf: PyRef<'_, Self>) -> String {
        if let Some(AnyReader::Stac { reader, .. }) = slf.as_super().snapshot_reader() {
            format!("StacReader(assets={:?})", reader.asset_names)
        } else {
            "StacReader()".to_string()
        }
    }
}

// ---------------------------------------------------------------------------
// Catalog & MosaicReader
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum CatalogBackend {
    /// Immutable in-memory JSON/MosaicJSON catalog (no `CogStore` or sockets; fork-safe).
    InMemory(Arc<dyn SceneCatalog>),
    /// GeoParquet catalog backed by a PID-owned `CogStore` (rebuilt in forked children).
    Geoparquet(Arc<ForkSafe<Arc<dyn SceneCatalog>>>),
}

#[pyclass(name = "Catalog")]
#[derive(Clone)]
pub struct PyCatalog {
    pub ctx: ContextInner,
    backend: CatalogBackend,
    pub uri: String,
}

impl PyCatalog {
    fn new_with_inner(ctx: ContextInner, inner: Arc<dyn SceneCatalog>, uri: String) -> Self {
        let backend = if is_geoparquet_catalog_uri(&uri) {
            CatalogBackend::Geoparquet(Arc::new(ForkSafe::new(inner)))
        } else {
            CatalogBackend::InMemory(inner)
        };
        Self { ctx, backend, uri }
    }

    async fn current_catalog_async(&self) -> Result<Arc<dyn SceneCatalog>, ReopenError> {
        let state = match &self.backend {
            CatalogBackend::InMemory(cat) => return Ok(Arc::clone(cat)),
            CatalogBackend::Geoparquet(state) => state,
        };
        if let Some(cat) = state.try_get_current() {
            return Ok(cat);
        }
        let cog_store = self.ctx.cog_store().map_err(ReopenError::Context)?;
        let fresh: Arc<dyn SceneCatalog> = GeoparquetCatalog::open(
            cog_store,
            self.uri.clone(),
            GeoparquetOptions::default(),
        )
        .await
        .map_err(ReopenError::Catalog)?;
        Ok(state.install_current(fresh))
    }

    fn current_catalog(&self, py: Python<'_>) -> PyResult<Arc<dyn SceneCatalog>> {
        match &self.backend {
            CatalogBackend::InMemory(cat) => return Ok(Arc::clone(cat)),
            CatalogBackend::Geoparquet(state) => {
                if let Some(cat) = state.try_get_current() {
                    return Ok(cat);
                }
            }
        }
        let this = self.clone();
        self.ctx
            .run_gil_free(py, async move { this.current_catalog_async().await }, reopen_err)
    }
}

#[pymethods]
impl PyCatalog {
    /// Query matching scenes from the catalog, returning a [`Table`] implementing
    /// `__arrow_c_stream__` and `.to_dicts()`.
    #[pyo3(signature = (
        bbox=None,
        datetime=None,
        collections=None,
        filter=None,
        assets=None,
        limit=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        py: Python<'_>,
        bbox: Option<[f64; 4]>,
        datetime: Option<String>,
        collections: Option<Vec<String>>,
        filter: Option<String>,
        assets: Option<Vec<String>>,
        limit: Option<usize>,
    ) -> PyResult<PyTable> {
        let bbox_wgs84 = bbox.unwrap_or([-180.0, -90.0, 180.0, 90.0]);
        let [w, s, e, n] = bbox_wgs84;
        let (s_min, n_max) = (s.min(n), s.max(n));
        let query_boxes: Vec<[f64; 4]> = if e > 180.0 || w > e || w < -180.0 {
            let (w1, e2) = if e > 180.0 || w > e {
                let e_wrapped = if e > 180.0 { e - 360.0 } else { e };
                (w.clamp(-180.0, 180.0), e_wrapped.clamp(-180.0, 180.0))
            } else {
                ((w + 360.0).clamp(-180.0, 180.0), e.clamp(-180.0, 180.0))
            };
            vec![[w1, s_min, 180.0, n_max], [-180.0, s_min, e2, n_max]]
        } else {
            vec![[w.min(e), s_min, w.max(e), n_max]]
        };
        let cat = self.current_catalog(py)?;
        let assets_vec = assets.unwrap_or_default();
        let collections_vec = collections.unwrap_or_default();
        let mut scenes = self.ctx.run_gil_free(
            py,
            async move {
                let mut out = Vec::new();
                for (idx, sub_wgs) in query_boxes.into_iter().enumerate() {
                    let q = CatalogQuery {
                        bbox_3857: wgs84_bbox_to_3857(sub_wgs),
                        wgs84_bbox: Some(sub_wgs),
                        grid: None,
                        assets: assets_vec.clone(),
                        datetime: datetime.clone(),
                        collections: collections_vec.clone(),
                        filter: filter.clone(),
                        filter_lang: None,
                        scan_limit: limit,
                        sort_by_datetime: None,
                        allow_coverage_pruning: false,
                    };
                    let batch = cat.query_scenes_3857_async(&q).await?;
                    if idx == 0 {
                        out = batch;
                    } else {
                        let prev_len = out.len();
                        for sc in batch {
                            if !out[..prev_len].contains(&sc) {
                                out.push(sc);
                            }
                        }
                    }
                }
                Ok(out)
            },
            catalog_err,
        )?;
        if let Some(lim) = limit {
            scenes.truncate(lim);
        }
        let rows: Vec<serde_json::Map<String, serde_json::Value>> = scenes
            .into_iter()
            .map(|sc| {
                let mut m = serde_json::Map::new();
                let primary_href = sc.primary_href().map(str::to_string);
                m.insert(
                    "id".to_string(),
                    sc.id
                        .map(serde_json::Value::String)
                        .unwrap_or(serde_json::Value::Null),
                );
                m.insert(
                    "collection".to_string(),
                    sc.collection
                        .map(serde_json::Value::String)
                        .unwrap_or(serde_json::Value::Null),
                );
                m.insert(
                    "primary_href".to_string(),
                    primary_href
                        .map(serde_json::Value::String)
                        .unwrap_or(serde_json::Value::Null),
                );
                m.insert(
                    "assets_json".to_string(),
                    serde_json::Value::String(
                        serde_json::to_string(&sc.assets).unwrap_or_else(|_| "{}".to_string()),
                    ),
                );
                if let Some([x0, y0, x1, y1]) = sc.bbox_wgs84 {
                    m.insert("min_lon".to_string(), serde_json::Value::from(x0));
                    m.insert("min_lat".to_string(), serde_json::Value::from(y0));
                    m.insert("max_lon".to_string(), serde_json::Value::from(x1));
                    m.insert("max_lat".to_string(), serde_json::Value::from(y1));
                }
                m
            })
            .collect();
        Ok(PyTable::from_json_rows(rows))
    }

    fn __repr__(&self) -> String {
        format!("Catalog(uri={:?})", self.uri)
    }
}

#[pyclass(name = "MosaicReader", extends = PyDatasetReader)]
pub struct PyMosaicReader;

#[pymethods]
impl PyMosaicReader {
    #[new]
    #[pyo3(signature = (
        catalog,
        assets=None,
        pixel_selection="first",
        filter=None,
        datetime=None,
        collections=None,
        max_scenes=64,
        ctx=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        catalog: &PyCatalog,
        assets: Option<Vec<String>>,
        pixel_selection: &str,
        filter: Option<String>,
        datetime: Option<String>,
        collections: Option<Vec<String>>,
        max_scenes: usize,
        ctx: Option<&PyContext>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let sel = parse_pixel_selection(pixel_selection)?;
        let context = match ctx {
            Some(c) => c.inner.clone(),
            None => catalog.ctx.clone(),
        };
        let tiler = context.tiler().map_err(CogzillaError::new_err)?;
        let cat_inner = catalog.current_catalog(py)?;
        let query = MosaicQuery {
            cql2_filter: filter,
            datetime,
            collections: collections.unwrap_or_default(),
            assets: assets.unwrap_or_default(),
            pixel_selection: sel,
            max_scenes: max_scenes.max(1),
            ..MosaicQuery::default()
        };
        let reader = Arc::new(MosaicReader::<PyByteStore, dyn SceneCatalog>::new(
            tiler,
            cat_inner,
            query.clone(),
        ));
        Ok(PyClassInitializer::from(PyDatasetReader::new_with_source(
            context,
            AnyReader::Mosaic(reader),
            ReaderSource::Mosaic {
                catalog: catalog.clone(),
                query,
            },
        ))
        .add_subclass(Self))
    }

    fn __repr__(slf: PyRef<'_, Self>) -> String {
        if let Some(AnyReader::Mosaic(r)) = slf.as_super().snapshot_reader() {
            format!(
                "MosaicReader(pixel_selection='{}', assets={:?})",
                r.query.pixel_selection.name(),
                r.query.assets
            )
        } else {
            "MosaicReader()".to_string()
        }
    }
}

// ---------------------------------------------------------------------------
// Top-level open_* and read_batch functions
// ---------------------------------------------------------------------------

/// Open a Cloud Optimized GeoTIFF from a URL, local path, or Python buffer
/// (`bytes` and full-span `memoryview(bytes)` are wrapped zero-copy; `bytearray` and sliced
/// buffers are copied into owned `Bytes`).
#[pyfunction]
#[pyo3(signature = (url_or_bytes, ctx=None))]
pub fn open_cog(
    py: Python<'_>,
    url_or_bytes: &Bound<'_, PyAny>,
    ctx: Option<&PyContext>,
) -> PyResult<Py<PyCogReader>> {
    let context = resolve_context(ctx)?;
    let source = if let Ok(uri) = url_or_bytes.extract::<String>() {
        ReaderSource::CogUri { uri }
    } else {
        // Python buffer -> MemoryByteStore (zero-copy for `bytes` and full-span `memoryview(bytes)`,
        // copied for `bytearray` and sliced buffers), honouring `ctx`'s cache capacity and GPU setting.
        let bytes = py_buffer_to_bytes(url_or_bytes)?;
        ReaderSource::CogMemory { bytes }
    };
    let ctx_clone = context.clone();
    let src_clone = source.clone();
    let reader = context.run_gil_free(
        py,
        async move { open_reader_from_source(&ctx_clone, &src_clone).await },
        reopen_err,
    )?;
    Py::new(
        py,
        PyClassInitializer::from(PyDatasetReader::new_with_source(context, reader, source))
            .add_subclass(PyCogReader),
    )
}

/// Open a Zarr v2/v3, Kerchunk, or Icechunk dataset.
#[pyfunction]
#[pyo3(signature = (url, variable=None, group=None, sel=None, ctx=None))]
pub fn open_zarr(
    py: Python<'_>,
    url: String,
    variable: Option<String>,
    group: Option<String>,
    sel: Option<Vec<String>>,
    ctx: Option<&PyContext>,
) -> PyResult<Py<PyZarrReader>> {
    let context = resolve_context(ctx)?;
    let source = ReaderSource::Zarr {
        url,
        variable,
        group,
        sel: sel.unwrap_or_default(),
    };
    let ctx_clone = context.clone();
    let src_clone = source.clone();
    let reader = context.run_gil_free(
        py,
        async move { open_reader_from_source(&ctx_clone, &src_clone).await },
        reopen_err,
    )?;
    Py::new(
        py,
        PyClassInitializer::from(PyDatasetReader::new_with_source(context, reader, source))
            .add_subclass(PyZarrReader),
    )
}

/// Open a STAC Item from a URL/path or Python `dict`.
#[pyfunction]
#[pyo3(signature = (item_url_or_dict, assets=None, expression=None, nodata=None, ctx=None))]
pub fn open_stac(
    py: Python<'_>,
    item_url_or_dict: &Bound<'_, PyAny>,
    assets: Option<Vec<String>>,
    expression: Option<String>,
    nodata: Option<f64>,
    ctx: Option<&PyContext>,
) -> PyResult<Py<PyStacReader>> {
    let context = resolve_context(ctx)?;
    let req_assets = assets.unwrap_or_default();
    let source = if let Ok(uri) = item_url_or_dict.extract::<String>() {
        ReaderSource::StacUri {
            uri,
            assets: req_assets,
            expression,
            nodata,
        }
    } else {
        let json_val = py_to_json(py, item_url_or_dict)?;
        let item = Arc::new(stac_item_from_json(&json_val, "memory://stac_item.json"));
        ReaderSource::StacItem {
            item,
            assets: req_assets,
            expression,
            nodata,
        }
    };
    let ctx_clone = context.clone();
    let src_clone = source.clone();
    let reader = context.run_gil_free(
        py,
        async move { open_reader_from_source(&ctx_clone, &src_clone).await },
        reopen_err,
    )?;
    Py::new(
        py,
        PyClassInitializer::from(PyDatasetReader::new_with_source(context, reader, source))
            .add_subclass(PyStacReader),
    )
}

/// Open a spatial scene catalog (STAC-GeoParquet, MosaicJSON, or JSON scene list).
#[pyfunction]
#[pyo3(signature = (url, ctx=None))]
pub fn open_catalog(
    py: Python<'_>,
    url: String,
    ctx: Option<&PyContext>,
) -> PyResult<PyCatalog> {
    let context = resolve_context(ctx)?;
    let (cog_store, tiler) = context.current_tiler().map_err(CogzillaError::new_err)?;
    let uri_clone = url.clone();

    let catalog: Arc<dyn SceneCatalog> = if is_geoparquet_catalog_uri(&url) {
        context.run_gil_free(
            py,
            async move {
                GeoparquetCatalog::open(cog_store, uri_clone, GeoparquetOptions::default()).await
            },
            catalog_err,
        )?
    } else {
        let store = tiler.store.clone();
        let bytes = context.run_gil_free(
            py,
            async move { store.get_bytes_capped(&uri_clone, 64 * 1024 * 1024).await },
            io_err,
        )?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| PyValueError::new_err(format!("catalog is not valid UTF-8: {e}")))?;
        if let Ok(mosaic) = MosaicJsonCatalog::from_json_str(text) {
            Arc::new(mosaic)
        } else {
            load_catalog_json_str(text).map_err(|e| PyValueError::new_err(e.to_string()))?
        }
    };

    Ok(PyCatalog::new_with_inner(context, catalog, url))
}

/// Concurrent Rust-side batch reader: reads either a list of `GeoBox`es from a single reader
/// (`read_batch(reader, geoboxes, ...)`) or a sequence of `(reader, geobox)` pairs
/// (`read_batch(pairs, ...)`) in a single GIL-free call.
#[pyfunction]
#[pyo3(signature = (
    reader,
    geoboxes=None,
    max_concurrency=32,
    bands=None,
    expression=None,
    resample="bilinear",
    unscale=false,
    nodata=None,
    ortho_dem=None
))]
#[allow(clippy::too_many_arguments)]
pub fn read_batch(
    py: Python<'_>,
    reader: &Bound<'_, PyAny>,
    geoboxes: Option<Vec<PyGeoBox>>,
    max_concurrency: usize,
    bands: Option<Vec<u16>>,
    expression: Option<&str>,
    resample: &str,
    unscale: bool,
    nodata: Option<f64>,
    ortho_dem: Option<String>,
) -> PyResult<Vec<PyRasterArray>> {
    let opts = build_read_opts(bands, expression, resample, unscale, nodata, ortho_dem)?;

    if let Some(geoboxes) = geoboxes {
        let ds = reader
            .extract::<PyRef<'_, PyDatasetReader>>()
            .map_err(|_| {
                PyValueError::new_err(
                    "reader must be a CogReader, ZarrReader, StacReader, or MosaicReader",
                )
            })?;
        let active = ds.current_reader(py)?;
        let gboxes: Vec<GeoBox> = geoboxes.into_iter().map(|g| g.inner).collect();
        ds.ctx.run_gil_free(
            py,
            read_batch_async(Arc::new(active), gboxes, opts, max_concurrency),
            tiler_err,
        )
    } else {
        let iter = reader.try_iter().map_err(|_| {
            PyValueError::new_err(
                "when geoboxes is omitted, first argument must be an iterable of (reader, geobox) pairs",
            )
        })?;
        let mut pairs: Vec<(AnyReader, GeoBox)> = Vec::new();
        let mut ctx_opt: Option<ContextInner> = None;
        for item in iter {
            let item = item?;
            let (ds, gbox): (PyRef<'_, PyDatasetReader>, PyGeoBox) =
                item.extract().map_err(|_| {
                    PyValueError::new_err(
                        "each item must be a (reader, GeoBox) pair where reader is a DatasetReader",
                    )
                })?;
            if ctx_opt.is_none() {
                ctx_opt = Some(ds.ctx.clone());
            }
            pairs.push((ds.current_reader(py)?, gbox.inner));
        }
        let Some(ctx) = ctx_opt else {
            return Ok(Vec::new());
        };
        ctx.run_gil_free(
            py,
            read_pairs_async(pairs, opts, max_concurrency),
            tiler_err,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "cogzilla_py_readers_{label}_{}_{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    /// Build a valid uncompressed single-band uint8 EPSG:4326 GeoTIFF covering `[0, 0, w, h]`.
    fn make_minimal_geotiff(width: u32, height: u32, fill: u8) -> Vec<u8> {
        let pixel_data = vec![fill; (width * height) as usize];
        let ifd_offset: u32 = 8;
        let scale_offset: u32 = 176;
        let tie_offset: u32 = 200;
        let geokey_offset: u32 = 248;
        let strip_offset: u32 = 272;

        let entries: [(u16, u16, u32, u32); 13] = [
            (256, 4, 1, width),
            (257, 4, 1, height),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, strip_offset),
            (277, 3, 1, 1),
            (278, 4, 1, height),
            (279, 4, 1, pixel_data.len() as u32),
            (339, 3, 1, 1),
            (33550, 12, 3, scale_offset),
            (33922, 12, 6, tie_offset),
            (34735, 3, 8, geokey_offset),
        ];

        let mut buf = Vec::with_capacity(strip_offset as usize + pixel_data.len());
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&ifd_offset.to_le_bytes());
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, typ, count, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.resize(scale_offset as usize, 0);
        for v in [1.0f64, 1.0, 0.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in [0.0f64, 0.0, 0.0, 0.0, height as f64, 0.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in [1u16, 1, 0, 1, 2048, 0, 1, 4326] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.resize(strip_offset as usize, 0);
        buf.extend_from_slice(&pixel_data);
        buf
    }

    /// Write a 3D `(time=4, y=4, x=4)` Zarr v2 consolidated store on disk where slice `t` has
    /// constant value `10.0 + 10.0 * t`.
    fn write_temporal_zarr_v2(root: &Path) {
        let zmeta = serde_json::json!({
            "zarr_consolidated_format": 1,
            "metadata": {
                ".zgroup": { "zarr_format": 2 },
                ".zattrs": {},
                "time/.zarray": {
                    "zarr_format": 2, "shape": [4], "chunks": [4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "time/.zattrs": { "_ARRAY_DIMENSIONS": ["time"] },
                "x/.zarray": {
                    "zarr_format": 2, "shape": [4], "chunks": [4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "x/.zattrs": { "_ARRAY_DIMENSIONS": ["x"], "standard_name": "longitude" },
                "y/.zarray": {
                    "zarr_format": 2, "shape": [4], "chunks": [4],
                    "dtype": "<f8", "compressor": null, "fill_value": null, "order": "C", "filters": null
                },
                "y/.zattrs": { "_ARRAY_DIMENSIONS": ["y"], "standard_name": "latitude" },
                "temp/.zarray": {
                    "zarr_format": 2, "shape": [4, 4, 4], "chunks": [2, 4, 4],
                    "dtype": "<f4", "compressor": null, "fill_value": "NaN", "order": "C", "filters": null
                },
                "temp/.zattrs": { "_ARRAY_DIMENSIONS": ["time", "y", "x"] }
            }
        });
        std::fs::write(root.join(".zmetadata"), zmeta.to_string()).unwrap();
        for sub in ["time", "x", "y", "temp"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        let f64_bytes = |vals: &[f64]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let f32_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        std::fs::write(root.join("time/0"), f64_bytes(&[0.0, 1.0, 2.0, 3.0])).unwrap();
        std::fs::write(root.join("x/0"), f64_bytes(&[0.5, 1.5, 2.5, 3.5])).unwrap();
        std::fs::write(root.join("y/0"), f64_bytes(&[3.5, 2.5, 1.5, 0.5])).unwrap();
        let c0: Vec<f32> = (0..2).flat_map(|t| vec![10.0 + 10.0 * (t as f32); 16]).collect();
        let c1: Vec<f32> = (2..4).flat_map(|t| vec![10.0 + 10.0 * (t as f32); 16]).collect();
        std::fs::write(root.join("temp/0.0.0"), f32_bytes(&c0)).unwrap();
        std::fs::write(root.join("temp/1.0.0"), f32_bytes(&c1)).unwrap();
    }

    #[test]
    fn uniform_reader_api_point_statistics_render_and_zarr_sel() {
        Python::initialize();
        let tmp = unique_temp_dir("uniform_api");
        let tif_path = tmp.join("sample.tif");
        let raw_tif = make_minimal_geotiff(16, 16, 77);
        std::fs::write(&tif_path, &raw_tif).unwrap();

        let zarr_dir = tmp.join("temporal.zarr");
        std::fs::create_dir_all(&zarr_dir).unwrap();
        write_temporal_zarr_v2(&zarr_dir);

        let catalog_path = tmp.join("catalog.json");
        let catalog_json = serde_json::json!([
            {
                "id": "scene-1",
                "href": tif_path.to_string_lossy(),
                "bbox": [0.0, 0.0, 16.0, 16.0],
                "assets": {
                    "data": { "href": tif_path.to_string_lossy() }
                }
            }
        ]);
        std::fs::write(&catalog_path, catalog_json.to_string()).unwrap();

        Python::attach(|py| {
            // 1. Buffer open_cog honours custom ctx cache_mb.
            let custom_ctx = PyContext {
                inner: ContextInner::new(16, None, 0, false).unwrap(),
            };
            let buf_bytes = PyBytes::new(py, &raw_tif);
            let cog_buf = open_cog(py, buf_bytes.as_any(), Some(&custom_ctx)).unwrap();
            assert_eq!(cog_buf.bind(py).borrow().as_super().ctx.cache_bytes, 16 * 1024 * 1024);
            assert!(cog_buf.bind(py).is_instance_of::<PyDatasetReader>());
            assert!(cog_buf.bind(py).is_instance_of::<PyCogReader>());

            // 2. ZarrReader with `sel=["time=2"]` -> slice 2 has constant value 30.0.
            let zarr = open_zarr(
                py,
                zarr_dir.to_string_lossy().into_owned(),
                Some("temp".to_string()),
                None,
                Some(vec!["time=2".to_string()]),
                None,
            )
            .unwrap();
            assert!(zarr.bind(py).is_instance_of::<PyDatasetReader>());
            assert!(zarr.bind(py).is_instance_of::<PyZarrReader>());

            let zarr_pt = zarr
                .bind(py)
                .call_method1("point", (2.0f64, 2.0f64))
                .unwrap();
            let zarr_vals: Vec<Option<f64>> = zarr_pt.get_item("values").unwrap().extract().unwrap();
            assert_eq!(zarr_vals.len(), 1);
            assert!((zarr_vals[0].unwrap() - 30.0).abs() < 1e-4);

            let zarr_stats = zarr.bind(py).call_method0("statistics").unwrap();
            let zarr_b1 = zarr_stats.get_item("b1").unwrap();
            let zarr_mean: f64 = zarr_b1.get_item("mean").unwrap().extract().unwrap();
            assert!((zarr_mean - 30.0).abs() < 1e-4);

            let zarr_gbox = Py::new(
                py,
                PyGeoBox {
                    inner: GeoBox::from_bbox(
                        [0.0, 0.0, 4.0, 4.0],
                        crate::geobox::parse_crs("EPSG:4326").unwrap(),
                        4,
                        4,
                    )
                    .unwrap(),
                    crs_label: Some("EPSG:4326".to_string()),
                },
            )
            .unwrap();
            let zarr_png: Vec<u8> = zarr
                .bind(py)
                .call_method1("render", (zarr_gbox.bind(py),))
                .unwrap()
                .extract()
                .unwrap();
            assert!(zarr_png.starts_with(b"\x89PNG"));

            // 3. StacReader from Python dict pointing to the local GeoTIFF.
            let stac_item = PyDict::new(py);
            stac_item.set_item("type", "Feature").unwrap();
            stac_item.set_item("id", "item-1").unwrap();
            stac_item.set_item("bbox", vec![0.0, 0.0, 16.0, 16.0]).unwrap();
            let assets_dict = PyDict::new(py);
            let data_asset = PyDict::new(py);
            data_asset
                .set_item("href", tif_path.to_string_lossy().as_ref())
                .unwrap();
            assets_dict.set_item("data", data_asset).unwrap();
            stac_item.set_item("assets", assets_dict).unwrap();

            let stac = open_stac(
                py,
                stac_item.as_any(),
                Some(vec!["data".to_string()]),
                None,
                None,
                None,
            )
            .unwrap();
            assert!(stac.bind(py).is_instance_of::<PyDatasetReader>());
            assert!(stac.bind(py).is_instance_of::<PyStacReader>());

            // 4. MosaicReader from Catalog.
            let catalog = open_catalog(py, catalog_path.to_string_lossy().into_owned(), None).unwrap();
            let mosaic_init = PyMosaicReader::new(
                py,
                &catalog,
                Some(vec!["data".to_string()]),
                "first",
                None,
                None,
                None,
                16,
                None,
            )
            .unwrap();
            let mosaic = Py::new(py, mosaic_init).unwrap();
            assert!(mosaic.bind(py).is_instance_of::<PyDatasetReader>());
            assert!(mosaic.bind(py).is_instance_of::<PyMosaicReader>());

            // Verify point, statistics, and geobox render uniformly on CogReader, StacReader, MosaicReader.
            let gbox = Py::new(
                py,
                PyGeoBox {
                    inner: GeoBox::from_bbox(
                        [0.0, 0.0, 16.0, 16.0],
                        crate::geobox::parse_crs("EPSG:4326").unwrap(),
                        8,
                        8,
                    )
                    .unwrap(),
                    crs_label: Some("EPSG:4326".to_string()),
                },
            )
            .unwrap();

            let readers: [Bound<'_, PyAny>; 3] = [
                cog_buf.bind(py).clone().into_any(),
                stac.bind(py).clone().into_any(),
                mosaic.bind(py).clone().into_any(),
            ];
            for r in &readers {
                let pt = r.call_method1("point", (8.0f64, 8.0f64)).unwrap();
                let vals: Vec<Option<f64>> = pt.get_item("values").unwrap().extract().unwrap();
                assert!((vals[0].unwrap() - 77.0).abs() < 1e-4);

                let stats = r.call_method0("statistics").unwrap();
                let stats_dict = stats.cast::<PyDict>().unwrap();
                assert!(!stats_dict.is_empty());
                let first_band = stats_dict.values().get_item(0).unwrap();
                let mean: f64 = first_band.get_item("mean").unwrap().extract().unwrap();
                assert!((mean - 77.0).abs() < 1e-4);

                let png: Vec<u8> = r
                    .call_method1("render", (gbox.bind(py),))
                    .unwrap()
                    .extract()
                    .unwrap();
                assert!(png.starts_with(b"\x89PNG"));
            }

            // 5. Module-level read_batch supports both (reader, geoboxes) and [(reader, geobox), ...].
            let pair1 = PyTuple::new(py, [cog_buf.bind(py).as_any(), gbox.bind(py).as_any()]).unwrap();
            let pair2 = PyTuple::new(py, [stac.bind(py).as_any(), gbox.bind(py).as_any()]).unwrap();
            let pairs = PyList::new(py, [pair1, pair2]).unwrap();
            let batch_pairs = read_batch(
                py,
                pairs.as_any(),
                None,
                4,
                None,
                None,
                "nearest",
                false,
                None,
                None,
            )
            .unwrap();
            assert_eq!(batch_pairs.len(), 2);
            assert_eq!(batch_pairs[0].buf.width(), 8);
            assert_eq!(batch_pairs[1].buf.height(), 8);

            // 6. open_stac(..., nodata=77.0) applies as default nodata on point() / read().
            let stac_nd = open_stac(
                py,
                stac_item.as_any(),
                Some(vec!["data".to_string()]),
                None,
                Some(77.0),
                None,
            )
            .unwrap();
            let nd_pt = stac_nd
                .bind(py)
                .call_method1("point", (8.0f64, 8.0f64))
                .unwrap();
            let nd_vals: Vec<Option<f64>> = nd_pt.get_item("values").unwrap().extract().unwrap();
            assert_eq!(nd_vals, vec![None]);

            // 7. Catalog.search(limit=...) truncates results even on JSON scene catalogs.
            let multi_cat_path = tmp.join("multi_catalog.json");
            let multi_cat_json = serde_json::json!([
                { "id": "s1", "href": tif_path.to_string_lossy(), "bbox": [0.0, 0.0, 16.0, 16.0] },
                { "id": "s2", "href": tif_path.to_string_lossy(), "bbox": [0.0, 0.0, 16.0, 16.0] },
                { "id": "s3", "href": tif_path.to_string_lossy(), "bbox": [0.0, 0.0, 16.0, 16.0] }
            ]);
            std::fs::write(&multi_cat_path, multi_cat_json.to_string()).unwrap();
            let multi_cat =
                open_catalog(py, multi_cat_path.to_string_lossy().into_owned(), None).unwrap();
            let full_tbl = multi_cat.search(py, None, None, None, None, None, None).unwrap();
            assert_eq!(full_tbl.rows.len(), 3);
            let lim_tbl = multi_cat
                .search(py, None, None, None, None, None, Some(1))
                .unwrap();
            assert_eq!(lim_tbl.rows.len(), 1);

            // 8. Context manager protocol on all 4 DatasetReader subclasses & OutOfBoundsError on point().
            let all_readers: [Bound<'_, PyAny>; 4] = [
                cog_buf.bind(py).clone().into_any(),
                zarr.bind(py).clone().into_any(),
                stac.bind(py).clone().into_any(),
                mosaic.bind(py).clone().into_any(),
            ];
            for r in &all_readers {
                let entered = r.call_method0("__enter__").unwrap();
                assert!(entered.is(r));
                let suppressed: bool = r
                    .call_method1("__exit__", (py.None(), py.None(), py.None()))
                    .unwrap()
                    .extract()
                    .unwrap();
                assert!(!suppressed);
                r.call_method0("close").unwrap();
            }

            // Querying a point outside the [0, 0, 16, 16] dataset raises OutOfBoundsError (not FileNotFoundError).
            let oob_err = cog_buf
                .bind(py)
                .call_method1("point", (120.0f64, 60.0f64))
                .expect_err("out-of-bounds point must fail");
            assert!(oob_err.is_instance_of::<crate::error::OutOfBoundsError>(py));
            assert!(oob_err.is_instance_of::<crate::error::CogzillaError>(py));
            assert!(!oob_err.is_instance_of::<pyo3::exceptions::PyFileNotFoundError>(py));
        });

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn readers_reopen_against_fresh_tiler_context_on_simulated_fork() {
        Python::initialize();
        let tmp = unique_temp_dir("fork_reopen");
        let tif_path = tmp.join("sample.tif");
        let raw_tif = make_minimal_geotiff(16, 16, 88);
        std::fs::write(&tif_path, &raw_tif).unwrap();

        let zarr_dir = tmp.join("temporal.zarr");
        std::fs::create_dir_all(&zarr_dir).unwrap();
        write_temporal_zarr_v2(&zarr_dir);

        let catalog_path = tmp.join("catalog.json");
        let catalog_json = serde_json::json!([
            {
                "id": "scene-1",
                "href": tif_path.to_string_lossy(),
                "bbox": [0.0, 0.0, 16.0, 16.0],
                "assets": {
                    "data": { "href": tif_path.to_string_lossy() }
                }
            }
        ]);
        std::fs::write(&catalog_path, catalog_json.to_string()).unwrap();

        let disk_cache_dir = tmp.join("disk_cache");
        std::fs::create_dir_all(&disk_cache_dir).unwrap();

        Python::attach(|py| {
            let ctx = PyContext {
                inner: ContextInner::new(16, Some(disk_cache_dir.clone()), 4, false).unwrap(),
            };
            let (store_before, tiler_before) = ctx.inner.current_tiler().unwrap();
            assert!(store_before.disk_cache.is_some());

            // Open file-backed CogReader, ZarrReader, StacReader, and MosaicReader before fork.
            let tif_uri = pyo3::types::PyString::new(py, tif_path.to_string_lossy().as_ref());
            let cog = open_cog(py, tif_uri.as_any(), Some(&ctx)).unwrap();
            let zarr = open_zarr(
                py,
                zarr_dir.to_string_lossy().into_owned(),
                Some("temp".to_string()),
                None,
                Some(vec!["time=2".to_string()]),
                Some(&ctx),
            )
            .unwrap();

            let stac_item = PyDict::new(py);
            stac_item.set_item("type", "Feature").unwrap();
            stac_item.set_item("id", "item-1").unwrap();
            stac_item.set_item("bbox", vec![0.0, 0.0, 16.0, 16.0]).unwrap();
            let assets_dict = PyDict::new(py);
            let data_asset = PyDict::new(py);
            data_asset
                .set_item("href", tif_path.to_string_lossy().as_ref())
                .unwrap();
            assets_dict.set_item("data", data_asset).unwrap();
            stac_item.set_item("assets", assets_dict).unwrap();
            let stac = open_stac(
                py,
                stac_item.as_any(),
                Some(vec!["data".to_string()]),
                None,
                None,
                Some(&ctx),
            )
            .unwrap();

            let catalog =
                open_catalog(py, catalog_path.to_string_lossy().into_owned(), Some(&ctx)).unwrap();
            let mosaic_init = PyMosaicReader::new(
                py,
                &catalog,
                Some(vec!["data".to_string()]),
                "first",
                None,
                None,
                None,
                16,
                Some(&ctx),
            )
            .unwrap();
            let mosaic = Py::new(py, mosaic_init).unwrap();

            // Record pre-fork handles.
            let zarr_asset_before = match zarr.bind(py).borrow().as_super().snapshot_reader() {
                Some(AnyReader::Zarr(r)) => Arc::as_ptr(&r.asset) as usize,
                _ => panic!("expected ZarrReader"),
            };
            match cog.bind(py).borrow().as_super().snapshot_reader() {
                Some(AnyReader::Cog(r)) => assert!(Arc::ptr_eq(&r.ctx, &tiler_before)),
                _ => panic!("expected CogReader"),
            }

            // Simulate os.fork() in child process across context and all readers.
            ctx.inner.simulate_fork_pid();
            cog.bind(py).borrow().as_super().simulate_fork_pid();
            zarr.bind(py).borrow().as_super().simulate_fork_pid();
            stac.bind(py).borrow().as_super().simulate_fork_pid();
            mosaic.bind(py).borrow().as_super().simulate_fork_pid();

            let gbox = Py::new(
                py,
                PyGeoBox {
                    inner: GeoBox::from_bbox(
                        [0.0, 0.0, 16.0, 16.0],
                        crate::geobox::parse_crs("EPSG:4326").unwrap(),
                        8,
                        8,
                    )
                    .unwrap(),
                    crs_label: Some("EPSG:4326".to_string()),
                },
            )
            .unwrap();
            let zarr_gbox = Py::new(
                py,
                PyGeoBox {
                    inner: GeoBox::from_bbox(
                        [0.0, 0.0, 4.0, 4.0],
                        crate::geobox::parse_crs("EPSG:4326").unwrap(),
                        4,
                        4,
                    )
                    .unwrap(),
                    crs_label: Some("EPSG:4326".to_string()),
                },
            )
            .unwrap();

            // Invoke operations on each reader after simulated fork.
            let cog_png: Vec<u8> = cog
                .bind(py)
                .call_method1("render", (gbox.bind(py),))
                .unwrap()
                .extract()
                .unwrap();
            assert!(cog_png.starts_with(b"\x89PNG"));
            let cog_pt = cog.bind(py).call_method1("point", (8.0f64, 8.0f64)).unwrap();
            let cog_vals: Vec<Option<f64>> = cog_pt.get_item("values").unwrap().extract().unwrap();
            assert!((cog_vals[0].unwrap() - 88.0).abs() < 1e-4);

            let zarr_pt = zarr.bind(py).call_method1("point", (2.0f64, 2.0f64)).unwrap();
            let zarr_vals: Vec<Option<f64>> =
                zarr_pt.get_item("values").unwrap().extract().unwrap();
            assert!((zarr_vals[0].unwrap() - 30.0).abs() < 1e-4);
            let zarr_png: Vec<u8> = zarr
                .bind(py)
                .call_method1("render", (zarr_gbox.bind(py),))
                .unwrap()
                .extract()
                .unwrap();
            assert!(zarr_png.starts_with(b"\x89PNG"));

            let stac_stats = stac.bind(py).call_method0("statistics").unwrap();
            let stac_dict = stac_stats.cast::<PyDict>().unwrap();
            let stac_mean: f64 = stac_dict
                .values()
                .get_item(0)
                .unwrap()
                .get_item("mean")
                .unwrap()
                .extract()
                .unwrap();
            assert!((stac_mean - 88.0).abs() < 1e-4);

            let mosaic_info = mosaic.bind(py).call_method0("info").unwrap();
            let mosaic_pt = mosaic
                .bind(py)
                .call_method1("point", (8.0f64, 8.0f64))
                .unwrap();
            let mosaic_vals: Vec<Option<f64>> =
                mosaic_pt.get_item("values").unwrap().extract().unwrap();
            assert!((mosaic_vals[0].unwrap() - 88.0).abs() < 1e-4);
            assert!(mosaic_info.is_instance_of::<PyDict>());

            // Verify every reader now uses the child's fresh TilerContext (with DiskBlockCache disabled).
            let (store_after, tiler_after) = ctx.inner.current_tiler().unwrap();
            assert!(!Arc::ptr_eq(&store_before, &store_after));
            assert!(!Arc::ptr_eq(&tiler_before, &tiler_after));
            assert!(
                store_after.disk_cache.is_none(),
                "DiskBlockCache must be disabled in forked child"
            );

            let cur_pid = std::process::id();
            assert_eq!(cog.bind(py).borrow().as_super().owner_pid(), cur_pid);
            assert_eq!(zarr.bind(py).borrow().as_super().owner_pid(), cur_pid);
            assert_eq!(stac.bind(py).borrow().as_super().owner_pid(), cur_pid);
            assert_eq!(mosaic.bind(py).borrow().as_super().owner_pid(), cur_pid);

            match cog.bind(py).borrow().as_super().snapshot_reader() {
                Some(AnyReader::Cog(r)) => assert!(Arc::ptr_eq(&r.ctx, &tiler_after)),
                _ => panic!("expected CogReader"),
            }
            match zarr.bind(py).borrow().as_super().snapshot_reader() {
                Some(AnyReader::Zarr(r)) => {
                    assert_ne!(Arc::as_ptr(&r.asset) as usize, zarr_asset_before);
                }
                _ => panic!("expected ZarrReader"),
            }
            match stac.bind(py).borrow().as_super().snapshot_reader() {
                Some(AnyReader::Stac { reader, .. }) => assert!(Arc::ptr_eq(&reader.ctx, &tiler_after)),
                _ => panic!("expected StacReader"),
            }
            match mosaic.bind(py).borrow().as_super().snapshot_reader() {
                Some(AnyReader::Mosaic(r)) => assert!(Arc::ptr_eq(&r.ctx, &tiler_after)),
                _ => panic!("expected MosaicReader"),
            }
        });

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parse_resample_accepts_all_modes_and_rejects_unknown() {
        Python::initialize();
        Python::attach(|py| {
            // All 15 canonical ResampleMode names
            let canonical = [
                ("nearest", ResampleMode::Nearest),
                ("bilinear", ResampleMode::Bilinear),
                ("cubic", ResampleMode::Cubic),
                ("cubic_spline", ResampleMode::CubicSpline),
                ("lanczos", ResampleMode::Lanczos),
                ("average", ResampleMode::Average),
                ("mode", ResampleMode::Mode),
                ("gauss", ResampleMode::Gauss),
                ("rms", ResampleMode::Rms),
                ("min", ResampleMode::Min),
                ("max", ResampleMode::Max),
                ("med", ResampleMode::Med),
                ("q1", ResampleMode::Q1),
                ("q3", ResampleMode::Q3),
                ("sum", ResampleMode::Sum),
            ];
            for (name, expected) in canonical {
                let parsed = parse_resample(name)
                    .unwrap_or_else(|e| panic!("canonical '{name}' failed: {e}"));
                assert_eq!(parsed, expected);
                assert_eq!(parsed.as_str(), name);
            }

            // Canonical aliases, mixed case, and surrounding whitespace
            let aliases_and_case = [
                ("near", ResampleMode::Nearest),
                ("linear", ResampleMode::Bilinear),
                ("cubicspline", ResampleMode::CubicSpline),
                ("avg", ResampleMode::Average),
                ("median", ResampleMode::Med),
                ("BILINEAR", ResampleMode::Bilinear),
                (" Cubic_Spline ", ResampleMode::CubicSpline),
                ("  RMS\t", ResampleMode::Rms),
                ("MeDiAn", ResampleMode::Med),
                ("  Q1 ", ResampleMode::Q1),
                ("Q3", ResampleMode::Q3),
                ("SUM", ResampleMode::Sum),
            ];
            for (name, expected) in aliases_and_case {
                assert_eq!(
                    parse_resample(name).unwrap_or_else(|e| panic!("'{name}' failed: {e}")),
                    expected
                );
            }

            for bad in ["", "   ", "bicubic_invalid", "spline99", "not_a_mode"] {
                let err = parse_resample(bad).expect_err("invalid resample must fail");
                assert!(
                    err.is_instance_of::<PyValueError>(py),
                    "expected ValueError for '{bad}', got {err}"
                );
                let msg = err.to_string();
                assert!(
                    msg.contains("unknown resample mode") && msg.contains("nearest") && msg.contains("sum"),
                    "expected clear ValueError listing valid modes for '{bad}', got: {msg}"
                );
            }
        });
    }

    #[test]
    fn parse_output_format_accepts_canonical_aliases_and_rejects_unknown() {
        use cogzilla_tiler::OutputFormat;

        Python::initialize();
        Python::attach(|py| {
            type FormatCheck = fn(&TilerOutputFormat) -> bool;
            let valid: [(&str, FormatCheck); 16] = [
                ("auto", |f| matches!(f, TilerOutputFormat::Auto)),
                ("png", |f| {
                    matches!(f, TilerOutputFormat::Raster(OutputFormat::Png))
                }),
                ("webp", |f| {
                    matches!(f, TilerOutputFormat::Raster(OutputFormat::Webp { quality: Some(q) }) if (*q - 85.0).abs() < 1e-6)
                }),
                ("jpeg", |f| {
                    matches!(f, TilerOutputFormat::Raster(OutputFormat::Jpeg { .. }))
                }),
                ("jpg", |f| {
                    matches!(f, TilerOutputFormat::Raster(OutputFormat::Jpeg { .. }))
                }),
                ("npy", |f| {
                    matches!(f, TilerOutputFormat::Raster(OutputFormat::Npy))
                }),
                ("geotiff", |f| matches!(f, TilerOutputFormat::GeoTiff(_))),
                ("tif", |f| matches!(f, TilerOutputFormat::GeoTiff(_))),
                ("tiff", |f| matches!(f, TilerOutputFormat::GeoTiff(_))),
                ("geojson", |f| matches!(f, TilerOutputFormat::GeoJson)),
                ("mvt", |f| matches!(f, TilerOutputFormat::Mvt)),
                // Case-insensitivity & whitespace trimming
                ("PNG", |f| {
                    matches!(f, TilerOutputFormat::Raster(OutputFormat::Png))
                }),
                ("  JPG ", |f| {
                    matches!(f, TilerOutputFormat::Raster(OutputFormat::Jpeg { .. }))
                }),
                ("GeoTiff", |f| matches!(f, TilerOutputFormat::GeoTiff(_))),
                (" TiFf\t", |f| matches!(f, TilerOutputFormat::GeoTiff(_))),
                (" WebP ", |f| {
                    matches!(f, TilerOutputFormat::Raster(OutputFormat::Webp { quality: Some(q) }) if (*q - 85.0).abs() < 1e-6)
                }),
            ];
            for (raw, check) in valid {
                let parsed = parse_output_format(raw)
                    .unwrap_or_else(|e| panic!("format '{raw}' failed: {e}"));
                assert!(check(&parsed), "unexpected parsed format for '{raw}': {parsed:?}");
            }

            for bad in ["", "   ", "bmp", "gif", "bmp_unsupported"] {
                let err = parse_output_format(bad).expect_err("invalid format must fail");
                assert!(
                    err.is_instance_of::<BadRequestError>(py),
                    "expected BadRequestError for '{bad}', got {err}"
                );
                let msg = err.to_string();
                assert!(
                    msg.contains("unknown tiler output format") && msg.contains("png") && msg.contains("geotiff"),
                    "expected clear error listing valid formats for '{bad}', got: {msg}"
                );
            }
        });
    }

    #[test]
    fn parse_pixel_selection_accepts_canonical_aliases_and_rejects_unknown() {
        Python::initialize();
        Python::attach(|py| {
            let valid = [
                ("first", Selection::First),
                ("highest", Selection::Highest),
                ("lowest", Selection::Lowest),
                ("mean", Selection::Mean),
                ("median", Selection::Median),
                ("stdev", Selection::Stdev),
                ("count", Selection::Count),
                ("lastbandlow", Selection::LastBandLow),
                ("lastbandhigh", Selection::LastBandHigh),
                ("iqr", Selection::Iqr),
                ("medoid", Selection::Medoid),
                ("quality_high", Selection::QualityHigh),
                ("quality_low", Selection::QualityLow),
                ("p1", Selection::Percentile(1)),
                ("p25", Selection::Percentile(25)),
                ("p99", Selection::Percentile(99)),
                // Canonical aliases & case/whitespace normalization
                ("std", Selection::Stdev),
                ("p50", Selection::Median),
                ("percentile_50", Selection::Median),
                ("percentile_10", Selection::Percentile(10)),
                ("qualityhigh", Selection::QualityHigh),
                ("qualitylow", Selection::QualityLow),
                ("  FIRST ", Selection::First),
                ("Std", Selection::Stdev),
                (" Percentile_75 ", Selection::Percentile(75)),
            ];
            for (raw, expected) in valid {
                assert_eq!(
                    parse_pixel_selection(raw)
                        .unwrap_or_else(|e| panic!("pixel_selection '{raw}' failed: {e}")),
                    expected
                );
            }

            for bad in ["", "   ", "p0", "p100", "not_a_selection"] {
                let err = parse_pixel_selection(bad).expect_err("invalid pixel_selection must fail");
                assert!(
                    err.is_instance_of::<BadRequestError>(py),
                    "expected BadRequestError for '{bad}', got {err}"
                );
                let msg = err.to_string();
                assert!(
                    msg.contains("unknown pixel selection method") && msg.contains("first"),
                    "expected clear error listing valid methods for '{bad}', got: {msg}"
                );
            }
        });
    }

    #[test]
    fn parse_colormap_name_accepts_canonical_and_rejects_unknown() {
        Python::initialize();
        Python::attach(|py| {
            for raw in ["viridis", "MAGMA", "  terrain ", "rdylgn", "grayscale", "gray"] {
                parse_colormap_name(raw)
                    .unwrap_or_else(|e| panic!("colormap '{raw}' failed: {e}"));
            }

            for bad in ["", "   ", "nonexistent_colormap_xyz"] {
                let err = parse_colormap_name(bad).expect_err("invalid colormap must fail");
                assert!(
                    err.is_instance_of::<BadRequestError>(py),
                    "expected BadRequestError for '{bad}', got {err}"
                );
                let msg = err.to_string();
                assert!(
                    msg.contains("unknown colormap") && msg.contains("viridis"),
                    "expected clear error for '{bad}', got: {msg}"
                );
            }
        });
    }

    #[test]
    fn build_read_opts_validates_bands_expression_nodata_resample_and_ortho() {
        use cogzilla_tiler::BandSelection;

        Python::initialize();
        Python::attach(|py| {
            // Default all-bands read
            let def = build_read_opts(None, None, "bilinear", false, None, None).unwrap();
            assert!(matches!(def.bands, BandSelection::All));
            assert_eq!(def.resample, ResampleMode::Bilinear);
            assert!(!def.unscale);
            assert_eq!(def.nodata_override, None);
            assert_eq!(def.ortho.dem_url, None);

            // Explicit 1-based band selection + nodata + unscale + ortho_dem
            let with_bands = build_read_opts(
                Some(vec![3, 2, 1]),
                None,
                "nearest",
                true,
                Some(-9999.0),
                Some("https://example.com/dem.tif".to_string()),
            )
            .unwrap();
            assert!(matches!(with_bands.bands, BandSelection::Indices(ref v) if v == &[3, 2, 1]));
            assert_eq!(with_bands.resample, ResampleMode::Nearest);
            assert!(with_bands.unscale);
            assert_eq!(with_bands.nodata_override, Some(-9999.0));
            assert_eq!(
                with_bands.ortho.dem_url.as_deref(),
                Some("https://example.com/dem.tif")
            );

            // Empty band list falls back to BandSelection::All
            let empty_bands = build_read_opts(Some(vec![]), None, "cubic", false, None, None).unwrap();
            assert!(matches!(empty_bands.bands, BandSelection::All));

            // Single and multi-band expressions
            let single_expr =
                build_read_opts(None, Some("(b2 - b1) / (b2 + b1)"), "bilinear", false, None, None)
                    .unwrap();
            assert!(matches!(single_expr.bands, BandSelection::Expr(_)));

            let multi_expr =
                build_read_opts(None, Some("b1 * 2; b2 + 1"), "bilinear", false, None, None)
                    .unwrap();
            assert!(matches!(multi_expr.bands, BandSelection::ExprMulti(ref p) if p.len() == 2));

            // Empty / whitespace-only expression -> ValueError
            let err_empty = build_read_opts(None, Some("   ;  "), "bilinear", false, None, None)
                .expect_err("empty expression must fail");
            assert!(err_empty.is_instance_of::<PyValueError>(py));

            // Syntax-invalid expression -> ValueError
            let err_syntax = build_read_opts(None, Some("b1 + * )("), "bilinear", false, None, None)
                .expect_err("malformed expression must fail");
            assert!(err_syntax.is_instance_of::<PyValueError>(py));

            // Invalid or empty resample -> ValueError
            for bad in ["bogus", "", "   "] {
                let err_resample = build_read_opts(None, None, bad, false, None, None)
                    .expect_err("invalid resample must fail");
                assert!(
                    err_resample.is_instance_of::<PyValueError>(py),
                    "expected ValueError for resample='{bad}', got {err_resample}"
                );
            }
        });
    }

    #[test]
    fn build_render_plan_validates_format_rescale_colormap_bands_and_nodata() {
        use cogzilla_tiler::{OutputFormat, RenderStyle, TilerOutputFormat};

        Python::initialize();
        Python::attach(|py| {
            // Supported output formats
            type FormatCheck = fn(&TilerOutputFormat) -> bool;
            let formats: [(&str, FormatCheck); 6] = [
                ("png", |f| {
                    matches!(f, TilerOutputFormat::Raster(OutputFormat::Png))
                }),
                ("jpeg", |f| {
                    matches!(f, TilerOutputFormat::Raster(OutputFormat::Jpeg { .. }))
                }),
                ("jpg", |f| {
                    matches!(f, TilerOutputFormat::Raster(OutputFormat::Jpeg { .. }))
                }),
                ("webp", |f| {
                    matches!(f, TilerOutputFormat::Raster(OutputFormat::Webp { .. }))
                }),
                ("tif", |f| matches!(f, TilerOutputFormat::GeoTiff(_))),
                ("npy", |f| {
                    matches!(f, TilerOutputFormat::Raster(OutputFormat::Npy))
                }),
            ];
            for (fmt, check) in formats {
                let plan = build_render_plan(
                    || 3,
                    RenderGeoboxParams {
                        format: fmt,
                        bands: None,
                        expression: None,
                        resample: "bilinear",
                        rescale: None,
                        colormap: None,
                        unscale: false,
                        nodata: None,
                        ortho_dem: None,
                    },
                )
                .unwrap_or_else(|e| panic!("format '{fmt}' failed: {e}"));
                assert!(check(&plan.format), "unexpected parsed format for '{fmt}'");
            }

            // Invalid output format -> BadRequestError
            let bad_fmt = build_render_plan(
                || 3,
                RenderGeoboxParams {
                    format: "bmp_unsupported",
                    bands: None,
                    expression: None,
                    resample: "bilinear",
                    rescale: None,
                    colormap: None,
                    unscale: false,
                    nodata: None,
                    ortho_dem: None,
                },
            )
            .expect_err("unsupported format must fail");
            assert!(bad_fmt.is_instance_of::<BadRequestError>(py));

            // Single-band rescale + colormap + nodata propagation
            let single = build_render_plan(
                || 1,
                RenderGeoboxParams {
                    format: "png",
                    bands: Some(vec![1]),
                    expression: None,
                    resample: "lanczos",
                    rescale: Some((-10.0, 50.0)),
                    colormap: Some("viridis"),
                    unscale: true,
                    nodata: Some(-999.0),
                    ortho_dem: None,
                },
            )
            .unwrap();
            assert_eq!(single.resample, ResampleMode::Lanczos);
            assert!(single.unscale);
            assert_eq!(single.nodata_override, Some(-999.0));
            assert!(matches!(
                single.style,
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (lo, hi),
                    ..
                } if (lo + 10.0).abs() < 1e-6 && (hi - 50.0).abs() < 1e-6
            ));

            // 3-band RGB with rescale
            let rgb = build_render_plan(
                || 4,
                RenderGeoboxParams {
                    format: "png",
                    bands: Some(vec![4, 3, 2]),
                    expression: None,
                    resample: "nearest",
                    rescale: Some((0.0, 3000.0)),
                    colormap: None,
                    unscale: false,
                    nodata: None,
                    ortho_dem: None,
                },
            )
            .unwrap();
            assert!(matches!(
                rgb.style,
                RenderStyle::Rgb {
                    bands_1based: [4, 3, 2],
                    rescale_min: [0.0, 0.0, 0.0],
                    rescale_max: [3000.0, 3000.0, 3000.0],
                }
            ));

            // Invalid colormap -> BadRequestError
            let bad_cmap = build_render_plan(
                || 1,
                RenderGeoboxParams {
                    format: "png",
                    bands: Some(vec![1]),
                    expression: None,
                    resample: "bilinear",
                    rescale: Some((0.0, 1.0)),
                    colormap: Some("nonexistent_colormap_xyz"),
                    unscale: false,
                    nodata: None,
                    ortho_dem: None,
                },
            )
            .expect_err("unknown colormap must fail");
            assert!(bad_cmap.is_instance_of::<BadRequestError>(py));

            // Invalid or empty resample -> BadRequestError
            for bad in ["invalid_mode", "", "   "] {
                let bad_res = build_render_plan(
                    || 3,
                    RenderGeoboxParams {
                        format: "png",
                        bands: None,
                        expression: None,
                        resample: bad,
                        rescale: None,
                        colormap: None,
                        unscale: false,
                        nodata: None,
                        ortho_dem: None,
                    },
                )
                .expect_err("invalid resample in render plan must fail");
                assert!(bad_res.is_instance_of::<BadRequestError>(py));
            }

            // Empty/whitespace format -> BadRequestError
            let empty_fmt = build_render_plan(
                || 3,
                RenderGeoboxParams {
                    format: "   ",
                    bands: None,
                    expression: None,
                    resample: "bilinear",
                    rescale: None,
                    colormap: None,
                    unscale: false,
                    nodata: None,
                    ortho_dem: None,
                },
            )
            .expect_err("empty format must fail");
            assert!(empty_fmt.is_instance_of::<BadRequestError>(py));

            // Empty/whitespace colormap -> BadRequestError
            let empty_cmap = build_render_plan(
                || 1,
                RenderGeoboxParams {
                    format: "png",
                    bands: Some(vec![1]),
                    expression: None,
                    resample: "bilinear",
                    rescale: Some((0.0, 1.0)),
                    colormap: Some("   "),
                    unscale: false,
                    nodata: None,
                    ortho_dem: None,
                },
            )
            .expect_err("empty colormap must fail");
            assert!(empty_cmap.is_instance_of::<BadRequestError>(py));

            // WebP preserves DEFAULT_WEBP_QUALITY (85.0) and unsupported raw/pbf formats fail.
            assert!(matches!(
                parse_output_format("webp").unwrap(),
                TilerOutputFormat::Raster(OutputFormat::Webp { quality: Some(q) }) if (q - 85.0).abs() < 1e-6
            ));
            for rejected in ["pbf", "raw_f32", "raw_f64", "npy_f64", "raw_rgba"] {
                let err = parse_output_format(rejected).expect_err("must reject unsupported format");
                assert!(err.is_instance_of::<BadRequestError>(py), "format={rejected}");
            }
        });
    }

    #[test]
    fn tile_geobox_for_validates_tms_coords_and_tile_size() {
        Python::initialize();
        Python::attach(|py| {
            let wm = tile_geobox_for("WebMercatorQuad", 2, 1, 2, Some(256)).unwrap();
            assert_eq!(wm.width, 256);
            assert_eq!(wm.height, 256);

            let crs84 = tile_geobox_for("WorldCRS84Quad", 0, 0, 0, Some(512)).unwrap();
            assert_eq!(crs84.width, 512);
            assert_eq!(crs84.height, 512);

            // Unknown TMS -> BadRequestError
            let bad_tms =
                tile_geobox_for("NoSuchTileMatrixSet", 0, 0, 0, Some(256)).expect_err("unknown TMS");
            assert!(bad_tms.is_instance_of::<BadRequestError>(py));

            // Out-of-range tile coord at z=0 -> BadRequestError
            let bad_coord =
                tile_geobox_for("WebMercatorQuad", 0, 1, 0, Some(256)).expect_err("bad tile coord");
            assert!(bad_coord.is_instance_of::<BadRequestError>(py));

            // Zero tile_size -> BadRequestError
            let bad_size =
                tile_geobox_for("WebMercatorQuad", 0, 0, 0, Some(0)).expect_err("zero tile_size");
            assert!(bad_size.is_instance_of::<BadRequestError>(py));
        });
    }

    #[test]
    fn mosaic_reader_rejects_unknown_pixel_selection() {
        Python::initialize();
        let tmp = unique_temp_dir("bad_pixel_sel");
        let empty_cat_path = tmp.join("empty.json");
        std::fs::write(&empty_cat_path, "[]").unwrap();
        let cat_path = tmp.join("cat.json");
        let cat_json = serde_json::json!([
            { "id": "s1", "href": "memory://scene.tif", "bbox": [0.0, 0.0, 1.0, 1.0] }
        ]);
        std::fs::write(&cat_path, cat_json.to_string()).unwrap();

        Python::attach(|py| {
            // Empty scene catalog is rejected with ValueError
            let empty_err = open_catalog(py, empty_cat_path.to_string_lossy().into_owned(), None)
                .err()
                .expect("empty catalog must fail");
            assert!(empty_err.is_instance_of::<PyValueError>(py));

            let catalog = open_catalog(py, cat_path.to_string_lossy().into_owned(), None).unwrap();
            let err = PyMosaicReader::new(
                py,
                &catalog,
                None,
                "not_a_real_selection_mode",
                None,
                None,
                None,
                16,
                None,
            )
            .err()
            .expect("unknown pixel_selection must fail");
            assert!(err.is_instance_of::<BadRequestError>(py));
        });

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
