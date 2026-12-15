//! Unified GIL-free dataset readers (`DatasetReader`, `CogReader`, `ZarrReader`, `StacReader`,
//! `Catalog`, `MosaicReader`) and top-level `open_*` / `read_batch` functions (zero `unsafe`).

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::{
    ByteStore, CatalogError, CatalogQuery, CogReader, ColormapName, DEFAULT_WEBP_QUALITY, Dataset,
    DatasetInfo, DatasetReader, DatasetStatsOpts, GeoBox, GeoparquetCatalog, GeoparquetOptions,
    MosaicJsonCatalog, MosaicQuery, MosaicReader, OrthoOptions, OutputFormat, PointOpts, ReadOpts,
    RenderOptions, RenderPlan, ResampleMode, SceneCatalog, Selection, StacItem, StacReader,
    StatsOptions, Target, TilerContext, TilerError, TilerOutputFormat, ZarrOpenOpts, ZarrReader,
    is_geoparquet_catalog_uri, load_catalog_json_str, lookup_tms, stac_item_from_json,
    wgs84_bbox_to_3857,
};
use futures_util::stream::{self, StreamExt};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::context::{AsyncHandle, ContextInner, PyContext, resolve_context};
use crate::error::{BadRequestError, CogzillaError, catalog_err, io_err, tiler_err, tms_err};
use crate::ffi_buffer::py_buffer_to_bytes;
use crate::geobox::{PyGeoBox, format_crs};
use crate::raster::PyRasterArray;
use crate::store::PyByteStore;
use crate::table::{PyTable, json_to_py, py_to_json};
use crate::{path_or_input, path_string};

/// Parse a resampling algorithm name via the canonical `ResampleMode::from_str` parser.
///
/// Accepts all 15 canonical names (`nearest`, `bilinear`, `cubic`, `cubic_spline`, `lanczos`,
/// `average`, `mode`, `gauss`, `rms`, `min`, `max`, `med`, `q1`, `q3`, `sum`) and canonical
/// aliases (`near`, `linear`, `cubicspline`, `avg`, `median`), ASCII case-insensitively with
/// surrounding whitespace trimmed. Rejects unknown or empty inputs with `BadRequestError`.
pub fn parse_resample(name: &str) -> PyResult<ResampleMode> {
    name.parse::<ResampleMode>()
        .map_err(|e| BadRequestError::new_err(e.to_string()))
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

/// Single 1-based band index (`1`) or sequence of 1-based band indices (`[4, 3, 2]`) accepted
/// by canonical `bidx` (#973).
#[derive(Debug, Clone, FromPyObject)]
pub enum PyBandIndex {
    Single(u16),
    Multiple(Vec<u16>),
}

impl PyBandIndex {
    pub fn into_vec(self) -> Vec<u16> {
        match self {
            Self::Single(b) => vec![b],
            Self::Multiple(v) => v,
        }
    }
}

/// Resolve canonical `bidx` vs deprecated alias `bands`, rejecting conflicting dual arguments.
pub(crate) fn resolve_bands_arg(
    bidx: Option<PyBandIndex>,
    bands: Option<Vec<u16>>,
) -> PyResult<Option<Vec<u16>>> {
    match (bidx, bands) {
        (Some(_), Some(_)) => Err(PyValueError::new_err(
            "pass either canonical 'bidx' or deprecated alias 'bands', not both",
        )),
        (Some(b), None) => Ok(Some(b.into_vec())),
        (None, Some(v)) => Ok(Some(v)),
        (None, None) => Ok(None),
    }
    .and_then(|selection| {
        if let Some(bands) = &selection
            && !bands.is_empty()
        {
            cogzilla_tiler::validate_bidx_selection(bands, usize::MAX)
                .map_err(PyValueError::new_err)?;
        }
        Ok(selection)
    })
}

/// Resolve canonical `resampling` vs deprecated alias `resample`, defaulting to `default`.
pub(crate) fn resolve_resampling_arg<'a>(
    resampling: Option<&'a str>,
    resample: Option<&'a str>,
    default: &'a str,
) -> PyResult<&'a str> {
    match (resampling, resample) {
        (Some(_), Some(_)) => Err(BadRequestError::new_err(
            "pass either canonical 'resampling' or deprecated alias 'resample', not both",
        )),
        (Some(r), None) | (None, Some(r)) => Ok(r),
        (None, None) => Ok(default),
    }
}

/// Resolve canonical `colormap_name` vs deprecated alias `colormap`.
fn resolve_colormap_arg<'a>(
    colormap_name: Option<&'a str>,
    colormap: Option<&'a str>,
) -> PyResult<Option<&'a str>> {
    match (colormap_name, colormap) {
        (Some(_), Some(_)) => Err(BadRequestError::new_err(
            "pass either canonical 'colormap_name' or deprecated alias 'colormap', not both",
        )),
        (Some(c), None) | (None, Some(c)) => Ok(Some(c)),
        (None, None) => Ok(None),
    }
}

/// Resolve canonical `scan_limit` vs deprecated alias (`limit` or `max_scenes`).
fn resolve_scan_limit_arg(
    scan_limit: Option<usize>,
    legacy: Option<usize>,
    legacy_name: &str,
) -> PyResult<Option<usize>> {
    match (scan_limit, legacy) {
        (Some(_), Some(_)) => Err(PyValueError::new_err(format!(
            "pass either canonical 'scan_limit' or deprecated alias '{legacy_name}', not both"
        ))),
        (Some(v), None) | (None, Some(v)) => Ok(Some(v)),
        (None, None) => Ok(None),
    }
}

fn optional_path(obj: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    (!obj.is_none()).then(|| path_string(obj)).transpose()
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
        bands: bands.filter(|b| !b.is_empty()),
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
    return_mask: Option<bool>,
    unscale: bool,
    nodata: Option<f64>,
    ortho_dem: Option<String>,
}

fn build_render_plan(
    band_count: impl FnOnce() -> u16,
    params: RenderGeoboxParams<'_>,
) -> PyResult<RenderPlan> {
    let resample = parse_resample(params.resample)?;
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
    if let Some(return_mask) = params.return_mask {
        plan.return_mask = return_mask;
    }
    Ok(plan)
}

fn tile_geobox_for(tms: &str, z: u8, x: u32, y: u32, tile_size: Option<u32>) -> PyResult<GeoBox> {
    let def = lookup_tms(tms)
        .ok_or_else(|| BadRequestError::new_err(format!("unknown TileMatrixSet '{tms}'")))?;
    GeoBox::from_tms_tile(def, z, x, y, tile_size).map_err(tms_err)
}

fn resolve_geobox(
    reader: &AnyReader,
    geobox: Option<&PyGeoBox>,
    max_size: u32,
) -> PyResult<GeoBox> {
    match geobox {
        Some(grid) => Ok(grid.inner.clone()),
        None => Target::preview(max_size)
            .geobox(|| reader.try_info())
            .map_err(tiler_err),
    }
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

async fn read_concurrent_async<T, Fut>(
    items: Vec<T>,
    opts: ReadOpts,
    max_concurrency: usize,
    read_one: impl Fn(T, Arc<ReadOpts>) -> Fut,
) -> Result<Vec<PyRasterArray>, TilerError>
where
    Fut: std::future::Future<Output = Result<PyRasterArray, TilerError>>,
{
    let conc = max_concurrency.max(1);
    let opts = Arc::new(opts);
    let mut results: Vec<Option<PyRasterArray>> = vec![None; items.len()];
    let mut futs = stream::iter(items.into_iter().enumerate().map(|(idx, item)| {
        let fut = read_one(item, Arc::clone(&opts));
        async move { Ok::<_, TilerError>((idx, fut.await?)) }
    }))
    .buffer_unordered(conc);

    while let Some(res) = futs.next().await {
        let (idx, arr) = res?;
        results[idx] = Some(arr);
    }
    Ok(results.into_iter().flatten().collect())
}

async fn read_batch_async<R: DatasetReader + 'static>(
    reader: Arc<R>,
    geoboxes: Vec<PyGeoBox>,
    opts: ReadOpts,
    max_concurrency: usize,
) -> Result<Vec<PyRasterArray>, TilerError> {
    read_concurrent_async(geoboxes, opts, max_concurrency, move |gbox, o| {
        let r = Arc::clone(&reader);
        async move {
            r.read(&gbox.inner, &o)
                .await
                .map(|buf| PyRasterArray::on_grid(buf, &gbox))
        }
    })
    .await
}

async fn read_pairs_async(
    pairs: Vec<(AnyReader, PyGeoBox)>,
    opts: ReadOpts,
    max_concurrency: usize,
) -> Result<Vec<PyRasterArray>, TilerError> {
    read_concurrent_async(pairs, opts, max_concurrency, |(r, gbox), o| async move {
        r.read(&gbox.inner, &o)
            .await
            .map(|buf| PyRasterArray::on_grid(buf, &gbox))
    })
    .await
}

// ---------------------------------------------------------------------------
// AnyReader + shared DatasetReader base class
// ---------------------------------------------------------------------------

/// Python's dataset reader sum type (the shared [`Dataset`] over [`PyByteStore`]).
pub type AnyReader = Dataset<PyByteStore>;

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
            let reader = CogReader::open(tiler, uri)
                .await
                .map_err(ReopenError::Tiler)?;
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
            let reader = StacReader::open(tiler, uri, assets, expression.as_deref(), *nodata)
                .await
                .map_err(ReopenError::Tiler)?;
            Ok(AnyReader::Stac(Arc::new(
                reader.with_default_nodata(*nodata),
            )))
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
            Ok(AnyReader::Stac(Arc::new(
                reader.with_default_nodata(*nodata),
            )))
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
#[pyclass(module = "cogzilla", name = "DatasetReader", subclass)]
#[derive(Clone)]
pub struct PyDatasetReader {
    pub ctx: ContextInner,
    state: Arc<AsyncHandle<AnyReader>>,
    source: Arc<ReaderSource>,
}

impl PyDatasetReader {
    fn new_with_source(ctx: ContextInner, reader: AnyReader, source: ReaderSource) -> Self {
        Self {
            ctx,
            state: Arc::new(AsyncHandle::initialized(reader)),
            source: Arc::new(source),
        }
    }

    /// Return the active [`AnyReader`] for the current process, lazily re-opening against the
    /// child's fresh `TilerContext` if `os.fork()` occurred since the reader was opened.
    pub(crate) fn current_reader(&self, py: Python<'_>) -> PyResult<AnyReader> {
        let cell = self.state.cell();
        if let Some(reader) = cell.get() {
            return Ok(reader.clone());
        }
        self.ctx
            .run_gil_free(
                py,
                cell.get_or_try_init(|| open_reader_from_source(&self.ctx, &self.source)),
                reopen_err,
            )
            .cloned()
    }

    /// Snapshot the currently stored [`AnyReader`] without I/O (used for `__repr__`).
    /// Returns `None` in a forked child before the reader has been reopened, avoiding any lock on
    /// inherited parent mutexes.
    pub(crate) fn snapshot_reader(&self) -> Option<AnyReader> {
        self.state.cell().get().cloned()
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
        reader: AnyReader,
        gbox: GeoBox,
        params: RenderGeoboxParams<'_>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let plan = build_render_plan(|| reader.band_count(), params)?;
        let out = self.ctx.run_gil_free(
            py,
            async move { reader.render(&gbox, &plan).await },
            tiler_err,
        )?;
        Ok(PyBytes::new(py, &out.bytes))
    }
}

#[pymethods]
impl PyDatasetReader {
    /// Return source dimensions, band metadata, zoom range and WGS84 bounds as a dict.
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let reader = self.current_reader(py)?;
        info_to_pydict(py, &reader.info())
    }

    /// Source CRS, or None for a dataset without a single known CRS.
    #[getter]
    fn crs(&self, py: Python<'_>) -> PyResult<Option<String>> {
        Ok(self.current_reader(py)?.info().crs.as_ref().map(format_crs))
    }

    /// Dataset grid extent (left, bottom, right, top) in the grid's native CRS.
    #[getter]
    fn bounds(&self, py: Python<'_>) -> PyResult<(f64, f64, f64, f64)> {
        Ok(self.geobox(py)?.inner.bounds().into())
    }

    /// WGS84 extent (west, south, east, north), as in info()["bounds_wgs84"].
    #[getter]
    fn bounds_wgs84(&self, py: Python<'_>) -> PyResult<(f64, f64, f64, f64)> {
        Ok(self.current_reader(py)?.info().bounds_wgs84.into())
    }

    /// Band labels in source order, falling back to b1, b2, and so on.
    #[getter]
    fn band_names(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        let info = self.current_reader(py)?.info();
        let mut names = info.band_descriptions;
        names.resize(usize::from(info.band_count), String::new());
        for (i, name) in names.iter_mut().enumerate() {
            if name.is_empty() {
                *name = format!("b{}", i + 1);
            }
        }
        Ok(names)
    }

    /// Full-resolution grid, using WGS84 when no native affine is available.
    /// Virtual datasets without pixel dimensions use a 1024-pixel preview.
    #[getter]
    fn geobox(&self, py: Python<'_>) -> PyResult<PyGeoBox> {
        let info = self.current_reader(py)?.try_info().map_err(tiler_err)?;
        let max_size = if info.width == 0 || info.height == 0 {
            1024
        } else {
            0
        };
        Target::preview(max_size)
            .geobox(|| Ok(info))
            .map(PyGeoBox::from_geobox)
            .map_err(tiler_err)
    }

    /// Read a RasterArray on a GeoBox or a preview capped at max_size pixels on its longest side.
    /// Select 1-based bands with bidx or compute an expression. Resampling defaults to bilinear.
    #[pyo3(signature = (
        geobox=None,
        bands=None,
        expression=None,
        resample=None,
        unscale=false,
        nodata=None,
        ortho_dem=None,
        *,
        bidx=None,
        resampling=None,
        max_size=1024
    ))]
    #[allow(clippy::too_many_arguments)]
    fn read(
        &self,
        py: Python<'_>,
        geobox: Option<&PyGeoBox>,
        bands: Option<Vec<u16>>,
        expression: Option<&str>,
        resample: Option<&str>,
        unscale: bool,
        nodata: Option<f64>,
        #[pyo3(from_py_with = optional_path)] ortho_dem: Option<String>,
        bidx: Option<PyBandIndex>,
        resampling: Option<&str>,
        max_size: u32,
    ) -> PyResult<PyRasterArray> {
        let resolved_bands = resolve_bands_arg(bidx, bands)?;
        let resolved_resample = resolve_resampling_arg(resampling, resample, "bilinear")?;
        let opts = build_read_opts(
            resolved_bands,
            expression,
            resolved_resample,
            unscale,
            nodata,
            ortho_dem,
        )?;
        let reader = self.current_reader(py)?;
        let gbox = resolve_geobox(&reader, geobox, max_size)?;
        let buf = self.ctx.run_gil_free(
            py,
            async move { reader.read(&gbox, &opts).await },
            tiler_err,
        )?;
        Ok(match geobox {
            Some(grid) => PyRasterArray::on_grid(buf, grid),
            None => PyRasterArray::from_buffer(buf),
        })
    }

    /// Read tile (z, x, y) as a RasterArray on the selected tile matrix set.
    /// tile_size gives the output width and height in pixels. Use bidx for 1-based bands.
    #[pyo3(signature = (
        z,
        x,
        y,
        tms="WebMercatorQuad",
        tile_size=256,
        bands=None,
        expression=None,
        resample=None,
        unscale=false,
        nodata=None,
        ortho_dem=None,
        *,
        bidx=None,
        resampling=None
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
        resample: Option<&str>,
        unscale: bool,
        nodata: Option<f64>,
        #[pyo3(from_py_with = optional_path)] ortho_dem: Option<String>,
        bidx: Option<PyBandIndex>,
        resampling: Option<&str>,
    ) -> PyResult<PyRasterArray> {
        let resolved_bands = resolve_bands_arg(bidx, bands)?;
        let resolved_resample = resolve_resampling_arg(resampling, resample, "bilinear")?;
        let gbox = tile_geobox_for(tms, z, x, y, Some(tile_size))?;
        let opts = build_read_opts(
            resolved_bands,
            expression,
            resolved_resample,
            unscale,
            nodata,
            ortho_dem,
        )?;
        let reader = self.current_reader(py)?;
        let buf = self.ctx.run_gil_free(
            py,
            async move { reader.read(&gbox, &opts).await },
            tiler_err,
        )?;
        Ok(PyRasterArray::from_buffer(buf))
    }

    /// Render encoded image bytes (PNG by default) on a GeoBox or a preview capped at
    /// max_size pixels on its longest side. Use rescale and colormap_name to style values.
    #[pyo3(signature = (
        geobox=None,
        format="png",
        bands=None,
        expression=None,
        resample=None,
        rescale=None,
        colormap=None,
        unscale=false,
        nodata=None,
        ortho_dem=None,
        *,
        bidx=None,
        resampling=None,
        colormap_name=None,
        return_mask=None,
        max_size=1024
    ))]
    #[allow(clippy::too_many_arguments)]
    fn render<'py>(
        &self,
        py: Python<'py>,
        geobox: Option<&PyGeoBox>,
        format: &str,
        bands: Option<Vec<u16>>,
        expression: Option<&str>,
        resample: Option<&str>,
        rescale: Option<(f32, f32)>,
        colormap: Option<&str>,
        unscale: bool,
        nodata: Option<f64>,
        #[pyo3(from_py_with = optional_path)] ortho_dem: Option<String>,
        bidx: Option<PyBandIndex>,
        resampling: Option<&str>,
        colormap_name: Option<&str>,
        return_mask: Option<bool>,
        max_size: u32,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let resolved_bands = resolve_bands_arg(bidx, bands)?;
        let resolved_resample = resolve_resampling_arg(resampling, resample, "bilinear")?;
        let resolved_colormap = resolve_colormap_arg(colormap_name, colormap)?;
        let reader = self.current_reader(py)?;
        let gbox = resolve_geobox(&reader, geobox, max_size)?;
        self.render_geobox(
            py,
            reader,
            gbox,
            RenderGeoboxParams {
                format,
                bands: resolved_bands,
                expression,
                resample: resolved_resample,
                rescale,
                colormap: resolved_colormap,
                return_mask,
                unscale,
                nodata,
                ortho_dem,
            },
        )
    }

    /// Render tile (z, x, y) to encoded bytes, defaulting to a 256-pixel Web Mercator PNG.
    /// Use rescale for the value range and colormap_name for a single-band palette.
    #[pyo3(signature = (
        z,
        x,
        y,
        tms="WebMercatorQuad",
        tile_size=256,
        format="png",
        bands=None,
        expression=None,
        resample=None,
        rescale=None,
        colormap=None,
        unscale=false,
        nodata=None,
        ortho_dem=None,
        *,
        bidx=None,
        resampling=None,
        colormap_name=None,
        return_mask=None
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
        resample: Option<&str>,
        rescale: Option<(f32, f32)>,
        colormap: Option<&str>,
        unscale: bool,
        nodata: Option<f64>,
        #[pyo3(from_py_with = optional_path)] ortho_dem: Option<String>,
        bidx: Option<PyBandIndex>,
        resampling: Option<&str>,
        colormap_name: Option<&str>,
        return_mask: Option<bool>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let resolved_bands = resolve_bands_arg(bidx, bands)?;
        let resolved_resample = resolve_resampling_arg(resampling, resample, "bilinear")?;
        let resolved_colormap = resolve_colormap_arg(colormap_name, colormap)?;
        let gbox = tile_geobox_for(tms, z, x, y, Some(tile_size))?;
        self.render_geobox(
            py,
            self.current_reader(py)?,
            gbox,
            RenderGeoboxParams {
                format,
                bands: resolved_bands,
                expression,
                resample: resolved_resample,
                rescale,
                colormap: resolved_colormap,
                return_mask,
                unscale,
                nodata,
                ortho_dem,
            },
        )
    }

    /// Read grids concurrently and return RasterArrays in input order.
    /// max_concurrency limits simultaneous reads. All grids share the same band and resampling options.
    #[pyo3(signature = (
        geoboxes,
        max_concurrency=32,
        bands=None,
        expression=None,
        resample=None,
        unscale=false,
        nodata=None,
        ortho_dem=None,
        *,
        bidx=None,
        resampling=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn read_batch(
        &self,
        py: Python<'_>,
        geoboxes: Vec<PyGeoBox>,
        max_concurrency: usize,
        bands: Option<Vec<u16>>,
        expression: Option<&str>,
        resample: Option<&str>,
        unscale: bool,
        nodata: Option<f64>,
        #[pyo3(from_py_with = optional_path)] ortho_dem: Option<String>,
        bidx: Option<PyBandIndex>,
        resampling: Option<&str>,
    ) -> PyResult<Vec<PyRasterArray>> {
        let resolved_bands = resolve_bands_arg(bidx, bands)?;
        let resolved_resample = resolve_resampling_arg(resampling, resample, "bilinear")?;
        let opts = build_read_opts(
            resolved_bands,
            expression,
            resolved_resample,
            unscale,
            nodata,
            ortho_dem,
        )?;
        let reader = Arc::new(self.current_reader(py)?);
        self.ctx.run_gil_free(
            py,
            read_batch_async(reader, geoboxes, opts, max_concurrency),
            tiler_err,
        )
    }

    /// Sample all bands at WGS84 longitude and latitude in degrees.
    /// Return a dict containing coordinates, values and band_names.
    #[pyo3(signature = (lon, lat, unscale=false, nodata=None, ortho_dem=None))]
    fn point<'py>(
        &self,
        py: Python<'py>,
        lon: f64,
        lat: f64,
        unscale: bool,
        nodata: Option<f64>,
        #[pyo3(from_py_with = optional_path)] ortho_dem: Option<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let opts = PointOpts {
            unscale,
            nodata_override: nodata,
            ortho: build_ortho_opts(ortho_dem),
        };
        let reader = self.current_reader(py)?;
        let res = self.ctx.run_gil_free(
            py,
            async move { reader.point(lon, lat, &opts).await },
            tiler_err,
        )?;
        let d = PyDict::new(py);
        d.set_item("coordinates", res.coordinates.to_vec())?;
        d.set_item("values", res.values)?;
        d.set_item("band_names", res.band_names)?;
        Ok(d)
    }

    /// Return statistics keyed by band, using nearest-neighbor sampling by default.
    /// Select 1-based bands with bidx and request percentiles on the 0 to 100 scale.
    #[pyo3(signature = (
        bands=None,
        max_size=1024,
        percentiles=None,
        histogram_bins=None,
        categorical=false,
        resample=None,
        unscale=false,
        nodata=None,
        ortho_dem=None,
        *,
        bidx=None,
        resampling=None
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
        resample: Option<&str>,
        unscale: bool,
        nodata: Option<f64>,
        #[pyo3(from_py_with = optional_path)] ortho_dem: Option<String>,
        bidx: Option<PyBandIndex>,
        resampling: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let resolved_bands = resolve_bands_arg(bidx, bands)?;
        let resolved_resample = resolve_resampling_arg(resampling, resample, "nearest")?;
        let mut stats_opts = StatsOptions::default();
        if let Some(b) = resolved_bands {
            stats_opts.bidx = Some(b);
        }
        if let Some(p) = percentiles {
            stats_opts.percentiles = p;
        }
        if let Some(bins) = histogram_bins {
            stats_opts.histogram_bins = cogzilla_tiler::HistogramBins::try_from(bins)
                .map_err(PyValueError::new_err)?
                .get() as usize;
        }
        stats_opts.categorical = categorical;
        stats_opts.resample = parse_resample(resolved_resample)?;
        let opts = DatasetStatsOpts {
            max_size,
            unscale,
            nodata_override: nodata,
            stats: stats_opts,
            ortho: build_ortho_opts(ortho_dem),
        };
        let reader = self.current_reader(py)?;
        let res =
            self.ctx
                .run_gil_free(py, async move { reader.statistics(&opts).await }, tiler_err)?;
        json_to_py(py, &res.to_json())
    }

    /// Return a Table of statistics per zone using this reader's context unless ctx is supplied.
    /// Pass GeoJSON, a zone path/URL, or an Arrow C stream with WKB geometry. Select columns
    /// with stats (e.g. mean, count, p95) and use exact=False for pixel-center sampling.
    #[pyo3(signature = (
        zones,
        stats=None,
        exact=true,
        bands=None,
        expression=None,
        unscale=false,
        nodata=None,
        max_size=1024,
        id_field=None,
        ctx=None,
        resample=None,
        *,
        bidx=None,
        resampling=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn zonal_stats(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        zones: &Bound<'_, PyAny>,
        stats: Option<Vec<String>>,
        exact: bool,
        bands: Option<Vec<u16>>,
        expression: Option<&str>,
        unscale: bool,
        nodata: Option<f64>,
        max_size: u32,
        id_field: Option<String>,
        ctx: Option<&PyContext>,
        resample: Option<&str>,
        bidx: Option<PyBandIndex>,
        resampling: Option<&str>,
    ) -> PyResult<PyTable> {
        crate::zonal::zonal_stats(
            py,
            slf.as_any(),
            zones,
            stats,
            exact,
            bands,
            expression,
            unscale,
            nodata,
            max_size,
            id_field,
            ctx,
            resample,
            bidx,
            resampling,
        )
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

/// GeoTIFF reader returned by open_cog().
#[pyclass(module = "cogzilla", name = "CogReader", extends = PyDatasetReader)]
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

/// Array reader returned by open_zarr().
#[pyclass(module = "cogzilla", name = "ZarrReader", extends = PyDatasetReader)]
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

/// STAC Item reader returned by open_stac().
#[pyclass(module = "cogzilla", name = "StacReader", extends = PyDatasetReader)]
pub struct PyStacReader;

#[pymethods]
impl PyStacReader {
    fn __repr__(slf: PyRef<'_, Self>) -> String {
        if let Some(AnyReader::Stac(reader)) = slf.as_super().snapshot_reader() {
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
    /// Immutable in-memory JSON catalog (no `CogStore` or sockets; fork-safe).
    InMemory(Arc<dyn SceneCatalog>),
    /// Quadkey queries only use the projected bbox, so crossings need two rectangles.
    MosaicJson(Arc<dyn SceneCatalog>),
    /// GeoParquet catalog backed by a PID-owned `CogStore` (rebuilt in forked children).
    Geoparquet(Arc<AsyncHandle<Arc<dyn SceneCatalog>>>),
}

fn mosaic_query_boxes(bbox: [f64; 4]) -> Vec<[f64; 4]> {
    match cogzilla_tiler::normalize_query_bbox(bbox) {
        Some([w, s, e, n]) if w > e => vec![[w, s, 180., n], [-180., s, e, n]],
        Some(bounds) => vec![bounds],
        None => Vec::new(),
    }
}

/// Spatial scene catalog returned by open_catalog().
#[pyclass(module = "cogzilla", name = "Catalog")]
#[derive(Clone)]
pub struct PyCatalog {
    pub ctx: ContextInner,
    backend: CatalogBackend,
    pub uri: String,
}

impl PyCatalog {
    async fn current_catalog_async(&self) -> Result<Arc<dyn SceneCatalog>, ReopenError> {
        let state = match &self.backend {
            CatalogBackend::InMemory(cat) | CatalogBackend::MosaicJson(cat) => {
                return Ok(Arc::clone(cat));
            }
            CatalogBackend::Geoparquet(state) => state,
        };
        state
            .cell()
            .get_or_try_init(|| async {
                let store = self.ctx.cog_store().map_err(ReopenError::Context)?;
                let cat: Arc<dyn SceneCatalog> =
                    GeoparquetCatalog::open(store, self.uri.clone(), GeoparquetOptions::default())
                        .await
                        .map_err(ReopenError::Catalog)?;
                Ok(cat)
            })
            .await
            .cloned()
    }

    fn current_catalog(&self, py: Python<'_>) -> PyResult<Arc<dyn SceneCatalog>> {
        match &self.backend {
            CatalogBackend::InMemory(cat) | CatalogBackend::MosaicJson(cat) => {
                return Ok(Arc::clone(cat));
            }
            CatalogBackend::Geoparquet(state) => {
                if let Some(cat) = state.cell().get() {
                    return Ok(Arc::clone(cat));
                }
            }
        }
        self.ctx
            .run_gil_free(py, self.current_catalog_async(), reopen_err)
    }
}

#[pymethods]
impl PyCatalog {
    /// Build a mosaic using this catalog's context unless ctx is supplied.
    #[pyo3(signature = (
        assets=None,
        pixel_selection="first",
        filter=None,
        datetime=None,
        collections=None,
        max_scenes=None,
        ctx=None,
        *,
        scan_limit=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn mosaic(
        &self,
        py: Python<'_>,
        assets: Option<Vec<String>>,
        pixel_selection: &str,
        filter: Option<String>,
        datetime: Option<String>,
        collections: Option<Vec<String>>,
        max_scenes: Option<usize>,
        ctx: Option<&PyContext>,
        scan_limit: Option<usize>,
    ) -> PyResult<Py<PyMosaicReader>> {
        Py::new(
            py,
            PyMosaicReader::new(
                py,
                self,
                assets,
                pixel_selection,
                filter,
                datetime,
                collections,
                max_scenes,
                ctx,
                scan_limit,
            )?,
        )
    }

    /// Query matching scenes from the catalog, returning a [`Table`] implementing
    /// `__arrow_c_stream__` and `.to_dicts()`.
    #[pyo3(signature = (
        bbox=None,
        datetime=None,
        collections=None,
        filter=None,
        assets=None,
        limit=None,
        *,
        scan_limit=None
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
        scan_limit: Option<usize>,
    ) -> PyResult<PyTable> {
        let limit = resolve_scan_limit_arg(scan_limit, limit, "limit")?;
        let bbox_wgs84 = bbox.unwrap_or([-180.0, -90.0, 180.0, 90.0]);
        let [w, s, e, n] = bbox_wgs84;
        let (s_min, n_max) = (s.min(n), s.max(n));
        // Scene catalogs normalize longitude, deduplicate and rank both halves
        // together before applying scan_limit.
        let query_boxes = if matches!(self.backend, CatalogBackend::MosaicJson(_)) {
            mosaic_query_boxes([w, s_min, e, n_max])
        } else {
            vec![[w, s_min, e, n_max]]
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

/// Combine matching catalog scenes using the requested pixel selection method.
#[pyclass(module = "cogzilla", name = "MosaicReader", extends = PyDatasetReader)]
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
        max_scenes=None,
        ctx=None,
        *,
        scan_limit=None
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
        max_scenes: Option<usize>,
        ctx: Option<&PyContext>,
        scan_limit: Option<usize>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let sel = parse_pixel_selection(pixel_selection)?;
        let resolved_max_scenes =
            resolve_scan_limit_arg(scan_limit, max_scenes, "max_scenes")?.unwrap_or(64);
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
            max_scenes: resolved_max_scenes.max(1),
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

fn open_base_reader(
    py: Python<'_>,
    ctx: Option<&PyContext>,
    source: ReaderSource,
) -> PyResult<PyDatasetReader> {
    let context = resolve_context(ctx)?;
    let (ctx_clone, src_clone) = (context.clone(), source.clone());
    let reader = context.run_gil_free(
        py,
        async move { open_reader_from_source(&ctx_clone, &src_clone).await },
        reopen_err,
    )?;
    Ok(PyDatasetReader::new_with_source(context, reader, source))
}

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
    let source = if let Some(uri) = path_or_input(url_or_bytes)? {
        ReaderSource::CogUri { uri }
    } else {
        // Python buffer -> MemoryByteStore (zero-copy for `bytes` and full-span `memoryview(bytes)`,
        // copied for `bytearray` and sliced buffers), honouring `ctx`'s cache capacity and GPU setting.
        ReaderSource::CogMemory {
            bytes: py_buffer_to_bytes(url_or_bytes)?,
        }
    };
    Py::new(
        py,
        PyClassInitializer::from(open_base_reader(py, ctx, source)?).add_subclass(PyCogReader),
    )
}

/// Open a Zarr v2/v3, Kerchunk, or Icechunk dataset.
#[pyfunction]
#[pyo3(signature = (url, variable=None, group=None, sel=None, ctx=None))]
pub fn open_zarr(
    py: Python<'_>,
    #[pyo3(from_py_with = path_string)] url: String,
    variable: Option<String>,
    group: Option<String>,
    sel: Option<Vec<String>>,
    ctx: Option<&PyContext>,
) -> PyResult<Py<PyZarrReader>> {
    let source = ReaderSource::Zarr {
        url,
        variable,
        group,
        sel: sel.unwrap_or_default(),
    };
    Py::new(
        py,
        PyClassInitializer::from(open_base_reader(py, ctx, source)?).add_subclass(PyZarrReader),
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
    let req_assets = assets.unwrap_or_default();
    let source = if let Some(uri) = path_or_input(item_url_or_dict)? {
        ReaderSource::StacUri {
            uri,
            assets: req_assets,
            expression,
            nodata,
        }
    } else {
        let json_val = py_to_json(py, item_url_or_dict)?;
        ReaderSource::StacItem {
            item: Arc::new(stac_item_from_json(&json_val, "memory://stac_item.json")),
            assets: req_assets,
            expression,
            nodata,
        }
    };
    Py::new(
        py,
        PyClassInitializer::from(open_base_reader(py, ctx, source)?).add_subclass(PyStacReader),
    )
}

/// Open a spatial scene catalog (STAC-GeoParquet, MosaicJSON, or JSON scene list).
#[pyfunction]
#[pyo3(signature = (url, ctx=None))]
pub fn open_catalog(
    py: Python<'_>,
    #[pyo3(from_py_with = path_string)] url: String,
    ctx: Option<&PyContext>,
) -> PyResult<PyCatalog> {
    let context = resolve_context(ctx)?;
    let (cog_store, tiler) = context.current_tiler().map_err(CogzillaError::new_err)?;
    let uri_clone = url.clone();

    let backend = if is_geoparquet_catalog_uri(&url) {
        let catalog: Arc<dyn SceneCatalog> = context.run_gil_free(
            py,
            async move {
                GeoparquetCatalog::open(cog_store, uri_clone, GeoparquetOptions::default()).await
            },
            catalog_err,
        )?;
        CatalogBackend::Geoparquet(Arc::new(AsyncHandle::initialized(catalog)))
    } else {
        let store = tiler.store.clone();
        let bytes = context.run_gil_free(
            py,
            async move { store.get_bytes_capped(&uri_clone, 64 * 1024 * 1024).await },
            io_err,
        )?;
        py.detach(move || {
            let text = std::str::from_utf8(&bytes)
                .map_err(|e| format!("catalog is not valid UTF-8: {e}"))?;
            if let Ok(mosaic) = MosaicJsonCatalog::from_json_str(text) {
                Ok(CatalogBackend::MosaicJson(Arc::new(mosaic)))
            } else {
                load_catalog_json_str(text)
                    .map(CatalogBackend::InMemory)
                    .map_err(|e| e.to_string())
            }
        })
        .map_err(PyValueError::new_err)?
    };

    Ok(PyCatalog {
        ctx: context,
        backend,
        uri: url,
    })
}

/// Open a catalog URL or path and build a mosaic with the same options as Catalog.mosaic().
#[pyfunction]
#[pyo3(signature = (url, assets=None, pixel_selection="first", filter=None, datetime=None,
                    collections=None, max_scenes=None, ctx=None, *, scan_limit=None))]
#[allow(clippy::too_many_arguments)]
pub fn open_mosaic(
    py: Python<'_>,
    #[pyo3(from_py_with = path_string)] url: String,
    assets: Option<Vec<String>>,
    pixel_selection: &str,
    filter: Option<String>,
    datetime: Option<String>,
    collections: Option<Vec<String>>,
    max_scenes: Option<usize>,
    ctx: Option<&PyContext>,
    scan_limit: Option<usize>,
) -> PyResult<Py<PyMosaicReader>> {
    open_catalog(py, url, ctx)?.mosaic(
        py,
        assets,
        pixel_selection,
        filter,
        datetime,
        collections,
        max_scenes,
        None,
        scan_limit,
    )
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
    resample=None,
    unscale=false,
    nodata=None,
    ortho_dem=None,
    *,
    bidx=None,
    resampling=None
))]
#[allow(clippy::too_many_arguments)]
pub fn read_batch(
    py: Python<'_>,
    reader: &Bound<'_, PyAny>,
    geoboxes: Option<Vec<PyGeoBox>>,
    max_concurrency: usize,
    bands: Option<Vec<u16>>,
    expression: Option<&str>,
    resample: Option<&str>,
    unscale: bool,
    nodata: Option<f64>,
    #[pyo3(from_py_with = optional_path)] ortho_dem: Option<String>,
    bidx: Option<PyBandIndex>,
    resampling: Option<&str>,
) -> PyResult<Vec<PyRasterArray>> {
    let resolved_bands = resolve_bands_arg(bidx, bands)?;
    let resolved_resample = resolve_resampling_arg(resampling, resample, "bilinear")?;
    let opts = build_read_opts(
        resolved_bands,
        expression,
        resolved_resample,
        unscale,
        nodata,
        ortho_dem,
    )?;

    if let Some(geoboxes) = geoboxes {
        let ds = reader
            .extract::<PyRef<'_, PyDatasetReader>>()
            .map_err(|_| {
                PyValueError::new_err(
                    "reader must be a CogReader, ZarrReader, StacReader, or MosaicReader",
                )
            })?;
        let active = ds.current_reader(py)?;
        ds.ctx.run_gil_free(
            py,
            read_batch_async(Arc::new(active), geoboxes, opts, max_concurrency),
            tiler_err,
        )
    } else {
        let iter = reader.try_iter().map_err(|_| {
            PyValueError::new_err(
                "when geoboxes is omitted, first argument must be an iterable of (reader, geobox) pairs",
            )
        })?;
        let mut pairs: Vec<(AnyReader, PyGeoBox)> = Vec::new();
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
            pairs.push((ds.current_reader(py)?, gbox));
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
mod tests;
